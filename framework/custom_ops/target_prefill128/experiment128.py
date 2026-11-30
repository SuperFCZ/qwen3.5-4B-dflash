"""Build and check the paired-page Prefill using the archived M64 Gate/Up receiver."""

from collections import Counter, defaultdict
from pathlib import Path
import math
import shutil

import numpy as np

from wide_graph import DQ, MM, OP, SECOND, c, require
from pair_graph import HERE as PAIR
from pair_reference import compile_om
from package import build_install, generate, write_preset
from c_profile_graph import read_om_json
from run_prefill_head import capture


def wide_package(d, cann, env):
    project = generate(d, PAIR / (OP + ".json"), env)
    for sub in ("op_host", "op_kernel"):
        for path in sorted((PAIR / sub).iterdir()):
            if path.is_file():
                shutil.copyfile(path, project / sub / path.name)
    preset = project / "CMakePresets.json"
    write_preset(preset, preset, cann)
    root = build_install(d, project, cann, env) / "vendors/customize"
    bins = sorted((root / "op_impl/ai_core/tbe/kernel/ascend310p/target_gate_up_panel").glob("*.o"))
    require(
        bins and all(c.sha(p) == c.read(p.with_suffix(".json"))["sha256"] for p in bins),
        "missing compiled Gate/Up device image",
    )
    return dict(root=str(root), binaries=[c.identity(p) for p in bins])


def compile_body(d, graph, atc, env):
    c.verify_tree(graph["payloads"])
    return compile_om(d, graph, atc, env, dump=True)


def audit(source, candidate, panel, wide_gate):
    old = read_om_json(c.verify(source["dump"]))
    new = read_om_json(c.verify(candidate["dump"]))
    state_families = ("CacheUpdate", "ChunkGatedDeltaRule", "AdnFusedInferAttention", "AdnRmsNorm")

    def binding(n):
        a = {x["key"]: x.get("value") or {} for x in n["attributes"]}
        return (a.get("_ge_attr_op_kernel_lib_name", {}).get("s"), a.get("custom_op_file_path", {}).get("s"))

    def dims(desc):
        return tuple(map(int, (desc.get("shape") or {}).get("dim", [])))

    providers = defaultdict(set)
    for n in old:
        if n["type"] in (*state_families, DQ, MM):
            providers[n["type"]].add(binding(n))
    counts = Counter()
    for n in new:
        typ = n["type"]
        if typ not in (*state_families, DQ, MM, OP):
            continue
        engine, pkg = binding(n)
        require(engine == "AIcoreEngine", f"{n['name']} selected {engine}")
        if typ == OP:
            require(not pkg or Path(pkg).resolve() == panel, f"wrong Gate/Up provider at {n['name']}")
        else:
            require((engine, pkg) in providers[typ], f"different native provider at {n['name']}")
        counts[typ] += 1
        if typ == MM or typ == OP:
            shape = dims(n["input_desc"][0])
            rows = 64 if typ == OP and not wide_gate else 128
            logical_rows = shape[1] if typ == OP and len(shape) == 3 else math.prod(shape[:-1])
            require(
                logical_rows == rows
                and n["output_desc"]
                and all(math.prod(dims(v)[:-1]) == rows for v in n["output_desc"]),
                "wrong physical projection: " + n["name"],
            )
        if typ == "CacheUpdate":
            require(dims(n["input_desc"][1]) == (64, 64, 16), "CacheUpdate must write one cache page")
    require(
        counts[MM] == 184
        and counts[OP] == (32 if wide_gate else 64)
        and counts["CacheUpdate"] == 32
        and counts["ChunkGatedDeltaRule"] == 48
        and counts["AdnFusedInferAttention"] == 16,
        "unexpected compiled wide-body inventory: " + str(counts),
    )
    print(
        f"Compiled Prefill: {counts[MM]} native M128, {counts[OP]} Gate/Up M{128 if wide_gate else 64}, "
        f"{counts['CacheUpdate']} page writes, {counts['ChunkGatedDeltaRule']} GDR",
        flush=True,
    )
    return dict(counts)


def write_controls(folder, tokens, start, width, state):
    folder.mkdir()
    files = dict(state)
    ids = np.zeros(width, dtype="<i8")
    ids[: len(tokens)] = tokens
    for name, data in (
        ("input_ids", ids),
        ("start_position", np.array([start], "<i8")),
        ("valid_rows", np.array([len(tokens)], "<i2")),
    ):
        path = folder / (name + ".bin")
        data.tofile(path)
        files[name] = c.identity(path)
    return files


def reference_writes(abi, start, inputs, left, right, actual):
    """The in-OM second write may alias the first result. Check the candidate input buffer page by page."""
    bad = []
    page2 = start // 64 + 1
    for s in abi["inputs"]:
        name = s["name"]
        if name not in actual and name not in left[1] and name not in right[1]:
            continue
        if not name.endswith(("_key", "_value")) or s["shape"][2] != 64:
            bad.append(name)
            continue

        def pages(rec):
            return np.memmap(rec["path"], dtype=np.uint8, mode="r").reshape(s["shape"][0], -1)

        a = pages(left[1].get(name, inputs[name]))
        b = pages(right[1].get(name, left[0][name]))
        v = pages(actual.get(name, inputs[name]))
        if not (
            np.array_equal(v[:page2], a[:page2])
            and np.array_equal(v[page2 + 1 :], a[page2 + 1 :])
            and (np.array_equal(v[page2], a[page2]) or np.array_equal(v[page2], b[page2]))
        ):
            bad.append(name)
    return bad


def check_blocks(d, runner, old, new, tokens, env, candidate_env):
    state = {}
    for s in old["abi"]["inputs"][3:]:
        path = d / (s["name"] + ".zero")
        with path.open("xb") as f:
            f.truncate(int(np.prod(s["shape"])) * np.dtype(s["dtype"]).itemsize)
        state[s["name"]] = c.identity(path)
    require(len(tokens) >= 193, "need two real pages followed by a partial pair")
    records = []
    for start, length in ((0, 128), (128, 65)):
        root = d / f"p{start}-r{length}"
        root.mkdir()
        ids = tokens[start : start + length]
        left = capture(root / "left", runner, old, write_controls(root / "a", ids[:64], start, 64, state), env)
        mid = {k: left[0][k] for k in state}
        right = capture(
            root / "right", runner, old, write_controls(root / "b", ids[64:], start + 64, 64, mid), env
        )
        source = write_controls(root / "both", ids, start, 128, state)
        outs, refs = capture(root / "wide", runner, new, source, candidate_env)
        expected = dict(right[0], features=left[0]["features"], **{SECOND: right[0]["features"]})
        require(set(expected) == set(outs), "wide replay output ABI differs")
        bad = {
            k: dict(previous=expected[k], candidate=outs[k])
            for k in expected
            if expected[k]["sha256"] != outs[k]["sha256"]
        }
        bad_refs = reference_writes(old["abi"], start, state, left, right, refs)
        records.append(
            dict(
                start=start,
                valid=length,
                matched=not bad and not bad_refs,
                outputs=len(outs),
                differences=bad,
                different_refs=bad_refs,
                capture=c.identity(root / "wide/case/execution.json"),
            )
        )
        print(
            f"Target M128 pos={start} valid={length}: {len(outs) - len(bad)}/{len(outs)} outputs bitwise match, "
            f"reference write differences {bad_refs}, differing outputs {list(bad)[:8]}",
            flush=True,
        )
        state = {k: right[0][k] for k in state}
    return records
