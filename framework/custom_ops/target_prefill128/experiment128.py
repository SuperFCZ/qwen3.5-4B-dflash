"""Build and check the paired-page Prefill using the archived M64 Gate/Up receiver."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import mmap
import re
import shutil

import numpy as np

from wide_graph import DQ, MM, OP, QUAD, STREAM, FEATURE_PAGES, c, require
from pair_graph import HERE as PAIR
from pair_reference import compile_om
from package import build_install, generate, write_preset
from c_profile_graph import node_summary, read_om_json
from run_prefill_head import capture


def wide_package(d, cann, env, *, sources=PAIR, operator=OP):
    project = generate(d, sources / (operator + ".json"), env)
    for sub in ("op_host", "op_kernel"):
        for path in sorted((sources / sub).iterdir()):
            if path.is_file():
                shutil.copyfile(path, project / sub / path.name)
    preset = project / "CMakePresets.json"
    write_preset(preset, preset, cann)
    root = build_install(d, project, cann, env) / "vendors/customize"
    (kernel,) = (sources / "op_kernel").glob("*.cpp")
    bins = sorted((root / "op_impl/ai_core/tbe/kernel/ascend310p" / kernel.stem).glob("*.o"))
    require(
        bins and all(c.sha(p) == c.read(p.with_suffix(".json"))["sha256"] for p in bins),
        "missing compiled Gate/Up device image",
    )
    return dict(root=str(root), binaries=[c.identity(p) for p in bins])


def compile_body(d, graph, atc, env):
    c.verify_tree(graph["payloads"])
    return compile_om(d, graph, atc, env, dump=True)


def large_om_nodes(path, kinds):
    """Read ATC's op arrays a node at a time. Large Const payloads stay mapped on disk."""
    arrays = re.compile(rb'(?<!\\)"op"\s*:\s*\[')
    punctuation = re.compile(rb'[{}"]')
    quoted = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"', re.S)
    whitespace = re.compile(rb"\s*")
    type_field = re.compile(
        rb'"type"\s*:\s*(?:\[\s*)?"(?:' + b"|".join(re.escape(k.encode()) for k in kinds) + rb')"'
    )
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0
        while array := arrays.search(data, pos):
            pos = whitespace.match(data, array.end()).end()
            while data[pos : pos + 1] != b"]":
                start = pos
                require(data[pos : pos + 1] == b"{", "unexpected ATC op entry")
                depth, pos = 1, pos + 1
                while depth:
                    mark = punctuation.search(data, pos)
                    require(mark is not None, "incomplete ATC op")
                    char = data[mark.start()]
                    if char == 34:
                        string = quoted.match(data, mark.start())
                        require(string is not None, "incomplete ATC string")
                        pos = string.end()
                    else:
                        depth += 1 if char == 123 else -1
                        pos = mark.end()
                if type_field.search(data, start, pos):
                    node = node_summary(json.loads(data[start:pos]))
                    if node["type"] in kinds:
                        yield node
                pos = whitespace.match(data, pos).end()
                if data[pos : pos + 1] == b"]":
                    break
                require(data[pos : pos + 1] == b",", "missing ATC node separator")
                pos = whitespace.match(data, pos + 1).end()
            pos += 1


def audit(source, candidate, panel, wide_gate, *, width=128, n128_weights=False):
    state_families = ("CacheUpdate", "ChunkGatedDeltaRule", "AdnFusedInferAttention", "AdnRmsNorm")
    kinds = {*state_families, DQ, MM, OP, QUAD, STREAM}

    def nodes(model):
        path = c.verify(model["dump"])
        return large_om_nodes(path, kinds) if path.stat().st_size > 256 * 1024**2 else read_om_json(path)

    def binding(n):
        a = {x["key"]: x.get("value") or {} for x in n["attributes"]}
        return (a.get("_ge_attr_op_kernel_lib_name", {}).get("s"), a.get("custom_op_file_path", {}).get("s"))

    def dims(desc):
        return tuple(map(int, (desc.get("shape") or {}).get("dim", [])))

    providers = defaultdict(set)
    for n in nodes(source):
        if n["type"] in (*state_families, DQ, MM):
            providers[n["type"]].add(binding(n))
    counts = Counter()
    panel_rows = width if wide_gate else width // 2
    panel_kind = {256: QUAD, 512: STREAM}.get(panel_rows, OP)
    for n in nodes(candidate):
        typ = n["type"]
        if typ not in (*state_families, DQ, MM, OP, QUAD, STREAM):
            continue
        engine, pkg = binding(n)
        require(engine == "AIcoreEngine", f"{n['name']} selected {engine}")
        if typ in (OP, QUAD, STREAM):
            require(
                typ == panel_kind and (not pkg or Path(pkg).resolve() == panel),
                f"wrong Gate/Up provider at {n['name']}",
            )
            if n128_weights:
                require(
                    dims(n["input_desc"][1]) == (144, 4, 160, 16, 32),
                    "compiled Gate/Up requires a different weight layout: " + n["name"],
                )
        else:
            require((engine, pkg) in providers[typ], f"different native provider at {n['name']}")
        counts[typ] += 1
        if typ in (MM, panel_kind):
            shape = dims(n["input_desc"][0])
            rows = panel_rows if typ == panel_kind else width
            logical_rows = shape[1] if typ == panel_kind and len(shape) == 3 else math.prod(shape[:-1])
            if typ == STREAM:
                require(shape == (4, 80, 128, 32), "wrong streamed activation layout: " + n["name"])
                logical_rows = shape[0] * shape[2]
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
        and counts[panel_kind] == (32 if wide_gate else 64)
        and counts["CacheUpdate"] == 16 * (width // 64)
        and counts["ChunkGatedDeltaRule"] == 24 * (width // 64)
        and counts["AdnFusedInferAttention"] == 8 * (width // 64),
        "unexpected compiled wide-body inventory: " + str(counts),
    )
    print(
        f"Compiled Prefill: {counts[MM]} native M{width}, {counts[panel_kind]} {panel_kind} M{width if wide_gate else width // 2}, "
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


def reference_writes(abi, start, inputs, left, right, actual, *, half_pages=1):
    """Check all ref bytes; GE can alias an intermediate page write to the original buffer."""
    bad = []
    first_page = start // 64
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
        if half_pages == 1:
            page2 = first_page + 1
            ok = (
                np.array_equal(v[:page2], a[:page2])
                and np.array_equal(v[page2 + 1 :], a[page2 + 1 :])
                and (np.array_equal(v[page2], a[page2]) or np.array_equal(v[page2], b[page2]))
            )
        else:
            initial, final = pages(inputs[name]), pages(right[0][name])
            end = first_page + 2 * half_pages
            ok = np.array_equal(v[:first_page], initial[:first_page]) and np.array_equal(v[end:], initial[end:])
            ok = ok and np.array_equal(v[first_page], a[first_page])
            for j in range(first_page + 1, end):
                ok = ok and (np.array_equal(v[j], initial[j]) or np.array_equal(v[j], final[j]))
        if not ok:
            bad.append(name)
    return bad


def check_blocks(d, runner, old, new, tokens, env, candidate_env, *, width=128, timed_runner=None):
    half = width // 2
    state = {}
    for s in old["abi"]["inputs"][3:]:
        path = d / (s["name"] + ".zero")
        with path.open("xb") as f:
            f.truncate(int(np.prod(s["shape"])) * np.dtype(s["dtype"]).itemsize)
        state[s["name"]] = c.identity(path)
    tests = [(0, width), (width, width - 64 + 1)]
    tail = len(tokens) % width
    if width >= 256 and width - 64 + 1 < tail < width:
        tests.append((width, tail))
    require(
        all(start + length <= len(tokens) for start, length in tests),
        "missing real prompt rows for differential replay",
    )
    states = {0: state}
    left_at = {}
    records = []
    for start, length in tests:
        state = states[start]
        root = d / f"p{start}-r{length}"
        root.mkdir()
        ids = tokens[start : start + length]
        timed = timed_runner is not None and start == 0
        exe = timed_runner if timed else runner
        if start not in left_at:
            left_at[start] = capture(
                root / "left",
                exe,
                old,
                write_controls(root / "a", ids[:half], start, half, state),
                env,
                timed=timed,
            )
        left = left_at[start]
        mid = {k: left[0][k] for k in state}
        right = capture(
            root / "right",
            exe,
            old,
            write_controls(root / "b", ids[half:], start + half, half, mid),
            env,
            timed=timed,
        )
        source = write_controls(root / "both", ids, start, width, state)
        outs, refs = capture(root / "wide", exe, new, source, candidate_env, timed=timed)
        expected = dict(right[0])
        half_pages = half // 64
        for j in range(half_pages):
            expected[FEATURE_PAGES[j]] = left[0][FEATURE_PAGES[j]]
            expected[FEATURE_PAGES[half_pages + j]] = right[0][FEATURE_PAGES[j]]
        require(set(expected) == set(outs), "wide replay output ABI differs")
        bad = {
            k: dict(previous=expected[k], candidate=outs[k])
            for k in expected
            if expected[k]["sha256"] != outs[k]["sha256"]
        }
        bad_refs = reference_writes(old["abi"], start, state, left, right, refs, half_pages=half_pages)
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
            f"Target M{width} pos={start} valid={length}: {len(outs) - len(bad)}/{len(outs)} outputs bitwise match, "
            f"reference write differences {bad_refs}, differing outputs {list(bad)[:8]}",
            flush=True,
        )
        if timed:
            series = {
                k: c.read(root / k / "case/execution.json")["timing"]["execute_sync"]["samples_ms"]
                for k in ("left", "right", "wide")
            }
            require(
                all(
                    len(values) == 10 and all(math.isfinite(x) and x > 0 for x in values)
                    for values in series.values()
                ),
                "invalid guarded Execute+Sync samples",
            )
            before = sum(sum(series[k]) / len(series[k]) for k in ("left", "right"))
            after = sum(series["wide"]) / len(series["wide"])
            records[-1]["replay_ms"] = dict(reference_mean=before, candidate_mean=after, samples=series)
            print(
                f"Guarded replay: 2xM{half} -> M{width} mean Execute+Sync {before:.3f} -> {after:.3f} ms",
                flush=True,
            )
        states[start + length] = {k: right[0][k] for k in state}
    return records
