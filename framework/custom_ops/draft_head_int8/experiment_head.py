"""Measure alternate Draft vocabulary heads with the same four resident Target Prefill gears."""

import argparse
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np

from head_graph import HERE, c, dense_control, quantize, require
from head_layout import bank_weights, calibrate
from compare_head import new_plan, rankings, summarize_e2e
from receiver import capture_corpus, fp_source, full, head_only, real_check, shared_module, source
from experiment import Stages
from measure import launch, runner
from run_q import run_path
from run_workspace import memory
from run_prefill_head import capture
from panel_profiler import bind_msprof
from diagnose_calls import export_csv
from winners import REPO
from four_measure import check_probe

# Known equivalent revisions for the explicitly allowlisted FP16 and capture recipes below.
LEGACY_KEYS = {
    "ef23843a5cf3c402622e4cf4b8cba6499bf040424168a1b11a1a1d0a04280ef7": "fae75de59242728abb53d4b252117a96875eea0e47b51d29fee2d5c3e88171e6",
    "326ca5fbd0129ff644927ce12c47d6bf0907e40ff41e1e466b774c8f35a9d5c6": "cfe90368d050cf92755681bc81d1f53278fe0e2a11c9db9800746902086ee7c6",
}


def split_files(d, p):
    n, k = p["shape"]
    require(n % 64 == 0, "four aligned vocabulary panels required")
    q = np.memmap(c.verify(p["files"]["nk"]), np.int8, mode="r", shape=(n, k))
    s = np.fromfile(c.verify(p["files"]["scale"]), "<f2")
    out = []
    for i in range(4):
        start = i * n // 4
        end = start + n // 4
        wp = d / f"w{i}.bin"
        sp = d / f"s{i}.bin"
        q[start:end].tofile(wp)
        s[start:end].tofile(sp)
        out.append(dict(columns=end - start, weight=c.identity(wp), scale=c.identity(sp)))
    return out


def worker(d, params, a, run_log):
    f = d / "spec.json"
    c.write(f, params)
    run_log([sys.executable, "-B", "-u", str(HERE / "head_device.py"), str(f)], a["env"], d, "device.log")
    return c.read(d / "stats.json")


def audit_head(d, a, params, mode, m, run_log):
    info = worker(
        d,
        dict(params, phase="audit", mode=mode, model=dict(om=str(c.verify(m["om"])), abi=m["abi"])),
        a,
        run_log,
    )
    return dict(stats=info, ids=c.identity(d / "ids.npy"), margins=c.identity(d / "margins.npy"))


def timed(d, a, params, models, audits, cases, run_log):
    times = worker(
        d,
        dict(
            params,
            phase="paired",
            models={k: dict(om=str(c.verify(m["om"])), abi=m["abi"]) for k, m in models.items()},
            audit_ids={k: str(c.verify(audits[k]["ids"])) for k in models},
        ),
        a,
        run_log,
    )
    ids = {k: c.identity(d / (k + "-ids.npy")) for k in times}
    match = rankings(
        cases,
        {k: np.load(c.verify(f)) for k, f in ids.items()},
        np.load(c.verify(audits["fp16"]["margins"])),
        15,
    )
    return dict(times=times, samples=c.identity(d / "samples.json"), ids=ids, rankings=match)


def profile(d, a, m, mode, hidden, tool):
    root = d / "capture"
    _, changes = capture(
        root,
        c.verify(a["raw_runner"]),
        m,
        dict(hidden=hidden),
        a["env"],
        workspace=0,
        profiler=tool,
    )
    require(not changes, "profile input changed")
    export_csv(root, tool, a["env"])
    (path,) = (root / "profiler").rglob("op_summary*.csv")
    sums = defaultdict(float)
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            r = {re.sub("[^a-z0-9]", "", k.lower()): v for k, v in row.items() if k}
            kind = r.get("optype", "")
            if not kind or any(x in kind.lower() for x in ("notify", "wait", "modelexecute")):
                continue
            try:
                duration = float(r["taskdurationus"])
            except (ValueError, KeyError):
                continue
            if duration >= 0 and np.isfinite(duration):
                sums[kind] += duration / 2000
                counts[kind] += 1
    count = 2 * (14 if mode == "w8a8-bank" else 4 if mode.endswith("split") else 1)
    kind = (
        "TargetGateUpPanel"
        if mode == "w8a8-bank"
        else "QuantBatchMatmulV4444"
        if mode.startswith("w8a8")
        else "WeightQuantBatchMatmulV2"
        if mode.startswith("w8a16")
        else "MatMul"
    )
    observed = counts[kind] + (counts["MatMulV2"] if kind == "MatMul" else 0)
    require(observed == count, "incomplete two-execute Head projection inventory")
    print(
        "msprof",
        mode,
        "task ms/execute",
        sorted(((k, round(z, 4)) for k, z in sums.items()), key=lambda t: -t[1])[:9],
        flush=True,
    )
    return dict(tasks=dict(counts), ms_per_execute=dict(sums), csv=c.identity(path))


def summary(mode, result, archived):
    print(f"Full {mode}: group, FP16 -> candidate throughput, request P95, Decode mean", flush=True)
    for g, z in result["groups"].items():
        b, n = z["fp16"], z["candidate"]
        print(
            f"{g} Generation tok/s {b['generation_tok_s']:.3f} -> {n['generation_tok_s']:.3f} "
            f"({100 * (n['generation_tok_s'] / b['generation_tok_s'] - 1):+.2f}%); "
            f"total mean/P95 {b['total']['mean_ms']:.3f}/{b['total']['p95_ms']:.3f} -> "
            f"{n['total']['mean_ms']:.3f}/{n['total']['p95_ms']:.3f} ms; "
            f"Decode mean {b['decode']['mean_ms']:.3f} -> {n['decode']['mean_ms']:.3f}",
            flush=True,
        )
    b, n = result["groups"]["all"].values()
    for key in ("draft", "verify"):
        print(
            key,
            "ms/call mean/P50/P95",
            " -> ".join(
                "/".join(f"{x[key][s]:.3f}" for s in ("mean_ms", "median_ms", "p95_ms")) for x in (b, n)
            ),
            flush=True,
        )
    print(
        "Workload FP16 ->",
        mode,
        "(generated, rounds, accepted/proposed, emitted/round, round ms)",
        [
            (
                r["tokens"],
                r["rounds"],
                (r["accepted"], r["proposed"]),
                round(r["tokens_per_round"], 4),
                round(r["round_ms"], 3),
            )
            for r in (b, n)
        ],
        flush=True,
    )
    print(
        f"Tokens/stops {result['tokens']}/60; complete proposal/Verify traces {result['traces']}/60; "
        f"vs archived FP16 {archived['tokens']}/60 and {archived['traces']}/60",
        flush=True,
    )
    for name, v in result["agreement"].items():
        if v["differences"]:
            print("First changed output", name, v["differences"][0], flush=True)
            break


def run(out, args, state):
    root = run_path(out.parent, args.from_run, "prefill-four-")
    snap = run_path(out.parent, args.snapshot_run, "draft-call-gap-")
    earlier = run_path(out.parent, args.resume, "draft-head-int8-") if args.resume else None
    stages = Stages(out, earlier)
    archive = c.identity(root / "result.json")
    a = source(out, root, snap)
    state.update(baseline=archive, scope="Draft output Head only", precision_change=True, attempts={}, full={})
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    run_log = shared_module().run_log

    def stage(name, key, fn):
        state["phase"] = name
        # The new large-N layouts leave these validated source/FP16 artifacts equivalent.
        # Translate only the exact two file revisions; all data, tools and other dependencies still match.
        if name in {
            "weights",
            "draft-capture-c16",
            "draft-capture-c64",
            "check-capture",
            "capture-plan",
            "capture-real-hidden",
            "head-audit-fp16",
            "head-ids-fp16",
            "head-audit-w8a8",
        }:
            key = [LEGACY_KEYS.get(v, v) if isinstance(v, str) else v for v in key]
        return stages.run(name, dict(baseline=archive, inputs=key), fn)

    code = c.sha(HERE / "head_graph.py")
    build_code = c.sha(HERE / "receiver.py")
    # Extracting compile_body for Top-8 kept the original Head build recipe identical.
    if build_code == "1c218de001fd02380147f63fb5aff7380e341204f261f52a21886a263623c968":
        build_code = "326ca5fbd0129ff644927ce12c47d6bf0907e40ff41e1e466b774c8f35a9d5c6"
    layout_code = c.sha(HERE / "head_layout.py")
    refs = [fp_source(a, g)[0] for g in ("16", "64")]
    require(refs[0]["sha256"] == refs[1]["sha256"], "Draft gears have different FP16 Head weights")
    fp = refs[0]
    packed = stage("weights", [fp, code], lambda d: quantize(d, fp, 248320, 2560))
    state["quantization"] = packed
    print(
        f"Quantized frozen FP16 Head {fp['bytes']:,} bytes to {packed['files']['nz']['bytes']:,} code bytes + "
        f"{packed['files']['scale']['bytes']:,} scale bytes, relative weight RMS {packed['relative_weight_rmse']:.5f}",
        flush=True,
    )
    c.verify_tree(packed["files"])
    cpp = REPO / "framework/runtime/cpp"
    sources = [
        cpp / "CMakeLists.txt",
        *sorted((cpp / "include").rglob("*.hpp")),
        *sorted((cpp / "src").glob("*.cpp")),
    ]
    collector = stage(
        "capture-runner",
        [a["baseline"]["runner"], [c.identity(f) for f in sources]],
        lambda d: runner(d, a["baseline"], cann, a["env"], rebuild=True),
    )["file"]

    def bodies(mode, parts=None):
        ms = {}
        for g, r in a["drafts"].items():
            ms[g] = stage(
                f"draft-{mode}-c{g}",
                [
                    r["graph"]["air"],
                    r["audit"]["om"],
                    r["provider"],
                    a["atc"],
                    a["target"],
                    packed["files"] if mode != "capture" else None,
                    parts,
                    code,
                    build_code,
                ]
                + (
                    [layout_code, packed.get("banks") if mode == "w8a8-bank" else None]
                    if mode != "capture"
                    else []
                ),
                lambda d: full(d, a, g, mode, packed, parts),
            )
        return ms

    diag = bodies("capture")
    checked = stage(
        "check-capture",
        [diag, a["raw_runner"], {g: r["golden"] for g, r in a["drafts"].items()}, build_code],
        lambda d: real_check(d, a, diag),
    )
    plan = stage(
        "capture-plan",
        [a["plan"], {g: m["om"] for g, m in diag.items()}, code],
        lambda d: new_plan(d, a["plan"], a["originals"], diag, True),
    )
    corpus = stage(
        "capture-real-hidden",
        [plan, collector, a["control"]["index"], a["history"]["batch"], build_code],
        lambda d: capture_corpus(d, a, plan, collector, run_log),
    )
    state["corpus"] = corpus
    cases = c.read(c.verify(corpus["calls"]))
    indices = []
    for name in a["baseline"]["order"]:
        rows = [i for i, r in enumerate(cases) if r["prompt"] == name]
        if rows:
            indices.extend(
                (rows[0], rows[len(rows) // 2], rows[-1], max(rows, key=lambda i: cases[i]["accepted"]))
            )
    params = dict(
        bridge=str(c.verify(a["bridge"])),
        workspace=a["workspace"],
        fp16=str(c.verify(fp)),
        codes=str(c.verify(packed["files"]["nk"])),
        scales=str(c.verify(packed["files"]["scale"])),
        hidden=str(c.verify(corpus["hidden"])),
        shape=[len(cases), 15, 2560],
        n=248320,
        audit_blocks=sorted(set(indices)),
    )
    measurement = [
        a["bridge"],
        corpus["hidden"],
        corpus["calls"],
        a["workspace"],
        c.sha(HERE / "head_device.py"),
    ]
    models = {}
    audits = {}
    measurements = {}
    chunks = {}

    def prepare(mode, parts=None, oracle=None):
        key = [fp, packed["files"], a["target"], a["atc"], parts, oracle, code, build_code]
        if mode not in ("fp16", "weight-oracle"):
            key += [layout_code, packed.get("banks") if mode == "w8a8-bank" else None]
        inspect = stage("head-audit-" + mode, key, lambda d: head_only(d, a, mode, packed, parts, True, oracle))
        audit = stage(
            "numbers-" + mode,
            [inspect["om"], *measurement, params["audit_blocks"]],
            lambda d: audit_head(d, a, params, mode, inspect, run_log),
        )
        bench = stage("head-ids-" + mode, key, lambda d: head_only(d, a, mode, packed, parts, False, oracle))
        models[mode], audits[mode], chunks[mode] = bench, audit, parts
        print(
            f"{mode} full-vocab basis verified, real normalized logit RMS max "
            f"{audit['stats']['real_relative_rms_max']:.5f}",
            flush=True,
        )

    prepare("fp16")
    for options in (("w8a8-native", "w8a8-bank"), ("w8a16-split", "weight-oracle")):
        for mode in options:
            try:
                oracle = None
                parts = None
                if mode == "w8a8-native":
                    old_key = [fp, packed["files"], a["target"], a["atc"], None, None, code, build_code]
                    witness = stage(
                        "head-audit-w8a8", old_key, lambda d: head_only(d, a, "w8a8", packed, None, True)
                    )
                    spec = dict(
                        params,
                        model=dict(om=str(c.verify(witness["om"])), abi=witness["abi"]),
                        original_nz=str(c.verify(packed["files"]["nz"])),
                    )
                    layout = stage(
                        "native-vocabulary-layout",
                        [
                            witness["om"],
                            packed["files"]["nz"],
                            packed["files"]["scale"],
                            a["bridge"],
                            layout_code,
                        ],
                        lambda d: calibrate(d, spec, packed, run_log, a["env"]),
                    )
                    packed["files"]["native"] = layout["file"]
                    state["native_panel_widths"] = layout["widths"]
                if mode == "w8a8-bank":
                    packed["banks"] = stage(
                        "verified-cube-banks",
                        [packed["files"]["nk"], layout_code],
                        lambda d: bank_weights(d, packed),
                    )
                if mode.endswith("-split"):
                    rec = stage(
                        "weight-only-panels",
                        [packed["files"]["nk"], packed["files"]["scale"]],
                        lambda d: split_files(d, packed),
                    )
                    parts = [(r["columns"], str(c.verify(r["weight"])), str(c.verify(r["scale"]))) for r in rec]
                if mode == "weight-oracle":
                    oracle = stage(
                        "dense-weight-only-oracle",
                        [packed["files"]["nk"], packed["files"]["scale"], code],
                        lambda d: dense_control(d, packed),
                    )
                prepare(mode, parts, oracle)
                pair = {k: models[k] for k in ("fp16", mode)}
                b = stage(
                    "paired-" + mode,
                    [
                        [m["om"] for m in pair.values()],
                        [audits[k]["ids"] for k in pair],
                        *measurement,
                        c.sha(HERE / "compare_head.py"),
                    ],
                    lambda d: timed(d, a, params, pair, audits, cases, run_log),
                )
                measurements[mode] = b
                z = b["rankings"]["modes"][mode]
                base, new = b["times"]["fp16"], b["times"][mode]
                print(
                    f"Same hidden {mode}: active Top1 {z['matched']}/{z['active']} ({100 * z['rate']:.3f}%), "
                    f"whole proposed blocks {z['whole_proposals']}/{z['rounds']}, first change inside an accepted prefix "
                    f"{z['first_change_inside_accepted_prefix']}; FP16 standalone vs capture mismatches "
                    f"{b['rankings']['standalone_fp16_vs_captured_different']}",
                    flush=True,
                )
                print(
                    "  Top1 by position (total,matched)",
                    z["by_position_total_matched"],
                    "FP16 margin <=.03125 / <=.125 / larger",
                    z["fp16_margin_bins_total_matched"],
                    flush=True,
                )
                print(
                    f"  Head Execute+Sync P50/P95 {base['p50']:.3f}/{base['p95']:.3f} -> {new['p50']:.3f}/{new['p95']:.3f} ms",
                    flush=True,
                )
                break
            except (ValueError, RuntimeError, OSError) as error:
                state["attempts"][mode] = dict(phase=state["phase"], error=str(error))
                print(f"{mode} unavailable at {state['phase']}: {error}", flush=True)
    state["head_results"] = measurements
    physical = [m for m in measurements if m != "weight-oracle"]
    require(physical, "no validated compressed device Head; inspect recorded black-box checks")

    def saving(m):
        t = measurements[m]["times"]
        return t["fp16"]["p50"] - t[m]["p50"]

    selected = sorted(physical, key=saving, reverse=True)
    state["selected_for_generation"] = selected
    print("Formal candidates", selected, "(dense weight-only oracle is numerical only)", flush=True)

    def generation(mode, plan):
        hist = a["history"]
        cmd = c.read(c.verify(a["control"]["command"]))
        i = cmd.index("--check-prefill-prefix")
        require(cmd[i + 1] == "897", "different mixed receiver prefix check")
        del cmd[i : i + 2]
        for flag, k in (("--model", "path"), ("--model-sha256", "sha256")):
            j = cmd.index(flag) + 1
            require(cmd[j] == a["plan"][k], "different original plan")
            cmd[j] = plan[k]
        cap = stage(
            "generation-" + mode,
            [plan, a["baseline"]["runner"], hist["batch"], cmd],
            lambda d: launch(
                d,
                hist,
                plan,
                dict(file=a["baseline"]["runner"]),
                a["env"],
                reference_command=cmd,
                check_prefill_prefix=897,
            ),
        )
        mem = memory(cap, True, model_count=9)
        idx = c.read(c.verify(cap["index"]))
        oldidx = c.read(c.verify(a["control"]["index"]))
        require(
            check_probe(hist, idx, (64, 128, 256, 512)) == check_probe(hist, oldidx, (64, 128, 256, 512)),
            "pre-proposal Target/Draft prefix states changed",
        )
        return dict(cap, allocation=mem)

    control = generation("fp16", a["plan"])
    fresh = summarize_e2e(a["history"], a["control"], a["plan"], control, a["plan"])
    print("Fresh FP16 vs archive tokens/stops and traces", fresh["tokens"], fresh["traces"], "/60", flush=True)
    state["fresh_control"] = dict(capture=control, tokens=fresh["tokens"], traces=fresh["traces"])
    for mode in selected:
        try:
            ms = bodies(mode, chunks[mode])

            def checks(d):
                v = real_check(d, a, ms, checked)
                for g, r in v.items():
                    only, _ = capture(
                        d / ("head-only-c" + g),
                        c.verify(a["raw_runner"]),
                        models[mode],
                        {"hidden": checked[g]["hidden"]},
                        a["env"],
                        workspace=0,
                    )
                    ref = np.fromfile(c.verify(only["ids"]), "<i8")
                    obs = np.fromfile(c.verify(r["ids"]), "<i8")
                    require(
                        np.array_equal(ref[: r["active"]], obs[: r["active"]]),
                        "integrated and independent Head disagree on same hidden at C" + g,
                    )
                return v

            ck = stage(
                "integrated-check-" + mode,
                [checked, {g: m["om"] for g, m in ms.items()}, models[mode]["om"], build_code],
                checks,
            )
            plan = stage(
                "plan-" + mode,
                [a["plan"], {g: m["om"] for g, m in ms.items()}],
                lambda d: new_plan(d, a["plan"], a["originals"], ms),
            )
            cap = generation(mode, plan)

            def compare(d):
                z = summarize_e2e(a["history"], control, plan, cap, a["plan"])
                old = summarize_e2e(a["history"], a["control"], plan, cap, a["plan"])
                c.write(d / "agreement.json", dict(fresh=z.pop("agreement"), archive=old.pop("agreement")))
                return dict(
                    z,
                    archived=dict(tokens=old["tokens"], traces=old["traces"]),
                    agreement=c.identity(d / "agreement.json"),
                )

            z = stage(
                "comparison-" + mode,
                [control["index"], cap["index"], a["control"]["index"], c.sha(HERE / "compare_head.py")],
                compare,
            )
            summary(mode, dict(z, agreement=c.read(c.verify(z["agreement"]))["fresh"]), z["archived"])
            state["full"][mode] = dict(plan=plan, checks=ck, capture=cap, comparison=z)
        except (ValueError, RuntimeError, OSError) as error:
            state["attempts"]["full-" + mode] = dict(phase=state["phase"], error=str(error))
            print("Full candidate unavailable", mode, error, flush=True)
    require(state["full"], "no candidate completed full inference")
    try:
        tool = bind_msprof(out, cann, a["env"])
        for m in ("fp16", *state["full"]):
            stage(
                "msprof-" + m,
                [tool["file"], checked["16"]["hidden"], models[m]["om"]],
                lambda d: profile(d, a, models[m], m, checked["16"]["hidden"], tool),
            )
    except (ValueError, RuntimeError, OSError) as error:
        state["profiling_error"] = str(error)
        print("Profile incomplete", error, flush=True)
    complete = set(state["full"]) == set(selected)
    return "MEASURED_DRAFT_HEAD" if complete else "MEASURED_HEAD_PARTIAL"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--snapshot-run", default="draft-call-gap-6BOG6h")
    p.add_argument("--resume")
    args = p.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {}
    try:
        state["status"] = run(out, args, state)
    except Exception as err:
        state.update(status="FAILED", error=str(err))
        traceback.print_exc()
    c.write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] == "FAILED")
