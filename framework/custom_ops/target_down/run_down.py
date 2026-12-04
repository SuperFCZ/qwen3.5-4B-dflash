"""Benchmark Target Down schedules against the original FP16 Draft Head deployment on 310P3."""

import argparse
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import traceback

from down_graph import (
    HERE,
    OP,
    SCHEDULES,
    c,
    emit,
    identify_layout,
    sites,
    synthetic,
    variants,
)
from down_receiver import (
    ROLES,
    Stages,
    check_compiled,
    identities,
    inventory,
    projection_names,
    receiver,
    write_plan,
)
from down_bench import bench, compare, correctness, freeze, generate, order, profile, prompts, reference
from experiment128 import wide_package
from graphs import compile_graph
from pair_reference import compile_om
from panel_profiler import bind_msprof
from run_prefill_head import compile_part
from run_q import run_path


def recipe(*functions):
    return hashlib.sha256("".join(map(inspect.getsource, functions)).encode()).hexdigest()


def active_env(a, rows, package=None):
    paths = [a["providers"][rows], *a["env"]["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep)]
    if package:
        paths.insert(0, package["root"])
    return dict(a["env"], ASCEND_CUSTOM_OPP_PATH=os.pathsep.join(dict.fromkeys(filter(None, paths))))


def full_compile(d, a, rows, graph, env):
    tool = c.verify(a["atc"])
    if rows != 16:
        return compile_graph(d, a["desc"], graph, "external", tool, env)
    old = a["models"][16]
    original = dict(
        argv=c.read(Path(old["om"]["path"]).parent / "atc-command.json"), source_air=a["sources"][16]["air"]
    )
    (scatter,) = [
        v for v in a["env"]["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) if Path(v).name == "customize_scatter"
    ]
    return compile_part(d, "verify", graph, original, tool, env, scatter)


def screen(out, a, rows, package, stage, problems):
    src = a["sources"][rows]
    baseenv = active_env(a, rows)
    env = active_env(a, rows, package)
    atc = c.verify(a["atc"])
    stem = f"m{rows}-"
    graph_code = c.sha(HERE / "down_graph.py")

    def build(mode, layout=None):
        custom = mode in SCHEDULES
        signature = graph_code if mode not in ("prefix", "native") else recipe(sites, emit)
        ir = stage(
            stem + "air-" + mode,
            [src["air"], a["desc"], layout, signature],
            lambda d: emit(d, a["desc"], src, rows, mode, layout),
        )
        model = stage(
            stem + "atc-" + mode,
            [ir["air"], a["atc"], a["providers"][rows], package["binaries"] if custom else None],
            lambda d: compile_om(d, ir, atc, env if custom else baseenv, dump=mode != "prefix"),
        )
        return ir, model

    ir, prefix = build("prefix")
    case = a["cases"][rows][a["timed"][rows]]
    real = stage(
        stem + "activation", [prefix["om"], case["inputs"], a["replay"]], lambda d: freeze(d, a, rows, prefix)
    )
    _, native = build("native")
    real_inputs = {k: v for k, v in real.items() if k != "down"}
    inputs = stage(
        stem + "probes",
        [rows, bool("lhs" in real_inputs), recipe(synthetic)],
        lambda d: synthetic(d, rows, "lhs" in real_inputs),
    )
    cases = stage(
        stem + "reference",
        [native["om"], real, inputs, a["replay"]],
        lambda d: reference(d, a, native, real, dict(real=real_inputs, **inputs)),
    )
    layout = stage(
        stem + "layout",
        [ir["weight"], ir["scale"], cases["basis"], recipe(identify_layout)],
        lambda _: identify_layout(
            ir["weight"],
            ir["scale"],
            inputs["basis"]["lhs" if "lhs" in real_inputs else "x"],
            cases["basis"]["golden"]["down"],
            rows,
        ),
    )
    print("M%d observed Down B layout" % rows, layout, flush=True)
    models = {"native": native}
    for mode in variants(rows, layout["layout"], bool(package), ir["product"]):
        try:
            _, m = build(mode, layout["layout"])
            stage(
                stem + "binding-" + mode,
                [native["dump"], m["dump"], recipe(check_compiled, projection_names, inventory)],
                lambda _: check_compiled(
                    native, m, mode, rows, full=False, pkg=package["root"] if package else None
                ),
            )
            proof = stage(
                stem + "exact-" + mode,
                [m["om"], cases, a["replay"], recipe(correctness)],
                lambda d: correctness(d, a, m, cases, env),
            )
            if proof["exact"]:
                models[mode] = m
                print(f"M{rows} {mode}: real/basis/stress FP16 bitwise PASS", flush=True)
            else:
                problems[stem + mode] = proof["differences"]
                print(f"M{rows} {mode}: excluded", proof["differences"], flush=True)
        except (RuntimeError, ValueError, OSError) as err:
            problems[stem + mode] = str(err)
            print(f"M{rows} {mode}: unavailable", err, flush=True)
    cuts = stage(
        stem + "paired",
        [
            {k: v["om"] for k, v in models.items()},
            cases["real"],
            a["bridge"],
            a["workspace"],
            c.sha(HERE / "down_device.py"),
            c.sha(HERE / "down_bench.py"),
        ],
        lambda d: bench(d, a, models, {"real": cases["real"]}, "real", 24, env),
    )
    for k, v in cuts["stats"].items():
        print(
            f"Down M{rows} {k} layer 0 activation/DQ/projection P50/P95 {v['p50'] * 1000:.2f}/{v['p95'] * 1000:.2f} us, "
            f"paired ratios {[round(x, 3) for x in v['ratios']]}",
            flush=True,
        )
    return dict(layout=layout, paired=cuts, rank=order(cuts["stats"]))


def qualify(a, rows, micro, package, stage, problems):
    native = a["models"][rows]
    cases = a["cases"][rows]
    timed = a["timed"][rows]
    src = a["sources"][rows]
    candidates = list(micro["rank"])
    # A standalone row split pays two slices and a join. GE can remove part of
    # that boundary traffic when integrating into the already paged Prefill graph.
    if rows == 512 and "rows256" in micro["paired"]["stats"] and "rows256" not in candidates:
        candidates.append("rows256")
    reports = {}
    for mode in candidates:
        stem = f"m{rows}-full-{mode}"
        env = active_env(a, rows, package if mode in SCHEDULES else None)
        try:
            graph = stage(
                stem + "-air",
                [src["air"], micro["layout"], c.sha(HERE / "down_graph.py")],
                lambda d: emit(d, a["desc"], src, rows, mode, micro["layout"]["layout"], full=True),
            )
            model = stage(
                stem + "-atc",
                [
                    graph["air"],
                    graph["payloads"],
                    native["om"],
                    a["atc"],
                    a["providers"][rows],
                    package["binaries"] if mode in SCHEDULES else None,
                ],
                lambda d: full_compile(d, a, rows, graph, env),
            )
            names = stage(
                stem + "-binding",
                [native["dump"], model["dump"], recipe(check_compiled, projection_names, inventory)],
                lambda _: check_compiled(
                    native, model, mode, rows, full=True, pkg=package["root"] if package else None
                ),
            )
            result = stage(
                stem + "-paired",
                [
                    model["om"],
                    native["om"],
                    cases,
                    a["workspace"],
                    a["bridge"],
                    c.sha(HERE / "down_device.py"),
                    c.sha(HERE / "down_bench.py"),
                ],
                lambda d: bench(d, a, {"native": native, mode: model}, cases, timed, 9, env),
            )
            b, v = (result["stats"][k] for k in ("native", mode))
            print(
                f"Full M{rows} {mode}: {len(native['abi']['outputs'])} complete outputs, post-call inputs and "
                f"{len(cases)} snapshots bitwise PASS; P50/P95 {b['p50']:.3f}/{b['p95']:.3f} -> "
                f"{v['p50']:.3f}/{v['p95']:.3f} ms; rounds {[round(x, 4) for x in v['ratios']]}",
                flush=True,
            )
            reports[mode] = result
            if mode in order(result["stats"]):
                return model, dict(selected=mode, tests=reports, names=names)
        except (ValueError, RuntimeError, OSError) as err:
            problems[stem] = str(err)
            print(f"Full M{rows} {mode} unavailable:", err, flush=True)
    return native, dict(selected="native", tests=reports)


def run(out, args, state):
    root = run_path(out.parent, args.from_run, "prefill-four-")
    prev = run_path(out.parent, args.resume, "target-down-") if args.resume else None
    stages = Stages(out, prev if prev and (prev / "stages.json").exists() else None)
    baseline = c.identity(root / "result.json")
    state.update(baseline=baseline, draft_head="original FP16", attempts={}, gears={})

    def stage(name, keys, fn):
        state["phase"] = name
        return stages.run(name, dict(baseline=baseline, inputs=keys), fn)

    a = receiver(out, root)
    state.update(original_plan=a["plan"], runner=a["runner"])
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    tracked = [
        HERE / (OP + ".json"),
        *sorted((HERE / "op_host").glob("*")),
        *sorted((HERE / "op_kernel").glob("*")),
    ]
    try:
        package = stage(
            "down-operator",
            [[c.identity(p) for p in tracked], str(cann)],
            lambda d: wide_package(d, cann, a["env"], sources=HERE, operator=OP),
        )
        for f in package["binaries"]:
            c.verify(f)
    except (ValueError, RuntimeError, OSError) as err:
        state["attempts"]["package"] = str(err)
        package = None
        print("Custom Down package unavailable; continuing with native row schedules:", err, flush=True)
    state["package"] = package
    new = {}
    for m in (512, 256, 128, 64, 16):
        micro = screen(out, a, m, package, stage, state["attempts"])
        new[m], full = qualify(a, m, micro, package, stage, state["attempts"])
        state["gears"][str(m)] = dict(micro=micro, full=full)
        print(f"Selected M{m} Down {full['selected']}", flush=True)
        c.write(
            out / "progress.json",
            dict(status="RUNNING", selection={k: g["full"]["selected"] for k, g in state["gears"].items()}),
        )
    chosen = [m for m in new if new[m]["om"] != a["models"][m]["om"]]
    if not chosen:
        return "NO_QUALIFIED_DOWN_SPEEDUP" if not state["attempts"] else "NO_QUALIFIED_DOWN_WITH_EXCLUSIONS"

    before_pool = identities({g: a["models"][int(g)] for g in ROLES})[1]
    final = stage(
        "plan",
        [a["plan"], {str(m): [v["om"], v.get("weights", [])] for m, v in new.items()}, recipe(write_plan)],
        lambda d: write_plan(d, a, new),
    )
    state.update(candidate=final["plan"], weights=dict(before=before_pool, after=final["inventory"]))
    print(
        "Four-gear weight union MiB",
        round(before_pool["union_bytes"] / 2**20, 3),
        "->",
        round(final["inventory"]["union_bytes"] / 2**20, 3),
        flush=True,
    )
    hist = stage("inputs", [a["history"]["batch"], recipe(prompts)], lambda d: prompts(d, a["history"]))
    env = dict(a["env"])
    if package:
        env["ASCEND_CUSTOM_OPP_PATH"] = package["root"] + os.pathsep + env["ASCEND_CUSTOM_OPP_PATH"]
    caps, plans = {}, {}
    for label in ("before", "down", "after"):
        pl = final["plan"] if label == "down" else a["plan"]
        models = new if label == "down" else a["models"]
        caps[label] = stage(
            "generation-" + label,
            [pl, a["runner"], a["control"]["command"], hist["batch"], recipe(generate)],
            lambda d: generate(d, a, hist, pl, models, env if label == "down" else a["env"]),
        )
        plans[label] = pl
    state["captures"] = caps
    result = stage(
        "comparison",
        [[v["index"] for v in caps.values()], hist["batch"], plans, c.sha(HERE / "down_bench.py")],
        lambda d: compare(d, a, hist, caps, plans),
    )
    state["comparison"] = result
    for group in ("all20", "short", "long", "probe128", "probe256"):
        for mode in plans:
            s = result["groups"][group][mode]
            print(
                f"E2E {group} {mode}: {s['generation_tok_s']:.3f} tok/s, mean/P95 "
                f"{s['total']['mean_ms']:.2f}/{s['total']['p95_ms']:.2f} ms, prefill/decode "
                f"{s['prefill']['mean_ms']:.2f}/{s['decode']['mean_ms']:.2f} ms, tokens/stops "
                f"{s['token_matches']}/{s['requests']}, traces {s['trace_matches']}/{s['requests']}",
                flush=True,
            )
    print(
        "FP16 control vs archive",
        result["original_fp16_prompts"],
        "/20; prefix and full-tail replay",
        [caps[k]["prefix_matched"] for k in plans],
        "ready HBM MiB",
        [round(caps[k]["load_mib"], 2) for k in plans],
        flush=True,
    )
    state["profiles"] = {}
    try:
        tool = bind_msprof(out, cann, env)
        for m in chosen:
            trial = state["gears"][str(m)]["full"]
            times = {}
            for label, model in (("native", a["models"][m]), ("down", new[m])):
                names = projection_names(inventory(model)) if label == "native" else trial["names"]
                case = a["cases"][m][a["timed"][m]]
                times[label] = stage(
                    f"profile-m{m}-" + label,
                    [
                        model["om"],
                        names,
                        case,
                        tool["file"],
                        a["bridge"],
                        c.sha(HERE / "down_bench.py"),
                        c.sha(HERE / "down_device.py"),
                    ],
                    lambda d: profile(
                        d, a, model, names, case, active_env(a, m, package if label == "down" else None), tool
                    ),
                )
            print(
                f"msprof M{m} 32-layer Down {times['native']['task_ms']:.3f} -> {times['down']['task_ms']:.3f} ms",
                flush=True,
            )
            state["profiles"][str(m)] = times
    except (ValueError, RuntimeError, OSError) as err:
        state["profile_error"] = str(err)
        print("Profile incomplete", err, flush=True)
    return "MEASURED_TARGET_DOWN_EXACT" if result["exact"] else "MEASURED_TARGET_DOWN_WITH_DIFFERENCES"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", default="prefill-four-Rvoa5Q")
    parser.add_argument("--resume")
    args = parser.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {}
    try:
        with (out.parent / ".draft-head-full-device0.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Waiting for the active experiment on device 0", flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            lock.truncate()
            lock.write(str(out) + "\n")
            lock.flush()
            state["status"] = run(out, args, state)
    except Exception as err:
        state.update(status="FAILED", error=str(err))
        traceback.print_exc()
    c.write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] == "FAILED")
