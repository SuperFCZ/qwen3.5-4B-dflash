"""Measure actual device residency and bitwise alternating M256/M512 Prefill replays."""

import argparse
import hashlib
import inspect
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback

from graphs import c, compile_graph, require, shared_bytes
from conv_window_check import archived
from experiment import Stages
from experiment128 import audit
from probe_dynamic import add_provider
from run_q import run_path
from targets import receiver_env

HERE = Path(__file__).resolve().parent
GEARS = ("256", "512")


def stats(v):
    require(v and all(math.isfinite(t) and t > 0 for t in v), "invalid Execute+Sync samples")
    return dict(n=len(v), p50=statistics.median(v), p95=sorted(v)[math.ceil(0.95 * len(v)) - 1])


def controls(out, base):
    root = c.read(base / "result.json")
    small = c.verify(root["baseline"]).parent
    records = {"256": small, "512": base}
    stock, source, panels = {}, {}, []
    previous = None
    for gear, folder in records.items():
        report = c.read(folder / "result.json")
        require(
            report["mode"] == "M" + gear
            and report["same_workload"]
            and report["token_matches"] == report["round_matches"] == 60
            and report["status"] == "MEASURED_AND_PROFILED",
            "wrong Prefill control: " + str(folder),
        )
        rec = Stages(out, folder).completed("atc")
        graph, atc, binding, panel = rec["contract"]["inputs"]
        stock[gear], source[gear] = rec["result"], graph
        require(
            report["model"] == stock[gear]["om"] and stock[gear]["abi"] == graph["abi"],
            "archived OM and AIR receipt differ: M" + gear,
        )
        require(previous is None or previous == (atc, binding), "different ATC/native provider order")
        previous = (atc, binding)
        panels.append(panel)
    m128 = c.verify(c.read(small / "result.json")["baseline"]).parent
    panels.insert(0, Stages(out, m128).completed("atc")["contract"]["inputs"][-1])
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    dynamic = c.verify(binding["script"]).parents[1]
    env, actual = add_provider(
        receiver_env(cann, os.environ, [Path(p) for p in binding["order"] if Path(p) != dynamic]), dynamic
    )
    require(
        binding == actual and c.verify(atc) == Path(shutil.which("atc", path=env["PATH"])).resolve(),
        "different native provider or ATC",
    )
    env["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([*reversed(panels), env["ASCEND_CUSTOM_OPP_PATH"]])
    captures = Stages(out, base).completed("blocks")["result"]
    require(
        captures == root["blocks"] and len(captures) >= 2 and all(x["matched"] for x in captures),
        "need checked full and tail blocks from the streamed M512 run",
    )
    return root, stock, source, dict(zip(GEARS, panels[1:], strict=True)), atc, env


def samples(records, stock):
    cases, pairs, previous_left = {}, [], {}
    timer = {"256": [], "512": []}
    for rec in records:
        start, rows = rec["start"], rec["valid"]
        root = c.verify(rec["capture"]).parents[2]
        labels = {}
        for part, gear in (("left", "256"), ("right", "256"), ("wide", "512")):
            if part == "left" and not (root / part).is_dir():
                labels[part] = previous_left[start]
                continue
            key = f"p{start}r{rows}-{part}"
            full = start == 0 and rows == 512
            archived_case = archived(root / part, stock[gear]["abi"], timed=full)
            expected_states = {
                x["name"] for x in stock[gear]["abi"]["inputs"] if x["name"].endswith(("_key", "_value"))
            }
            require(
                len(archived_case["golden"]) == (69 if gear == "256" else 73)
                and set(archived_case["mutations"]) <= expected_states
                and (not full or len(archived_case["mutations"]) == 16),
                "unexpected archived outputs or mutable inputs: " + key,
            )
            if full:
                ms = c.read(root / part / "case/execution.json")["timing"]["execute_sync"]["samples_ms"]
                require(ms == rec["replay_ms"]["samples"][part] and len(ms) == 10, "wrong guarded time series")
                timer[gear].extend(ms)
            cases[key] = dict(archived_case, gear=gear, timed=full)
            labels[part] = key
        previous_left[start] = labels["left"]
        pairs.extend([[labels[part], labels["wide"]] for part in ("left", "right")])
    require(
        {k: len(t) for k, t in timer.items()} == {"256": 20, "512": 10},
        "expected exactly one full eight-page snapshot",
    )
    return dict(cases=cases, pairs=pairs, archived={g: stats(v) for g, v in timer.items()})


def build_bridge(d, cann, env):
    compiler = shutil.which("c++", path=env["PATH"])
    require(compiler, "missing C++ compiler")
    lib = next(
        p
        for p in [cann / "lib64", cann / "aarch64-linux/lib64", cann / "x86_64-linux/lib64"]
        if (p / "libascendcl.so").is_file()
    )
    args = [
        compiler,
        "-std=c++17",
        "-shared",
        "-O2",
        "-fPIC",
        "-I" + str(cann / "include"),
        str(HERE / "acl_bridge.cpp"),
        "-L" + str(lib),
        "-Wl,-rpath," + str(lib),
        "-lascendcl",
        "-o",
        str(d / "bridge.so"),
    ]
    run_log(args, env, d, "build.log")
    return c.identity(d / "bridge.so")


def run_log(args, env, d, name):
    log = d / name
    with log.open("xb") as f:
        rc = subprocess.run(args, env=env, cwd=d, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 8000))
            print(f.read().decode(errors="replace"), flush=True)
        raise RuntimeError(f"{args[0]} returned {rc}: {log}")


def metrics(row, order, cases):
    snapshots = row["memory"]
    pool = next(
        (
            p
            for p in ("HBM", "DDR")
            if all(r[p]["status"] == 0 and r[p]["total"] > 0 for r in snapshots.values())
        ),
        None,
    )
    require(
        pool and len({r[pool]["total"] for r in snapshots.values()}) == 1, "inconsistent device memory pool"
    )
    f = {k: r[pool]["free"] for k, r in snapshots.items()}
    a, b = order

    def delta(start, end):
        return f[start] - f[end]

    stage = dict(
        new_weights=delta("ready" + a, "weights" + b),
        model=delta("weights" + b, "loaded" + b),
        io=delta("loaded" + b, "io" + b),
        first_use=delta("io" + b, "ready" + b),
    )
    stage.update(
        second_at_load=delta("ready" + a, "loaded" + b),
        second_with_io=delta("ready" + a, "io" + b),
        second_ready=delta("ready" + a, "ready" + b),
        both_ready=delta("initial", "ready" + b),
        post_alternation=delta("initial", "after_alternation"),
        release_drift=delta("initial", "after_release"),
    )
    times = {
        g: [t for name, ts in row["measured"].items() if cases[name]["gear"] == g for t in ts] for g in GEARS
    }
    require(
        set(row["checks"]) == set(cases)
        and all(n >= 2 for n in row["checks"].values())
        and all(cases[n]["gear"] == b for n in row["survivors"])
        and set(row["survivors"]) == {n for n, v in cases.items() if v["gear"] == b}
        and set(row["measured"]) == {n for n, v in cases.items() if v["timed"]},
        "incomplete alternating replay",
    )
    return dict(
        pool=pool,
        bytes=stage,
        ms={g: stats(ts) for g, ts in times.items()},
        per_case={k: stats(ts) for k, ts in row["measured"].items()},
    )


def run(out, args, state):
    base = run_path(out.parent, args.from_run, "target-prefill512-")
    baseline = c.identity(base / "result.json")
    root, stock, sources, panels, atc, env = controls(out, base)
    desc = c.identity(base / "cann-ge.desc")
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    prior = run_path(out.parent, args.resume, "prefill-weights-") if args.resume else None
    stages = Stages(out, prior)
    state.update(baseline=baseline, plan=root["plan"])

    def stage(name, inputs, fn):
        state["phase"] = name
        return stages.run(name, dict(baseline=baseline, inputs=inputs), fn)

    bridge = stage(
        "bridge",
        [
            c.identity(HERE / "acl_bridge.cpp"),
            c.identity(HERE.parents[1] / "runtime/cpp/include/qwen35_dflash/external_weights.hpp"),
            str(cann),
        ],
        lambda d: build_bridge(d, cann, env),
    )
    archive_recipe = hashlib.sha256(
        (inspect.getsource(samples) + inspect.getsource(archived)).encode()
    ).hexdigest()
    data = stage("archive", [root["blocks"], archive_recipe], lambda d: samples(root["blocks"], stock))
    cases, pairs = data["cases"], data["pairs"]
    if prior is not None:
        c.verify_tree(cases)
    ws = max(
        root["captures"]["long"]["allocation"]["shared_bytes"],
        c.read(c.verify(root["baseline"]))["captures"]["long"]["allocation"]["shared_bytes"],
    )
    common = shared_bytes(sources, "payloads")
    require(common > 0, "archived graph weights have no shared payload")
    state.update(archived=data["archived"], original_common_bytes=common, runs={}, attempts={})
    for gear in GEARS:
        print(
            f"Previous isolated M{gear} guarded P50/P95 {data['archived'][gear]['p50']:.3f}/"
            f"{data['archived'][gear]['p95']:.3f} ms",
            flush=True,
        )

    def measure(method, models, order):
        tag = method + "-" + "-".join(order)
        if tag in state["runs"]:
            return state["runs"][tag]
        small_spec = {
            g: dict(om=m["om"], abi=m["abi"], weights=m.get("weights", [])) for g, m in models.items()
        }
        contract = [small_spec, bridge, c.sha(HERE / "device.py"), stages.refs["archive"], ws, 3, 20]

        def execute(d):
            worker_models = {g: dict(v, om=str(c.verify(v["om"]))) for g, v in small_spec.items()}
            spec = dict(
                bridge=str(c.verify(bridge)),
                workspace=ws,
                method=method,
                order=order,
                models=worker_models,
                cases=cases,
                pairs=pairs,
                warmups=3,
                repetitions=20,
            )
            c.write(d / "spec.json", spec)
            run_log(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(HERE / "device.py"),
                    str(d / "spec.json"),
                    str(d / "raw.json"),
                ],
                env,
                d,
                "device.log",
            )
            return dict(raw=c.identity(d / "raw.json"))

        record = stage(tag, contract, execute)
        row = c.read(c.verify(record["raw"]))
        m = metrics(row, order, cases)
        for gear in GEARS:
            require(m["ms"][gear]["n"] == 40, f"{tag} incomplete M{gear} timing")
        state["runs"][tag] = dict(
            m,
            raw=record["raw"],
            uploaded=row["uploads"],
            query=row["query"],
            workspace=row["workspace"],
            verified_weight_bytes=row["verified_pool_bytes"],
        )
        print(
            f"{tag} {m['pool']} second load / with IO / warmed MiB "
            + " / ".join(
                f"{m['bytes'][k] / 2**20:.2f}" for k in ("second_at_load", "second_with_io", "second_ready")
            )
            + "; alternating M256/M512 P95 ms "
            + " / ".join(f"{m['ms'][g]['p95']:.3f}" for g in GEARS)
            + "; all outputs and post-call inputs bitwise PASS; survivor PASS",
            flush=True,
        )
        return m

    orders = [list(GEARS), list(reversed(GEARS))]
    # Independent original OMs have the same buffers and Execute+Sync schedule as the candidates.
    measure("stock", stock, orders[0])
    tool = c.verify(atc)
    accepted = None
    for method in ("external", "inputs"):
        attempt = state["attempts"][method] = {}
        try:
            models = {}
            for gear in GEARS:
                src = sources[gear]
                candidate = stage(
                    f"{method}-M{gear}",
                    [src, desc, atc, panels[gear], c.sha(HERE / "graphs.py")],
                    lambda d: compile_graph(d, desc, src, method, tool, env),
                )
                audit(stock[gear], candidate, Path(panels[gear]).resolve(), True, width=int(gear))
                models[gear] = candidate
            overlap = shared_bytes(models)
            attempt.update(common_bytes=overlap, models={g: m["om"] for g, m in models.items()})
            print(f"{method} compiled shared bytes {overlap:,}; original AIR common {common:,}", flush=True)
            # Tiny shared graph literals alone are not the Target parameters requested for this experiment.
            require(
                overlap >= 0.95 * common,
                "compiled bindable payloads cover less than 95% of the common AIR bytes",
            )
            for order in orders:
                measure(method, models, order)
            measure("stock", stock, orders[1])
            savings, total_savings = {}, {}
            for order in orders:
                key = "-".join(order)
                orig, replacement = (state["runs"][m + "-" + key] for m in ("stock", method))
                require(orig["pool"] == replacement["pool"], "control used a different memory pool")
                savings[key] = orig["bytes"]["second_ready"] - replacement["bytes"]["second_ready"]
                total_savings[key] = (
                    orig["bytes"]["post_alternation"] - replacement["bytes"]["post_alternation"]
                )
                print(
                    f"M{order[0]} then M{order[1]}: independent -> shared second ready "
                    f"{orig['bytes']['second_ready'] / 2**20:.2f} -> {replacement['bytes']['second_ready'] / 2**20:.2f} MiB; "
                    f"saved {savings[key] / 2**20:.2f} MiB, total resident saving {total_savings[key] / 2**20:.2f} MiB",
                    flush=True,
                )
                for g in GEARS:
                    print(
                        f"  M{g} P95 ms archived {data['archived'][g]['p95']:.3f}, "
                        f"alternating independent {orig['ms'][g]['p95']:.3f}, shared {replacement['ms'][g]['p95']:.3f} "
                        f"(delta {replacement['ms'][g]['p95'] - orig['ms'][g]['p95']:+.3f})",
                        flush=True,
                    )
            attempt["savings_bytes"] = savings
            attempt["total_savings_bytes"] = total_savings
            # With embedded/CANN-private copies, registration and correct outputs alone can give false positives.
            if min(*savings.values(), *total_savings.values()) < 0.9 * overlap:
                attempt["observation"] = "device memory reduction below 90% of common registered bytes"
                print(attempt["observation"], flush=True)
                if method == "external":
                    continue
            else:
                accepted = method
            break
        except (RuntimeError, ValueError, OSError) as error:
            attempt.update(error=str(error), phase=state["phase"])
            print(f"{method} {state['phase']}: {error}", flush=True)
            if method == "inputs":
                raise
    state["selected"] = accepted
    for name, case in cases.items():
        print(
            f"Checked {name} M{case['gear']}: {len(case['golden'])} complete outputs, "
            f"{len(case['mutations'])} mutated reference inputs. All other inputs checked read-only.",
            flush=True,
        )
    return "MEASURED_SHARED" if accepted else "MEASURED_PARTIAL_SHARING"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--resume")
    p.add_argument(
        "--four-gears", action="store_true", help="measure all four shared Prefill bodies in full generation"
    )
    args = p.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {}
    try:
        if args.four_gears:
            from four_gears import run_four

            state["status"] = run_four(out, args, state, controls, run_log)
        else:
            state["status"] = run(out, args, state)
    except Exception as e:
        state.update(status="FAILED", error=str(e))
        traceback.print_exc()
    c.write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] == "FAILED")
