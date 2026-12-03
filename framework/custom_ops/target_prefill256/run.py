"""Measure a wide Target Prefill against the preceding physical width on the same K15 receiver."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target_prefill128"))
from wide_graph import OP, QUAD, STREAM, c, export, require
from experiment128 import audit, check_blocks, compile_body, wide_package
from measure128 import batch, compare, extend_plan, profile_tasks, residents
from experiment import Stages
from package import command
from measure import launch, runner
from panel_profiler import bind_msprof
from probe_dynamic import add_provider
from run_q import run_path
from run_workspace import archive_inputs, memory
from targets import receiver_env
from winners import REPO

HERE = Path(__file__).resolve().parent
WIDE = HERE.parent / "target_prefill128"


def build_replay_runner(folder, source, cann, env):
    build = folder / "build"
    command(
        ["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DCANN_ROOT=" + str(cann)],
        folder / "configure.log",
        env,
        folder,
    )
    command(
        ["cmake", "--build", build, "--target", "ac_om_runner", "--parallel", "2"],
        folder / "build.log",
        env,
        folder,
    )
    return c.identity(build / "ac_om_runner")


def run(out, args, state):
    width = getattr(args, "rows", 256)
    require(width in (256, 512), "unsupported benchmark width")
    previous_width = width // 2
    gate_op = STREAM if width == 512 else QUAD
    previous_op = QUAD if width == 512 else OP
    sources = HERE.parent / "target_prefill512" if width == 512 else HERE
    base = run_path(out.parent, args.from_run, f"target-prefill{previous_width}-")
    original = c.read(base / "result.json")
    require(
        original["mode"] == f"M{previous_width}"
        and original["status"] in ("MEASURED_AND_PROFILED", "MEASURED_PROFILE_INCOMPLETE")
        and original["max_draft_tokens"] == 15
        and original["same_workload"]
        and original["token_matches"] == original["round_matches"] == original["measurements"] == 60,
        f"select the measured, output-matched M{previous_width} K15 run",
    )
    prior = Stages(out, base)
    atc_receipt = prior.completed("atc")
    old = atc_receipt["result"]
    require(old["om"] == original["model"], f"different measured M{previous_width} body")
    _, atc_record, binding, prior_panel = atc_receipt["contract"]["inputs"]
    raw_runner = prior.completed("blocks")["contract"]["inputs"][3]
    old_plan = original["plan"]
    control = {}
    for group in ("long", "short"):
        cap = prior.completed("generation-" + group)["result"]
        require(
            all(cap[k] == original["captures"][group][k] for k in ("index", "reports", "command")),
            f"different M{previous_width} cohort: " + group,
        )
        control[group] = cap
    gate_root = c.verify(original["baseline"]).parent
    panel_roots = [prior_panel]
    if width == 512:
        m128 = c.read(gate_root / "result.json")
        earlier_atc = Stages(out, gate_root).completed("atc")
        _, earlier_tool, earlier_binding, paired_panel = earlier_atc["contract"]["inputs"]
        require(
            earlier_atc["result"]["om"] == m128["model"]
            and earlier_tool == atc_record
            and earlier_binding == binding,
            "M256 and M128 receiver provider receipts differ",
        )
        panel_roots.append(paired_panel)
        gate_root = c.verify(m128["baseline"]).parent
    gate = c.read(gate_root / "result.json")
    gate_stages = Stages(out, gate_root)
    source = gate_stages.completed("air-body")["result"]
    panels = gate_stages.completed("panels-verify")["result"]
    all20 = gate_stages.completed("generation")["result"]
    require(
        all20["index"] == gate["capture"]
        and len(panels) == 32
        and gate["variants"]["verify"] == "pack128-prefetch",
        "different Gate/Up feature or weight archive",
    )
    history = archive_inputs(out, all20, gate["plan"])
    desc = c.identity(out / "cann-ge.desc")
    require(desc["sha256"] == c.sha(base / "cann-ge.desc"), "different CANN GE schema")
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    dynamic = c.verify(binding["script"]).parents[1]
    env, proof = add_provider(
        receiver_env(cann, os.environ, [Path(p) for p in binding["order"] if Path(p) != dynamic]), dynamic
    )
    atc = c.verify(atc_record)
    require(
        proof == binding and atc == Path(shutil.which("atc", path=env["PATH"])).resolve(),
        "different CANN or native providers",
    )
    old_env = dict(env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([*panel_roots, env["ASCEND_CUSTOM_OPP_PATH"]]))
    earlier = run_path(out.parent, args.resume, f"target-prefill{width}-") if args.resume else None
    stages = Stages(out, earlier)
    state.update(baseline=c.identity(base / "result.json"), max_draft_tokens=15, formal_control_runs=0)

    def stage(name, key, fn):
        state["phase"] = name
        return stages.run(name, dict(baseline=state["baseline"], inputs=key), fn)

    timed_runner = None
    if width == 512:
        replay_source = REPO / "framework/custom_ops/draft_ac/test"
        replay_deps = [
            replay_source / "runner.cpp",
            replay_source / "CMakeLists.txt",
            REPO / "framework/custom_ops/draft_quant/test/runner_common.h",
        ]
        timed_runner = c.verify(
            stage(
                "timed-replay-runner",
                [c.identity(p) for p in replay_deps],
                lambda d: build_replay_runner(d, replay_source, cann, old_env),
            )
        )

    def build(quad_gate):
        suffix = "" if quad_gate else f"-split{previous_width}"
        air = stage(
            "air" + suffix,
            [
                source["air"],
                source["payloads"],
                panels,
                desc["sha256"],
                quad_gate,
                c.sha(WIDE / "wide_graph.py"),
            ],
            lambda d: export(d, desc, source, panels, wide_gate=quad_gate, pages=width // 64),
        )
        panel, active = prior_panel, old_env
        if quad_gate:
            files = [
                sources / (gate_op + ".json"),
                *sorted((sources / "op_host").glob("*")),
                *sorted((sources / "op_kernel").glob("*")),
            ]
            pkg = stage(
                "quad-package",
                [c.identity(p) for p in files if p.is_file()] + [c.sha(WIDE / "experiment128.py")],
                lambda d: wide_package(d, cann, old_env, sources=sources, operator=gate_op),
            )
            c.verify_tree(pkg["binaries"])
            panel = pkg["root"]
            active = dict(
                old_env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([panel, old_env["ASCEND_CUSTOM_OPP_PATH"]])
            )
        model = stage(
            "atc" + suffix, [air, atc_record, binding, panel], lambda d: compile_body(d, air, atc, active)
        )
        return model, Path(panel).resolve(), active

    tokens = next(p["tokens"] for p in history["prompts"] if p["group"] == "long")

    def checked(quad_gate):
        model, panel, active = build(quad_gate)
        inventory = audit(old, model, panel, quad_gate, width=width)
        samples = stage(
            "blocks" if quad_gate else f"blocks-split{previous_width}",
            [old["om"], model["om"], tokens, raw_runner, c.sha(WIDE / "experiment128.py")]
            + ([c.identity(timed_runner)] if timed_runner else []),
            lambda d: check_blocks(
                d,
                c.verify(raw_runner),
                old,
                model,
                tokens,
                old_env,
                active,
                width=width,
                timed_runner=timed_runner,
            ),
        )
        return model, active, inventory, samples

    quad_gate = not args.split_gate
    try:
        model, active, inventory, samples = checked(quad_gate)
    except RuntimeError as error:
        failed_candidate = state["phase"] in ("quad-package", "atc") or (
            state["phase"] == "blocks" and "/wide/capture.log" in str(error)
        )
        if not quad_gate or not failed_candidate:
            raise
        state["quad_build_error"] = str(error)
        print(
            f"M{width} Gate/Up unavailable; checking two M{previous_width} Gate/Up tasks per layer:",
            error,
            flush=True,
        )
        quad_gate = False
        model, active, inventory, samples = checked(False)
    if quad_gate and not all(x["matched"] for x in samples):
        state["quad_state_difference"] = dict(om=model["om"], compiled=inventory, blocks=samples)
        print(
            f"M{width} Gate/Up state differences; checking the same graph with two M{previous_width} Gate/Up tasks per layer",
            flush=True,
        )
        quad_gate = False
        model, active, inventory, samples = checked(False)
    if width == 512 and quad_gate and all(x["matched"] for x in samples):
        replay = samples[0]["replay_ms"]
        # One percent over all 60 requests, with exactly the archived token yield.
        calls = 3 * sum(((len(p["tokens"]) + 63) // 64) // 8 for p in history["prompts"])
        require(calls > 0, "the archived suite does not exercise the M512 gear")
        budget = (
            original["groups"]["all"]["candidate"]["total"]["mean_ms"]
            * original["measurements"]
            / (101 * calls)
        )
        if replay["reference_mean"] - replay["candidate_mean"] < budget:
            state["stream_screen"] = dict(om=model["om"], replay_ms=replay, required_saving_for_1pct=budget)
            print(f"Comparing the split Gate/Up schedule; replay saving below {budget:.3f} ms", flush=True)
            try:
                other, other_env, other_inventory, other_samples = checked(False)
                other_replay = other_samples[0]["replay_ms"]
                state["split_screen"] = dict(
                    om=other["om"], replay_ms=other_replay, matched=all(x["matched"] for x in other_samples)
                )
                if (
                    state["split_screen"]["matched"]
                    and other_replay["candidate_mean"] / other_replay["reference_mean"]
                    < replay["candidate_mean"] / replay["reference_mean"]
                ):
                    quad_gate = False
                    model, active, inventory, samples = other, other_env, other_inventory, other_samples
            except (RuntimeError, ValueError, OSError) as error:
                state["split_screen_error"] = str(error)
                print("Split schedule unavailable; measuring the checked streamed graph:", error, flush=True)
    state.update(
        mode=f"M{width}" if quad_gate else f"M{width}-with-M{previous_width}-GateUp",
        model=model["om"],
        compiled=inventory,
        blocks=samples,
    )
    print("Generation candidate", state["mode"], flush=True)
    plan = stage(
        "plan", [old_plan, model["om"], model["abi"]], lambda d: extend_plan(d, old_plan, model, width)
    )
    state["plan"] = plan
    cpp = REPO / "framework/runtime/cpp"
    src = [
        cpp / "CMakeLists.txt",
        *sorted((cpp / "include").rglob("*.hpp")),
        *sorted((cpp / "src").glob("*.cpp")),
    ]
    exe = stage(
        "runner",
        [original["runner"], [c.identity(p) for p in src]],
        lambda d: runner(d, original, cann, active, rebuild=True),
    )
    state["runner"] = exe["file"]
    caps = {}
    for group in ("long", "short"):
        sub = batch(out, history, group)
        cmd = c.read(c.verify(control[group]["command"]))
        require(
            cmd[0] == str(c.verify(original["runner"]))
            and cmd[cmd.index("--max-draft-tokens") + 1] == "15"
            and cmd[cmd.index("--prompt-batch-sha256") + 1] == sub["batch"]["sha256"],
            "wrong archived K15 cohort",
        )
        for flag, key in (("--model", "path"), ("--model-sha256", "sha256")):
            i = cmd.index(flag) + 1
            require(cmd[i] == old_plan[key], f"different M{previous_width} plan argument")
            cmd[i] = plan[key]
        count = residents(sub["prompts"], width)
        print(
            f"{group}: {len(sub['prompts'])} prompts, {count} resident OMs, K15, 1 warmup + 3 measurements",
            flush=True,
        )
        cap = stage(
            "generation-" + group,
            [sub["batch"]["sha256"], cmd, exe["file"], plan],
            lambda d: launch(d, sub, plan, exe, active, reference_command=cmd),
        )
        caps[group] = dict(cap, residents=count, allocation=memory(cap, True, model_count=count))
        print(
            f"{group} shared workspace {original['captures'][group]['allocation']['shared_bytes']} -> {caps[group]['allocation']['shared_bytes']} bytes",
            flush=True,
        )
    state["captures"] = caps
    control_files = {name: v for cap in control.values() for name, v in cap["reports"].items()}
    metrics = stage(
        "comparison",
        [
            [x["index"] for x in control.values()],
            [x["index"] for x in caps.values()],
            c.sha(WIDE / "measure128.py"),
        ],
        lambda d: compare(
            d, history, dict(reports=control_files), caps, old_plan, plan, original["groups"], width=width
        ),
    )
    state.update(metrics)
    matched = (
        all(x["matched"] for x in samples)
        and metrics["same_workload"]
        and metrics["round_matches"] == metrics["token_matches"] == 60
    )
    try:
        cli = bind_msprof(out, cann, active)
        case = c.verify(samples[0]["capture"]).parents[2]
        profiles = {}
        for label, m, e, ws, gates, op in (
            ("left", old, old_env, original["captures"]["long"]["allocation"]["shared_bytes"], 32, previous_op),
            (
                "right",
                old,
                old_env,
                original["captures"]["long"]["allocation"]["shared_bytes"],
                32,
                previous_op,
            ),
            (
                "wide",
                model,
                active,
                caps["long"]["allocation"]["shared_bytes"],
                32 if quad_gate else 64,
                gate_op if quad_gate else previous_op,
            ),
        ):
            profiles[label] = stage(
                "profile-" + label,
                [m["om"], samples[0]["capture"], label, cli["file"], ws, op, c.sha(WIDE / "measure128.py")],
                lambda d: profile_tasks(
                    d,
                    case / label,
                    c.verify(raw_runner),
                    m,
                    e,
                    cli,
                    ws,
                    label,
                    gates,
                    panel_op=op,
                    timed_reference=bool(timed_runner),
                ),
            )
        state["profiles"] = profiles

        def families(labels):
            sums = Counter()
            for key in labels:
                for kind, ms in profiles[key]["task_ms"].items():
                    sums["Gate/Up" if kind in (OP, QUAD, STREAM) else kind] += ms
            return sums

        a, b = families(("left", "right")), families(("wide",))
        for k in sorted(a.keys() | b.keys()):
            print(f"msprof 2xM{previous_width} -> M{width} {k}: {a[k]:.3f} -> {b[k]:.3f} ms", flush=True)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        state["profile_error"] = str(error)
        print("Generation measured; profile unresolved:", error, flush=True)
        return "MEASURED_PROFILE_INCOMPLETE" if matched else "MEASURED_WITH_DIFFERENCES"
    return "MEASURED_AND_PROFILED" if matched else "MEASURED_WITH_DIFFERENCES"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--rows", type=int, choices=(256, 512), default=256)
    p.add_argument("--resume")
    p.add_argument(
        "--split-gate",
        action="store_true",
        help="use wide native projections and two Gate/Up calls at the preceding width",
    )
    args = p.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {"status": "RUNNING"}
    try:
        state["status"] = run(out, args, state)
    except Exception as error:
        state.update(status="FAILED", error=str(error))
        traceback.print_exc()
    c.write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] == "FAILED")
