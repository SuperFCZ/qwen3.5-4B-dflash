"""Measure long-prompt Target Prefill at 128 physical rows on the K15 Gate/Up receiver."""

import argparse
import os
from pathlib import Path
import shutil
import traceback

from wide_graph import c, export, require
from experiment128 import PAIR, audit, check_blocks, compile_body, wide_package
from measure128 import batch, compare, extend_plan, profile_tasks, residents
from experiment import Stages
from measure import launch, runner
from panel_profiler import bind_msprof
from probe_dynamic import add_provider
from run_q import run_path
from run_workspace import archive_inputs, memory
from targets import receiver_env
from winners import REPO

HERE = Path(__file__).resolve().parent


def schema_key(stages, stage_name, descriptor):
    # Older receipts included the new run's absolute schema path. Retain the
    # old encoding only when its verified receipt identifies the same bytes.
    if stage_name in stages.previous:
        old = stages.completed(stage_name)["contract"]["inputs"][4]
        if isinstance(old, dict) and all(old.get(k) == descriptor[k] for k in ("bytes", "sha256")):
            return old
    return descriptor["sha256"]


def run(out, args, result):
    base = run_path(out.parent, args.from_run, "target-gate-up-e2e-")
    original = c.read(base / "result.json")
    require(
        original["status"] in ("MEASURED_AND_PROFILED", "MEASURED_PROFILE_INCOMPLETE")
        and original["same_workload"]
        and original["token_matches"] == original["round_matches"] == 60,
        "select the matched 32-layer Gate/Up receiver",
    )
    prior = Stages(out, base)
    control = prior.completed("generation")["result"]
    source = prior.completed("air-body")["result"]
    rec = prior.completed("atc-body")
    old = rec["result"]
    require(
        control["index"] == original["capture"]
        and old["om"] == original["models"]["body"]
        and source["air"] == rec["contract"]["inputs"][0]
        and source["abi"] == old["abi"],
        "source Prefill AIR or archived batch differs",
    )
    conv = c.read(c.verify(original["baseline"]))
    split = Stages(out, c.verify(conv["baseline"]).parent)
    raw_runner = split.completed("runners")["result"]["ac_om_runner"]
    history = archive_inputs(out, control, original["plan"])
    desc = c.identity(out / "cann-ge.desc")
    require(desc["sha256"] == c.sha(base / "cann-ge.desc"), "CANN descriptor differs")
    binding, old_panel, atc_record = rec["contract"]["inputs"][3:6]
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    dynamic = c.verify(binding["script"]).parents[1]
    env, actual = add_provider(
        receiver_env(cann, os.environ, [Path(p) for p in binding["order"] if Path(p) != dynamic]), dynamic
    )
    require(binding == actual, "different native receiver providers")
    atc = c.verify(atc_record)
    require(atc == Path(shutil.which("atc", path=env["PATH"])).resolve(), "different active ATC")
    old_env = dict(env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([old_panel, env["ASCEND_CUSTOM_OPP_PATH"]]))
    previous = run_path(out.parent, args.resume, "target-prefill128-") if args.resume else None
    stages = Stages(out, previous)
    baseline = c.identity(base / "result.json")
    result.update(
        baseline=baseline,
        max_draft_tokens=15,
        formal_control_runs=0,
        mode="M128" if not args.split_gate else "M128-with-M64-GateUp",
    )

    def stage(name, inputs, fn):
        result["phase"] = name
        return stages.run(name, dict(baseline=baseline, inputs=inputs), fn)

    def build(wide_gate):
        suffix = "" if wide_gate else "-split-gate"
        panels = prior.completed("panels-verify")["result"] if wide_gate else {}
        if wide_gate:
            require(
                len(panels) == 32 and original["variants"]["verify"] == "pack128-prefetch",
                "expected the measured N128 weights",
            )
        air = stage(
            "air" + suffix,
            [
                source["air"],
                source["payloads"],
                panels,
                wide_gate,
                schema_key(stages, "air" + suffix, desc),
                c.sha(HERE / "wide_graph.py"),
            ],
            lambda d: export(d, desc, source, panels, wide_gate=wide_gate),
        )
        panel = old_panel
        if wide_gate:
            files = [
                PAIR / "TargetGateUpPanel.json",
                *sorted((PAIR / "op_host").glob("*")),
                *sorted((PAIR / "op_kernel").glob("*")),
            ]
            pkg = stage(
                "panel-package",
                [c.identity(p) for p in files if p.is_file()] + [c.sha(HERE / "experiment128.py")],
                lambda d: wide_package(d, cann, env),
            )
            c.verify_tree(pkg["binaries"])
            panel = pkg["root"]
        active = dict(env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([panel, env["ASCEND_CUSTOM_OPP_PATH"]]))
        model = stage(
            "atc" + suffix, [air, atc_record, binding, panel], lambda d: compile_body(d, air, atc, active)
        )
        return model, panel, active

    wide_gate = not args.split_gate
    try:
        model, panel, active = build(wide_gate)
    except RuntimeError as error:
        if not wide_gate or result["phase"] not in ("atc", "panel-package"):
            raise
        result["wide_build_error"] = str(error)
        result["mode"] = "M128-with-M64-GateUp"
        print(
            "M128 Gate/Up build unavailable; trying native M128 projections with M64 Gate/Up:",
            error,
            flush=True,
        )
        wide_gate = False
        model, panel, active = build(False)
    result["model"] = model["om"]
    result["compiled"] = audit(old, model, Path(panel).resolve(), wide_gate)
    plan = stage(
        "plan", [original["plan"], model["om"], model["abi"]], lambda d: extend_plan(d, original["plan"], model)
    )
    result["plan"] = plan
    long_prompt = next(p["tokens"] for p in history["prompts"] if p["group"] == "long")
    samples = stage(
        "blocks",
        [old["om"], model["om"], long_prompt[:193], raw_runner, c.sha(HERE / "experiment128.py")],
        lambda d: check_blocks(d, c.verify(raw_runner), old, model, long_prompt, old_env, active),
    )
    result["blocks"] = samples
    cpp = REPO / "framework/runtime/cpp"
    code = [
        cpp / "CMakeLists.txt",
        *sorted((cpp / "include").rglob("*.hpp")),
        *sorted((cpp / "src").glob("*.cpp")),
    ]
    exe = stage(
        "runner",
        [original["runner"], [c.identity(p) for p in code]],
        lambda d: runner(d, original, cann, active, rebuild=True),
    )
    result["runner"] = exe["file"]
    caps = {}
    for group in ("long", "short"):
        sub = batch(out, history, group)
        cmd = c.read(c.verify(control["command"]))
        require(cmd[0] == str(c.verify(original["runner"])), "different archived runner")
        for flag, before, after in (
            ("--model", original["plan"]["path"], plan["path"]),
            ("--model-sha256", original["plan"]["sha256"], plan["sha256"]),
            ("--prompt-batch-sha256", history["batch"]["sha256"], sub["batch"]["sha256"]),
        ):
            i = cmd.index(flag) + 1
            require(cmd[i] == before, "unexpected control argument " + flag)
            cmd[i] = after
        count = residents(sub["prompts"])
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
            f"{group} shared workspace {original['workspace']['shared_bytes']} -> {caps[group]['allocation']['shared_bytes']} bytes",
            flush=True,
        )
    result["captures"] = caps
    metrics = stage(
        "comparison",
        [control["index"], [v["index"] for v in caps.values()], c.sha(HERE / "measure128.py")],
        lambda d: compare(d, history, control, caps, original["plan"], plan, original["groups"]),
    )
    result.update(metrics)
    matched = (
        all(r["matched"] for r in samples)
        and metrics["same_workload"]
        and metrics["token_matches"] == metrics["round_matches"] == 60
    )
    # Profile the two baseline pages and the corresponding wide invocation outside the timed cohort.
    try:
        tool = bind_msprof(out, cann, active)
        case = c.verify(samples[0]["capture"]).parents[2]
        profiles = {}
        for label, m, e, ws, gates in (
            ("left", old, old_env, original["workspace"]["shared_bytes"], 32),
            ("right", old, old_env, original["workspace"]["shared_bytes"], 32),
            ("wide", model, active, caps["long"]["allocation"]["shared_bytes"], 32 if wide_gate else 64),
        ):
            profiles[label] = stage(
                "profile-" + label,
                [m["om"], samples[0]["capture"], label, tool["file"], ws, c.sha(HERE / "measure128.py")],
                lambda d: profile_tasks(d, case / label, c.verify(raw_runner), m, e, tool, ws, label, gates),
            )
        result["profiles"] = profiles
        kinds = set().union(*(v["task_ms"] for v in profiles.values()))
        for k in sorted(kinds):
            before = sum(profiles[v]["task_ms"].get(k, 0) for v in ("left", "right"))
            print(
                f"msprof 2xM64 -> M128 {k}: {before:.3f} -> {profiles['wide']['task_ms'].get(k, 0):.3f} ms",
                flush=True,
            )
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        result["profile_error"] = str(error)
        print("Generation measured; profile unresolved:", error, flush=True)
        return "MEASURED_PROFILE_INCOMPLETE" if matched else "MEASURED_WITH_DIFFERENCES"
    return "MEASURED_AND_PROFILED" if matched else "MEASURED_WITH_DIFFERENCES"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--resume")
    p.add_argument(
        "--split-gate",
        action="store_true",
        help="keep two existing M64 Gate/Up tasks per layer; native projections still use M128",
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
