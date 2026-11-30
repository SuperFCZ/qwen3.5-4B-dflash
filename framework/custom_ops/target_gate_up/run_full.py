"""Measure full DFlash generation with the selected Gate/Up kernels in both Target graphs."""

import argparse
import os
from pathlib import Path
import shutil
import traceback

from pair_graph import HERE, c, require
from pair_kernel import VARIANTS
from pair_reference import deployment
from full_graph import export, pack_layers
from full_measure import audit, profile, replay
from conv_window_check import archived, validate_round
from experiment import Stages
from measure import launch
from panel_profiler import bind_msprof
from run_conv_window import replace_models
from run_prefill_head import compile_part
from run_q import run_path
from run_workspace import archive_inputs, compare, memory


def winners(out, sweep, baseline):
    report = c.read(sweep / "result.json")
    require(
        report["status"] == "MEASURED_AND_PROFILED" and report["baseline"] == baseline,
        "single-layer winners must have been measured on this Target",
    )
    stages = Stages(out, sweep)
    package = stages.completed("new-operator")["result"]
    require(
        package == report["package"]
        and package["binaries"]
        and package["implementation"]["sha256"] == c.sha(HERE / "op_kernel/target_gate_up_panel.cpp"),
        "different Gate/Up package or source revision",
    )
    # Only consult the package receipt and its compiled objects on the receiver.
    vendor = Path(package["vendor"]).resolve(strict=True)
    for binary in package["binaries"]:
        path = Path(binary["path"])
        require(path.suffix == ".o" and vendor in path.resolve().parents, "invalid Gate/Up device binary")
        c.verify(binary)
    selected = {}
    for role, variant in (("body", "pack256"), ("verify", "pack128-prefetch")):
        group = report["groups"][role]
        check = stages.completed(f"{role}-check-{variant}")
        width = VARIANTS[variant][0]
        packing = stages.completed(f"{role}-b1-n{width}")
        weights, layouts, tile, _ = packing["contract"]["inputs"]
        require(
            group["timing"]["selected"] == variant
            and group["profiles"][variant]["matched"] == 30
            and check["contract"]["inputs"][0] == group["modes"][variant]
            and check["result"]["ok"]
            and set(check["result"]["executions"]) == {"real", "basis", "stress"}
            and tile == width
            and layouts == group["layouts"] == {"gate": "nz-nk", "up": "nz-nk"}
            and packing["result"] == group["packed_by_width"][str(width)],
            "missing bitwise checks, weight layout, or performance result for " + role,
        )
        selected[role] = dict(name=variant, weights=weights, layouts=layouts, packed=packing["result"])
    return selected, vendor


def run(out, args, state):
    base = run_path(out.parent, args.from_run, "target-conv-window-")
    sweep = run_path(out.parent, args.from_sweep, "target-gate-up-")
    original = c.read(base / "result.json")
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    assets, env = deployment(out, base, cann)
    selected, vendor = winners(out, sweep, assets["baseline"])
    env = dict(env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([str(vendor), env["ASCEND_CUSTOM_OPP_PATH"]]))
    atc = Path(shutil.which("atc", path=env["PATH"])).resolve(strict=True)
    (scatter,) = (p for p in assets["binding"]["order"] if Path(p).name == "customize_scatter")
    desc = c.identity(out / "cann-ge.desc")
    require(desc["sha256"] == c.sha(base / "cann-ge.desc"), "different CANN GE schema")
    previous = Stages(out, base)
    control = previous.completed("generation")["result"]
    old_plan = assets["plan"]
    require(control["index"] == original["capture"], "wrong archived generation")
    history = archive_inputs(out, control, old_plan)
    stages = Stages(out, run_path(out.parent, args.resume, "target-gate-up-e2e-") if args.resume else None)
    state.update(
        baseline=assets["baseline"],
        sweep=c.identity(sweep / "result.json"),
        runner=assets["tools"]["qwen35_dflash_acl_runner"],
        formal_control_runs=0,
    )

    def stage(name, key, action):
        state["phase"] = name
        return stages.run(name, dict(baseline=state["baseline"], sweep=state["sweep"], inputs=key), action)

    models, layers, snapshots = {}, {}, {}
    runner = c.verify(assets["tools"]["ac_om_runner"])
    for role in ("body", "verify"):
        s = previous.completed("air-" + role)["result"]
        ref = assets["models"][role]
        require(ref["air"] == s["air"] and ref["abi"] == s["abi"], "different four-column Target AIR")
        args_old = c.read(Path(ref["om"]["path"]).parent / "atc-command.json")
        old = dict(ref, argv=args_old, source_air=s["air"])
        win = selected[role]
        panels = stage(
            "panels-" + role,
            [s["air"], s["payloads"], win, c.sha(HERE / "pair_kernel.py"), c.sha(HERE / "full_graph.py")],
            lambda d: pack_layers(d, desc, s, win),
        )
        graph = stage(
            "air-" + role,
            [s["air"], desc, panels, win["name"], c.sha(HERE / "pair_graph.py"), c.sha(HERE / "full_graph.py")],
            lambda d: export(d, desc, s, panels, win["name"]),
        )
        model = stage(
            "atc-" + role,
            [graph["air"], graph["payloads"], args_old, assets["binding"], str(vendor), c.identity(atc)],
            lambda d: compile_part(d, role, graph, old, atc, env, scatter),
        )
        models[role], layers[role] = model, graph["layers"]
        state.setdefault("compiled", {})[role] = audit(ref, model, graph["layers"], vendor, role)
        snapshots[role] = archived(Path(ref["input_dir"]).parents[1], ref["abi"])
    state["models"] = {k: v["om"] for k, v in models.items()}
    state["variants"] = {k: v["name"] for k, v in selected.items()}
    validate_round(snapshots, c.read(c.verify(control["reports"]["zh_explain"])))
    # These six baseline captures include the hidden row for the split vocabulary
    # Head, all public outputs, and the cache inputs modified by the original OM.
    boundary = previous.completed("state-check")
    checks_dir = c.verify(previous.refs["state-check"]).parent
    checks = state["checks"] = {}
    replay_code = c.sha(HERE / "full_measure.py")
    for role, name, subdir in (
        ("body", "prefill-64-64", ""),
        ("body", "prefill-128-1", ""),
        ("verify", "verify-1", "candidate"),
        ("verify", "verify-3", "candidate"),
    ):
        require(name in boundary["result"], "missing prior boundary check: " + name)
        sample = archived(checks_dir / name / subdir, models[role]["abi"])
        checks[name] = stage(
            "check-" + name,
            [models[role]["om"], sample, assets["tools"]["ac_om_runner"], replay_code],
            lambda d: replay(d, runner, models[role], sample, env, name),
        )
    for role, sample in snapshots.items():
        checks["first-" + role] = stage(
            "check-first-" + role,
            [models[role]["om"], sample, assets["tools"]["ac_om_runner"], replay_code],
            lambda d: replay(d, runner, models[role], sample, env, "first " + role),
        )
    exact = all(v["matched"] for v in checks.values())
    if not exact:
        print(
            "Target state differences found. Recording generation output and timing for diagnosis.", flush=True
        )

    plan = stage(
        "plan", [old_plan, state["models"]], lambda d: replace_models(d, old_plan, assets["models"], models)
    )
    state["plan"] = plan
    cmd = c.read(c.verify(control["command"]))
    require(cmd[0] == str(c.verify(state["runner"])), "different full-generation executable")
    for flag, key in (("--model", "path"), ("--model-sha256", "sha256")):
        i = cmd.index(flag) + 1
        require(cmd[i] == old_plan[key], "different control plan")
        cmd[i] = plan[key]
    capture = stage(
        "generation",
        [plan, state["runner"], history["batch"]["sha256"], cmd],
        lambda d: launch(d, history, plan, {"file": state["runner"]}, env, reference_command=cmd),
    )
    state["capture"] = capture["index"]
    state["workspace"] = memory(capture, True, model_count=6)
    print(f"Shared workspace {assets['workspace']} -> {state['workspace']['shared_bytes']} bytes", flush=True)
    metrics = stage(
        "comparison",
        [control["index"], capture["index"], plan],
        lambda d: compare(
            d,
            history["prompts"],
            control,
            capture,
            old_plan,
            original["groups"],
            window_plan=plan,
            labels=("gate_up", "conv_window"),
        ),
    )
    state.update(metrics)
    if not (exact and metrics["same_workload"] and metrics["token_matches"] == metrics["round_matches"] == 60):
        return "MEASURED_WITH_DIFFERENCES"
    # Generation timings above are profiler-free. Keep them even if msprof cannot export a trace.
    state["profiles"] = {}
    try:
        cli = bind_msprof(out, cann, env)
        for role in models:
            csv = original["profiles"][role]["candidate"]["csv"]
            state["profiles"][role] = stage(
                "profile-" + role,
                [
                    models[role]["om"],
                    snapshots[role],
                    csv,
                    layers[role],
                    cli["file"],
                    state["workspace"]["shared_bytes"],
                    c.sha(HERE / "full_measure.py"),
                ],
                lambda d: profile(
                    d,
                    runner,
                    models[role],
                    snapshots[role],
                    env,
                    cli,
                    state["workspace"]["shared_bytes"],
                    csv,
                    layers[role],
                    role,
                ),
            )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        state["profile_error"] = str(exc)
        print("Full generation measured; msprof incomplete:", exc, flush=True)
        return "MEASURED_PROFILE_INCOMPLETE"
    if not all(v["replay"]["matched"] for v in state["profiles"].values()):
        return "MEASURED_WITH_DIFFERENCES"
    return "MEASURED_AND_PROFILED"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", required=True)
    parser.add_argument("--from-sweep", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {"status": "RUNNING"}
    try:
        state["status"] = run(out, args, state)
    except Exception as error:
        state.update(status="FAILED", error=str(error))
        traceback.print_exc()
    c.write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] not in ("MEASURED_AND_PROFILED", "MEASURED_PROFILE_INCOMPLETE"))
