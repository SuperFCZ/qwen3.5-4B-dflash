"""Measure four-page Target Prefill against the measured two-page K15 receiver."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target_prefill128"))
from wide_graph import OP, QUAD, c, export, require
from experiment128 import audit, check_blocks, compile_body, wide_package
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
WIDE = HERE.parent / "target_prefill128"


def run(out, args, state):
    base = run_path(out.parent, args.from_run, "target-prefill128-")
    original = c.read(base / "result.json")
    require(
        original["mode"] == "M128"
        and original["status"] in ("MEASURED_AND_PROFILED", "MEASURED_PROFILE_INCOMPLETE")
        and original["max_draft_tokens"] == 15
        and original["same_workload"]
        and original["token_matches"] == original["round_matches"] == original["measurements"] == 60,
        "select the measured, output-matched M128 K15 run",
    )
    m128 = Stages(out, base)
    atc128 = m128.completed("atc")
    old = atc128["result"]
    require(old["om"] == original["model"], "different measured M128 body")
    _, atc_record, binding, prior_panel = atc128["contract"]["inputs"]
    raw_runner = m128.completed("blocks")["contract"]["inputs"][3]
    old_plan = original["plan"]
    control = {}
    for group in ("long", "short"):
        cap = m128.completed("generation-" + group)["result"]
        require(
            all(cap[k] == original["captures"][group][k] for k in ("index", "reports", "command")),
            "different M128 cohort: " + group,
        )
        control[group] = cap
    gate_root = c.verify(original["baseline"]).parent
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
    old_env = dict(env, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([prior_panel, env["ASCEND_CUSTOM_OPP_PATH"]]))
    earlier = run_path(out.parent, args.resume, "target-prefill256-") if args.resume else None
    stages = Stages(out, earlier)
    state.update(baseline=c.identity(base / "result.json"), max_draft_tokens=15, formal_control_runs=0)

    def stage(name, key, fn):
        state["phase"] = name
        return stages.run(name, dict(baseline=state["baseline"], inputs=key), fn)

    def build(quad_gate):
        suffix = "" if quad_gate else "-split128"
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
            lambda d: export(d, desc, source, panels, wide_gate=quad_gate, pages=4),
        )
        panel, active = prior_panel, old_env
        if quad_gate:
            files = [
                HERE / (QUAD + ".json"),
                *sorted((HERE / "op_host").glob("*")),
                *sorted((HERE / "op_kernel").glob("*")),
            ]
            pkg = stage(
                "quad-package",
                [c.identity(p) for p in files if p.is_file()] + [c.sha(WIDE / "experiment128.py")],
                lambda d: wide_package(d, cann, old_env, sources=HERE, operator=QUAD),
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
        inventory = audit(old, model, panel, quad_gate, width=256)
        samples = stage(
            "blocks" if quad_gate else "blocks-split128",
            [old["om"], model["om"], tokens, raw_runner, c.sha(WIDE / "experiment128.py")],
            lambda d: check_blocks(d, c.verify(raw_runner), old, model, tokens, old_env, active, width=256),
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
        print("Four-page Gate/Up unavailable; checking two M128 Gate/Up tasks per layer:", error, flush=True)
        quad_gate = False
        model, active, inventory, samples = checked(False)
    if quad_gate and not all(x["matched"] for x in samples):
        state["quad_state_difference"] = dict(om=model["om"], compiled=inventory, blocks=samples)
        print(
            "Four-page Gate/Up state differences; checking the same graph with two M128 Gate/Up tasks per layer",
            flush=True,
        )
        quad_gate = False
        model, active, inventory, samples = checked(False)
    state.update(
        mode="M256" if quad_gate else "M256-with-M128-GateUp",
        model=model["om"],
        compiled=inventory,
        blocks=samples,
    )
    print("Generation candidate", state["mode"], flush=True)
    plan = stage("plan", [old_plan, model["om"], model["abi"]], lambda d: extend_plan(d, old_plan, model, 256))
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
            require(cmd[i] == old_plan[key], "different M128 plan argument")
            cmd[i] = plan[key]
        count = residents(sub["prompts"], 256)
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
            d, history, dict(reports=control_files), caps, old_plan, plan, original["groups"], width=256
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
            ("left", old, old_env, original["captures"]["long"]["allocation"]["shared_bytes"], 32, OP),
            ("right", old, old_env, original["captures"]["long"]["allocation"]["shared_bytes"], 32, OP),
            (
                "wide",
                model,
                active,
                caps["long"]["allocation"]["shared_bytes"],
                32 if quad_gate else 64,
                QUAD if quad_gate else OP,
            ),
        ):
            profiles[label] = stage(
                "profile-" + label,
                [m["om"], samples[0]["capture"], label, cli["file"], ws, op, c.sha(WIDE / "measure128.py")],
                lambda d: profile_tasks(
                    d, case / label, c.verify(raw_runner), m, e, cli, ws, label, gates, panel_op=op
                ),
            )
        state["profiles"] = profiles

        def families(labels):
            sums = Counter()
            for key in labels:
                for kind, ms in profiles[key]["task_ms"].items():
                    sums["Gate/Up" if kind in (OP, QUAD) else kind] += ms
            return sums

        a, b = families(("left", "right")), families(("wide",))
        for k in sorted(a.keys() | b.keys()):
            print(f"msprof 2xM128 -> M256 {k}: {a[k]:.3f} -> {b[k]:.3f} ms", flush=True)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        state["profile_error"] = str(error)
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
        help="use M256 native projections and two M128 Gate/Up calls per layer",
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
