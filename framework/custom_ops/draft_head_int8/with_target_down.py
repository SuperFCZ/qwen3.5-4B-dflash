"""Measure the two archived Top-16 Draft OMs with the qualified Target Down Prefill OMs."""

import argparse
from contextlib import redirect_stdout
import fcntl
import os
from pathlib import Path
import traceback

from compare_head import new_plan, roles, summarize_e2e
from dataset_inputs import write
from dataset_measure import plan_shape
from rerank_experiment import Stages, c, generate, require, run_path, shared_module


def combined_plan(folder, fp16, top16, down, drafts, selected):
    original_layout, capacity, old_drafts = plan_shape(fp16)
    head_layout, head_capacity, new_drafts = plan_shape(top16)
    down_layout, down_capacity, down_drafts = plan_shape(down)
    require(
        original_layout == head_layout
        and capacity == head_capacity == down_capacity
        and down_drafts == old_drafts
        and all(x != y for x, y in zip(old_drafts, new_drafts, strict=True)),
        "the Top-16 and Down archives do not isolate their respective changes",
    )
    original, target = roles(fp16), roles(down)
    changed = {role for role, binding in target.items() if original.get(role) != binding}
    require(
        set(target) == set(original) and changed and changed == selected,
        f"expected the qualified Target Down graphs {sorted(selected)}, found {sorted(changed)}",
    )
    gears = {"16": "draft", "64": "draft_static64"}
    before = {g: {"om": original[role]} for g, role in gears.items()}
    bound = roles(top16)
    for g, role in gears.items():
        require(
            bound[role] == {k: drafts[g]["om"][k] for k in ("path", "sha256")},
            "Top-16 plan and measured Draft OM disagree for " + role,
        )
    combo = new_plan(folder, down, before, drafts)
    require(
        plan_shape(combo) == (down_layout, capacity, new_drafts),
        "combined plan changed the policies, IO contract, external weights or graph bindings",
    )
    return combo


def run(out, heads_root, down_root, state):
    state["sources"] = sources = {
        "heads": c.identity(heads_root / "result.json"),
        "down": c.identity(down_root / "result.json"),
    }
    heads, down = (c.read(sources[k]["path"]) for k in ("heads", "down"))
    require(
        heads["status"] == "MEASURED_FULL_DATASETS" and down["status"] == "MEASURED_TARGET_DOWN_EXACT",
        "need the measured full Head comparison and exact Target Down run",
    )
    fp16, top16 = (heads["plans"][k] for k in ("fp16", "top16"))
    base_path = c.verify(down["baseline"])
    base = c.read(base_path)
    require(
        base["status"] == "MEASURED_FOUR_SHARED"
        and base["plans"]["all"] == fp16 == down["original_plan"]
        and base["runner"] == down["runner"],
        "the archives use different FP16 controls or generation runners",
    )
    saved = Stages(out, heads_root)
    drafts = {g: saved.completed("draft16-c" + g)["result"] for g in ("16", "64")}
    target_roles = {
        "16": "target_verify",
        "64": "target_prefill",
        **{g: "target_prefill" + g for g in ("128", "256", "512")},
    }
    selected = {target_roles[g] for g, v in down["gears"].items() if v["full"]["selected"] != "native"}
    combo = combined_plan(out, fp16, top16, down["candidate"], drafts, selected)
    state["plans"] = plans = {
        "fp16": fp16,
        "down": down["candidate"],
        "top16_before": top16,
        "combined": combo,
        "top16_after": top16,
        "fp16_after": fp16,
    }
    history = Stages(out, base_path.parent).completed("mixed-inputs")["result"]
    require(
        len(history["prompts"]) == 20 and [p["id"] for p in history["prompts"]] == base["order"],
        "different original 20-prompt batch",
    )
    env = shared_module().controls(out, c.verify(base["baseline"]).parent)[-1]
    pkg = down["package"]
    if pkg:
        require(Path(pkg["root"]).is_dir() and pkg["binaries"], "missing measured Target Down package")
        for binary in pkg["binaries"]:
            c.verify(binary)
        env["ASCEND_CUSTOM_OPP_PATH"] = pkg["root"] + os.pathsep + env["ASCEND_CUSTOM_OPP_PATH"]
    control = base["runs"]["all"]
    receiver = dict(control=control, plan=fp16, history=history, baseline=base, env=env)
    state["captures"] = captures = {}
    state["comparisons"] = comparisons = {}
    for label, plan in plans.items():
        folder = out / label
        folder.mkdir()
        print("Starting", label, "20 mixed prompts, 1 warmup + 3 measurements", flush=True)
        state["phase"] = label
        write(out / "result.json", state)
        # The runner already records the full device log in this arm's runner.log.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
            cap = generate(folder, receiver, plan)
        captures[label] = cap
        reference = control if label == "fp16" else captures["fp16"]
        comparisons[label] = comp = summarize_e2e(history, reference, plan, cap, fp16)
        if label == "fp16":
            require(comp["tokens"] == comp["traces"] == 60, "fresh FP16 differs from archived control")
        for group, both in comp["groups"].items():
            s = both["candidate"]
            print(
                f"RESULT {group} {label} {s['generation_tok_s']:.3f} tok/s, "
                f"P95 {s['total']['p95_ms']:.2f} ms, prefill/decode "
                f"{s['prefill']['mean_ms']:.2f}/{s['decode']['mean_ms']:.2f} ms",
                flush=True,
            )
        print(
            f"CHECK {label} tokens+stops {comp['tokens']}/60 traces {comp['traces']}/60 "
            f"ready HBM {cap['ready_hbm'] / 2**20:.2f} MiB",
            flush=True,
        )
    state["down_at_top16"] = checks = {}
    for label in ("top16_before", "top16_after"):
        comp = summarize_e2e(history, captures[label], combo, captures["combined"], top16)
        checks[label] = comp
        print(f"DOWN vs {label} tokens+stops {comp['tokens']}/60 traces {comp['traces']}/60")
        for group, values in comp["groups"].items():
            b, v = values["fp16"], values["candidate"]
            print(
                f"DELTA {group} combined vs {label}: "
                f"{100 * (v['generation_tok_s'] / b['generation_tok_s'] - 1):+.2f}% throughput, "
                f"{v['prefill']['mean_ms'] - b['prefill']['mean_ms']:+.2f} ms prefill, "
                f"{v['total']['p95_ms'] - b['total']['p95_ms']:+.2f} ms request P95"
            )
    print("COMBINED PLAN", combo["path"], combo["sha256"], flush=True)
    exact = all(v["tokens"] == v["traces"] == 60 for v in (*comparisons.values(), *checks.values()))
    return "MEASURED_COMBINED_EXACT" if exact else "MEASURED_COMBINED_WITH_DIFFERENCES"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads-run", default="draft-head-datasets-SXIUOY")
    parser.add_argument("--down-run", default="target-down-pXWdpY")
    args = parser.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = dict(status="RUNNING", phase="bind")
    try:
        with (out.parent / ".draft-head-full-device0.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                lock.seek(0)
                raise RuntimeError("device 0 is in use by " + lock.read().strip()) from exc
            lock.seek(0)
            lock.truncate()
            lock.write(str(out) + "\n")
            lock.flush()
            state["status"] = run(
                out,
                run_path(out.parent, args.heads_run, "draft-head-datasets-"),
                run_path(out.parent, args.down_run, "target-down-"),
                state,
            )
    except Exception as exc:
        state.update(status="FAILED", error=str(exc))
        traceback.print_exc()
    write(out / "result.json", state)
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] == "FAILED")
