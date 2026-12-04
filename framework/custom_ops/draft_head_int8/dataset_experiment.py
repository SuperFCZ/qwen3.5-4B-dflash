"""Compare FP16, the measured Top-8 OMs and a 16-candidate vector rescore on 2,563 questions."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

from dataset_inputs import BUDGET, DATASETS, read, write
from dataset_measure import (
    MODES,
    batch_text,
    batches,
    check_inputs,
    compare_group,
    display,
    plan_shape,
    run_batch,
    summarize,
    verify_saved_batch,
)
from rerank_experiment import (
    HERE,
    RAW,
    Stages,
    c,
    capture,
    check_selection,
    checked_head,
    compare_heads,
    compile_om,
    load_model,
    new_plan,
    real_check,
    require,
    run_path,
    save_air,
    selector_model,
    source,
)
from rerank_graph import group_width


def frozen_inputs(d, args, baseline, sources):
    dest = d / "inputs.json"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    if "DFLASH_TOKENIZER_LD" in env:
        env["LD_LIBRARY_PATH"] = env["DFLASH_TOKENIZER_LD"]
    if "DFLASH_TOKENIZER_PATH" in env:
        env["PYTHONPATH"] = env["DFLASH_TOKENIZER_PATH"]
    cmd = [
        args.tokenizer_python,
        "-B",
        str(HERE / "dataset_inputs.py"),
        "--model-dir",
        str(args.model_dir),
        "--dataset-dir",
        str(args.dataset_dir),
        "--field",
        args.field,
        "--top8-report",
        str(c.verify(baseline)),
        "--output",
        str(dest),
    ]
    c.write(d / "command.json", cmd)
    subprocess.run(cmd, env=env, cwd=d, check=True)
    frozen = read(dest)
    require(
        {f["name"]: f["sha256"] for f in frozen["datasets"]} == {n: r["sha256"] for n, r in sources.items()},
        "a dataset file changed while freezing its inputs",
    )
    return c.identity(dest)


def top16_model(a, eight, old, prior8, prior_raw, stage):
    def previous(name):
        return prior_raw.completed(name)["result"]

    raw = previous("head-ids-" + RAW)
    om = c.verify(raw["om"]).parent
    native = c.identity(om / "head.air")
    require("--model=" + native["path"] in c.read(om / "atc-command.json"), "unbound native standalone AIR")
    graph_code = c.sha(HERE / "rerank_graph.py")
    fp = old["quantization"]["source"]
    count = 16
    errors = {}
    for selection in dict.fromkeys((eight["selector"]["implementation"], "argmax")):
        try:

            def build(d):
                m, abi = selector_model(
                    load_model(a["desc"], native), 15, 248320, selection=selection, count=count
                )
                return compile_om(d, dict(air=save_air(d, m), abi=abi), c.verify(a["atc"]), a["env"])

            probe = stage("selector16-" + selection, [native, a["atc"], graph_code], build)
            proof = stage(
                "check-selector16-" + selection,
                [probe["om"], a["raw_runner"], c.sha(HERE / "rerank_experiment.py")],
                lambda d: check_selection(d, a, probe),
            )
            break
        except (ValueError, RuntimeError, OSError) as exc:
            errors[selection] = str(exc)
            print("Top-16 selector unavailable", selection, str(exc), flush=True)
    else:
        raise ValueError("no checked Top-16 selector: " + str(errors))

    vector = stage(
        "head16-vector",
        [native, fp, raw["abi"], selection, a["atc"], graph_code],
        lambda d: checked_head(d, a, native, raw["abi"], fp, "vector", selection, count=count),
    )
    corpus = old["corpus"]
    cases = c.read(c.verify(corpus["calls"]))
    eight_method = eight["selected"]
    heads = {
        "fp16": previous("head-ids-fp16"),
        "top8": prior8.completed("head-" + eight_method)["result"],
        "top16": vector,
    }
    ids = {m: eight["fixed"]["ids"][k] for m, k in (("fp16", "fp16"), ("top8", eight_method))}
    margins = previous("numbers-fp16")["margins"]
    fixed = stage(
        "fixed-hidden16",
        [
            corpus,
            ids,
            margins,
            [v["om"] for v in heads.values()],
            a["bridge"],
            c.sha(HERE / "head_device.py"),
            c.sha(HERE / "rerank_experiment.py"),
        ],
        lambda d: compare_heads(d, a, corpus, cases, heads, ids, margins),
    )
    checked = previous("check-capture")
    bodies = {}
    for gear in ("16", "64"):
        model = previous("draft-" + RAW + "-c" + gear)
        bodies[gear] = stage(
            "draft16-c" + gear,
            [
                model["air"],
                model["om"],
                fp,
                selection,
                a["atc"],
                a["drafts"][gear]["provider"],
                graph_code,
                c.sha(HERE / "receiver.py"),
            ],
            lambda d: checked_head(
                d, a, model["air"], model["abi"], fp, "vector", selection, gear, count=count
            ),
        )

    def verify(d):
        checks = real_check(d, a, bodies, checked)
        for gear, rec in checks.items():
            io, changed = capture(
                d / ("head-c" + gear),
                c.verify(a["raw_runner"]),
                vector,
                {"hidden": checked[gear]["hidden"]},
                a["env"],
            )
            n = rec["active"]
            require(
                not changed
                and np.array_equal(
                    np.fromfile(c.verify(io["ids"]), "<i8")[:n], np.fromfile(c.verify(rec["ids"]), "<i8")[:n]
                ),
                "standalone and integrated Top-16 IDs differ",
            )
        return checks

    checks = stage(
        "frozen-gears16", [checked, [m["om"] for m in bodies.values()], vector["om"], a["raw_runner"]], verify
    )
    plan = stage(
        "plan16",
        [a["plan"], [m["om"] for m in bodies.values()]],
        lambda d: new_plan(d, a["plan"], a["originals"], bodies),
    )
    return dict(
        plan=plan,
        selector=selection,
        selector_check=proof,
        selector_errors=errors,
        count=count,
        tile=group_width(count),
        checks=checks,
        fixed=fixed,
    )


def run(out, args, result):
    runs = out.parent
    root = run_path(runs, args.from_run, "draft-head-top8-")
    earlier = run_path(runs, args.resume, "draft-head-datasets-") if args.resume else None
    stages = Stages(out, earlier if earlier and (earlier / "stages.json").is_file() else None)
    baseline = c.identity(root / "result.json")
    eight = c.read(baseline["path"])
    require(
        eight["status"] == "MEASURED_TOP8_EXACT"
        and eight["selected"] == "vector"
        and eight["full"]["vector"]["comparison"]["tokens"]
        == eight["full"]["vector"]["comparison"]["traces"]
        == 60,
        "need the exact measured four-gear Top-8 vector run",
    )
    result.update(
        baseline=baseline,
        output_budget=BUDGET,
        max_draft_tokens=15,
        shard_size=args.shard_size,
        comparisons=[],
    )
    progress = dict(
        status="RUNNING", mode=None, verified_questions=0, expected=sum(DATASETS.values()), run=str(out)
    )

    def save_progress(**updates):
        progress.update(updates)
        write(out / "progress.json", progress)

    def stage(name, key, fn, validate=None):
        result["phase"] = name
        save_progress(stage=name)
        contract = dict(baseline=baseline, inputs=key)
        try:
            value = stages.run(name, contract, fn)
            if validate and name in stages.previous and stages.refs[name] == stages.previous[name]:
                validate(value)
            return value
        except (ValueError, OSError) as err:
            if name not in stages.previous or (out / name).exists():
                raise
            print("Recomputing invalid saved stage", name, err, flush=True)
            del stages.previous[name]
            return stages.run(name, contract, fn)

    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    if args.inputs:
        frozen = c.identity(args.inputs)
    else:
        sources = {k: c.identity(args.dataset_dir / k) for k in DATASETS}
        tokenizer = {
            p.name: c.identity(p)
            for p in sorted(args.model_dir.iterdir())
            if p.is_file()
            and (
                p.name.startswith(("tokenizer", "chat_template"))
                or p.name
                in ("vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "config.json")
            )
        }
        frozen = stage(
            "inputs",
            [sources, tokenizer, args.field, args.tokenizer_python, c.sha(HERE / "dataset_inputs.py")],
            lambda d: frozen_inputs(d, args, baseline, sources),
        )
    data = read(c.verify(frozen))
    plans = {"fp16": eight["target_plan"], "top8": eight["plan"]}
    template, cap, fp_graphs = plan_shape(plans["fp16"])
    layout, _, top8_graphs = plan_shape(plans["top8"])
    require(
        layout == template and all(x != y for x, y in zip(fp_graphs, top8_graphs, strict=True)),
        "Top-8 changes the Target, run policy, registry or tensor contract",
    )
    check_inputs(data, cap)
    result.update(frozen=frozen, datasets=data["datasets"], max_input=data["max_input"], capacity=cap)
    print(
        "FULL INPUTS",
        {v["name"]: v["selected_samples"] for v in data["datasets"]},
        "max input",
        data["max_input"],
        "capacity",
        cap,
        "budget",
        BUDGET,
        "SHA256",
        frozen["sha256"],
        flush=True,
    )
    raw_root = c.verify(eight["baseline"]).parent
    old = c.read(raw_root / "result.json")
    a = source(out, c.verify(old["baseline"]).parent, run_path(runs, args.snapshot_run, "draft-call-gap-"))
    require(a["plan"] == plans["fp16"] and old["status"] == "MEASURED_DRAFT_HEAD", "different FP16 reference")
    result["phase"] = "assemble-top16"
    save_progress(stage=result["phase"])
    try:
        build = top16_model(a, eight, old, Stages(out, root), Stages(out, raw_root), stage)
        layout16, _, graph16 = plan_shape(build["plan"])
        require(
            layout16 == template
            and all(x != y and x != z for x, y, z in zip(graph16, top8_graphs, fp_graphs, strict=True)),
            "Top-16 plan did not change exactly the two Draft proposal OMs",
        )
        result["top16"] = build
        plans["top16"] = build["plan"]
    except Exception as exc:
        traceback.print_exc()
        result["top16_error"] = dict(stage=result["phase"], error=str(exc))
        print(
            "TOP16 BUILD FAILED", result["top16_error"], "continuing full FP16/Top-8 comparison", flush=True
        )
        write(out / "top16-error.json", result["top16_error"])
    result["plans"] = plans
    modes = tuple(k for k in MODES if k in plans)
    runner = a["baseline"]["runner"]
    cmd = c.read(c.verify(eight["fp16"]["command"]))
    require(cmd[cmd.index("--model-sha256") + 1] == plans["fp16"]["sha256"], "wrong generation command")
    all_rows = []
    measure_code = c.sha(HERE / "dataset_measure.py")
    generation_recipe = hashlib.sha256(
        (inspect.getsource(run_batch) + inspect.getsource(batch_text)).encode()
    ).hexdigest()
    for part, (label, group) in enumerate(batches(data["prompts"], args.shard_size)):
        captures = {}
        count = len(group)
        batch_sha = hashlib.sha256(batch_text(group).encode()).hexdigest()
        offset = part % len(modes)
        for role in modes[offset:] + modes[:offset]:
            save_progress(mode=role, shard=label, shard_questions=count, started_in_shard=0)
            name = role + "-" + label
            key = [plans[role], runner, batch_sha, BUDGET, 15, 0, 1, generation_recipe]
            captures[role] = stage(
                name,
                key,
                lambda d: run_batch(
                    d,
                    group,
                    role,
                    plans[role],
                    runner,
                    cmd,
                    a["env"],
                    lambda started: save_progress(started_in_shard=started),
                ),
                lambda value: verify_saved_batch(value, group, plans[role], batch_sha),
            )
        captures = {k: captures[k] for k in modes}
        rows = stage(
            "compare-" + label,
            [{k: [v["index"], v["digests"]] for k, v in captures.items()}, batch_sha, measure_code],
            lambda d: compare_group(d, group, plans, captures),
            c.verify,
        )
        records = read(c.verify(rows))
        require([r["id"] for r in records] == [p["id"] for p in group], "incomplete comparison " + label)
        all_rows.extend(records)
        result["comparisons"].append(rows)
        finished = summarize(records)
        print(
            "CHECKPOINT",
            label,
            len(all_rows),
            "/",
            len(data["prompts"]),
            {k: (z["exact"], z["traces"]) for k, z in finished["matches"].items()},
            flush=True,
        )
        save_progress(mode=None, verified_questions=len(all_rows), last_shard=finished["matches"])
        if sum(p["dataset"] == group[0]["dataset"] for p in all_rows) == DATASETS[group[0]["dataset"]]:
            display(
                group[0]["dataset"], summarize([r for r in all_rows if r["dataset"] == group[0]["dataset"]])
            )
    require(
        len(all_rows) == len(data["prompts"])
        and {v["id"] for v in all_rows} == {v["id"] for v in data["prompts"]},
        "the comparisons do not cover the frozen corpus",
    )
    groups = {file: summarize([r for r in all_rows if r["dataset"] == file]) for file in DATASETS}
    groups["all"] = summarize(all_rows)
    result["groups"] = groups
    failures = [
        dict(id=r["id"], dataset=r["dataset"], line=r["line"], matches=r["matches"])
        for r in all_rows
        if any(not z["exact"] or not z["traces"] for z in r["matches"].values())
    ]
    write(out / "differences.json", failures)
    result["differences"] = c.identity(out / "differences.json")
    print("FULL DATASET RESULTS", flush=True)
    for name, group in groups.items():
        display(name, group)
    return "MEASURED_FULL_DATASETS" if len(plans) == 3 else "FULL_TOP8_TOP16_PENDING"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-run", default="draft-head-top8-LkPrpw")
    ap.add_argument("--dataset-dir", type=Path, default=Path("/home/w00949577/dataset"))
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("TARGET_DIR", "/home/w00949577/model_weights/Qwen3.5-4B")),
    )
    ap.add_argument("--tokenizer-python", default=os.environ.get("DFLASH_TOKENIZER_PYTHON", "python3"))
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--field", default="question")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--snapshot-run", default="draft-call-gap-6BOG6h")
    ap.add_argument("--resume")
    args = ap.parse_args()
    out = Path(os.environ["DFLASH_OUTPUT"])
    state = {}
    try:
        with ExitStack() as st:
            lock = st.enter_context((out.parent / ".draft-head-full-device0.lock").open("a+"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                lock.seek(0)
                raise RuntimeError(
                    "another full Draft Head trial owns device 0: " + lock.read().strip()
                ) from err
            lock.seek(0)
            lock.truncate()
            lock.write(str(out) + "\n")
            lock.flush()
            state["status"] = run(out, args, state)
    except Exception as err:
        state.update(status="FAILED", error=str(err))
        traceback.print_exc()
    write(out / "result.json", state)
    progress = read(out / "progress.json") if (out / "progress.json").is_file() else {}
    write(
        out / "progress.json",
        dict(progress, status=state["status"], error=state.get("error", state.get("top16_error"))),
    )
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] != "MEASURED_FULL_DATASETS")
