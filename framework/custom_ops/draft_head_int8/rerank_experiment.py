"""Validate and time sparse FP16 reranking of the measured W8A8 Draft Head on the receiver."""

import argparse
import os
from pathlib import Path
import re
import traceback

import numpy as np

from experiment_head import (
    HERE,
    Stages,
    bind_msprof,
    c,
    capture,
    check_probe,
    launch,
    memory,
    new_plan,
    profile,
    rankings,
    real_check,
    require,
    run_path,
    shared_module,
    source,
    summary,
    summarize_e2e,
    worker,
)
from pair_graph import load_model
from pair_reference import compile_om
from receiver import compile_body, head_binding
from rerank_graph import TOP, group_width, replace_argmax, selector_model

RAW = "w8a8-native"


def save_air(d, m):
    path = d / "reranked.air"
    path.write_bytes(m.SerializeToString(deterministic=True))
    return c.identity(path)


def selector_fixture(rows, n, tile=256, count=TOP):
    rng = np.random.default_rng(72507)
    x = rng.normal(size=(rows, n)).astype("<f2")
    x[0] = 0
    x[0, ::2] = np.float16(-0.0)
    x[1] = -4
    x[1, tile - 3 : tile + 10] = 4
    x[2] = -11
    x[2, -count:] = np.arange(count) - (count - 1)
    x[3] = -5
    x[3, tile - 1 :: tile] = 4
    x[3, -1] = 6
    x[4] = -3
    x[4, -tile::2] = -1
    x[4, -count:] = np.nextafter(np.float16(-1), np.float16(0))
    x[5] = 1
    x[5, -tile:] = np.nextafter(np.float16(1), np.float16(2))
    x[6:] = np.rint(x[6:].astype("f4") * 16).astype("<f2") / np.float16(16)
    return x


def check_selection(d, a, model):
    r, n = model["abi"]["inputs"][0]["shape"]
    count = model["abi"]["outputs"][0]["shape"][-1]
    x = selector_fixture(r, n, group_width(count), count)
    path = d / "logits.fp16"
    x.tofile(path)
    out, mutations = capture(
        d / "probe", c.verify(a["raw_runner"]), model, {"logits": c.identity(path)}, a["env"]
    )
    ids = np.fromfile(c.verify(out["shortlist"]), "<i8").reshape(r, count)
    expected = np.argsort(-x.astype("f4"), axis=1, kind="stable")[:, :count]
    require(
        not mutations and np.array_equal(np.sort(ids, axis=1), np.sort(expected, axis=1)),
        "device shortlist differs on tile boundaries, equal logits or adjacent FP16 scores",
    )
    print(f"Selector: {r}/{r} full-vocabulary rows match, including ties and last token", flush=True)
    return dict(rows=r, ids=out["shortlist"])


def checked_head(d, a, native_air, public, fp, method, selection, gear=None, *, count=TOP):
    model = load_model(a["desc"], native_air)
    replace_argmax(model, fp, method, integrated=gear is not None, selection=selection, count=count)
    air = save_air(d, model)
    del model
    if gear is not None:
        return compile_body(d, a, gear, f"{RAW}-top{count}-{method}", air, public)
    result = compile_om(d, dict(air=air, abi=public), c.verify(a["atc"]), a["env"], dump=True)
    return dict(result, head=head_binding(result, RAW, a), air=air)


def compare_heads(d, a, corpus, cases, heads, archived, margins):
    models = {k: dict(om=str(c.verify(m["om"])), abi=m["abi"]) for k, m in heads.items()}
    audit_ids = {k: str(c.verify(v)) for k, v in archived.items()}
    hidden = c.verify(corpus["hidden"])
    first = d / "first.fp16"
    np.fromfile(hidden, "<f2", count=15 * 2560).tofile(first)
    for name in heads.keys() - archived.keys():
        outputs, _ = capture(
            d / ("control-" + name),
            c.verify(a["raw_runner"]),
            heads[name],
            {"hidden": c.identity(first)},
            a["env"],
        )
        checked = np.full((len(cases), 15), -1, dtype="<i8")
        checked[0] = np.fromfile(c.verify(outputs["ids"]), "<i8")
        path = d / (name + "-control.npy")
        np.save(path, checked)
        audit_ids[name] = str(path)
    times = worker(
        d,
        dict(
            phase="paired",
            hidden=str(hidden),
            shape=[len(cases), 15, 2560],
            n=248320,
            bridge=str(c.verify(a["bridge"])),
            workspace=a["workspace"],
            models=models,
            audit_ids=audit_ids,
        ),
        a,
        shared_module().run_log,
    )
    ids = {k: c.identity(d / (k + "-ids.npy")) for k in models}
    data = {k: np.load(record["path"]) for k, record in ids.items()}
    match = rankings(cases, data, np.load(c.verify(margins)), 15)
    require(match["standalone_fp16_vs_captured_different"] == 0, "fresh FP16 IDs differ from the capture")
    for name, result in match["modes"].items():
        result["all_requested_matched"] = sum(
            int(np.sum(data[name][i, : r["count"]] == data["fp16"][i, : r["count"]]))
            for i, r in enumerate(cases)
        )
        print(
            f"Fixed {name}: {result['matched']}/{result['active']} offered IDs, "
            f"{result['whole_proposals']}/{result['rounds']} complete blocks, Head P50/P95 "
            f"{times[name]['p50']:.3f}/{times[name]['p95']:.3f} ms",
            flush=True,
        )
    return dict(timing=times, agreement=match, ids=ids, samples=c.identity(d / "samples.json"))


def generate(d, a, plan):
    cmd = c.read(c.verify(a["control"]["command"]))
    i = cmd.index("--check-prefill-prefix")
    require(cmd[i + 1] == "897", "different prefix check")
    del cmd[i : i + 2]
    for flag, key in (("--model", "path"), ("--model-sha256", "sha256")):
        j = cmd.index(flag) + 1
        require(cmd[j] == a["plan"][key], "different original plan")
        cmd[j] = plan[key]
    cap = launch(
        d,
        a["history"],
        plan,
        dict(file=a["baseline"]["runner"]),
        a["env"],
        reference_command=cmd,
        check_prefill_prefix=897,
    )
    idx = c.read(c.verify(cap["index"]))
    require(
        check_probe(a["history"], idx, (64, 128, 256, 512))
        == check_probe(a["history"], c.read(c.verify(a["control"]["index"])), (64, 128, 256, 512)),
        "prefill or pre-proposal state changed",
    )
    allocation = memory(cap, True, model_count=9)
    log = c.verify(allocation["log"]).read_text()

    def free(phase, graph):
        (value,) = re.findall(
            r"device-memory phase="
            + phase
            + " graph="
            + graph
            + r" pool=HBM query_status=0 free_bytes=(\d+)",
            log,
        )
        return int(value)

    return dict(
        cap,
        allocation=allocation,
        ready_hbm=free("before_models", "all") - free("after_load_and_io", "target_verify"),
    )


def run(out, args, report):
    root = run_path(out.parent, args.from_run, "draft-head-int8-")
    archive = c.identity(root / "result.json")
    old = c.read(archive["path"])
    require(
        old["status"] == "MEASURED_DRAFT_HEAD"
        and RAW in old["full"]
        and old["fresh_control"]["tokens"] == old["fresh_control"]["traces"] == 60,
        "need the measured W8A8 run with an exact fresh control",
    )
    history = Stages(out, root)

    def take(name):
        return history.completed(name)["result"]

    a = source(
        out, c.verify(old["baseline"]).parent, run_path(out.parent, args.snapshot_run, "draft-call-gap-")
    )
    stages = Stages(out, run_path(out.parent, args.resume, "draft-head-top8-") if args.resume else None)
    report.update(baseline=archive, attempts={}, target_plan=a["plan"], full={})

    def stage(name, deps, fn):
        report["phase"] = name
        return stages.run(name, dict(baseline=archive, inputs=deps), fn)

    fp = old["quantization"]["source"]
    corpus = old["corpus"]
    cases = c.read(c.verify(corpus["calls"]))
    require(
        len(cases) == 646
        and sum(len(r["proposed"]) for r in cases) == 9064
        and {r["prompt"] for r in cases} == {p["id"] for p in a["history"]["prompts"]},
        "different hidden corpus",
    )
    refs = {m: take("head-ids-" + m) for m in ("fp16", RAW)}
    om_dir = c.verify(refs[RAW]["om"]).parent
    native = c.identity(om_dir / "head.air")
    require("--model=" + native["path"] in c.read(om_dir / "atc-command.json"), "unbound native Head AIR")
    graph_code = c.sha(HERE / "rerank_graph.py")
    bench_code = c.sha(HERE / "head_device.py")
    run_code = c.sha(HERE / "rerank_experiment.py")

    def build_selector(d, selection):
        m, abi = selector_model(load_model(a["desc"], native), 15, 248320, selection=selection)
        return compile_om(d, dict(air=save_air(d, m), abi=abi), c.verify(a["atc"]), a["env"])

    for selection in ("topk", "argmax"):
        try:
            sel = stage(
                "selector-" + selection,
                [native, a["atc"], graph_code],
                lambda d: build_selector(d, selection),
            )
            test = stage(
                "test-" + selection,
                [sel["om"], a["raw_runner"], run_code],
                lambda d: check_selection(d, a, sel),
            )
            break
        except (ValueError, OSError, RuntimeError) as err:
            report["attempts"][selection] = str(err)
            print("Selector unavailable", selection, err, flush=True)
    else:
        raise ValueError("neither selector passed its device controls")
    report["selector"] = dict(implementation=selection, check=test)
    heads = dict(refs)
    for method in ("cube", "vector"):
        try:
            heads[method] = stage(
                "head-" + method,
                [native, fp, selection, a["atc"], graph_code],
                lambda d: checked_head(d, a, native, refs[RAW]["abi"], fp, method, selection),
            )
        except (ValueError, OSError, RuntimeError) as err:
            report["attempts"][method] = str(err)
            print("Rescore unavailable", method, err, flush=True)
    methods = [m for m in heads if m not in refs]
    require(methods, "no compiled sparse FP16 Head")
    old_ids = old["head_results"][RAW]["ids"]
    margins = take("numbers-fp16")["margins"]
    fixed = stage(
        "paired",
        [corpus, old_ids, margins, a["bridge"], {m: v["om"] for m, v in heads.items()}, bench_code, run_code],
        lambda d: compare_heads(d, a, corpus, cases, heads, old_ids, margins),
    )
    report["fixed"] = fixed
    scores = fixed["agreement"]["modes"]
    methods.sort(
        key=lambda m: (-scores[m]["whole_proposals"], -scores[m]["matched"], fixed["timing"][m]["p50"])
    )
    chosen = methods[0]
    print(
        "Selected rescore",
        chosen,
        "Head median delta vs raw W8A8",
        round(fixed["timing"][chosen]["p50"] - fixed["timing"][RAW]["p50"], 3),
        "ms",
        flush=True,
    )
    checked = take("check-capture")
    # If the faster standalone route cannot be bound in both integrated gears, try the validated alternate.
    for method in methods:
        try:
            models = {}
            for g in ("16", "64"):
                m = take("draft-" + RAW + "-c" + g)
                models[g] = stage(
                    "draft-" + method + "-c" + g,
                    [
                        m["air"],
                        m["om"],
                        fp,
                        selection,
                        a["atc"],
                        a["drafts"][g]["provider"],
                        graph_code,
                        c.sha(HERE / "receiver.py"),
                    ],
                    lambda d: checked_head(d, a, m["air"], m["abi"], fp, method, selection, g),
                )

            def verify_full(d):
                result = real_check(d, a, models, checked)
                for g, r in result.items():
                    io, _ = capture(
                        d / ("head-c" + g),
                        c.verify(a["raw_runner"]),
                        heads[method],
                        {"hidden": checked[g]["hidden"]},
                        a["env"],
                    )
                    ids = np.fromfile(c.verify(io["ids"]), "<i8")
                    integrated = np.fromfile(c.verify(r["ids"]), "<i8")
                    require(
                        np.array_equal(ids[: r["active"]], integrated[: r["active"]]),
                        "integrated Head mismatch",
                    )
                return result

            checks = stage(
                "integrated-check-" + method,
                [checked, [m["om"] for m in models.values()], heads[method]["om"], a["raw_runner"], run_code],
                verify_full,
            )
            plan = stage(
                "plan-" + method,
                [a["plan"], [m["om"] for m in models.values()]],
                lambda d: new_plan(d, a["plan"], a["originals"], models),
            )
            chosen = method
            break
        except (ValueError, RuntimeError, OSError) as err:
            report["attempts"]["integrated-" + method] = str(err)
            print("Integrated rescore unavailable", method, err, flush=True)
    else:
        raise ValueError("no integrated rerank passed the frozen KV and IDs checks")
    report.update(selected=chosen, checks=checks, plan=plan)
    hist = a["history"]
    plans = {"fp16": a["plan"], chosen: plan, RAW: old["full"][RAW]["plan"]}
    captures = {}
    for name, pl in plans.items():
        captures[name] = stage(
            "generation-" + name,
            [pl, a["baseline"]["runner"], hist["batch"], run_code],
            lambda d: generate(d, a, pl),
        )
    control = captures["fp16"]
    fresh = summarize_e2e(hist, old["fresh_control"]["capture"], a["plan"], control, a["plan"])
    require(fresh["tokens"] == fresh["traces"] == 60, "fresh FP16 differs from the archived generation")
    report["controls"] = dict(tokens=fresh["tokens"], traces=fresh["traces"])
    for name in (RAW, chosen):
        cap, pl = captures[name], plans[name]
        result = summarize_e2e(hist, control, pl, cap, a["plan"])
        previous = summarize_e2e(hist, old["fresh_control"]["capture"], pl, cap, a["plan"])
        if name == RAW:
            repeated = summarize_e2e(hist, old["full"][RAW]["capture"], pl, cap, plans[RAW])
            require(repeated["tokens"] == repeated["traces"] == 60, "raw W8A8 control changed")
        summary(name, result, previous)
        print(
            "Ready HBM FP16 /",
            name,
            "MiB",
            *(round(x["ready_hbm"] / 2**20, 2) for x in (control, cap)),
            flush=True,
        )
        report["full"][name] = dict(
            capture=cap,
            comparison=result,
            archived_tokens=previous["tokens"],
            archived_traces=previous["traces"],
        )
    report["fp16"] = control
    try:
        tool = bind_msprof(out, Path(os.environ["CANN_ROOT"]).resolve(strict=True), a["env"])
        for name in (RAW, chosen):
            stage(
                "profile-" + name,
                [heads[name]["om"], checked["16"]["hidden"], tool["file"]],
                lambda d: profile(d, a, heads[name], RAW + "-" + name, checked["16"]["hidden"], tool),
            )
    except (ValueError, OSError, RuntimeError) as err:
        report["profiling_error"] = str(err)
        print("Profiling incomplete", err, flush=True)
    comp = report["full"][chosen]["comparison"]
    return (
        "MEASURED_TOP8_EXACT" if comp["tokens"] == comp["traces"] == 60 else "MEASURED_TOP8_WITH_DIFFERENCES"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", required=True)
    parser.add_argument("--snapshot-run", default="draft-call-gap-6BOG6h")
    parser.add_argument("--resume")
    out = Path(os.environ["DFLASH_OUTPUT"])
    report = {}
    try:
        report["status"] = run(out, parser.parse_args(), report)
    except Exception as err:
        report.update(status="FAILED", error=str(err))
        traceback.print_exc()
    c.write(out / "result.json", report)
    print(report["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(report["status"] == "FAILED")
