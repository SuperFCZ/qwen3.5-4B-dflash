"""Compare both measured prompt cohorts to their original K15 generations."""

from collections import Counter
import csv
import json
import math
import re

from wide_graph import MM, OP, c, require
from context_measure import stats, timings
from conv_window_check import archived
from diagnose_calls import export_csv
from full_measure import replay
from measure import compare_generation
from run_workspace import request_summary


def extend_plan(folder, base, model, rows=128):
    lines = c.verify(base).read_text().splitlines()
    role = f"target_prefill{rows}"
    require(
        rows in (128, 256, 512)
        and lines[-1] == "done"
        and not any(s.startswith(f"graph {role} ") for s in lines),
        "wrong original plan",
    )
    om = model["om"]
    lines[-1] = f"graph {role} " + json.dumps(str(c.verify(om))) + " " + om["sha256"]
    for side, mark in (("inputs", "I"), ("outputs", "O")):
        for port in model["abi"][side]:
            shape = port["shape"]
            lines.append(" ".join(map(str, (mark, port["name"], port["dtype"], len(shape), *shape))))
    path = folder / "chunk-plan.txt"
    path.write_text("\n".join([*lines, "end", "done", ""]))
    return c.identity(path)


def batch(folder, history, group):
    prompts = [p for p in history["prompts"] if p["group"] == group]
    lines = c.verify(history["batch"]).read_text().splitlines()
    require(len(lines) == len(history["prompts"]) + 1, "archived batch length differs")
    chosen = []
    for line, p in zip(lines[1:], history["prompts"], strict=True):
        require(line.split()[0] == p["id"], "different prompt order")
        if p["group"] == group:
            chosen.append(line)
    path = folder / ("prompts-" + group + ".txt")
    path.write_text("\n".join([lines[0], *chosen, ""]))
    return dict(prompts=prompts, batch=c.identity(path))


def residents(prompts, width=128):
    require(width in (128, 256, 512), "unknown Prefill gear")
    used = set()
    for prompt in prompts:
        remaining = (len(prompt["tokens"]) + 63) // 64
        for pages in (8, 4, 2, 1):
            if pages * 64 <= width and remaining >= pages:
                used.add(pages)
                remaining %= pages
    return 5 + len(used)


def compare(folder, history, control, candidate, old_plan, plan, previous_groups, *, width=128):
    require(width in (128, 256, 512), "unknown Prefill gear")
    gears = (64, 128, 256, 512) if width == 512 else (64, 128, 256)
    reference = f"m{width // 2}"
    rows = {reference: [], "candidate": []}
    agreement = {}
    for p in history["prompts"]:
        name, group = p["id"], p["group"]
        a = c.read(c.verify(control["reports"][name]))
        b = c.read(c.verify(candidate[group]["reports"][name]))
        abi = dict(a["abi"], graph_count=a["abi"]["graph_count"] + 1, om_count=a["abi"]["om_count"] + 1)
        abi[f"target_prefill{width}"] = True
        protocol = dict(a["protocol"], max_resident_models=candidate[group]["residents"])
        require(abi == b["abi"] and protocol == b["protocol"], "unexpected ABI/protocol change at " + name)
        agreement[name] = compare_generation(a["dflash"], b["dflash"])
        for k, obj, ref in ((reference, a, old_plan), ("candidate", b, plan)):
            for i, v in enumerate(timings(obj, p, ref, context=True)):
                rows[k].append(dict(v, group=group, prompt=name, repetition=i))
    groups = {}
    for group in ("long", "short", "all"):
        groups[group] = {}
        for k, data in rows.items():
            sample = [x for x in data if group == "all" or x["group"] == group]
            s = request_summary(sample)
            previous_gear = f"prefill_{reference}"
            pairs = (
                [x for r in sample for x in r[f"prefill_m{width}"]]
                if k == "candidate"
                else [
                    sum(r[previous_gear][i : i + 2])
                    for r in sample
                    for i in range(0, len(r[previous_gear]) - 1, 2)
                ]
            )
            s["paired_pages_ms"] = stats(pairs)
            s["single_calls"] = sum(len(r["prefill_m64"]) for r in sample)
            s["gear_calls"] = {str(m): sum(len(r[f"prefill_m{m}"]) for r in sample) for m in gears}
            groups[group][k] = s
        a, b = groups[group].values()
        require(
            all(
                a[k] == previous_groups[group]["gate_up" if width == 128 else "candidate"][k]
                for k in (
                    "generation_tok_s",
                    "prefill",
                    "decode",
                    "total",
                    "tokens",
                    "accepted",
                    "proposed",
                    "verify",
                )
            ),
            "archived denominator differs for " + group,
        )
        require(
            sum(int(m) // 64 * n for m, n in a["gear_calls"].items())
            == sum(int(m) // 64 * n for m, n in b["gear_calls"].items())
            and a["paired_pages_ms"]["count"] == b["paired_pages_ms"]["count"]
            and a["context"]["count"] == b["context"]["count"]
            and a["prefill_head"]["count"] == b["prefill_head"]["count"],
            "different number of logical Target/Draft pages or final Heads",
        )
        print(
            f"{group} Generation tok/s {a['generation_tok_s']:.3f} -> {b['generation_tok_s']:.3f} "
            f"({100 * (b['generation_tok_s'] / a['generation_tok_s'] - 1):+.2f}%), "
            + "/".join(f"M{m}" for m in gears)
            + " calls "
            + " -> ".join("/".join(map(str, v["gear_calls"].values())) for v in (a, b)),
            flush=True,
        )
        for phase in ("prefill", "decode", "total", "paired_pages_ms"):
            if a[phase]["count"]:
                fields = ("mean_ms", "median_ms", "p95_ms")
                print(
                    "  "
                    + phase
                    + " mean/P50/P95 ms "
                    + " -> ".join("/".join(f"{s[phase][f]:.3f}" for f in fields) for s in (a, b)),
                    flush=True,
                )
    matches = sum(x["matching_repetitions"] for x in agreement.values())
    traces = sum(x["round_traces_matched"] for x in agreement.values())
    a, b = groups["all"].values()
    same_work = all(a[k] == b[k] for k in ("tokens", "accepted", "proposed")) and all(
        a[k]["count"] == b[k]["count"] for k in ("verify", "draft_c16", "draft_c64", "context", "prefill_head")
    )
    for key in ("draft", "verify"):
        print(
            f"  {key} {a[key]['count']}/{b[key]['count']} calls, mean ms "
            f"{a[key]['mean_ms']} -> {b[key]['mean_ms']}",
            flush=True,
        )
    print(
        f"Tokens and stops {matches}/60; full proposal/Verify traces {traces}/60; "
        f"generated tokens {a['tokens']} -> {b['tokens']}; accepted/proposed "
        f"{a['accepted']}/{a['proposed']} -> {b['accepted']}/{b['proposed']}; same generation workload {same_work}",
        flush=True,
    )
    for name, result in agreement.items():
        if result["differences"]:
            print(name, "first difference", result["differences"][0], flush=True)
    c.write(folder / "agreement.json", agreement)
    return dict(
        groups=groups,
        token_matches=matches,
        round_matches=traces,
        same_workload=same_work,
        measurements=len(rows["candidate"]),
        agreement=c.identity(folder / "agreement.json"),
    )


def profile_tasks(
    folder, case, runner, model, env, tool, workspace, label, expected, *, panel_op=OP, timed_reference=False
):
    sample = archived(case, model["abi"], timed=timed_reference)
    proof = replay(folder, runner, model, sample, env, label, workspace=workspace, profiler=tool)
    require(proof["matched"], "profiled outputs differ from the unprofiled replay: " + label)
    export_csv(folder, tool, env)
    (path,) = (folder / "profiler").rglob("op_summary*.csv")
    sums, projections = Counter(), Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            r = {re.sub("[^a-z0-9]", "", k.lower()): v for k, v in raw.items() if k}
            kind = r.get("optype", "")
            if kind not in (
                MM,
                panel_op,
                "ChunkGatedDeltaRule",
                "CacheUpdate",
                "DynamicQuant",
                "AdnFusedInferAttention",
            ) and not any(t in kind.lower() for t in ("transpose", "concat", "slice", "transdata")):
                continue
            duration = float(r["taskdurationus"])
            require(math.isfinite(duration) and duration >= 0, "invalid profiler duration at " + kind)
            sums[kind] += duration / 2000  # two guarded executions, microseconds to milliseconds
            if kind in (MM, panel_op):
                projections[(kind, r["opname"])] += 1
    require(
        Counter(k for k, _ in projections) == Counter({MM: 184, panel_op: expected})
        and set(projections.values()) == {2},
        "profile did not capture two complete projection inventories",
    )
    return dict(csv=c.identity(path), task_ms=dict(sums), execution=proof["execution"])
