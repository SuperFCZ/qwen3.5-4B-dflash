"""Checked projection and model timings, with separate msprof calls and FP16-Head generation."""

from collections import Counter
import csv
import math
import re
import statistics
import sys

import numpy as np

from down_graph import HERE, K, c, require
from down_receiver import ROLES
from diagnose_calls import export_csv
from four_measure import PREFIX, check_probe, identities, memory_report, render
from measure import compare_generation, launch
from package import command
from context_measure import timings
from run_workspace import request_summary
from run_prefill_head import capture


def freeze(d, a, rows, model):
    sample = a["cases"][rows][a["timed"][rows]]
    files = {v["name"]: sample["inputs"][v["name"]] for v in model["abi"]["inputs"]}
    outs, _ = capture(d / "prefix", c.verify(a["replay"]), model, files, a["env"])
    for key, rec in outs.items():
        if key != "down":
            x = np.fromfile(c.verify(rec), "<f2")
            require(
                x.size == rows * K and np.isfinite(x).all() and np.any(x != 0), "invalid real Down activation"
            )
    return outs


def reference(d, a, model, real, inputs):
    data = {}
    for tag, x in inputs.items():
        outs, changed = capture(d / tag, c.verify(a["replay"]), model, x, a["env"])
        require(not changed, "native Down mutated its input")
        if tag == "real":
            require(outs["down"]["sha256"] == real["down"]["sha256"], "slicing changed native layer 0")
        data[tag] = dict(inputs=x, golden=outs, mutations={})
    return data


def correctness(d, a, model, cases, env):
    counts = {}
    for label, case in cases.items():
        outs, changed = capture(d / label, c.verify(a["replay"]), model, case["inputs"], env)
        require(not changed, "candidate mutated its activation")
        expected = case["golden"]["down"]
        if outs["down"]["sha256"] != expected["sha256"]:
            gold = np.fromfile(c.verify(expected), "<u2")
            actual = np.fromfile(c.verify(outs["down"]), "<u2")
            require(actual.shape == gold.shape, "different projection size")
            bad = np.flatnonzero(actual != gold)
            j = int(bad[0])
            counts[label] = dict(
                different=int(len(bad)), flat_index=j, expected=int(gold[j]), observed=int(actual[j])
            )
    return dict(exact=not counts, differences=counts)


def worker(d, a, models, cases, timed, count, env, profiler=None):
    spec = dict(
        bridge=str(c.verify(a["bridge"])),
        workspace=a["workspace"],
        models={
            k: dict(om=str(c.verify(v["om"])), abi=v["abi"], weights=v.get("weights", []))
            for k, v in models.items()
        },
        cases=cases,
        timed=timed,
        repetitions=count,
    )
    request = d / "spec.json"
    output = d / "device.json"
    c.write(request, spec)
    args = [sys.executable, "-B", HERE / "down_device.py", request, output]
    if profiler:
        args = [profiler["alias"], *profiler["flags"], "--output=" + str(d / "profiler"), *args]
    command(args, d / "device.log", env, d)
    return c.read(output)


def paired_stats(samples):
    summary = {}
    controls = samples["native"]
    require(len(controls) == 3 and all(controls), "missing three paired rounds")
    for mode, rounds in samples.items():
        flat = sorted(t for r in rounds for t in r)
        require(
            len(rounds) == 3
            and all(len(x) == len(y) for x, y in zip(rounds, controls, strict=True))
            and all(t > 0 and math.isfinite(t) for t in flat),
            "invalid paired samples",
        )
        summary[mode] = dict(
            p50=statistics.median(flat),
            p95=flat[math.ceil(0.95 * len(flat)) - 1],
            n=len(flat),
            ratios=[
                statistics.median(b) / statistics.median(v) for b, v in zip(controls, rounds, strict=True)
            ],
        )
    return summary


def order(result):
    base = result["native"]
    return sorted(
        (k for k, v in result.items() if k != "native" and min(v["ratios"]) > 1 and v["p95"] <= base["p95"]),
        key=lambda k: result[k]["p50"],
    )


def bench(d, a, models, cases, timed, count, env):
    result = worker(d, a, models, cases, timed, count, env)
    return dict(stats=paired_stats(result["samples"]), raw=c.identity(d / "device.json"))


def profile(d, a, model, names, case, env, tool):
    raw = worker(d, a, {"model": model}, {"real": case}, "real", 0, env, tool)
    require(raw["executions"] == 2, "expected two guarded profiling calls")
    export_csv(d, tool, env)
    (path,) = (d / "profiler").rglob("op_summary*.csv")
    counts = Counter()
    elapsed = 0.0
    pipes = Counter()
    present = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            v = {re.sub("[^a-z0-9]", "", k.lower()): x for k, x in row.items() if k}
            name = v.get("opname", "").rsplit("/", 1)[-1]
            if name not in names or v.get("optype") != names[name]:
                continue
            duration = float(v["taskdurationus"])
            require(math.isfinite(duration) and duration > 0, "invalid Down device duration")
            counts[name] += 1
            elapsed += duration
            for k in ("mactimeus", "mte1timeus", "mte2timeus", "mte3timeus", "vectimeus"):
                try:
                    value = float(v[k])
                except (ValueError, KeyError):
                    continue
                if math.isfinite(value) and value >= 0:
                    pipes[k] += value
                    present[k] += 1
    require(counts == Counter({k: 2 for k in names}), "incomplete Down profile: " + str(counts))
    return dict(
        task_ms=elapsed / 2000,
        nodes=len(names),
        csv=c.identity(path),
        pipe_ms={k: v / 2000 for k, v in pipes.items() if present[k] == 2 * len(names)},
    )


def prompts(d, original):
    rows = list(original["prompts"])
    require(len(rows) == 20 and len({p["id"] for p in rows}) == 20, "wrong mixed prompt suite")
    source = next(p for p in rows if len(p["tokens"]) >= 897)
    # These four length probes are reported separately from the archived 20 questions.
    for size in (96, 128, 224, 256):
        g = 128 if size <= 128 else 256
        rows.append(dict(id=f"down_probe_{size}", group=f"probe{g}", tokens=source["tokens"][:size]))
    path = d / "prompts.txt"
    path.write_text(render(rows))
    return dict(prompts=rows, batch=c.identity(path))


def generate(d, a, history, plan, models, env):
    cmd = c.read(c.verify(a["control"]["command"]))
    require(
        cmd[0] == str(c.verify(a["runner"]))
        and cmd[cmd.index("--model-sha256") + 1] == a["plan"]["sha256"]
        and cmd[cmd.index("--max-draft-tokens") + 1] == "15",
        "different original generation",
    )
    i = cmd.index("--check-prefill-prefix")
    require(cmd[i + 1] == str(PREFIX), "different prefix control")
    del cmd[i : i + 2]
    for flag, value in (
        ("--model", plan["path"]),
        ("--model-sha256", plan["sha256"]),
        ("--prompt-batch-sha256", history["batch"]["sha256"]),
    ):
        cmd[cmd.index(flag) + 1] = value
    cap = launch(
        d, history, plan, dict(file=a["runner"]), env, reference_command=cmd, check_prefill_prefix=PREFIX
    )
    active = set(map(int, ROLES))
    prefix = check_probe(history, c.read(c.verify(cap["index"])), active)
    reference_prefix = check_probe(a["history"], c.read(c.verify(a["control"]["index"])), active)
    prefill = {g: models[int(g)] for g in ROLES}
    registry, _ = identities(prefill)
    mem = memory_report(cap, active, registry, prefill, history["prompts"])
    return dict(
        cap,
        prefix_matched=prefix == reference_prefix,
        load_mib=mem["load_delta"] / 2**20,
        resident=mem["resident"],
        workspace=mem["workspace"],
    )


def compare(d, a, history, captures, plans):
    group_rows = {}
    matches = {}
    archive_ok = 0
    for prompt in history["prompts"]:
        name = prompt["id"]
        group = prompt["group"]
        labels = [group, "all20"] if group in ("short", "long") else [group]
        reports = {k: c.read(c.verify(v["reports"][name])) for k, v in captures.items()}
        reference = reports["before"]
        for mode, r in reports.items():
            require(
                r["protocol"] == reference["protocol"] and r["abi"] == reference["abi"],
                "generation ABI/protocol changed for " + name,
            )
            samples = [
                dict(s, prompt=name, repetition=i, group=group)
                for i, s in enumerate(timings(r, prompt, plans[mode], context=True))
            ]
            for label in labels:
                group_rows.setdefault(label, {}).setdefault(mode, []).extend(samples)
        matches[name] = {
            k: compare_generation(reference["dflash"], v["dflash"])
            for k, v in reports.items()
            if k != "before"
        }
        if name in a["control"]["reports"]:
            old = c.read(c.verify(a["control"]["reports"][name]))["dflash"]
            check = compare_generation(old, reference["dflash"])
            archive_ok += check["matching_repetitions"] == check["round_traces_matched"] == 3
    groups = {}
    for label, modes in group_rows.items():
        g = groups[label] = {}
        for mode, rows in modes.items():
            s = request_summary(rows)
            names = {r["prompt"] for r in rows}
            s["token_matches"] = (
                sum(matches[n][mode]["matching_repetitions"] for n in names)
                if mode != "before"
                else len(rows)
            )
            s["trace_matches"] = (
                sum(matches[n][mode]["round_traces_matched"] for n in names)
                if mode != "before"
                else len(rows)
            )
            s["requests"] = len(rows)
            g[mode] = s
    path = d / "per-prompt.json"
    c.write(path, matches)
    return dict(
        groups=groups,
        per_prompt=c.identity(path),
        original_fp16_prompts=archive_ok,
        exact=archive_ok == 20
        and all(v["prefix_matched"] for v in captures.values())
        and all(
            s["token_matches"] == s["trace_matches"] == s["requests"]
            for g in groups.values()
            for s in g.values()
        ),
    )
