"""Check linked Gate/Up operators, complete Target outputs, and full-graph device task times."""

from collections import Counter
import csv
import math
from pathlib import Path
import re

from pair_graph import DQ, MM, OP, c, require
from pair_measure import compiled_inventory
from diagnose_calls import export_csv
from run_conv_window import engines
from run_prefill_head import capture


def audit(original, candidate, layers, vendor, role):
    before, after = engines(original), engines(candidate)
    expected = before.copy()
    for family, removed in ((MM, 64), (DQ, 32)):
        (key,) = (k for k in before if k[0] == family)
        expected[key] -= removed
    require(
        expected == after,
        f"unexpected change in native Target providers/counts: {after - expected}, {expected - after}",
    )
    selected = {k: v for k, v in compiled_inventory(candidate).items() if v["type"] == OP}
    require(
        set(selected) == {v["fused"] for v in layers.values()}, "missing or duplicate compiled Gate/Up layers"
    )
    for name, rec in selected.items():
        require(
            rec["engine"] == "AIcoreEngine"
            and (rec["blocks"] is None or int(rec["blocks"]) == 8)
            and (not rec["vendor"] or Path(rec["vendor"]).resolve() == vendor),
            "wrong Gate/Up backend: " + name,
        )
    counts = {kind: sum(v for (typ, _, _), v in after.items() if typ == kind) for kind in (DQ, MM)}
    print(f"{role}: compiled 32/32 Gate/Up on AI Core; remaining {counts}", flush=True)
    return dict(counts=counts, panels=selected)


def replay(folder, runner, model, sample, env, label, *, workspace=0, profiler=None):
    outs, writes = capture(folder, runner, model, sample["inputs"], env, workspace=workspace, profiler=profiler)
    require(set(outs) == set(sample["golden"]), "different output ABI: " + label)
    different = {}
    for kind, old, new in (("output", sample["golden"], outs), ("ref", sample["mutations"], writes)):
        for name in sorted(old.keys() | new.keys()):
            a, b = old.get(name), new.get(name)
            if a is None or b is None or a["sha256"] != b["sha256"]:
                different[kind + "/" + name] = dict(previous=a, candidate=b)
    verdict = (
        "bitwise PASS" if not different else f"{len(different)} differences, first {next(iter(different))}"
    )
    print(f"{label}: {len(outs)} complete outputs and {len(writes)} reference writes: {verdict}", flush=True)
    return dict(
        execution=c.identity(folder / "case/execution.json"), matched=not different, differences=different
    )


def task_sum(path, kind, names):
    visits = Counter()
    total = 0.0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            r = {re.sub("[^a-z0-9]", "", k.lower()): v for k, v in row.items() if k}
            name = r.get("opname", "").rsplit("/", 1)[-1]
            if r.get("optype") == kind and name in names:
                duration = float(r["taskdurationus"])
                require(math.isfinite(duration) and duration > 0, "invalid device duration: " + name)
                visits[name] += 1
                total += duration
    require(visits == Counter({n: 2 for n in names}), f"incomplete two-execute {kind} profile in {path}")
    return dict(csv=c.identity(path), tasks_per_execute=len(names), ms_per_execute=total / 2000)


def profile(folder, runner, model, sample, env, cli, workspace, reference_csv, layers, role):
    execution = replay(folder, runner, model, sample, env, role, workspace=workspace, profiler=cli)
    export_csv(folder, cli, env)
    (path,) = (folder / "profiler").rglob("op_summary*.csv")
    old = task_sum(c.verify(reference_csv), MM, {v[k] for v in layers.values() for k in ("gate", "up")})
    new = task_sum(path, OP, {v["fused"] for v in layers.values()})
    print(
        f"msprof {role} Gate/Up projection tasks 64 -> 32, "
        f"{old['ms_per_execute']:.3f} -> {new['ms_per_execute']:.3f} ms/execute",
        flush=True,
    )
    return dict(previous=old, candidate=new, replay=execution)
