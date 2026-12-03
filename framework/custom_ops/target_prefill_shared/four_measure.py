"""Four-gear, one-process prompt schedule, memory accounting and archived comparisons."""

import hashlib
import json
import math
from pathlib import Path
import re
import shlex

from graphs import c, require
from context_measure import timings
from measure import compare_generation
from run_workspace import request_summary, memory
from history import suite

ROLES = {"64": "target_prefill", **{g: "target_prefill" + g for g in ("128", "256", "512")}}
PREFIX = 897


def identities(models):
    registry, sets = {}, {}
    for gear, model in models.items():
        hashes, names = set(), set()
        for r in model["weights"]:
            name, sha, n = r["name"], r["sha256"], r["bytes"]
            require(
                name == Path(name).name and name not in names and n > 0, "invalid external basename: " + name
            )
            names.add(name)
            hashes.add(sha)
            if sha not in registry:
                rec = {k: r[k] for k in ("path", "bytes", "sha256")}
                c.verify(rec)
                registry[sha] = rec
            require(registry[sha]["bytes"] == n, "same digest with different sizes")
        require(hashes, "no compiled external weights for M" + gear)
        sets[gear] = hashes
    common = set.intersection(*sets.values())
    total = sum(r["bytes"] for r in registry.values())
    return registry, dict(
        union_bytes=total,
        common_bytes=sum(registry[k]["bytes"] for k in common),
        unique_payloads=len(registry),
        by_gear={g: sum(registry[k]["bytes"] for k in s) for g, s in sets.items()},
    )


def plans(folder, original, stock, new, registry):
    lines = c.verify(original).read_text().splitlines()
    require(lines[-1] == "done" and set(stock) == set(new) == set(ROLES), "incomplete four-gear plan")
    for g, role in ROLES.items():
        (i,) = (i for i, line in enumerate(lines) if shlex.split(line)[:2] == ["graph", role])
        end = lines.index("end", i)
        a, b = stock[g], new[g]
        require(
            shlex.split(lines[i])[2:] == [a["om"]["path"], a["om"]["sha256"]] and a["abi"] == b["abi"],
            "different measured Prefill or port ABI: " + role,
        )
        specs = [
            " ".join(map(str, [mark, t["name"], t["dtype"], len(t["shape"]), *t["shape"]]))
            for mark, k in (("I", "inputs"), ("O", "outputs"))
            for t in b["abi"][k]
        ]
        require(lines[i + 1 : end] == specs, "changed existing ports for " + role)
        lines[i] = f"graph {role} " + json.dumps(str(c.verify(b["om"]))) + " " + b["om"]["sha256"]
        lines[end:end] = [
            "W "
            + json.dumps(r["name"])
            + " "
            + json.dumps(registry[r["sha256"]]["path"])
            + f" {r['sha256']} {r['bytes']}"
            for r in sorted(b["weights"], key=lambda r: r["name"])
        ]
    (pos,) = (i + 1 for i, s in enumerate(lines) if s.startswith("draft_prefill_policy "))
    out = {}
    for policy in ("all", "used"):
        f = folder / (policy + ".plan")
        f.write_text("\n".join([*lines[:pos], "prefill_residency " + policy, *lines[pos:], ""]))
        out[policy] = c.identity(f)
    return out


def render(prompts):
    return "QWEN35_PROMPT_BATCH_V1\n" + "".join(
        f'{p["id"]} "{",".join(map(str, p["tokens"]))}"\n' for p in prompts
    )


def mixed_batch(folder, baseline):
    catalog = suite.load_prompts(None)
    groups = {}
    reports = {}
    for group in ("short", "long"):
        cap = baseline["captures"][group]
        index = c.read(c.verify(cap["index"]))
        prompts = [dict(p) for p in catalog if p["group"] == group]
        require(
            index["fake_acl"] is False
            and index["models_reused_across_prompts"]
            and index["model_sha256"] == baseline["plan"]["sha256"]
            and [v["id"] for v in index["cases"]] == [p["id"] for p in prompts],
            "invalid archived " + group + " batch",
        )
        for p in prompts:
            ref = cap["reports"][p["id"]]
            old = c.read(c.verify(ref))
            p["tokens"] = old["prompt_token_ids"]
            reports[p["id"]] = ref
        require(
            hashlib.sha256(render(prompts).encode()).hexdigest() == index["prompt_batch_sha256"],
            "archived prompt bytes differ for " + group,
        )
        groups[group] = prompts
    require((len(groups["short"]), len(groups["long"])) == (8, 12), "expected the 20-prompt suite")
    # Spread the 12 long prompts over the run while preserving the order within each cohort.
    queues = {g: iter(v) for g, v in groups.items()}
    order = [next(queues["long" if (i + 1) * 12 // 20 > i * 12 // 20 else "short"]) for i in range(20)]
    path = folder / "mixed-prompts.txt"
    path.write_text(render(order))
    return dict(prompts=order, batch=c.identity(path), reports=reports)


def gears(tokens, available):
    result = []
    left = len(tokens)
    while left:
        g = next(n for n in sorted(available, reverse=True) if left > n - 64)
        result.append(g)
        left -= min(left, g)
    return result


def used_gears(history):
    return set(g for p in history["prompts"] for g in gears(p["tokens"], (64, 128, 256, 512)))


def memory_report(capture, expected_gears, registry, models, prompts):
    n = 5 + len(expected_gears)
    allocation = memory(capture, True, model_count=n)
    lines = Path(c.verify(allocation["log"])).read_text(errors="replace").splitlines()
    expected = {ROLES[str(g)] for g in expected_gears}
    loads = [m[1] for line in lines if (m := re.search(r"\bload graph=([^ ]+) model=", line))]
    require(
        len(loads) == len(set(loads)) == n
        and set(loads)
        == expected | {"draft", "draft_static64", "draft_context64", "target_prefill_head", "target_verify"},
        "wrong resident graph set or a model was reloaded",
    )
    require(
        sum("process pid=" in line for line in lines) == 1
        and [m[1] for line in lines if (m := re.match(r"\[prompt-batch\] (\S+) start mode=dflash", line))]
        == [p["id"] for p in prompts],
        "mixed prompts did not run in order in a single process",
    )
    rows = {}
    for line in lines:
        m = re.search(
            r"device-memory phase=(\S+) graph=(\S+) pool=(\S+) query_status=0 free_bytes=(\d+) total_bytes=(\d+)",
            line,
        )
        if m and int(m[5]) > 0:
            rows[(m[1], m[2], m[3])] = (int(m[4]), int(m[5]))
    keys = [
        ("before_models", "all"),
        ("after_prefix_check", "all"),
        ("after_release", "all"),
        *(("after_load_and_io", g) for g in loads),
        *(("before_load", g) for g in expected),
        *(("after_weight_upload", g) for g in expected),
        *(("after_external_load", g) for g in expected),
        *(("after_prompt", p["id"]) for p in prompts),
    ]
    pool = next((k for k in ("HBM", "DDR") if all((*key, k) in rows for key in keys)), None)
    require(
        pool and len({rows[(phase, graph, pool)][1] for phase, graph in keys}) == 1,
        "incomplete memory snapshots for residency",
    )

    def free(phase, g="all"):
        return rows[phase, g, pool][0]

    total = rows["before_models", "all", pool][1]
    initial = free("before_models")
    ready = free("after_load_and_io", loads[-1])
    warmed = [free("after_prompt", p["id"]) for p in prompts]
    deltas = {g: free("before_load", g) - free("after_load_and_io", g) for g in loads if g in expected}
    expected_weights = set(r["sha256"] for g in expected_gears for r in models[str(g)]["weights"])
    count = sum(registry[k]["bytes"] for k in expected_weights)
    binds = {}
    for line in lines:
        m = re.search(
            r"prefill-weights graph=(\S+) names=(\d+) new_bytes=(\d+) pool_bytes=(\d+) allocated_bytes=(\d+) unique_payloads=(\d+)",
            line,
        )
        if m:
            binds[m[1]] = list(map(int, m.groups()[1:]))
    require(
        set(binds) == expected
        and sum(v[1] for v in binds.values()) == count
        and max(v[2] for v in binds.values()) == count
        and max(v[4] for v in binds.values()) == len(expected_weights)
        and all(binds[ROLES[str(g)]][0] == len(models[str(g)]["weights"]) for g in expected_gears),
        "runner did not upload the expected union once",
    )
    tail = next(
        (
            m
            for line in lines
            if (
                m := re.search(
                    r"cleanup_end released_models=(\d+) allocated_device_bytes=(\d+) freed_device_bytes=(\d+) errors=(\d+)",
                    line,
                )
            )
        ),
        None,
    )
    require(tail and int(tail[1]) == n and tail[2] == tail[3] and tail[4] == "0", "incomplete cleanup")
    return dict(
        pool=pool,
        resident=n,
        loaded=loads,
        workspace=allocation["shared_bytes"],
        weights=count,
        allocated_weight_bytes=max(v[3] for v in binds.values()),
        bindings=binds,
        prefill_incremental_bytes=deltas,
        prefill_model_bytes={
            g: free("after_weight_upload", g) - free("after_external_load", g) for g in deltas
        },
        prefill_load_sum=sum(deltas.values()),
        before_models_free=initial,
        device_total=total,
        ready_free=ready,
        load_delta=initial - ready,
        last_prompt_delta=initial - warmed[-1],
        sampled_run_delta=initial - min(ready, *warmed),
        sampled_device_used=total - min(ready, *warmed),
        after_check_delta=initial - free("after_prefix_check"),
        released_free=free("after_release"),
        log=allocation["log"],
    )


def summarize_capture(history, files, plan, residents):
    rows = []
    for p in history["prompts"]:
        old = c.read(c.verify(history["reports"][p["id"]]))
        b = c.read(c.verify(files[p["id"]]))
        require(
            b["abi"] == old["abi"] and b["protocol"] == dict(old["protocol"], max_resident_models=residents),
            "unexpected protocol/ABI change at " + p["id"],
        )
        for i, r in enumerate(timings(b, p, plan, context=True)):
            rows.append(dict(r, prompt=p["id"], group=p["group"], repetition=i))
    groups = {}
    for group in ("all", "short", "long"):
        part = [r for r in rows if group == "all" or r["group"] == group]
        summary = request_summary(part)
        summary["gear_calls"] = {g: sum(len(x["prefill_m" + g]) for x in part) for g in ROLES}
        groups[group] = summary
    return groups


def agreement(history, old, new):
    results = {}
    for p in history["prompts"]:
        k = p["id"]
        a, b = (c.read(c.verify(files[k]))["dflash"] for files in (old, new))
        diff = compare_generation(a, b)
        if diff["round_traces_matched"] != 3:
            for i, (first, second) in enumerate(zip(a["measurements"], b["measurements"], strict=True)):
                ra, rb = first["rounds"], second["rounds"]
                if ra != rb:
                    offset = next((j for j, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb)))
                    diff["first_round_difference"] = dict(
                        repetition=i, index=offset, old=ra[offset : offset + 1], new=rb[offset : offset + 1]
                    )
                    break
        results[k] = diff
    return dict(
        tokens=sum(v["matching_repetitions"] for v in results.values()),
        traces=sum(v["round_traces_matched"] for v in results.values()),
        per_prompt=results,
    )


def check_probe(history, raw, available):
    probe = raw["prefill_check"]
    prompt = next(p for p in history["prompts"] if len(p["tokens"]) >= PREFIX)
    require(
        probe["prompt"] == prompt["id"]
        and probe["rows"] == PREFIX
        and probe["result"]["gears"] == gears(prompt["tokens"][:PREFIX], available),
        "incorrect mixed-tail dispatch",
    )
    hashes = probe["result"]["sha256"]
    expect = {k for k in hashes if re.fullmatch(r"t\d+_(recurrent|conv|key|value)\.current", k)}
    draft = {k for k in hashes if re.fullmatch(r"d\d+_(key|value)\.current", k)}
    require(
        len(expect) == 64
        and len(draft) == 10
        and set(hashes) == expect | draft | {"prefill_head_input", "features"}
        and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values()),
        "incomplete committed prefix state",
    )
    return probe["result"]


def compare(folder, history, baseline, runs, specs):
    old_files = history["reports"]
    # The reference has a six-model process for each cohort, both here have one mixed process.
    groups = {"archive": summarize_capture(history, old_files, baseline["plan"], 6)}
    for group, z in groups["archive"].items():
        saved = baseline["groups"][group]["candidate"]
        require(
            z["tokens"] == saved["tokens"]
            and z["gear_calls"] == saved["gear_calls"]
            and all(
                math.isclose(z[k]["p95_ms"], saved[k]["p95_ms"], rel_tol=1e-10)
                for k in ("prefill", "decode", "total")
            )
            and math.isclose(z["generation_tok_s"], saved["generation_tok_s"], rel_tol=1e-10),
            "archived denominator mismatch: " + group,
        )
    probes = {}
    for policy, cap in runs.items():
        resident = cap["memory"]["resident"]
        groups[policy] = summarize_capture(history, cap["reports"], specs[policy], resident)
        probes[policy] = check_probe(
            history,
            c.read(c.verify(cap["index"])),
            tuple(map(int, ROLES)) if policy == "all" else used_gears(history) | {64},
        )
    matches = {
        "archive/all": agreement(history, old_files, runs["all"]["reports"]),
        "used/all": agreement(history, runs["used"]["reports"], runs["all"]["reports"]),
    }
    trace_file = folder / "agreement.json"
    c.write(trace_file, matches)
    print("Generation comparison (archive split / mixed on-demand / mixed four resident)", flush=True)
    for g in ("all", "short", "long"):
        a, b, n = (groups[k][g] for k in ("archive", "used", "all"))
        print(
            f"{g} Generation tok/s "
            + " / ".join(f"{x['generation_tok_s']:.3f}" for x in (a, b, n))
            + f" ({100 * (n['generation_tok_s'] / b['generation_tok_s'] - 1):+.2f}% vs mixed control)",
            flush=True,
        )
        for phase in ("prefill", "decode", "total"):
            print(
                f"  {phase} mean/P50/P95 ms "
                + " -> ".join(
                    "/".join(f"{x[phase][k]:.3f}" for k in ("mean_ms", "median_ms", "p95_ms"))
                    for x in (a, b, n)
                ),
                flush=True,
            )
    n = groups["all"]["all"]
    print(
        "Formal Prefill calls by rows",
        n["gear_calls"],
        "Draft/Verify",
        n["draft"]["count"],
        n["verify"]["count"],
        flush=True,
    )
    signatures = {k: {f: v[f] for f in ("anchor", "sha256")} for k, v in probes.items()}
    same = signatures["used"] == signatures["all"]
    print(
        f"Separate {PREFIX}-token prefix: {probes['used']['gears']} -> {probes['all']['gears']}, "
        f"anchor and {len(signatures['all']['sha256'])} complete tensor hashes match {same}",
        flush=True,
    )
    if not same:
        print(
            "Prefix anchors used/all",
            probes["used"]["anchor"],
            probes["all"]["anchor"],
            "different buffers",
            [k for k, v in probes["used"]["sha256"].items() if v != probes["all"]["sha256"].get(k)],
            flush=True,
        )
    for label, z in matches.items():
        print(
            f"Tokens/stops {label} {z['tokens']}/60, full proposal/Verify traces {z['traces']}/60", flush=True
        )
        for name, d in z["per_prompt"].items():
            if d["differences"] or d.get("first_round_difference"):
                print(
                    "First difference", name, d["differences"][:1], d.get("first_round_difference"), flush=True
                )
                break
    print("Formal output tokens", n["tokens"], "accepted/proposed", n["accepted"], n["proposed"], flush=True)
    return dict(
        groups=groups,
        probe=probes,
        prefix_matched=same,
        agreement=c.identity(trace_file),
        matches={k: {f: z[f] for f in ("tokens", "traces")} for k, z in matches.items()},
    )
