"""Separate fixed-hidden rankings from complete speculative-generation behavior."""

from collections import Counter
import shlex

import numpy as np

from head_graph import c, require
from context_measure import timings
from run_workspace import request_summary
from measure import compare_generation


def roles(path):
    lines = c.verify(path).read_text().splitlines()
    found = {}
    for i, line in enumerate(lines):
        t = shlex.split(line)
        if t[:1] == ["graph"]:
            found[t[1]] = dict(path=t[2], sha256=t[3])
            if t[1] == "draft":
                s = shlex.split(lines[i + 1])
                require(s[0] == "static_gear64", "expected two static Draft OMs")
                found["draft_static64"] = dict(path=s[1], sha256=s[2])
    return found


def new_plan(folder, src, original, models, diagnostic=False):
    import json

    lines = c.verify(src).read_text().splitlines()
    (i,) = (j for j, line in enumerate(lines) if shlex.split(line)[:2] == ["graph", "draft"])
    keys = roles(src)
    for g, role in (("16", "draft"), ("64", "draft_static64")):
        expected = original[g]["om"]
        require(keys[role] == {k: expected[k] for k in ("path", "sha256")}, "wrong baseline " + role)
        m = models[g]["om"]
        head = "graph draft" if g == "16" else "static_gear64"
        lines[i + int(g == "64")] = head + " " + json.dumps(str(c.verify(m))) + " " + m["sha256"]
    if diagnostic:
        s = models["16"]["abi"]["outputs"][-1]
        require(
            s == models["64"]["abi"]["outputs"][-1] and s["name"] == "draft_head_hidden",
            "missing diagnostic ABI",
        )
        end = lines.index("end", i)
        lines.insert(end, " ".join(map(str, ("O", s["name"], s["dtype"], len(s["shape"]), *s["shape"]))))
    path = folder / "plan.txt"
    path.write_text("\n".join([*lines, ""]))
    rec = c.identity(path)
    require(
        {k: v for k, v in roles(rec).items() if not k.startswith("draft") or k == "draft_context64"}
        == {k: v for k, v in keys.items() if not k.startswith("draft") or k == "draft_context64"},
        "some nonproposal model changed",
    )
    return rec


def align_corpus(base, case_reports, lines, rows, k, blob):
    calls = []
    equal_tokens = equal_rounds = 0
    for p in base["prompts"]:
        name = p["id"]
        a = c.read(c.verify(base["reports"][name]))
        b = c.read(c.verify(case_reports[name]))
        want = a["dflash"]["measurements"][0]
        (got,) = b["dflash"]["measurements"]
        require(
            b["prompt_token_ids"] == p["tokens"] and not b["cpu_fallback"], "different capture prompt " + name
        )
        equal_tokens += (
            got["generated_token_ids"] == want["generated_token_ids"]
            and got["stop_reason"] == want["stop_reason"]
        )
        equal_rounds += got["rounds"] == want["rounds"]
        emitted = []
        for rr in got["rounds"]:
            props = rr["proposed_token_ids"]
            if props:
                require(len(calls) < len(lines), "short hidden corpus")
                gear, start, valid, anchor, count, *ids = lines[len(calls)]
                target = rr["target_token_ids"]
                require(
                    len(ids) == rows
                    and 1 <= len(props) <= count <= rows
                    and not any(ids[count:])
                    and ids[: len(props)] == props
                    and (len(props) == count or props[-1] == 248044)
                    and emitted
                    and emitted[-1] == anchor
                    and start + valid == len(p["tokens"]) + len(emitted) - 1
                    and gear == (64 if valid > 16 else 16),
                    "hidden block is not aligned to its original round: " + name,
                )
                acc = rr["accepted_draft_token_ids"]
                require(acc == props[: len(acc)] == target[: len(acc)], "invalid recorded accepted prefix")
                calls.append(
                    dict(
                        prompt=name,
                        gear=gear,
                        start=start,
                        valid=valid,
                        count=count,
                        ids=ids,
                        proposed=props,
                        target=target,
                        accepted=len(acc),
                    )
                )
            emitted.extend(rr["emitted_token_ids"])
        require(emitted == got["generated_token_ids"], "incomplete trace " + name)
    require(
        len(calls) == len(lines)
        and blob["bytes"] == len(calls) * rows * k * 2
        and {r["gear"] for r in calls} == {16, 64},
        "hidden coverage/byte count differs",
    )
    return calls, dict(tokens=equal_tokens, traces=equal_rounds, prompts=len(base["prompts"]))


def rankings(cases, candidates, margins, rows, baseline="fp16"):
    ref = candidates[baseline]
    cap = first_capture_difference = 0
    for i, r in enumerate(cases):
        k = r["count"]
        cap += k
        first_capture_difference += int(np.count_nonzero(ref[i, :k] != r["ids"][:k]))
    out = {}
    for m, z in candidates.items():
        active = equal = exact_rounds = early = 0
        by = np.zeros((rows, 2), dtype=int)
        low = np.zeros((3, 2), dtype=int)
        changes = Counter()
        gstats = Counter()
        for i, r in enumerate(cases):
            # Only compare the original real proposal (through EOS). An earlier changed id changes future prefixes.
            n = len(r["proposed"])
            gt = np.asarray(r["ids"][:n])
            cur = z[i, :n]
            diff = np.flatnonzero(cur != gt)
            active += n
            equal += n - len(diff)
            by[:n, 0] += 1
            by[:n, 1] += cur == gt
            bucket = np.digitize(margins[i, :n], [0.03125, 0.125], right=True)
            for b in range(3):
                sel = (bucket == b) & (ref[i, :n] == gt)
                low[b, 0] += int(sel.sum())
                low[b, 1] += int(np.sum((cur == gt) & sel))
            if len(diff):
                pos = int(diff[0])
                changes[pos + 1] += 1
                early += int(pos < r["accepted"])
            else:
                exact_rounds += 1
            gstats[str(r["gear"]) + "_active"] += n
            gstats[str(r["gear"]) + "_matched"] += n - len(diff)
        out[m] = dict(
            active=active,
            matched=equal,
            rate=equal / active,
            whole_proposals=exact_rounds,
            rounds=len(cases),
            first_change_inside_accepted_prefix=early,
            first_difference_1based=dict(changes),
            by_position_total_matched=by.tolist(),
            fp16_margin_bins_total_matched=low.tolist(),
            fp16_margin_upper_bounds=[0.03125, 0.125, None],
            gears=dict(gstats),
        )
    return dict(captured_active=cap, standalone_fp16_vs_captured_different=first_capture_difference, modes=out)


def summarize_e2e(history, control, plan, cap, oldplan):
    all_rows = []
    old_rows = []
    details = {}
    for p in history["prompts"]:
        name = p["id"]
        old = c.read(c.verify(control["reports"][name]))
        new = c.read(c.verify(cap["reports"][name]))
        require(
            old["abi"] == new["abi"] and old["protocol"] == new["protocol"],
            "unexpected generation ABI/protocol at " + name,
        )
        z = details[name] = compare_generation(old["dflash"], new["dflash"])
        for src, dst, ref in ((old, old_rows, oldplan), (new, all_rows, plan)):
            for i, row in enumerate(timings(src, p, ref, context=True)):
                dst.append(dict(row, prompt=name, repetition=i, group=p["group"]))
        if z["round_traces_matched"] != 3:
            for i, (a, b) in enumerate(
                zip(old["dflash"]["measurements"], new["dflash"]["measurements"], strict=True)
            ):
                av, bv = a["rounds"], b["rounds"]
                if av != bv:
                    j = next((j for j, (u, v) in enumerate(zip(av, bv)) if u != v), min(len(av), len(bv)))
                    z["first_round"] = dict(repetition=i, index=j, old=av[j : j + 1], candidate=bv[j : j + 1])
                    break
    groups = {}
    for group in ("all", "short", "long"):
        g = groups[group] = {}
        for label, source in (("fp16", old_rows), ("candidate", all_rows)):
            rows = [r for r in source if group == "all" or r["group"] == group]
            a = request_summary(rows)
            rounds = a["verify"]["count"]
            a.update(
                requests=len(rows),
                rounds=rounds,
                tokens_per_round=(a["tokens"] - len(rows)) / rounds,
                acceptance=a["accepted"] / a["proposed"],
                round_ms=sum(r["decode"] for r in rows) / rounds,
            )
            g[label] = a
    return dict(
        groups=groups,
        tokens=sum(v["matching_repetitions"] for v in details.values()),
        traces=sum(v["round_traces_matched"] for v in details.values()),
        agreement=details,
    )
