"""Run resumable full-dataset shards and compare free-running greedy generations by question."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess

from head_graph import c, require
from dataset_inputs import BUDGET, DATASETS, EOS, VOCAB, read, write

MODES = ("fp16", "top8", "top16")


def check_inputs(frozen, capacity):
    counts = Counter()
    seen = set()
    metadata = {f["name"]: f for f in frozen["datasets"]}
    require(
        set(metadata) == set(DATASETS) and frozen["enable_thinking"] is True and frozen["chat"] is True,
        "unexpected dataset set or chat template policy",
    )
    require(
        all(f["selected_samples"] == f["total_samples"] == DATASETS[n] for n, f in metadata.items()),
        "dataset was sampled",
    )
    for p in frozen["prompts"]:
        name, file, tokens = p["id"], p["dataset"], p["tokens"]
        counts[file] += 1
        require(
            file in metadata
            and name == f"{metadata[file]['id']}_{counts[file]:06d}"
            and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
            and name not in seen,
            "invalid question ID " + name,
        )
        seen.add(name)
        require(
            tokens and all(type(t) is int and 0 <= t < VOCAB for t in tokens), "invalid tokens for " + name
        )
        require(
            len(tokens) + BUDGET <= capacity,
            f"{name}: {len(tokens)} input tokens + {BUDGET} generation budget exceeds capacity {capacity}",
        )
    require(counts == DATASETS, "incomplete or duplicated questions")


def batches(rows, size):
    require(size > 0, "shard size must be positive")
    for file in DATASETS:
        group = [p for p in rows if p["dataset"] == file]
        for i in range(0, len(group), size):
            yield f"{Path(file).stem}-{i + 1:04d}-{min(i + size, len(group)):04d}", group[i : i + size]


def batch_text(group):
    return "QWEN35_PROMPT_BATCH_V1\n" + "".join(
        f'{p["id"]} "{",".join(map(str, p["tokens"]))}"\n' for p in group
    )


def plan_shape(plan):
    lines = [shlex.split(s) for s in c.verify(plan).read_text().splitlines()]
    (capacity,) = (int(v[1]) for v in lines if v[:1] == ["capacity"] and int(v[2]) == VOCAB)
    roles = []
    for v in lines:
        if v[:2] == ["graph", "draft"]:
            roles.append(v[3])
            v[2:] = ["<proposal>"]
        elif v[:1] == ["static_gear64"]:
            roles.append(v[2])
            v[1:] = ["<proposal64>"]
    require(len(roles) == 2, "missing C16/C64 proposal OMs")
    return lines, capacity, tuple(roles)


def run_batch(d, group, mode, plan, runner, reference, env, progress):
    txt = d / "prompts.txt"
    txt.write_text(batch_text(group))
    cmd = list(reference)

    def replace(flag, val):
        require(cmd.count(flag) == 1, "missing or duplicate archived flag " + flag)
        cmd[cmd.index(flag) + 1] = str(val)

    if "--check-prefill-prefix" in cmd:
        i = cmd.index("--check-prefill-prefix")
        del cmd[i : i + 2]
    require(
        Path(cmd[0]) == c.verify(runner)
        and cmd[cmd.index("--mode") + 1] == "dflash"
        and cmd[cmd.index("--device-id") + 1] == "0"
        and cmd[cmd.index("--max-draft-tokens") + 1] == "15"
        and cmd[cmd.index("--eos-token-ids") + 1] == str(EOS)
        and cmd[cmd.index("--pad-token-id") + 1] == "0"
        and "--trace-rounds" in cmd
        and "--low-memory" in cmd,
        "different generation protocol",
    )
    index = d / "batch.json"
    for flag, value in (
        ("--model", c.verify(plan)),
        ("--model-sha256", plan["sha256"]),
        ("--prompt-batch", txt),
        ("--prompt-batch-sha256", c.sha(txt)),
        ("--output", index),
        ("--max-new-tokens", BUDGET),
        ("--warmup", 0),
        ("--repetitions", 1),
    ):
        replace(flag, value)
    c.write(d / "command.json", cmd)
    names = [p["id"] for p in group]
    started = 0
    log = d / "runner.log"
    with (
        log.open("x") as dest,
        subprocess.Popen(
            cmd, cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as proc,
    ):
        for line in proc.stdout:
            dest.write(line)
            m = re.fullmatch(r"\[prompt-batch\] (\S+) start mode=dflash\s*", line)
            if m:
                require(started < len(names) and m[1] == names[started], "runner changed prompt order")
                started += 1
                if started == 1 or started % 32 == 0 or started == len(names):
                    dest.flush()
                    progress(started)
                    print(f"Running {mode} {d.name}: question {started}/{len(names)}", flush=True)
        rc = proc.wait()
    require(
        rc == 0 and started == len(names),
        f"{mode} returned {rc} after {started}/{len(names)} starts; see {log}",
    )
    idx = c.read(index)
    require(
        idx["status"] in ("PASS", "PASS_WITH_OBSERVATIONS")
        and idx["fake_acl"] is False
        and idx["models_reused_across_prompts"]
        and idx["low_memory"]
        and idx["model_sha256"] == plan["sha256"]
        and idx["prompt_batch_sha256"] == c.sha(txt)
        and [x["id"] for x in idx["cases"]] == names,
        "invalid or incomplete hardware batch " + str(index),
    )
    hashes = {}
    for item in idx["cases"]:
        path = Path(str(index) + ".cases") / (item["id"] + ".json")
        require(
            path.resolve() == Path(item["report"]).resolve()
            and item["status"] in ("PASS", "PASS_WITH_OBSERVATIONS"),
            "wrong per-case report " + item["id"],
        )
        hashes[item["id"]] = c.sha(path)
    digest = d / "reports.sha256.json"
    write(digest, hashes)
    return dict(
        index=c.identity(index),
        digests=c.identity(digest),
        batch=c.identity(txt),
        command=c.identity(d / "command.json"),
    )


def verify_saved_batch(capture, group, plan, batch_sha):
    index = c.verify(capture["index"])
    idx = read(index)
    hashes = read(c.verify(capture["digests"]))
    names = [p["id"] for p in group]
    c.verify(capture["batch"])
    require(
        capture["batch"]["sha256"] == batch_sha
        and idx["model_sha256"] == plan["sha256"]
        and idx["prompt_batch_sha256"] == batch_sha
        and [r["id"] for r in idx["cases"]] == names
        and set(hashes) == set(names),
        "bad archived shard",
    )
    for name in names:
        require(
            c.sha(Path(str(index) + ".cases") / (name + ".json")) == hashes[name],
            "changed per-question evidence for " + name,
        )


def case_measurement(path, digest, prompt, plan):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == digest, "changed question report " + str(path))
    record = json.loads(payload)
    proto = record["protocol"]
    require(
        record["status"] in ("PASS", "PASS_WITH_OBSERVATIONS")
        and record["cpu_fallback"] is False
        and record["device_id"] == 0
        and record["model"]["sha256"] == plan["sha256"]
        and record["prompt_token_ids"] == prompt["tokens"]
        and record["eos_token_ids"] == [EOS]
        and proto["warmup"] == 0
        and proto["repetitions"] == 1
        and proto["round_trace_enabled"]
        and proto["dflash_speculation_policy"] == "always_on"
        and proto["model_load_excluded_from_latency"]
        and record["limits"] == {"max_new_tokens": BUDGET, "max_draft_tokens": 15},
        "wrong generation " + str(path),
    )
    (m,) = record["dflash"]["measurements"]
    tokens = m["generated_token_ids"]
    require(
        0 < len(tokens) <= BUDGET
        and all(type(t) is int and 0 <= t < VOCAB for t in tokens)
        and (
            (m["stop_reason"] == "eos" and tokens[-1] == EOS)
            or (m["stop_reason"] == "max_new_tokens" and len(tokens) == BUDGET and tokens[-1] != EOS)
        ),
        "invalid stop or truncated sequence " + str(path),
    )
    offset = proposed = accepted = 0
    data = m["rounds"]
    for j, r in enumerate(data):
        emitted, offered, acc, target = (
            r[k]
            for k in (
                "emitted_token_ids",
                "proposed_token_ids",
                "accepted_draft_token_ids",
                "target_token_ids",
            )
        )
        require(
            r["committed_prefix_length"] == len(prompt["tokens"]) + offset
            and r["stage"] == ("target_prefill" if j == 0 else "target_verify")
            and emitted
            and emitted == target[: len(emitted)] == tokens[offset : offset + len(emitted)]
            and len(target) == len(offered) + 1
            and len(offered) <= 15
            and acc == offered[: len(acc)] == target[: len(acc)]
            and (len(acc) == len(offered) or offered[len(acc)] != target[len(acc)]),
            "invalid round trace " + str(path),
        )
        offset += len(emitted)
        proposed += len(offered)
        accepted += len(acc)
    st = m["stage_ms"]
    v = st.get("target_verify", [])
    draft = st.get("draft", [])
    require(
        offset == len(tokens)
        and len(v) == len(draft) == len(data) - 1
        and (accepted, proposed) == (m["counters"]["accepted_draft_tokens"], m["counters"]["drafted_tokens"]),
        "incomplete trace or timing " + str(path),
    )
    lat = m["latency_ms"]
    require(
        all(
            math.isfinite(x) and x >= 0
            for x in [lat["model_total"], lat["prefill"], lat["decode"], *v, *draft]
        )
        and lat["model_total"] > 0,
        "invalid latency in " + str(path),
    )
    metrics = dict(
        tokens=len(tokens),
        stop=m["stop_reason"],
        ms=lat["model_total"],
        prefill=lat["prefill"],
        decode=lat["decode"],
        rounds=len(v),
        draft_ms=sum(draft),
        verify_ms=sum(v),
        accepted=accepted,
        proposed=proposed,
    )
    return m, metrics, (record["abi"], proto)


def agreement(base, other):
    a, b = base["generated_token_ids"], other["generated_token_ids"]
    position = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    same = position == len(a) == len(b)
    stop = base["stop_reason"] == other["stop_reason"]
    ar, br = base["rounds"], other["rounds"]
    result = dict(tokens=same, stop=stop, exact=same and stop, traces=ar == br)
    if not same:
        result["first_token"] = dict(
            position=position + 1,
            fp16=a[position] if position < len(a) else None,
            candidate=b[position] if position < len(b) else None,
        )
    if not result["traces"]:
        result["first_round"] = 1 + next(
            (i for i, (x, y) in enumerate(zip(ar, br)) if x != y), min(len(ar), len(br))
        )
    return result


def compare_group(d, group, plans, captures):
    locations = {}
    for mode, cap in captures.items():
        idx = c.verify(cap["index"])
        require(
            c.sha(c.verify(cap["batch"])) == hashlib.sha256(batch_text(group).encode()).hexdigest(),
            "shard inputs changed",
        )
        locations[mode] = (Path(str(idx) + ".cases"), read(c.verify(cap["digests"])))
    rows = []
    for p in group:
        measurements, timings, contracts = {}, {}, []
        for mode, (folder, hashes) in locations.items():
            m, v, contract = case_measurement(folder / (p["id"] + ".json"), hashes[p["id"]], p, plans[mode])
            measurements[mode], timings[mode] = m, v
            contracts.append(contract)
        require(
            all(v == contracts[0] for v in contracts),
            "different Target ABI or timing protocol for " + p["id"],
        )
        matches = {k: agreement(measurements["fp16"], m) for k, m in measurements.items() if k != "fp16"}
        rows.append(dict(id=p["id"], dataset=p["dataset"], line=p["line"], modes=timings, matches=matches))
    path = d / "questions.json"
    write(path, rows)
    return c.identity(path)


def summarize(rows):
    modes = tuple(rows[0]["modes"])
    result = dict(questions=len(rows), modes={}, matches={})
    for k in modes:
        data = [r["modes"][k] for r in rows]
        times = sorted(v["ms"] for v in data)
        token_count = sum(r["tokens"] for r in data)
        rounds = sum(r["rounds"] for r in data)
        result["modes"][k] = dict(
            generated=token_count,
            tok_s=1000 * token_count / sum(times),
            mean_ms=sum(times) / len(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            draft_ms=sum(r["draft_ms"] for r in data) / rounds if rounds else None,
            verify_ms=sum(r["verify_ms"] for r in data) / rounds if rounds else None,
            decode_ms=sum(r["decode"] for r in data) / len(times),
            rounds=rounds,
            accepted=sum(r["accepted"] for r in data),
            proposed=sum(r["proposed"] for r in data),
            stops=dict(Counter(r["stop"] for r in data)),
        )
        if k != "fp16":
            matches = [r["matches"][k] for r in rows]
            result["matches"][k] = {
                name: sum(r[name] for r in matches) for name in ("tokens", "stop", "exact", "traces")
            }
            result["matches"][k]["first_examples"] = [
                dict(id=r["id"], line=r["line"], **r["matches"][k])
                for r in rows
                if not r["matches"][k]["exact"]
            ][:3]
    if "top16" in modes:
        result["top16_restored"] = sum(
            r["matches"]["top16"]["exact"] and not r["matches"]["top8"]["exact"] for r in rows
        )
        result["top16_new_difference"] = sum(
            r["matches"]["top8"]["exact"] and not r["matches"]["top16"]["exact"] for r in rows
        )
    return result


def display(label, value):
    n = value["questions"]
    for k, x in value["modes"].items():
        z = value["matches"].get(k)
        match = (
            f" token+stop {z['exact']}/{n}, tokens {z['tokens']}/{n}, stops {z['stop']}/{n}, traces {z['traces']}/{n}"
            if z
            else " reference"
        )
        print(
            f"DATASET {label} {k}:{match}; {x['tok_s']:.3f} tok/s, request P95 {x['p95_ms']:.2f} ms, "
            f"generated {x['generated']}, verify rounds {x['rounds']}",
            flush=True,
        )
        if z and z["first_examples"]:
            print("FIRST", label, k, z["first_examples"][0], flush=True)
    if "top16_restored" in value:
        print(
            "TOP16 vs TOP8",
            label,
            "restored",
            value["top16_restored"],
            "new differences",
            value["top16_new_difference"],
            flush=True,
        )
