"""Build the checked-out runner and verify real generation against the frozen FP16 reference."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import traceback

from assets import HERE, LOCK, bindings, checked, read, require, sha


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def pinned_plan(ref, label):
    expected = LOCK["plan_sha256" if label == "combined" else "fp16_plan_sha256"]
    require(ref["sha256"] == expected, f"wrong {label} plan")
    plan = checked(ref)
    if label == "combined":
        models = {}
        for line in plan.read_text().splitlines():
            fields = shlex.split(line)
            if fields[:1] == ["graph"]:
                models[fields[1]] = fields[3]
            elif fields[:1] == ["static_gear64"]:
                models["draft_static64"] = fields[2]
        require(models == LOCK["graphs"], "different nine-OM model set")
    return plan


def shared_pool(plan, log):
    names, payloads = {}, {}
    role = None
    for line in plan.read_text().splitlines():
        f = shlex.split(line)
        if f[:1] == ["graph"]:
            role = f[1]
        elif f[:1] == ["W"]:
            names[role] = names.get(role, 0) + 1
            require(payloads.setdefault(f[3], int(f[4])) == int(f[4]), "inconsistent weight extent")
    rows = re.findall(
        r"prefill-weights graph=(\S+) names=(\d+) new_bytes=(\d+) pool_bytes=(\d+)"
        r" allocated_bytes=\d+ unique_payloads=(\d+)",
        log,
    )
    size = sum(payloads.values())
    require(
        len(rows) == len(names) == 4
        and {r[0]: int(r[1]) for r in rows} == names
        and sum(int(r[2]) for r in rows) == size == max(int(r[3]) for r in rows)
        and max(int(r[4]) for r in rows) == len(payloads),
        "shared Prefill uploads differ from the plan",
    )
    return size


def summarize(index_path, label, digest, log):
    index = read(index_path)
    require(
        index["status"] in ("PASS", "PASS_WITH_OBSERVATIONS")
        and index["fake_acl"] is False
        and index["low_memory"]
        and index["models_reused_across_prompts"]
        and index["model_sha256"] == digest
        and index["prompt_batch_sha256"] == LOCK["batch_sha256"],
        "not the measured hardware protocol",
    )
    require(
        hashlib.sha256(canonical(index["prefill_check"])).hexdigest() == LOCK["prefix_897_sha256"],
        "897-token prefix state or gear order differs",
    )
    h = hashlib.sha256()
    records, timings = {}, []
    for item in index["cases"]:
        name = item["id"]
        require(name not in records and re.fullmatch(r"[A-Za-z0-9_-]+", name), "unexpected case ID")
        path = Path(str(index_path) + ".cases") / (name + ".json")
        r = read(path)
        require(
            path == Path(item["report"])
            and r["cpu_fallback"] is False
            and r["device_id"] == 0
            and r["model"]["sha256"] == digest
            and r["protocol"]["warmup"] == 1
            and r["protocol"]["repetitions"] == 3
            and r["protocol"]["round_trace_enabled"]
            and r["limits"] == {"max_new_tokens": 128, "max_draft_tokens": 15},
            "wrong case protocol for " + name,
        )
        ms = r["dflash"]["measurements"]
        require(len(ms) == 3, "missing repetitions for " + name)
        records[name] = [[m["generated_token_ids"], m["stop_reason"], m["rounds"]] for m in ms]
        h.update(canonical([name, r["prompt_token_ids"], records[name]]) + b"\n")
        for m in ms:
            lat = m["latency_ms"]
            require(
                all(math.isfinite(lat[k]) and lat[k] > 0 for k in ("model_total", "prefill", "decode")),
                "invalid request timing for " + name,
            )
            timings.append((name, len(m["generated_token_ids"]), lat))
    require(len(records) == 20 and len(timings) == 60, "incomplete 20-prompt run")
    text = log.read_text()
    end = re.search(
        r"cleanup_end released_models=9 allocated_device_bytes=(\d+) freed_device_bytes=(\d+) errors=0", text
    )
    require(end and end[1] == end[2], "incomplete device cleanup")

    def free(phase, graph):
        (value,) = re.findall(
            rf"device-memory phase={phase} graph={graph} pool=HBM query_status=0 free_bytes=(\d+)", text
        )
        return int(value)

    memory = free("before_models", "all") - free("after_load_and_io", "target_verify")
    summary = dict(outputs_sha256=h.hexdigest(), ready_hbm_mib=memory / 2**20, groups={})
    for group in ("all", "short", "long"):
        rows = [v for v in timings if group == "all" or v[0].startswith("long_") == (group == "long")]
        times = sorted(v[2]["model_total"] for v in rows)
        summary["groups"][group] = s = dict(
            tok_s=1000 * sum(v[1] for v in rows) / sum(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            prefill_ms=sum(v[2]["prefill"] for v in rows) / len(rows),
        )
        print(
            f"RESULT {label} {group} {s['tok_s']:.3f} tok/s, P95 {s['p95_ms']:.2f} ms, Prefill {s['prefill_ms']:.2f} ms"
        )
    return records, summary


def verify(archive, out, state, rebuild_models, reuse=None):
    trial, env = bindings(archive)
    plans = {k: pinned_plan(trial["plans"][k], k) for k in ("fp16", "combined")}
    cmd = read(checked(trial["captures"]["combined"]["command"]))
    batch = Path(cmd[cmd.index("--prompt-batch") + 1])
    require(sha(batch) == LOCK["batch_sha256"], "different frozen prompt batch")
    from source_check import check_sources

    air = out / "air" if rebuild_models else None
    if air:
        air.mkdir()
    check_sources(trial, out, air)
    if rebuild_models:
        from rebuild import rebuild

        plans["combined"] = rebuild(trial, plans["combined"], air, out, env, reuse)
    build = out / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            HERE.parents[1] / "runtime/cpp",
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DQWEN35_DFLASH_BUILD_TESTS=OFF",
            "-DASCENDCL_ROOT=" + os.environ["CANN_ROOT"],
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        ["cmake", "--build", build, "--target", "qwen35_dflash_acl_runner", "--parallel", "2"],
        check=True,
        env=env,
    )
    runner = build / "qwen35_dflash_acl_runner"
    state["runner_sha256"] = sha(runner)
    reference = None
    for label, plan in plans.items():
        idx, log = out / (label + ".json"), out / (label + ".log")
        digest = sha(plan)
        argv = [
            runner,
            "--model-kind",
            "chunk",
            "--mode",
            "dflash",
            "--model",
            plan,
            "--model-sha256",
            digest,
            "--prompt-batch",
            batch,
            "--prompt-batch-sha256",
            LOCK["batch_sha256"],
            "--output",
            idx,
            "--eos-token-ids",
            "248044",
            "--pad-token-id",
            "0",
            "--device-id",
            "0",
            "--max-new-tokens",
            "128",
            "--max-draft-tokens",
            "15",
            "--warmup",
            "1",
            "--repetitions",
            "3",
            "--trace-rounds",
            "--low-memory",
            "--check-prefill-prefix",
            "897",
        ]
        print(f"Running {label}: 20 prompts, K15, 1 warmup + 3 measurements", flush=True)
        with log.open("x") as f:
            rc = subprocess.run(argv, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        require(rc == 0, f"{label} runner exited {rc}; see {log}")
        records, state[label] = summarize(idx, label, digest, log)
        state[label]["plan"] = str(plan)
        state[label]["plan_sha256"] = digest
        state[label]["shared_prefill_bytes"] = shared_pool(plan, log.read_text())
        if reference is None:
            reference = records
        differences = [
            (name, i)
            for name, rows in records.items()
            for i, measurement in enumerate(rows)
            if reference.get(name, [None] * 3)[i] != measurement
        ]
        state[label]["differences"] = differences
        require(
            not differences and state[label]["outputs_sha256"] == LOCK["fp16_outputs_sha256"],
            f"{label} differs from frozen FP16 reference; first differing fresh measurements {differences[:3]}",
        )
        print(
            f"CHECK {label} tokens/stops 60/60, full traces 60/60, prefix 897 PASS, "
            f"shared weights {state[label]['shared_prefill_bytes']} bytes, ready HBM {state[label]['ready_hbm_mib']:.2f} MiB"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--rebuild", action="store_true", help="build the selected packages and four final OMs")
    ap.add_argument(
        "--reuse-packages", type=Path, metavar="PRIOR_RUN", help="rebuild OMs using verified prior packages"
    )
    args = ap.parse_args()
    archive = args.archive.resolve(strict=True)
    out = Path(tempfile.mkdtemp(prefix="best310p3-", dir=archive.parent))
    reuse = args.reuse_packages.resolve(strict=True) if args.reuse_packages else None
    state = dict(
        status="FAILED", reference_plan_sha256=LOCK["plan_sha256"], rebuilt=bool(args.rebuild or reuse)
    )
    print("RUN", out, flush=True)
    try:
        with (archive.parent / ".draft-head-full-device0.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.seek(0)
            lock.truncate()
            lock.write(str(out) + "\n")
            lock.flush()
            with tempfile.TemporaryDirectory(prefix="q35-", dir="/tmp") as short_tmp:
                os.environ.update(
                    TMPDIR=short_tmp,
                    TMP=short_tmp,
                    TEMP=short_tmp,
                    ASCEND_WORK_PATH=str(out),
                    ASCEND_CACHE_PATH=str(out / "cache"),
                    ASCEND_PROCESS_LOG_PATH=str(out / "cann-log"),
                )
                (out / "cache").mkdir()
                (out / "cann-log").mkdir()
                verify(archive, out, state, state["rebuilt"], reuse)
        state["status"] = "VERIFIED_310P3"
    except Exception as exc:
        state["error"] = str(exc)
        traceback.print_exc()
    (out / "result.json").write_text(json.dumps(state, indent=2) + "\n")
    print(state["status"], "REPORT", out / "result.json", flush=True)
    raise SystemExit(state["status"] != "VERIFIED_310P3")
