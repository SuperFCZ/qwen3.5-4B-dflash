"""Compare fixed, real post-norm proposal blocks. The formal mixed generations run separately."""

from contextlib import ExitStack
import ctypes as ct
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target_prefill_shared"))
from device import Acl, Model, P, SIZE, require


def roots(spec, stack, models):
    api = Acl(spec["bridge"])
    api.call("aclInit", None)
    stack.callback(api.call, "aclFinalize")
    api.call("aclrtSetDevice", 0)
    stack.callback(api.call, "aclrtResetDevice", 0)
    stream = P()
    api.call("aclrtCreateStream", ct.byref(stream))
    stack.callback(api.call, "aclrtDestroyStream", stream)
    size = spec["workspace"]
    for model in models.values():
        work, weight = SIZE(), SIZE()
        api.call("aclmdlQuerySize", os.fsencode(model["om"]), ct.byref(work), ct.byref(weight))
        size = max(size, work.value)
    ws = (api.allocate(stack, size, huge=True), size)
    handles = {}
    for mode, m in models.items():
        h = Model(api, stack, m, ws, "stock", {})
        h.io(stack, m["abi"], [], {})
        handles[mode] = h
    return api, stream, handles


def call(api, stream, h, x, poison):
    data = np.ascontiguousarray(x, dtype="<f2").view("u1").ravel()
    addr, n, cap = h.buffers[0, "hidden"]
    require(data.size == n, "wrong hidden size")
    api.transfer(addr, data)
    if cap > n:
        api.call("aclrtMemset", addr + n, cap - n, 0, cap - n)
    for (out, _), (ptr, _, padded) in h.buffers.items():
        if out:
            api.call("aclrtMemset", ptr, padded, poison, padded)
    begin = time.perf_counter_ns()
    api.call("aclmdlExecuteAsync", h.id, *h.data, stream)
    api.call("aclrtSynchronizeStream", stream)
    ms = (time.perf_counter_ns() - begin) / 1e6
    ids = None
    logits = None
    for (out, name), (ptr, logical, padded) in h.buffers.items():
        if out:
            b = np.empty(logical, np.uint8)
            api.call("sw_copy", b.ctypes.data, ptr, logical, 0)
            if name == "ids":
                ids = b.view("<i8")
            elif name == "logits":
                logits = b.view("<f2").reshape(len(x), -1)
            else:
                raise ValueError("unexpected output " + name)
        else:
            api.equal(ptr, data, "read-only hidden")
        api.equal(ptr - 512, h.canary, name + " prefix")
        api.equal(ptr + padded, h.canary, name + " suffix")
    require(ids is not None and len(ids) == len(x), "missing Top-1 rows")
    return ms, ids, logits


def safe_ids(ids, n):
    require(np.all((ids >= 0) & (ids < n)), "invalid vocabulary id")


def compare_logits(ids, y):
    require(np.isfinite(y).all(), "nonfinite logits")
    choices = np.argmax(y, axis=1)
    require(np.array_equal(choices, ids), "device ArgMax differs from first max of its FP16 logits")


def margins(y, ids):
    best = y[np.arange(len(ids)), ids].astype("f4")
    y[np.arange(len(ids)), ids] = -np.inf
    return best - y.max(axis=1).astype("f4")


def basis(rows, k):
    positions = [0, 1, 15, 16, 31, 32, 63, 64, 127, 128, k // 2 - 1, k // 2, k - 33, k - 2, k - 1]
    cols = np.array([positions[i % len(positions)] % k for i in range(rows)])
    x = np.zeros((rows, k), "<f2")
    x[np.arange(rows), cols] = np.where(np.arange(rows) % 2, -1.0, 1.0)
    return x, cols


def hidden_tensor(spec):
    dims = tuple(spec["shape"])
    require(len(dims) == 3 and all(type(n) is int and n > 0 for n in dims), "invalid hidden corpus shape")
    require(Path(spec["hidden"]).stat().st_size == 2 * math.prod(dims), "wrong FP16 hidden corpus size")
    return np.memmap(spec["hidden"], "<f2", mode="r", shape=dims)


def audit(spec, d):
    mode = spec["mode"]
    x = hidden_tensor(spec)
    num, rows, k = x.shape
    n = spec["n"]
    w = np.memmap(spec["fp16"], "<f2", mode="r", shape=(n, k))
    q = np.memmap(spec["codes"], np.int8, mode="r", shape=(n, k))
    s = np.fromfile(spec["scales"], "<f2").astype("f4")
    ids = np.full((num, rows), -1, "<i8")
    delta = np.full((num, rows), np.nan, "<f4")
    selected = list(range(num)) if mode == "fp16" else spec["audit_blocks"]
    worst = 0.0
    with ExitStack() as stack:
        api, stream, hs = roots(spec, stack, {mode: spec["model"]})
        h = hs[mode]
        probe, idx = basis(rows, k)
        expected = w[:, idx].T.astype("f4") if mode == "fp16" else q[:, idx].T.astype("f4") * s
        expected *= probe[np.arange(rows), idx, None].reshape(rows, 1)
        _, b, logits = call(api, stream, h, probe, 127)
        compare_logits(b, logits)
        error = np.abs(logits.astype("f4") - expected)
        wrong = int(np.count_nonzero(error > np.maximum(np.abs(expected) * 0.006, 2.0**-14)))
        require(
            wrong == 0,
            f"one-hot weight/scale layout differs at {wrong}/{error.size} logits, max {error.max():g}",
        )
        cols = np.unique(np.linspace(0, n - 1, min(n, 257), dtype=int))
        ref = w[cols].astype("f4") if mode == "fp16" else (q[cols].astype("f4") * s[cols, None])
        if mode in ("weight-oracle", "w8a16", "w8a16-split"):
            ref = ref.astype("<f2").astype("f4")
        for j, i in enumerate(selected):
            _, out, y = call(api, stream, h, x[i], 255 if j % 2 else 127)
            safe_ids(out, n)
            compare_logits(out, y)
            if i in spec["audit_blocks"]:
                a = x[i].astype("f4")
                if mode.startswith("w8a8"):
                    sr = np.max(np.abs(a), axis=1, keepdims=True) / 127.0
                    safe = np.where(sr == 0, 1.0, sr)
                    a = np.clip(np.rint(a / safe), -127, 127) * safe
                exp = a @ ref.T
                e = np.linalg.norm(y[:, cols].astype("f4") - exp) / max(float(np.linalg.norm(exp)), 1e-9)
                worst = max(worst, float(e))
            ids[i] = out
            delta[i] = margins(y, out)
    require(
        worst < 0.04,
        f"real-hidden sampled-column normalized RMS error {worst:.5g}; check physical layout or scaling",
    )
    np.save(d / "ids.npy", ids)
    np.save(d / "margins.npy", delta)
    return dict(
        cases=len(selected),
        basis_logits=error.size,
        basis_mismatches=wrong,
        basis_max_abs=float(error.max()),
        real_relative_rms_max=worst,
    )


def distribution(samples):
    return dict(
        n=len(samples), p50=statistics.median(samples), p95=sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
    )


def paired(spec, d):
    x = hidden_tensor(spec)
    expected = {m: np.load(v, mmap_mode="r") for m, v in spec["audit_ids"].items()}
    names = list(spec["models"])
    ids = {m: np.full(x.shape[:2], -1, "<i8") for m in names}
    series = {m: [] for m in names}
    per_round = {m: [] for m in names}
    with ExitStack() as stack:
        api, stream, hs = roots(spec, stack, spec["models"])
        for m in names:
            for i in range(5):
                call(api, stream, hs[m], x[i % len(x)], 127)
        for rep in range(3):
            times = {m: [] for m in names}
            order = range(len(x)) if rep != 1 else reversed(range(len(x)))
            for i in order:
                start = (rep + i) % len(names)
                for m in names[start:] + names[:start]:
                    ms, v, _ = call(api, stream, hs[m], x[i], 127 if (rep + i) % 2 else 255)
                    safe_ids(v, spec["n"])
                    if rep:
                        require(np.array_equal(ids[m][i], v), "repeat Top-1 drift at " + m)
                    if expected[m][i, 0] >= 0:
                        require(np.array_equal(expected[m][i], v), "ids-only and logits graph differ at " + m)
                    ids[m][i] = v
                    times[m].append(ms)
            for m in names:
                series[m].extend(times[m])
                per_round[m].append(distribution(times[m]))
    for m in names:
        np.save(d / (m + "-ids.npy"), ids[m])
    (d / "samples.json").write_text(json.dumps(series))
    return {m: dict(**distribution(series[m]), rounds=per_round[m]) for m in names}


if __name__ == "__main__":
    path = Path(sys.argv[1])
    s = json.loads(path.read_bytes())
    result = (audit if s["phase"] == "audit" else paired)(s, path.parent)
    (path.parent / "stats.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
