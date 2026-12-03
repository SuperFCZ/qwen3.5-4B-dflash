"""Device worker for one measured load order. Inputs and checks stay outside Execute+Sync."""

import ctypes as ct
import hashlib
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

P = ct.c_void_p
SIZE = ct.c_size_t
BYTES = ct.c_char_p
INT = ct.c_int
U32 = ct.c_uint32
PTR = ct.POINTER
DTYPE = {
    "float32": 0,
    "float16": 1,
    "int8": 2,
    "int32": 3,
    "uint8": 4,
    "int16": 6,
    "uint16": 7,
    "uint32": 8,
    "int64": 9,
    "uint64": 10,
    "float64": 11,
    "bool": 12,
}
CHUNK = 8 * 1024**2
GUARD = 512


def align(n, unit):
    return (n + unit - 1) // unit * unit


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Acl:
    def __init__(self, bridge):
        self.lib = ct.CDLL(str(bridge))
        signatures = {
            "aclInit": (INT, [BYTES]),
            "aclFinalize": (INT, []),
            "aclrtSetDevice": (INT, [INT]),
            "aclrtResetDevice": (INT, [INT]),
            "aclrtCreateStream": (INT, [PTR(P)]),
            "aclrtDestroyStream": (INT, [P]),
            "aclrtSynchronizeStream": (INT, [P]),
            "aclrtFree": (INT, [P]),
            "aclrtMemset": (INT, [P, SIZE, INT, SIZE]),
            "aclmdlQuerySize": (INT, [BYTES, PTR(SIZE), PTR(SIZE)]),
            "sw_load": (INT, [BYTES, P, SIZE, SIZE, PTR(BYTES), PTR(P), PTR(SIZE), PTR(U32)]),
            "sw_operation": (BYTES, []),
            "aclGetRecentErrMsg": (BYTES, []),
            "sw_alloc": (INT, [PTR(P), SIZE, INT]),
            "sw_info": (INT, [INT, PTR(SIZE), PTR(SIZE)]),
            "sw_copy": (INT, [P, P, SIZE, INT]),
            "sw_dims": (INT, [P, INT, SIZE, PTR(ct.c_int64), SIZE, PTR(SIZE)]),
            "aclmdlCreateDesc": (P, []),
            "aclmdlDestroyDesc": (INT, [P]),
            "aclmdlGetDesc": (INT, [P, U32]),
            "aclmdlUnload": (INT, [U32]),
            "aclmdlCreateDataset": (P, []),
            "aclmdlDestroyDataset": (INT, [P]),
            "aclCreateDataBuffer": (P, [P, SIZE]),
            "aclDestroyDataBuffer": (INT, [P]),
            "aclmdlAddDatasetBuffer": (INT, [P, P]),
            "aclmdlExecuteAsync": (INT, [U32, P, P, P]),
        }
        for side in ("Input", "Output"):
            signatures["aclmdlGetNum" + side + "s"] = (SIZE, [P])
            signatures["aclmdlGet" + side + "SizeByIndex"] = (SIZE, [P, SIZE])
            signatures["aclmdlGet" + side + "DataType"] = (INT, [P, SIZE])
        signatures["aclmdlGetInputNameByIndex"] = (BYTES, [P, SIZE])
        for n, (out, args) in signatures.items():
            fn = getattr(self.lib, n)
            fn.restype, fn.argtypes = out, args
        self.scratch = np.empty(CHUNK, dtype=np.uint8)

    def call(self, fn, *args):
        rc = getattr(self.lib, fn)(*args)
        if rc:
            detail = self.lib.sw_operation() if fn == "sw_load" else b""
            recent = self.lib.aclGetRecentErrMsg() or b""
            raise RuntimeError(
                f"{fn} {(detail or b'').decode(errors='replace')} returned {rc}: "
                + recent.decode(errors="replace")
            )

    def own(self, stack, make, release, *args):
        obj = getattr(self.lib, make)(*args)
        if not obj:
            raise RuntimeError("null result from " + make)
        stack.callback(self.call, release, obj)
        return obj

    def allocate(self, stack, n, huge=False):
        ptr = P()
        self.call("sw_alloc", ct.byref(ptr), n, int(huge))
        require(ptr.value is not None, "empty allocation")
        stack.callback(self.call, "aclrtFree", ptr)
        return ptr.value

    def memory(self):
        out = {}
        for pool, which in (("HBM", 1), ("DDR", 0)):
            free, total = SIZE(), SIZE()
            rc = self.lib.sw_info(which, ct.byref(free), ct.byref(total))
            out[pool] = dict(status=rc, free=free.value, total=total.value)
        require(
            any(x["status"] == 0 and 0 < x["total"] and x["free"] <= x["total"] for x in out.values()),
            "device has no usable memory counter",
        )
        return out

    def transfer(self, address, array):
        for pos in range(0, array.size, CHUNK):
            n = min(CHUNK, array.size - pos)
            self.call("sw_copy", address + pos, array.ctypes.data + pos, n, 1)

    def equal(self, address, expected, label):
        for pos in range(0, expected.size, CHUNK):
            n = min(CHUNK, expected.size - pos)
            view = self.scratch[:n]
            self.call("sw_copy", view.ctypes.data, address + pos, n, 0)
            other = expected[pos : pos + n]
            if not np.array_equal(view, other):
                i = int(np.flatnonzero(view != other)[0])
                raise RuntimeError(
                    f"{label}: first byte difference at {pos + i}, wanted {other[i]}, got {view[i]}"
                )


@lru_cache(maxsize=128)
def mapped(path):
    return np.memmap(path, np.uint8, mode="r")


class Weights:
    """Populate arenas lazily per model and reuse matching immutable payloads across both handles."""

    def __init__(self, api, stack):
        self.api, self.stack, self.slots = api, stack, {}

    def bind(self, records):
        missing = {}
        for r in records:
            key = (r["sha256"], r["bytes"])
            if key not in self.slots:
                missing[key] = r
        group = []
        used = 0

        def upload(entries, storage):
            if not entries:
                return
            base = self.api.allocate(self.stack, storage, huge=True)
            for key, r, offset, cap in entries:
                array = mapped(r["path"])
                require(array.size == r["bytes"], "weight length changed: " + r["path"])
                require(hashlib.sha256(array).hexdigest() == r["sha256"], "weight changed: " + r["path"])
                ptr = base + offset
                self.api.transfer(ptr, array)
                if cap != array.size:
                    self.api.call("aclrtMemset", ptr + array.size, cap - array.size, 0, cap - array.size)
                self.slots[key] = (ptr, cap, r)

        for key, r in missing.items():
            cap = align(r["bytes"], GUARD)
            if used and used + cap > 256 * 1024**2:
                upload(group, used)
                group, used = [], 0
            group.append((key, r, used, cap))
            used += cap
        upload(group, used)
        return (
            {r["name"]: self.slots[r["sha256"], r["bytes"]][:2] for r in records},
            sum(key[1] for key in missing),
        )

    def verify(self):
        for ptr, _, r in self.slots.values():
            self.api.equal(ptr, mapped(r["path"]), "shared weight " + r["name"])


class Model:
    def __init__(self, api, stack, model, workspace, method, slots):
        self.api = api
        records = model.get("weights", [])
        registered = records if method == "external" else []
        n = len(registered)
        names = (BYTES * n)(*[r["name"].encode() for r in registered])
        ptrs = (P * n)(*[slots[r["name"]][0] for r in registered])
        sizes = (SIZE * n)(*[align(r["bytes"], 32) for r in registered])
        self.id = U32()
        api.call("sw_load", os.fsencode(model["om"]), *workspace, n, names, ptrs, sizes, ct.byref(self.id))
        stack.callback(api.call, "aclmdlUnload", self.id)
        self.desc = api.own(stack, "aclmdlCreateDesc", "aclmdlDestroyDesc")
        api.call("aclmdlGetDesc", self.desc, self.id)
        self.data = []
        self.buffers = {}
        self.canary = np.full(GUARD, 0xA5, np.uint8)
        self.io_bytes = 0

    def io(self, stack, abi, weights, slots):
        api = self.api
        for out, side in enumerate(("inputs", "outputs")):
            specs = abi[side] if out else [*abi[side], *weights]
            word = "Output" if out else "Input"
            count = getattr(api.lib, "aclmdlGetNum" + word + "s")(self.desc)
            require(count == len(specs), f"unexpected {word} count {count}, wanted {len(specs)}")
            ds = api.own(stack, "aclmdlCreateDataset", "aclmdlDestroyDataset")
            self.data.append(ds)
            for i, s in enumerate(specs):
                rank, dims = SIZE(), (ct.c_int64 * 128)()
                api.call("sw_dims", self.desc, out, i, dims, len(dims), ct.byref(rank))
                dtype = getattr(api.lib, "aclmdlGet" + word + "DataType")(self.desc, i)
                n = getattr(api.lib, "aclmdlGet" + word + "SizeByIndex")(self.desc, i)
                logical = math.prod(s["shape"]) * np.dtype(s["dtype"]).itemsize
                require(
                    list(dims[: rank.value]) == s["shape"] and dtype == DTYPE[s["dtype"]] and n >= logical,
                    f"{word} {i} {s['name']} physical ABI differs, dims {list(dims[: rank.value])}, dtype {dtype}, bytes {n}",
                )
                if not out and i >= len(abi["inputs"]):
                    actual_name = (api.lib.aclmdlGetInputNameByIndex(self.desc, i) or b"").decode()
                    require(
                        actual_name.rsplit("/", 1)[-1].split(":")[0] == s["name"],
                        "weight port order: " + actual_name,
                    )
                    ptr, cap = slots[s["name"]]
                    require(logical == s["bytes"] and n <= cap, "weight storage differs: " + s["name"])
                else:
                    cap = align(n, 32)
                    base = api.allocate(stack, cap + 2 * GUARD)
                    api.call("aclrtMemset", base, cap + 2 * GUARD, 0xA5, cap + 2 * GUARD)
                    ptr = base + GUARD
                    self.io_bytes += cap + 2 * GUARD
                    self.buffers[out, s["name"]] = ptr, logical, cap
                buf = api.own(stack, "aclCreateDataBuffer", "aclDestroyDataBuffer", ptr, n)
                api.call("aclmdlAddDatasetBuffer", ds, buf)

    def run(self, case, stream, poison):
        api = self.api
        writes = case["mutations"]
        for (out, name), (ptr, logical, cap) in self.buffers.items():
            if out:
                api.call("aclrtMemset", ptr, cap, poison, cap)
            else:
                v = mapped(case["inputs"][name]["path"])
                require(v.size == logical, "wrong saved input " + name)
                api.transfer(ptr, v)
                if cap > logical:
                    api.call("aclrtMemset", ptr + logical, cap - logical, 0, cap - logical)
        begin = time.perf_counter_ns()
        api.call("aclmdlExecuteAsync", self.id, *self.data, stream)
        api.call("aclrtSynchronizeStream", stream)
        elapsed = (time.perf_counter_ns() - begin) / 1e6
        for (out, name), (ptr, logical, cap) in self.buffers.items():
            expected = case["golden"][name] if out else writes.get(name, case["inputs"][name])
            a = mapped(expected["path"])
            require(a.size == logical, "wrong archive size " + name)
            api.equal(ptr, a, ("output/" if out else "input-after/") + name)
            if not out and cap > logical:
                api.equal(ptr + logical, np.zeros(cap - logical, np.uint8), "input padding/" + name)
            api.equal(ptr - GUARD, self.canary, "prefix guard/" + name)
            api.equal(ptr + cap, self.canary, "suffix guard/" + name)
        return elapsed


def worker(spec):
    api = Acl(spec["bridge"])
    order = spec["order"]
    controls = spec["models"]
    cases = spec["cases"]
    mode = spec["method"]
    repeats = spec["repetitions"]
    result = dict(memory={}, uploads={}, io_bytes={}, query={}, measured={}, checks={}, survivors=[])
    where = result["memory"]
    calls = 0
    with ExitStack() as ctx:
        api.call("aclInit", None)
        ctx.callback(api.call, "aclFinalize")
        api.call("aclrtSetDevice", 0)
        ctx.callback(api.call, "aclrtResetDevice", 0)
        stream = P()
        api.call("aclrtCreateStream", ct.byref(stream))
        ctx.callback(api.call, "aclrtDestroyStream", stream)
        with ExitStack() as session:
            pool = Weights(api, session)
            for gear in order:
                a, b = SIZE(), SIZE()
                api.call("aclmdlQuerySize", os.fsencode(controls[gear]["om"]), ct.byref(a), ct.byref(b))
                result["query"][gear] = dict(work=a.value, weight=b.value)
            where["initial"] = api.memory()
            ws = max(spec["workspace"], *(x["work"] for x in result["query"].values()))
            workspace = (api.allocate(session, ws, huge=True), ws)
            result["workspace"] = ws
            where["workspace"] = api.memory()
            handles, lives = {}, {}
            for gear in order:
                m = controls[gear]
                slots, new_bytes = pool.bind(m.get("weights", []))
                result["uploads"][gear] = new_bytes
                where["weights" + gear] = api.memory()
                stack = session.enter_context(ExitStack())
                lives[gear] = stack
                h = handles[gear] = Model(api, stack, m, workspace, mode, slots)
                where["loaded" + gear] = api.memory()
                h.io(stack, m["abi"], m["weights"] if mode == "inputs" else [], slots)
                result["io_bytes"][gear] = h.io_bytes
                where["io" + gear] = api.memory()
                first = next(k for k, v in cases.items() if v["gear"] == gear and v["timed"])
                h.run(cases[first], stream, 0xFF)
                where["ready" + gear] = api.memory()

            def execute(name):
                nonlocal calls
                case = cases[name]
                calls += 1
                value = handles[case["gear"]].run(case, stream, 0x7F if calls % 2 else 0xFF)
                result["checks"][name] = result["checks"].get(name, 0) + 1
                return value

            # Tail cases use their own frozen starting states, including in-place KV writes.
            for labels in spec["pairs"]:
                for k in labels:
                    execute(k)
                for k in reversed(labels):
                    execute(k)
            full_pairs = [a for a in spec["pairs"] if all(cases[k]["timed"] for k in a)]
            for i in range(spec["warmups"] + repeats):
                for pair in full_pairs:
                    for name in pair if order[0] == "256" else reversed(pair):
                        ms = execute(name)
                        if i >= spec["warmups"]:
                            result["measured"].setdefault(name, []).append(ms)
            where["after_alternation"] = api.memory()
            lives[order[0]].close()
            where["after_first_unload"] = api.memory()
            for k, v in cases.items():
                if v["gear"] == order[1]:
                    execute(k)
                    result["survivors"].append(k)
            lives[order[1]].close()
            pool.verify()
            result["verified_pool_bytes"] = sum(key[1] for key in pool.slots)
        where["after_release"] = api.memory()
    return result


if __name__ == "__main__":
    spec, output = map(Path, sys.argv[1:])
    row = worker(json.loads(spec.read_text()))
    output.write_text(json.dumps(row, indent=2) + "\n")
