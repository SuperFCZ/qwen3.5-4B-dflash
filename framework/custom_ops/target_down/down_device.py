"""Alternate resident models on device 0. Only ExecuteAsync and Synchronize are timed."""

# ruff: noqa: E402 -- use the receiver's public AscendCL bridge.
from contextlib import ExitStack
import ctypes as ct
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "target_prefill_shared"))
from device import Acl, Model, P, SIZE, Weights


def run(spec):
    api = Acl(spec["bridge"])
    models, cases = spec["models"], spec["cases"]
    with ExitStack() as stack:
        api.call("aclInit", None)
        stack.callback(api.call, "aclFinalize")
        api.call("aclrtSetDevice", 0)
        stack.callback(api.call, "aclrtResetDevice", 0)
        stream = P()
        api.call("aclrtCreateStream", ct.byref(stream))
        stack.callback(api.call, "aclrtDestroyStream", stream)
        size = spec["workspace"]
        for m in models.values():
            work, wt = SIZE(), SIZE()
            api.call("aclmdlQuerySize", os.fsencode(m["om"]), ct.byref(work), ct.byref(wt))
            size = max(size, work.value)
        ws = api.allocate(stack, size, huge=True), size
        shared = Weights(api, stack)
        handles = {}
        for name, m in models.items():
            records = m.get("weights", [])
            slots, _ = shared.bind(records)
            h = Model(api, stack, m, ws, "external" if records else "stock", slots)
            h.io(stack, m["abi"], [], slots)
            handles[name] = h

        def execute(mode, label, poison):
            try:
                return handles[mode].run(cases[label], stream, poison)
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(f"{mode}/{label}: {error}") from error

        for label in cases:
            for mode in models:
                for poison in (0x7F, 0xFF):
                    execute(mode, label, poison)
        if spec["repetitions"] == 0:
            return dict(checked=list(cases), executions=2 * len(cases) * len(models))
        names = list(models)
        samples = {name: [] for name in names}
        for i in range(3):
            for mode in names:
                execute(mode, spec["timed"], 0x7F)
        for rnd in range(3):
            block = {name: [] for name in names}
            for rep in range(spec["repetitions"]):
                order = names if (rnd + rep) % 2 == 0 else list(reversed(names))
                start = (rnd + rep // 2) % len(names)
                for mode in order[start:] + order[:start]:
                    block[mode].append(execute(mode, spec["timed"], 0xFF if rep % 2 else 0x7F))
            for mode in names:
                samples[mode].append(block[mode])
        return dict(samples=samples, checked=list(cases), workspace=size)


if __name__ == "__main__":
    request, result = map(Path, sys.argv[1:])
    data = run(json.loads(request.read_bytes()))
    result.write_text(json.dumps(data, allow_nan=False))
