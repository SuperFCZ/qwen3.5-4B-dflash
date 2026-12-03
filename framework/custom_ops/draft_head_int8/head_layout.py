"""Black-box layout calibration and vocabulary panels for the already measured M16 operators."""

from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

from head_graph import c, require


def nz_bytes(nk):
    n, k = nk.shape
    require(n % 16 == 0 and k % 32 == 0, "unaligned vocabulary panel")
    return nk.reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3).copy().tobytes()


def discover_panels(raw, observed, indices, k):
    """Locate each NZ panel from its K32 plane stride, then verify every vocabulary column.

    A panel starting at output column s begins at byte s*K. The plane for K=32
    starts one panel-width (in 32-byte records) after the plane for K=0.
    The final panel can be shorter, and intermediate panels can have different widths.
    """
    rows, n = observed.shape
    raw = np.asarray(raw, np.int8).reshape(-1, 32)
    require(raw.size == k * n and k % 32 == 0 and n % 16 == 0, "wrong known source extent")
    indices = np.asarray(indices)
    next_plane = np.flatnonzero(indices // 32 == 1)
    require(len(next_plane) > 0 and len(indices) == rows, "need K32 witnesses")
    widths = []
    start = 0
    while start < n:
        remaining = n - start
        base = start * (k // 32)
        options = np.arange(16, remaining + 1, 16)
        for r in next_plane:
            for j in range(16):
                options = options[raw[base + options + j, indices[r] % 32] == observed[r, start + j]]
        chosen = None
        for width in reversed(options):
            width = int(width)
            match = True
            for r, column in enumerate(indices):
                pos = base + (column // 32) * width
                if not np.array_equal(raw[pos : pos + width, column % 32], observed[r, start : start + width]):
                    match = False
                    break
            if match:
                chosen = width
                break
        require(
            chosen is not None,
            f"no verified contiguous NZ panel at vocabulary column {start}; "
            f"K32 stride candidates {options[:12].tolist()}",
        )
        widths.append(chosen)
        start += chosen
    return widths


def calibrate(folder, spec, packed, run_log, env):
    f = folder / "probe.json"
    c.write(f, spec)
    run_log([sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(f)], env, folder, "probe.log")
    widths = c.read(folder / "layout.json")["widths"]
    n, k = packed["shape"]
    require(
        sum(widths) == n and all(w > 0 and w % 16 == 0 for w in widths),
        "incomplete recovered vocabulary layout",
    )
    q = np.memmap(c.verify(packed["files"]["nk"]), np.int8, mode="r", shape=(n, k))
    path = folder / "native-b-panels.i8"
    start = 0
    with path.open("xb") as out:
        for width in widths:
            for ki in range(0, k, 32):
                q[start : start + width, ki : ki + 32].copy().tofile(out)
            start += width
    print("Native M16 Head B widths verified from full one-hot outputs:", widths, flush=True)
    return dict(file=c.identity(path), witness=c.identity(folder / "layout.json"), widths=widths)


def bank_weights(folder, packed, half=9216, tile=128):
    n, k = packed["shape"]
    require(half % tile == 0 and tile % 32 == 0 and k % 32 == 0, "invalid Cube panel")
    q = np.memmap(c.verify(packed["files"]["nk"]), np.int8, mode="r", shape=(n, k))
    banks = []
    for i, start in enumerate(range(0, n, 2 * half)):
        width = min(n - start, 2 * half)
        pair = np.zeros((2 * half, k), np.int8)
        pair[:width] = q[start : start + width]
        # Exact B1 carrier used by the two-output TargetGateUpPanel. The transposed
        # axes put an entire K*tile panel contiguously in memory for each output range.
        payload = pair.reshape(2 * half // tile, tile // 16, 16, k // 32, 32).transpose(0, 3, 1, 2, 4).copy()
        require(
            np.array_equal(payload.transpose(0, 2, 3, 1, 4).reshape(2 * half, k), pair), "bank packing differs"
        )
        path = folder / f"vocab-{i}.i8"
        payload.tofile(path)
        banks.append(dict(start=start, valid=width, file=c.identity(path)))
    return dict(half=half, tile=tile, banks=banks)


def bank_logits(b, q, row, scalar, records):
    k, n, m = b.k, b.n, b.rows + 1
    half, tile = records["half"], records["tile"]
    x = b.reshape("bank_activation", q, [m, k // 32, 32])
    order = b.ints("bank_perm", [1, 0, 2])
    x = b.add("pack_a", "Transpose", [("x", x), ("perm", order)], [("y", 3, [k // 32, m, 32])])
    values = []
    used = 0
    for i, bank in enumerate(records["banks"]):
        require(bank["start"] == used and 0 < bank["valid"] <= 2 * half, "non-contiguous vocabulary bank")
        stem = f"bank{i}"
        wt = b.file(stem + "_weight", bank["file"]["path"], 3, [2 * half // tile, tile // 32, k // 16, 16, 32])
        gate = b.add(
            stem,
            "TargetGateUpPanel",
            [("x", x), ("panels", wt), ("row_scale", row), ("gate_scale", scalar), ("up_scale", scalar)],
            [("gate", 2, [1, m, half]), ("up", 2, [1, m, half])],
            {"cube_dequant": ("i", 1), "prefetch_b": ("i", 1)},
        )
        for branch in (0, 1):
            amount = min(half, max(0, bank["valid"] - branch * half))
            if amount:
                edge = gate[:-1] + str(branch)
                values.append(edge if amount == half else b.slice(stem + "_tail", edge, [1, m, amount]))
        used += bank["valid"]
    require(used == n, "missing vocabulary rows")
    return b.add(
        "join_banks",
        "ConcatD",
        [(f"x{i}", v) for i, v in enumerate(values)],
        [("y", 2, [1, m, n])],
        {"N": ("i", len(values)), "concat_dim": ("i", 2)},
    )


def probe(path):
    from head_device import roots, call, basis

    spec = c.read(path)
    n, k = spec["n"], spec["shape"][-1]
    x, idx = basis(15, k)
    with ExitStack() as stack:
        api, stream, hs = roots(spec, stack, {"source": spec["model"]})
        _, _, y = call(api, stream, hs["source"], x, 127)
    s = np.fromfile(spec["scales"], "<f2").astype("f4")
    floats = y.astype("f4") * x[np.arange(15), idx, None] / s
    ints = np.rint(floats)
    err = float(np.max(np.abs(floats - ints)))
    require(
        np.isfinite(floats).all() and float(np.max(np.abs(ints))) <= 127 and err < 0.25,
        f"cannot resolve INT8 lanes: maximum fractional error {err}",
    )
    raw = np.memmap(spec["original_nz"], np.int8, mode="r", shape=(n * k,))
    widths = discover_panels(raw, ints.astype(np.int8), idx, k)
    c.write(
        path.parent / "layout.json",
        dict(widths=widths, columns=idx.tolist(), verified_lanes=int(ints.size), max_fractional_error=err),
    )


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
