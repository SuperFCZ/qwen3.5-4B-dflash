"""Target MLP Down rewrites on public GE dataflow. Weight FileConstants are never repacked."""

# ruff: noqa: E402 -- use the receiver's checked graph utilities.
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "target_prefill128"))
from wide_graph import Builder, DQ, MM, c, dtype_shape, file_path, nd_desc, node_name, require, tensor_node
from pair_graph import load_model, save_graph, spec, subgraph
from pair_reference import matrix_view

K, N = 9216, 2560
OP = "TargetDownProjection"
LAYOUTS = ("nz-nk", "blocked-nk", "nd-kn", "nd-nk", "nz-kn")
# schedule, output panel width. Packed A uses 32 or 64 rows so that A1+B1 fits in 1 MiB.
SCHEDULES = {
    "gm128": (0, 128),
    "gm160": (0, 160),
    "resident64": (1, 64),
    "packed32x64": (2, 64),
    "packed64x32": (2, 32),
}


def sites(model, rows):
    g = model.graph[0]
    tab = {v.name: v for v in g.op}
    found = {}
    for n in g.op:
        if n.type != MM:
            continue
        w = tab[node_name(n.input[1])]
        if w.type != "FileConstant" or dtype_shape(w) != (2, (K, N)):
            continue
        path = file_path(w)
        match = re.fullmatch(r"(?:body_)?layers_(\d+)_mlp_down_proj_W_q", path.name)
        require(match is not None, "unidentified Down weight: " + path.name)
        i = int(match[1])
        require(
            i not in found
            and len(n.input) == 6
            and list(n.input[3:5]) == ["", ""]
            and len(n.input_desc) in (4, 6)
            and len(n.output_desc) == 1,
            "unexpected Down operands: " + n.name,
        )
        dq, scale, row = (tab[node_name(n.input[j])] for j in (0, 2, 5))
        require(
            dq.type == DQ
            and len(dq.input) == 1
            and n.input[0] == dq.name + ":0"
            and row.type == "Reshape"
            and row.input[0] == dq.name + ":1"
            and scale.type == "FileConstant"
            and dtype_shape(scale) == (0, (1,))
            and path.stat().st_size == K * N
            and file_path(scale).stat().st_size == 4,
            "wrong scalar/per-row dequant or weight span at " + n.name,
        )
        for port, dt, ds in ((n.input_desc[0], 3, [1, rows, K]), (n.output_desc[0], 2, [1, rows, N])):
            require(
                port.dtype in (0, dt) and (not port.shape.dim or list(port.shape.dim) == ds),
                "different projection dtype/shape: " + n.name,
            )
        found[i] = dict(
            node=n.name,
            x=dq.input[0],
            q=n.input[0],
            row_scale=n.input[5],
            weight=n.input[1],
            weight_scale=n.input[2],
            weight_file=str(path),
            scale_file=str(file_path(scale)),
        )
        cast = tab[node_name(dq.input[0])]
        if cast.type == "Cast" and len(cast.input) == 1 and cast.attr["dst_type"].i == 1:
            mul = tab[node_name(cast.input[0])]
            if mul.type == "Mul" and len(mul.input) == 2 and mul.output_desc[0].dtype == 1:
                parents = [tab[node_name(e)].output_desc[int(e.rsplit(":", 1)[1])] for e in mul.input]
                if all(d.dtype == 2 for d in parents):
                    found[i]["product"] = dict(
                        cast=cast.name, mul=mul.name, lhs=mul.input[0], rhs=mul.input[1]
                    )
    require(set(found) == set(range(32)), f"expected 32 Target Down nodes, got {len(found)}")
    return found


def variants(rows, layout, custom=True, product=False):
    choices = {16: [], 64: ["rows32"], 128: ["rows64"], 256: ["rows64", "rows128"], 512: ["rows256"]}[
        rows
    ].copy()
    if product:
        choices.append("half-mul")
    if custom and layout in LAYOUTS:
        if layout != "blocked-nk" and (rows >= 128 or layout in ("nd-kn", "nd-nk", "nz-kn")):
            choices.append("gm128")
            if rows >= 128:
                choices.append("gm160")
        if layout in ("nz-nk", "blocked-nk"):
            if rows >= 64:
                choices.append("resident64")
            choices.append("packed32x64")
            if rows >= 64:
                choices.append("packed64x32")
    return choices


def replacement(original, site, index, rows, mode, layout):
    b = Builder(type(original))
    b.prefix = f"target_down_l{index}_{mode}_"
    if mode.startswith("rows"):
        part = int(mode.removeprefix("rows"))
        require(0 < part < rows and rows % part == 0, "invalid Down row partition")
        results = []
        for off in range(0, rows, part):
            q = b.slice_rows("q" + str(off), site["q"], 3, [1, rows, K], 1, off, part)
            scale = b.slice_rows("scale" + str(off), site["row_scale"], 1, [rows], 0, off, part)
            mm = type(original)()
            mm.CopyFrom(original)
            mm.name = b.prefix + "mm" + str(off)
            mm.input[0], mm.input[5] = q, scale
            nd_desc(mm.input_desc[0], mm.input_desc[0].name, 3, [1, part, K])
            nd_desc(mm.input_desc[-1], mm.input_desc[-1].name, 1, [part])
            nd_desc(mm.output_desc[0], mm.output_desc[0].name, 2, [1, part, N])
            results.append(b.add(mm))
        out = b.join("join", results, 2, part, N)
    else:
        schedule, width = SCHEDULES[mode]
        require(mode in variants(rows, layout), "incompatible physical Down weight layout")
        q = site["q"]
        xshape = [1, rows, K]
        if schedule == 2:
            tm = min(rows, 32 if width == 64 else 64)
            dims = [rows // tm, tm, K // 32, 32]
            resh = b.op(
                "split_rows",
                "Reshape",
                [(q, "x", 3, xshape), (b.const(dims), "shape", 7, [4])],
                [("y", 3, dims)],
            )
            xshape = [rows // tm, K // 32, tm, 32]
            q = b.op(
                "pack_a",
                "Transpose",
                [(resh, "x", 3, dims), (b.const([0, 2, 1, 3]), "perm", 7, [4])],
                [("y", 3, xshape)],
            )
        out = b.op(
            "project",
            OP,
            [
                (q, "x", 3, xshape),
                (site["weight"], "weight", 3, [K, N]),
                (site["weight_scale"], "weight_scale", 1, [1]),
                (site["row_scale"], "row_scale", 1, [rows]),
            ],
            [("y", 2, [1, rows, N])],
        )
        op = b.nodes[node_name(out)]
        for a, v in (("schedule", schedule), ("tile_n", width), ("weight_layout", LAYOUTS.index(layout))):
            op.attr[a].i = v
    nodes = list(b.nodes.values())
    require(nodes[-1].name == node_name(out), "unpublished Down epilogue")
    nodes[-1].name = original.name
    return nodes


def rewrite(model, layers, rows, mode, layout, *, indices=None):
    if mode == "native":
        return
    g = model.graph[0]
    names = {n.name for n in g.op}
    work = {layers[i]["node"]: (i, layers[i]) for i in (layers if indices is None else indices)}
    if mode == "half-mul":
        pairs = {s["product"]["cast"]: s["product"] for _, s in work.values()}
        for n in g.op:
            if n.name in pairs:
                operands = pairs[n.name]
                dims = [1, rows, K]
                n.CopyFrom(
                    tensor_node(
                        type(n),
                        n.name,
                        "Mul",
                        [(operands["lhs"], "x1", 2, dims), (operands["rhs"], "x2", 2, dims)],
                        [("y", 2, dims)],
                    )
                )
        used = {node_name(e) for n in g.op for e in n.input if e} | {node_name(e) for e in g.output}
        unused = {s["mul"] for s in pairs.values()} - used
        for j in reversed(range(len(g.op))):
            if g.op[j].name in unused:
                del g.op[j]
        for j, n in enumerate(g.op):
            n.id = j
        return
    for j in reversed(range(len(g.op))):
        n = g.op[j]
        if n.name not in work:
            continue
        i, site = work.pop(n.name)
        add = replacement(n, site, i, rows, mode, layout)
        require(not names.intersection(v.name for v in add[:-1]), "Down graph name collision")
        names.update(v.name for v in add[:-1])
        del g.op[j]
        for v in reversed(add):
            g.op.insert(j, v)
    require(not work, "missing Down node in rewrite")
    for i, n in enumerate(g.op):
        n.id = i


def emit(d, desc, src, rows, mode, layout=None, *, full=False):
    model = load_model(desc, src["air"])
    nodes = sites(model, rows)
    if full:
        rewrite(model, nodes, rows, mode, layout)
        rec = save_graph(d, model, src["abi"])
        return dict(rec, payloads=src["payloads"])
    site = nodes[0]
    dims = [1, rows, K]
    y = spec("down", "float16", [1, rows, N])
    taps = {k: site["product"][k] for k in ("lhs", "rhs")} if "product" in site else {"x": site["x"]}
    outputs = [(site["node"] + ":0", y)]
    extra, rewires, public = [], {}, {}
    if mode == "prefix":
        outputs.extend((e, spec(k, "float16", dims)) for k, e in taps.items())
    else:
        rewrite(model, nodes, rows, mode, layout, indices=[0])
        for k, e in taps.items():
            data = tensor_node(
                type(model.graph[0].op[0]), "td_" + k, "Data", [("", "x", 2, dims)], [("y", 2, dims)]
            )
            extra.append(data)
            rewires[e] = data.name + ":0"
            public[data.name] = spec(k, "float16", dims)
    graph, abi = subgraph(
        model, src["abi"], outputs, extra, rewires, public, "target_down_" + str(rows) + "_" + mode
    )
    rec = save_graph(d, graph, abi)
    return dict(
        rec,
        weight=c.identity(site["weight_file"]),
        scale=c.identity(site["scale_file"]),
        product=all("product" in s for s in nodes.values()),
    )


def synthetic(d, rows, product):
    cols = np.unique(
        np.asarray([0, 1, 15, 16, 31, 32, 63, 64, 127, 128, 1023, K // 2 - 1, K // 2, K - 33, K - 2, K - 1])
        % K
    )
    chosen = np.resize(cols, rows)
    basis = np.zeros((rows, K), "<f2")
    basis[np.arange(rows), chosen] = np.where(np.arange(rows) % 2, -127, 127)
    stress = np.random.default_rng(3317 + rows).normal(size=(rows, K)).astype("f4")
    stress *= np.exp2(np.arange(rows) % 13 - 7).astype("f4")[:, None]
    stress = stress.astype("<f2")
    stress[0] = 0
    stress[-1, 31::32] = np.float16(-stress[-1, 31::32])
    paths = {}
    for label, x in (("basis", basis), ("stress", stress)):
        inputs = {"lhs" if product else "x": x}
        if product:
            inputs["rhs"] = (
                np.ones_like(x)
                if label == "basis"
                else np.random.default_rng(732).uniform(-2, 2, size=x.shape).astype("<f2")
            )
        paths[label] = {}
        for k, array in inputs.items():
            p = d / (label + "-" + k + ".fp16")
            array.tofile(p)
            paths[label][k] = c.identity(p)
    return paths


def identify_layout(weight, scale, basis, down, rows):
    sw = float(np.fromfile(c.verify(scale), "<f4")[0])
    raw = np.fromfile(c.verify(weight), np.int8)
    x = np.fromfile(c.verify(basis), "<f2").reshape(rows, K)
    y = np.fromfile(c.verify(down), "<f2").reshape(rows, N).astype("f4")
    require(
        np.isfinite(sw) and sw > 0 and np.isfinite(y).all() and np.all((x != 0).sum(axis=1) == 1),
        "invalid Down one-hot layout evidence",
    )
    ix = np.argmax(x != 0, axis=1)
    decoded = np.rint(y / (x[np.arange(rows), ix].astype("f4")[:, None] * np.float32(sw)))
    differences = {
        layout: int(np.count_nonzero(matrix_view(raw, layout, K, N)[ix] != decoded)) for layout in LAYOUTS
    }
    exact = [k for k, v in differences.items() if v == 0]
    return dict(layout=exact[0] if len(exact) == 1 else None, differences=differences)
