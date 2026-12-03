"""Full-vocabulary INT8 Draft Heads derived solely from the receiver's FP16 output projection."""

# ruff: noqa: E402 -- standalone hardware experiments use sibling modules.

import copy
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "target_gate_up"))
from pair_graph import DQ, MM, c, file_path, nd_desc, node_name, require, spec, tensor_node


def shape(d):
    return list(d.shape.dim)


def original(m):
    (g,) = m.graph
    table = {n.name: n for n in g.op}
    found = []
    for n in g.op:
        if n.type not in ("MatMul", "MatMulV2") or len(n.input) < 2:
            continue
        w = table[node_name(n.input[1])]
        if w.type == "FileConstant" and len(w.attr["shape"].list.i) == 2 and n.attr["transpose_x2"].b:
            found.append((n, w))
    require(len(found) == 1, "expected one FP16 vocabulary MatMul directly bound to its FileConstant")
    mm, w = found[0]
    vocab, k = map(int, w.attr["shape"].list.i)
    rows, hidden_k = shape(mm.input_desc[0])
    require(
        hidden_k == k
        and shape(mm.output_desc[0]) == [rows, vocab]
        and mm.input_desc[0].dtype == 2
        and mm.output_desc[0].dtype == 2
        and w.attr["dtype"].dt == 1
        and not mm.attr["transpose_x1"].b
        and not any(mm.input[2:]),
        "unsupported FP16 Head matrix contract",
    )
    path = file_path(w)
    offset = w.attr["offset"].i if "offset" in w.attr else 0
    require(not offset and path.stat().st_size == vocab * k * 2, "incomplete frozen Head table")
    return mm, w, rows, k, vocab


def quantize(folder, fp16, n, k):
    require(n % 16 == 0 and k % 32 == 0, "NZ axes must align")
    w = np.memmap(c.verify(fp16), "<f2", mode="r", shape=(n, k))
    nk = np.memmap(folder / "codes-nk.bin", np.int8, mode="w+", shape=(n, k))
    nz = np.memmap(folder / "codes-nz.bin", np.int8, mode="w+", shape=(k // 32, n // 16, 16, 32))
    scales = np.empty(n, "<f2")
    # Keep the native scalar-dequant intermediate inside FP16 even for worst-case signed INT8 products.
    base = 2.0 ** math.floor(math.log2(60000.0 / (k * 128**2)))
    squared = energy = max_error = 0.0
    zeros = 0
    for i in range(0, n, 1024):
        j = min(i + 1024, n)
        v = w[i:j].astype(np.float32)
        require(np.isfinite(v).all(), "nonfinite source Head")
        peak = np.max(np.abs(v), axis=1)
        zeros += int(np.count_nonzero(peak == 0))
        s = np.where(
            peak == 0, 1.0, np.maximum(peak / 127.0, float(np.nextafter(np.float16(0), np.float16(1))))
        ).astype("<f2")
        scales[i:j] = s
        q = np.clip(np.rint(v / s.astype("f4")[:, None]), -127, 127).astype(np.int8)
        nk[i:j] = q
        block = q.reshape((j - i) // 16, 16, k // 32, 32).transpose(2, 0, 1, 3)
        nz[:, i // 16 : j // 16] = block
        require(
            np.array_equal(nz[:, i // 16 : j // 16].transpose(1, 2, 0, 3).reshape(j - i, k), q),
            "bad INT8 NZ payload",
        )
        err = v - q.astype(np.float32) * s.astype(np.float32)[:, None]
        squared += float(np.sum(err * err, dtype="f8"))
        energy += float(np.sum(v * v, dtype="f8"))
        max_error = max(max_error, float(np.max(np.abs(err))))
    nk.flush()
    nz.flush()
    ratio = (scales.astype("f4") / base).astype("<f2")
    require(
        np.isfinite(ratio).all() and np.array_equal(ratio.astype("f4") * base, scales.astype("f4")),
        "cannot represent the output-channel scale exactly relative to native scalar dequant",
    )
    scales.tofile(folder / "scale.f16")
    ratio.tofile(folder / "ratio.f16")
    np.array([base], "<f4").tofile(folder / "scalar.f32")
    files = {
        key: c.identity(folder / name)
        for key, name in (
            ("nk", "codes-nk.bin"),
            ("nz", "codes-nz.bin"),
            ("scale", "scale.f16"),
            ("ratio", "ratio.f16"),
            ("scalar", "scalar.f32"),
        )
    }
    return dict(
        files=files,
        source=fp16,
        shape=[n, k],
        scalar=base,
        zero_rows=zeros,
        relative_weight_rmse=math.sqrt(squared / energy) if energy else 0.0,
        max_abs_error=max_error,
    )


def dense_control(folder, w):
    n, k = w["shape"]
    q = np.memmap(c.verify(w["files"]["nk"]), np.int8, mode="r", shape=(n, k))
    scale = np.fromfile(c.verify(w["files"]["scale"]), "<f2")
    p = folder / "dequantized-nk.fp16"
    with p.open("xb") as f:
        for i in range(0, n, 1024):
            (q[i : i + 1024].astype("f4") * scale[i : i + 1024, None].astype("f4")).astype("<f2").tofile(f)
    return c.identity(p)


def native_template(model, k, n):
    table = {x.name: x for x in model.graph[0].op}
    hits = []
    for x in table.values():
        if x.type == MM and len(x.input) > 1:
            w = table[node_name(x.input[1])]
            if w.type == "FileConstant" and list(w.attr["shape"].list.i) == [k, n]:
                hits.append(x)
    require(len(hits) == 1, "cannot locate the measured Target Verify vocabulary projection")
    mm = hits[0]
    dq = table[node_name(mm.input[0])]
    require(
        dq.type == DQ
        and len(dq.input) == 1
        and len(mm.input) == 6
        and list(mm.input[3:5]) == ["", ""]
        and table[node_name(mm.input[5])].type == "Reshape",
        "different Target W8A8 dequant ABI",
    )
    return dq, mm


class Head:
    def __init__(self, cls, root, rows, k, n):
        self.cls, self.rows, self.k, self.n = cls, rows, k, n
        self.outputs = {root: (2, [rows, k])}
        self.root = root
        self.nodes = []

    def add(self, tag, op, inputs, outputs, attrs=None, template=None):
        name = "draft_head_quant_" + tag
        require(all(z.name != name for z in self.nodes), "duplicate Head node: " + name)
        ports = [(edge, port, *self.outputs[edge]) for port, edge in inputs if edge]
        v = tensor_node(self.cls, name, op, ports, outputs)
        if template is not None:
            for key, val in template.attr.items():
                v.attr[key].CopyFrom(val)
        if any(not e for _, e in inputs):
            v.input[:] = [e for _, e in inputs]
            if template is not None and len(template.input_desc) == len(inputs):
                old = list(v.input_desc)
                del v.input_desc[:]
                pos = 0
                for i, (_, e) in enumerate(inputs):
                    d = v.input_desc.add()
                    if e:
                        d.CopyFrom(old[pos])
                        pos += 1
                    else:
                        d.CopyFrom(template.input_desc[i])
        if template is not None and len(template.input_desc) == len(v.input_desc):
            for a, b in zip(v.input_desc, template.input_desc):
                a.name = b.name
            for a, b in zip(v.output_desc, template.output_desc):
                a.name = b.name
        for key, (field, value) in (attrs or {}).items():
            setattr(v.attr[key], field, value)
        for i, (_, dt, s) in enumerate(outputs):
            self.outputs[name + ":" + str(i)] = (dt, list(s))
        self.nodes.append(v)
        return name + ":0"

    def ints(self, tag, values):
        a = np.array(values, dtype="<i4")
        e = self.add(tag, "Const", [], [("y", 7, list(a.shape))])
        v = self.nodes[-1]
        v.attr["value"].t.desc.CopyFrom(v.output_desc[0])
        v.attr["value"].t.data = a.tobytes()
        return e

    def file(self, tag, path, dt, dims):
        e = self.add(tag, "FileConstant", [], [("y", dt, dims)])
        v = self.nodes[-1]
        v.attr["dtype"].dt = {1: 0, 2: 1, 3: 2}[dt]
        v.attr["shape"].list.i[:] = dims
        v.attr["shape"].list.val_type = 2
        v.attr["file_path"].s = os.fsencode(path)
        return e

    def reshape(self, tag, e, dims):
        shape = self.ints(tag + "_dims", dims)
        return self.add(tag, "Reshape", [("x", e), ("shape", shape)], [("y", self.outputs[e][0], dims)])

    def slice(self, tag, e, dims):
        off = self.ints(tag + "_offset", [0] * len(dims))
        sz = self.ints(tag + "_size", dims)
        return self.add(
            tag, "Slice", [("x", e), ("offsets", off), ("size", sz)], [("y", self.outputs[e][0], dims)]
        )

    def logits(self, mode, fp, packed, templates=None, parts=None):
        r, k, n = self.rows, self.k, self.n
        if mode in ("fp16", "weight-oracle"):
            w = self.file("dense", fp, 2, [n, k])
            return self.add(
                "projection",
                "MatMul",
                [("x1", self.root), ("x2", w)],
                [("y", 2, [r, n])],
                {"transpose_x1": ("b", False), "transpose_x2": ("b", True)},
            )
        # The verified Target native path uses physical M16. Keep all 15 Draft rows and discard only the pad.
        a = self.slice("repeat_first", self.root, [1, k])
        x = self.add(
            "padded",
            "ConcatD",
            [("x0", self.root), ("x1", a)],
            [("y", 2, [r + 1, k])],
            {"N": ("i", 2), "concat_dim": ("i", 0)},
        )
        m = r + 1
        f = packed["files"]
        if mode.startswith("w8a16"):
            blocks = parts or [(n, f["nk"]["path"], f["scale"]["path"])]
            values = []
            for i, (cols, wp, sp) in enumerate(blocks):
                tag = f"p{i}_"
                storage = [k // 32, cols // 16, 16, 32]
                if mode == "w8a16":
                    require(len(blocks) == 1, "offline full-vocabulary NZ shape")
                    dst = self.add(tag + "nz", "Const", [], [("y", 3, storage)])
                else:
                    w = self.file(tag + "int8", wp, 3, [cols, k])
                    dst = self.add(
                        tag + "nz",
                        "TransData",
                        [("src", w)],
                        [("dst", 3, storage)],
                        {
                            "src_format": ("s", b"ND"),
                            "dst_format": ("s", b"FRACTAL_NZ"),
                            "src_subformat": ("i", 0),
                            "dst_subformat": ("i", 0),
                            "groups": ("i", 1),
                        },
                    )
                physical = self.nodes[-1].output_desc[0]
                physical.layout = "FRACTAL_NZ"
                physical.attr["format_for_int"].i = 29
                physical.attr["origin_shape"].list.i[:] = [cols, k]
                if mode == "w8a16":
                    nz = self.nodes[-1]
                    nz.attr["_out_shape_locked"].b = True
                    nz.attr["value"].t.desc.CopyFrom(physical)
                    nz.attr["value"].t.data = c.verify(f["nz"]).read_bytes()
                s = self.file(tag + "scale", sp, 2, [cols])
                y = self.add(
                    tag + "weight_only",
                    "WeightQuantBatchMatmulV2",
                    [
                        ("x", x),
                        ("weight", dst),
                        ("antiquant_scale", s),
                        ("antiquant_offset", ""),
                        ("quant_scale", ""),
                        ("quant_offset", ""),
                        ("bias", ""),
                    ],
                    [("y", 2, [m, cols])],
                    {
                        "transpose_x": ("b", False),
                        "transpose_weight": ("b", True),
                        "antiquant_group_size": ("i", 0),
                        "inner_precise": ("i", 0),
                    },
                )
                self.nodes[-1].input_desc[1].CopyFrom(physical)
                self.nodes[-1].input_desc[1].name = "weight"
                values.append(y)
            require(sum(v[0] for v in blocks) == n, "incomplete per-channel W8A16 vocabulary")
            value = (
                values[0]
                if len(values) == 1
                else self.add(
                    "join_vocab",
                    "ConcatD",
                    [(f"x{i}", v) for i, v in enumerate(values)],
                    [("y", 2, [m, n])],
                    {"N": ("i", len(values)), "concat_dim": ("i", 1)},
                )
            )
        else:
            require(mode in ("w8a8", "w8a8-kn") and templates is not None, "unknown Head variant")
            dq, mm = templates
            x3 = self.reshape("x3", x, [1, m, k])
            q = self.add(
                "dynamic_quant", DQ, [("x", x3)], [("y", 3, [1, m, k]), ("scale", 1, [1, m])], template=dq
            )
            sx = self.reshape("row_scales", q[:-1] + "1", [m])
            w = self.file("native_int8", f["kn" if mode == "w8a8-kn" else "nz"]["path"], 3, [k, n])
            s = self.file("native_scale", f["scalar"]["path"], 1, [1])
            args = [
                (name, v)
                for name, v in zip(
                    ("x1", "x2", "scale", "offset", "bias", "pertoken_scale"), (q, w, s, "", "", sx)
                )
            ]
            scaled = self.add("native_projection", MM, args, [("y", 2, [1, m, n])], template=mm)
            matrix = self.reshape("native_2d", scaled, [m, n])
            ratio = self.file("column_ratio", f["ratio"]["path"], 2, [n])
            value = self.add("column_scale", "Mul", [("x1", matrix), ("x2", ratio)], [("y", 2, [m, n])])
        return self.slice("valid_logits", value, [r, n])

    def top1(self, e):
        r, n = self.rows, self.n
        logits = self.reshape("logits3", e, [1, r, n])
        dim = self.ints("axis", 2)
        ids = self.add(
            "argmax", "ArgMaxV2", [("x", logits), ("dimension", dim)], [("y", 7, [1, r])], {"dtype": ("dt", 3)}
        )
        return self.add("ids", "Cast", [("x", ids)], [("y", 8, [1, r])], {"dst_type": ("i", 9)})


def finish(net):
    for key in ("_input_name_key", "_input_name_value"):
        net.attr[key].Clear()
    for label, i in sorted((f"input{i}".encode(), i) for i in range(len(net.input_desc))):
        net.attr["_input_name_key"].list.s.append(label)
        net.attr["_input_name_value"].list.i.append(i)
    net.attr["_input_name_key"].list.val_type = 1
    net.attr["_input_name_value"].list.val_type = 2


def standalone(source, mode, packed, templates, *, audit, fp=None, parts=None):
    mm, w, r, k, n = original(source)
    model = type(source)(
        name="draft_head_" + mode.replace("-", "_"),
        version=source.version,
        custom_version=source.custom_version,
    )
    g = model.graph.add(name=model.name)
    cls = type(mm)
    data = tensor_node(cls, "hidden", "Data", [("", "x", 2, [r, k])], [("y", 2, [r, k])])
    data.attr["index"].i = 0
    g.op.add().CopyFrom(data)
    g.input.append("hidden:0")
    b = Head(cls, "hidden:0", r, k, n)
    logits = b.logits(mode, fp or file_path(w), packed, templates, parts)
    ids = b.top1(logits)
    g.op.extend(b.nodes)
    net = g.op.add(type="NetOutput", name="NetOutput")
    outputs = [("ids", ids, 8, "int64", [1, r])]
    if audit:
        outputs.append(("logits", logits, 2, "float16", [r, n]))
    for label, e, dt, _, ds in outputs:
        net.input.append(e)
        nd_desc(net.input_desc.add(), label, dt, ds)
        g.output.append(e)
    finish(net)
    for i, v in enumerate(g.op):
        v.id = i
    return model, dict(
        inputs=[spec("hidden", "float16", [r, k])], outputs=[spec(a, d, s) for a, _, _, d, s in outputs]
    )


def integrated(model, abi, mode, packed, templates=None, parts=None):
    (g,) = model.graph
    mm, w, r, k, n = original(model)
    (net,) = (v for v in g.op if v.type == "NetOutput")
    require(
        abi["outputs"][0] == spec("draft_top1", "int64", [1, r])
        and len(abi["outputs"]) == 11
        and list(g.output) == list(net.input),
        "different static Draft outputs",
    )
    ab = copy.deepcopy(abi)
    if mode == "capture":
        net.input.append(mm.input[0])
        nd_desc(net.input_desc.add(), "draft_head_hidden", 2, [r, k])
        g.output.append(mm.input[0])
        finish(net)
        ab["outputs"].append(spec("draft_head_hidden", "float16", [r, k]))
    else:
        b = Head(type(mm), mm.input[0], r, k, n)
        last = b.logits(mode, file_path(w), packed, templates, parts)
        # Keep the original consuming reshape, ArgMax, INT64 cast, proposal-count mask and all KV edges.
        b.nodes[-1].name = mm.name
        require(
            last.endswith(":0") and not {x.name for x in b.nodes[:-1]} & {v.name for v in g.op},
            "Head node name collision",
        )
        others = [v for v in g.op if v.name not in (mm.name, w.name)]
        keep_table = (
            any(node_name(e) == w.name for v in others for e in v.input if e) or w.name + ":0" in g.input
        )
        # In-place substitution avoids duplicating the unchanged five-layer graph in memory.
        idx = next(i for i, v in enumerate(g.op) if v.name == mm.name)
        del g.op[idx]
        for j, v in enumerate(b.nodes):
            g.op.insert(idx + j, v)
        if not keep_table:
            del g.op[next(i for i, v in enumerate(g.op) if v.name == w.name)]
        for i, v in enumerate(g.op):
            v.id = i
    return ab
