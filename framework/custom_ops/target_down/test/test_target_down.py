"""Down layout, row-scale slicing, activation rounding and full receiver plan contracts."""

# ruff: noqa: E402
import os
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import down_graph as dg
import down_receiver as rx
from down_bench import paired_stats, order
from air import protobuf_classes


def make_graph(d, monkeypatch, rows=128):
    desc = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not desc:
        pytest.skip("public GE descriptor needed")
    monkeypatch.setattr(dg, "K", 128)
    monkeypatch.setattr(dg, "N", 256)
    m = protobuf_classes(Path(desc).read_bytes())[0](name="fixture")
    g = m.graph.add(name="body")
    cls = type(g.op.add())
    del g.op[:]
    k, n = dg.K, dg.N
    rng = np.random.default_rng(48)
    w = rng.integers(-127, 128, size=(k, n), dtype="i1")
    physical = w.T.reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3).copy()

    def op(name, kind, ports, outs):
        node = dg.tensor_node(cls, name, kind, ports, outs)
        g.op.add().CopyFrom(node)
        return g.op[-1]

    shape = [1, rows, k]
    for i, name in enumerate(("left", "right")):
        v = op(name, "Data", [("", "x", 2, shape)], [("y", 2, shape)])
        v.attr["index"].i = i
        g.input.append(name + ":0")
    for i in range(32):
        prefix = str(i) + "_"
        for suffix, arr, dt, ge in (("W_q", physical, 3, 2), ("scale", np.array([0.015625], "<f4"), 1, 0)):
            fn = f"body_layers_{i}_mlp_down_proj_" + suffix
            file = d / fn
            arr.tofile(file)
            dims = [k, n] if dt == 3 else [1]
            v = op(fn, "FileConstant", [], [("y", dt, dims)])
            v.attr["dtype"].dt = ge
            v.attr["shape"].list.i[:] = dims
            v.attr["file_path"].s = os.fsencode(file)
        product = op(
            prefix + "mul",
            "Mul",
            [("left:0", "x1", 2, shape), ("right:0", "x2", 2, shape)],
            [("y", 1, shape)],
        )
        x = op(prefix + "round", "Cast", [(product.name + ":0", "x", 1, shape)], [("y", 2, shape)])
        x.attr["dst_type"].i = 1
        q = op(
            prefix + "dq", dg.DQ, [(x.name + ":0", "x", 2, shape)], [("y", 3, shape), ("scale", 1, [1, rows])]
        )
        dim = op(prefix + "dim", "Const", [], [("y", 7, [1])])
        dim.attr["value"].t.data = np.array([rows], "<i4").tobytes()
        scale = op(
            prefix + "sr",
            "Reshape",
            [(q.name + ":1", "x", 1, [1, rows]), (dim.name + ":0", "shape", 7, [1])],
            [("y", 1, [rows])],
        )
        stem = f"body_layers_{i}_mlp_down_proj_"
        mm = op(
            prefix + "mm",
            dg.MM,
            [
                (q.name + ":0", "x", 3, shape),
                (stem + "W_q:0", "w", 3, [k, n]),
                (stem + "scale:0", "scale", 1, [1]),
                (scale.name + ":0", "sr", 1, [rows]),
            ],
            [("y", 2, [1, rows, n])],
        )
        mm.input[3:3] = ["", ""]
    end = op("end", "NetOutput", [(f"{i}_mm:0", "", 2, [1, rows, n]) for i in range(32)], [])
    g.output[:] = end.input
    for i, v in enumerate(g.op):
        v.id = i
    file = d / "original.air"
    file.write_bytes(m.SerializeToString())
    abi = dict(
        inputs=[dg.spec(key, "float16", shape) for key in ("left", "right")],
        outputs=[dg.spec("y" + str(i), "float16", [1, rows, n]) for i in range(32)],
    )
    src = dict(air=dg.c.identity(file), abi=abi, payloads=[])
    return m, src, dg.c.identity(desc), w


def evaluate(model, inputs, weight, rows):
    edges = {}
    data = iter(inputs)
    for v in model.graph[0].op:
        vs = [edges[e] for e in v.input if e]
        if v.type == "Data":
            val = next(data)
        elif v.type == "Const":
            val = np.frombuffer(v.attr["value"].t.data, "<i4")
        elif v.type == "FileConstant":
            val = weight if v.attr["dtype"].dt == 2 else np.float32(0.015625)
        elif v.type == "Reshape":
            val = vs[0].reshape(vs[1])
        elif v.type == "Transpose":
            val = vs[0].transpose(tuple(vs[1]))
        elif v.type == "Mul":
            val = (vs[0].astype("f4") * vs[1].astype("f4")).astype({1: "f4", 2: "f2"}[v.output_desc[0].dtype])
        elif v.type == "Cast":
            val = vs[0].astype("f2")
        elif v.type == dg.DQ:
            x = vs[0].astype("f4")
            s = np.maximum(np.max(np.abs(x), axis=-1), 1e-12) / 127
            edges[v.name + ":1"] = s
            val = np.clip(np.rint(x / s[..., None]), -127, 127).astype("i1")
        elif v.type == "Slice":
            val = vs[0][tuple(slice(i, i + j) for i, j in zip(vs[1], vs[2], strict=True))]
        elif v.type == "ConcatD":
            val = np.concatenate(vs, axis=1)
        elif v.type in (dg.OP, dg.MM):
            q, w, sw, sr = vs
            if q.ndim == 4:
                q = q.transpose(0, 2, 1, 3).reshape(1, rows, -1)
            acc = q.astype("i4") @ w.astype("i4")
            val = (acc.astype("f4") * sw).astype("f2") * sr.reshape(1, -1, 1).astype("f2")
        elif v.type == "NetOutput":
            return vs
        else:
            raise AssertionError(v.type)
        edges[v.name + ":0"] = val


@pytest.mark.parametrize("mode", ["rows64", "half-mul", "gm128", "resident64", "packed32x64", "packed64x32"])
def test_project_grafts_keep_weights_ports_and_bitwise_row_math(tmp_path, monkeypatch, mode):
    m, src, desc, w = make_graph(tmp_path, monkeypatch)
    rng = np.random.default_rng(61)
    xy = [rng.normal(size=(1, 128, dg.K)).astype("f2") for _ in range(2)]
    expected = evaluate(m, xy, w, 128)[0]
    out = tmp_path / "slice"
    out.mkdir()
    ref = dg.emit(out, desc, src, 128, mode, "nz-nk")
    sliced = dg.load_model(desc, ref["air"])
    assert [s["name"] for s in ref["abi"]["inputs"]] == ["lhs", "rhs"]
    assert np.array_equal(evaluate(sliced, xy, w, 128)[0].view("u2"), expected.view("u2"))
    before = {v.name: v.SerializeToString() for v in m.graph[0].op if v.type == "FileConstant"}
    orig_edges = list(m.graph[0].output)
    dg.rewrite(m, dg.sites(m, 128), 128, mode, "nz-nk")
    assert orig_edges == list(m.graph[0].output)
    after = {v.name: v for v in m.graph[0].op if v.type == "FileConstant"}
    assert set(before) == set(after)
    for name, node in after.items():
        copy = type(node).FromString(before[name])
        copy.id = node.id
        assert node == copy
    assert len({v.name for v in m.graph[0].op}) == len(m.graph[0].op)
    assert all(np.array_equal(v.view("u2"), expected.view("u2")) for v in evaluate(m, xy, w, 128))


def test_layout_recovery_and_strided_b1_tiles(tmp_path, monkeypatch):
    _, _, _, w = make_graph(tmp_path, monkeypatch)
    k, n = w.shape
    probes = dg.synthetic(tmp_path, 16, True)
    x = np.fromfile(probes["basis"]["lhs"]["path"], "f2").reshape(16, k)
    y = tmp_path / "y"
    (x.astype("f4") @ w.astype("f4") * 0.015625).astype("f2").tofile(y)
    sw = tmp_path / "body_layers_0_mlp_down_proj_scale"
    f = tmp_path / "test-i8"
    for mode, v in (
        ("nd-kn", w),
        ("nd-nk", w.T),
        ("nz-nk", w.T.reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3)),
        ("blocked-nk", w.T.reshape(n // 16, 16, k // 32, 32).transpose(0, 2, 1, 3)),
        ("nz-kn", w.reshape(k // 16, 16, n // 32, 32).transpose(2, 0, 1, 3)),
    ):
        v.copy().tofile(f)
        result = dg.identify_layout(
            dg.c.identity(f), dg.c.identity(sw), probes["basis"]["lhs"], dg.c.identity(y), 16
        )
        assert result["layout"] == mode
        for col in range(0, n, 64):
            if mode == "nz-nk":
                b1 = v.reshape(k // 32, n, 32)[:, col : col + 64]
            elif mode == "blocked-nk":
                b1 = v[col // 16 : (col + 64) // 16].transpose(1, 0, 2, 3)
            else:
                continue
            compact = b1.copy().reshape(k // 32, 4, 16, 32)
            assert np.array_equal(compact.transpose(0, 3, 1, 2).reshape(k, 64), w[:, col : col + 64])


def test_paired_selection_requires_three_rounds_and_p95():
    b = [[9.0, 10.0, 11.0]] * 3
    result = paired_stats(
        {
            "native": b,
            "fast": [[6.0, 8.0, 9.0]] * 3,
            "drift": [[4.0, 5.0, 6.0], [4.0, 5.0, 6.0], [10.0, 11.0, 12.0]],
            "tail": [[4.0, 5.0, 13.0]] * 3,
        }
    )
    assert order(result) == ["fast"]
    assert result["fast"]["n"] == 9


def test_four_resident_plan_changes_only_the_selected_down_receiver(tmp_path):
    def record(name, data):
        f = tmp_path / name
        f.write_bytes(data)
        return dg.c.identity(f)

    w = record("w", b"immutable")
    models = {}
    original = []
    for m in (64, 128, 256, 512, 16):
        om = record(str(m) + ".om", str(m).encode())
        role = "target_verify" if m == 16 else rx.ROLES[str(m)]
        v = models[m] = dict(om=om, abi={})
        original.append(f'graph {role} "{om["path"]}" {om["sha256"]}')
        if m != 16:
            v["weights"] = [dict(w, name="external")]
            original.append(f'W "external" "{w["path"]}" {w["sha256"]} {w["bytes"]}')
        original.append("end")
    original += [
        "graph draft a aaa",
        "static_gear64 b bbb",
        "end",
        "graph draft_context64 c ccc",
        "end",
        "graph target_prefill_head h hhh",
        "end",
        "done",
    ]
    plan = record("base.plan", ("\n".join(original) + "\n").encode())
    new = dict(models)
    new[512] = dict(models[512], om=record("fast.om", b"fast"))
    r = rx.write_plan(tmp_path, dict(plan=plan, models=models), new)
    a, b = rx.graph_bindings(plan), rx.graph_bindings(r["plan"])
    assert {k for k in a if a[k] != b[k]} == {"target_prefill512"}
    assert r["inventory"]["union_bytes"] == w["bytes"]
