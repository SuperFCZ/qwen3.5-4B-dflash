# ruff: noqa: E402 -- exercise the same module layout as the server command.
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from rerank_experiment import selector_fixture
import rerank_experiment as driver
from rerank_graph import Rerank, TOP, group_width, replace_argmax, selector_model
from head_graph import c, finish, nd_desc
from air import protobuf_classes


def model_type():
    path = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not path:
        pytest.skip("needs the public GE descriptor")
    return protobuf_classes(Path(path).read_bytes())[0]


def source():
    m = model_type()(name="test", version=1)
    m.graph.add(name="g").op.add(type="Data", name="hidden")
    return m


def evaluate(nodes, tab):
    dt = {1: "<f4", 2: "<f2", 7: "<i4", 8: "<i8", 11: "?"}
    for op in nodes:
        kind = op.type
        if kind in ("Data", "NetOutput"):
            continue
        inputs = [tab[e] for e in op.input if e]
        if kind == "Const":
            t = op.attr["value"].t
            v = np.frombuffer(t.data, dt[t.desc.dtype]).reshape(list(t.desc.shape.dim))
        elif kind == "TopKV2":
            a, k = inputs
            # Deliberately return the highest index on tied scores. The stable selector
            # must work even on a device whose TopK only guarantees correct values.
            idx = a.shape[-1] - 1 - np.argsort(-a[..., ::-1], axis=-1, kind="stable")[..., : int(k)]
            v = np.take_along_axis(a, idx, axis=-1)
            tab[op.name + ":1"] = idx.astype("i4")
        elif kind == "Reshape":
            v = inputs[0].reshape(inputs[1])
        elif kind == "GatherV2":
            v = np.take(inputs[0], inputs[1], axis=int(inputs[2]))
        elif kind == "GatherElements":
            v = np.take_along_axis(*inputs, axis=op.attr["dim"].i)
        elif kind in ("ReduceMin", "ReduceMax", "ReduceSum"):
            fn = {"ReduceMin": np.min, "ReduceMax": np.max, "ReduceSum": np.sum}[kind]
            v = fn(inputs[0], axis=tuple(inputs[1]), keepdims=op.attr["keep_dims"].b)
        elif kind == "ArgMaxV2":
            v = np.argmax(inputs[0], axis=int(inputs[1]))
        elif kind == "ConcatD":
            v = np.concatenate(inputs, axis=op.attr["concat_dim"].i)
        elif kind == "Cast":
            v = inputs[0]
        elif kind == "MatMul":
            assert op.attr["transpose_x2"].b and not op.attr["transpose_x1"].b
            v = inputs[0].astype("f4") @ inputs[1].astype("f4").T
        else:
            fn = {
                "Add": np.add,
                "Mul": np.multiply,
                "Equal": np.equal,
                "Greater": np.greater,
                "Neg": np.negative,
                "SelectV2": np.where,
            }[kind]
            v = fn(*inputs)
        v = np.asarray(v, dtype=dt[op.output_desc[0].dtype])
        assert list(v.shape) == list(op.output_desc[0].shape.dim), op.name
        tab[op.name + ":0"] = v
    return tab


@pytest.mark.parametrize("selection", ["topk", "argmax"])
@pytest.mark.parametrize("count", [8, 16])
def test_device_graph_exact_across_tiles_ties_and_max_id(selection, count):
    r, n = 15, 248320
    inputs = selector_fixture(r, n, group_width(count), count)
    m, abi = selector_model(source(), r, n, selection=selection, count=count)
    assert abi["outputs"] == [dict(name="shortlist", dtype="int64", shape=[r, count])]
    g = m.graph[0]
    out = evaluate(g.op, {"logits:0": inputs})[g.output[0]]
    ref = np.argsort(-inputs.astype("f4"), axis=1, kind="stable")[:, :count]
    assert np.array_equal(np.sort(out, axis=1), np.sort(ref, axis=1))


@pytest.mark.parametrize("method", ["cube", "vector"])
def test_original_fp16_scores_round_before_absolute_id_tie_break(method):
    r, n, k = 3, 248320, 32
    b = Rerank(type(source().graph[0].op[0]), "x", r, k, n)
    b.outputs.update(ids=(7, [r, TOP]), w=(2, [n, k]))
    x = np.ones((r, k), dtype="f2")
    w = np.zeros((n, k), dtype="f2")
    ids = np.array(
        [
            [248319, 90001, 48, 90003, 100, 37, 900, 0],
            [90, 30, 1112, 46, 99, 7775, 27, 199],
            [100123, 100122, 100121, 100120, 100119, 100118, 100117, 100116],
        ],
        dtype="i4",
    )
    w[248319, 0] = w[90001, 0] = 1
    w[248319, 1] = 0.0002
    w[7775, 0] = 3
    y = b.winner("ids", "w", method)
    out = evaluate(b.nodes, dict(x=x, ids=ids, w=w))[y]
    assert out.tolist() == [[90001, 7775, 100116]]
    assert next(op for op in b.nodes if op.type == "GatherV2").input[0] == "w"


def test_top16_vector_rescores_last_candidate_and_keeps_absolute_id_ties():
    r, n, k = 2, 248320, 32
    b = Rerank(type(source().graph[0].op[0]), "x", r, k, n, count=16)
    b.outputs.update(ids=(7, [r, 16]), w=(2, [n, k]))
    w = np.zeros((n, k), dtype="<f2")
    ids = np.arange(32, dtype="i4").reshape(2, 16) + 90000
    ids[0, -1] = 248319
    w[248319, 3] = 1
    w[90017, 2] = 1
    w[90031, 0] = 1
    w[90031, 1] = 0.0002
    out = b.winner("ids", "w", "vector")
    assert evaluate(b.nodes, dict(x=np.ones((r, k), dtype="<f2"), ids=ids, w=w))[out].tolist() == [
        [248319, 90017]
    ]


def test_integrated_graft_shares_original_weight_and_keeps_mask_and_outputs(tmp_path):
    m = source()
    g = m.graph[0]
    r, k, n = 15, 2560, 248320
    table = tmp_path / "table"
    table.write_bytes(b"shared table identity")
    b = Rerank(type(g.op[0]), "hidden:0", r, k, n)
    b.file("unused", table, 2, [n, k])
    b.nodes[-1].name = "target_embedding"
    b.slice("repeat_first", "hidden:0", [1, k])
    # The validated raw W8A8 graph exposes its cropped logits here.
    logits = b.add("valid_logits", "Slice", [], [("y", 2, [r, n])])
    y = b.top1(logits)
    mask = b.add("mask", "Identity", [("x", y)], [("y", 8, [1, r])])
    g.op.extend(b.nodes)
    net = g.op.add(name="end", type="NetOutput")
    net.input.append(mask)
    nd_desc(net.input_desc.add(), "ids", 8, [1, r])
    finish(net)
    g.output.append(mask)
    ids_consumer = next(v for v in g.op if v.name == y[:-2])
    old_edge = ids_consumer.input[0]
    with pytest.raises(ValueError, match="embedding differs"):
        replace_argmax(m, dict(sha256="wrong"), "cube", integrated=True)
    replace_argmax(m, c.identity(table), "cube", integrated=True)
    nodes = {v.name: v for v in g.op}
    assert nodes["draft_head_quant_rr_weight_rows"].input[0] == "target_embedding:0"
    assert nodes[old_edge[:-2]].type == "Reshape"
    assert nodes[ids_consumer.name].input[0] == old_edge
    assert list(g.output) == [mask] and [v.name for v in g.op if v.type == "FileConstant"] == [
        "target_embedding"
    ]


def test_receiver_drives_both_gears_and_three_fresh_generations(tmp_path, monkeypatch):
    from test_head_driver import json_record, receipt, record

    root, snap, out = (tmp_path / n for n in ("draft-head-int8-past", "draft-call-gap-past", "out"))
    for d in (root, snap, out):
        d.mkdir()
    fp = record(root / "fp.bin", b"fp")
    native_air = record(root / "head.air", b"air")
    json_record(root / "atc-command.json", ["--model=" + native_air["path"]])
    cases = [dict(prompt="p", proposed=[1] * (15 if i < 20 else 14)) for i in range(646)]
    corpus = dict(calls=json_record(root / "calls.json", cases), hidden=fp)
    assert sum(len(v["proposed"]) for v in cases) == 9064
    ids = {"fp16": fp, driver.RAW: fp}
    old = dict(
        status="MEASURED_DRAFT_HEAD",
        baseline=fp,
        quantization=dict(source=fp),
        corpus=corpus,
        head_results={driver.RAW: dict(ids=ids)},
        fresh_control=dict(tokens=60, traces=60, capture={}),
        full={driver.RAW: dict(plan=dict(path="raw"), capture={})},
    )
    json_record(root / "result.json", old)
    frozen = dict(om=fp, abi={}, air=native_air)
    for key in (
        "head-ids-fp16",
        "head-ids-" + driver.RAW,
        "draft-" + driver.RAW + "-c16",
        "draft-" + driver.RAW + "-c64",
    ):
        receipt(root, key, frozen)
    receipt(root, "numbers-fp16", dict(margins=fp))
    receipt(root, "check-capture", {g: dict(hidden=fp) for g in ("16", "64")})
    a = dict(
        desc=fp,
        atc=fp,
        raw_runner=fp,
        bridge=fp,
        env={},
        originals={},
        drafts={g: dict(provider="p") for g in ("16", "64")},
        history=dict(prompts=[dict(id="p")], batch=fp),
        baseline=dict(runner=fp),
        plan=dict(path="fp16"),
    )
    monkeypatch.setattr(driver, "source", lambda *args: a)
    monkeypatch.setattr(driver, "load_model", lambda *args: source())
    monkeypatch.setattr(driver, "compile_om", lambda *args, **kw: frozen)
    monkeypatch.setattr(driver, "check_selection", lambda *args: dict(rows=15))
    gears = []

    def head(*args):
        if len(args) == 8:
            gears.append(args[-1])
        return frozen

    monkeypatch.setattr(driver, "checked_head", head)

    def paired(d, a, corpus, cases, heads, archived, margins):
        assert set(heads) == {"fp16", driver.RAW, "cube", "vector"} and archived == ids
        # Selection must prefer exact blocks even if the other Head is faster.
        return dict(
            agreement=dict(
                modes={k: dict(whole_proposals=646 - int(k == "vector"), matched=9064) for k in heads}
            ),
            timing={k: dict(p50=3 + int(k == "cube")) for k in heads},
        )

    monkeypatch.setattr(driver, "compare_heads", paired)
    idfile = tmp_path / "test.i8"
    np.arange(15, dtype="<i8").tofile(idfile)
    check = dict(ids=c.identity(idfile), active=15)
    monkeypatch.setattr(driver, "real_check", lambda *args: {g: check for g in ("16", "64")})
    monkeypatch.setattr(driver, "capture", lambda *args: (check, []))
    monkeypatch.setattr(driver, "new_plan", lambda *args: dict(path="corrected"))
    gens = []

    def generate(d, a, plan):
        gens.append(plan["path"])
        return dict(ready_hbm=123)

    monkeypatch.setattr(driver, "generate", generate)
    monkeypatch.setattr(driver, "summarize_e2e", lambda *args: dict(tokens=60, traces=60))
    monkeypatch.setattr(driver, "summary", lambda *args: None)
    monkeypatch.setattr(driver, "bind_msprof", lambda *args: dict(file=fp))
    monkeypatch.setattr(driver, "profile", lambda *args: {})
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    report = {}
    args = SimpleNamespace(from_run=root.name, snapshot_run=snap.name, resume=None)
    assert driver.run(out, args, report) == "MEASURED_TOP8_EXACT"
    assert gears == ["16", "64"] and gens == ["fp16", "corrected", "raw"] and report["selected"] == "cube"
