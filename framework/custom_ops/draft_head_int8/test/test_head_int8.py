"""Verify full-vocabulary layout, dequant, masking, capture alignment, and the actual diagnostic runner."""
# ruff: noqa: E402 -- run directly in the board experiment's module layout.

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import experiment_head as run
from head_graph import DQ, MM, c, integrated, native_template, original, quantize, standalone, tensor_node
from compare_head import align_corpus, new_plan, rankings
from head_device import basis, margins
from air import protobuf_classes


def graph(tmp):
    desc = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not desc:
        pytest.skip("public GE descriptor needed")
    model, _ = protobuf_classes(Path(desc).read_bytes())
    r, k, n = 15, 96, 128
    m = model(name="fixture", version=1)
    g = m.graph.add(name="draft")
    cls = g.op.add().__class__
    del g.op[:]

    def add(name, op, inputs, outputs):
        p = g.op.add()
        p.CopyFrom(tensor_node(cls, name, op, inputs, outputs))
        p.id = len(g.op) - 1
        return p

    rng = np.random.default_rng(31)
    w = (rng.normal(size=(n, k)) * (np.arange(n)[:, None] + 1) / 600).astype("<f2")
    w[0] = 0
    path = tmp / "head.fp16"
    w.tofile(path)
    d = add("hidden", "Data", [("", "x", 2, [r, k])], [("y", 2, [r, k])])
    d.attr["index"].i = 0
    g.input.append("hidden:0")
    f = add("target_head", "FileConstant", [], [("y", 2, [n, k])])
    f.attr["dtype"].dt = 1
    f.attr["shape"].list.i[:] = [n, k]
    f.attr["file_path"].s = os.fsencode(path)
    mm = add(
        "matmul",
        "MatMul",
        [("hidden:0", "x1", 2, [r, k]), ("target_head:0", "x2", 2, [n, k])],
        [("y", 2, [r, n])],
    )
    mm.attr["transpose_x2"].b = True
    # Independent consumer of the original table must survive an output-only rewrite.
    add("embedding", "Identity", [("target_head:0", "x", 2, [n, k])], [("y", 2, [n, k])])
    add("mask", "Identity", [("matmul:0", "x", 2, [r, n])], [("y", 8, [1, r])])
    outs = [dict(name="draft_top1", dtype="int64", shape=[1, r])] + [
        dict(name=f"d{i // 2}_" + ("key" if i % 2 == 0 else "value"), dtype="float16", shape=[1])
        for i in range(10)
    ]
    end = add(
        "end",
        "NetOutput",
        [("mask:0", "ids", 8, [1, r])] + [("hidden:0", s["name"], 2, [1]) for s in outs[1:]],
        [],
    )
    g.output[:] = end.input
    abi = dict(inputs=[dict(name="hidden", dtype="float16", shape=[r, k])], outputs=outs)
    d = g.op.add(name="template_dq", type=DQ)
    d.input.append("hidden:0")
    g.op.add(name="template_w", type="FileConstant").attr["shape"].list.i[:] = [k, n]
    g.op.add(name="template_rows", type="Reshape")
    y = g.op.add(name="template_mm", type=MM)
    y.input.extend(["template_dq:0", "template_w:0", "s:0", "", "", "template_rows:0"])
    template = tuple(type(v).FromString(v.SerializeToString()) for v in native_template(m, k, n))
    del g.op[-4:]
    return m, abi, w, c.identity(path), template


def arr(n):
    t = n.attr["value"].t
    return np.frombuffer(t.data, {3: "i1", 7: "<i4"}[t.desc.dtype]).reshape(list(t.desc.shape.dim))


def evaluate(model, x):
    tab = {}
    for p in model.graph[0].op:
        args = [tab[e] for e in p.input if e]
        typ = p.type
        if typ == "Data":
            v = x
        elif typ == "FileConstant":
            v = np.fromfile(
                os.fsdecode(p.attr["file_path"].s), {0: "<f4", 1: "<f2", 2: "i1"}[p.attr["dtype"].dt]
            ).reshape(list(p.attr["shape"].list.i))
        elif typ == "Const":
            v = arr(p)
        elif typ == "Slice":
            v = args[0][tuple(slice(int(i), int(i + j)) for i, j in zip(args[1], args[2], strict=True))]
        elif typ == "Reshape":
            v = args[0].reshape(args[1].tolist())
        elif typ == "ConcatD":
            v = np.concatenate(args, axis=p.attr["concat_dim"].i)
        elif typ == "TransData":
            n, k = args[0].shape
            v = args[0].reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3).copy()
        elif typ == "WeightQuantBatchMatmulV2":
            h, panel, s = args
            nk = panel.transpose(1, 2, 0, 3).reshape(-1, h.shape[-1])
            v = (h.astype("f4") @ (nk.astype("f4") * s[:, None]).astype("f2").astype("f4").T).astype("f2")
        elif typ == "MatMul":
            v = (args[0].astype("f4") @ args[1].T.astype("f4")).astype("f2")
        elif typ == DQ:
            s = np.maximum(np.max(np.abs(args[0].astype("f4")), axis=-1) / 127, 1e-10)
            tab[p.name + ":1"] = s
            v = np.rint(args[0] / s[..., None]).clip(-127, 127).astype("i1")
        elif typ == MM:
            h, packed, sw, s = args
            k, n = packed.shape
            nk = packed.reshape(k // 32, n // 16, 16, 32).transpose(1, 2, 0, 3).reshape(n, k)
            acc = h.astype("i4") @ nk.T.astype("i4")
            v = ((acc.astype("f4") * sw).astype("f2") * s.reshape(1, -1, 1).astype("f2")).astype("f2")
        elif typ == "Mul":
            v = args[0] * args[1]
        elif typ == "Transpose":
            v = args[0].transpose(tuple(args[1])).copy()
        elif typ == "TargetGateUpPanel":
            act, weight, scale, sg, su = args
            act = act.transpose(1, 0, 2).reshape(act.shape[1], -1).astype("i4")
            tile = weight.shape[1] * 32
            nk = (
                weight.reshape(-1, act.shape[1] // 32, tile // 16, 16, 32)
                .transpose(0, 2, 3, 1, 4)
                .reshape(-1, act.shape[1])
            )
            b0, b1 = np.split(nk, 2)

            def project(b, s):
                return (((act @ b.T.astype("i4")).astype("f4") * s).astype("f2") * scale.astype("f2")[:, None])[
                    None
                ]

            v = project(b0, sg)
            tab[p.name + ":1"] = project(b1, su)
        elif typ == "ArgMaxV2":
            v = np.argmax(args[0], axis=int(args[1])).astype("i4")
        elif typ == "Cast":
            v = args[0].astype("i8")
        elif typ == "NetOutput":
            return args
        else:
            raise AssertionError(typ)
        tab[p.name + ":0"] = v


@pytest.mark.parametrize("mode", ["fp16", "w8a16", "w8a16-split", "w8a8", "weight-oracle"])
def test_full_vocab_math_and_15_row_crop(tmp_path, mode):
    m, abi, w, f, native = graph(tmp_path)
    d = tmp_path / "pack"
    d.mkdir()
    p = quantize(d, f, *w.shape)
    q = np.fromfile(p["files"]["nk"]["path"], np.int8).reshape(w.shape)
    scales = np.fromfile(p["files"]["scale"]["path"], "<f2")
    fp = w if mode == "fp16" else (q.astype("f4") * scales[:, None]).astype("<f2")
    weight = None
    parts = None
    if mode == "weight-oracle":
        weight = run.dense_control(d, p)["path"]
    if mode.endswith("split"):
        parts = [(v["columns"], v["weight"]["path"], v["scale"]["path"]) for v in run.split_files(d, p)]
    model, public = standalone(m, mode, p, native, audit=True, fp=weight, parts=parts)
    assert public["outputs"][0]["shape"] == [1, 15]
    x, ind = basis(15, w.shape[1])
    ids, logits = evaluate(model, x)
    exp = x.astype("f4") @ fp.T.astype("f4")
    assert np.allclose(logits.astype("f4"), exp, rtol=0.006, atol=2**-14)
    assert np.array_equal(ids[0], np.argmax(logits, axis=1))
    assert p["zero_rows"] == 1
    if mode not in ("weight-oracle", "fp16"):
        old_end = list(m.graph[0].output)
        old_embed = copy.deepcopy(next(z for z in m.graph[0].op if z.name == "embedding"))
        assert integrated(m, abi, mode, p, native, parts) == abi
        tab = {z.name: z for z in m.graph[0].op}
        assert list(m.graph[0].output) == old_end and list(tab["mask"].input) == ["matmul:0"]
        assert tab["matmul"].type == "Slice" and tab["embedding"].input[0] == "target_head:0"
        old_embed.id = tab["embedding"].id
        assert old_embed == tab["embedding"]


def test_capture_uses_exact_matmul_operand_even_with_tied_embedding(tmp_path):
    m, a, w, _, _ = graph(tmp_path)
    out = integrated(m, a, "capture", None)
    assert out["outputs"][:-1] == a["outputs"] and out["outputs"][-1]["shape"] == [15, w.shape[1]]
    assert m.graph[0].output[-1] == original(m)[0].input[0] and len(a["outputs"]) == 11


def test_rankings_distinguish_rejected_suffix_from_changed_accepted_prefix():
    old = np.array([[1, 2, 3], [5, 4, 0]])
    cases = [
        dict(ids=list(a), proposed=list(a[:n]), count=n, gear=g, accepted=acc)
        for a, n, g, acc in ((old[0], 3, 16, 1), (old[1], 2, 64, 2))
    ]
    new = np.array([[1, 2, 9], [7, 4, 6]])
    x = rankings(cases, dict(fp16=old, w8a8=new), np.array([[0, 0.125, 0.25], [0.01, 0.08, 1]]), 3)
    z = x["modes"]["w8a8"]
    assert (z["matched"], z["active"], z["first_change_inside_accepted_prefix"]) == (3, 5, 1)
    assert z["fp16_margin_bins_total_matched"] == [[2, 1], [2, 2], [1, 0]]
    assert z["first_difference_1based"] == {1: 1, 3: 1}
    y = np.array([[0.0, 1.0, 1.0], [0.5, 2.0, -1.0]], "f2")
    assert np.array_equal(margins(y, np.array([1, 1])), [0, 1.5])


def test_capture_cpp_proposal_trace_and_clean_formal_plan(tmp_path):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("host ACL runner needed")
    sys.path.insert(0, str(HERE.parent / "draft_w8_e2e/test"))
    from test_prefill_head import make_split_plan

    _, plan, _, _ = make_split_plan(tmp_path, capacity=512)
    from compare_head import roles

    refs = roles(plan)
    models = {}
    old = {}
    for g, role in (("16", "draft"), ("64", "draft_static64")):
        path = Path(refs[role]["path"])
        old[g] = dict(om=c.identity(path))
        p = tmp_path / ("capture" + g + ".om")
        p.write_text(path.read_text() + "O draft_head_hidden float16 2 15 32\n")
        models[g] = dict(
            om=c.identity(p),
            abi=dict(outputs=[dict(name="draft_head_hidden", dtype="float16", shape=[15, 32])]),
        )
    diag = new_plan(tmp_path, plan, old, models, True)
    case = tmp_path / "batch"
    ps = [dict(id="a", tokens=[2] * 24), dict(id="b", tokens=[3] * 16)]
    case.write_text(
        "QWEN35_PROMPT_BATCH_V1\n"
        + "".join(p["id"] + ' "' + ",".join(map(str, p["tokens"])) + '"\n' for p in ps)
    )
    reports = []
    for rec, label, opt in (
        (plan, "original", []),
        (diag, "instrumented", ["--capture-draft-head", str(tmp_path / "postnorm")]),
    ):
        out = tmp_path / (label + ".json")
        cmd = [
            exe,
            "--model-kind",
            "chunk",
            "--mode",
            "dflash",
            "--model",
            rec["path"],
            "--model-sha256",
            rec["sha256"],
            "--prompt-batch",
            str(case),
            "--prompt-batch-sha256",
            c.sha(case),
            "--output",
            str(out),
            "--eos-token-ids",
            "63",
            "--pad-token-id",
            "0",
            "--device-id",
            "0",
            "--max-new-tokens",
            "32",
            "--max-draft-tokens",
            "15",
            "--warmup",
            "0",
            "--repetitions",
            "1",
            "--trace-rounds",
            "--low-memory",
            *opt,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        assert proc.returncode == 0, proc.stderr.decode()
        reports.append({r["id"]: c.identity(r["report"]) for r in c.read(out)["cases"]})
    f = c.identity(tmp_path / "postnorm/hidden.fp16")
    rows = [list(map(int, s.split())) for s in (tmp_path / "postnorm/calls.txt").read_text().splitlines()]
    aligned, z = align_corpus(dict(prompts=ps, reports=reports[0]), reports[1], rows, 15, 32, f)
    assert len(rows) == len(aligned) > 2 and z == dict(tokens=2, traces=2, prompts=2)
    assert np.isfinite(np.fromfile(f["path"], "<f2")).all()
    broken = copy.deepcopy(rows)
    broken[0][3] += 1
    with pytest.raises(ValueError, match="aligned"):
        align_corpus(dict(prompts=ps, reports=reports[0]), reports[1], broken, 15, 32, f)


@pytest.mark.parametrize("mode", ["fp16", "w8a16", "w8a8"])
def test_real_evaluation_protocol_full_margins_and_three_timing_passes(tmp_path, monkeypatch, mode):
    import head_device as dev

    m, abi, w, fp, templates = graph(tmp_path)
    p = quantize(tmp_path, fp, *w.shape)
    rng = np.random.default_rng(131)
    xx = rng.standard_normal((5, 15, w.shape[1])).astype("<f2")
    xfile = tmp_path / "hidden.fp16"
    xx.tofile(xfile)
    modes = list(dict.fromkeys(["fp16", mode]))
    maps = {}
    for key in modes:
        for audit in (True, False):
            maps[key, audit] = standalone(m, key, p, templates, audit=audit)[0]

    def roots(s, stack, models):
        return None, None, {k: (k, s["phase"] == "audit") for k in models}

    def call(api, stream, h, x, poison):
        values = evaluate(maps[h], x)
        return 3.2 if h[0] != "fp16" else 6.5, values[0][0], values[1] if h[1] else None

    monkeypatch.setattr(dev, "roots", roots)
    monkeypatch.setattr(dev, "call", call)
    spec = dict(
        hidden=str(xfile),
        shape=xx.shape,
        fp16=fp["path"],
        codes=p["files"]["nk"]["path"],
        scales=p["files"]["scale"]["path"],
        n=w.shape[0],
        audit_blocks=[0, 3],
        model={},
    )
    spec = json.loads(json.dumps(spec))
    assert isinstance(spec["shape"], list)
    refs = {}
    for key in modes:
        d = tmp_path / ("audit-" + key)
        d.mkdir()
        z = dev.audit(dict(spec, mode=key, phase="audit"), d)
        assert z["basis_mismatches"] == 0 and z["real_relative_rms_max"] < 0.04
        refs[key] = str(d / "ids.npy")
    dest = tmp_path / "timed"
    dest.mkdir()
    times = dev.paired(dict(spec, phase="paired", models=dict.fromkeys(modes, {}), audit_ids=refs), dest)
    assert all(x["n"] == 15 and len(x["rounds"]) == 3 for x in times.values())
    assert np.all(np.load(dest / "fp16-ids.npy") >= 0)


def test_draft_and_verify_airs_loaded_separately_can_copy_native_template(tmp_path):
    from pair_graph import load_model, nd_desc

    draft, _, weight, fp, templates = graph(tmp_path)
    rows, k, n = 15, weight.shape[1], weight.shape[0]
    target = type(draft)(name="separately_exported_verify")
    g = target.graph.add(name="verify")
    dq = g.op.add()
    dq.CopyFrom(templates[0])
    dq.attr["template_attribute"].s = b"from-verify"
    nd_desc(dq.input_desc.add(), "x", 2, [1, rows + 1, k])
    w = g.op.add(name="template_w", type="FileConstant")
    w.attr["shape"].list.i.extend([k, n])
    g.op.add(name="template_rows", type="Reshape")
    mm = g.op.add()
    mm.CopyFrom(templates[1])
    mm.attr["transpose_x1"].b = False
    for name in ("x1", "x2", "scale", "offset", "bias", "pertoken_scale"):
        mm.input_desc.add(name=name).attr["slot"].s = name.encode()
    # The board loads these two AIRs independently on each head compile.
    desc = c.identity(os.environ["DFLASH_GE_DESCRIPTOR"])

    def saved(model, path):
        path.write_bytes(model.SerializeToString(deterministic=True))
        return load_model(desc, c.identity(path))

    m_draft = saved(draft, tmp_path / "draft.air")
    m_verify = saved(target, tmp_path / "verify.air")
    packed = quantize(tmp_path, fp, n, k)
    result, _ = standalone(m_draft, "w8a8", packed, native_template(m_verify, k, n), audit=True)
    original = next(a for a in m_verify.graph[0].op if a.type == DQ)
    dq = next(a for a in result.graph[0].op if a.type == DQ)
    matmul = next(a for a in result.graph[0].op if a.type == MM)
    assert dq.attr["template_attribute"].s == b"from-verify"
    assert matmul.input_desc[4].attr["slot"].s == b"bias" and list(matmul.input[3:5]) == ["", ""]
    dq.attr["template_attribute"].s = b"changed"
    assert original.attr["template_attribute"].s == b"from-verify"


@pytest.mark.parametrize("widths", [[128, 80, 144, 32], [208, 176], [384], [16] * 24])
def test_infer_variable_nz_panels_from_observed_codes(widths):
    from head_layout import discover_panels, nz_bytes

    k, n = 160, sum(widths)
    row, ix = basis(15, k)
    rng = np.random.default_rng(3091)
    reference = rng.integers(-125, 126, (n, k), np.int8)
    raw = np.frombuffer(nz_bytes(reference), np.int8)
    pieces = []
    pos = 0
    for width in widths:
        a = (
            raw[pos * k : (pos + width) * k]
            .reshape(k // 32, width // 16, 16, 32)
            .transpose(1, 2, 0, 3)
            .reshape(width, k)
        )
        pieces.append(a)
        pos += width
    y = np.concatenate(pieces)[:, ix].T
    assert discover_panels(raw, y, ix, k) == widths
    bad = y.copy()
    bad[-1, -1] = 127
    with pytest.raises(ValueError, match="no verified"):
        discover_panels(raw, bad, ix, k)


@pytest.mark.parametrize("half", [32, 96, 160])
def test_cube_banks_cover_the_full_vocab_and_ignore_padded_output(tmp_path, half):
    from head_layout import bank_weights

    m, abi, w, f, native = graph(tmp_path)
    d = tmp_path / "pack"
    d.mkdir()
    p = quantize(d, f, *w.shape)
    p["banks"] = bank_weights(d, p, half=half, tile=32)
    graph_, public = standalone(m, "w8a8-bank", p, native, audit=True)
    x, idx = basis(15, w.shape[1])
    ids, y = evaluate(graph_, x)
    q = np.fromfile(p["files"]["nk"]["path"], np.int8).reshape(w.shape)
    scales = np.fromfile(p["files"]["scale"]["path"], "<f2")
    e = x.astype("f4") @ (q.astype("f4") * scales[:, None]).T
    assert y.shape == (15, len(w)) and np.allclose(y, e, atol=2**-14, rtol=0.006)
    assert np.array_equal(ids[0], np.argmax(y, axis=1))
    assert sum(v.type == "DynamicQuant" for v in graph_.graph[0].op) == 1


def test_calibrated_payload_roundtrip_all_k_and_vocabulary_rows(tmp_path):
    import head_layout

    n, k = 384, 160
    q = np.random.default_rng(341).integers(-127, 128, (n, k), dtype=np.int8)
    src = tmp_path / "NK"
    q.tofile(src)
    widths = [144, 96, 144]

    def probe(args, env, folder, name):
        c.write(folder / "layout.json", dict(widths=widths))

    result = head_layout.calibrate(tmp_path, {}, dict(shape=[n, k], files={"nk": c.identity(src)}), probe, {})
    raw = np.fromfile(c.verify(result["file"]), np.int8)
    start = 0
    for width in widths:
        actual = (
            raw[start * k : (start + width) * k]
            .reshape(k // 32, width // 16, 16, 32)
            .transpose(1, 2, 0, 3)
            .reshape(width, k)
        )
        assert np.array_equal(actual, q[start : start + width])
        start += width
