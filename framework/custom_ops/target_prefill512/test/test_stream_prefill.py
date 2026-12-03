"""CPU checks for the eight-page ABI, streamed panel traversal and guarded timing."""

import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "target_prefill128/test"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "target_prefill128"))
from test_wide_prefill import evaluate, fixture
from wide_graph import DQ, MM, QUAD, STREAM, FEATURE_PAGES, c, widen, node_name
from pair_kernel import pack_matrix
from pair_reference import matrix_view
from experiment128 import check_blocks, large_om_nodes
from c_profile_graph import read_om_json
from conv_window_check import archived


@pytest.mark.parametrize("width,banks", [(128, 2), (64, 4), (128, 1), (64, 2), (64, 1)])
def test_one_resident_a_slab_for_each_group_of_b_panels(width, banks):
    rows, m, k, n, cores = 512, 128, 96, 1024, 2
    rng = np.random.default_rng(3103)
    a = rng.integers(-8, 9, (rows, k), np.int8)
    x = a.reshape(4, m, k // 32, 32).transpose(0, 2, 1, 3).copy()
    # The accelerator reads each packed M128 A slab from one contiguous GM range.
    slabs = x.transpose(0, 2, 1, 3).reshape(4, m, k).astype(np.int32)
    ws = rng.integers(-8, 9, (2, k, n), np.int8)
    packed = np.concatenate([pack_matrix(w, 128) for w in ws]).reshape(2 * n // 128, k // 32, 128 * 32)
    gs = 2 * n // (width * banks)
    result = np.zeros((2, rows, n), np.int32)
    a_reads = b_bytes = 0
    for core in range(cores):
        begin, end = gs * core // cores, gs * (core + 1) // cores
        resident = slabs[0]
        a_reads += 1
        for group in range(begin, end):
            panels = []
            for j in range(banks):
                physical, within = divmod(group * banks + j, 128 // width)
                b = packed[physical, :, within * width * 32 : (within + 1) * width * 32].copy()
                b_bytes += b.nbytes
                panels.append(matrix_view(b.ravel(), "nz-nk", k, width).astype(np.int32))
            for step in range(4):
                h = 3 - step if (group - begin) % 2 else step
                if step:
                    resident = slabs[h]
                    a_reads += 1
                assert np.array_equal(resident, a[h * m : (h + 1) * m])
                for j, b in enumerate(panels):
                    bank, col = divmod(group * width * banks + j * width, n)
                    result[bank, h * m : (h + 1) * m, col : col + width] = resident @ b
    assert a_reads == cores + 3 * gs and b_bytes == ws.nbytes
    assert all(np.array_equal(result[i], a.astype(np.int32) @ w.astype(np.int32)) for i, w in enumerate(ws))


@pytest.mark.parametrize("valid", [449, 466, 471, 511, 512])
def test_eight_sequential_pages_match_two_quad_calls(valid):
    model, abi, layers, panels = fixture()
    ref = type(model).FromString(model.SerializeToString())
    a4, _ = widen(ref, abi, layers, panels, pages=4)
    a8, counts = widen(model, abi, layers, panels, pages=8)
    assert counts[MM] == counts[DQ] == 1 and a8["inputs"][0]["shape"] == [1, 512]
    ids = np.random.default_rng(valid).integers(0, 50, (1, 512))
    ids[:, valid:] = 0
    state = np.array([1.5], "f4")

    def outputs(m, a, x, pos, n, s):
        return dict(zip([v["name"] for v in a["outputs"]], evaluate(m, x, pos, n, s), strict=True))

    left = outputs(ref, a4, ids[:, :256], 512, 256, state)
    right = outputs(ref, a4, ids[:, 256:], 768, valid - 256, left["t0_recurrent"])
    wide = outputs(model, a8, ids, 512, valid, state)
    assert np.array_equal(wide["t0_recurrent"], right["t0_recurrent"])
    assert np.array_equal(wide["prefill_head_input"], right["prefill_head_input"])
    for p, feature in enumerate(FEATURE_PAGES):
        source = left if p < 4 else right
        assert np.array_equal(wide[feature], source[FEATURE_PAGES[p % 4]])


@pytest.mark.parametrize("stream", [False, True])
def test_single_n128_weight_file_across_streamed_or_split_graph(stream):
    model, abi, layers, panels = fixture(gate=True)
    _, counts = widen(model, abi, layers, panels, pages=8, wide_gate=stream)
    kind, expected = (STREAM, 1) if stream else (QUAD, 2)
    ops = {n.name: n for n in model.graph[0].op}
    fused = [n for n in ops.values() if n.type == kind]
    assert counts[kind] == len(fused) == expected
    assert len({n.input[1] for n in fused}) == 1
    for n in fused:
        assert list(n.input_desc[0].shape.dim) == ([4, 80, 128, 32] if stream else [80, 256, 32])
        assert list(n.output_desc[0].shape.dim) == [1, 512 if stream else 256, 9216]
        assert ops[node_name(n.input[1])].attr["file_path"].s.decode() == panels["0"]["path"]
        trans = ops[node_name(n.input[0])]
        order = ops[node_name(trans.input[1])].attr["value"].t
        assert np.frombuffer(order.data, "<i4").tolist() == ([0, 2, 1, 3] if stream else [1, 0, 2])


def test_filtered_om_audit_handles_strings_and_multiple_op_arrays(tmp_path):
    nodes = [
        dict(name="ignored", type="Const", attr={"s": 'braces { } and "op": [ ]'}),
        dict(
            name="g",
            type=STREAM,
            output_desc=[{"shape": {"dim": [1, 512, 9216]}}],
            attr=[{"key": "x", "value": {"s": 'a"{}'}}],
        ),
    ]
    doc = {"graph": [{"op": nodes}, {"metadata": {"op": [dict(name="d", type=DQ), dict(name="m", type=MM)]}}]}
    p = tmp_path / "atc.json"
    c.write(p, doc)
    needed = {DQ, STREAM}
    assert list(large_om_nodes(p, needed)) == [n for n in read_om_json(p) if n["type"] in needed]


def test_real_guarded_cli_replays_all_features_outside_timing(tmp_path):
    runner = os.getenv("DFLASH_TEST_TIMED_PREFILL_REPLAY")
    if not runner:
        pytest.skip("guarded host ACL runner with --timed-capture needed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft_w8_e2e/test"))
    from test_prefill_head import make_split_plan

    _, _, _, parts = make_split_plan(tmp_path, capacity=2048)
    models = []
    for gear in (256, 512):
        abi = copy.deepcopy(parts["body"]["abi"])
        abi["inputs"][0]["shape"][1] = gear
        abi["outputs"].extend(dict(abi["outputs"][1], name=s) for s in FEATURE_PAGES[1 : gear // 64])
        lines = [f"FAKE_CHUNK target_prefill{gear}"]
        for mark, side in (("I", "inputs"), ("O", "outputs")):
            for port in abi[side]:
                lines.append(
                    " ".join(map(str, (mark, port["name"], port["dtype"], len(port["shape"]), *port["shape"])))
                )
        p = tmp_path / f"body{gear}.om"
        p.write_text("\n".join(lines) + "\n")
        models.append(dict(om=c.identity(p), abi=abi))
    d = tmp_path / "blocks"
    d.mkdir()
    evidence = check_blocks(
        d, runner, *models, [j % 40 for j in range(983)], os.environ, os.environ, width=512, timed_runner=runner
    )
    assert [x["valid"] for x in evidence] == [512, 449, 471] and all(x["matched"] for x in evidence)
    assert all(len(x) == 10 for x in evidence[0]["replay_ms"]["samples"].values())
    assert evidence[0]["replay_ms"]["candidate_mean"] > 0 and "replay_ms" not in evidence[1]
    case = d / "p0-r512/wide"
    archive = archived(case, models[1]["abi"], timed=True)
    assert set(archive["golden"]) > set(FEATURE_PAGES)
    assert json.loads((case / "case/execution.json").read_text())["timing"]["per_timed_call_readback"]
