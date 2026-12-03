"""Host contract and real runner regressions for both weight-binding paths."""

# ruff: noqa: E402 -- use the same standalone module layout as the server.

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import graphs
from graphs import c, emit, final_files, shared_bytes, nd_desc
from air import protobuf_classes


def driver():
    spec = importlib.util.spec_from_file_location("prefill_weight_experiment", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record(path, data):
    path.write_bytes(data)
    return c.identity(path)


def descriptor():
    name = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not name:
        pytest.skip("installed GE descriptor required")
    return c.identity(name)


def example(tmp_path):
    desc = descriptor()
    cls, _ = protobuf_classes(Path(desc["path"]).read_bytes())
    msg = cls(name="sharing")
    g = msg.graph.add(name="body")
    a = g.op.add(name="public", type="Data", id=0)
    a.attr["index"].i = 0
    g.input.append("public:0")
    files = []
    for i in range(3):
        d = tmp_path / str(i)
        d.mkdir()
        # The two different contents have the same legacy filename. The third is an identical copy.
        f = record(d / "gate-up.i8", bytes([25 if i < 2 else 99]) * 128)
        files.append(f)
        n = g.op.add(name="w" + str(i), type="FileConstant", id=i + 1)
        n.attr["file_path"].s = os.fsencode(f["path"])
        n.attr["dtype"].dt = 2
        n.attr["shape"].list.i.extend([8, 16])
        nd_desc(n.output_desc.add(), "y", 3, [8, 16])
    end = g.op.add(name="net", type="NetOutput", id=4)
    end.input.extend(["w0:0", "w1:0", "w2:0"])
    air = record(tmp_path / "old.air", msg.SerializeToString())
    return desc, dict(air=air, payloads=files, abi=dict(inputs=[{"name": "public"}], outputs=[]))


@pytest.mark.parametrize("method", ["external", "inputs"])
def test_weight_graph_preserves_edges_offsets_and_identity(tmp_path, method):
    desc, src = example(tmp_path)
    folder = tmp_path / "stage"
    folder.mkdir()
    out = emit(folder, desc, src, method)
    m = graphs.load_model(desc, out["air"])
    g = m.graph[0]
    assert list(g.op[-1].input) == ["w0:0", "w1:0", "w2:0"]
    assert len(set(r["sha256"] for r in out["weights"])) == 2
    if method == "external":
        assert len(out["weights"]) == 2
        names = [Path(os.fsdecode(n.attr["file_path"].s)) for n in list(g.op)[1:4]]
        assert names[0] == names[1] != names[2] and all(f.is_file() for f in names)
        assert all(f.name in {r["name"] for r in out["weights"]} for f in names)
        weights = folder / "weight"
        weights.mkdir()
        blob = record(weights / "compiled_different.bin", b"compiled")
        dump = folder / "dump"
        dump.write_bytes(json.dumps({"location": str(names[0])}).encode())
        actual = final_files(folder, dump, out["weights"])
        assert {r["sha256"] for r in actual} == {blob["sha256"], src["payloads"][0]["sha256"]}
    else:
        assert [n.attr["index"].i for n in list(g.op)[:-1]] == [0, 1, 2, 3]
        assert list(g.input) == ["public:0", "w0:0", "w1:0", "w2:0"]
        assert [r["name"] for r in out["weights"]] == ["w0", "w1", "w2"]
        assert all(r["dtype"] == "int8" and r["shape"] == [8, 16] for r in out["weights"])


def test_weight_input_respects_original_file_offset(tmp_path):
    desc, src = example(tmp_path)
    m = graphs.load_model(desc, src["air"])
    n = m.graph[0].op[1]
    n.attr["offset"].i = 8
    n.attr["shape"].list.i[:] = [4, 16]
    src["air"] = record(tmp_path / "offset.air", m.SerializeToString())
    folder = tmp_path / "ports"
    folder.mkdir()
    out = emit(folder, desc, src, "inputs")
    view = out["weights"][0]
    assert (
        view["bytes"] == 64
        and c.verify({k: view[k] for k in ("path", "bytes", "sha256")}).read_bytes() == bytes([25]) * 64
    )


def fixture(tmp, method):
    data = record(tmp / "w.bin", bytes(range(32)) * 2048)
    alt = dict(data, name="immutable_w", shape=[data["bytes"]], dtype="int8")

    def spec(name, dtype, shape):
        return dict(name=name, dtype=dtype, shape=shape)

    models, cases = {}, {}
    for g in ("256", "512"):
        width = int(g)
        state = spec("t0_key", "float16", [1, 2])
        abi = dict(
            inputs=[
                spec("input_ids", "int64", [1, width]),
                spec("start_position", "int64", [1]),
                spec("valid_rows", "int16", [1]),
                state,
            ],
            outputs=[spec("target_top1", "int64", [1, 1]), state],
        )
        rows = [f"FAKE_CHUNK target_prefill{g}"]
        for k, ports in (("I", abi["inputs"] + ([alt] if method == "inputs" else [])), ("O", abi["outputs"])):
            rows.extend(
                " ".join(map(str, [k, s["name"], s["dtype"], len(s["shape"]), *s["shape"]])) for s in ports
            )
        if method != "inputs":
            rows.append(f"WEIGHT immutable_w {data['bytes']}")
        om = tmp / (g + ".om")
        om.write_text("\n".join(rows) + "\n")
        models[g] = dict(om=str(om), weights=[] if method == "stock" else [alt], abi=abi)
        for label, start, valid in (
            [("left", 0, width), ("right", 256, width), ("tail256", 512, width - 28)]
            if width == 256
            else [("wide", 0, width), ("tail512", 512, width - 41)]
        ):
            folder = tmp / label
            folder.mkdir()
            ids = np.arange(width, dtype="<i8") % 60
            inputs = {
                "input_ids": ids,
                "start_position": np.array([start], "<i8"),
                "valid_rows": np.array([valid], "<i2"),
                "t0_key": np.array([start, 7], "<u2"),
            }
            outputs = {
                "target_top1": np.array([(ids[valid - 1] + 1) % 64], "<i8"),
                "t0_key": np.array([start + valid, 7], "<u2"),
            }
            inp = {k: record(folder / ("x-" + k), v.tobytes()) for k, v in inputs.items()}
            gold = {k: record(folder / ("y-" + k), v.tobytes()) for k, v in outputs.items()}
            cases[label] = dict(
                gear=g,
                timed=not label.startswith("tail"),
                inputs=inp,
                golden=gold,
                mutations={"t0_key": gold["t0_key"]},
            )
    return models, cases


@pytest.fixture(scope="session")
def fake_bridge(tmp_path_factory):
    folder = tmp_path_factory.mktemp("acl-shared")
    fake = HERE.parents[1] / "runtime/cpp/tests/fake_acl"
    bridge = folder / "bridge.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O1",
            "-shared",
            "-fPIC",
            "-I" + str(fake),
            str(HERE / "acl_bridge.cpp"),
            str(fake / "fake_acl.cpp"),
            "-o",
            str(bridge),
        ],
        check=True,
    )
    return str(bridge)


def run_fake(tmp_path, bridge, method, order, corrupt=None):
    models, cases = fixture(tmp_path, method)
    spec = dict(
        bridge=bridge,
        method=method,
        order=order,
        models=models,
        cases=cases,
        pairs=[["left", "wide"], ["right", "wide"], ["tail256", "tail512"]],
        warmups=1,
        repetitions=3,
        workspace=1048576,
    )
    if corrupt == "writes":
        cases["wide"]["mutations"] = {}
    elif corrupt == "output":
        k = cases["right"]["golden"]["target_top1"]["path"]
        cases["right"]["golden"]["target_top1"] = record(Path(k), b"\x7f" * 8)
    elif corrupt == "same_shape_wrong_port":
        models["256"]["weights"][0]["name"] = "wrong_name"
    request, result = tmp_path / "spec.json", tmp_path / "run.json"
    c.write(request, spec)
    p = subprocess.run(
        [sys.executable, "-B", str(HERE / "device.py"), str(request), str(result)],
        capture_output=True,
        env=dict(os.environ, QWEN35_FAKE_PROFILE_VARIATION="wide_prefill_ref_update"),
    )
    if corrupt:
        assert p.returncode != 0 and not result.exists()
        return p.stderr.decode()
    assert p.returncode == 0, p.stderr.decode()
    return c.read(result), cases


@pytest.mark.parametrize("order", [["256", "512"], ["512", "256"]])
@pytest.mark.parametrize("method", ["external", "inputs"])
def test_alternating_two_models_complete_outputs_mutations_survivor_and_memory(
    tmp_path, fake_bridge, method, order
):
    control = tmp_path / "old"
    control.mkdir()
    api = driver()
    private, cases = run_fake(control, fake_bridge, "stock", order)
    row, other = run_fake(tmp_path, fake_bridge, method, order)
    m = api.metrics(row, order, other)
    old = api.metrics(private, order, cases)
    assert row["uploads"] == {order[0]: 65536, order[1]: 0}
    assert row["verified_pool_bytes"] == 65536
    assert old["bytes"]["second_ready"] - m["bytes"]["second_ready"] == 65536
    assert m["bytes"]["release_drift"] == 0
    assert all(r["n"] == 6 and r["p95"] > 0 for r in m["ms"].values())
    assert row["checks"]["tail512"] >= 2 and row["survivors"]


@pytest.mark.parametrize(
    "fault,match",
    [
        ("writes", "input-after/t0_key"),
        ("output", "output/target_top1"),
        ("same_shape_wrong_port", "weight port order"),
    ],
)
def test_digest_checks_and_weight_order_cannot_false_pass(tmp_path, fake_bridge, fault, match):
    message = run_fake(tmp_path, fake_bridge, "inputs", ["512", "256"], corrupt=fault)
    assert match in message


def test_shared_bytes_counts_physical_content_once(tmp_path):
    a = record(tmp_path / "a", b"a" * 128)
    b = record(tmp_path / "b", b"b" * 128)
    assert shared_bytes({"256": {"weights": [a, b, a]}, "512": {"weights": [a, a]}}) == 128
