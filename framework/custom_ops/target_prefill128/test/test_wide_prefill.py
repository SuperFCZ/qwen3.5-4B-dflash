import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wide_graph import Builder, DQ, MM, OP, SECOND, node_name, widen, c
from pair_graph import protobuf_classes, tensor_node
from pair_kernel import custom_nodes
from measure128 import extend_plan, residents
from experiment128 import reference_writes


def load_driver():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "run.py"
    spec = importlib.util.spec_from_file_location("prefill128_driver", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


@pytest.mark.parametrize("legacy", [True, False])
def test_air_resume_uses_schema_bytes_across_new_run_directories(tmp_path, legacy):
    driver = load_driver()
    old, new = tmp_path / "old", tmp_path / "new"
    for directory in (old, new):
        directory.mkdir()
        (directory / "cann-ge.desc").write_bytes(b"ge-schema")
    record = c.identity(old / "cann-ge.desc")
    current = c.identity(new / "cann-ge.desc")

    def contract(key):
        return dict(inputs=["air", [], {}, True, key, "graph-code"])

    first = driver.Stages(old, None)
    first.run(
        "air", contract(record if legacy else driver.schema_key(first, "air", record)), lambda d: "frozen"
    )
    resumed = driver.Stages(new, old)
    reuse = driver.schema_key(resumed, "air", current)
    assert resumed.run("air", contract(reuse), lambda d: pytest.fail("re-exported identical graph")) == "frozen"
    (new / "cann-ge.desc").write_bytes(b"new-bytes")
    changed = driver.schema_key(resumed, "air", c.identity(new / "cann-ge.desc"))
    assert resumed.run("air", contract(changed), lambda d: "rebuilt") == "rebuilt"


def test_resume_checked_model_through_runner_and_both_cohorts(tmp_path, monkeypatch):
    driver = load_driver()

    def file(path, content=""):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return c.identity(path)

    base, failed, out = [tmp_path / n for n in ("target-gate-up-e2e-base", "target-prefill128-failed", "out")]
    for folder in (base, failed, out):
        folder.mkdir()
    desc = file(base / "cann-ge.desc")
    file(out / "cann-ge.desc")
    old_plan = file(base / "plan", "M64")
    new_plan = file(failed / "plan", "M128")
    old_exe = file(base / "runner", "old")
    new_exe = file(out / "new-runner", "new")
    old_index = file(base / "index")
    atc = file(tmp_path / "atc")
    Path(atc["path"]).chmod(0o755)
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    binding = dict(script=file(tmp_path / "dynamic/bin/set_env.bash"), order=[str(tmp_path / "dynamic")])
    root = file(tmp_path / "head/result.json", "{}")
    conv = file(tmp_path / "conv/result.json", json.dumps({"baseline": root}))
    original = dict(
        status="MEASURED_AND_PROFILED",
        same_workload=True,
        token_matches=60,
        round_matches=60,
        capture=old_index,
        models={"body": old_exe},
        baseline=conv,
        plan=old_plan,
        runner=old_exe,
        groups={},
        workspace={"shared_bytes": 20},
        variants={"verify": "pack128-prefetch"},
    )
    c.write(base / "result.json", original)
    cmdfile = base / "command.json"
    c.write(
        cmdfile,
        [
            old_exe["path"],
            "--model",
            old_plan["path"],
            "--model-sha256",
            old_plan["sha256"],
            "--prompt-batch-sha256",
            "batch",
            "--max-draft-tokens",
            "15",
        ],
    )
    old = dict(om=old_exe, abi={})
    snap = file(failed / "p0-r128/wide/case/execution.json", "{}")
    saved = {
        "air": {"air": desc},
        "panel-package": {"root": str(tmp_path), "binaries": []},
        "atc": old,
        "plan": new_plan,
        "blocks": [{"matched": True, "capture": snap}],
    }
    prior = {
        "generation": dict(index=old_index, command=c.identity(cmdfile)),
        "air-body": dict(air=desc, abi={}, payloads=[]),
        "atc-body": old,
        "runners": dict(ac_om_runner=old_exe),
        "panels-verify": {str(i): {} for i in range(32)},
    }

    class Stages:
        def __init__(self, current, prior):
            self.previous = {}

        def completed(self, name):
            return dict(result=prior[name], contract=dict(inputs=[desc, [], [], binding, str(tmp_path), atc]))

        def run(self, name, key, action):
            if name in saved:
                return saved[name]
            d = out / name
            d.mkdir()
            return action(d)

    monkeypatch.setattr(driver, "Stages", Stages)
    history = dict(
        prompts=[dict(group="short", id="s", tokens=[1]), dict(group="long", id="l", tokens=[1] * 200)],
        batch={"sha256": "batch"},
    )
    monkeypatch.setattr(driver, "archive_inputs", lambda *args: history)
    monkeypatch.setattr(
        driver,
        "add_provider",
        lambda *args: (dict(PATH=str(tmp_path), ASCEND_CUSTOM_OPP_PATH="/native"), binding),
    )
    monkeypatch.setattr(driver, "audit", lambda *args: {})

    def build(d, source, cann, env, *, rebuild):
        assert rebuild and c.verify(source["runner"]) == Path(old_exe["path"])
        return {"file": new_exe}

    monkeypatch.setattr(driver, "runner", build)
    monkeypatch.setattr(
        driver,
        "batch",
        lambda out, h, g: dict(prompts=[p for p in h["prompts"] if p["group"] == g], batch={"sha256": g}),
    )
    measured = []

    def launch(d, sub, plan, exe, env, reference_command):
        assert plan == new_plan and exe["file"] == new_exe and reference_command[-1] == "15"
        assert new_plan["sha256"] in reference_command and sub["batch"]["sha256"] in reference_command
        measured.append(sub["prompts"][0]["id"])
        return {"index": file(d / "index")}

    monkeypatch.setattr(driver, "launch", launch)
    monkeypatch.setattr(driver, "memory", lambda *args, **kwargs: {"shared_bytes": 20})
    monkeypatch.setattr(
        driver, "compare", lambda *args: dict(token_matches=60, round_matches=60, same_workload=True)
    )
    monkeypatch.setattr(driver, "bind_msprof", lambda *args: {"file": desc})

    def profile(d, case, *args):
        assert case == failed / "p0-r128" / d.name.removeprefix("profile-")
        return {"task_ms": {}}

    monkeypatch.setattr(driver, "profile_tasks", profile)
    args = SimpleNamespace(from_run=base.name, resume=failed.name, split_gate=False)
    assert driver.run(out, args, {}) == "MEASURED_AND_PROFILED"
    assert measured == ["l", "s"]


def fixture(*, gate=False):
    schema = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not schema:
        pytest.skip("CANN GE descriptor required")
    M, _ = protobuf_classes(Path(schema).read_bytes())
    m = M(name="test")
    g = m.graph.add(name="body")
    cls = type(g.op.add())
    del g.op[:]
    abi = {"inputs": [], "outputs": []}
    for name, dtype, dt, shape in (
        ("input_ids", "int64", 8, [1, 64]),
        ("start_position", "int64", 8, [1]),
        ("valid_rows", "int16", 5, [1]),
        ("t0_recurrent", "float32", 1, [1]),
    ):
        n = tensor_node(cls, name, "Data", [("", name, dt, shape)], [("y", dt, shape)])
        n.attr["index"].i = len(abi["inputs"])
        abi["inputs"].append(dict(name=name, dtype=dtype, shape=shape))
        g.op.add().CopyFrom(n)
        g.input.append(name + ":0")
    b = Builder(cls)
    k = 2560 if gate else 2
    b.op(
        "encode",
        "TestEncode",
        [("input_ids:0", "ids", 8, [1, 64]), ("start_position:0", "start", 8, [1])],
        [("x", 2, [1, 64, k])],
    )
    q = tensor_node(
        cls, "dq", DQ, [("pf128_encode:0", "x", 2, [1, 64, k])], [("q", 3, [1, 64, k]), ("s", 1, [1, 64])]
    )
    b.add(q)
    b.op("sc", "Reshape", [("dq:1", "x", 1, [1, 64]), (b.const([64]), "shape", 7, [1])], [("s", 1, [64])])
    layers, panels = {}, {}
    if gate:
        for name in ("sg", "su"):
            b.add(tensor_node(cls, name, "Const", [], [("y", 1, [1])]))
        branch = dict(gate=dict(dq="dq", rows="pf128_sc", scale="sg"), up=dict(scale="su"))
        nodes, name = custom_nodes(cls, branch, 64, "/old-panel", "pack256", "layer0")
        for n in nodes:
            b.add(n)
        layers["0"], panels["0"] = {"fused": name}, {"path": "/verify-n128-panel"}
        y = b.op(
            "product",
            "Mul",
            [(name + ":0", "x", 2, [1, 64, 9216]), (name + ":1", "y", 2, [1, 64, 9216])],
            [("z", 2, [1, 64, 9216])],
        )
    else:
        w = tensor_node(cls, "weight", "FileConstant", [], [("y", 3, [2, 2])])
        w.attr["dtype"].dt = 2
        w.attr["shape"].list.i[:] = [2, 2]
        b.add(w)
        b.add(tensor_node(cls, "scale", "FileConstant", [], [("y", 1, [1])]))
        y = b.add(
            tensor_node(
                cls,
                "mm",
                MM,
                [
                    ("dq:0", "x", 3, [1, 64, 2]),
                    ("weight:0", "w", 3, [2, 2]),
                    ("scale:0", "scale", 1, [1]),
                    ("", "offset", 1, []),
                    ("", "bias", 1, []),
                    ("pf128_sc:0", "s", 1, [64]),
                ],
                [("y", 2, [1, 64, 2])],
            )
        )
    width = 9216 if gate else 2
    b.op(
        "commit",
        "TestCommit",
        [(y, "x", 2, [1, 64, width]), ("valid_rows:0", "len", 5, [1]), ("t0_recurrent:0", "state", 1, [1])],
        [("hidden", 2, [1, 1, width]), ("features", 2, [1, 64, width]), ("next", 1, [1])],
    )
    sig = [
        ("prefill_head_input", "float16", 2, [1, 1, width]),
        ("features", "float16", 2, [1, 64, width]),
        ("t0_recurrent", "float32", 1, [1]),
    ]
    b.add(
        tensor_node(
            cls,
            "NetOutput",
            "NetOutput",
            [("pf128_commit:" + str(i), name, dt, shape) for i, (name, _, dt, shape) in enumerate(sig)],
            [],
        )
    )
    abi["outputs"] = [dict(name=n, dtype=t, shape=s) for n, t, _, s in sig]
    g.op.extend(b.nodes.values())
    g.output.extend(g.op[-1].input)
    return m, abi, layers, panels


def evaluate(model, ids, start, valid, state):
    values = dict(
        input_ids=[ids],
        start_position=[np.array([start])],
        valid_rows=[np.array([valid])],
        t0_recurrent=[state],
    )
    for n in model.graph[0].op:
        args = [values[node_name(e)][int(e.rsplit(":", 1)[1])] for e in n.input if e and not e.endswith(":-1")]
        if n.type == "Data":
            continue
        if n.type == "Const":
            t = n.attr["value"].t
            out = [
                np.frombuffer(t.data, {5: "<i2", 7: "<i4", 8: "<i8"}[t.desc.dtype]).reshape(t.desc.shape.dim)
            ]
        elif n.type == "FileConstant":
            out = [np.array([[1, 2], [-1, 1]], "i1") if n.name == "weight" else np.ones(1, "f4")]
        elif n.type == "Slice":
            x, lo, size = args
            out = [x[tuple(slice(a, a + b) for a, b in zip(lo, size, strict=True))]]
        elif n.type == "Add":
            out = [args[0] + args[1]]
        elif n.type == "Sub":
            out = [args[0] - args[1]]
        elif n.type == "ConcatD":
            out = [np.concatenate(args, axis=n.attr["concat_dim"].i)]
        elif n.type == "TestEncode":
            out = [np.stack((args[0] % 13, (args[0] + args[1]) % 9), axis=-1).astype("f2")]
        elif n.type == DQ:
            out = [args[0].astype("i1"), np.ones(args[0].shape[:-1], "f4")]
        elif n.type == "Reshape":
            out = [args[0].reshape(args[1])]
        elif n.type == MM:
            out = [((args[0].astype("i4") @ args[1]) * args[2] * args[3][:, None]).astype("f2")]
        elif n.type == "TestCommit":
            x, length, initial = args
            h = x.astype("f4").cumsum(axis=1) + initial
            end = int(length[0]) - 1
            h[:, end + 1 :] = 0
            out = [h[:, end : end + 1].astype("f2"), h.astype("f2"), h[:, end, :1].reshape(1)]
        else:
            assert n.type == "NetOutput"
            return args
        values[n.name] = out
    raise AssertionError("missing outputs")


@pytest.mark.parametrize("valid", [65, 79, 96, 127, 128])
def test_wide_projection_two_serial_state_pages(valid):
    m, abi, layers, panels = fixture()
    ref = type(m).FromString(m.SerializeToString())
    new, counts = widen(m, abi, layers, panels)
    assert counts[MM] == counts[DQ] == 1 and new["outputs"][-1]["name"] == SECOND
    op = next(n for n in m.graph[0].op if n.type == MM)
    assert list(op.input_desc[0].shape.dim) == [1, 128, 2] and list(op.input_desc[5].shape.dim) == [128]
    assert list(m.graph[0].output) == list(m.graph[0].op[-1].input)
    x = np.random.default_rng(valid).integers(0, 50, (1, 128))
    x[:, valid:] = 0
    state = np.array([3.5], "f4")
    first = evaluate(ref, x[:, :64], 128, 64, state)
    second = evaluate(ref, x[:, 64:], 192, valid - 64, first[2])
    output = evaluate(m, x, 128, valid, state)
    assert all(
        np.array_equal(a, b) for a, b in zip(output, [second[0], first[1], second[2], second[1]], strict=True)
    )


@pytest.mark.parametrize("wide", [True, False])
def test_gate_gear_and_original_weight_binding(wide):
    m, abi, layers, panels = fixture(gate=True)
    _, counts = widen(m, abi, layers, panels, wide_gate=wide)
    table = {n.name: n for n in m.graph[0].op}
    ops = [n for n in table.values() if n.type == OP]
    assert len(ops) == (1 if wide else 2)
    for n in ops:
        expected = "/verify-n128-panel" if wide else "/old-panel"
        assert table[node_name(n.input[1])].attr["file_path"].s.decode() == expected
        assert list(n.input_desc[0].shape.dim) == [80, 128 if wide else 64, 32]
        assert bool(n.attr["cube_dequant"].i)
    assert counts[DQ] == (1 if wide else 2)


def test_reference_side_effects_protect_unrelated_pages(tmp_path):
    def file(name, changes):
        a = np.zeros((4, 64), np.uint8)
        for i in changes:
            a[i] = i + 1
        p = tmp_path / name
        a.tofile(p)
        return {"path": str(p)}

    key = "t1_key"
    abi = {"inputs": [dict(name=key, shape=[4, 1, 64, 1])]}
    src = {key: file("old", [])}
    first = {key: file("first", [1])}
    second = {key: file("second", [1, 2])}
    for actual in (first, second):
        assert reference_writes(abi, 64, src, (first, first), (second, second), actual) == []
    assert reference_writes(abi, 64, src, (first, first), (second, second), {key: file("bad", [0, 1, 2])}) == [
        key
    ]


@pytest.mark.parametrize("pages", [2, 4, 8])
def test_second_kv_write_follows_first_attention_read(pages):
    m, abi, layers, panels = fixture()
    g = m.graph[0]
    net = g.op[-1]
    cls = type(net)
    caches = []
    for suffix in ("key", "value"):
        name = "t1_" + suffix
        spec = dict(name=name, dtype="float16", shape=[4, 1, 64, 16])
        inp = tensor_node(cls, name, "Data", [("", "x", 2, spec["shape"])], [("y", 2, spec["shape"])])
        inp.attr["index"].i = len(abi["inputs"])
        abi["inputs"].append(spec)
        abi["outputs"].append(spec)
        g.input.append(name + ":0")
        g.op.add().CopyFrom(inp)
        writer = tensor_node(
            cls,
            suffix + "_write",
            "CacheUpdate",
            [(name + ":0", "ref", 2, spec["shape"])],
            [("y", 2, spec["shape"])],
        )
        g.op.add().CopyFrom(writer)
        caches.append(writer.name + ":0")
        net.input.append(caches[-1])
        net.input_desc.add().CopyFrom(writer.output_desc[0])
        g.output.append(caches[-1])
    att = tensor_node(
        cls,
        "attention",
        "AdnFusedInferAttention",
        [(e, "p", 2, [1]) for e in ["pf128_encode:0", *caches]],
        [("y", 2, [1])],
    )
    g.op.add().CopyFrom(att)
    net.input.append("attention:-1")
    widen(m, abi, layers, panels, pages=pages)
    nodes = {n.name: n for n in g.op}
    prefixes = ["", "pf_next_", *(f"pf_page{i}_" for i in range(2, pages))]
    for name in ("key_write", "value_write"):
        for prev, cur in zip(prefixes[:-1], prefixes[1:], strict=True):
            assert list(nodes[cur + name].input) == [prev + name + ":0", prev + "attention:-1"]
        assert prefixes[-1] + name + ":0" in nodes["NetOutput"].input
    assert list(nodes["NetOutput"].input[-pages:]) == [p + "attention:-1" for p in prefixes]


def test_prefill_latency_includes_head_and_both_draft_pages(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft_w8_e2e/test"))
    from test_workspace import case
    from context_measure import timings
    from run_workspace import request_summary
    from measure128 import compare

    old_plan, new_plan = ({"sha256": s} for s in ("old", "new"))
    prompts = [dict(id="s", group="short", tokens=[2] * 32), dict(id="l", group="long", tokens=[2] * 129)]
    old = dict(reports={})
    new = {p["group"]: dict(reports={}, residents=residents([p])) for p in prompts}
    saved = {}
    total = []
    for p in prompts:
        a = case(p, old_plan, 1)
        a["abi"].update(graph_count=6, om_count=6, split_target_prefill_head=True)
        a["protocol"]["max_resident_models"] = 6
        for m in a["dflash"]["measurements"]:
            m["stage_ms"]["target_prefill_head"] = [3]
        b = copy.deepcopy(a)
        b["abi"].update(graph_count=7, om_count=7, target_prefill128=True)
        b["protocol"]["max_resident_models"] = new[p["group"]]["residents"]
        b["model"] = new_plan
        if p["group"] == "long":
            for m in b["dflash"]["measurements"]:
                m["stage_ms"].update(target_prefill=[70], target_prefill128=[110])
                m["latency_ms"]["prefill"] -= 30
                m["latency_ms"]["model_total"] -= 30
        for name, obj, cap in (("old", a, old), ("new", b, new[p["group"]])):
            f = tmp_path / (name + p["id"] + ".json")
            c.write(f, obj)
            cap["reports"][p["id"]] = c.identity(f)
        rows = [
            dict(r, prompt=p["id"], repetition=i) for i, r in enumerate(timings(a, p, old_plan, context=True))
        ]
        total.extend(rows)
        saved[p["group"]] = {"gate_up": request_summary(rows)}
    saved["all"] = {"gate_up": request_summary(total)}
    result = compare(tmp_path, dict(prompts=prompts), old, new, old_plan, new_plan, saved)
    before, after = result["groups"]["long"].values()
    assert result["token_matches"] == result["round_matches"] == 6 and result["same_workload"]
    assert (before["paired_pages_ms"]["mean_ms"], after["paired_pages_ms"]["mean_ms"]) == (140, 110)
    assert (
        after["prefill_last"]["mean_ms"] == 73 and after["context"]["count"] == 6 and after["single_calls"] == 3
    )


@pytest.mark.parametrize("sizes", [(1, 63, 64), (65, 79, 127, 128), (64, 65, 128, 129, 192, 193)])
def test_scheduler_and_feature_handoff(tmp_path, sizes):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("host fake ACL batch runner needed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft_w8_e2e/test"))
    from test_prefill_head import make_split_plan

    _, base, _, parts = make_split_plan(tmp_path)
    abi = copy.deepcopy(parts["body"]["abi"])
    abi["inputs"][0]["shape"][1] = 128
    abi["outputs"].append(dict(abi["outputs"][1], name=SECOND))
    lines = ["FAKE_CHUNK target_prefill128"]
    for side, mark in (("inputs", "I"), ("outputs", "O")):
        for v in abi[side]:
            lines.append(" ".join(map(str, (mark, v["name"], v["dtype"], len(v["shape"]), *v["shape"]))))
    om = tmp_path / "wide.om"
    om.write_text("\n".join(lines) + "\n")
    d = tmp_path / "wide"
    d.mkdir()
    plan = extend_plan(d, base, dict(om=c.identity(om), abi=abi))
    batch = tmp_path / "batch"
    batch.write_text(
        "QWEN35_PROMPT_BATCH_V1\n"
        + "".join(f'p{n} "' + ",".join(str(i % 40) for i in range(n)) + '"\n' for n in sizes)
    )
    runs = []
    for name, model in (("m64", base), ("wide", plan)):
        path = tmp_path / (name + ".json")
        r = subprocess.run(
            [
                exe,
                "--model-kind",
                "chunk",
                "--mode",
                "dflash",
                "--model",
                model["path"],
                "--model-sha256",
                model["sha256"],
                "--prompt-batch",
                str(batch),
                "--prompt-batch-sha256",
                c.sha(batch),
                "--low-memory",
                "--trace-rounds",
                "--device-id",
                "0",
                "--eos-token-ids",
                "63",
                "--pad-token-id",
                "0",
                "--max-new-tokens",
                "24",
                "--max-draft-tokens",
                "15",
                "--warmup",
                "1",
                "--repetitions",
                "3",
                "--output",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        cases = []
        for n, case in zip(sizes, c.read(path)["cases"], strict=True):
            z = c.read(case["report"])
            pages = (n + 63) // 64
            if name == "wide":
                assert z["abi"]["target_prefill128"] and z["protocol"]["max_resident_models"] == residents(
                    [dict(tokens=range(s)) for s in sizes]
                )
            for m in z["dflash"]["measurements"]:
                case_t = m["stage_ms"]
                pair = pages // 2 if name == "wide" else 0
                assert (
                    len(case_t.get("target_prefill128", [])) == pair
                    and len(case_t.get("target_prefill", [])) == pages - 2 * pair
                )
                assert (
                    len(case_t["target_prefill_head"]) == 1
                    and len(case_t.get("draft_context64", [])) == pages - 1
                )
                cases.append((m["generated_token_ids"], m["rounds"], m["stop_reason"]))
        runs.append(cases)
    assert runs[0] == runs[1]
