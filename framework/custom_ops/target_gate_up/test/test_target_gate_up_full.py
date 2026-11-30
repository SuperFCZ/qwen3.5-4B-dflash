import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_pair import fixture
from pair_graph import DQ, MM, OP, c, pairs, spec
from full_graph import rewrite
import full_graph
import full_measure
import run_full


def test_each_layer_uses_its_own_two_weights_and_scales(tmp_path, monkeypatch):
    source, _ = fixture(tmp_path)
    monkeypatch.setattr(full_graph, "load_model", lambda *args: source)
    manifest, zero = [], {}
    for i in range(32):
        for branch in ("gate", "up"):
            entries = {}
            for key, suffix in (("weight", "W_q"), ("scale", "scale")):
                path = tmp_path / f"body_layers_{i}_mlp_{branch}_proj_{suffix}"
                rec = (
                    c.identity(path)
                    if i == 0
                    else {"path": str(path), "sha256": path.name, "bytes": path.stat().st_size}
                )
                manifest.append(rec)
                entries[key] = rec
            if i == 0:
                zero[branch] = entries
    first = tmp_path / "layer0-panel"
    first.write_bytes(b"measured")
    winner = dict(
        name="pack256", weights=zero, layouts={"gate": "nz-nk", "up": "nz-nk"}, packed=c.identity(first)
    )
    calls = []

    def pack(d, weights, layout, width):
        i = len(calls) + 1
        for branch, v in weights.items():
            for key, suffix in (("weight", "W_q"), ("scale", "scale")):
                assert v[key]["path"] == str(tmp_path / f"body_layers_{i}_mlp_{branch}_proj_{suffix}")
        assert layout == winner["layouts"] and width == 256
        calls.append(i)
        return {"path": str(d)}

    monkeypatch.setattr(full_graph, "pack", pack)
    panels = full_graph.pack_layers(tmp_path, None, {"air": {}, "payloads": manifest}, winner)
    assert panels["0"] == winner["packed"] and len(panels) == 32 and calls == list(range(1, 32))


@pytest.mark.parametrize("rows,variant,width", [(64, "pack256", 256), (16, "pack128-prefetch", 128)])
def test_all_32_pairs_keep_ports_scales_dependencies_and_ref_writes(tmp_path, rows, variant, width):
    source, abi = fixture(tmp_path)
    graph = source.graph[0]
    nodes = {n.name: n for n in graph.op}
    branches = pairs(graph)
    abi["inputs"].append(spec("input_ids", "int64", [1, rows]))
    graph.input.append("ids:0")
    ids = graph.op.add(name="ids", type="Data", id=len(graph.op))
    ids.attr["index"].i = 1
    previous = "norm:0"
    for i, b in sorted(branches.items()):
        for proj in b.values():
            nodes[proj["dq"]].input[0] = previous
        swish = graph.op.add(name=f"swish{i}", type="Swish", id=len(graph.op))
        swish.input.append(b["gate"]["mm"] + ":0")
        mul = graph.op.add(name=f"mul{i}", type="Mul", id=len(graph.op))
        mul.input.extend([swish.name + ":0", b["up"]["mm"] + ":0"])
        previous = mul.name + ":0"
    up = branches[0]["up"]
    ref = graph.op.add(name="ref_write", type="CacheUpdate", id=len(graph.op))
    ref.input[:] = [up["dq"] + ":1", up["mm"] + ":-1"]
    end = graph.op.add(name="NetOutput", type="NetOutput", id=len(graph.op))
    end.input.extend([previous, up["mm"] + ":0", "ref_write:-1"])
    graph.output.extend(end.input[:2])
    original_inputs = list(graph.input)
    panels = {str(i): {"path": str(tmp_path / f"{i}.packed")} for i in branches}
    layer_map = rewrite(source, abi, panels, variant)
    ops = {n.name: n for n in graph.op}
    assert original_inputs == list(graph.input)
    assert list(graph.output) == list(ops["NetOutput"].input[:2]) == [previous, "target_mlp_l0_gate_up:1"]
    assert list(ops["ref_write"].input) == [branches[0]["gate"]["dq"] + ":1", "target_mlp_l0_gate_up:-1"]
    assert {n.type for n in ops.values()} >= {OP, DQ, "CacheUpdate", "NetOutput"}
    assert sum(n.type == DQ for n in ops.values()) == sum(n.type == OP for n in ops.values()) == 32
    assert not any(n.type == MM for n in ops.values())
    assert len({n.id for n in ops.values()}) == len(ops)
    emitted = set()
    for n in graph.op:
        assert all(e.rsplit(":", 1)[0] in emitted for e in n.input if e)
        emitted.add(n.name)
    for i, b in branches.items():
        name = layer_map[str(i)]["fused"]
        fused = ops[name]
        assert fused.attr["cube_dequant"].i == 1
        assert fused.attr["prefetch_b"].i == (rows == 16)
        assert list(fused.input[2:]) == [
            b["gate"]["rows"] + ":0",
            b["gate"]["scale"] + ":0",
            b["up"]["scale"] + ":0",
        ]
        assert list(fused.output_desc[0].shape.dim) == list(fused.output_desc[1].shape.dim) == [1, rows, 9216]
        assert ops[f"swish{i}"].input[0] == name + ":0" and ops[f"mul{i}"].input[1] == name + ":1"
        packed = ops[fused.input[1].rsplit(":", 1)[0]]
        assert packed.attr["file_path"].s.decode() == panels[str(i)]["path"]
        assert packed.attr["shape"].list.i[1] == width // 32
        assert not any(p["weight"] in ops for p in b.values())


def test_measured_winners_use_only_the_receipt_and_device_object(tmp_path):
    from experiment import Stages

    def touch(name):
        p = tmp_path / name
        p.write_bytes(b"123")
        return c.identity(p)

    base, obj = touch("baseline"), touch("binary.o")
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    stages = Stages(sweep, None)
    package = dict(
        vendor=str(tmp_path.resolve()),
        binaries=[obj],
        implementation=dict(
            path="never-open-this-source.cpp",
            sha256=c.sha(run_full.HERE / "op_kernel/target_gate_up_panel.cpp"),
        ),
    )
    stages.run("new-operator", {}, lambda _: package)
    groups = {}
    for k, mode, width in (("body", "pack256", 256), ("verify", "pack128-prefetch", 128)):
        om, packed = touch(k + ".om"), touch(k + ".bin")
        layout = {"gate": "nz-nk", "up": "nz-nk"}
        stages.run(
            f"{k}-check-{mode}",
            {"inputs": [om]},
            lambda _: {"ok": True, "executions": dict(real=1, basis=2, stress=3)},
        )
        stages.run(f"{k}-b1-n{width}", {"inputs": [{"layer": 0}, layout, width, "code"]}, lambda _: packed)
        groups[k] = dict(
            timing=dict(selected=mode),
            profiles={mode: {"matched": 30}},
            modes={mode: om},
            layouts=layout,
            packed_by_width={str(width): packed},
        )
    report = dict(status="MEASURED_AND_PROFILED", baseline=base, package=package, groups=groups)
    c.write(sweep / "result.json", report)
    selected, _ = run_full.winners(tmp_path, sweep, base)
    assert [selected[k]["name"] for k in ("body", "verify")] == ["pack256", "pack128-prefetch"]
    groups["verify"]["timing"]["selected"] = "native"
    c.write(sweep / "result.json", report)
    with pytest.raises(ValueError, match="performance result"):
        run_full.winners(tmp_path, sweep, base)


def test_linked_provider_counts_and_wrong_panel_backend(monkeypatch, tmp_path):
    from collections import Counter

    a, b = {"om": "old"}, {"om": "new"}

    def counts(model):
        n = 249
        return Counter(
            {
                (DQ, "aic", "dynamic"): n - (32 if model == b else 0),
                (MM, "aic", "quant"): n - (64 if model == b else 0),
                ("CacheUpdate", "aic", "scatter"): 256,
            }
        )

    monkeypatch.setattr(full_measure, "engines", counts)
    names = {str(i): {"fused": f"f{i}"} for i in range(32)}
    linked = {
        v["fused"]: dict(type=OP, engine="AIcoreEngine", blocks=8, vendor=str(tmp_path)) for v in names.values()
    }
    monkeypatch.setattr(full_measure, "compiled_inventory", lambda m: linked)
    assert full_measure.audit(a, b, names, tmp_path, "verify")["counts"] == {DQ: 217, MM: 185}
    linked["f12"]["vendor"] = str(tmp_path.parent)
    with pytest.raises(ValueError, match="backend"):
        full_measure.audit(a, b, names, tmp_path, "verify")


def test_profile_counts_only_the_32_bound_layers_in_both_executions(tmp_path):
    path = tmp_path / "op_summary.csv"
    names = {f"layer{i}" for i in range(32)}
    with path.open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["Op Name", "Op Type", "Task Duration(us)"])
        for _ in range(2):
            for name in names:
                table.writerow(["model/" + name, OP, 250])
            table.writerow(["readout", MM, 500])
    assert full_measure.task_sum(path, OP, names)["ms_per_execute"] == 8
    with path.open("a") as stream:
        stream.write("layer3,TargetGateUpPanel,250\n")
    with pytest.raises(ValueError, match="incomplete"):
        full_measure.task_sum(path, OP, names)


def test_replay_preserves_per_buffer_mismatch_receipts(monkeypatch, tmp_path):
    folder = tmp_path / "case"
    folder.mkdir()
    c.write(folder / "execution.json", {"status": "PASS"})
    a, b = {"sha256": "a"}, {"sha256": "b"}
    monkeypatch.setattr(full_measure, "capture", lambda *args, **kwargs: ({"state": a}, {"cache": b}))
    sample = dict(inputs={}, golden={"state": a}, mutations={"cache": b})
    assert full_measure.replay(tmp_path, None, {}, sample, {}, "verify")["matched"]
    sample.update(golden={"state": b}, mutations={})
    diff = full_measure.replay(tmp_path, None, {}, sample, {}, "verify")
    assert not diff["matched"] and set(diff["differences"]) == {"output/state", "ref/cache"}


@pytest.mark.parametrize("states_match", [True, False])
def test_full_driver_replaces_two_oms_and_times_candidate_once(monkeypatch, tmp_path, states_match):
    from types import SimpleNamespace
    from experiment import Stages

    def file(path, data):
        path.write_text(data)
        return c.identity(path)

    base, sweep, out = (tmp_path / n for n in ("target-conv-window-base", "target-gate-up-winners", "out"))
    for folder in (base, sweep, out):
        folder.mkdir()
    file(base / "cann-ge.desc", "schema")
    file(out / "cann-ge.desc", "schema")
    file(sweep / "result.json", "{}")
    stages = Stages(base, None)
    models = {}
    plan_text = "header\n"
    for role, graph_role in (("body", "target_prefill"), ("verify", "target_verify")):
        src = stages.run(
            "air-" + role, {}, lambda d: dict(air=file(d / "model.air", role), abi={}, payloads=[])
        )
        ref = stages.run("atc-" + role, {}, lambda d: dict(om=file(d / "model.om", role), abi={}))
        om = ref["om"]
        c.write(Path(om["path"]).parent / "atc-command.json", ["--model=" + src["air"]["path"]])
        models[role] = dict(src, om=om, input_dir=str(base / role / "case/inputs"))
        plan_text += f'graph {graph_role} "{om["path"]}" {om["sha256"]}\nend\n'
    plan_text += 'graph draft "unchanged" hash\nend\ndone\n'
    plan = file(base / "plan", plan_text)
    runner = file(base / "runner", "runner")
    cmd = [runner["path"], "--model", plan["path"], "--model-sha256", plan["sha256"]]
    c.write(base / "command.json", cmd)
    control = stages.run(
        "generation",
        {},
        lambda d: dict(
            index=file(d / "batch", "old"),
            reports={"zh_explain": file(d / "zh.json", "{}")},
            command=c.identity(base / "command.json"),
        ),
    )
    stages.run("state-check", {}, lambda d: ["prefill-64-64", "prefill-128-1", "verify-1", "verify-3"])
    c.write(
        base / "result.json",
        dict(
            capture=control["index"],
            groups={"all": "previous"},
            profiles={k: {"candidate": {"csv": k}} for k in models},
        ),
    )
    # Device and profiler calls are the only source of simulated measurements here.
    atc = tmp_path / "atc"
    file(atc, "tool")
    atc.chmod(0o755)
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    assets = dict(
        models=models,
        workspace=64,
        plan=plan,
        baseline=c.identity(base / "result.json"),
        tools={"ac_om_runner": runner, "qwen35_dflash_acl_runner": runner},
        binding={"order": ["/shared/customize_scatter"]},
    )
    monkeypatch.setattr(
        run_full,
        "deployment",
        lambda *args: (assets, {"PATH": str(tmp_path), "ASCEND_CUSTOM_OPP_PATH": "/shared"}),
    )
    monkeypatch.setattr(run_full, "winners", lambda *args: ({r: {"name": r} for r in models}, tmp_path))
    monkeypatch.setattr(
        run_full, "archive_inputs", lambda *args: dict(batch={"sha256": "ids"}, prompts=["zh_explain"])
    )
    monkeypatch.setattr(run_full, "pack_layers", lambda d, desc, s, win: {"0": win["name"]})
    monkeypatch.setattr(
        run_full,
        "export",
        lambda d, desc, s, p, mode: dict(air=file(d / "new.air", mode), layers=p, payloads=[]),
    )

    def compile_target(d, role, graph, old, atc, env, scatter):
        assert old["argv"] == ["--model=" + old["source_air"]["path"]]
        return dict(om=file(d / "new.om", role), abi=old["abi"])

    monkeypatch.setattr(run_full, "compile_part", compile_target)
    monkeypatch.setattr(run_full, "audit", lambda *args: {})
    monkeypatch.setattr(run_full, "archived", lambda p, abi: {"location": str(p)})
    monkeypatch.setattr(run_full, "validate_round", lambda *args: None)

    def check(d, runner, model, sample, env, label):
        if label.startswith("first"):
            assert sample["location"].endswith(label.split()[-1])
        elif label.startswith("verify"):
            assert sample["location"].endswith(label + "/candidate")
        else:
            assert sample["location"].endswith(label)
        return {"matched": states_match or label != "verify-3"}

    monkeypatch.setattr(run_full, "replay", check)
    calls = []

    def generate(d, h, updated, exe, env, reference_command):
        assert reference_command == [
            runner["path"],
            "--model",
            updated["path"],
            "--model-sha256",
            updated["sha256"],
        ]
        assert 'graph draft "unchanged" hash' in c.verify(updated).read_text()
        calls.append("generation")
        return {"index": file(d / "batch", "new")}

    monkeypatch.setattr(run_full, "launch", generate)
    monkeypatch.setattr(run_full, "memory", lambda cap, candidate, model_count: {"shared_bytes": 65})

    def compare(d, prompts, previous, current, old_plan, groups, window_plan, labels):
        assert previous == control and old_plan == plan and window_plan != plan
        assert labels == ("gate_up", "conv_window")
        return dict(same_workload=True, token_matches=60, round_matches=60, measurements=60)

    monkeypatch.setattr(run_full, "compare", compare)
    monkeypatch.setattr(run_full, "bind_msprof", lambda *args: {"file": "prof"})

    def profile(d, runner, model, sample, env, cli, workspace, csv, layers, role):
        assert workspace == 65 and csv == role and calls[0] == "generation"
        calls.append(role)
        return {"replay": {"matched": True}}

    monkeypatch.setattr(run_full, "profile", profile)
    args = SimpleNamespace(from_run=base.name, from_sweep=sweep.name, resume=None)
    state = {}
    status = run_full.run(out, args, state)
    assert len(state["checks"]) == 6 and state["formal_control_runs"] == 0
    assert status == ("MEASURED_AND_PROFILED" if states_match else "MEASURED_WITH_DIFFERENCES")
    assert calls == (["generation", "body", "verify"] if states_match else ["generation"])
