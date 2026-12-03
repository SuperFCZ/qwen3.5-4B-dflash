import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "target_prefill128/test"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "target_prefill128"))
from test_wide_prefill import evaluate, fixture
from wide_graph import DQ, FEATURE_PAGES, MM, OP, QUAD, c, node_name, widen
from measure128 import compare, extend_plan, residents
from experiment128 import reference_writes
from pair_kernel import pack_matrix
from pair_reference import matrix_view


@pytest.mark.parametrize("tile", [64, 128])
def test_two_a_tiles_cover_all_rows_and_reuse_each_b_payload(tile):
    k, n = 96, 384
    rng = np.random.default_rng(3103)
    a = rng.integers(-8, 9, (256, k), np.int8)
    x = a.reshape(256, k // 32, 32).transpose(1, 0, 2).copy()
    # Unit of the strided GM -> L1 copies is 32 bytes.
    halves = [x[:, h * 128 : (h + 1) * 128].copy().transpose(1, 0, 2).reshape(128, k) for h in (0, 1)]
    weights = [rng.integers(-8, 9, (k, n), np.int8) for _ in (0, 1)]
    packed = np.concatenate([pack_matrix(w, 128) for w in weights]).reshape(2 * n // 128, k // 32, 128 * 32)
    result = np.zeros((2, 256, n), dtype=np.int32)
    bytes_read = 0
    for index in range(2 * n // tile):
        physical, within = divmod(index, 128 // tile)
        b = packed[physical, :, within * tile * 32 : (within + 1) * tile * 32].copy()
        bytes_read += b.nbytes
        panel = matrix_view(b.ravel(), "nz-nk", k, tile).astype(np.int32)
        projection, column = divmod(index, n // tile)
        for h in (0, 1):
            result[projection, h * 128 : (h + 1) * 128, column * tile : (column + 1) * tile] = (
                halves[h].astype(np.int32) @ panel
            )
    assert bytes_read == 2 * n * k
    assert all(
        np.array_equal(result[j], a.astype(np.int32) @ w.astype(np.int32)) for j, w in enumerate(weights)
    )


@pytest.mark.parametrize(
    "target_width,fallback",
    [
        (256, "none"),
        (256, "build"),
        (256, "state"),
        (512, "none"),
        (512, "build"),
        (512, "state"),
        (512, "screen"),
        (512, "split_unavailable"),
    ],
)
def test_driver_reuses_separate_archived_cohorts_and_keeps_k15(tmp_path, monkeypatch, target_width, fallback):
    spec = importlib.util.spec_from_file_location("quad_bench", Path(__file__).resolve().parents[1] / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def file(path, data=""):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        return c.identity(path)

    def record(path, value):
        return file(path, json.dumps(value))

    previous_width = target_width // 2
    base = tmp_path / f"target-prefill{previous_width}-control"
    gate = tmp_path / "gate"
    out = tmp_path / "output"
    for d in (base, gate, out):
        d.mkdir()
    schema = file(base / "cann-ge.desc")
    file(out / "cann-ge.desc")
    plan = file(base / "plan", "done\n")
    oldexe = file(base / "runner", "previous")
    newexe = file(out / "runner.bin", "quad")
    atc = file(tmp_path / "atc")
    Path(atc["path"]).chmod(0o755)
    script = file(tmp_path / "dynamic/bin/set_env.bash")
    binding = dict(script=script, order=[str(tmp_path / "dynamic")])
    old = dict(om=file(base / "old.om"), abi={})
    gates = mod.Stages(gate, None)
    all20 = gates.run("generation", {}, lambda d: {"index": file(d / "index")})
    gates.run("air-body", {}, lambda d: dict(air=schema, payloads=[]))
    gates.run("panels-verify", {}, lambda d: {str(i): {} for i in range(32)})
    parent = record(
        gate / "result.json", dict(capture=all20["index"], plan=plan, variants={"verify": "pack128-prefetch"})
    )
    if target_width == 512:
        m128 = tmp_path / "m128"
        m128.mkdir()
        receipts = mod.Stages(m128, None)
        receipts.run("atc", {"inputs": [{}, atc, binding, str(tmp_path / "m128panel")]}, lambda d: old)
        parent = record(m128 / "result.json", dict(model=old["om"], baseline=parent))
    archive = mod.Stages(base, None)
    archive.run("atc", {"inputs": [{}, atc, binding, str(tmp_path / "panels")]}, lambda d: old)
    archive.run("blocks", {"inputs": [{}, old["om"], [], oldexe, "code"]}, lambda d: [])
    prompts = [dict(id="s", group="short", tokens=[2]), dict(id="l", group="long", tokens=[2] * target_width)]
    header = "QWEN35_PROMPT_BATCH_V1\n"
    lines = [p["id"] + ' "' + ",".join(map(str, p["tokens"])) + '"\n' for p in prompts]
    history = dict(batch=file(out / "all.txt", header + "".join(lines)), prompts=prompts)
    controls = {}
    for p, line in zip(prompts, lines, strict=True):

        def old_batch(d):
            buf = file(d / "tokens", header + line)
            cmd = [
                oldexe["path"],
                "--model",
                plan["path"],
                "--model-sha256",
                plan["sha256"],
                "--prompt-batch-sha256",
                buf["sha256"],
                "--max-draft-tokens",
                "15",
            ]
            return dict(
                command=record(d / "cmd", cmd), index=file(d / "index"), reports={p["id"]: file(d / "case")}
            )

        raw = archive.run("generation-" + p["group"], {}, old_batch)
        controls[p["group"]] = dict(raw, allocation={"shared_bytes": 42})
    record(
        base / "result.json",
        dict(
            mode=f"M{previous_width}",
            status="MEASURED_AND_PROFILED",
            max_draft_tokens=15,
            same_workload=True,
            round_matches=60,
            token_matches=60,
            measurements=60,
            baseline=parent,
            model=old["om"],
            runner=oldexe,
            captures=controls,
            plan=plan,
            groups={"all": {"candidate": {"total": {"mean_ms": 100}}}},
        ),
    )
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    monkeypatch.setattr(mod, "archive_inputs", lambda *args: history)
    monkeypatch.setattr(
        mod,
        "add_provider",
        lambda *args: ({"PATH": str(tmp_path), "ASCEND_CUSTOM_OPP_PATH": "native"}, binding),
    )

    def package(*args, **kwargs):
        if fallback == "build":
            raise RuntimeError("compiler rejected Quad")
        return dict(root=str(tmp_path / "quad"), binaries=[])

    monkeypatch.setattr(mod, "wide_package", package)
    monkeypatch.setattr(mod, "build_replay_runner", lambda d, *a: file(d / "timed"))
    monkeypatch.setattr(
        mod,
        "export",
        lambda d, desc, source, panels, **kw: dict(air=file(d / "air"), abi={"inputs": [], "outputs": []}),
    )

    def compile_body(d, air, atc, env):
        if fallback == "split_unavailable" and d.name.endswith("-split256"):
            raise RuntimeError("split unavailable")
        return dict(om=file(d / "om", "candidate"), abi=air["abi"])

    monkeypatch.setattr(mod, "compile_body", compile_body)
    monkeypatch.setattr(mod, "audit", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        mod,
        "check_blocks",
        lambda d, *args, **kw: [
            dict(
                capture=file(d / "p0-r256/wide/case/execution.json"),
                matched=fallback != "state" or d.name != "blocks",
                replay_ms=dict(
                    reference_mean=240,
                    candidate_mean=238
                    if d.name == "blocks" and fallback in ("screen", "split_unavailable")
                    else 200,
                ),
            )
        ],
    )

    def build(d, h, cann, env, *, rebuild):
        assert rebuild and c.verify(h["runner"]) == Path(oldexe["path"])
        return {"file": newexe}

    monkeypatch.setattr(mod, "runner", build)

    def launch(d, sub, plan, exe, env, reference_command):
        assert reference_command[0] == oldexe["path"] and exe["file"] == newexe
        assert reference_command[-1] == "15" and all(
            v in reference_command for v in (sub["batch"]["sha256"], plan["path"], plan["sha256"])
        )
        return dict(index=file(d / "index"), reports={})

    monkeypatch.setattr(mod, "launch", launch)
    monkeypatch.setattr(mod, "memory", lambda *a, **kw: {"shared_bytes": 42})

    def compare_data(d, h, ctrl, cand, prior_plan, quad_plan, oldgroups, *, width):
        assert (
            set(ctrl["reports"]) == {"s", "l"}
            and width == target_width
            and prior_plan == plan
            and prior_plan != quad_plan
        )
        assert all(v["residents"] == 6 for v in cand.values())
        return dict(measurements=60, round_matches=60, token_matches=60, same_workload=True)

    monkeypatch.setattr(mod, "compare", compare_data)
    monkeypatch.setattr(mod, "bind_msprof", lambda *a: {"file": atc})
    monkeypatch.setattr(mod, "profile_tasks", lambda *a, panel_op, timed_reference: {"task_ms": {panel_op: 1}})
    state = {}
    assert (
        mod.run(
            out, SimpleNamespace(from_run=base.name, resume=None, split_gate=False, rows=target_width), state
        )
        == "MEASURED_AND_PROFILED"
    )
    assert ("quad_build_error" in state) == (fallback == "build")
    assert ("quad_state_difference" in state) == (fallback == "state")
    exact = fallback in ("none", "split_unavailable")
    assert state["mode"] == (f"M{target_width}" if exact else f"M{target_width}-with-M{previous_width}-GateUp")
    assert ("split_screen_error" in state) == (fallback == "split_unavailable")


@pytest.mark.parametrize("valid", [193, 210, 215, 255, 256])
def test_four_page_projection_matches_two_wide_calls(valid):
    src, abi, layers, panels = fixture()
    m128 = type(src).FromString(src.SerializeToString())
    widen(m128, abi, layers, panels)
    quad, counts = widen(src, abi, layers, panels, pages=4)
    assert counts[MM] == counts[DQ] == 1 and quad["inputs"][0]["shape"] == [1, 256]
    assert [p["name"] for p in quad["outputs"][-3:]] == list(FEATURE_PAGES[1:4])
    x = np.random.default_rng(valid).integers(0, 50, (1, 256))
    x[:, valid:] = 0
    start = 256
    initial = np.array([3.5], "f4")
    left = evaluate(m128, x[:, :128], start, 128, initial)
    right = evaluate(m128, x[:, 128:], start + 128, valid - 128, left[2])
    actual = evaluate(src, x, start, valid, initial)
    expected = [right[0], left[1], right[2], left[3], right[1], right[3]]
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("quad_gate", [True, False])
def test_gate_physical_width_and_same_weight_carrier(quad_gate):
    model, abi, layers, panels = fixture(gate=True)
    _, counts = widen(model, abi, layers, panels, pages=4, wide_gate=quad_gate)
    kind, rows = (QUAD, 256) if quad_gate else (OP, 128)
    assert counts[kind] == (1 if quad_gate else 2)
    ops = {n.name: n for n in model.graph[0].op}
    for n in ops.values():
        if n.type != kind:
            continue
        assert list(n.input_desc[0].shape.dim) == [80, rows, 32]
        assert all(list(d.shape.dim) == [1, rows, 9216] for d in n.output_desc)
        assert ops[node_name(n.input[1])].attr["file_path"].s.decode() == panels["0"]["path"]
        assert list(n.input_desc[1].shape.dim) == [144, 4, 160, 16, 32]


def test_four_page_reference_writes_only_admit_original_or_final_pages(tmp_path):
    def rec(name, updates):
        data = np.zeros((12, 64), np.uint8)
        for i in updates:
            data[i] = i + 1
        p = tmp_path / name
        data.tofile(p)
        return {"path": str(p)}

    key = "t1_value"
    abi = {"inputs": [dict(name=key, shape=[12, 1, 64, 1])]}
    start = {key: rec("initial", [])}
    mid = {key: rec("mid", [4, 5])}
    end = {key: rec("end", [4, 5, 6, 7])}
    for result in ([4], [4, 5], [4, 6, 7], [4, 5, 6, 7]):
        assert not reference_writes(
            abi, 256, start, (mid, mid), (end, end), {key: rec("actual", result)}, half_pages=2
        )
    assert reference_writes(
        abi, 256, start, (mid, mid), (end, end), {key: rec("extra", [4, 5, 8])}, half_pages=2
    ) == [key]


@pytest.mark.parametrize(
    "sizes",
    [
        (63, 64),
        (193, 210, 255, 256, 512),
        (65, 128, 129, 192, 193, 256, 257, 320, 321, 449, 513),
        (449, 466, 471, 511, 512, 978, 1024),
        (448, 449, 512, 513, 576, 577, 640, 641, 768, 769, 961),
    ],
)
def test_mixed_gears_real_scheduler(tmp_path, sizes):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("host fake ACL runner needed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft_w8_e2e/test"))
    from test_prefill_head import make_split_plan

    _, plan, _, parts = make_split_plan(tmp_path, capacity=2048)
    plans = {}
    for width in (128, 256, 512):
        abi = copy.deepcopy(parts["body"]["abi"])
        abi["inputs"][0]["shape"][1] = width
        abi["outputs"].extend(dict(abi["outputs"][1], name=n) for n in FEATURE_PAGES[1 : width // 64])
        lines = [f"FAKE_CHUNK target_prefill{width}"]
        for marker, side in (("I", "inputs"), ("O", "outputs")):
            for p in abi[side]:
                lines.append(" ".join(map(str, [marker, p["name"], p["dtype"], len(p["shape"]), *p["shape"]])))
        om = tmp_path / f"body{width}.om"
        om.write_text("\n".join(lines) + "\n")
        dest = tmp_path / f"plan{width}"
        dest.mkdir()
        plan = plans[width] = extend_plan(dest, plan, dict(om=c.identity(om), abi=abi), width)
    batch = tmp_path / "prompts"
    batch.write_text(
        "QWEN35_PROMPT_BATCH_V1\n"
        + "".join(f'p{n} "' + ",".join(str(j % 40) for j in range(n)) + '"\n' for n in sizes)
    )
    results = []
    for width, plan in plans.items():
        output = tmp_path / f"batch{width}.json"
        args = [
            exe,
            "--model-kind",
            "chunk",
            "--mode",
            "dflash",
            "--model",
            plan["path"],
            "--model-sha256",
            plan["sha256"],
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
            str(output),
        ]
        proc = subprocess.run(args, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        samples = []
        for n, case in zip(sizes, c.read(output)["cases"], strict=True):
            record = c.read(case["report"])
            assert record["protocol"]["max_resident_models"] == residents(
                [dict(tokens=range(i)) for i in sizes], width
            )
            assert record["abi"].get("target_prefill256", False) == (width >= 256)
            assert record["abi"].get("target_prefill512", False) == (width == 512)
            pages = (n + 63) // 64
            octets = pages // 8 if width == 512 else 0
            tail = pages - 8 * octets
            nq = tail // 4 if width >= 256 else 0
            npair = (tail - 4 * nq) // 2
            for m in record["dflash"]["measurements"]:
                t = m["stage_ms"]
                assert len(t.get("target_prefill512", [])) == octets
                assert (
                    len(t.get("target_prefill256", [])) == nq and len(t.get("target_prefill128", [])) == npair
                )
                assert (
                    len(t.get("target_prefill", [])) == pages % 2
                    and len(t.get("draft_context64", [])) == pages - 1
                )
                assert len(t["target_prefill_head"]) == 1
                samples.append((m["generated_token_ids"], m["rounds"], m["stop_reason"]))
        results.append(samples)
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("width", [256, 512])
def test_comparison_matches_previous_cohort_denominators(tmp_path, width):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "draft_w8_e2e/test"))
    from test_workspace import case
    from context_measure import timings
    from run_workspace import request_summary

    prompts = [
        dict(id="s", group="short", tokens=[1] * 32),
        dict(id="l", group="long", tokens=[1] * (width + 1)),
    ]
    previous = width // 2
    old_role = f"target_prefill{previous}"
    new_role = f"target_prefill{width}"
    graphs = 7 if previous == 128 else 8
    old, new = {"sha256": "old"}, {"sha256": "new"}
    saved = {}
    prev = {"reports": {}}
    caps = {}
    all_rows = []
    for p in prompts:
        a = case(p, old, 1)
        a["abi"].update(
            graph_count=graphs, om_count=graphs, split_target_prefill_head=True, target_prefill128=True
        )
        a["abi"][old_role] = True
        a["protocol"]["max_resident_models"] = residents([p], previous)
        for m in a["dflash"]["measurements"]:
            m["stage_ms"].update(
                target_prefill=[70],
                target_prefill_head=[3],
            )
            m["stage_ms"][old_role] = [110, 112] if p["group"] == "long" else []
        b = copy.deepcopy(a)
        b["abi"].update(graph_count=graphs + 1, om_count=graphs + 1)
        b["abi"][new_role] = True
        b["model"] = new
        caps[p["group"]] = dict(reports={}, residents=residents([p], width))
        b["protocol"]["max_resident_models"] = caps[p["group"]]["residents"]
        if p["group"] == "long":
            for m in b["dflash"]["measurements"]:
                m["stage_ms"].update({old_role: [], new_role: [190]})
                m["latency_ms"]["prefill"] -= 32
                m["latency_ms"]["model_total"] -= 32
        for prefix, obj, cap in (("o", a, prev), ("n", b, caps[p["group"]])):
            f = tmp_path / (prefix + p["id"] + ".json")
            c.write(f, obj)
            cap["reports"][p["id"]] = c.identity(f)
        group_rows = [
            dict(r, prompt=p["id"], repetition=i) for i, r in enumerate(timings(a, p, old, context=True))
        ]
        all_rows.extend(group_rows)
        saved[p["group"]] = {"candidate": request_summary(group_rows)}
    saved["all"] = {"candidate": request_summary(all_rows)}
    result = compare(tmp_path, dict(prompts=prompts), prev, caps, old, new, saved, width=width)
    a, b = result["groups"]["long"].values()
    assert result["same_workload"] and result["round_matches"] == result["token_matches"] == 6
    assert (a["paired_pages_ms"]["mean_ms"], b["paired_pages_ms"]["mean_ms"]) == (222, 190)
    expected = {str(m): 0 for m in (64, 128, 256, 512) if m <= width}
    expected.update({"64": 3, str(width): 3})
    assert b["gear_calls"] == expected
