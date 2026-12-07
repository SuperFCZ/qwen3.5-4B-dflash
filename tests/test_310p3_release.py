"""Fast checks for release packaging, external names and the independent device-test oracle."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework/custom_ops/ascend310p3"))
from assets import LOCK
from operators import draft_modules, install_sources
from rebuild import compiled_weights, draft_tiling_env, externalize, reusable_package
from verify import canonical, shared_pool, summarize


def test_joint_project_has_six_complete_units_per_gear(tmp_path):
    for gear in (16, 64):
        project = tmp_path / str(gear)
        for sub in ("op_host", "op_kernel"):
            (project / sub).mkdir(parents=True)
        install_sources(project, str(gear))
        for _, _, _, stem in draft_modules(gear):
            host = (project / "op_host" / (stem + ".cpp")).read_text()
            assert (project / "op_kernel" / (stem + ".cpp")).is_file()
            assert stem + "_scheduler.h" in host and '#include "scheduler_evidence.h"' not in host
        assert len(list((project / "op_kernel").glob("*.cpp"))) == 6
    assert (tmp_path / "16/op_kernel/d_flash_kv_panel.cpp").read_bytes() != (
        tmp_path / "64/op_kernel/d_flash_kv_panel.cpp"
    ).read_bytes()


def test_four_gears_charge_shared_bytes_once(tmp_path):
    plan = tmp_path / "model.plan"
    roles = ["target_prefill", "target_prefill128", "target_prefill256", "target_prefill512"]
    plan.write_text("".join(f'graph {g} model om\nW "table" "file" hash 100\nend\n' for g in roles))
    rows = [
        f"prefill-weights graph={g} names=1 new_bytes={100 if i == 0 else 0} "
        "pool_bytes=100 allocated_bytes=512 unique_payloads=1"
        for i, g in enumerate(roles)
    ]
    assert shared_pool(plan, "\n".join(rows)) == 100
    with pytest.raises(ValueError, match="shared Prefill uploads"):
        shared_pool(plan, "\n".join(rows).replace("new_bytes=0", "new_bytes=100", 1))


def test_draft_tiling_can_append_and_stale_packages_are_rebuilt(tmp_path):
    env = draft_tiling_env(tmp_path)
    assert env["DFLASH_PLATFORM_DIAG_ROUTE"] == "ATC"
    for key in ("DFLASH_PLATFORM_DIAG_PATH", "DFLASH_SCHEDULER_EVIDENCE_PATH"):
        log = Path(env[key])
        assert log.is_file() and not log.is_symlink() and not log.read_bytes()
        with log.open("a") as f:
            f.write("{}\n")
    assert reusable_package(tmp_path / "missing", "16", tmp_path, tmp_path) is None


def test_external_names_share_data_and_keep_distinct_same_basename(tmp_path):
    nodes = []
    for name, data in (("a", b"abc"), ("b", b"xyz"), ("c", b"abc")):
        f = tmp_path / name / "weight"
        f.parent.mkdir()
        f.write_bytes(data)
        nodes.append(SimpleNamespace(type="FileConstant", attr={"file_path": SimpleNamespace(s=bytes(f))}))
    model = SimpleNamespace(graph=[SimpleNamespace(op=nodes)])
    declared = externalize(model, tmp_path, {})
    assert len(declared) == 2
    assert nodes[0].attr["file_path"].s == nodes[2].attr["file_path"].s
    (tmp_path / "compiled.json").write_text(" ".join(declared))
    assert compiled_weights(tmp_path, declared) == declared
    (tmp_path / "weight").mkdir()
    (tmp_path / "weight" / next(iter(declared))).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed external alias"):
        compiled_weights(tmp_path, declared)


def test_frozen_oracle_detects_rejected_proposals_even_with_same_output(tmp_path, monkeypatch):
    idx = tmp_path / "batch.json"
    cases = tmp_path / "batch.json.cases"
    cases.mkdir()
    probe = {"rows": 897, "result": {"sha256": {}}}
    monkeypatch.setitem(LOCK, "prefix_897_sha256", hashlib.sha256(canonical(probe)).hexdigest())
    rows = []
    expected = hashlib.sha256()
    for i in range(20):
        name = ("long_" if i >= 8 else "short_") + str(i)
        f = cases / (name + ".json")
        rows.append(dict(id=name, report=str(f)))
        m = dict(
            generated_token_ids=[3],
            stop_reason="eos",
            rounds=[dict(proposed_token_ids=[5])],
            latency_ms=dict(model_total=30, prefill=10, decode=20),
        )
        f.write_text(
            json.dumps(
                dict(
                    device_id=0,
                    cpu_fallback=False,
                    model={"sha256": "om"},
                    prompt_token_ids=[1],
                    limits=dict(max_new_tokens=128, max_draft_tokens=15),
                    protocol=dict(warmup=1, repetitions=3, round_trace_enabled=True),
                    dflash=dict(measurements=[m] * 3),
                )
            )
        )
        expected.update(canonical([name, [1], [[[3], "eos", m["rounds"]]] * 3]) + b"\n")

    def index(fake):
        idx.write_text(
            json.dumps(
                dict(
                    status="PASS",
                    fake_acl=fake,
                    low_memory=True,
                    models_reused_across_prompts=True,
                    model_sha256="om",
                    prompt_batch_sha256=LOCK["batch_sha256"],
                    prefill_check=probe,
                    cases=rows,
                )
            )
        )

    log = tmp_path / "runner.log"
    log.write_text(
        "cleanup_end released_models=9 allocated_device_bytes=42 freed_device_bytes=42 errors=0\n"
        "device-memory phase=before_models graph=all pool=HBM query_status=0 free_bytes=100\n"
        "device-memory phase=after_load_and_io graph=target_verify pool=HBM query_status=0 free_bytes=10\n"
    )
    index(True)
    with pytest.raises(ValueError, match="hardware protocol"):
        summarize(idx, "test", "om", log)
    index(False)
    assert summarize(idx, "test", "om", log)[1]["outputs_sha256"] == expected.hexdigest()
    f = Path(rows[-1]["report"])
    r = json.loads(f.read_text())
    r["dflash"]["measurements"][0]["rounds"][0]["proposed_token_ids"] = [6]
    f.write_text(json.dumps(r))
    assert summarize(idx, "test", "om", log)[1]["outputs_sha256"] != expected.hexdigest()
