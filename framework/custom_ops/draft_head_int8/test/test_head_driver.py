"""Drive resume, numerical-only fallback and fresh FP16 comparison through the experiment entry."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_head_int8 import c
import experiment_head as driver
import receiver
from experiment import Stages


def record(p, data):
    p.write_bytes(data)
    return c.identity(p)


def json_record(p, v):
    c.write(p, v)
    return c.identity(p)


def receipt(folder, name, value):
    stages = Stages(folder, folder if (folder / "stages.json").exists() else None)
    stages.refs.update(stages.previous)
    return stages.run(name, {}, lambda _: value)


def test_archive_follows_both_original_draft_packages_and_exact_four_gear_plan(tmp_path, monkeypatch):
    files = {}
    drafts = tmp_path / "w8-e2e-real"
    drafts.mkdir()
    for g in ("16", "64"):
        sub = drafts / ("atc-c" + g)
        sub.mkdir()
        abi = dict(inputs=[dict(shape=[1, int(g), 28160])])
        om = record(sub / "draft.om", g.encode())
        files[g] = om
        air = record(drafts / ("draft" + g + ".air"), b"air")
        receipt(drafts, "air-c" + g, dict(air=air, abi=abi))
        receipt(drafts, "audit-c" + g, dict(air=air, om=om, inventory={str(i): {} for i in range(26)}))
        pkg = tmp_path / ("pkg" + g)
        (pkg / "vendors/customize").mkdir(parents=True)
        receipt(drafts, "opp-c" + g, dict(opp=dict(install=str(pkg))))
    target = tmp_path / "gate"
    (target / "compiled-verify").mkdir(parents=True)
    om = record(target / "compiled-verify/target.om", b"verify")
    receipt(target, "atc-verify", dict(om=om, dump="dump"))
    receipt(target, "air-verify", dict(air="air"))
    rows = [
        f'graph draft "{files["16"]["path"]}" {files["16"]["sha256"]}',
        f'static_gear64 "{files["64"]["path"]}" {files["64"]["sha256"]}',
        f'graph target_verify "{om["path"]}" {om["sha256"]}',
    ]
    plan = record(tmp_path / "plan", "\n".join(rows).encode())
    root = tmp_path / "four"
    root.mkdir()
    wide = tmp_path / "wide"
    wide.mkdir()
    pair = tmp_path / "pair"
    pair.mkdir()
    snap = tmp_path / "snap"
    snap.mkdir()
    for d in (wide, pair):
        json_record(d / "result.json", {})
    receipt(wide, "timed-replay-runner", "raw")
    receipt(pair, "bridge", "bridge")
    (wide / "cann-ge.desc").touch()
    batch = record(tmp_path / "batch", b"batch")
    index = json_record(
        tmp_path / "index",
        dict(fake_acl=False, model_sha256=plan["sha256"], prompt_batch_sha256=batch["sha256"]),
    )
    cap = receipt(root, "generation-all", dict(reports={"p": "r"}, index=index))
    receipt(root, "mixed-inputs", dict(prompts=[dict(id="p")], batch=batch))
    json_record(
        root / "result.json",
        dict(
            status="MEASURED_FOUR_SHARED",
            prefix_matched=True,
            plans={"all": plan},
            order=["p"],
            runs={"all": cap},
            matches={"archive/all": dict(tokens=60, traces=60)},
            baseline=c.identity(wide / "result.json"),
            shared_pair=c.identity(pair / "result.json"),
        ),
    )
    # The production receiver also stores its observed workspace in the per-run summary.
    v = c.read(root / "result.json")
    v["runs"]["all"]["memory"] = {"workspace": 5}
    c.write(root / "result.json", v)
    json_record(snap / "result.json", {"plan": plan})
    receipt(snap, "paired", {})
    monkeypatch.setattr(receiver, "real_inputs", lambda *a: ({"files": {}}, {}))
    monkeypatch.setattr(
        receiver, "shared_module", lambda: SimpleNamespace(controls=lambda *a: (0, 0, 0, 0, "atc", {}))
    )
    result = receiver.source(tmp_path, root, snap)
    assert result["bridge"] == "bridge" and result["raw_runner"] == "raw" and result["workspace"] == 5
    assert result["originals"]["64"]["om"] == files["64"] and result["history"]["reports"] == {"p": "r"}


@pytest.mark.parametrize("fail_a16", [False, True])
@pytest.mark.parametrize("unmapped", [False, True])
def test_command_measures_valid_physical_heads_and_excludes_dense_oracle(
    tmp_path, monkeypatch, fail_a16, unmapped
):
    base = tmp_path / "prefill-four-test"
    snap = tmp_path / "draft-call-gap-test"
    out = tmp_path / "out"
    for d in (base, snap, out):
        d.mkdir()
    f = json_record(base / "result.json", {})
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    exe = record(tmp_path / "exe", b"exe")
    cmd = json_record(
        tmp_path / "command",
        [exe["path"], "--model", f["path"], "--model-sha256", f["sha256"], "--check-prefill-prefix", "897"],
    )
    hist = {"prompts": [{"id": "p", "tokens": [1]}], "batch": f}
    draft = {g: dict(graph=dict(air=f), audit=dict(om=f), provider="opp", golden={}) for g in ("16", "64")}
    capture = dict(command=cmd, index=f, reports={})
    a = dict(
        drafts=draft,
        baseline=dict(runner=exe, order=["p"]),
        plan=f,
        target=f,
        atc=f,
        originals={},
        history=hist,
        raw_runner=exe,
        env={},
        control=capture,
        bridge=exe,
        workspace=2048,
    )
    monkeypatch.setattr(driver, "source", lambda *x: a)
    monkeypatch.setattr(driver, "shared_module", lambda: SimpleNamespace(run_log="unused"))
    monkeypatch.setattr(driver, "fp_source", lambda *x: (f, "mm"))

    def quant(d, *x):
        return dict(
            files={k: f for k in ("nk", "nz", "scale", "ratio", "scalar")},
            shape=[128, 96],
            source=f,
            relative_weight_rmse=0.01,
        )

    monkeypatch.setattr(driver, "quantize", quant)
    monkeypatch.setattr(driver, "runner", lambda *x, **kw: dict(file=exe))
    monkeypatch.setattr(driver, "full", lambda *x: dict(om=f, abi={}))
    bits = record(tmp_path / "ids.bin", np.zeros(15, "<i8").tobytes())
    ck = {g: dict(ids=bits, active=15, hidden=f) for g in draft}
    monkeypatch.setattr(driver, "real_check", lambda *x: ck)
    monkeypatch.setattr(driver, "capture", lambda *x, **kw: ({"ids": bits}, {}))
    monkeypatch.setattr(driver, "new_plan", lambda *x: f)
    calls = json_record(tmp_path / "calls", [dict(prompt="p", accepted=1)])
    monkeypatch.setattr(driver, "capture_corpus", lambda *x: dict(hidden=f, calls=calls))

    def mapping(*args):
        if unmapped:
            raise ValueError("unsupported panel layout")
        return dict(file=f, widths=[128], witness=f)

    monkeypatch.setattr(driver, "calibrate", mapping)
    monkeypatch.setattr(driver, "bank_weights", lambda *a: dict(banks=[], half=9216, tile=128))

    def head(d, a, mode, *args):
        if fail_a16 and mode.startswith("w8a16"):
            raise ValueError("unavailable kernel")
        return dict(om=f, abi={})

    monkeypatch.setattr(driver, "head_only", head)
    monkeypatch.setattr(
        driver, "audit_head", lambda *x: dict(stats=dict(real_relative_rms_max=0.001), ids=bits, margins=f)
    )
    monkeypatch.setattr(driver, "split_files", lambda *x: [])
    monkeypatch.setattr(driver, "dense_control", lambda *x: f)

    def timing(d, a, params, models, *args):
        _, modes = models
        tt = {k: dict(p50=v, p95=v + 0.2) for k, v in (("fp16", 6.0), (modes, 4.0))}
        match = dict(
            matched=1,
            active=1,
            rate=1.0,
            whole_proposals=1,
            rounds=1,
            first_change_inside_accepted_prefix=0,
            by_position_total_matched=[],
            fp16_margin_bins_total_matched=[],
        )
        return dict(times=tt, rankings=dict(modes={modes: match}, standalone_fp16_vs_captured_different=0))

    monkeypatch.setattr(driver, "timed", timing)
    paths = []

    def launch(d, *x, **kw):
        assert kw["check_prefill_prefix"] == 897
        paths.append(d.name)
        return capture

    monkeypatch.setattr(driver, "launch", launch)
    monkeypatch.setattr(driver, "memory", lambda *x, **kw: {})
    monkeypatch.setattr(driver, "check_probe", lambda *x: {})
    monkeypatch.setattr(driver, "summarize_e2e", lambda *x: dict(groups={}, tokens=60, traces=59, agreement={}))
    monkeypatch.setattr(driver, "summary", lambda *x: None)
    monkeypatch.setattr(driver, "bind_msprof", lambda *x: dict(file=f))
    monkeypatch.setattr(driver, "profile", lambda *x: {})
    state = {}
    assert (
        driver.run(out, SimpleNamespace(from_run=base.name, snapshot_run=snap.name, resume=None), state)
        == "MEASURED_DRAFT_HEAD"
    )
    expected = ["w8a8-bank" if unmapped else "w8a8-native"] + ([] if fail_a16 else ["w8a16-split"])
    assert state["selected_for_generation"] == expected and set(state["full"]) == set(expected)
    assert paths == ["generation-fp16", *("generation-" + x for x in expected)]
