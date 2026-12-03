"""Verify the receiver ancestry and archived-vs-mixed comparison used on the board."""

from types import SimpleNamespace
import copy

import pytest

from test_four_gears import c, report
import four_gears as driver
from test_workspace import case


def write(path, obj):
    c.write(path, obj)
    return c.identity(path)


def test_four_receiver_uses_hash_bound_dual_and_original_air(tmp_path):
    out = tmp_path / "out"
    out.mkdir()

    def receipt(folder, name, value, inputs=()):
        stage = driver.Stages(folder, folder if (folder / "stages.json").exists() else None)
        stage.refs.update(stage.previous)
        return stage.run(name, dict(inputs=list(inputs)), lambda _: value)

    roots = {}
    last = {}
    n128 = {str(i): i for i in range(32)}
    stock = {}
    archive = {}
    atc = {"sha256": "atc"}
    for label in ("conv", "64", "128", "256", "512"):
        folder = tmp_path / label
        folder.mkdir()
        roots[label] = folder
        rec = dict(baseline=last)
        if label == "conv":
            raw = receipt(folder, "air-body", dict(air={"sha256": "conv"}, abi={}, payloads=[]))
        elif label == "64":
            rec["models"] = {"body": receipt(folder, "atc-body", dict(om={"sha256": "64"}, abi={}))["om"]}
            rec["variants"] = {"body": "pack256"}
            receipt(folder, "air-body", {"air": "64"}, [raw["air"]])
            receipt(folder, "panels-verify", n128)
        elif label == "128":
            rec.update(mode="M128", blocks=receipt(folder, "blocks", [{"matched": True}]))
            rec["model"] = receipt(
                folder,
                "atc",
                dict(om={"sha256": label}, abi={}),
                [{"air": "128"}, atc, {}, str(folder / "panel")],
            )["om"]
            receipt(folder, "air", {"air": "128"}, [None, None, n128])
        elif label == "512":
            for group in ("short", "long"):
                archive[group] = receipt(
                    folder, "generation-" + group, dict(index=group, reports={}, command=[])
                )
            (folder / "cann-ge.desc").touch()
            rec.update(plan={"sha256": "plan"}, captures=archive)
        if label in ("256", "512"):
            stock[label] = dict(om={"sha256": label}, abi={})
        last = write(folder / "result.json", rec)
    pair = tmp_path / "dual"
    pair.mkdir()
    external = {}
    for g in ("256", "512"):
        external[g] = receipt(pair, "external-M" + g, dict(om={"sha256": "ext" + g}, abi={}, weights=[]))["om"]
    receipt(pair, "bridge", "bridge")
    write(
        pair / "result.json",
        dict(
            selected="external",
            status="MEASURED_SHARED",
            plan=rec["plan"],
            baseline=last,
            attempts={"external": {"models": external}},
        ),
    )
    a = driver.receiver(out, pair, lambda out, base: (c.read(base / "result.json"), stock, {}, None, atc, {}))
    assert set(a["stock"]) == set(report.ROLES) and set(a["new"]) == {"256", "512"}
    assert a["raw"] == raw and a["n128"] == n128 and a["panel"] == roots["128"] / "panel"


@pytest.mark.parametrize("drift", ["none", "token", "trace", "state"])
def test_report_validates_all_60_and_separates_prefix_probe(tmp_path, drift):
    prompts = [
        dict(id="case" + str(i), group=g, tokens=[1] * (32 if g == "short" else 978))
        for i, g in enumerate(["short", "long", "short", "long", "long"] * 4)
    ]
    history = dict(prompts=prompts, reports={})
    specs = {k: {"sha256": k} for k in ("archive", "all", "used")}
    runs = {}
    for k, n in (("archive", 6), ("all", 9), ("used", 7)):
        files = {}
        proof = dict(
            prompt="case1",
            rows=897,
            result=dict(anchor=10, gears=[512, 256, 128, 64] if n == 9 else [512] + [64] * 7),
        )
        states = {
            f"t{i}_{kind}.current": "0" * 64
            for i in range(32)
            for kind in (("key", "value") if i % 4 == 3 else ("recurrent", "conv"))
        }
        states.update({f"d{i}_{kind}.current": "0" * 64 for i in range(5) for kind in ("key", "value")})
        states.update(features="0" * 64, prefill_head_input="0" * 64)
        if k == "all" and drift == "state":
            states["features"] = "1" * 64
        proof["result"]["sha256"] = states
        for p in prompts:
            obj = case(p, specs[k], 1)
            obj["abi"].update(
                om_count=9,
                graph_count=9,
                split_target_prefill_head=True,
                target_prefill128=True,
                target_prefill256=True,
                target_prefill512=True,
            )
            obj["protocol"]["max_resident_models"] = n
            for m in obj["dflash"]["measurements"]:
                extra = m["stage_ms"]
                extra.update(
                    target_prefill_head=[3],
                    target_prefill=[] if p["group"] == "long" else [44],
                    target_prefill512=[229, 232] if p["group"] == "long" else [],
                )
            if k == "all" and p["id"] == "case1":
                m = obj["dflash"]["measurements"][0]
                if drift == "token":
                    m["generated_token_ids"][1] += 1
                if drift == "trace":
                    m["rounds"][1]["proposed_token_ids"][0] += 1
            files[p["id"]] = write(tmp_path / (k + p["id"] + ".json"), obj)
        if k == "archive":
            history["reports"] = files
            summaries = report.summarize_capture(history, files, specs[k], n)
        else:
            index = write(tmp_path / (k + ".json"), dict(prefill_check=proof))
            runs[k] = dict(index=index, reports=files, memory={"resident": n})
    baseline = dict(plan=specs["archive"], groups={g: {"candidate": s} for g, s in summaries.items()})
    result = report.compare(tmp_path, history, baseline, runs, specs)
    assert result["matches"]["archive/all"] == dict(
        tokens=60 - int(drift == "token"), traces=60 - int(drift == "trace")
    )
    assert result["matches"]["used/all"] == result["matches"]["archive/all"]
    assert result["prefix_matched"] == (drift != "state")
    assert result["groups"]["all"]["all"]["gear_calls"] == {"64": 24, "128": 0, "256": 0, "512": 72}


def test_resume_after_compilation_reuses_both_large_models_and_runs_two_real_batches(tmp_path, monkeypatch):
    """Drive the normal entry point with mocked board processes and immutable stage receipts."""
    root = tmp_path / "prefill-weights-test"
    root.mkdir()
    out = tmp_path / "new"
    out.mkdir()
    prior = tmp_path / "prefill-four-prev"
    prior.mkdir()
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    sha = write(tmp_path / "record", "stable")
    receipt = write(
        root / "result.json", dict(baseline=sha, attempts={"external": {"common_bytes": sha["bytes"]}})
    )
    cases = {"64": dict(air=sha, abi={}, payloads=[]), "128": dict(air=sha, abi={}, payloads=[])}
    new = {g: dict(om=sha, abi={}, weights=[dict(sha, name="w")]) for g in report.ROLES}
    cmd = write(
        tmp_path / "cmd",
        [
            sha["path"],
            "--model",
            sha["path"],
            "--model-sha256",
            sha["sha256"],
            "--max-draft-tokens",
            "15",
            "--prompt-batch-sha256",
            "old",
        ],
    )
    archived = dict(captures={g: dict(index=sha, command=cmd) for g in ("short", "long")}, plan=sha, runner=sha)
    a = dict(
        baseline=archived,
        stock=new,
        new={g: new[g] for g in ("256", "512")},
        env={},
        raw=cases["64"],
        desc=sha,
        n128={},
        source128=cases["128"],
        panel=tmp_path,
        atc=sha,
        bridge=sha,
        blocks=[],
    )
    monkeypatch.setattr(driver, "receiver", lambda *x: copy.deepcopy(a))
    monkeypatch.setattr(driver, "export_gate", lambda *x: cases["64"])
    monkeypatch.setattr(driver, "audit", lambda *x, **kw: None)
    compiles = []

    def compile_(folder, desc, src, method, tool, env):
        compiles.append(folder.name)
        return new[folder.name[-2:] if folder.name.endswith("64") else "128"]

    monkeypatch.setattr(driver, "compile_graph", compile_)
    monkeypatch.setattr(driver, "check_small", lambda *x: {})
    monkeypatch.setattr(driver, "plans", lambda *x: dict(all=sha, used=sha))
    prompts = [dict(id="s", tokens=[0] * 32), dict(id="l", tokens=[0] * 978)]
    monkeypatch.setattr(driver, "mixed_batch", lambda *x: dict(prompts=prompts, batch=sha))
    monkeypatch.setattr(driver, "runner", lambda *x, **kw: {"file": sha})
    fail = [True]
    launches = []

    def launch(folder, *x, **kw):
        launches.append(folder.name)
        assert kw["check_prefill_prefix"] == 897
        if fail[0]:
            raise RuntimeError("first run interrupted")
        return dict(index=sha, command=cmd, reports={})

    monkeypatch.setattr(driver, "launch", launch)

    def sample(capture, gears, *args):
        assert gears in ({64, 512}, {64, 128, 256, 512})
        return dict.fromkeys(
            (
                "prefill_load_sum",
                "load_delta",
                "last_prompt_delta",
                "sampled_run_delta",
                "ready_free",
                "weights",
            ),
            0,
        ) | dict(pool="HBM", prefill_incremental_bytes={}, prefill_model_bytes={})

    monkeypatch.setattr(driver, "memory_report", sample)
    monkeypatch.setattr(
        driver,
        "compare",
        lambda *x: dict(matches={"archive/all": dict(tokens=60, traces=60)}, prefix_matched=True),
    )
    args = SimpleNamespace(from_run=root.name, resume=None)
    with pytest.raises(RuntimeError, match="interrupted"):
        driver.run_four(prior, args, {}, None, None)
    args.resume = prior.name
    fail[0] = False
    state = {}
    assert driver.run_four(out, args, state, None, None) == "MEASURED_FOUR_SHARED"
    assert compiles == ["external-M64", "external-M128"] and launches == [
        "generation-all",
        "generation-all",
        "generation-used",
    ]
    assert state["shared_pair"] == receipt
