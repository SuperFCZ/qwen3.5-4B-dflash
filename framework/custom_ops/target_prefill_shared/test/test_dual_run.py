"""Exercise the hardware command's archive selection, load order and fallback decisions."""

import os
from types import SimpleNamespace
import pytest
from test_shared_weights import c, driver, record


def test_bound_receiver_chain(tmp_path, monkeypatch):
    mod = driver()
    out = tmp_path / "out"
    out.mkdir()
    atc = record(tmp_path / "atc", b"tool")
    (tmp_path / "atc").chmod(0o755)
    script = tmp_path / "dynamic/bin"
    script.mkdir(parents=True)
    binding = dict(script=record(script / "set.sh", b""), order=[str(script.parent)])
    roots = {}
    base = {}
    for gear in ("128", "256", "512"):
        folder = tmp_path / ("target-prefill" + gear + "-run")
        folder.mkdir()
        stage = mod.Stages(folder, None)
        graph = dict(air=record(folder / "g.air", gear.encode()), abi={})
        model = dict(om=record(folder / "g.om", gear.encode()), abi={})
        roots[gear] = str(folder / "panel")
        stage.run("atc", dict(inputs=[graph, atc, binding, roots[gear]]), lambda d: model)
        blocks = stage.run("blocks", dict(inputs=[]), lambda d: [{"matched": True}] * 3)
        c.write(
            folder / "result.json",
            dict(
                mode="M" + gear,
                same_workload=True,
                token_matches=60,
                round_matches=60,
                model=model["om"],
                blocks=blocks,
                status="MEASURED_AND_PROFILED",
                baseline=base,
            ),
        )
        base = c.identity(folder / "result.json")
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    monkeypatch.setattr(
        mod, "receiver_env", lambda *a: dict(PATH=str(tmp_path), ASCEND_CUSTOM_OPP_PATH="native")
    )
    monkeypatch.setattr(mod, "add_provider", lambda env, path: (env, binding))
    _, stock, _, panels, _, env = mod.controls(tmp_path / "out", folder)
    assert set(stock) == {"256", "512"} and panels["512"] == roots["512"]
    assert env["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == [roots[g] for g in ("512", "256", "128")] + [
        "native"
    ]


def test_archive_reuses_tail_left_and_keeps_historical_samples(tmp_path, monkeypatch):
    mod = driver()
    blocks = []
    for start, length in ((0, 512), (512, 449), (512, 471)):
        times = {}
        root = tmp_path / f"p{start}-r{length}"
        for name in ("left", "right", "wide"):
            if name == "left" and length == 471:
                continue
            dest = root / name / "case"
            dest.mkdir(parents=True)
            times[name] = list(range(100, 110))
            c.write(dest / "execution.json", dict(timing=dict(execute_sync=dict(samples_ms=times[name]))))
        blocks.append(
            dict(
                start=start,
                valid=length,
                capture=c.identity(root / "wide/case/execution.json"),
                replay_ms=dict(samples=times) if not start else {},
            )
        )

    def sample(folder, abi, timed):
        assert timed == (folder.parent.name == "p0-r512")
        return dict(
            inputs={},
            golden=dict.fromkeys(range(73 if folder.name == "wide" else 69), {}),
            mutations={x["name"]: {} for x in abi["inputs"]},
        )

    monkeypatch.setattr(mod, "archived", sample)
    stock = {g: dict(abi=dict(inputs=[dict(name=f"t{i}_key") for i in range(16)])) for g in mod.GEARS}
    z = mod.samples(blocks, stock)
    assert z["pairs"][-2] == ["p512r449-left", "p512r471-wide"] and len(z["cases"]) == 8
    assert z["archived"]["256"] == dict(n=20, p50=104.5, p95=109)


@pytest.mark.parametrize("scenario", ["external", "empty-exports", "hidden-copy"])
def test_driver_validates_marginal_and_total_residency(tmp_path, monkeypatch, scenario):
    mod = driver()
    base = tmp_path / "target-prefill512-test"
    base.mkdir()
    out = tmp_path / "output"
    out.mkdir()
    c.write(base / "result.json", {})
    file = record(base / "cann-ge.desc", b"x" * 1024)
    small = tmp_path / "old"
    cap = {"long": dict(allocation=dict(shared_bytes=128))}
    c.write(small, dict(captures=cap))
    old = dict(plan={}, baseline=c.identity(small), blocks=[], captures=cap)
    models = {g: dict(om=file, abi={}) for g in mod.GEARS}
    sources = {g: dict(air=file, abi={}, payloads=[file]) for g in mod.GEARS}
    cases = {
        k: dict(gear=g, timed=True, inputs={}, mutations={}, golden={})
        for k, g in (("l", "256"), ("r", "256"), ("w", "512"))
    }
    archive = dict(
        cases=cases, pairs=[["l", "w"], ["r", "w"]], archived={g: mod.stats([1, 2]) for g in mod.GEARS}
    )
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    monkeypatch.setattr(
        mod, "controls", lambda *a: (old, models, sources, dict.fromkeys(mod.GEARS, str(tmp_path)), file, {})
    )
    monkeypatch.setattr(mod, "samples", lambda *a: archive)
    monkeypatch.setattr(mod, "build_bridge", lambda *a: file)
    monkeypatch.setattr(mod, "audit", lambda *a, **kw: None)

    def build(d, desc, src, method, atc, env):
        weights = [] if method == "external" and scenario == "empty-exports" else [dict(file, name="w")]
        return dict(om=file, abi={}, weights=weights)

    monkeypatch.setattr(mod, "compile_graph", build)
    runs = []

    def launch(args, env, d, name):
        s = c.read(d / "spec.json")
        a, b = s["order"]
        typ = s["method"]
        runs.append((typ, a))
        held = typ == "stock"
        extra = typ == "external" and scenario == "hidden-copy"
        used = 0
        snap = {}

        def save(k, n):
            nonlocal used
            used += n
            snap[k] = {p: dict(status=0, total=1 << 30, free=(1 << 30) - used) for p in ("HBM", "DDR")}

        save("initial", 0)
        save("workspace", 128)
        for i, g in enumerate((a, b)):
            save("weights" + g, 1024 if i == 0 and not held else 0)
            save("loaded" + g, 10 + 1024 * (held or (i == 0 and extra)))
            save("io" + g, 32)
            save("ready" + g, 0)
        save("after_alternation", 0)
        save("after_first_unload", -32)
        save("after_release", -used)
        c.write(
            d / "raw.json",
            dict(
                memory=snap,
                measured={"l": [2] * 20, "r": [4] * 20, "w": [5] * 40},
                checks=dict.fromkeys(cases, 20),
                survivors=[k for k, v in cases.items() if v["gear"] == b],
                uploads={a: 0 if held else 1024, b: 0},
                query={},
                workspace=128,
                verified_pool_bytes=0 if held else 1024,
            ),
        )

    monkeypatch.setattr(mod, "run_log", launch)
    state = {}
    assert mod.run(out, SimpleNamespace(from_run=base.name, resume=None), state) == "MEASURED_SHARED"
    assert state["selected"] == ("external" if scenario == "external" else "inputs")
    assert set(state["attempts"][state["selected"]]["savings_bytes"].values()) == {1024}
    assert runs.count(("stock", "256")) == runs.count(("stock", "512")) == 1
    assert len(set(runs)) == len(runs)
