"""Exercise mixed-width selection, native fallback and bracketed FP16 controls through the entry point."""

from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_down as run  # noqa: E402
from down_graph import c  # noqa: E402


def test_driver_times_current_fp16_control_and_all_selected_widths(tmp_path, monkeypatch):
    root = tmp_path / "prefill-four-control"
    root.mkdir()
    out = tmp_path / "down"
    out.mkdir()

    def rec(file, data):
        c.write(file, data)
        return c.identity(file)

    f = rec(root / "result.json", {})
    control_plan = rec(root / "control.json", {})
    candidate_plan = rec(root / "candidate.json", {})
    old = {m: dict(om=f, abi={}, dump=f, weights=[]) for m in (16, 64, 128, 256, 512)}
    a = dict(
        plan=control_plan,
        runner=f,
        workspace=4,
        models=old,
        control=dict(command=f, index=f),
        bridge=f,
        history=dict(batch=f),
        providers={m: "prov" for m in old},
        env=dict(ASCEND_CUSTOM_OPP_PATH="base"),
        cases={m: {"r": {}} for m in old},
        timed={m: "r" for m in old},
    )
    monkeypatch.setattr(run, "receiver", lambda *_: a)
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    monkeypatch.setattr(run, "wide_package", lambda *x, **kw: dict(root="pkg", binaries=[f]))
    tested = []

    def screen(out, a, m, pkg, stage, problems):
        tested.append(m)
        return dict(rank=["gm128"] if m != 16 else [])

    def qualify(a, m, micro, pkg, stage, problems):
        if not micro["rank"]:
            return old[m], dict(selected="native")
        return dict(old[m], om=candidate_plan), dict(selected="gm128", names={"proj": "TargetDownProjection"})

    monkeypatch.setattr(run, "screen", screen)
    monkeypatch.setattr(run, "qualify", qualify)
    monkeypatch.setattr(run, "identities", lambda *_: ({}, dict(union_bytes=320)))
    monkeypatch.setattr(
        run, "write_plan", lambda *x: dict(plan=candidate_plan, inventory=dict(union_bytes=320))
    )
    monkeypatch.setattr(run, "prompts", lambda *x: dict(batch=f))
    order = []

    def generate(d, a, hist, plan, models, env):
        order.append((d.name, plan))
        assert models[16] == old[16]
        return dict(index=f, prefix_matched=True, load_mib=15000)

    monkeypatch.setattr(run, "generate", generate)
    agg = dict(
        generation_tok_s=60,
        total=dict(mean_ms=1, p95_ms=2),
        prefill=dict(mean_ms=1),
        decode=dict(mean_ms=1),
        token_matches=60,
        trace_matches=60,
        requests=60,
    )
    groups = {
        k: {m: agg for m in ("before", "down", "after")}
        for k in ("all20", "short", "long", "probe128", "probe256")
    }
    monkeypatch.setattr(run, "compare", lambda *x: dict(groups=groups, exact=True, original_fp16_prompts=20))
    monkeypatch.setattr(run, "bind_msprof", lambda *x: dict(file=f))
    monkeypatch.setattr(run, "inventory", lambda *x: {})
    monkeypatch.setattr(run, "projection_names", lambda *x: {"mm": "native"})
    monkeypatch.setattr(run, "profile", lambda *x: dict(task_ms=1))
    s = {}
    assert run.run(out, SimpleNamespace(from_run=root.name, resume=None), s) == "MEASURED_TARGET_DOWN_EXACT"
    assert order == [
        ("generation-before", control_plan),
        ("generation-down", candidate_plan),
        ("generation-after", control_plan),
    ]
    assert tested == [512, 256, 128, 64, 16] and set(s["profiles"]) == {"64", "128", "256", "512"}
