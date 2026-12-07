"""The two optimizations must compose without changing cache bindings or the comparison controls."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import with_target_down as trial


def test_combine_measured_drafts_with_unchanged_down_layout(tmp_path):
    def model(tag):
        path = tmp_path / (tag + " weights.om")
        path.write_text(tag)
        return {"om": trial.c.identity(path)}

    def binding(m):
        return json.dumps(m["om"]["path"]) + " " + m["om"]["sha256"]

    base = {
        role: model(role)
        for role in ("draft", "draft_static64", "target_verify", "target_prefill128", "target_prefill512")
    }
    drafts = {g: model("head16-c" + g) for g in ("16", "64")}
    head = dict(base, draft=drafts["16"], draft_static64=drafts["64"])
    down = dict(base, target_prefill128=model("down128"), target_prefill512=model("down512"))

    def plan(tag, models, weight):
        path = tmp_path / (tag + ".plan")
        lines = [
            "capacity 2048 248320",
            "graph draft " + binding(models["draft"]),
            "static_gear64 " + binding(models["draft_static64"]),
            "end",
        ]
        for role in ("target_prefill128", "target_prefill512", "target_verify"):
            lines += ["graph " + role + " " + binding(models[role]), "I inputs float16 1 32"]
            if role != "target_verify":
                lines.append('W "q" "path with spaces/' + weight + '" 123 456')
            lines.append("end")
        path.write_text("\n".join([*lines, "done", ""]))
        return trial.c.identity(path)

    a, b, d = plan("base", base, "old"), plan("heads", head, "old"), plan("down", down, "new")
    selected = {"target_prefill128", "target_prefill512"}
    joined = trial.combined_plan(tmp_path, a, b, d, drafts, selected)
    expected = plan("expected", dict(down, draft=drafts["16"], draft_static64=drafts["64"]), "new")
    assert trial.c.verify(joined).read_bytes() == trial.c.verify(expected).read_bytes()
    with pytest.raises(ValueError, match="isolate"):
        trial.combined_plan(tmp_path, a, plan("wrong-weights", head, "other"), d, drafts, selected)
    with pytest.raises(ValueError, match="expected the qualified"):
        trial.combined_plan(
            tmp_path,
            a,
            b,
            plan("wrong-verify", dict(down, target_verify=model("v")), "new"),
            drafts,
            selected,
        )
    with pytest.raises(ValueError, match="disagree"):
        trial.combined_plan(tmp_path, a, b, d, {**drafts, "64": drafts["16"]}, selected)


def test_fresh_bracket_controls_and_down_specific_agreement(tmp_path, monkeypatch):
    def record(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        trial.write(path, value)
        return trial.c.identity(path)

    heads, down, out = (tmp_path / s for s in ("heads", "down", "out"))
    out.mkdir()
    history = dict(prompts=[dict(id=str(i)) for i in range(20)])
    control = dict(arm="archive")
    a, b, c, d = (dict(path=s, sha256=s) for s in ("fp", "head", "down", "both"))
    base = record(
        tmp_path / "base" / "result.json",
        dict(
            status="MEASURED_FOUR_SHARED",
            plans=dict(all=a),
            order=[p["id"] for p in history["prompts"]],
            runs=dict(all=control),
            runner="runner",
            baseline=record(tmp_path / "wide/result.json", {}),
        ),
    )
    record(heads / "result.json", dict(status="MEASURED_FULL_DATASETS", plans=dict(fp16=a, top16=b)))
    binary = record(down / "package" / "op", {})
    record(
        down / "result.json",
        dict(
            status="MEASURED_TARGET_DOWN_EXACT",
            original_plan=a,
            candidate=c,
            runner="runner",
            baseline=base,
            package=dict(root=str(Path(binary["path"]).parent), binaries=[binary]),
            gears={
                "128": {"full": {"selected": "packed64x32"}},
                "512": {"full": {"selected": "packed32x64"}},
            },
        ),
    )

    class Saved:
        def __init__(self, *args):
            pass

        def completed(self, key):
            return {"result": history if key == "mixed-inputs" else {"om": key}}

        def controls(self, *args):
            return ({"ASCEND_CUSTOM_OPP_PATH": "stock"},)

    monkeypatch.setattr(trial, "Stages", Saved)
    monkeypatch.setattr(trial, "shared_module", Saved)
    monkeypatch.setattr(trial, "combined_plan", lambda *args: d)
    order = []

    def generate(folder, a, plan):
        assert a["history"] == history and a["env"]["ASCEND_CUSTOM_OPP_PATH"].endswith(":stock")
        order.append((folder.name, plan["path"]))
        return dict(arm=folder.name, ready_hbm=123456)

    def compare(h, ref, pl, cap, oldpl):
        # A different rejected suffix versus FP16 is allowed in the report. A change
        # introduced specifically by Down must also be visible against both Head controls.
        v = dict(
            generation_tok_s=50, total=dict(p95_ms=30), prefill=dict(mean_ms=10), decode=dict(mean_ms=15)
        )
        traces = 59 if cap["arm"] == "combined" else 60
        return dict(
            groups={"all": dict(fp16=v, candidate=v)},
            tokens=60,
            traces=traces,
            reference=ref["arm"],
            reference_plan=oldpl["path"],
        )

    monkeypatch.setattr(trial, "generate", generate)
    monkeypatch.setattr(trial, "summarize_e2e", compare)
    state = {}
    assert trial.run(out, heads, down, state) == "MEASURED_COMBINED_WITH_DIFFERENCES"
    assert order == [
        ("fp16", "fp"),
        ("down", "down"),
        ("top16_before", "head"),
        ("combined", "both"),
        ("top16_after", "head"),
        ("fp16_after", "fp"),
    ]
    assert state["comparisons"]["fp16"]["reference"] == "archive"
    assert state["comparisons"]["combined"]["reference"] == "fp16"
    assert all(
        v["reference"] == key and v["reference_plan"] == "head" and v["traces"] == 59
        for key, v in state["down_at_top16"].items()
    )
