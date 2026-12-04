"""Exercise full-file coverage, strict trajectory comparison and long-job resume on the host."""

# ruff: noqa: E402 -- match the receiver entry point's sibling module imports.
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset_experiment as driver
import dataset_measure as measure
import dataset_inputs as inputs
from dataset_inputs import BUDGET, DATASETS, EOS, write
from head_graph import c


def test_gate_process_can_import_full_data_driver_without_model_libraries():
    script = (
        "import sys;sys.modules['torch']=None;sys.modules['transformers']=None;"
        "sys.path.insert(0,sys.argv[1]);import dataset_experiment"
    )
    subprocess.run([sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[1])], check=True)


def corpus(counts):
    meta = [
        dict(name=name, id=Path(name).stem, selected_samples=n, total_samples=n) for name, n in counts.items()
    ]
    return dict(
        datasets=meta,
        prompts=[
            dict(id=f"{f['id']}_{i:06d}", dataset=f["name"], line=i, tokens=[73])
            for f in meta
            for i in range(1, f["total_samples"] + 1)
        ],
        chat=True,
        enable_thinking=True,
        max_input=1,
    )


def test_complete_input_coverage_no_truncation_or_sampling():
    data = corpus(DATASETS)
    measure.check_inputs(data, 2048)
    batches = list(measure.batches(data["prompts"], 256))
    assert sum(map(lambda v: len(v[1]), batches)) == 2563
    assert len(batches) == 12 and [p for _, batch in batches for p in batch] == data["prompts"]
    data["prompts"][0]["tokens"] = [1] * 1537
    with pytest.raises(ValueError, match="exceeds capacity"):
        measure.check_inputs(data, 2048)
    data["prompts"].pop(0)
    with pytest.raises(ValueError, match="invalid question ID"):
        measure.check_inputs(data, 2048)


def test_local_tokenizer_frozen_against_existing_prompt_ids(tmp_path, monkeypatch):
    from tools import benchmark_prompts

    name = "gsm8k.jsonl"
    monkeypatch.setattr(inputs, "DATASETS", {name: 2})
    monkeypatch.setattr(benchmark_prompts, "load_prompts", lambda _: [dict(id="a", prompt="anchor")])
    (tmp_path / name).write_text('{"question":"one"}\n\n{"question":"two!"}\n')
    fp = tmp_path / "control.json"
    write(fp, dict(prompt_token_ids=[6, 29]))

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=True, add_generation_prompt=True, enable_thinking=True)
            return [len(messages[0]["content"]), 29]

    frozen = inputs.freeze(tmp_path, Tokenizer(), tmp_path, {"a": c.identity(fp)})
    assert [p["tokens"] for p in frozen["prompts"]] == [[3, 29], [4, 29]]
    assert [p["line"] for p in frozen["prompts"]] == [1, 3]
    assert frozen["datasets"][0]["sha256"] == c.sha(tmp_path / name)


def report(tokens, proposal=71, ms=20):
    rounds = []
    for i, t in enumerate(tokens):
        rounds.append(
            dict(
                committed_prefix_length=1 + i,
                stage="target_verify" if i else "target_prefill",
                proposed_token_ids=[proposal] if i else [],
                target_token_ids=[t, 99] if i else [t],
                accepted_draft_token_ids=[],
                emitted_token_ids=[t],
                fallback_token_id=t,
            )
        )
    n = len(rounds) - 1
    return dict(
        status="PASS",
        cpu_fallback=False,
        device_id=0,
        model=dict(sha256="plan"),
        abi={"id": "test"},
        protocol=dict(
            warmup=0,
            repetitions=1,
            round_trace_enabled=True,
            dflash_speculation_policy="always_on",
            model_load_excluded_from_latency=True,
        ),
        prompt_token_ids=[73],
        eos_token_ids=[EOS],
        limits=dict(max_new_tokens=BUDGET, max_draft_tokens=15),
        dflash=dict(
            measurements=[
                dict(
                    generated_token_ids=tokens,
                    stop_reason="eos",
                    rounds=rounds,
                    counters=dict(accepted_draft_tokens=0, drafted_tokens=n),
                    stage_ms=dict(draft=[3] * n, target_verify=[4] * n),
                    latency_ms=dict(model_total=ms, prefill=2, decode=ms - 2),
                )
            ]
        ),
    )


def test_full_output_matching_is_distinct_from_trace_equality_and_handles_eos(tmp_path):
    prompt = dict(id="p", tokens=[73], dataset="test", line=3)
    p = tmp_path / "case.json"

    def get(tokens, proposal=71, ms=20):
        write(p, report(tokens, proposal, ms))
        m, cost, _ = measure.case_measurement(p, c.sha(p), prompt, dict(sha256="plan"))
        return m, cost

    ref, v = get([7, 8, EOS])
    a, w = get([7, EOS], ms=10)
    b, z = get([7, 8, EOS], proposal=72)
    m8 = measure.agreement(ref, a)
    m16 = measure.agreement(ref, b)
    assert not m8["exact"] and m8["stop"] and m8["first_token"] == dict(position=2, fp16=8, candidate=EOS)
    assert m16["exact"] and not m16["traces"] and m16["first_round"] == 2
    row = dict(id="p", line=3, modes=dict(fp16=v, top8=w, top16=z), matches=dict(top8=m8, top16=m16))
    stats = measure.summarize([row])
    assert stats["matches"]["top16"]["exact"] == 1 and stats["matches"]["top16"]["traces"] == 0
    assert stats["top16_restored"] == 1 and stats["top16_new_difference"] == 0
    assert stats["modes"]["top8"]["tok_s"] == 200 and stats["modes"]["top8"]["p95_ms"] == 10
    with pytest.raises(ValueError, match="changed question report"):
        measure.case_measurement(p, "stale", prompt, dict(sha256="plan"))
    broken = report([7, 8, EOS])
    broken["dflash"]["measurements"][0]["rounds"][1]["committed_prefix_length"] += 1
    write(p, broken)
    with pytest.raises(ValueError, match="invalid round"):
        measure.case_measurement(p, c.sha(p), prompt, dict(sha256="plan"))


def test_dataset_comparison_reuses_fp16_and_top8_after_top16_build_failure(tmp_path, monkeypatch):
    counts = {"gsm8k.jsonl": 3}
    monkeypatch.setattr(driver, "DATASETS", counts)
    monkeypatch.setattr(measure, "DATASETS", counts)

    def rec(f, obj):
        write(f, obj)
        return c.identity(f)

    def plan(label):
        f = tmp_path / (label + ".txt")
        f.write_text(
            f'v4\ncapacity 2048 248320\ngraph draft "/{label}.om" {label}a\nstatic_gear64 "/{label}64.om" {label}b\ngraph target_verify "/target.om" truth\n'
        )
        return c.identity(f)

    fp, top8, top16 = map(plan, ("fp16", "top8", "top16"))
    raw, baseline, snap, root, out, out2 = [
        tmp_path / n
        for n in (
            "raw",
            "original",
            "draft-call-gap-1",
            "draft-head-top8-1",
            "draft-head-datasets-1",
            "draft-head-datasets-2",
        )
    ]
    for folder in (raw, baseline, snap, root, out, out2):
        folder.mkdir()
    before = rec(
        raw / "result.json", dict(status="MEASURED_DRAFT_HEAD", baseline=rec(baseline / "result.json", {}))
    )
    command = rec(root / "original-cmd.json", ["runner", "--model-sha256", fp["sha256"]])
    rec(
        root / "result.json",
        dict(
            status="MEASURED_TOP8_EXACT",
            selected="vector",
            full={"vector": {"comparison": dict(tokens=60, traces=60)}},
            target_plan=fp,
            plan=top8,
            baseline=before,
            fp16=dict(command=command),
        ),
    )
    for f in (root, raw):
        rec(f / "stages.json", {})
    frozen = rec(tmp_path / "questions.json", corpus(counts))
    a = dict(plan=fp, baseline=dict(runner=fp), env={})
    monkeypatch.setattr(driver, "source", lambda *x: a)
    observed = []

    def hardware(d, group, role, pl, runner, cmd, env, progress):
        observed.append(role)
        progress(len(group))
        index = rec(d / "index", {})
        return dict(index=index, digests=index, batch=index)

    monkeypatch.setattr(driver, "run_batch", hardware)
    monkeypatch.setattr(driver, "verify_saved_batch", lambda *args: None)

    def compare(d, group, plans, caps):
        vals = dict(
            tokens=3,
            stop="eos",
            ms=10,
            prefill=1,
            decode=9,
            rounds=1,
            draft_ms=3,
            verify_ms=6,
            accepted=1,
            proposed=2,
        )
        return rec(
            d / "rows",
            [
                dict(
                    id=p["id"],
                    dataset=p["dataset"],
                    line=p["line"],
                    modes={k: vals for k in plans},
                    matches={
                        k: dict(tokens=True, stop=True, exact=True, traces=True) for k in plans if k != "fp16"
                    },
                )
                for p in group
            ],
        )

    monkeypatch.setattr(driver, "compare_group", compare)
    args = SimpleNamespace(
        from_run=root.name,
        resume=None,
        dataset_dir=tmp_path,
        model_dir=tmp_path,
        inputs=Path(frozen["path"]),
        snapshot_run=snap.name,
        shard_size=2,
    )

    def fail(*args):
        raise RuntimeError("synthetic Top16 build failure")

    monkeypatch.setattr(driver, "top16_model", fail)
    assert driver.run(out, args, {}) == "FULL_TOP8_TOP16_PENDING" and observed == [
        "fp16",
        "top8",
        "top8",
        "fp16",
    ]
    observed.clear()
    args.resume = out.name
    monkeypatch.setattr(driver, "top16_model", lambda *x: dict(plan=top16))
    result = {}
    assert driver.run(out2, args, result) == "MEASURED_FULL_DATASETS"
    assert observed == ["top16", "top16"] and result["groups"]["all"]["matches"]["top16"]["exact"] == 3
