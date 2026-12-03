"""Regression tests for full-generation residency, mixed prompt accounting and prefix validation."""
# ruff: noqa: E402 -- standalone board experiments share the sibling module paths.

import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import four_measure as report
from graphs import c
from measure128 import extend_plan
from wide_graph import FEATURE_PAGES

sys.path.insert(0, str(HERE.parent / "draft_w8_e2e/test"))
from test_prefill_head import make_split_plan


def ports(abi):
    return [
        " ".join(map(str, [flag, v["name"], v["dtype"], len(v["shape"]), *v["shape"]]))
        for flag, side in (("I", "inputs"), ("O", "outputs"))
        for v in abi[side]
    ]


def model_file(folder, role, abi, shared=None):
    p = folder / (role + ("-ext" if shared else "") + ".om")
    lines = ["FAKE_CHUNK " + role, *ports(abi)]
    if shared:
        lines.append(f"WEIGHT {shared['name']} {shared['bytes']}")
    p.write_text("\n".join([*lines, ""]))
    return dict(om=c.identity(p), abi=abi, weights=[shared] if shared else [])


def mock_four(tmp):
    _, original, _, parts = make_split_plan(tmp, capacity=2048)
    lines = c.verify(original).read_text().splitlines()
    body = copy.deepcopy(parts["body"]["abi"])
    # Full set of public Target state names, with small host-only buffers.
    for layer in range(32):
        for kind in ("key", "value") if layer % 4 == 3 else ("conv", "recurrent"):
            name = f"t{layer}_{kind}"
            if name == "t0_recurrent":
                continue
            s = dict(name=name, dtype="float32" if kind == "recurrent" else "float16", shape=[1])
            body["inputs"].append(s)
            body["outputs"].append(s)
    stock, new = {}, {}
    blob = tmp / "weight.bin"
    blob.write_bytes(bytes(range(256)) * 257)
    for g, role in report.ROLES.items():
        size = int(g)
        abi = copy.deepcopy(body)
        abi["inputs"][0]["shape"][1] = size
        abi["outputs"].extend(
            dict(abi["outputs"][1], name=feature) for feature in FEATURE_PAGES[1 : size // 64]
        )
        stock[g] = model_file(tmp, role, abi)
        weight = dict(c.identity(blob), name="weight_" + g)  # distinct external names for one allocation
        new[g] = model_file(tmp, role, abi, weight)
        if g == "64":
            (i,) = (i for i, line in enumerate(lines) if shlex.split(line)[:2] == ["graph", role])
            j = lines.index("end", i)
            m = stock[g]["om"]
            lines[i:j] = [f'graph {role} "{m["path"]}" {m["sha256"]}', *ports(abi)]
            f = tmp / "full.plan"
            f.write_text("\n".join([*lines, ""]))
            original = c.identity(f)
        else:
            d = tmp / ("plan" + g)
            d.mkdir()
            original = extend_plan(d, original, stock[g], size)
    reg, weights = report.identities(new)
    assert weights["union_bytes"] == weights["common_bytes"] == blob.stat().st_size
    return report.plans(tmp, original, stock, new, reg), new, reg, blob


def host_launch(plan, mixed, folder, exe):
    folder.mkdir()
    batch = folder / "prompts.txt"
    batch.write_text(report.render(mixed))
    idx = folder / "index.json"
    argv = [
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
        "--pad-token-id",
        "0",
        "--eos-token-ids",
        "63",
        "--max-new-tokens",
        "4",
        "--max-draft-tokens",
        "15",
        "--warmup",
        "1",
        "--repetitions",
        "3",
        "--trace-rounds",
        "--low-memory",
        "--device-id",
        "0",
        "--output",
        str(idx),
        "--check-prefill-prefix",
        str(report.PREFIX),
    ]
    completed = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    (folder / "runner.log").write_bytes(completed.stderr)
    return completed, c.identity(idx) if idx.exists() else None


def test_full_runner_shares_schedules_and_matches_mixed_tail(tmp_path):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("set QWEN35_CPP_TEST_RUNNER to the host ACL fixture runner")
    plans, models, registry, blob = mock_four(tmp_path)
    mixed = [dict(id=f"p{i}", tokens=[k % 40 for k in range(n)]) for i, n in enumerate((17, 978, 21, 983))]
    history = {"prompts": mixed}
    snapshots, outputs = {}, {}
    for policy, active in (("used", {64, 512}), ("all", {64, 128, 256, 512})):
        proc, idx = host_launch(plans[policy], mixed, tmp_path / policy, exe)
        assert proc.returncode == 0, proc.stderr.decode()
        m = report.memory_report(dict(index=idx), active, registry, models, mixed)
        assert m["resident"] == len(active) + 5 and m["weights"] == blob.stat().st_size
        assert sum(v[1] for v in m["bindings"].values()) == blob.stat().st_size
        raw = c.read(c.verify(idx))
        proof = report.check_probe(history, raw, active)
        snapshots[policy] = {k: proof[k] for k in ("anchor", "sha256")}
        assert proof["gears"] == ([512, 256, 128, 64] if policy == "all" else [512] + [64] * 7)
        outputs[policy] = [
            (m["generated_token_ids"], m["stop_reason"], m["rounds"])
            for r in raw["cases"]
            for m in c.read(r["report"])["dflash"]["measurements"]
        ]
    assert snapshots["used"] == snapshots["all"] and len(snapshots["all"]["sha256"]) == 76
    assert outputs["used"] == outputs["all"] and len(outputs["all"]) == 12


def test_failed_hash_releases_pool_and_previously_loaded_models(tmp_path):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("host runner needed")
    plans, models, registry, blob = mock_four(tmp_path)
    blob.write_bytes(b"!" * blob.stat().st_size)
    proc, _ = host_launch(plans["all"], [dict(id="long", tokens=[2] * 978)], tmp_path / "fault", exe)
    assert proc.returncode != 0
    log = proc.stderr.decode()
    assert "weight size/hash mismatch" in log and "cleanup_end" in log and "errors=0" in log


def test_same_real_twenty_interleaved_without_token_changes(tmp_path, monkeypatch):
    catalog = [dict(id=g + str(i), group=g) for g, n in (("short", 8), ("long", 12)) for i in range(n)]
    monkeypatch.setattr(report.suite, "load_prompts", lambda _: catalog)
    base = dict(captures={}, plan={"sha256": "model"})
    for g in ("short", "long"):
        ps = [dict(p, tokens=list(range(11 if g == "short" else 962))) for p in catalog if p["group"] == g]
        f = tmp_path / (g + ".txt")
        f.write_text(report.render(ps))
        files = {}
        for p in ps:
            out = tmp_path / (p["id"] + ".json")
            c.write(out, dict(prompt_token_ids=p["tokens"]))
            files[p["id"]] = c.identity(out)
        j = tmp_path / (g + ".json")
        c.write(
            j,
            dict(
                fake_acl=False,
                models_reused_across_prompts=True,
                model_sha256="model",
                prompt_batch_sha256=c.sha(f),
                cases=[dict(id=p["id"]) for p in ps],
            ),
        )
        base["captures"][g] = dict(index=c.identity(j), reports=files)
    m = report.mixed_batch(tmp_path, base)
    assert [p["group"][0] for p in m["prompts"]] == list("slsll" * 4)
    assert report.used_gears(m) == {64, 512}
    assert report.gears(m["prompts"][1]["tokens"][:897], (64, 128, 256, 512)) == [512, 256, 128, 64]


def test_check_prefix_rejects_missing_state_and_wrong_gear():
    h = {"prompts": [dict(id="x", tokens=[1] * 960)]}
    z = {
        "prefill_check": dict(prompt="x", rows=897, result=dict(anchor=3, gears=[512, 256, 128, 64], sha256={}))
    }
    with pytest.raises(ValueError, match="state"):
        report.check_probe(h, z, (64, 128, 256, 512))
    with pytest.raises(ValueError, match="dispatch"):
        report.check_probe(h, z, (64, 512))
