"""Integrate four static Prefill bodies backed by one pool in the complete DFlash receiver."""

import hashlib
import inspect
import os
from pathlib import Path
import sys

from graphs import c, compile_graph, require
from four_measure import PREFIX, ROLES, compare, identities, memory_report, mixed_batch, plans, used_gears
from conv_window_check import archived
from experiment import Stages
from experiment128 import audit
from full_graph import export as export_gate
from measure import launch, runner
from run_q import run_path
from winners import REPO

HERE = Path(__file__).resolve().parent


def receiver(out, base, controls):
    dual = c.read(base / "result.json")
    require(
        dual["status"] == "MEASURED_SHARED" and dual["selected"] == "external",
        "select the measured external-weight pair",
    )
    p512 = c.verify(dual["baseline"]).parent
    baseline, stock, _, _, atc, env = controls(out, p512)
    require(dual["plan"] == baseline["plan"], "shared pair has a different generation plan")
    pair_st = Stages(out, base)
    new = {}
    for g in ("256", "512"):
        m = pair_st.completed("external-M" + g)["result"]
        require(
            m["om"] == dual["attempts"]["external"]["models"][g] and m["abi"] == stock[g]["abi"],
            "different measured shared model M" + g,
        )
        new[g] = m
    bridge = pair_st.completed("bridge")["result"]
    p256 = c.verify(baseline["baseline"]).parent
    p128 = c.verify(c.read(p256 / "result.json")["baseline"]).parent
    m128 = c.read(p128 / "result.json")
    g128 = Stages(out, p128)
    rec = g128.completed("atc")
    src128, tool, _, panel = rec["contract"]["inputs"]
    stock["128"] = rec["result"]
    require(
        m128["mode"] == "M128" and m128["model"] == stock["128"]["om"] and atc == tool,
        "unexpected M128 baseline",
    )
    p64 = c.verify(m128["baseline"]).parent
    m64 = c.read(p64 / "result.json")
    g64 = Stages(out, p64)
    stock["64"] = g64.completed("atc-body")["result"]
    raw = Stages(out, c.verify(m64["baseline"]).parent).completed("air-body")["result"]
    n128 = g64.completed("panels-verify")["result"]
    require(
        m64["models"]["body"] == stock["64"]["om"]
        and m64["variants"]["body"] == "pack256"
        and raw["air"] == g64.completed("air-body")["contract"]["inputs"][0]
        and n128 == g128.completed("air")["contract"]["inputs"][2]
        and len(n128) == 32,
        "N128 M64 rewrite must use the same original body and exactly the previously checked panels",
    )
    for group in ("short", "long"):
        r = Stages(out, p512).completed("generation-" + group)["result"]
        require(
            all(r[k] == baseline["captures"][group][k] for k in ("command", "index", "reports")),
            "different archived cohort " + group,
        )
    require(
        m128["blocks"] == g128.completed("blocks")["result"] and all(x["matched"] for x in m128["blocks"]),
        "missing bitwise M128/two M64 evidence",
    )
    return dict(
        baseline=baseline,
        stock=stock,
        new=new,
        raw=raw,
        n128=n128,
        source128=src128,
        panel=Path(panel).resolve(),
        atc=atc,
        desc=c.identity(p512 / "cann-ge.desc"),
        env=env,
        blocks=m128["blocks"],
        bridge=bridge,
    )


def check_small(d, a, new, run_log):
    cases, pairs = {}, []
    for record in a["blocks"]:
        root = c.verify(record["capture"]).parents[2]
        labels = {}
        for part, g in (("left", "64"), ("right", "64"), ("wide", "128")):
            key = f"p{record['start']}r{record['valid']}-{part}"
            old = archived(root / part, a["stock"][g]["abi"])
            require(len(old["golden"]) == (66 if g == "64" else 67), "missing archived Prefill output " + key)
            cases[key] = dict(old, gear=g, timed=record["start"] == 0)
            labels[part] = key
        pairs.extend([[labels[k], labels["wide"]] for k in ("left", "right")])
    ws = a["baseline"]["captures"]["long"]["allocation"]["shared_bytes"]
    spec = dict(
        bridge=str(c.verify(a["bridge"])),
        method="external",
        order=["64", "128"],
        workspace=ws,
        models={
            g: dict(om=str(c.verify(new[g]["om"])), abi=new[g]["abi"], weights=new[g]["weights"])
            for g in ("64", "128")
        },
        cases=cases,
        pairs=pairs,
        warmups=0,
        repetitions=0,
    )
    request = d / "spec.json"
    output = d / "raw.json"
    c.write(request, spec)
    run_log(
        [sys.executable, "-B", str(HERE / "device.py"), str(request), str(output)], a["env"], d, "device.log"
    )
    row = c.read(output)
    require(
        set(row["checks"]) == set(cases)
        and all(n >= 2 for n in row["checks"].values())
        and row["verified_pool_bytes"] == sum(row["uploads"].values()),
        "incomplete checks on new bodies",
    )
    for k, v in cases.items():
        print(
            f"New M{v['gear']} {k}: {len(v['golden'])} full outputs and {len(v['mutations'])} ref writes bitwise PASS",
            flush=True,
        )
    return dict(
        raw=c.identity(output),
        cases={k: dict(outputs=len(v["golden"]), writes=len(v["mutations"])) for k, v in cases.items()},
    )


def run_four(out, args, state, controls, run_log):
    base = run_path(out.parent, args.from_run, "prefill-weights-")
    prior = run_path(out.parent, args.resume, "prefill-four-") if args.resume else None
    stages = Stages(out, prior)
    evidence = c.identity(base / "result.json")
    a = receiver(out, base, controls)
    baseline, stock, new, env = a["baseline"], a["stock"], a["new"], a["env"]
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    state.update(
        shared_pair=evidence, baseline=c.read(c.verify(evidence))["baseline"], runs={}, max_draft_tokens=15
    )

    def stage(name, key, fn):
        state["phase"] = name
        return stages.run(name, dict(baseline=evidence, inputs=key), fn)

    raw = a["raw"]
    src64 = stage(
        "m64-n128-air",
        [
            raw,
            a["desc"],
            a["n128"],
            c.sha(HERE.parent / "target_gate_up/full_graph.py"),
            c.sha(HERE.parent / "target_gate_up/pair_kernel.py"),
        ],
        lambda d: export_gate(d, a["desc"], raw, a["n128"], "pack128"),
    )
    atc = c.verify(a["atc"])
    for g, src in (("64", src64), ("128", a["source128"])):
        m = stage(
            "external-M" + g,
            [src, a["desc"], a["atc"], str(a["panel"]), c.sha(HERE / "graphs.py")],
            lambda d: compile_graph(d, a["desc"], src, "external", atc, env),
        )
        audit(stock[g], m, a["panel"], True, width=int(g), n128_weights=True)
        new[g] = m
    registry, weights = identities(new)
    state["weights"] = weights
    print(
        f"Four Prefill weight inventory: {weights['common_bytes']:,} common bytes, "
        f"{weights['union_bytes']:,} unique bytes across four, {weights['unique_payloads']} payloads",
        flush=True,
    )
    # Report any residual gear-specific constants. A second packed matrix bank would be a different experiment.
    previous = c.read(c.verify(evidence))["attempts"]["external"]["common_bytes"]
    weights["comparable_to_single_bank"] = (
        weights["common_bytes"] >= 0.99 * previous and weights["union_bytes"] <= 1.02 * previous
    )
    if not weights["comparable_to_single_bank"]:
        print(
            "The compiled union has substantial gear-specific payloads; recording actual memory and output",
            flush=True,
        )
    state["small_blocks"] = stage(
        "small-blocks",
        [
            a["blocks"],
            a["bridge"],
            [new[g]["om"] for g in ("64", "128")],
            c.sha(HERE / "device.py"),
            hashlib.sha256(inspect.getsource(check_small).encode()).hexdigest(),
        ],
        lambda d: check_small(d, a, new, run_log),
    )
    bound = stage(
        "plans",
        [
            baseline["plan"],
            {g: m["om"] for g, m in new.items()},
            {g: m["weights"] for g, m in new.items()},
            c.sha(HERE / "four_measure.py"),
        ],
        lambda d: plans(d, baseline["plan"], stock, new, registry),
    )
    state["plans"] = bound
    mixed = stage(
        "mixed-inputs",
        [
            [baseline["captures"][g]["index"] for g in ("short", "long")],
            hashlib.sha256(inspect.getsource(mixed_batch).encode()).hexdigest(),
        ],
        lambda d: mixed_batch(d, baseline),
    )
    state["order"] = [p["id"] for p in mixed["prompts"]]
    print("Single-process order", " ".join(state["order"]), flush=True)
    cpp = REPO / "framework/runtime/cpp"
    code = [
        cpp / "CMakeLists.txt",
        *sorted((cpp / "include").rglob("*.hpp")),
        *sorted((cpp / "src").glob("*.cpp")),
    ]
    exe = stage(
        "generation-runner",
        [baseline["runner"], [c.identity(p) for p in code]],
        lambda d: runner(d, baseline, cann, env, rebuild=True),
    )
    state["runner"] = exe["file"]
    runs = {}
    for policy in ("all", "used"):
        cmd = c.read(c.verify(baseline["captures"]["long"]["command"]))
        require(
            cmd[0] == str(c.verify(baseline["runner"]))
            and cmd[cmd.index("--model") + 1] == baseline["plan"]["path"]
            and cmd[cmd.index("--model-sha256") + 1] == baseline["plan"]["sha256"]
            and cmd[cmd.index("--max-draft-tokens") + 1] == "15",
            "unexpected archived runner protocol",
        )
        spec = bound[policy]
        for k, v in (
            ("--model", spec["path"]),
            ("--model-sha256", spec["sha256"]),
            ("--prompt-batch-sha256", mixed["batch"]["sha256"]),
        ):
            cmd[cmd.index(k) + 1] = v
        active = set(map(int, ROLES)) if policy == "all" else used_gears(mixed) | {64}
        print(
            f"Mixed {policy}: 20 archived prompts, {5 + len(active)} resident OMs, K15, one warmup + three formal, "
            f"then separate {PREFIX}-token prefix check",
            flush=True,
        )
        cap = stage(
            "generation-" + policy,
            [spec, exe["file"], mixed["batch"], cmd, PREFIX],
            lambda d: launch(d, mixed, spec, exe, env, reference_command=cmd, check_prefill_prefix=PREFIX),
        )
        mem = memory_report(cap, active, registry, new, mixed["prompts"])
        runs[policy] = dict(cap, memory=mem)
        state["runs"][policy] = runs[policy]
        print(
            f"Resident {policy} {mem['pool']} MiB: Prefill load increments {mem['prefill_load_sum'] / 2**20:.2f}, "
            f"full stack at load {mem['load_delta'] / 2**20:.2f}, after requests {mem['last_prompt_delta'] / 2**20:.2f}, "
            f"largest sampled increase {mem['sampled_run_delta'] / 2**20:.2f}, free at load {mem['ready_free'] / 2**20:.2f}, "
            f"shared weight payload {mem['weights'] / 2**20:.2f}",
            flush=True,
        )
        print(
            "Prefill incremental MiB",
            {g: round(b / 2**20, 2) for g, b in mem["prefill_incremental_bytes"].items()},
            "model load after binding",
            {g: round(b / 2**20, 2) for g, b in mem["prefill_model_bytes"].items()},
            flush=True,
        )
    result = stage(
        "comparison",
        [[v["index"] for v in runs.values()], baseline["plan"], bound, c.sha(HERE / "four_measure.py")],
        lambda d: compare(d, mixed, baseline, runs, bound),
    )
    state.update(result)
    exact = (
        all(x["tokens"] == x["traces"] == 60 for x in result["matches"].values()) and result["prefix_matched"]
    )
    if not exact:
        return "MEASURED_WITH_DIFFERENCES"
    return "MEASURED_FOUR_SHARED" if weights["comparable_to_single_bank"] else "MEASURED_PARTIAL_SHARING"
