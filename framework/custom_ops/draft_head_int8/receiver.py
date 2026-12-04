"""Pinned archives, full Draft graph assembly, and a reference hidden corpus for the Head trial."""

# ruff: noqa: E402 -- pin the receiver's standalone modules before importing its helpers.

import importlib.util
import os
from pathlib import Path
import sys

from head_graph import HERE, DQ, MM, c, integrated, native_template, original, require, standalone
from compare_head import align_corpus, roles

sys.path[:0] = [str(HERE.parent / name) for name in ("target_prefill_shared", "target_prefill128")]
from pair_graph import load_model
from experiment128 import large_om_nodes
from experiment import Stages
from diagnose_calls import real_inputs
from compile_all import compile_candidate, origins
from c_profile_graph import read_om_json
from bench import embedded, selected_image
from run_prefill_head import capture


def shared_module():
    spec = importlib.util.spec_from_file_location(
        "head_trial_shared_receiver", HERE.parent / "target_prefill_shared/run.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def source(out, root, snapshot):
    v = c.read(root / "result.json")
    require(
        v["status"] == "MEASURED_FOUR_SHARED"
        and v["prefix_matched"]
        and v["matches"]["archive/all"] == dict(tokens=60, traces=60),
        "expected exact mixed four-gear generation",
    )
    prev = Stages(out, root)
    history = prev.completed("mixed-inputs")["result"]
    cap = prev.completed("generation-all")["result"]
    require(
        cap["index"] == v["runs"]["all"]["index"]
        and cap["reports"] == v["runs"]["all"]["reports"]
        and [p["id"] for p in history["prompts"]] == v["order"],
        "wrong original prompt batch",
    )
    plan = v["plans"]["all"]
    bound = roles(plan)
    history = dict(history, reports=cap["reports"])
    idx = c.read(c.verify(cap["index"]))
    require(
        not idx["fake_acl"]
        and idx["model_sha256"] == plan["sha256"]
        and idx["prompt_batch_sha256"] == history["batch"]["sha256"],
        "different measured inference plan",
    )
    m512 = c.verify(v["baseline"]).parent
    dual = c.verify(v["shared_pair"]).parent
    shared = shared_module()
    _, _, _, _, atc, env = shared.controls(out, m512)
    bridge = Stages(out, dual).completed("bridge")["result"]
    raw_runner = Stages(out, m512).completed("timed-replay-runner")["result"]
    troot = Path(bound["target_verify"]["path"]).parents[1]
    tstage = Stages(out, troot)
    target = tstage.completed("air-verify")["result"]
    tmodel = tstage.completed("atc-verify")["result"]
    require(tmodel["om"]["sha256"] == bound["target_verify"]["sha256"], "wrong Verify template")
    pair_root = c.read(snapshot / "result.json")
    same = roles(pair_root["plan"])
    paired = Stages(out, snapshot).completed("paired")["result"]
    desc = c.identity(m512 / "cann-ge.desc")
    drafts = {}
    originals = {}
    for gear, role in (("16", "draft"), ("64", "draft_static64")):
        require(bound[role] == same[role], "receiver Draft differs from the real replay snapshots")
        folder = Path(bound[role]["path"]).parents[1]
        st = Stages(out, folder)
        graph = st.completed("air-c" + gear)["result"]
        audit = st.completed("audit-c" + gear)["result"]
        pkg = st.completed("opp-c" + gear)["result"]
        require(
            audit["air"] == graph["air"]
            and audit["om"]["sha256"] == bound[role]["sha256"]
            and graph["abi"]["inputs"][0]["shape"] == [1, int(gear), 28160]
            and len(audit["inventory"]) == 26,
            "wrong integrated W8 Draft",
        )
        root_pkg = Path(pkg["opp"]["install"]) / "vendors/customize"
        require(root_pkg.is_dir(), "missing measured Draft OPP package")
        io, gold = real_inputs(gear, paired, graph["abi"])
        drafts[gear] = dict(
            graph=graph, audit=audit, provider=str(root_pkg.resolve()), io=io["files"], golden=gold
        )
        originals[gear] = dict(om=audit["om"], abi=graph["abi"])
    return dict(
        baseline=v,
        history=history,
        control=cap,
        plan=plan,
        desc=desc,
        drafts=drafts,
        originals=originals,
        target=target["air"],
        target_dump=tmodel["dump"],
        atc=atc,
        env=env,
        bridge=bridge,
        raw_runner=raw_runner,
        workspace=v["runs"]["all"]["memory"]["workspace"],
        receiver=c.identity(root / "result.json"),
    )


def template(a):
    return native_template(load_model(a["desc"], a["target"]), 2560, 248320)


def fp_source(a, g):
    model = load_model(a["desc"], a["drafts"][g]["graph"]["air"])
    mm, w, r, k, n = original(model)
    require((r, k, n) == (15, 2560, 248320), "not the full 15-row Draft vocabulary")
    from pair_graph import file_path

    return c.identity(file_path(w)), mm.name


def compiled_nodes(model, types):
    path = c.verify(model["dump"])
    if path.stat().st_size > 256 * 1024**2:
        return list(large_om_nodes(path, types))
    return [n for n in read_om_json(path) if n["type"] in types]


def engine(n):
    return {
        x["key"]: (x.get("value") or {}).get("s")
        for x in n["attributes"]
        if x["key"] in ("custom_op_file_path", "_ge_attr_op_kernel_lib_name")
    }


def head_binding(model, mode, a):
    if mode.startswith("w8a8"):
        projection = "TargetGateUpPanel" if mode == "w8a8-bank" else MM
        kinds = {DQ, projection}
        head = compiled_nodes(model, kinds)
        old = compiled_nodes(dict(dump=a["target_dump"]), kinds)
        for typ in kinds:
            nodes = [n for n in head if n["type"] == typ]
            require(
                len(nodes) == (14 if typ == "TargetGateUpPanel" else 1)
                and all(
                    any(engine(v) == engine(o) for o in old if o["type"] == typ)
                    and engine(v).get("_ge_attr_op_kernel_lib_name") == "AIcoreEngine"
                    for v in nodes
                ),
                "different or missing native Target Head provider at " + typ,
            )
    elif mode.startswith("w8a16"):
        head = compiled_nodes(model, {"WeightQuantBatchMatmulV2"})
        require(
            len(head) == (4 if mode.endswith("split") else 1)
            and all(engine(n).get("_ge_attr_op_kernel_lib_name") == "AIcoreEngine" for n in head),
            "native weight-only projection did not remain a compressed AI Core task",
        )
    else:
        ops = compiled_nodes(model, {"MatMul", "MatMulV2"})
        head = [
            n
            for n in ops
            if any(
                [int(x) for x in (d.get("shape") or {}).get("dim", [])] in ([15, 248320], [1, 15, 248320])
                for d in n["output_desc"]
            )
        ]
        require(len(head) == 1, "missing FP16 vocabulary projection")
    return {n["name"]: dict(type=n["type"], provider=engine(n)) for n in head}


def head_env(a, mode):
    if mode != "w8a8-bank":
        return a["env"]
    if "verify_panel_provider" not in a:
        nodes = compiled_nodes(dict(dump=a["target_dump"]), {"TargetGateUpPanel"})
        paths = {engine(n).get("custom_op_file_path") for n in nodes} - {None, ""}
        root = Path(a["target"]["path"]).parents[1]
        receipt = Stages(root, root).completed("atc-verify")
        provider = Path(receipt["contract"]["inputs"][4]).resolve(strict=True)
        require(
            len(nodes) == 32 and all(Path(p).resolve() == provider for p in paths),
            "M16 Verify Gate/Up provider differs from its compiled receipt",
        )
        a["verify_panel_provider"] = str(provider)
    return dict(
        a["env"],
        ASCEND_CUSTOM_OPP_PATH=os.pathsep.join(
            [a["verify_panel_provider"], a["env"]["ASCEND_CUSTOM_OPP_PATH"]]
        ),
    )


def full(d, a, g, mode, packed, parts):
    graph = a["drafts"][g]["graph"]
    m = load_model(a["desc"], graph["air"])
    abi = integrated(m, graph["abi"], mode, packed, template(a) if mode.startswith("w8a8") else None, parts)
    path = d / "draft.air"
    path.write_bytes(m.SerializeToString(deterministic=True))
    del m
    air = c.identity(path)
    return compile_body(d, a, g, mode, air, abi)


def compile_body(d, a, g, mode, air, abi):
    old = a["drafts"][g]["audit"]
    env = head_env(a, mode)
    e = dict(
        env,
        ASCEND_CUSTOM_OPP_PATH=os.pathsep.join([a["drafts"][g]["provider"], env["ASCEND_CUSTOM_OPP_PATH"]]),
    )
    result = compile_candidate(d, dict(air=air), Path(os.environ["CANN_ROOT"]), e)
    known = {v["source_node"]: v for v in old["inventory"].values()}
    nodes = compiled_nodes(result, {v["op"] for v in known.values()})
    wanted = {}
    for n in nodes:
        matches = origins(n) & known.keys()
        require(len(matches) == 1, "unbound Draft projection " + n["name"])
        original_name = matches.pop()
        require(
            original_name not in wanted and known[original_name]["op"] == n["type"], "changed body projection"
        )
        require(
            engine(n).get("custom_op_file_path") == a["drafts"][g]["provider"],
            "different compiled body provider: " + original_name,
        )
        wanted[original_name] = selected_image(n, 8, n["type"])
    require(set(wanted) == set(known), "missing one of 26 original Draft projections")
    images = embedded(c.verify(result["om"]), list(wanted.values()))
    for k, img in wanted.items():
        require(
            images[img["node"]]["executable_sections"] == known[k]["selected"]["executable_sections"],
            "unrelated Draft executable changed: " + k,
        )
    binding = head_binding(result, mode, a)
    print(
        f"C{g} {mode}: all 26 body executable sections matched, Head {[n['type'] for n in binding.values()]}",
        flush=True,
    )
    return dict(result, abi=abi, head=binding)


def head_only(d, a, mode, packed, parts, audit, oracle=None):
    from pair_reference import compile_om

    m = load_model(a["desc"], a["drafts"]["16"]["graph"]["air"])
    graph, abi = standalone(
        m,
        mode,
        packed,
        template(a) if mode.startswith("w8a8") else None,
        audit=audit,
        fp=c.verify(oracle) if oracle is not None else None,
        parts=parts,
    )
    del m
    f = d / "head.air"
    f.write_bytes(graph.SerializeToString(deterministic=True))
    del graph
    mod = compile_om(d, dict(air=c.identity(f), abi=abi), c.verify(a["atc"]), head_env(a, mode), dump=True)
    return dict(mod, head=head_binding(mod, mode, a))


def real_check(d, a, models, refhidden=None):
    checks = {}
    for g, m in models.items():
        case = a["drafts"][g]
        out, changes = capture(d / ("c" + g), c.verify(a["raw_runner"]), m, case["io"], a["env"], workspace=0)
        require(not changes, "Draft modified a real input cache")
        old = case["golden"]
        states = [n for n in old if n != "draft_top1"]
        require(
            len(states) == 10 and all(out[n]["sha256"] == old[n]["sha256"] for n in states),
            "committed full Draft KV differs at C" + g,
        )
        import numpy as np

        ids = np.fromfile(c.verify(out["draft_top1"]), "<i8")
        want = np.fromfile(c.verify(old["draft_top1"]), "<i8")
        count = int(np.fromfile(c.verify(case["io"]["proposal_count"]), "<i2")[0])
        require(
            len(ids) == 15 and np.all((ids[:count] >= 0) & (ids[:count] < 248320)) and not np.any(ids[count:]),
            "invalid IDs or unmasked tail",
        )
        if refhidden is None:
            require(
                out["draft_top1"]["sha256"] == old["draft_top1"]["sha256"] and "draft_head_hidden" in out,
                "adding capture changed original proposal IDs",
            )
        checks[g] = dict(
            ids=out["draft_top1"],
            active=count,
            baseline_matched=int(np.sum(ids[:count] == want[:count])),
            kv=10,
        )
        if "draft_head_hidden" in out:
            checks[g]["hidden"] = out["draft_head_hidden"]
        print(
            f"C{g} frozen-input check: 10/10 complete KV, {checks[g]['baseline_matched']}/{count} active "
            "IDs vs FP16, masked tail and read-only inputs PASS",
            flush=True,
        )
    return checks


def capture_corpus(d, a, plan, runner, run_log):
    cmd = c.read(c.verify(a["control"]["command"]))
    require(
        cmd[0] == str(c.verify(a["baseline"]["runner"]))
        and cmd[cmd.index("--max-draft-tokens") + 1] == "15"
        and cmd[cmd.index("--model-sha256") + 1] == a["plan"]["sha256"]
        and cmd[cmd.index("--prompt-batch-sha256") + 1] == a["history"]["batch"]["sha256"],
        "different original command or prompt batch",
    )
    if "--check-prefill-prefix" in cmd:
        i = cmd.index("--check-prefill-prefix")
        del cmd[i : i + 2]
    cmd[0] = str(c.verify(runner))
    saved = d / "postnorm"
    index = d / "batch.json"
    for key, value in (
        ("--model", plan["path"]),
        ("--model-sha256", plan["sha256"]),
        ("--output", str(index)),
        ("--warmup", "0"),
        ("--repetitions", "1"),
    ):
        cmd[cmd.index(key) + 1] = value
    cmd += ["--capture-draft-head", str(saved)]
    c.write(d / "command.json", cmd)
    run_log(cmd, a["env"], d, "runner.log")
    idx = c.read(index)
    require(
        idx["status"] in ("PASS", "PASS_WITH_OBSERVATIONS")
        and not idx["fake_acl"]
        and idx["model_sha256"] == plan["sha256"]
        and idx["models_reused_across_prompts"]
        and [x["id"] for x in idx["cases"]] == a["baseline"]["order"],
        "incomplete genuine capture batch",
    )
    reports = {x["id"]: c.identity(x["report"]) for x in idx["cases"]}
    f = c.identity(saved / "hidden.fp16")
    calls, proof = align_corpus(
        a["history"],
        reports,
        [list(map(int, line.split())) for line in (saved / "calls.txt").read_text().splitlines()],
        15,
        2560,
        f,
    )
    trace = d / "calls.json"
    c.write(trace, calls)
    print(
        f"Captured {len(calls)} real Draft calls ({f['bytes']:,} hidden bytes), control generation "
        f"tokens/stops {proof['tokens']}/20, round traces {proof['traces']}/20",
        flush=True,
    )
    return dict(hidden=f, calls=c.identity(trace), index=c.identity(index), control=proof)
