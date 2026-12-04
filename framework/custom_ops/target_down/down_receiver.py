"""Bind the measured FP16-Head four-gear receiver and its black-box graph replays."""

# ruff: noqa: E402
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import sys

from down_graph import HERE, MM, OP, DQ, K, N, c, load_model, node_name, require

sys.path.insert(0, str(HERE.parent / "target_prefill_shared"))
from four_measure import ROLES, identities
from experiment import Stages
from experiment128 import large_om_nodes
from c_profile_graph import read_om_json
from conv_window_check import archived
from targets import receiver_env


def receipt(out, root, name):
    return Stages(out, root).completed(name)


def graph_bindings(plan):
    lines = [shlex.split(s) for s in c.verify(plan).read_text().splitlines()]
    roles = {}
    for i, v in enumerate(lines):
        if v[:1] == ["graph"]:
            roles[v[1]] = tuple(v[2:])
            if v[1] == "draft":
                static = lines[i + 1]
                require(static[0] == "static_gear64", "missing companion Draft")
                roles["draft_static64"] = tuple(static[1:])
    return roles


def receiver(out, root):
    base = c.read(root / "result.json")
    require(
        base["status"] == "MEASURED_FOUR_SHARED"
        and base["prefix_matched"]
        and base["matches"]["archive/all"] == dict(tokens=60, traces=60),
        "use the measured FP16-Head four-gear plan",
    )
    plan = base["plans"]["all"]
    bound = graph_bindings(plan)
    w512 = c.verify(base["baseline"]).parent
    dual = c.verify(base["shared_pair"]).parent
    desc = c.identity(w512 / "cann-ge.desc")
    # Public receipts and paths of the packages selected by the baseline. Treat registered ops as black boxes.
    binding = receipt(out, w512, "atc")["contract"]["inputs"][2]
    sources, models, providers = {}, {}, {}
    for g, role in ROLES.items():
        m = int(g)
        rec = receipt(out, root if m <= 128 else dual, "external-M" + g)
        src, schema, compiler, provider, _ = rec["contract"]["inputs"]
        model = rec["result"]
        require(
            schema["sha256"] == desc["sha256"]
            and bound[role] == (model["om"]["path"], model["om"]["sha256"])
            and src["abi"] == model["abi"]
            and model["weights"],
            "wrong shared body M" + g,
        )
        sources[m], models[m], providers[m] = src, model, provider
        if m == 64:
            atc = compiler
        require(compiler == atc, "different ATC between measured gears")
    vt = Path(bound["target_verify"][0]).parents[1]
    vr = receipt(out, vt, "atc-verify")
    sources[16] = receipt(out, vt, "air-verify")["result"]
    models[16] = vr["result"]
    providers[16] = vr["contract"]["inputs"][4]
    require(
        bound["target_verify"] == (models[16]["om"]["path"], models[16]["om"]["sha256"]), "wrong Verify model"
    )
    for g, role in (("16", "draft"), ("64", "draft_static64")):
        path, sha = bound[role]
        home = Path(path).parents[1]
        audit = receipt(out, home, "audit-c" + g)["result"]
        require((audit["om"]["path"], audit["om"]["sha256"]) == (path, sha), "different measured Draft " + g)
        graph = load_model(desc, receipt(out, home, "air-c" + g)["result"]["air"]).graph[0]
        by_name = {n.name: n for n in graph.op}
        head = [
            n
            for n in graph.op
            if n.type in ("MatMul", "MatMulV2")
            and len(n.input) >= 2
            and by_name[node_name(n.input[1])].type == "FileConstant"
            and list(by_name[node_name(n.input[1])].attr["shape"].list.i) == [248320, 2560]
            and by_name[node_name(n.input[1])].attr["dtype"].dt == 1
            and n.attr["transpose_x2"].b
            and n.output_desc[0].dtype == 2
        ]
        require(len(head) == 1, "expected the original FP16 full-vocabulary Draft Head at C" + g)
        del graph, by_name, head
    small = receipt(out, root, "small-blocks")["result"]
    spec = c.read(c.verify(small["raw"]).parent / "spec.json")
    large = receipt(out, dual, "archive")["result"]
    cases = {m: {} for m in models}
    for name, z in {**spec["cases"], **large["cases"]}.items():
        cases[int(z["gear"])][name] = z
    for length, key in ((16, "check-first-verify"), (1, "check-verify-1"), (3, "check-verify-3")):
        res = receipt(out, vt, key)["result"]
        require(res["matched"], "different Verify reference")
        case = archived(c.verify(res["execution"]).parents[1], models[16]["abi"])
        cases[16]["commit" + str(length)] = dict(case, timed=length == 16)
    timed = {}
    for m, group in cases.items():
        require(
            group
            and all(
                set(v["golden"]) == {s["name"] for s in models[m]["abi"]["outputs"]} for v in group.values()
            ),
            f"missing full frozen outputs at M{m}",
        )
        timed[m] = next(k for k, v in group.items() if v["timed"])
    baseline = receipt(out, root, "generation-all")["result"]
    history = receipt(out, root, "mixed-inputs")["result"]
    require(
        baseline["index"] == base["runs"]["all"]["index"]
        and [p["id"] for p in history["prompts"]] == base["order"],
        "wrong 20-prompt control",
    )
    env = receiver_env(
        Path(os.environ["CANN_ROOT"]),
        os.environ,
        [Path(v) for v in dict.fromkeys([providers[m] for m in (512, 256, 128, 64)] + binding["order"])],
    )
    return dict(
        plan=plan,
        control=baseline,
        history=history,
        runner=base["runner"],
        sources=sources,
        models=models,
        desc=desc,
        atc=atc,
        providers=providers,
        env=env,
        cases=cases,
        timed=timed,
        bridge=receipt(out, dual, "bridge")["result"],
        replay=receipt(out, w512, "timed-replay-runner")["result"],
        workspace=base["runs"]["all"]["memory"]["workspace"],
    )


def write_plan(d, a, chosen):
    lines = c.verify(a["plan"]).read_text().splitlines()
    prefill = {g: chosen[int(g)] for g in ROLES}
    registry, inventory = identities(prefill)
    for m, model in chosen.items():
        old = a["models"][m]
        require(old["abi"] == model["abi"], "different public ABI at M" + str(m))
        role = ROLES[str(m)] if m != 16 else "target_verify"
        (i,) = (i for i, s in enumerate(lines) if shlex.split(s)[:2] == ["graph", role])
        require(shlex.split(lines[i])[2:] == [old["om"]["path"], old["om"]["sha256"]], "different control OM")
        if old["om"] == model["om"]:
            continue
        lines[i] = f"graph {role} " + json.dumps(str(c.verify(model["om"]))) + " " + model["om"]["sha256"]
        if m != 16:
            end = lines.index("end", i)
            first = next(j for j in range(i + 1, end) if lines[j].startswith("W "))
            before = {tuple(shlex.split(s)[1::2]) for s in lines[first:end]}
            require(
                before == {(v["name"], v["sha256"]) for v in old["weights"]},
                "different external weight bindings",
            )
            lines[first:end] = [
                "W "
                + json.dumps(v["name"])
                + " "
                + json.dumps(registry[v["sha256"]]["path"])
                + f" {v['sha256']} {v['bytes']}"
                for v in sorted(model["weights"], key=lambda v: v["name"])
            ]
    path = d / "fp16-draft-target-down.plan"
    path.write_text("\n".join([*lines, ""]))
    plan = c.identity(path)
    before, after = graph_bindings(a["plan"]), graph_bindings(plan)
    for role in ("draft", "draft_static64", "draft_context64", "target_prefill_head"):
        require(before[role] == after[role], "unrelated graph changed: " + role)
    return dict(plan=plan, inventory=inventory)


FAMILIES = {
    DQ,
    MM,
    OP,
    "TargetGateUpPanel",
    "TargetGateUpQuad",
    "TargetGateUpStream",
    "ChunkGatedDeltaRule",
    "AdnRmsNorm",
    "AdnFusedInferAttention",
    "CacheUpdate",
}


def inventory(record):
    dump = c.verify(record["dump"])
    nodes = large_om_nodes(dump, FAMILIES) if dump.stat().st_size > 256 * 1024**2 else read_om_json(dump)
    result = {}
    for n in nodes:
        if n["type"] not in FAMILIES:
            continue
        attrs = {v["key"]: v.get("value", {}).get("s") for v in n["attributes"]}
        dims = [tuple(map(int, (x.get("shape") or {}).get("dim", []))) for x in n["input_desc"]]
        require(n["name"] not in result, "duplicate compiled task name: " + n["name"])
        outputs = [tuple(map(int, (x.get("shape") or {}).get("dim", []))) for x in n["output_desc"]]
        result[n["name"]] = dict(
            type=n["type"],
            engine=attrs.get("_ge_attr_op_kernel_lib_name"),
            provider=attrs.get("custom_op_file_path"),
            dims=dims,
            outputs=outputs,
        )
    return result


def projection_names(nodes):
    return {
        k: v["type"]
        for k, v in nodes.items()
        if v["type"] == OP
        or (
            v["type"] == MM
            and len(v["dims"]) >= 2
            and (
                v["dims"][1] == (K, N)
                or (v["dims"][0][-1:] == (K,) and v["outputs"] and v["outputs"][0][-1:] == (N,))
            )
        )
    }


def check_compiled(before, after, mode, rows, *, full, pkg=None):
    layers = 32 if full else 1
    a, b = inventory(before), inventory(after)
    old, new = projection_names(a), projection_names(b)
    require(len(old) == layers and set(old.values()) == {MM}, "original Down inventory missing")
    count = layers * rows // int(mode[4:]) if mode.startswith("rows") else layers
    kind = OP if mode in ("gm128", "gm160", "resident64", "packed32x64", "packed64x32") else MM
    require(
        len(new) == count
        and set(new.values()) == {kind}
        and all(b[k]["engine"] == "AIcoreEngine" for k in new),
        "wrong compiled Down count, kind or engine: " + str(Counter(new.values())),
    )
    if kind == OP:
        require(
            all(not b[k]["provider"] or Path(b[k]["provider"]).resolve() == Path(pkg).resolve() for k in new),
            "different custom Down registration",
        )

    def others(tab, excluded):
        return Counter((v["type"], v["engine"], v["provider"]) for k, v in tab.items() if k not in excluded)

    require(others(a, old) == others(b, new), "other Target compute/provider inventory changed")
    return new
