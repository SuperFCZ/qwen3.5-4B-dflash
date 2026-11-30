"""Install the measured Gate/Up pair in every MLP of one deployed Target AIR."""

from pair_graph import MM, OP, c, dependency_order, file_path, load_model, node_name, pairs, require
from pair_kernel import VARIANTS, custom_nodes, pack


def payload_index(source):
    return {r["path"]: r for r in source["payloads"]}


def pack_layers(folder, desc, source, winner):
    model = load_model(desc, source["air"])
    (graph,) = model.graph
    table = {n.name: n for n in graph.op}
    payloads = payload_index(source)
    panels = {}
    for i, pair in sorted(pairs(graph).items()):
        weights = {}
        for branch, proj in pair.items():
            weight = file_path(table[proj["weight"]])
            scale = file_path(table[proj["scale"]])
            require(scale.name == f"body_layers_{i}_mlp_{branch}_proj_scale", f"wrong scale at {weight}")
            weights[branch] = {k: payloads[str(p)] for k, p in (("weight", weight), ("scale", scale))}
        if i == 0:
            require(weights == winner["weights"], "measured Gate/Up weights or scales differ at layer 0")
            c.verify_tree(weights)
            c.verify(winner["packed"])
            panels[str(i)] = winner["packed"]
        else:
            layer = folder / f"layer-{i}"
            layer.mkdir()
            panels[str(i)] = pack(layer, weights, winner["layouts"], VARIANTS[winner["name"]][0])
    return panels


def rewrite(model, abi, panels, variant):
    (graph,) = model.graph
    original = list(graph.op)
    table = {n.name: n for n in original}
    (net,) = (n for n in original if n.type == "NetOutput")
    (rows,) = (v["shape"][1] for v in abi["inputs"] if v["name"] == "input_ids")
    branches = pairs(graph)
    require(
        rows in (16, 64) and len(table) == len(original) and set(panels) == set(map(str, branches)),
        "different Target gear, duplicate nodes, or missing weight panels",
    )
    # Keep all unrelated ops, including disconnected side effects. Only the two
    # matmuls and their now-unused private inputs are eligible for pruning.
    prune, rewires, layers = set(), {}, {}
    next_id = max(n.id for n in original) + 1
    for i, branch in sorted(branches.items()):
        prefix = f"target_mlp_l{i}"
        new, name = custom_nodes(type(net), branch, rows, panels[str(i)]["path"], variant, prefix)
        for n in new:
            require(n.name not in table, "new Gate/Up node name collision: " + n.name)
            n.id = next_id
            next_id += 1
            table[n.name] = n
        for port, kind in enumerate(("gate", "up")):
            p = branch[kind]
            mm = table[p["mm"]]
            require(len(mm.output_desc) == 1 and mm.output_desc[0].dtype == 2, "expected one FP16 projection")
            rewires[mm.name + ":0"] = f"{name}:{port}"
            rewires[mm.name + ":-1"] = name + ":-1"
            prune.update((mm.name, p["weight"]))
        up = branch["up"]
        if up["dq"] != branch["gate"]["dq"]:
            for port in (":0", ":1", ":-1"):
                rewires[up["dq"] + port] = branch["gate"]["dq"] + port
        prune.update((up["dq"], up["rows"]))
        prune.update(node_name(e) for e in table[up["rows"]].input if e and table[node_name(e)].type == "Const")
        layers[str(i)] = dict(gate=branch["gate"]["mm"], up=up["mm"], fused=name)

    graph.output[:] = [rewires.get(e, e) for e in graph.output]
    roots = [n.name for n in original if n.name not in prune]
    roots.extend(node_name(e) for e in [*graph.input, *graph.output] if e)
    ordered = dependency_order(table, roots, rewires)
    kept = set(ordered)
    for entry in layers.values():
        require(entry["fused"] in kept and not {entry["gate"], entry["up"]} & kept, "incomplete MLP rewrite")
    for name in ordered:
        n = table[name]
        for j, e in enumerate(n.input):
            if e in rewires:
                n.input[j] = rewires[e]
    del graph.op[:]
    graph.op.extend(table[name] for name in ordered)
    require(
        sum(n.type == OP for n in graph.op) == 32
        and sum(n.type == MM for n in original) - sum(n.type == MM for n in graph.op) == 64,
        "expected 64 native projections to become 32 dual-output projections",
    )
    return layers


def export(folder, desc, source, panels, variant):
    model = load_model(desc, source["air"])
    layers = rewrite(model, source["abi"], panels, variant)
    records = payload_index(source)
    records.update((p["path"], p) for p in panels.values())
    files = {str(file_path(n)) for n in model.graph[0].op if n.type == "FileConstant"}
    path = folder / "target.air"
    path.write_bytes(model.SerializeToString(deterministic=True))
    return dict(
        air=c.identity(path), abi=source["abi"], payloads=[records[f] for f in sorted(files)], layers=layers
    )
