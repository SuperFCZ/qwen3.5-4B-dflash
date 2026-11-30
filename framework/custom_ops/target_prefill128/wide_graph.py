"""A 128-row Target body with wide projections and two ordered 64-row state transitions."""

import copy
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target_gate_up"))
from pair_graph import (
    DQ,
    MM,
    OP,
    c,
    dependency_order,
    dtype_shape,
    file_path,
    load_model,
    nd_desc,
    node_name,
    require,
    tensor_node,
)
from pair_kernel import custom_nodes

SECOND = "features_next64"
PAGE = 64
ROWS = 2 * PAGE


class Builder:
    def __init__(self, cls):
        self.cls = cls
        self.nodes = {}
        self.constants = {}

    def add(self, n):
        require(n.name not in self.nodes, "duplicate M128 node: " + n.name)
        self.nodes[n.name] = n
        return n.name + ":0"

    def op(self, name, kind, ins, outs):
        return self.add(tensor_node(self.cls, "pf128_" + name, kind, ins, outs))

    def const(self, value, dt=7):
        key = (tuple(value), dt)
        if key not in self.constants:
            a = np.array(value, dtype={5: "<i2", 7: "<i4", 8: "<i8"}[dt])
            index = len(self.constants)
            while "pf128_c" + str(index) in self.nodes:
                index += 1
            n = tensor_node(self.cls, "pf128_c" + str(index), "Const", [], [("y", dt, a.shape)])
            t = n.attr["value"].t
            t.desc.CopyFrom(n.output_desc[0])
            t.data = a.tobytes()
            self.constants[key] = self.add(n)
        return self.constants[key]

    def halves(self, stem, edge, dt, width=None):
        full = [1, ROWS] if width is None else [1, ROWS, width]
        half = [1, PAGE, *full[2:]]
        shape = self.const(half)
        return [
            self.op(
                f"{stem}_p{i}",
                "Slice",
                [
                    (edge, "x", dt, full),
                    (self.const([0, i * PAGE, *([0] if width is not None else [])]), "offsets", 7, [len(full)]),
                    (shape, "size", 7, [len(full)]),
                ],
                [("y", dt, half)],
            )
            for i in range(2)
        ]


def widen(model, abi, layers, panels, *, wide_gate=True):
    """Preserve per-page attention masks, recurrence, ref ordering and every public state."""
    (g,) = model.graph
    src = {n.name: n for n in g.op}
    (net,) = (n for n in g.op if n.type == "NetOutput")
    data = sorted((n for n in g.op if n.type in ("Data", "RefData")), key=lambda n: n.attr["index"].i)
    named = {s["name"]: n for s, n in zip(abi["inputs"], data, strict=True)}
    ports = {s["name"]: e for s, e in zip(abi["outputs"], net.input[: len(abi["outputs"])], strict=True)}
    controls = list(net.input[len(ports) :])
    require(
        len(src) == len(g.op)
        and list(ports)[:2] == ["prefill_head_input", "features"]
        and set(named) == {"input_ids", "start_position", "valid_rows", *list(ports)[2:]}
        and all(e.endswith(":-1") for e in controls),
        "unexpected split-Head Target ABI",
    )
    require(
        abi["inputs"][0] == dict(name="input_ids", dtype="int64", shape=[1, PAGE])
        and abi["outputs"][1]["shape"][:2] == [1, PAGE],
        "expected M64 source",
    )
    b = Builder(type(net))
    shared = {n.name for n in g.op if n.type in ("Const", "FileConstant", "Data", "RefData")}
    for name in shared:
        n = type(net)()
        n.CopyFrom(src[name])
        b.add(n)
    ids = named["input_ids"].name
    for d in (*b.nodes[ids].input_desc, *b.nodes[ids].output_desc):
        nd_desc(d, d.name, 8, [1, ROWS])
    left_ids, right_ids = b.halves("ids", ids + ":0", 8)
    start = named["start_position"].name + ":0"
    valid = named["valid_rows"].name + ":0"
    pos2 = b.op(
        "next_start", "Add", [(start, "x1", 8, [1]), (b.const([PAGE], 8), "x2", 8, [1])], [("y", 8, [1])]
    )
    len2 = b.op(
        "next_valid", "Sub", [(valid, "x1", 5, [1]), (b.const([PAGE], 5), "x2", 5, [1])], [("y", 5, [1])]
    )
    data_edges = [
        {ids + ":0": left_ids, valid: b.const([PAGE], 5)},
        {ids + ":0": right_ids, start: pos2, valid: len2},
    ]
    for state in list(ports)[2:]:
        data_edges[1][named[state].name + ":0"] = ports[state]

    def page_edge(e, page):
        if not e or e in data_edges[page]:
            return data_edges[page].get(e, e)
        return "pf_next_" + e if page and node_name(e) not in shared else e

    # The native cache writer can alias its reference. Finish the first attention
    # read before the second write on the same K/V cache in this graph.
    readers = {}
    for n in g.op:
        if n.type == "AdnFusedInferAttention":
            for e in n.input[1:3]:
                writer = node_name(e)
                require(src[writer].type == "CacheUpdate" and writer not in readers, "unexpected page writer")
                readers[writer] = n.name
    for n in g.op:
        if n.name in shared or n.name == net.name:
            continue
        for page in (0, 1):
            v = type(net)()
            v.CopyFrom(n)
            v.name = node_name(page_edge(n.name + ":0", page))
            v.input[:] = [page_edge(e, page) for e in n.input]
            if page and n.name in readers:
                v.input.append(readers[n.name] + ":-1")
            b.add(v)

    rewires, quantized, joins, wide_values = {}, {}, {}, {}

    def rowwise(e):
        # Gate -> SiLU -> multiply by Up -> down projection can stay at M128.
        # Only lift elementwise operations whose *every* input is already wide.
        if e in wide_values:
            return wide_values[e]
        n = src[node_name(e)]
        if (
            e != n.name + ":0"
            or n.type not in ("Cast", "Identity", "Swish", "Sigmoid", "Mul", "Muls")
            or not n.input
            or any(not x or x.endswith(":-1") for x in n.input)
            or len(n.input_desc) != len(n.input)
            or len(n.output_desc) != 1
            or n.output_desc[0].dtype not in (1, 2, 3)
        ):
            return None
        parents = [rowwise(x) for x in n.input]
        if any(x is None for x in parents) or len({x[2] for x in parents}) != 1:
            return None
        width = parents[0][2]
        v = type(net)()
        v.CopyFrom(n)
        v.name = "pf128_element_" + n.name
        for j, (edge, dtype, _) in enumerate(parents):
            v.input[j] = edge
            nd_desc(v.input_desc[j], v.input_desc[j].name, dtype, [1, ROWS, width])
        dt = v.output_desc[0].dtype
        nd_desc(v.output_desc[0], v.output_desc[0].name, dt, [1, ROWS, width])
        wide_values[e] = (b.add(v), dt, width)
        return wide_values[e]

    def wide_quant(dq_name, k):
        if dq_name in quantized:
            return quantized[dq_name]
        dq = src[dq_name]
        require(dq.type == DQ and len(dq.input) == 1 and len(dq.output_desc) == 2, "unexpected row quantizer")
        x = dq.input[0]
        direct = rowwise(x)
        if direct is not None:
            require(direct[1:] == (2, k), "different physical activation for " + dq_name)
            joined = direct[0]
        elif x not in joins:
            joined = b.op(
                "join_" + dq_name,
                "ConcatD",
                [(page_edge(x, i), f"x{i}", 2, [1, PAGE, k]) for i in (0, 1)],
                [("y", 2, [1, ROWS, k])],
            )
            cat = b.nodes[node_name(joined)]
            cat.attr["N"].i, cat.attr["concat_dim"].i = 2, 1
            joins[x] = (joined, k)
        else:
            joined, width = joins[x]
            require(width == k, "inconsistent shared activation width")
        n = type(net)()
        n.CopyFrom(dq)
        n.name = "pf128_" + dq_name
        n.input[0] = joined
        nd_desc(n.input_desc[0], n.input_desc[0].name, 2, [1, ROWS, k])
        nd_desc(n.output_desc[0], n.output_desc[0].name, 3, [1, ROWS, k])
        nd_desc(n.output_desc[1], n.output_desc[1].name, 1, [1, ROWS])
        b.add(n)
        flat = b.op(
            dq_name + "_scales",
            "Reshape",
            [(n.name + ":1", "x", 1, [1, ROWS]), (b.const([ROWS]), "shape", 7, [1])],
            [("y", 1, [ROWS])],
        )
        quantized[dq_name] = (n.name, node_name(flat))
        return quantized[dq_name]

    def publish(original, wide_name, widths):
        for j, width in enumerate(widths):
            wide_values[f"{original}:{j}"] = (f"{wide_name}:{j}", 2, width)
            split = b.halves(original + "_out" + str(j), f"{wide_name}:{j}", 2, width)
            for i in (0, 1):
                rewires[page_edge(f"{original}:{j}", i)] = split[i]
                rewires[page_edge(original + ":-1", i)] = wide_name + ":-1"

    by_name = {entry["fused"]: str(i) for i, entry in layers.items()}
    for n in g.op:
        if n.type == MM:
            require(len(n.input) == 6 and not any(n.input[3:5]), "unsupported optional W8 inputs: " + n.name)
            dt, (k, width) = dtype_shape(src[node_name(n.input[1])])
            dq = node_name(n.input[0])
            scales = src[node_name(n.input[5])]
            require(
                dt == 2 and scales.type == "Reshape" and scales.input[0] == dq + ":1", "different W8 scales"
            )
            q, sc = wide_quant(dq, k)
            v = type(net)()
            v.CopyFrom(n)
            v.name = "pf128_" + n.name
            v.input[0], v.input[5] = q + ":0", sc + ":0"
            nd_desc(v.input_desc[0], v.input_desc[0].name, 3, [1, ROWS, k])
            # Raw GE may omit the descriptors of the two empty optional inputs.
            require(len(v.input_desc) in (4, 6), "unexpected W8 input descriptor arity at " + n.name)
            nd_desc(v.input_desc[-1], v.input_desc[-1].name, 1, [ROWS])
            nd_desc(v.output_desc[0], v.output_desc[0].name, 2, [1, ROWS, width])
            b.add(v)
            publish(n.name, v.name, [width])
        elif n.type == OP and wide_gate:
            i = by_name[n.name]
            valid_scale = src[node_name(n.input[2])]
            dq = node_name(valid_scale.input[0])
            trans = src[node_name(n.input[0])]
            require(
                valid_scale.type == "Reshape"
                and valid_scale.input[0] == dq + ":1"
                and trans.type == "Transpose"
                and src[node_name(trans.input[0])].input[0] == dq + ":0",
                "unexpected packed Gate/Up operands",
            )
            q, sc = wide_quant(dq, 2560)
            branch = {
                "gate": dict(dq=q, rows=sc, scale=node_name(n.input[3])),
                "up": dict(scale=node_name(n.input[4])),
            }
            nodes, op = custom_nodes(type(net), branch, ROWS, panels[i]["path"], "pack128", "pf128_mlp_" + i)
            for v in nodes:
                b.add(v)
            publish(n.name, op, [9216, 9216])

    ab = copy.deepcopy(abi)
    ab["inputs"][0]["shape"][1] = ROWS
    ab["outputs"].append(dict(ab["outputs"][1], name=SECOND))
    output_edges = [page_edge(e, int(name != "features")) for name, e in ports.items()] + [
        page_edge(ports["features"], 1)
    ]
    end = type(net)()
    end.CopyFrom(net)
    end.input[:] = [*output_edges, *(page_edge(e, i) for i in (0, 1) for e in controls)]
    del end.input_desc[len(ports) :]
    end.input_desc.add().CopyFrom(net.input_desc[1])
    for attr in ("_input_name_key", "_input_name_value"):
        end.attr[attr].Clear()
    for key, idx in sorted((f"input{i}".encode(), i) for i in range(len(output_edges))):
        end.attr["_input_name_key"].list.s.append(key)
        end.attr["_input_name_value"].list.i.append(idx)
    end.attr["_input_name_key"].list.val_type = 1
    end.attr["_input_name_value"].list.val_type = 2
    b.add(end)
    ordered = dependency_order(b.nodes, [*(n.name for n in data), net.name], rewires)
    del g.op[:]
    for i, name in enumerate(ordered):
        v = g.op.add()
        v.CopyFrom(b.nodes[name])
        v.input[:] = [rewires.get(e, e) for e in v.input]
        v.id = i
    if g.output:
        g.output[:] = [rewires.get(e, e) for e in output_edges]
    return ab, dict(Counter(n.type for n in g.op))


def export(folder, desc, source, panels, *, wide_gate=True):
    model = load_model(desc, source["air"])
    if wide_gate:
        table = {n.name: n for n in model.graph[0].op}
        records = {v["path"]: v for v in source["payloads"]}
        for i, layer in source["layers"].items():
            fused = table[layer["fused"]]
            weight = file_path(table[node_name(fused.input[1])])
            # An N256 panel holds consecutive N128 halves for every K32 group.
            large = np.memmap(c.verify(records[str(weight)]), dtype=np.int8, mode="r").reshape(
                72, 80, 16, 16, 32
            )
            small = np.memmap(c.verify(panels[str(i)]), dtype=np.int8, mode="r").reshape(144, 80, 8, 16, 32)
            require(
                np.array_equal(large[:, :, :8], small[::2]) and np.array_equal(large[:, :, 8:], small[1::2]),
                f"Gate/Up M64 and M128 weight carriers differ at layer {i}",
            )
    abi, counts = widen(model, source["abi"], source["layers"], panels, wide_gate=wide_gate)
    require(
        counts[MM] == 184
        and counts[OP] == (32 if wide_gate else 64)
        and counts["CacheUpdate"] == 32
        and counts["ChunkGatedDeltaRule"] == 48
        and counts["AdnFusedInferAttention"] == 16,
        "incomplete 32-layer two-page graph: " + str(counts),
    )
    payloads = {p["path"]: p for p in [*source["payloads"], *panels.values()]}
    used = {str(file_path(n)) for n in model.graph[0].op if n.type == "FileConstant"}
    path = folder / "target_prefill128.air"
    path.write_bytes(model.SerializeToString(deterministic=True))
    print(
        "Target 128-row AIR:",
        {k: counts[k] for k in (DQ, MM, OP, "CacheUpdate", "ChunkGatedDeltaRule")},
        flush=True,
    )
    return dict(air=c.identity(path), abi=abi, payloads=[payloads[f] for f in sorted(used)], counts=counts)
