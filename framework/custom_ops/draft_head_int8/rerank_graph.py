"""Select an exact finite-logit vocabulary shortlist on device, then rescore its original FP16 table rows."""

import numpy as np

from head_graph import Head, c, file_path, finish, nd_desc, node_name, require, shape, spec, tensor_node

TOP = 8
TILE = 256


def group_width(count):
    require(count in (8, 16), "expected 8 or 16 vocabulary candidates")
    # The stable selector represents priority indices through 2048 exactly in FP16.
    return TOP * TILE // count


class Rerank(Head):
    def __init__(self, *args, selection="topk", count=TOP):
        super().__init__(*args)
        require(selection in ("topk", "argmax"), "unknown shortlist implementation")
        self.selection = selection
        self.count = count
        self.tile = group_width(count)

    def literal(self, name, array):
        a = np.asarray(array, dtype="<f2")
        edge = self.add("rr_" + name, "Const", [], [("y", 2, list(a.shape))])
        node = self.nodes[-1]
        node.attr["value"].t.desc.CopyFrom(node.output_desc[0])
        node.attr["value"].t.data = a.tobytes()
        return edge

    def cast(self, name, a, dt):
        return self.add(
            "rr_" + name,
            "Cast",
            [("x", a)],
            [("y", dt, self.outputs[a][1])],
            {"dst_type": ("i", {1: 0, 2: 1, 7: 3}[dt])},
        )

    def binary(self, name, kind, a, b, dt, dims):
        return self.add("rr_" + name, kind, [("x1", a), ("x2", b)], [("y", dt, dims)])

    def where(self, name, condition, a, b, dt, dims):
        return self.add(
            "rr_" + name, "SelectV2", [("condition", condition), ("x1", a), ("x2", b)], [("y", dt, dims)]
        )

    def reduce_last(self, name, kind, a, keep=False):
        dt, dims = self.outputs[a]
        axis = self.ints("rr_" + name + "_axis", [len(dims) - 1])
        result = [*dims[:-1], 1] if keep else dims[:-1]
        return self.add(
            "rr_" + name, kind, [("x", a), ("axes", axis)], [("y", dt, result)], {"keep_dims": ("b", keep)}
        )

    def gather(self, name, table, indices, axis, dims):
        dim = self.ints("rr_" + name + "_axis", axis)
        return self.add(
            "rr_" + name,
            "GatherV2",
            [("x", table), ("indices", indices), ("axis", dim)],
            [("y", self.outputs[table][0], dims)],
            {"batch_dims": ("i", 0)},
        )

    def top(self, name, a):
        if self.selection == "argmax":
            return self.repeated_max(name, a)
        k = self.ints("rr_" + name + "_k", self.count)
        dt, dims = self.outputs[a]
        dst = [*dims[:-1], self.count]
        e = self.add(
            "rr_" + name,
            "TopKV2",
            [("x", a), ("k", k)],
            [("values", dt, dst), ("indices", 7, dst)],
            {"sorted": ("b", True), "dim": ("i", -1), "largest": ("b", True)},
        )
        return e, e[:-1] + "1"

    def repeated_max(self, name, a):
        _, dims = self.outputs[a]
        r, width = dims
        axis = self.ints("rr_" + name + "_axis", 1)
        pos = self.ints("rr_" + name + "_pos", np.arange(width, dtype=np.int32)[None])
        floor = self.literal(name + "_disabled", -np.inf)
        current = a
        picks = []
        for i in range(self.count):
            tag = name + "_" + str(i)
            e = self.add(
                "rr_" + tag,
                "ArgMaxV2",
                [("x", current), ("dimension", axis)],
                [("y", 7, [r])],
                {"dtype": ("dt", 3)},
            )
            e = self.reshape("rr_" + tag + "_column", e, [r, 1])
            picks.append(("x" + str(i), e))
            if i + 1 < self.count:
                hit = self.binary(tag + "_hit", "Equal", e, pos, 11, dims)
                current = self.where(tag + "_drop", hit, floor, current, 2, dims)
        ids = self.add(
            "rr_" + name + "_join",
            "ConcatD",
            picks,
            [("y", 7, [r, self.count])],
            {"N": ("i", self.count), "concat_dim": ("i", 1)},
        )
        values = self.add(
            "rr_" + name + "_read",
            "GatherElements",
            [("x", a), ("index", ids)],
            [("y", 2, [r, self.count])],
            {"dim": ("i", 1)},
        )
        return values, ids

    def best_indices(self, name, a):
        # Use the cutoff *value* only. The second TopK sees unique integer priorities
        # at every eligible index, even when the first TopK arbitrarily breaks ties.
        _, dims = self.outputs[a]
        rows, width = dims
        require(self.count <= width <= 2048, "half must exactly represent each tie-break priority")
        if self.selection == "argmax":
            return self.repeated_max(name, a)[1]
        values, _ = self.top(name + "_values", a)
        cutoff = self.gather(
            name + "_cut", values, self.ints("rr_" + name + "_last", [self.count - 1]), 1, [rows, 1]
        )
        high = self.binary(name + "_above", "Greater", a, cutoff, 11, dims)
        tied = self.binary(name + "_equal", "Equal", a, cutoff, 11, dims)
        pos = np.arange(width, dtype=np.int32)[None, :]
        lower = self.where(
            name + "_tied_key",
            tied,
            self.literal(name + "_order", -pos),
            self.literal(name + "_floor", -width),
            2,
            dims,
        )
        key = self.where(name + "_key", high, self.literal(name + "_high_order", width - pos), lower, 2, dims)
        return self.top(name + "_indices", key)[1]

    def shortlist(self, logits, tile=None):
        tile = self.tile if tile is None else tile
        r, n = self.rows, self.n
        require(n % tile == 0, "incomplete vocabulary tile")
        groups = n // tile
        tiles = self.reshape("rr_tiles", logits, [r, groups, tile])
        peaks = self.reduce_last("peaks", "ReduceMax", tiles)
        chosen_groups = self.best_indices("groups", peaks)
        # In this order the relative position in the union has the same ordering as the absolute token ID.
        gf = self.cast("group_fp16", chosen_groups, 2)
        neg = self.add("rr_neg_groups", "Neg", [("x", gf)], [("y", 2, [r, self.count])])
        ordered, _ = self.top("order_groups", neg)
        ordered = self.add("rr_pos_groups", "Neg", [("x", ordered)], [("y", 2, [r, self.count])])
        ordered = self.cast("group_ids", ordered, 7)
        row = np.arange(r, dtype=np.int32)[:, None]
        flat_groups = self.binary(
            "group_offsets", "Add", ordered, self.ints("rr_group_base", row * groups), 7, [r, self.count]
        )
        flat = self.reshape("rr_flat_tiles", logits, [r * groups, tile])
        pool = self.gather("read_tiles", flat, flat_groups, 0, [r, self.count, tile])
        pool = self.reshape("rr_pool", pool, [r, self.count * tile])
        slots = self.best_indices("tokens", pool)
        bases = self.binary(
            "token_offsets", "Mul", ordered, self.ints("rr_tile_width", tile), 7, [r, self.count]
        )
        bases = self.reshape("rr_token_base", bases, [r, self.count, 1])
        ids = self.binary(
            "abs_ids",
            "Add",
            bases,
            self.ints("rr_lane", np.arange(tile, dtype=np.int32)),
            7,
            [r, self.count, tile],
        )
        ids = self.reshape("rr_id_table", ids, [r * self.count * tile])
        slots = self.binary(
            "row_slots", "Add", slots, self.ints("rr_pool_base", row * self.count * tile), 7, [r, self.count]
        )
        return self.gather("shortlist", ids, slots, 0, [r, self.count])

    def winner(self, ids, table, method):
        r, k = self.rows, self.k
        w = self.gather("weight_rows", table, ids, 0, [r, self.count, k])
        if method == "cube":
            # Preserve the original MatMul's M and K. Each of its 15 rows takes
            # its own shortlisted columns from the shared small result.
            w = self.reshape("rr_cube_w", w, [r * self.count, k])
            y = self.add(
                "rr_cube",
                "MatMul",
                [("x1", self.root), ("x2", w)],
                [("y", 2, [r, r * self.count])],
                {"transpose_x1": ("b", False), "transpose_x2": ("b", True)},
            )
            y = self.reshape("rr_cube_rows", y, [r * r, self.count])
            diag = self.ints("rr_diag", np.arange(r, dtype=np.int32) * (r + 1))
            scores = self.gather("diagonal", y, diag, 0, [r, self.count])
        else:
            require(method == "vector", "unknown FP16 rescore")
            x = self.reshape("rr_vector_x", self.cast("x_fp32", self.root, 1), [r, 1, k])
            prod = self.binary("products", "Mul", x, self.cast("w_fp32", w, 1), 1, [r, self.count, k])
            scores = self.cast("fp16_scores", self.reduce_last("sum", "ReduceSum", prod), 2)
        best = self.reduce_last("max_score", "ReduceMax", scores, True)
        eq = self.binary("wins", "Equal", scores, best, 11, [r, self.count])
        finalists = self.where("winning_ids", eq, ids, self.ints("rr_outside", self.n), 7, [r, self.count])
        return self.reshape("rr_winner", self.reduce_last("lowest_id", "ReduceMin", finalists), [1, r])


def selector_model(source, rows, n, tile=None, selection="topk", count=TOP):
    model = type(source)(
        name="draft_head_shortlist", version=source.version, custom_version=source.custom_version
    )
    g = model.graph.add(name=model.name)
    cls = type(source.graph[0].op[0])
    data = tensor_node(cls, "logits", "Data", [("", "x", 2, [rows, n])], [("y", 2, [rows, n])])
    data.attr["index"].i = 0
    g.op.add().CopyFrom(data)
    g.input.append("logits:0")
    b = Rerank(cls, "logits:0", rows, n, n, selection=selection, count=count)
    ids = b.shortlist("logits:0", tile)
    # The archived guarded replay runner accepts INT64 token ports.
    ids = b.add("rr_probe_ids", "Cast", [("x", ids)], [("y", 8, [rows, count])], {"dst_type": ("i", 9)})
    g.op.extend(b.nodes)
    net = g.op.add(name="NetOutput", type="NetOutput")
    net.input.append(ids)
    nd_desc(net.input_desc.add(), "shortlist", 8, [rows, count])
    g.output.append(ids)
    finish(net)
    for i, op in enumerate(g.op):
        op.id = i
    return model, dict(
        inputs=[spec("logits", "float16", [rows, n])], outputs=[spec("shortlist", "int64", [rows, count])]
    )


def replace_argmax(model, fp16, method, *, integrated, selection="topk", tile=None, count=TOP):
    g = model.graph[0]
    table = {v.name: v for v in g.op}
    (arg,) = (
        v
        for v in g.op
        if v.type == "ArgMaxV2" and len(shape(v.input_desc[0])) == 3 and shape(v.input_desc[0])[-1] == 248320
    )
    batch, r, n = shape(arg.input_desc[0])
    view = table[node_name(arg.input[0])]
    logits = view.input[0]
    repeat = table["draft_head_quant_repeat_first"]
    hidden = repeat.input[0]
    k = shape(repeat.input_desc[0])[1]
    require(
        (batch, r, k, n) == (1, 15, 2560, 248320)
        and view.type == "Reshape"
        and shape(view.input_desc[0]) == [r, n]
        and table[node_name(logits)].type == "Slice"
        and shape(arg.output_desc[0]) == [1, r]
        and arg.output_desc[0].dtype == 7,
        "different native W8A8 Head output",
    )
    b = Rerank(type(arg), hidden, r, k, n, selection=selection, count=count)
    b.outputs[logits] = (2, [r, n])
    if integrated:
        embed = table["target_embedding"]
        path = file_path(embed)
        require(
            list(embed.attr["shape"].list.i) == [n, k]
            and embed.attr["dtype"].dt == 1
            and c.sha(path) == fp16["sha256"],
            "the bound FP16 embedding differs from the original Head table",
        )
        weight = embed.name + ":0"
        b.outputs[weight] = (2, [n, k])
    else:
        weight = b.file("rr_fp16_table", c.verify(fp16), 2, [n, k])
    ids = b.shortlist(logits, tile)
    b.winner(ids, weight, method)
    require(not (set(table) & {x.name for x in b.nodes}), "rerank node name collision")
    b.nodes[-1].name = arg.name
    idx = next(i for i, v in enumerate(g.op) if v.name == arg.name)
    del g.op[idx]
    for j, v in enumerate(b.nodes):
        g.op.insert(idx + j, v)
    for i, v in enumerate(g.op):
        v.id = i
