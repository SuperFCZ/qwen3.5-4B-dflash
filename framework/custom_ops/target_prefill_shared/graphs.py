"""Preserve each measured graph while assigning identifiable immutable weight payloads."""

import math
import mmap
import os
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target_prefill128"))
from wide_graph import c, dtype_shape, file_path, load_model, nd_desc, require
from package import command

# FileConstant.dtype uses GE's DataType attribute. A TensorDescriptor uses the GE protobuf enum.
TYPES = {
    0: ("float32", 1),
    1: ("float16", 2),
    2: ("int8", 3),
    3: ("int32", 7),
    4: ("uint8", 4),
    6: ("int16", 5),
    7: ("uint16", 6),
    8: ("uint32", 9),
    9: ("int64", 8),
    10: ("uint64", 10),
    11: ("float64", 12),
    12: ("bool", 11),
}


def emit(folder, desc, source, method):
    model = load_model(desc, source["air"])
    (graph,) = model.graph
    original_inputs = sorted(
        (n for n in graph.op if n.type in ("Data", "RefData")), key=lambda n: n.attr["index"].i
    )
    require(len(original_inputs) == len(source["abi"]["inputs"]), "unexpected original input count")
    records = {str(c.verify(r)): r for r in source["payloads"]}
    aliases = folder / "payloads"
    aliases.mkdir()
    extra, files = [], {}
    if method == "inputs":
        del graph.input[:]
        graph.input.extend(n.name + ":0" for n in original_inputs)
    for node in graph.op:
        if node.type != "FileConstant":
            continue
        path = file_path(node).resolve(strict=True)
        rec = records[str(path)]
        if method == "external":
            # Previously, all 32 layers used a different directory containing a file named gate-up.i8.
            # GE looks up external allocations by basename. Give different contents different names.
            alias = "q35w_" + rec["sha256"]
            link = aliases / alias
            if alias not in files:
                link.symlink_to(path)
                files[alias] = dict(rec, name=alias)
            node.attr["file_path"].s = os.fsencode(link)
        else:
            require(method == "inputs", "unknown weight binding")
            dt, shape = dtype_shape(node)
            require(dt in TYPES and all(d > 0 for d in shape), "unsupported weight type or shape: " + node.name)
            dtype, proto = TYPES[dt]
            size = math.prod(shape) * np.dtype(dtype).itemsize
            offset = node.attr["offset"].i if "offset" in node.attr else 0
            require(offset >= 0 and offset + size <= rec["bytes"], "invalid weight range: " + node.name)
            if offset or size != rec["bytes"]:
                # Keep an immutable reference to exactly the view consumed by this tensor.
                view = aliases / f"{rec['sha256']}-{offset}-{size}"
                if not view.exists():
                    with path.open("rb") as f, view.open("xb") as out:
                        f.seek(offset)
                        remaining = size
                        while remaining:
                            chunk = f.read(min(8 * 1024**2, remaining))
                            require(chunk, "truncated weight slice")
                            out.write(chunk)
                            remaining -= len(chunk)
                rec = c.identity(view)
            require(
                node.output_desc[0].layout in ("", "ND", "NCHW"),
                "unsupported external port layout: " + node.name,
            )
            name, index, node_id = node.name, len(original_inputs) + len(extra), node.id
            # Preserve every consumer edge (including controls) and the existing public ports.
            node.Clear()
            node.name, node.type, node.id = name, "Data", node_id
            node.input.append("")
            node.attr["index"].i = index
            nd_desc(node.input_desc.add(), "x", proto, shape)
            nd_desc(node.output_desc.add(), "y", proto, shape)
            graph.input.append(name + ":0")
            extra.append(dict(rec, name=name, dtype=dtype, shape=list(shape)))
    require(extra or files, "AIR has no bound FileConstants")
    air = folder / "prefill.air"
    air.write_bytes(model.SerializeToString(deterministic=True))
    return dict(air=c.identity(air), abi=source["abi"], weights=extra or list(files.values()))


def final_files(folder, dump, declared):
    # ATC may write new files or retain references to the source FileConstants. Bind only names
    # present in its weight artifacts or compiled metadata. Never scan vendor implementation files.
    by_name = {}
    for base in (folder / "weight", folder / "model" / "weight"):
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.stat().st_size:
                    r = dict(c.identity(path), name=path.name)
                    old = by_name.get(path.name)
                    require(
                        not old or old["sha256"] == r["sha256"], "ambiguous compiled basename: " + path.name
                    )
                    by_name[path.name] = r
    original = {r["name"]: r for r in declared}
    with Path(dump).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        names = {m[0].decode() for m in re.finditer(rb"q35w_[0-9a-f]{64}", mm)}
    for name in sorted(names & original.keys()):
        r = original[name]
        require(name not in by_name or by_name[name]["sha256"] == r["sha256"], "conflicting compiled payload")
        by_name.setdefault(name, r)
    return list(by_name.values())


def compile_graph(folder, desc, source, method, atc, env):
    graph = emit(folder, desc, source, method)
    cache = folder / "cache"
    cache.mkdir()
    active = dict(env, ASCEND_CACHE_PATH=str(cache), ASCEND_WORK_PATH=str(folder))
    prefix = folder / "model"
    args = [
        atc,
        "--mode=0",
        "--framework=1",
        "--model=" + graph["air"]["path"],
        "--output=" + str(prefix),
        "--soc_version=Ascend310P3",
        "--precision_mode=must_keep_origin_dtype",
    ]
    if method == "external":
        args.append("--external_weight=1")
    c.write(folder / "command.json", list(map(str, args)))
    command(args, folder / "atc.log", active, folder)
    om = c.identity(prefix.with_suffix(".om"))
    dump = folder / "compiled.json"
    command(
        [atc, "--mode=1", "--om=" + om["path"], "--json=" + str(dump)], folder / "inspect.log", active, folder
    )
    weights = final_files(folder, dump, graph["weights"]) if method == "external" else graph["weights"]
    unique = {(r["sha256"], r["bytes"]) for r in weights}
    print(
        f"{method}: OM {om['bytes']:,} bytes, {len(weights)} weight names, "
        f"{sum(size for _, size in unique):,} unique bytes",
        flush=True,
    )
    return dict(air=graph["air"], om=om, dump=c.identity(dump), abi=graph["abi"], weights=weights)


def shared_bytes(models, key="weights"):
    sets = [{(r["sha256"], r["bytes"]) for r in m[key]} for m in models.values()]
    require(len(sets) == 2, "pair of gears required")
    return sum(size for _, size in sets[0] & sets[1])
