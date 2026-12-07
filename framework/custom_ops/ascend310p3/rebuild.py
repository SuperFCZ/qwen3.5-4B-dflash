"""Compile the four rewritten graphs, retaining the other five receiver OMs and their bindings."""

import json
import mmap
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from assets import HERE, checked, read, require, sha
from ge import file_path, model_type


def execute(argv, folder, env, log):
    with (folder / log).open("x") as output:
        result = subprocess.run(argv, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"{argv[0]} exited {result.returncode}; see {folder / log}")


def externalize(model, folder, memo):
    aliases = folder / "payloads"
    aliases.mkdir()
    declared = {}
    for node in model.graph[0].op:
        if node.type != "FileConstant":
            continue
        src = file_path(node).resolve(strict=True)
        if src not in memo:
            memo[src] = sha(src)
        name = "q35w_" + memo[src]
        link = aliases / name
        if name not in declared:
            link.symlink_to(src)
            declared[name] = (src, memo[src], src.stat().st_size)
        node.attr["file_path"].s = os.fsencode(link)
    require(declared, "missing external weights")
    return declared


def compiled_weights(folder, declared):
    result = {}
    for root in (folder / "weight", folder / "model/weight"):
        for p in root.rglob("*"):
            if p.is_file() and p.stat().st_size:
                v = (p, sha(p), p.stat().st_size)
                require(
                    p.name not in result or result[p.name][1:] == v[1:], "ambiguous emitted weight " + p.name
                )
                result[p.name] = v
    with (
        (folder / "compiled.json").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        names = {v[0].decode() for v in re.finditer(rb"q35w_[0-9a-f]{64}", data)}
    for name in names & declared.keys():
        require(
            name not in result or result[name][1:] == declared[name][1:], "changed external alias " + name
        )
        result[name] = declared[name]
    require(result, "ATC produced no external weights")
    return result


def rebuild(trial, archived, air, out, env):
    packages = {}
    for gear in ("16", "64", "target"):
        print("Building CANN package", gear, flush=True)
        dest = out / ("package-" + gear)
        execute(
            [sys.executable, "-B", HERE / "operators.py", gear, dest], out, env, "package-" + gear + ".log"
        )
        packages[gear] = str(dest / "opp/vendors/customize")
    base = read(checked(read(checked(trial["sources"]["down"]))["baseline"]))
    cls = model_type(checked(base["baseline"]).parent / "cann-ge.desc")
    lines = archived.read_text().splitlines()
    atc = Path(env["CANN_ROOT"]) / "bin/atc"
    memo = {}
    for role, gear, source in (
        ("draft", "16", "top16-c16"),
        ("draft_static64", "64", "top16-c64"),
        ("target_prefill128", "target", "down-m128"),
        ("target_prefill512", "target", "down-m512"),
    ):
        folder = out / role
        folder.mkdir()
        cache = folder / "cache"
        cache.mkdir()
        active = dict(
            env,
            ASCEND_CUSTOM_OPP_PATH=packages[gear] + os.pathsep + env["ASCEND_CUSTOM_OPP_PATH"],
            ASCEND_CACHE_PATH=str(cache),
            ASCEND_WORK_PATH=str(folder),
        )
        path = air / (source + ".air")
        if gear == "target":
            model = cls.FromString(path.read_bytes())
            declared = externalize(model, folder, memo)
            path = folder / "external.air"
            path.write_bytes(model.SerializeToString(deterministic=True))
            del model
        print("Compiling OM", role, flush=True)
        prefix = folder / "model"
        argv = [
            atc,
            "--mode=0",
            "--framework=1",
            "--model=" + str(path),
            "--output=" + str(prefix),
            "--soc_version=Ascend310P3",
            "--precision_mode=must_keep_origin_dtype",
            "--external_weight=1" if gear == "target" else "--deterministic=0",
        ]
        execute(argv, folder, active, "atc.log")
        om = prefix.with_suffix(".om")
        tag = ["static_gear64"] if role == "draft_static64" else ["graph", role]
        (i,) = (i for i, line in enumerate(lines) if shlex.split(line)[: len(tag)] == tag)
        lines[i] = " ".join([*tag, json.dumps(str(om)), sha(om)])
        if gear == "target":
            execute(
                [atc, "--mode=1", "--om=" + str(om), "--json=" + str(folder / "compiled.json")],
                folder,
                active,
                "inspect.log",
            )
            weights = compiled_weights(folder, declared)
            end = lines.index("end", i)
            first = next(j for j in range(i + 1, end) if lines[j].startswith("W "))
            lines[first:end] = [
                "W " + json.dumps(n) + " " + json.dumps(str(p)) + f" {digest} {size}"
                for n, (p, digest, size) in sorted(weights.items())
            ]
    plan = out / "rebuilt.plan"
    plan.write_text("\n".join(lines) + "\n")
    return plan
