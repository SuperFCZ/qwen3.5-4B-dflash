"""Freeze the five complete local question files once for all three Draft Heads."""
# ruff: noqa: E402 -- the offline tokenizer also runs outside the CANN Python environment.

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "framework/python")]
from tools import offline_datasets


DATASETS = {
    "gsm8k.jsonl": 1319,
    "humaneval.jsonl": 164,
    "math500.jsonl": 500,
    "mbpp.jsonl": 500,
    "mtbench.jsonl": 80,
}
BUDGET = 512
VOCAB = 248320
EOS = 248044


def file_sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, path)


def freeze(data, tokenizer, model_dir, control, *, field="question"):
    # Only the model Python runs this step. The SDK-only CANN process imports the
    # dataset metadata and JSON helpers without loading Torch or Transformers.
    from qwen35_dflash.ascend310p.generation import tokenize_prompt
    from tools.benchmark_prompts import load_prompts

    files = [data / name for name in DATASETS]
    questions, provenance = offline_datasets.load(SimpleNamespace(dataset_files=files, dataset_field=field))
    if {f["name"]: f["total_samples"] for f in provenance} != DATASETS:
        raise ValueError(
            "the five full input files have different sample counts: "
            + str({f["name"]: f["total_samples"] for f in provenance})
        )

    def encode(text):
        return tokenize_prompt(tokenizer, text, chat=True, enable_thinking=True)

    controls = load_prompts(None)
    if {p["id"] for p in controls} != set(control):
        raise ValueError("the previous 20-prompt tokenization control is incomplete")
    for p in controls:
        record = control[p["id"]]
        if (
            file_sha(record["path"]) != record["sha256"]
            or encode(p["prompt"]) != read(record["path"])["prompt_token_ids"]
        ):
            raise ValueError("tokenizer/chat template differs from measured input " + p["id"])
    result = []
    for p in questions:
        ids = encode(p["prompt"])
        if not ids or any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
            raise ValueError("invalid input token in " + p["id"])
        result.append(dict(id=p["id"], dataset=p["dataset_file"], line=p["dataset_line"], tokens=ids))
    assets = {
        p.name: file_sha(p)
        for p in sorted(model_dir.iterdir())
        if p.is_file()
        and (
            p.name
            in ("config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json")
            or p.name.startswith(("chat_template", "tokenizer"))
        )
    }
    return dict(
        datasets=provenance,
        prompts=result,
        chat=True,
        enable_thinking=True,
        model_dir=str(model_dir),
        tokenizer_files=assets,
        tokenization_control=len(controls),
        max_input=max(len(p["tokens"]) for p in result),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--top8-report", type=Path, required=True)
    ap.add_argument("--field", default="question")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        a.model_dir.resolve(), local_files_only=True, trust_remote_code=False
    )
    data = freeze(
        a.dataset_dir.resolve(),
        tokenizer,
        a.model_dir.resolve(),
        read(a.top8_report)["fp16"]["reports"],
        field=a.field,
    )
    data["transformers"] = transformers.__version__
    write(a.output, data)
    print(
        "Frozen inputs:",
        {p["name"]: p["selected_samples"] for p in data["datasets"]},
        "max input",
        data["max_input"],
        "20/20 tokenizer control",
        file_sha(a.output),
        flush=True,
    )
