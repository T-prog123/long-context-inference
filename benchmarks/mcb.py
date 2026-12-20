"""Prepare and run the Minimal Correctness Benchmark with sgl-eval."""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download
from sgl_eval import cli
from sgl_eval.evals import _ruler2, _loader

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TASK = "mk_niah_basic"
LENGTHS = {"4K": 4096, "32K": 32768, "64K": 65536, "100K": 100000}
NEEDLES = 20
MATH = 150
RETRIEVAL_LIMIT = 128
MATH_LIMIT = 2048

# Keep generated RULER2 inputs local to this project for both prepare and run.
_ruler2._CACHE_ROOT = DATA


def tokenizer_path(offline):
    return snapshot_download(
        MODEL,
        revision=REVISION,
        local_files_only=offline,
        allow_patterns=[
            "*token*",
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
            "config.json",
        ],
    )


def ruler_config(tokenizer, length):
    return _ruler2.Ruler2Config(
        max_seq_length=length, tokenizer_path=tokenizer, dataset_size=NEEDLES, tasks=(TASK,)
    )


def prepare(tokenizer):
    DATA.mkdir(parents=True, exist_ok=True)
    # The upstream generator launches "python" in a subprocess.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    for length in LENGTHS.values():
        _ruler2._ensure_task_data(ruler_config(tokenizer, length), TASK)

    gsm = DATA / "gsm8k.jsonl"
    if not gsm.exists():
        examples = _loader.load_via_prepare("gsm8k", ["test"])(MATH)
        with gsm.with_suffix(".tmp").open("w") as out:
            for ex in examples:
                row = dict(id=ex.id, problem=ex.inputs["problem"], expected_answer=ex.target)
                print(json.dumps(row, ensure_ascii=False), file=out)
        gsm.with_suffix(".tmp").replace(gsm)


def datasets(tokenizer):
    for label, length in LENGTHS.items():
        path = ruler_config(tokenizer, length).cache_dir / TASK / "test.jsonl"
        yield label, path, NEEDLES
    yield "GSM8K", DATA / "gsm8k.jsonl", MATH


def verify(tokenizer):
    hashes = json.loads((ROOT / "checksums.json").read_text())
    for label, path, count in datasets(tokenizer):
        if not path.is_file():
            raise ValueError(f"{path} missing. Run prepare first.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[label]:
            raise ValueError(f"Dataset differs from the frozen sample for {label}: {path}")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != count:
            raise ValueError(f"{label} requires {count} examples, found {len(rows)}")
        print(f"{label}: verified {count} examples")
    return hashes


def server_info(base_url, model):
    # Check the longest input first, before spending time on the shorter tests.
    models = httpx.get(f"{base_url}/models", timeout=10).raise_for_status().json()["data"]
    card = next((item for item in models if item["id"] == model), None)
    if card is None:
        raise ValueError(f"Server does not list {model}. Check --model.")
    window = card.get("max_model_len")
    if window and window < max(LENGTHS.values()) + RETRIEVAL_LIMIT + 32:
        raise ValueError(f"Context window {window} is too small for 100K plus template and answer.")
    info = httpx.get(base_url.removesuffix("/v1") + "/server_info", timeout=10)
    server = info.raise_for_status().json()
    keys = (
        "version",
        "model_path",
        "revision",
        "tokenizer_path",
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "context_length",
    )
    return {"model": model, "max_model_len": window, **{k: server.get(k) for k in keys}}


def run_row(label, path, count, tokenizer, base_url, model, directory):
    math = label == "GSM8K"
    settings = (
        ["--from-dataset", str(path), "--num-examples", str(count)]
        if math
        else [
            "--ruler2-seq-len",
            str(LENGTHS[label]),
            "--ruler2-tokenizer",
            tokenizer,
            "--ruler2-dataset-size",
            str(count),
            "--ruler2-tasks",
            TASK,
        ]
    )
    start = time.monotonic()
    status = cli.main(
        [
            "run",
            "gsm8k" if math else "ruler2",
            "--base-url",
            base_url,
            "--model",
            model,
            "--out-dir",
            str(directory),
            "--num-threads",
            "1",
            "--n-repeats",
            "1",
            "--temperature",
            "0",
            "--chat-template-kwarg",
            "enable_thinking=false",
            "--max-tokens",
            str(MATH_LIMIT if math else RETRIEVAL_LIMIT),
            *settings,
        ]
    )
    if status:
        raise SystemExit(status)

    (predictions,) = directory.glob("*/output-rs0.jsonl")
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    field = "symbolic_correct" if math else "is_correct"
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError(f"{label} has missing or duplicate predictions. See {predictions}")
    errors = sum(row["finish_reason"] == "error" for row in rows)
    if errors:
        raise ValueError(f"{label} had {errors} request errors. See {predictions}")
    correct = sum(row[field] == 1 for row in rows)
    return dict(
        benchmark=label,
        correct=correct,
        samples=count,
        accuracy_pct=100 * correct / count,
        truncated=sum(row["finish_reason"] == "length" for row in rows),
        seconds=round(time.monotonic() - start, 2),
    )


def report(summary, directory):
    rows = ["| Benchmark | Correct | Accuracy | Truncated | Seconds |", "|---|---:|---:|---:|---:|"]
    for row in summary["rows"]:
        title = row["benchmark"]
        if title in LENGTHS:
            title = "Single needle " + title
        rows.append(
            f"| {title} | {row['correct']}/{row['samples']} | {row['accuracy_pct']:.2f}% "
            f"| {row['truncated']} | {row['seconds']:.2f} |"
        )
    rows.append(f"\n{summary['status']} in {summary['seconds']/60:.2f} min")
    text = "\n".join(rows) + "\n"
    (directory / "summary.md").write_text(text)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(text, directory)


def run(tokenizer, hashes, base_url, model, results, retrieval_only=False):
    server = server_info(base_url, model)
    directory = results / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True)
    summary = dict(
        status="Incomplete",
        server=server,
        tokenizer_revision=REVISION,
        sgl_eval=version("sgl-eval"),
        datasets=hashes,
        rows=[],
    )
    start = time.monotonic()
    try:
        for label, path, count in datasets(tokenizer):
            if retrieval_only and label not in ("32K", "100K"):
                continue
            summary["rows"].append(
                run_row(label, path, count, tokenizer, base_url, model, directory / label)
            )
        summary["status"] = "Complete"
    finally:
        summary["seconds"] = round(time.monotonic() - start, 2)
        report(summary, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare", help="Cache and verify all 230 inputs on CPU")
    sub.add_parser("check", help="Verify cached inputs offline")
    execute = sub.add_parser("run", help="Evaluate a running SGLang server")
    execute.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    execute.add_argument("--model", default=MODEL)
    execute.add_argument("--results", type=Path, default=ROOT / "results")
    execute.add_argument("--retrieval-only", action="store_true",
                         help="Run only the required 32K and 100K needle rows")
    args = parser.parse_args()
    tokenizer = tokenizer_path(offline=args.action != "prepare")
    if args.action == "prepare":
        prepare(tokenizer)
    hashes = verify(tokenizer)
    if args.action == "run":
        run(tokenizer, hashes, args.base_url.rstrip("/"), args.model, args.results, args.retrieval_only)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, httpx.HTTPError) as exc:
        sys.exit(f"MCB failed: {exc}")
