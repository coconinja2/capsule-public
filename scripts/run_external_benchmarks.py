from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from capsule.research_benchmarks import (
    OllamaClient, run_longbench_v2, run_longmemeval, run_ruler, write_report,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["ruler", "longbench-v2", "longmemeval", "all"], default="all")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--output", default="benchmark_results/external")
    parser.add_argument("--longbench-samples", type=int, default=12)
    parser.add_argument("--longmemeval-per-type", type=int, default=2)
    parser.add_argument("--ruler-per-task", type=int, default=1)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(args.model)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    datasets = {
        "longbench-v2": Path("external/data/longbench_v2.json"),
        "longmemeval": Path("external/data/longmemeval_s_cleaned.json"),
    }
    results = []
    if args.suite in ("ruler", "all"):
        results.append(run_ruler("external/data/ruler_4k", out / f"{stamp}-ruler.jsonl", client, args.ruler_per_task))
    if args.suite in ("longbench-v2", "all"):
        results.append(run_longbench_v2(datasets["longbench-v2"], out / f"{stamp}-longbench-v2.jsonl", client, args.longbench_samples))
    if args.suite in ("longmemeval", "all"):
        results.append(run_longmemeval(datasets["longmemeval"], out / f"{stamp}-longmemeval.jsonl", client, args.longmemeval_per_type))
    metadata = {
        "run_id": stamp, "model": args.model, "model_runtime": "Ollama local",
        "temperature": 0, "seed": 42,
        "dataset_sha256": {name: sha256(path) for name, path in datasets.items()},
        "repository_commits": {
            "ruler_recommended": "e8bbff677ca2c239640dc90f93310dcf32408c93",
            "ruler_standalone": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
            "longbench": "2e00731f8d0bff23dc4325161044d0ed8af94c1e",
            "longmemeval": "9e0b455f4ef0e2ab8f2e582289761153549043fc",
        },
        "limitations": [
            f"RULER is a {args.ruler_per_task}-sample-per-task 4K pilot, not the 500-sample official leaderboard run.",
            "LongBench v2 uses Capsule FTS5 RAG on a deterministic stratified subset, not full-context official protocol.",
            "LongMemEval uses official cleaned data and session labels; official QA judging is unavailable without the prescribed external judge.",
        ],
    }
    report_path = out / f"{stamp}-report.json"
    write_report(report_path, metadata, results)
    (out / "latest.json").write_text(report_path.read_text(), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

