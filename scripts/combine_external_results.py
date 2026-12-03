from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def grouped_mean(rows: list[dict], key: str, value) -> dict[str, float]:
    groups = sorted({str(row[key]) for row in rows})
    return {group: statistics.fmean(value(row) for row in rows if str(row[key]) == group) for group in groups}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ruler", type=Path, required=True)
    parser.add_argument("--longbench", type=Path, required=True)
    parser.add_argument("--longmemeval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ruler, longbench, longmemeval = map(read_jsonl, (args.ruler, args.longbench, args.longmemeval))
    report = {
        "run_id": "20261106-local-pilot",
        "model": {"name": "gemma3:4b", "runtime": "Ollama", "parameters": "3.9B", "quantization": "Q4_K_M", "context_length": 131072},
        "inference": {"temperature": 0, "seed": 42, "hosted_api_cost_usd": 0.0},
        "dataset_sha256": {
            "longbench_v2": "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2",
            "longmemeval_s_cleaned": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
        },
        "repository_commits": {
            "ruler_recommended": "e8bbff677ca2c239640dc90f93310dcf32408c93",
            "ruler_standalone": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
            "longbench": "2e00731f8d0bff23dc4325161044d0ed8af94c1e",
            "longmemeval": "9e0b455f4ef0e2ab8f2e582289761153549043fc",
        },
        "results": {
            "ruler_v1_4k_pilot": {
                "samples": len(ruler), "task_types": len({r["task"] for r in ruler}),
                "mean_official_metric": statistics.fmean(r["score"] for r in ruler),
                "by_task": grouped_mean(ruler, "task", lambda r: r["score"]),
                "mean_prompt_tokens": statistics.fmean(r["prompt_tokens"] for r in ruler),
                "mean_latency_seconds": statistics.fmean(r["latency_seconds"] for r in ruler),
                "leaderboard_comparable": False,
            },
            "longbench_v2_capsule_rag_pilot": {
                "samples": len(longbench), "accuracy": statistics.fmean(float(r["correct"]) for r in longbench),
                "by_length": grouped_mean(longbench, "length", lambda r: float(r["correct"])),
                "by_domain": grouped_mean(longbench, "domain", lambda r: float(r["correct"])),
                "mean_source_chunks": statistics.fmean(r["source_chunks"] for r in longbench),
                "retrieved_chunks_per_case": 8,
                "mean_prompt_tokens": statistics.fmean(r["prompt_tokens"] for r in longbench),
                "mean_latency_seconds": statistics.fmean(r["latency_seconds"] for r in longbench),
                "leaderboard_comparable": False,
            },
            "longmemeval_s_capsule_pilot": {
                "samples": len(longmemeval),
                "session_recall_any_at_5": statistics.fmean(float(r["recall_any"]) for r in longmemeval),
                "session_recall_all_at_5": statistics.fmean(float(r["recall_all"]) for r in longmemeval),
                "mean_token_f1_diagnostic": statistics.fmean(r["token_f1_diagnostic"] for r in longmemeval),
                "recall_any_by_question_type": grouped_mean(longmemeval, "question_type", lambda r: float(r["recall_any"])),
                "mean_prompt_tokens": statistics.fmean(r["prompt_tokens"] for r in longmemeval),
                "mean_latency_seconds": statistics.fmean(r["latency_seconds"] for r in longmemeval),
                "official_qa_accuracy": None, "leaderboard_comparable": False,
            },
        },
        "invalidated_attempts": [
            {"trace": "20261106-225929-ruler.jsonl", "reason": "qwen3.5:9b run stopped after one case because measured runtime made the pilot impractical"},
            {"trace": "20261106-230159-longmemeval.jsonl", "reason": "first LongMemEval attempt rejected after an integer gold answer exposed a diagnostic-normalizer type bug"},
        ],
        "limitations": [
            "RULER contains one case per each of 13 official task types at 4K, not 500 cases per task or multiple context lengths.",
            "RULER used the official standalone v1 generator because the recommended NeMo-Skills branch requires unsupported GPU serving infrastructure.",
            "LongBench v2 is a deterministic 12-case Capsule FTS5 RAG@8 adaptation, not the official full-context 503-case protocol.",
            "LongMemEval uses 12 cleaned cases, two per question type. Session retrieval uses official gold labels; answer F1 is diagnostic only.",
            "Official LongMemEval QA accuracy was not computed because prescribed external judge credentials were unavailable.",
            "Small samples have high uncertainty and must not be used as superiority or leaderboard claims.",
        ],
        "traces": {"ruler": str(args.ruler), "longbench_v2": str(args.longbench), "longmemeval": str(args.longmemeval)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    args.output.write_text(rendered, encoding="utf-8")
    (args.output.parent / "latest-combined.json").write_text(rendered, encoding="utf-8")
    print(json.dumps(report["results"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

