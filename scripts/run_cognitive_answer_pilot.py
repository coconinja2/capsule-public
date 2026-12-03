from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.research_benchmarks import OllamaClient, stream_json_array, token_f1


def selected(path: Path, per_type: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for item in stream_json_array(path):
        kind = item["question_type"]
        if counts[kind] < per_type:
            rows.append(item)
            counts[kind] += 1
    return rows


def load_original(path: Path) -> dict[str, dict[str, Any]]:
    return {
        row["question_id"]: row
        for line in path.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="external/data/longmemeval_s_cleaned.json")
    parser.add_argument("--original", default="benchmark_results/external/20261106-231210-longmemeval.jsonl")
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--per-type", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="benchmark_results/external/cognitive-answer-pilot.jsonl")
    parser.add_argument("--report", default="benchmark_results/external/cognitive-answer-pilot-report.json")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    original = load_original(Path(args.original))
    client = OllamaClient(args.model)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with output.open("w", encoding="utf-8") as stream:
        for item in selected(dataset, args.per_type):
            store = EventStore(); memory = CognitiveMemoryEngine(store)
            source_by_episode: dict[str, str] = {}
            date_by_episode: dict[str, str] = {}
            for source_id, date, turns in zip(
                item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"],
            ):
                content = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
                episode = memory.observe(
                    agent_id="assistant", session_id="memory", text=content,
                    event_time=date, bindings={"source_session_id": source_id},
                    source="longmemeval-cleaned",
                )
                source_by_episode[episode.episode_id] = source_id
                date_by_episode[episode.episode_id] = date

            trace = memory.recall(
                item["question"], agent_id="assistant", session_id="memory",
                limit=args.top_k, max_iterations=3,
            )
            retrieved_ids = [source_by_episode[episode.episode_id] for episode in trace.episodes]
            evidence = "\n\n".join(
                f"[Memory {index}; date={date_by_episode[episode.episode_id]}; "
                f"source={source_by_episode[episode.episode_id]}]\n{episode.content}"
                for index, episode in enumerate(trace.episodes, 1)
            )
            prompt = (
                "Use only the retrieved memories to answer the question. Combine evidence across "
                "multiple memories when needed. Prefer the newest valid update for changing facts. "
                "For time questions, compare the dates attached to the relevant events. Answer "
                "directly and concisely; do not discuss whether you have memory. If the evidence "
                "is genuinely insufficient, say only: I do not know.\n\n"
                f"Retrieved memories:\n{evidence}\n\nQuestion date: {item['question_date']}\n"
                f"Question: {item['question']}"
            )
            generated = client.generate(prompt, max_tokens=96, context_tokens=16384)
            gold = set(item["answer_session_ids"])
            got = set(retrieved_ids)
            previous = original[item["question_id"]]
            row = {
                "suite": "longmemeval-s-cleaned", "protocol": "Cognitive hybrid session retrieval@5; same local answer diagnostic",
                "question_id": item["question_id"], "question_type": item["question_type"],
                "gold_answer": item["answer"], "prediction": generated["text"],
                "gold_session_ids": sorted(gold), "retrieved_session_ids": retrieved_ids,
                "recall_any": bool(gold & got), "recall_all": gold <= got,
                "token_f1_diagnostic": token_f1(generated["text"], item["answer"]),
                "original_token_f1": previous["token_f1_diagnostic"],
                **{key: value for key, value in generated.items() if key != "text"},
            }
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush(); store.close()
            print(json.dumps({
                "question_id": row["question_id"], "type": row["question_type"],
                "f1": round(row["token_f1_diagnostic"], 3),
                "original_f1": round(row["original_token_f1"], 3),
                "recall_all": row["recall_all"],
            }), flush=True)

    report = {
        "model": args.model, "samples": len(rows), "top_k": args.top_k,
        "original_mean_token_f1": statistics.fmean(row["original_token_f1"] for row in rows),
        "cognitive_mean_token_f1": statistics.fmean(row["token_f1_diagnostic"] for row in rows),
        "cognitive_recall_any": statistics.fmean(float(row["recall_any"]) for row in rows),
        "cognitive_recall_all": statistics.fmean(float(row["recall_all"]) for row in rows),
        "mean_prompt_tokens": statistics.fmean(row["prompt_tokens"] for row in rows),
        "mean_latency_seconds": statistics.fmean(row["latency_seconds"] for row in rows),
        "limitations": [
            "Token F1 is a local diagnostic, not the official LongMemEval LLM judge.",
            "The deterministic 12-case subset is too small for a leaderboard claim.",
            "This run tests hybrid recall and evidence-oriented prompting, not structured fact extraction or deterministic operators.",
        ],
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
