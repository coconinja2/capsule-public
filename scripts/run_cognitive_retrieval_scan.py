from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.research_benchmarks import query_terms, stream_json_array


def selected(path: Path, per_type: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for item in stream_json_array(path):
        kind = item["question_type"]
        if counts[kind] < per_type:
            rows.append(item)
            counts[kind] += 1
    return rows


def scan(path: Path, per_type: int, top_k: int) -> dict[str, Any]:
    rows = []
    for item in selected(path, per_type):
        baseline_store = EventStore()
        cognitive_store = EventStore()
        cognitive = CognitiveMemoryEngine(cognitive_store)
        source_by_episode: dict[str, str] = {}

        for source_id, date, turns in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"],
        ):
            content = "\n".join(f"{turn['role']}: {turn['content']}" for turn in turns)
            baseline_store.append(
                agent_id="assistant", session_id="memory", event_type="conversation_session",
                payload={"text": content, "source_session_id": source_id, "date": date},
                source="longmemeval-cleaned",
            )
            episode = cognitive.observe(
                agent_id="assistant", session_id="memory", text=content,
                event_time=date, bindings={"source_session_id": source_id},
                source="longmemeval-cleaned",
            )
            source_by_episode[episode.episode_id] = source_id

        baseline = baseline_store.search(
            query_terms(item["question"]), agent_id="assistant", session_id="memory", limit=top_k,
        )
        baseline_ids = [event.payload["source_session_id"] for event in baseline]
        trace = cognitive.recall(
            item["question"], agent_id="assistant", session_id="memory",
            limit=top_k, max_iterations=3,
        )
        cognitive_ids = [source_by_episode[episode.episode_id] for episode in trace.episodes]
        gold = set(item["answer_session_ids"])
        row = {
            "question_id": item["question_id"], "question_type": item["question_type"],
            "gold_session_ids": sorted(gold), "baseline_ids": baseline_ids,
            "cognitive_ids": cognitive_ids,
            "baseline_any": bool(gold & set(baseline_ids)),
            "baseline_all": gold <= set(baseline_ids),
            "cognitive_any": bool(gold & set(cognitive_ids)),
            "cognitive_all": gold <= set(cognitive_ids),
        }
        rows.append(row)
        baseline_store.close(); cognitive_store.close()

    def mean(field: str) -> float:
        return sum(int(row[field]) for row in rows) / len(rows)

    return {
        "protocol": f"LongMemEval-S dry retrieval scan, session top-{top_k}",
        "samples": len(rows),
        "baseline_fts": {"recall_any": mean("baseline_any"), "recall_all": mean("baseline_all")},
        "cognitive_associative": {"recall_any": mean("cognitive_any"), "recall_all": mean("cognitive_all")},
        "rows": rows,
        "limitations": [
            "No answer generation or official judge is used.",
            "This scan exercises associative recall only; typed fact extraction, consolidation, and operators are not used.",
            "The subset is deterministic and too small for a leaderboard claim.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="external/data/longmemeval_s_cleaned.json")
    parser.add_argument("--per-type", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="benchmark_results/external/cognitive-retrieval-scan.json")
    args = parser.parse_args()
    result = scan(Path(args.dataset), args.per_type, args.top_k)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
