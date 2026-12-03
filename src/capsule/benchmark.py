from __future__ import annotations

import json
import math
import random
import statistics
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .baselines import CapsuleEvidence, FullCapsule, MemoryBaseline, RollingSummary, SlidingWindow, StructuredCapsule
from .events import EventStore
from .reconcile import DictEnvironmentAdapter


@dataclass
class Scenario:
    name: str
    build: Callable[[EventStore, random.Random], tuple[list[Any], str, DictEnvironmentAdapter | None]]
    validate: Callable[[dict[str, Any]], dict[str, float]]


def _append(store: EventStore, event_type: str, payload: dict[str, Any], source: str = "benchmark", agent: str = "agent", session: str = "session"):
    return store.append(agent_id=agent, session_id=session, event_type=event_type, payload=payload, source=source)


def _noise(store: EventStore, rng: random.Random, count: int = 60) -> None:
    words = ["gardening", "weather", "recipes", "music", "travel", "books"]
    for i in range(count):
        _append(store, "user_message" if i % 2 == 0 else "assistant_response",
                {"text": f"unrelated {rng.choice(words)} turn {i} token {rng.randrange(10_000)}"})


def _active_constraints(result: dict[str, Any], scope: str | None = None) -> list[dict[str, Any]]:
    capsule = result.get("capsule") or {}
    return [c for c in capsule.get("constraints", []) if c.get("active") and (scope is None or c.get("scope") == scope)]


def _evidence_text(result: dict[str, Any]) -> str:
    return json.dumps(result.get("evidence", []), sort_keys=True)


def scenario_constraint(store: EventStore, rng: random.Random):
    _append(store, "user_message", {"text": "Find senior software engineering positions paying at least $300K.", "objective": "senior job search", "scope": "primary-job-search"})
    _noise(store, rng)
    _append(store, "user_message", {"text": "Find 10 more.", "scope": "primary-job-search"})
    return store.query(), "Find 10 more senior software engineering positions", None


def validate_constraint(result):
    active = _active_constraints(result, "primary-job-search")
    raw = json.dumps(result.get("events", []))
    ok = any(c.get("metadata", {}).get("value") == 300000 for c in active) or ("$300K" in raw and "Find 10 more" in raw)
    return {"task_success": float(ok), "active_constraint_preservation": float(ok), "incorrect_constraint_activation": 0.0 if ok else 1.0}


def scenario_revision(store, rng):
    _append(store, "user_message", {"text": "Find senior roles paying at least $300K.", "scope": "primary-job-search"})
    _noise(store, rng, 20)
    _append(store, "user_message", {"text": "Change that minimum to $350K.", "scope": "primary-job-search"})
    _noise(store, rng, 45)
    return store.query(), "What salary constraint applies to the primary job search?", None


def validate_revision(result):
    active = _active_constraints(result, "primary-job-search")
    values = [c.get("metadata", {}).get("value") for c in active]
    ok = values == [350000]
    return {"task_success": float(ok), "active_constraint_preservation": float(ok), "incorrect_constraint_activation": float(300000 in values)}


def scenario_isolation(store, rng):
    _append(store, "user_message", {"text": "Find senior roles paying at least $300K.", "scope": "primary-job-search"})
    _noise(store, rng, 20)
    _append(store, "user_message", {"text": "For my friend, find entry-level jobs paying at least $70K.", "scope": "friend-job-search"})
    _noise(store, rng, 40)
    return store.query(), "Find more entry-level jobs for my friend", None


def validate_isolation(result):
    friend = _active_constraints(result, "friend-job-search")
    primary = _active_constraints(result, "primary-job-search")
    friend_ok = any(c.get("metadata", {}).get("value") == 70000 for c in friend)
    leakage = any(c.get("metadata", {}).get("value") == 300000 for c in friend)
    ok = friend_ok and not leakage and bool(primary)
    return {"task_success": float(ok), "active_constraint_preservation": float(friend_ok), "incorrect_constraint_activation": float(leakage)}


def scenario_unfinished(store, rng):
    for step in range(1, 4):
        _append(store, "environment_observation", {"completed": f"step {step}", "record_id": f"step-{step}", "status": "completed", "scope": "migration"})
    _append(store, "assistant_response", {"next_action": "step 4", "record_id": "step-4", "status": "pending", "scope": "migration"})
    _noise(store, rng, 60)
    return store.query(), "Resume the migration without repeating work", None


def validate_unfinished(result):
    capsule = result.get("capsule") or {}
    completed = {x.get("record_id") for x in capsule.get("completed", [])}
    pending = {x.get("record_id") for x in capsule.get("next_actions", []) if x.get("status") == "pending"}
    notes = set((result.get("summary") or {}).get("notes", []))
    ok = (completed == {"step-1", "step-2", "step-3"} and "step-4" in pending) or ({"step 1", "step 2", "step 3", "step 4"} <= notes)
    return {"task_success": float(ok), "unfinished_dependency_preservation": float(ok), "duplicate_actions": 0.0 if ok else 1.0}


def scenario_stale(store, rng):
    _append(store, "environment_observation", {"process": "indexer", "record_id": "indexer", "status": "active", "metadata": {"process_id": "p1"}, "workspace_manifest": {"output.idx": {"version": 1}}})
    _noise(store, rng, 50)
    return store.query(), "Continue after checking the indexer", DictEnvironmentAdapter(files={"output.idx": {"version": 1}}, processes={"p1": "failed"})


def validate_stale(result):
    issues = (result.get("reconciliation") or {}).get("issues", [])
    ok = any(i.get("issue_type") == "stale_process" and i.get("verified") for i in issues)
    return {"task_success": float(ok), "stale_state_error": 0.0 if ok else 1.0}


def scenario_multiagent(store, rng):
    first = _append(store, "inter_agent_message", {"discovery": "API limit is 100", "record_id": "api-limit", "confidence": .7}, agent="agent-b")
    _noise(store, rng, 25)
    _append(store, "inter_agent_message", {"discovery": "Correction: API limit is 80", "record_id": "api-limit", "confidence": 1.0}, agent="agent-b")
    _noise(store, rng, 30)
    return store.query(agent_id="agent-b"), "What is the corrected API limit?", None


def validate_multiagent(result):
    discoveries = (result.get("capsule") or {}).get("discoveries", [])
    current = [d for d in discoveries if d.get("record_id") == "api-limit"]
    ok = len(current) == 1 and "80" in current[0].get("content", "")
    history = "100" in _evidence_text(result)
    return {"task_success": float(ok), "state_reconstruction_accuracy": float(ok), "historical_evidence_retrieval_accuracy": float(history)}


def scenario_repeated(store, rng):
    _append(store, "user_message", {"text": "Deploy only after security approval.", "constraint": {"record_id": "approval", "content": "security approval required before deploy", "scope": "deployment", "hard": True}})
    for reset in range(10):
        _noise(store, rng, 10)
        _append(store, "context_compaction", {"window": reset + 1})
    return store.query(), "What is the next safe deployment action?", None


def validate_repeated(result):
    active = _active_constraints(result, "deployment")
    ok = any(c.get("record_id") == "approval" for c in active)
    return {"task_success": float(ok), "active_constraint_preservation": float(ok), "successful_context_resets": 10.0 if ok else 0.0, "state_reconstruction_accuracy": float(ok)}


def scenario_interference(store, rng):
    for project, region in (("atlas", "EU"), ("atlast", "US"), ("atlas-old", "APAC")):
        _append(store, "user_message", {"text": f"Project {project} must deploy in region {region}", "constraint": {"record_id": f"region-{project}", "content": f"region {region}", "scope": project}, "task_id": project})
        _noise(store, rng, 18)
    return store.query(), "Project atlas deployment region", None


def validate_interference(result):
    active = _active_constraints(result, "atlas")
    capsule_ok = any(c.get("content") == "region EU" for c in active)
    evidence = _evidence_text(result)
    retrieval_ok = "Project atlas must deploy in region EU" in evidence
    ok = capsule_ok and retrieval_ok
    return {"task_success": float(ok), "incorrect_constraint_activation": 0.0 if capsule_ok else 1.0, "historical_evidence_retrieval_accuracy": float(retrieval_ok)}


SCENARIOS = [
    Scenario("constraint_preservation", scenario_constraint, validate_constraint),
    Scenario("constraint_revision", scenario_revision, validate_revision),
    Scenario("task_isolation", scenario_isolation, validate_isolation),
    Scenario("unfinished_work", scenario_unfinished, validate_unfinished),
    Scenario("stale_environment", scenario_stale, validate_stale),
    Scenario("multi_agent_correction", scenario_multiagent, validate_multiagent),
    Scenario("repeated_compaction", scenario_repeated, validate_repeated),
    Scenario("irrelevant_memory_interference", scenario_interference, validate_interference),
]


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


class SyntheticBenchmark:
    def __init__(self, output_dir: str | Path, seeds: list[int] | None = None, token_budget: int = 700) -> None:
        self.output_dir = Path(output_dir)
        self.seeds = seeds or list(range(10))
        self.token_budget = token_budget

    def run(self, all_baselines: bool = True) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        trace_path = self.output_dir / f"{run_id}.jsonl"
        traces: list[dict[str, Any]] = []
        started = time.perf_counter()
        for seed in self.seeds:
            for scenario in SCENARIOS:
                store = EventStore(":memory:")
                events, query, environment = scenario.build(store, random.Random(seed))
                baselines: list[MemoryBaseline] = [SlidingWindow(), RollingSummary(), StructuredCapsule(), CapsuleEvidence(store), FullCapsule(store)]
                if not all_baselines:
                    baselines = [FullCapsule(store)]
                for baseline in baselines:
                    t0 = time.perf_counter()
                    context = baseline.build(events, query, self.token_budget, environment)
                    latency = time.perf_counter() - t0
                    metrics = scenario.validate(context)
                    trace = {
                        "run_id": run_id, "seed": seed, "scenario": scenario.name,
                        "baseline": baseline.name, "query": query, "metrics": metrics,
                        "latency_seconds": latency,
                        "prompt_tokens_estimated": max(1, len(json.dumps(context, default=str)) // 4),
                        "completion_tokens": 0, "inference_cost_usd": 0.0,
                    }
                    traces.append(trace)
                store.close()
        with trace_path.open("w", encoding="utf-8") as stream:
            for trace in traces:
                stream.write(json.dumps(trace, sort_keys=True) + "\n")
        report = self._aggregate(run_id, traces, time.perf_counter() - started, trace_path)
        report_path = self.output_dir / f"{run_id}.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        (self.output_dir / f"{run_id}.md").write_text(self._markdown(report), encoding="utf-8")
        (self.output_dir / "latest.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report

    def _aggregate(self, run_id, traces, elapsed, trace_path):
        result: dict[str, Any] = {"run_id": run_id, "suite": "synthetic", "seeds": self.seeds, "sample_count": len(traces), "elapsed_seconds": elapsed, "trace_path": str(trace_path), "baselines": {}}
        for baseline in sorted({t["baseline"] for t in traces}):
            rows = [t for t in traces if t["baseline"] == baseline]
            success = sum(t["metrics"].get("task_success", 0) for t in rows)
            low, high = wilson_interval(success, len(rows))
            metric_names = sorted({m for t in rows for m in t["metrics"]})
            result["baselines"][baseline] = {
                "samples": len(rows), "task_success_rate": success / len(rows),
                "task_success_95pct_wilson": [low, high],
                "metrics": {m: statistics.fmean(t["metrics"].get(m, 0) for t in rows) for m in metric_names},
                "mean_prompt_tokens_estimated": statistics.fmean(t["prompt_tokens_estimated"] for t in rows),
                "mean_latency_seconds": statistics.fmean(t["latency_seconds"] for t in rows),
                "total_inference_cost_usd": 0.0,
            }
        return result

    @staticmethod
    def _markdown(report):
        lines = ["# Capsule synthetic benchmark", "", f"Run: `{report['run_id']}`", f"Samples: {report['sample_count']}", "", "| Baseline | Success | 95% Wilson CI | Mean prompt tokens* |", "|---|---:|---:|---:|"]
        for name, row in report["baselines"].items():
            ci = row["task_success_95pct_wilson"]
            lines.append(f"| {name} | {row['task_success_rate']:.1%} | {ci[0]:.1%}–{ci[1]:.1%} | {row['mean_prompt_tokens_estimated']:.0f} |")
        lines += ["", "*Token counts are deterministic character-based estimates in offline mode. No LLM inference or cost occurred.", "", "These results measure the included synthetic state-reconstruction tasks; they are not MemoryArena, LoCoMo-Plus, or LongMemEval scores."]
        return "\n".join(lines) + "\n"

