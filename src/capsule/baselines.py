from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .engine import estimate_tokens
from .events import EventStore
from .extractors import RuleBasedExtractor
from .reconcile import DictEnvironmentAdapter, Reconciler
from .schemas import CompactionCapsule, Event


def _bound_context(result: dict[str, Any], token_budget: int) -> dict[str, Any]:
    """Apply a common prompt budget without evicting active constraints."""
    capsule = result.get("capsule")
    if capsule:
        # Pointers remain in persistent storage and are supplied only through
        # selected evidence records, not duplicated wholesale in the prompt.
        capsule["evidence_pointers"] = []
    while result.get("evidence") and estimate_tokens(result) > token_budget:
        result["evidence"].pop()
    if capsule:
        for field in ("discoveries", "completed", "plan", "decisions", "hypotheses", "failures", "unresolved", "artifacts"):
            while capsule.get(field) and estimate_tokens(result) > token_budget:
                capsule[field].pop(0)
    if estimate_tokens(result) > token_budget:
        result["budget_warning"] = "Active state exceeds budget and was preserved"
    return result


class MemoryBaseline(ABC):
    name: str

    @abstractmethod
    def build(self, events: list[Event], query: str, token_budget: int, environment: DictEnvironmentAdapter | None = None) -> dict[str, Any]: ...


class SlidingWindow(MemoryBaseline):
    name = "A_sliding_window"

    def build(self, events: list[Event], query: str, token_budget: int, environment=None) -> dict[str, Any]:
        kept = []
        for event in reversed(events):
            item = event.model_dump(mode="json")
            if estimate_tokens(kept + [item]) > token_budget:
                break
            kept.append(item)
        return {"events": list(reversed(kept)), "capsule": None, "evidence": [], "reconciliation": None}


class RollingSummary(MemoryBaseline):
    name = "B_rolling_summary"

    def build(self, events: list[Event], query: str, token_budget: int, environment=None) -> dict[str, Any]:
        # Conventional untyped lossy summary: recent objective and notable payload values.
        summary: dict[str, Any] = {"objective": "", "notes": []}
        for event in events:
            text = str(event.payload.get("text", ""))
            if event.event_type == "user_message" and text:
                summary["objective"] = text
            for key in ("decision", "discovery", "completed", "next_action"):
                if key in event.payload:
                    summary["notes"].append(str(event.payload[key]))
        while estimate_tokens(summary) > token_budget and summary["notes"]:
            summary["notes"].pop(0)
        return {"events": [], "summary": summary, "capsule": None, "evidence": [], "reconciliation": None}


class StructuredCapsule(MemoryBaseline):
    name = "C_structured_capsule"

    def _capsule(self, events: list[Event]) -> CompactionCapsule:
        return RuleBasedExtractor().extract(None, events)

    def build(self, events: list[Event], query: str, token_budget: int, environment=None) -> dict[str, Any]:
        result = {"events": [], "capsule": self._capsule(events).model_dump(mode="json"), "evidence": [], "reconciliation": None}
        return _bound_context(result, token_budget)


class CapsuleEvidence(StructuredCapsule):
    name = "D_capsule_evidence"

    def __init__(self, store: EventStore) -> None:
        self.store = store

    def build(self, events: list[Event], query: str, token_budget: int, environment=None) -> dict[str, Any]:
        result = super().build(events, query, token_budget, environment)
        if events:
            found = self.store.search(query, agent_id=events[-1].agent_id, session_id=events[-1].session_id, limit=8)
            result["evidence"] = [e.model_dump(mode="json") for e in found]
        return _bound_context(result, token_budget)


class FullCapsule(CapsuleEvidence):
    name = "E_full_capsule"

    def build(self, events: list[Event], query: str, token_budget: int, environment=None) -> dict[str, Any]:
        result = super().build(events, query, token_budget, environment)
        if environment:
            capsule = CompactionCapsule.model_validate(result["capsule"])
            remembered = next((e.payload.get("workspace_manifest") for e in reversed(events) if e.payload.get("workspace_manifest") is not None), {})
            reconciliation = Reconciler(environment).reconcile(capsule, {}, remembered)
            result["reconciliation"] = reconciliation.model_dump(mode="json")
            result["workspace_manifest"] = environment.manifest()
        return _bound_context(result, token_budget)

