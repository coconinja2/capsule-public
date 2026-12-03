from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from .events import EventStore
from .extractors import CapsuleExtractor, RuleBasedExtractor
from .schemas import CompactionCapsule, ContextState, Event


def estimate_tokens(value: Any) -> int:
    """Stable dependency-free estimate suitable for budget enforcement."""
    return max(1, len(json.dumps(value, default=str, sort_keys=True)) // 4)


@dataclass
class BudgetAllocation:
    pinned: float = 0.20
    capsule: float = 0.30
    evidence: float = 0.20
    tail: float = 0.25
    reserve: float = 0.05


class ContextReconstructionEngine:
    def __init__(self, store: EventStore, allocation: BudgetAllocation | None = None) -> None:
        self.store = store
        self.allocation = allocation or BudgetAllocation()

    def reconstruct_context(
        self, agent_id: str, session_id: str, latest_observation: dict[str, Any],
        token_budget: int, capsule: CompactionCapsule | None = None,
        previous_state: ContextState | None = None,
    ) -> ContextState:
        capsule = capsule or (previous_state.capsule if previous_state else CompactionCapsule())
        all_events = self.store.query(agent_id=agent_id, session_id=session_id)
        active_constraints = [c for c in capsule.constraints if c.active]
        pinned = [{"type": "constraint", **c.model_dump(mode="json")} for c in active_constraints]
        if estimate_tokens(pinned) > int(token_budget * self.allocation.pinned):
            capsule.uncertainty_flags.append("Active hard constraints exceed pinned budget; retained in full")

        tail_budget = int(token_budget * self.allocation.tail)
        tail: list[dict[str, Any]] = []
        for event in reversed(all_events):
            candidate = event.model_dump(mode="json")
            if estimate_tokens(list(reversed(tail + [candidate]))) > tail_budget:
                break
            tail.append(candidate)
        tail.reverse()

        query = str(latest_observation.get("text", capsule.objective))
        evidence = self.store.search(query, agent_id=agent_id, session_id=session_id, limit=12) if query else []
        evidence_budget = int(token_budget * self.allocation.evidence)
        retained, used = [], 0
        for event in evidence:
            item = event.model_dump(mode="json")
            cost = estimate_tokens(item)
            if used + cost <= evidence_budget:
                retained.append(item); used += cost

        manifest = dict(latest_observation.get("workspace_manifest", {}))
        window_number = (previous_state.window_number + 1) if previous_state else 1
        state = ContextState(
            session_id=session_id, agent_id=agent_id, window_id=str(uuid.uuid4()),
            window_number=window_number,
            previous_window_id=previous_state.window_id if previous_state else None,
            pinned_context=pinned, retained_context=retained, capsule=capsule,
            active_tail=tail + [{"event_type": "environment_observation", "payload": latest_observation}],
            workspace_manifest=manifest,
            evidence_index={e.event_id: {"source": e.source, "type": e.event_type} for e in evidence},
        )
        state.estimated_tokens = estimate_tokens(state.model_dump(mode="json"))
        if state.estimated_tokens > token_budget:
            # Tail and retrieved evidence are expendable; pinned constraints never are.
            while state.retained_context and state.estimated_tokens > token_budget:
                state.retained_context.pop(); state.estimated_tokens = estimate_tokens(state.model_dump(mode="json"))
            while len(state.active_tail) > 1 and state.estimated_tokens > token_budget:
                state.active_tail.pop(0); state.estimated_tokens = estimate_tokens(state.model_dump(mode="json"))
            if state.estimated_tokens > token_budget:
                state.capsule.uncertainty_flags.append("Context exceeds budget because active constraints were preserved")
        return state


class CompactionEngine:
    def __init__(self, store: EventStore, extractor: CapsuleExtractor | None = None, utilization_threshold: float = 0.80) -> None:
        self.store = store
        self.extractor = extractor or RuleBasedExtractor()
        self.utilization_threshold = utilization_threshold
        self.reconstructor = ContextReconstructionEngine(store)

    def compact(self, previous_state: ContextState | None, new_events: list[Event], token_budget: int) -> ContextState:
        previous_capsule = previous_state.capsule if previous_state else None
        candidate = self.extractor.extract(previous_capsule, new_events)
        pointers = [p.event_id for p in candidate.evidence_pointers]
        if not self.store.event_ids_exist(pointers):
            raise ValueError("compaction rejected: capsule references missing events")
        active_origins = [c.origin_event_id for c in candidate.constraints if c.active]
        if not self.store.event_ids_exist(active_origins):
            raise ValueError("compaction rejected: active constraint has invalid provenance")
        agent_id = new_events[-1].agent_id if new_events else previous_state.agent_id
        session_id = new_events[-1].session_id if new_events else previous_state.session_id
        state = self.reconstructor.reconstruct_context(
            agent_id, session_id, {}, token_budget, candidate, previous_state,
        )
        event = self.store.append(
            agent_id=agent_id, session_id=session_id, event_type="context_compaction",
            payload={"window_id": state.window_id, "version": candidate.version,
                     "previous_window_id": state.previous_window_id},
            source="capsule.compaction", related_event_ids=pointers,
        )
        state.checkpoint_id = event.event_id
        return state

