import pytest

from capsule.engine import CompactionEngine, ContextReconstructionEngine
from capsule.events import EventStore
from capsule.extractors import RuleBasedExtractor
from capsule.schemas import CompactionCapsule, EvidencePointer


def test_compaction_preserves_and_supersedes_constraints():
    store = EventStore()
    one = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"text": "Find roles above $300K", "scope": "jobs"}, source="user")
    two = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"text": "Change it to $350K", "scope": "jobs"}, source="user")
    state = CompactionEngine(store).compact(None, [one, two], 2000)
    active = [c for c in state.capsule.constraints if c.active]
    assert [c.metadata["value"] for c in active] == [350000]
    old = next(c for c in state.capsule.constraints if c.metadata["value"] == 300000)
    assert not old.active
    assert active[0].supersedes == old.record_id
    assert state.checkpoint_id is not None


def test_invalid_provenance_rejects_compaction():
    class BadExtractor:
        def extract(self, previous, events):
            return CompactionCapsule(evidence_pointers=[EvidencePointer(event_id="missing", reason="bad")])
    store = EventStore()
    event = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"text": "hello"}, source="user")
    with pytest.raises(ValueError, match="missing events"):
        CompactionEngine(store, BadExtractor()).compact(None, [event], 1000)


def test_hard_constraint_survives_tiny_budget_with_uncertainty():
    store = EventStore()
    event = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"constraint": {"record_id": "never-delete", "content": "never delete user files", "scope": "global"}}, source="user")
    capsule = RuleBasedExtractor().extract(None, [event])
    state = ContextReconstructionEngine(store).reconstruct_context("a", "s", {}, 10, capsule)
    assert state.pinned_context[0]["record_id"] == "never-delete"
    assert any("exceeds budget" in flag for flag in state.capsule.uncertainty_flags)


def test_compaction_lineage_across_windows():
    store = EventStore(); engine = CompactionEngine(store)
    first = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"objective": "ship"}, source="user")
    state1 = engine.compact(None, [first], 2000)
    second = store.append(agent_id="a", session_id="s", event_type="decision", payload={"decision": "test first", "record_id": "d1"}, source="agent")
    state2 = engine.compact(state1, [second], 2000)
    assert state2.window_number == 2
    assert state2.previous_window_id == state1.window_id
    assert state2.capsule.parent_version == state1.capsule.version


def test_two_digit_k_salary_is_scoped():
    store = EventStore()
    event = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"text": "Find jobs above $70K", "scope": "friend"}, source="user")
    capsule = RuleBasedExtractor().extract(None, [event])
    assert capsule.constraints[0].metadata["value"] == 70000
    assert capsule.constraints[0].scope == "friend"

