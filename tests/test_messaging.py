from capsule.events import EventStore
from capsule.messaging import SharedArtifactStore


def test_async_messages_are_append_only_claims_with_provenance():
    store = SharedArtifactStore(EventStore())
    first = store.publish("a", "b", "discovery", {"claim": "limit=100"}, ["e1"])
    correction = store.publish("a", "b", "correction", {"claim": "limit=80", "supersedes": first.message_id}, ["e2"])
    messages = store.receive("b")
    assert [m.message_type for m in messages] == ["discovery", "correction"]
    assert messages[0].evidence_references == ["e1"]
    assert messages[1].payload["supersedes"] == first.message_id

