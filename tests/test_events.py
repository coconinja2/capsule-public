import sqlite3

import pytest

from capsule.events import EventStore


def test_event_store_append_query_search_and_immutability():
    store = EventStore()
    event = store.append(agent_id="a", session_id="s", event_type="user_message", payload={"text": "alpha constraint"}, source="user")
    assert store.get(event.event_id) == event
    assert store.query(agent_id="a", session_id="s") == [event]
    assert store.search("alpha", agent_id="a")[0].event_id == event.event_id
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        store._connection.execute("UPDATE events SET source='x' WHERE event_id=?", (event.event_id,))
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        store._connection.execute("DELETE FROM events WHERE event_id=?", (event.event_id,))


def test_filters_and_related_ids_round_trip():
    store = EventStore()
    first = store.append(agent_id="a", session_id="s", event_type="decision", payload={"decision": "use sqlite"}, source="agent")
    second = store.append(agent_id="a", session_id="s", event_type="tool_result", payload={"ok": True}, source="tool", related_event_ids=[first.event_id])
    assert store.query(event_type="tool_result")[0].related_event_ids == [first.event_id]
    assert store.event_ids_exist([first.event_id, second.event_id])
    assert not store.event_ids_exist(["missing"])

