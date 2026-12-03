from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from .events import EventStore
from .schemas import AgentMessage


class SharedArtifactStore:
    """Minimal append-only async mailbox; messages are claims, not facts."""

    def __init__(self, event_store: EventStore) -> None:
        self.store = event_store

    def publish(self, sender: str, receiver: str, message_type: str, payload: dict[str, Any], evidence_references: list[str] | None = None) -> AgentMessage:
        message = AgentMessage(
            message_id=str(uuid.uuid4()), sender=sender, receiver=receiver,
            message_type=message_type, payload=payload,
            evidence_references=evidence_references or [],
        )
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?)",
                (message.message_id, message.sender, message.receiver, message.message_type,
                 json.dumps(message.payload, sort_keys=True), message.timestamp.isoformat(),
                 json.dumps(message.evidence_references)),
            )
        return message

    def receive(self, agent_id: str, after: str | None = None) -> list[AgentMessage]:
        query = "SELECT * FROM messages WHERE (receiver=? OR receiver='broadcast')"
        args: list[Any] = [agent_id]
        if after:
            query += " AND timestamp>?"; args.append(after)
        query += " ORDER BY timestamp, rowid"
        rows = self.store._connection.execute(query, args).fetchall()
        return [AgentMessage(
            message_id=r["message_id"], sender=r["sender"], receiver=r["receiver"],
            message_type=r["message_type"], payload=json.loads(r["payload"]),
            timestamp=r["timestamp"], evidence_references=json.loads(r["evidence_references"]),
        ) for r in rows]

