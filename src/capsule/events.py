from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .schemas import Event


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY,
  agent_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  event_type TEXT NOT NULL,
  payload TEXT NOT NULL,
  source TEXT NOT NULL,
  related_event_ids TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_agent_time ON events(agent_id, timestamp);
CREATE INDEX IF NOT EXISTS events_session_time ON events(session_id, timestamp);
CREATE INDEX IF NOT EXISTS events_type_time ON events(event_type, timestamp);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(event_id UNINDEXED, payload, source);
CREATE TRIGGER IF NOT EXISTS events_fts_insert AFTER INSERT ON events BEGIN
  INSERT INTO events_fts(event_id, payload, source) VALUES (new.event_id, new.payload, new.source);
END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events BEGIN
  SELECT RAISE(ABORT, 'events are immutable');
END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events BEGIN
  SELECT RAISE(ABORT, 'events are immutable');
END;
CREATE TABLE IF NOT EXISTS checkpoints (
  checkpoint_id TEXT PRIMARY KEY,
  agent_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  context_state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  message_id TEXT PRIMARY KEY,
  sender TEXT NOT NULL,
  receiver TEXT NOT NULL,
  message_type TEXT NOT NULL,
  payload TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  evidence_references TEXT NOT NULL
);
"""


class EventStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(SCHEMA)

    def close(self) -> None:
        connection = getattr(self, "_connection", None)
        if connection is not None:
            connection.close()
            self._connection = None  # type: ignore[assignment]

    def __enter__(self) -> "EventStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._connection
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise

    def append(
        self, *, agent_id: str, session_id: str, event_type: str,
        payload: dict[str, Any], source: str,
        related_event_ids: list[str] | None = None, event_id: str | None = None,
    ) -> Event:
        event = Event(
            event_id=event_id or str(uuid.uuid4()), agent_id=agent_id,
            session_id=session_id, event_type=event_type, payload=payload,
            source=source, related_event_ids=related_event_ids or [],
        )
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (event.event_id, event.agent_id, event.session_id,
                 event.timestamp.isoformat(), event.event_type,
                 json.dumps(event.payload, sort_keys=True), event.source,
                 json.dumps(event.related_event_ids)),
            )
        return event

    def get(self, event_id: str) -> Event | None:
        row = self._connection.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def query(
        self, *, agent_id: str | None = None, session_id: str | None = None,
        event_type: str | None = None, start: datetime | None = None,
        end: datetime | None = None, limit: int = 1000,
    ) -> list[Event]:
        clauses, args = [], []
        for column, value in (("agent_id", agent_id), ("session_id", session_id), ("event_type", event_type)):
            if value is not None:
                clauses.append(f"{column}=?")
                args.append(value)
        if start:
            clauses.append("timestamp>=?"); args.append(start.isoformat())
        if end:
            clauses.append("timestamp<=?"); args.append(end.isoformat())
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = self._connection.execute(
            f"SELECT * FROM events{where} ORDER BY timestamp, rowid LIMIT ?", (*args, limit)
        ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def search(self, keyword: str, *, agent_id: str | None = None, session_id: str | None = None, limit: int = 20) -> list[Event]:
        terms = [term.replace('"', "") for term in keyword.split() if len(term) > 2]
        safe = " OR ".join(f'"{term}"' for term in terms)
        if not safe:
            return []
        rows = self._connection.execute(
            "SELECT e.* FROM events_fts f JOIN events e USING(event_id) "
            "WHERE events_fts MATCH ? AND (? IS NULL OR e.agent_id=?) "
            "AND (? IS NULL OR e.session_id=?) ORDER BY bm25(events_fts) LIMIT ?",
            (safe, agent_id, agent_id, session_id, session_id, limit),
        ).fetchall()
        return [self._row_to_event(row) for row in rows]

    def event_ids_exist(self, event_ids: list[str]) -> bool:
        if not event_ids:
            return True
        marks = ",".join("?" for _ in event_ids)
        count = self._connection.execute(
            f"SELECT COUNT(*) FROM events WHERE event_id IN ({marks})", event_ids
        ).fetchone()[0]
        return count == len(set(event_ids))

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            event_id=row["event_id"], agent_id=row["agent_id"], session_id=row["session_id"],
            timestamp=datetime.fromisoformat(row["timestamp"]), event_type=row["event_type"],
            payload=json.loads(row["payload"]), source=row["source"],
            related_event_ids=json.loads(row["related_event_ids"]),
        )

