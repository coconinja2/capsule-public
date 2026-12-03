from __future__ import annotations

import json
import os
import re
import urllib.request
import uuid
from typing import Protocol

from .schemas import (
    CompactionCapsule, ConstraintRecord, Event, EvidencePointer, MemoryRecord,
)


class CapsuleExtractor(Protocol):
    def extract(self, previous: CompactionCapsule | None, events: list[Event]) -> CompactionCapsule: ...


class RuleBasedExtractor:
    """Deterministic extractor for tests and offline runs.

    Applications should send explicit structured metadata where possible. Text
    patterns are intentionally conservative: unsupported prose remains evidence,
    not a fabricated fact.
    """

    def extract(self, previous: CompactionCapsule | None, events: list[Event]) -> CompactionCapsule:
        capsule = previous.model_copy(deep=True) if previous else CompactionCapsule()
        capsule.parent_version = previous.version if previous else None
        capsule.version = (previous.version + 1) if previous else 1
        for event in events:
            payload = event.payload
            text = str(payload.get("text", payload.get("content", "")))
            if payload.get("objective"):
                capsule.objective = str(payload["objective"])
            elif event.event_type == "user_message" and not capsule.objective:
                capsule.objective = text

            if "constraint" in payload:
                self._add_constraint(capsule, event, payload["constraint"])
            self._extract_salary_constraint(capsule, event, text, payload)

            mapping = {
                "decision": ("decisions", "decision"), "discovery": ("discoveries", "fact"),
                "hypothesis": ("hypotheses", "hypothesis"), "failure": ("failures", "failure"),
                "completed": ("completed", "completed"), "plan": ("plan", "plan"),
                "unresolved": ("unresolved", "unresolved"), "artifact": ("artifacts", "artifact"),
                "process": ("processes", "process"), "dependency": ("dependencies", "dependency"),
                "next_action": ("next_actions", "action"),
            }
            for key, (field, kind) in mapping.items():
                if key in payload:
                    value = payload[key]
                    item = MemoryRecord(
                        record_id=str(payload.get("record_id", uuid.uuid4())), content=str(value), kind=kind,
                        status=str(payload.get("status", "active")), provenance=[event.event_id],
                        confidence=float(payload.get("confidence", 1.0)), scope=payload.get("scope"),
                        metadata=dict(payload.get("metadata", {})),
                    )
                    self._upsert(getattr(capsule, field), item)
            capsule.evidence_pointers.append(EvidencePointer(event_id=event.event_id, reason=event.event_type))
        capsule.evidence_pointers = list({p.event_id: p for p in capsule.evidence_pointers}.values())
        return CompactionCapsule.model_validate(capsule.model_dump())

    @staticmethod
    def _upsert(items: list[MemoryRecord], item: MemoryRecord) -> None:
        for index, old in enumerate(items):
            if old.record_id == item.record_id:
                items[index] = item
                return
        items.append(item)

    def _add_constraint(self, capsule: CompactionCapsule, event: Event, raw: object) -> None:
        data = raw if isinstance(raw, dict) else {"content": str(raw)}
        record_id = str(data.get("record_id", uuid.uuid4()))
        supersedes = data.get("supersedes")
        if supersedes:
            for old in capsule.constraints:
                if old.record_id == supersedes:
                    old.active = False
        item = ConstraintRecord(
            record_id=record_id, content=str(data.get("content", "")),
            scope=str(data.get("scope", "global")), origin_event_id=event.event_id,
            active=bool(data.get("active", True)), hard=bool(data.get("hard", True)),
            supersedes=supersedes, confidence=float(data.get("confidence", 1.0)),
            metadata=dict(data.get("metadata", {})),
        )
        capsule.constraints = [c for c in capsule.constraints if c.record_id != record_id] + [item]

    def _extract_salary_constraint(self, capsule: CompactionCapsule, event: Event, text: str, payload: dict) -> None:
        match = re.search(r"\$(\d{2,4})K", text, re.IGNORECASE)
        if not match or event.event_type != "user_message":
            return
        scope = str(payload.get("scope", "primary-job-search"))
        record_id = f"salary:{scope}:{match.group(1)}"
        existing = next((c for c in reversed(capsule.constraints) if c.scope == scope and c.metadata.get("type") == "min_salary" and c.active), None)
        if existing and existing.record_id != record_id:
            existing.active = False
        if not any(c.record_id == record_id for c in capsule.constraints):
            capsule.constraints.append(ConstraintRecord(
                record_id=record_id, content=f"minimum salary ${match.group(1)}K", scope=scope,
                origin_event_id=event.event_id, supersedes=existing.record_id if existing else None,
                metadata={"type": "min_salary", "value": int(match.group(1)) * 1000},
            ))


class OpenAICompatibleExtractor:
    """Minimal structured-output adapter; credentials are environment-only."""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY") -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key_env = api_key_env

    def extract(self, previous: CompactionCapsule | None, events: list[Event]) -> CompactionCapsule:
        key = os.getenv(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is required for LLM mode")
        prompt = {
            "previous_capsule": previous.model_dump(mode="json") if previous else None,
            "events": [e.model_dump(mode="json") for e in events],
            "rules": "Preserve provenance. Separate facts, hypotheses, plans. Mark superseded constraints inactive. Do not infer unsupported claims.",
        }
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": json.dumps(prompt)}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "compaction_capsule", "strict": True, "schema": CompactionCapsule.model_json_schema()},
            },
            "temperature": 0,
        }
        from capsule.api_access import require_api_enabled
        require_api_enabled()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        content = result["choices"][0]["message"]["content"]
        return CompactionCapsule.model_validate_json(content)

