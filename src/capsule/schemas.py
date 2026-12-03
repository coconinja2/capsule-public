from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)
    event_id: str
    agent_id: str
    session_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    event_type: str
    payload: dict[str, Any]
    source: str
    related_event_ids: list[str] = Field(default_factory=list)


class MemoryRecord(BaseModel):
    """A typed belief/state entry. Kind keeps facts distinct from plans."""

    record_id: str
    content: str
    kind: Literal[
        "fact", "hypothesis", "plan", "decision", "failure", "artifact",
        "process", "dependency", "action", "completed", "unresolved",
    ] = "fact"
    status: Literal["active", "pending", "completed", "failed", "superseded", "unknown"] = "active"
    provenance: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    scope: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConstraintRecord(BaseModel):
    record_id: str
    content: str
    scope: str
    origin_event_id: str
    active: bool = True
    hard: bool = True
    supersedes: str | None = None
    confidence: float = Field(default=1.0, ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidencePointer(BaseModel):
    event_id: str
    reason: str
    quote: str | None = None


class CompactionCapsule(BaseModel):
    objective: str = ""
    current_state: dict[str, Any] = Field(default_factory=dict)
    completed: list[MemoryRecord] = Field(default_factory=list)
    plan: list[MemoryRecord] = Field(default_factory=list)
    decisions: list[MemoryRecord] = Field(default_factory=list)
    discoveries: list[MemoryRecord] = Field(default_factory=list)
    hypotheses: list[MemoryRecord] = Field(default_factory=list)
    failures: list[MemoryRecord] = Field(default_factory=list)
    constraints: list[ConstraintRecord] = Field(default_factory=list)
    unresolved: list[MemoryRecord] = Field(default_factory=list)
    artifacts: list[MemoryRecord] = Field(default_factory=list)
    processes: list[MemoryRecord] = Field(default_factory=list)
    dependencies: list[MemoryRecord] = Field(default_factory=list)
    next_actions: list[MemoryRecord] = Field(default_factory=list)
    evidence_pointers: list[EvidencePointer] = Field(default_factory=list)
    version: int = 1
    parent_version: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
    uncertainty_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def active_constraints_are_unambiguous(self) -> "CompactionCapsule":
        active = [c.record_id for c in self.constraints if c.active]
        if len(active) != len(set(active)):
            raise ValueError("duplicate active constraint record_id")
        return self


class ContextState(BaseModel):
    session_id: str
    agent_id: str
    window_id: str
    window_number: int
    previous_window_id: str | None = None
    pinned_context: list[dict[str, Any]] = Field(default_factory=list)
    retained_context: list[dict[str, Any]] = Field(default_factory=list)
    capsule: CompactionCapsule = Field(default_factory=CompactionCapsule)
    active_tail: list[dict[str, Any]] = Field(default_factory=list)
    workspace_manifest: dict[str, Any] = Field(default_factory=dict)
    evidence_index: dict[str, Any] = Field(default_factory=dict)
    checkpoint_id: str | None = None
    estimated_tokens: int = 0


class ReconciliationIssue(BaseModel):
    issue_type: str
    severity: Literal["info", "warning", "error"] = "warning"
    description: str
    record_id: str | None = None
    evidence_event_ids: list[str] = Field(default_factory=list)
    verified: bool = False


class ReconciliationResult(BaseModel):
    issues: list[ReconciliationIssue] = Field(default_factory=list)
    verified_corrections: list[dict[str, Any]] = Field(default_factory=list)
    unavailable_observations: list[str] = Field(default_factory=list)


class AgentMessage(BaseModel):
    message_id: str
    sender: str
    receiver: str = "broadcast"
    message_type: str
    payload: dict[str, Any]
    timestamp: datetime = Field(default_factory=utc_now)
    evidence_references: list[str] = Field(default_factory=list)

