from __future__ import annotations

import math
import re
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Iterable, Literal

from pydantic import BaseModel, Field

from .events import EventStore
from .working_memory import MemorySource, WorkingMemory, pack_working_memory


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
}


def terms(text: str) -> set[str]:
    normalized = re.sub(r"[_:]+", " ", text.lower())
    return {
        token for token in re.findall(r"[a-z0-9][a-z0-9-]*", normalized)
        if len(token) > 1 and token not in _STOPWORDS
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


class CognitiveFact(BaseModel):
    subject: str
    relation: str
    value: Any
    valid_at: str | None = None
    confidence: float = Field(default=1.0, ge=0, le=1)

    @property
    def key(self) -> str:
        return f"{self.subject.lower()}::{self.relation.lower()}"


class Episode(BaseModel):
    episode_id: str
    source_event_id: str
    content: str
    goal: str = ""
    entities: list[str] = Field(default_factory=list)
    facts: list[CognitiveFact] = Field(default_factory=list)
    bindings: dict[str, Any] = Field(default_factory=dict)
    event_time: str | None = None
    predecessor_id: str | None = None
    boundary_reasons: list[str] = Field(default_factory=list)
    surprise: float = Field(default=0.5, ge=0, le=1)
    access_count: int = 0
    success_count: int = 0

    @property
    def vocabulary(self) -> set[str]:
        value = " ".join(
            [self.content, self.goal, *self.entities, *self.bindings.keys(),
             *(str(v) for v in self.bindings.values()),
             *(f"{f.subject} {f.relation} {f.value}" for f in self.facts)]
        )
        return terms(value)


class SemanticMemory(BaseModel):
    key: str
    subject: str
    relation: str
    value: Any
    valid_at: str | None = None
    confidence: float = Field(default=1.0, ge=0, le=1)
    evidence_episode_ids: list[str] = Field(default_factory=list)
    superseded_values: list[Any] = Field(default_factory=list)


class EvidenceSlot(BaseModel):
    cue: str
    episode_ids: list[str] = Field(default_factory=list)
    filled: bool = False


class RecallTrace(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    episodes: list[Episode]
    semantic_memories: list[SemanticMemory]
    evidence_slots: list[EvidenceSlot]
    iterations: int
    unresolved_cues: list[str] = Field(default_factory=list)


class CognitiveAnswer(BaseModel):
    answer: Any | None = None
    operation: Literal["count", "date_difference", "minimum", "binding", "current_state", "recall"]
    supported: bool
    evidence_episode_ids: list[str] = Field(default_factory=list)
    explanation: str = ""


class CognitiveMemoryEngine:
    """A deterministic cognitive-memory substrate.

    The engine deliberately separates mechanisms that can be ablated: event
    boundaries, surprise-weighted episodic encoding, semantic consolidation,
    spreading activation, working-memory slots, and deterministic operators.
    LLM extraction can populate the same structured observation contract later.
    """

    def __init__(self, store: EventStore) -> None:
        self.store = store

    def observe(
        self, *, agent_id: str, session_id: str, text: str, goal: str = "",
        entities: Iterable[str] = (), facts: Iterable[CognitiveFact | dict[str, Any]] = (),
        bindings: dict[str, Any] | None = None, event_time: str | None = None,
        prediction_error: float | None = None, source: str = "cognitive.observe",
    ) -> Episode:
        previous = self._episodes(agent_id, session_id)
        predecessor = previous[-1] if previous else None
        parsed_facts = [fact if isinstance(fact, CognitiveFact) else CognitiveFact.model_validate(fact) for fact in facts]
        entity_list = sorted({str(entity) for entity in entities})
        vocabulary = terms(" ".join([text, goal, *entity_list]))

        similarities = [jaccard(vocabulary, episode.vocabulary) for episode in previous[-20:]]
        novelty = 1.0 - max(similarities, default=0.0)
        surprise = max(novelty, prediction_error or 0.0)

        boundary: list[str] = []
        if predecessor:
            if goal and predecessor.goal and goal != predecessor.goal:
                boundary.append("goal_change")
            previous_entities = set(predecessor.entities)
            if entity_list and previous_entities and not (set(entity_list) & previous_entities):
                boundary.append("entity_change")
            if jaccard(vocabulary, predecessor.vocabulary) < 0.12:
                boundary.append("context_change")
            if event_time and predecessor.event_time and event_time != predecessor.event_time:
                boundary.append("time_change")
        else:
            boundary.append("stream_start")
        if prediction_error is not None and prediction_error >= 0.5:
            boundary.append("prediction_error")

        payload = {
            "episode_id": str(uuid.uuid4()), "content": text, "goal": goal,
            "entities": entity_list, "facts": [fact.model_dump(mode="json") for fact in parsed_facts],
            "bindings": bindings or {}, "event_time": event_time,
            "predecessor_id": predecessor.episode_id if predecessor else None,
            "boundary_reasons": boundary, "surprise": round(surprise, 6),
        }
        related = [predecessor.source_event_id] if predecessor else []
        event = self.store.append(
            agent_id=agent_id, session_id=session_id, event_type="cognitive_episode",
            payload=payload, source=source, related_event_ids=related,
        )
        return Episode(source_event_id=event.event_id, **payload)

    def consolidate(self, *, agent_id: str, session_id: str) -> list[SemanticMemory]:
        episodes = self._episodes(agent_id, session_id)
        grouped: dict[str, list[tuple[Episode, CognitiveFact]]] = defaultdict(list)
        for episode in episodes:
            for fact in episode.facts:
                grouped[fact.key].append((episode, fact))

        memories: list[SemanticMemory] = []
        for key, candidates in sorted(grouped.items()):
            ordered = sorted(candidates, key=lambda item: self._temporal_key(item[1].valid_at or item[0].event_time, item[0].episode_id))
            latest_episode, latest = ordered[-1]
            support = [episode.episode_id for episode, fact in ordered if fact.value == latest.value]
            superseded: list[Any] = []
            for _, fact in ordered[:-1]:
                if fact.value != latest.value and fact.value not in superseded:
                    superseded.append(fact.value)
            confidence = 1.0 - math.prod(1.0 - fact.confidence for _, fact in ordered if fact.value == latest.value)
            memories.append(SemanticMemory(
                key=key, subject=latest.subject, relation=latest.relation, value=latest.value,
                valid_at=latest.valid_at or latest_episode.event_time,
                confidence=confidence, evidence_episode_ids=support,
                superseded_values=superseded,
            ))

        if memories:
            self.store.append(
                agent_id=agent_id, session_id=session_id, event_type="semantic_consolidation",
                payload={"memories": [memory.model_dump(mode="json") for memory in memories]},
                source="cognitive.consolidate",
                related_event_ids=[episode.source_event_id for episode in episodes],
            )
        return memories

    def recall(
        self, query: str, *, agent_id: str, session_id: str, limit: int = 8,
        max_iterations: int = 3,
    ) -> RecallTrace:
        episodes = self._episodes(agent_id, session_id)
        semantic = self._latest_semantic(agent_id, session_id) or self._derive_semantic(episodes)
        query_terms = terms(query)
        query_entities = {token for token in query_terms if any(token in {e.lower() for e in episode.entities} for episode in episodes)}

        scores: dict[str, float] = {}
        seeds: set[str] = set()
        by_id = {episode.episode_id: episode for episode in episodes}
        by_source = {episode.source_event_id: episode.episode_id for episode in episodes}
        lexical_events = self.store.search(
            " ".join(sorted(query_terms)), agent_id=agent_id, session_id=session_id,
            limit=max(20, limit * 4),
        )
        lexical_rank = {
            by_source[event.event_id]: rank
            for rank, event in enumerate(lexical_events)
            if event.event_id in by_source
        }
        for episode in episodes:
            overlap = query_terms & episode.vocabulary
            lexical = len(overlap) / max(1, len(query_terms))
            bm25 = 0.8 / (1 + lexical_rank[episode.episode_id]) if episode.episode_id in lexical_rank else 0.0
            entity_bonus = 0.25 * len(query_entities & {e.lower() for e in episode.entities})
            binding_bonus = 0.5 if any(str(key).lower() in query.lower() for key in episode.bindings) else 0.0
            feedback = 0.05 * math.log1p(episode.success_count)
            if overlap or entity_bonus or binding_bonus:
                seeds.add(episode.episode_id)
            scores[episode.episode_id] = lexical + bm25 + entity_bonus + binding_bonus + feedback + 0.05 * episode.surprise

        selected: set[str] = seeds
        frontier = set(sorted(selected, key=scores.get, reverse=True)[: max(2, min(limit, 4))])
        iterations = 1
        while frontier and iterations < max_iterations:
            expanded: set[str] = set()
            for source_id in frontier:
                source = by_id[source_id]
                for candidate in episodes:
                    if candidate.episode_id in selected:
                        continue
                    association = self._association(source, candidate)
                    if association >= 0.18:
                        propagated = scores[source_id] * association * 0.55
                        if propagated > scores.get(candidate.episode_id, 0.0):
                            scores[candidate.episode_id] = propagated
                        expanded.add(candidate.episode_id)
            selected |= expanded
            frontier = expanded
            iterations += 1

        ranked = sorted((episode for episode in episodes if episode.episode_id in selected), key=lambda episode: scores[episode.episode_id], reverse=True)
        chosen = self._diverse_top_k(ranked, scores, limit)
        slots = [EvidenceSlot(cue=cue) for cue in sorted(query_terms)]
        for slot in slots:
            slot.episode_ids = [episode.episode_id for episode in chosen if slot.cue in episode.vocabulary]
            slot.filled = bool(slot.episode_ids)
        unresolved = [slot.cue for slot in slots if not slot.filled]
        relevant_semantic = [memory for memory in semantic if terms(f"{memory.subject} {memory.relation}") & query_terms]
        return RecallTrace(
            query=query, episodes=chosen, semantic_memories=relevant_semantic,
            evidence_slots=slots, iterations=iterations, unresolved_cues=unresolved,
        )

    def working_memory(
        self, trace: RecallTrace, *, max_tokens: int, count_tokens: Callable[[str], int],
    ) -> WorkingMemory:
        return pack_working_memory(trace.query,
            [MemorySource(e.episode_id, e.content, e.event_time) for e in trace.episodes],
            max_tokens=max_tokens, count_tokens=count_tokens)

    def answer(self, trace: RecallTrace) -> CognitiveAnswer:
        query = trace.query.lower()
        episode_ids = [episode.episode_id for episode in trace.episodes]

        if re.search(r"\b(how many|number of|count)\b", query):
            candidates: dict[str, set[str]] = defaultdict(set)
            for episode in trace.episodes:
                for fact in episode.facts:
                    relevance = len(terms(fact.relation) & terms(query))
                    if relevance:
                        candidates[fact.relation].add(str(fact.value))
            if candidates:
                relation, values = max(candidates.items(), key=lambda item: (len(item[1]), len(terms(item[0]) & terms(query))))
                return CognitiveAnswer(
                    answer=len(values), operation="count", supported=True,
                    evidence_episode_ids=episode_ids,
                    explanation=f"counted {len(values)} distinct values for {relation}",
                )

        if re.search(r"\b(days?|time)\b", query) and re.search(r"\b(between|passed|elapsed|apart)\b", query):
            dated = [(episode, self._parse_datetime(episode.event_time)) for episode in trace.episodes]
            dated = [(episode, value) for episode, value in dated if value is not None]
            if len(dated) >= 2:
                ordered = sorted(dated, key=lambda item: item[1])
                delta = ordered[-1][1] - ordered[0][1]
                return CognitiveAnswer(
                    answer=abs(delta.days), operation="date_difference", supported=True,
                    evidence_episode_ids=[ordered[0][0].episode_id, ordered[-1][0].episode_id],
                    explanation="subtracted the earliest relevant event date from the latest",
                )

        if re.search(r"\b(best|fastest|lowest|minimum)\b", query):
            values: list[tuple[float, Any, str]] = []
            for episode in trace.episodes:
                for fact in episode.facts:
                    parsed = self._numeric_value(fact.value)
                    if parsed is not None:
                        values.append((parsed, fact.value, episode.episode_id))
            if values:
                _, original, episode_id = min(values, key=lambda item: item[0])
                return CognitiveAnswer(
                    answer=original, operation="minimum", supported=True,
                    evidence_episode_ids=[episode_id], explanation="selected the minimum comparable value",
                )

        for episode in trace.episodes:
            for key, value in episode.bindings.items():
                if str(key).lower() in query:
                    return CognitiveAnswer(
                        answer=value, operation="binding", supported=True,
                        evidence_episode_ids=[episode.episode_id], explanation=f"resolved exact binding for {key}",
                    )

        if trace.semantic_memories:
            memory = max(trace.semantic_memories, key=lambda item: item.confidence)
            return CognitiveAnswer(
                answer=memory.value, operation="current_state", supported=True,
                evidence_episode_ids=memory.evidence_episode_ids,
                explanation=f"used current consolidated value for {memory.key}",
            )

        return CognitiveAnswer(
            answer=None, operation="recall", supported=False,
            evidence_episode_ids=episode_ids, explanation="evidence requires model reasoning",
        )

    def record_feedback(
        self, trace: RecallTrace, *, agent_id: str, session_id: str,
        used_episode_ids: Iterable[str], success: bool,
    ) -> None:
        used = sorted(set(used_episode_ids))
        self.store.append(
            agent_id=agent_id, session_id=session_id, event_type="retrieval_feedback",
            payload={"trace_id": trace.trace_id, "query": trace.query,
                     "retrieved_episode_ids": [episode.episode_id for episode in trace.episodes],
                     "used_episode_ids": used, "success": success},
            source="cognitive.feedback",
            related_event_ids=[episode.source_event_id for episode in trace.episodes],
        )

    def _episodes(self, agent_id: str, session_id: str) -> list[Episode]:
        feedback: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
        for event in self.store.query(agent_id=agent_id, session_id=session_id, event_type="retrieval_feedback"):
            retrieved = event.payload.get("retrieved_episode_ids", [])
            used = set(event.payload.get("used_episode_ids", []))
            success = bool(event.payload.get("success"))
            for episode_id in retrieved:
                accesses, successes = feedback[episode_id]
                feedback[episode_id] = (accesses + 1, successes + int(success and episode_id in used))
        result = []
        for event in self.store.query(agent_id=agent_id, session_id=session_id, event_type="cognitive_episode"):
            payload = dict(event.payload)
            accesses, successes = feedback[payload["episode_id"]]
            result.append(Episode(
                source_event_id=event.event_id, access_count=accesses,
                success_count=successes, **payload,
            ))
        return result

    def _latest_semantic(self, agent_id: str, session_id: str) -> list[SemanticMemory]:
        events = self.store.query(agent_id=agent_id, session_id=session_id, event_type="semantic_consolidation")
        if not events:
            return []
        return [SemanticMemory.model_validate(item) for item in events[-1].payload["memories"]]

    @staticmethod
    def _derive_semantic(episodes: list[Episode]) -> list[SemanticMemory]:
        latest: dict[str, tuple[Episode, CognitiveFact]] = {}
        for episode in episodes:
            for fact in episode.facts:
                latest[fact.key] = (episode, fact)
        return [SemanticMemory(
            key=key, subject=fact.subject, relation=fact.relation, value=fact.value,
            valid_at=fact.valid_at or episode.event_time,
            confidence=fact.confidence, evidence_episode_ids=[episode.episode_id],
        ) for key, (episode, fact) in latest.items()]

    @staticmethod
    def _association(left: Episode, right: Episode) -> float:
        lexical = jaccard(left.vocabulary, right.vocabulary)
        entity = jaccard({e.lower() for e in left.entities}, {e.lower() for e in right.entities})
        goal = 1.0 if left.goal and left.goal == right.goal else 0.0
        sequential = 1.0 if left.episode_id == right.predecessor_id or right.episode_id == left.predecessor_id else 0.0
        fact_keys = jaccard({f.key for f in left.facts}, {f.key for f in right.facts})
        return 0.25 * lexical + 0.25 * entity + 0.15 * goal + 0.15 * sequential + 0.20 * fact_keys

    @staticmethod
    def _diverse_top_k(ranked: list[Episode], scores: dict[str, float], limit: int) -> list[Episode]:
        chosen: list[Episode] = []
        remaining = list(ranked)
        while remaining and len(chosen) < limit:
            candidate = max(
                remaining,
                key=lambda item: scores[item.episode_id] - 0.25 * max(
                    (jaccard(item.vocabulary, other.vocabulary) for other in chosen), default=0.0,
                ),
            )
            chosen.append(candidate)
            remaining.remove(candidate)
        return chosen

    @staticmethod
    def _temporal_key(value: str | None, fallback: str) -> tuple[int, str]:
        parsed = CognitiveMemoryEngine._parse_datetime(value)
        return (int(parsed.timestamp()) if parsed else 0, fallback)

    @staticmethod
    def _parse_datetime(value: str | None) -> datetime | None:
        if not value:
            return None
        clean = re.sub(r"\s*\([A-Za-z]{3}\)\s*", " ", value).strip()
        for parser in (
            lambda text: datetime.fromisoformat(text),
            lambda text: datetime.strptime(text, "%Y/%m/%d %H:%M"),
            lambda text: datetime.strptime(text, "%Y/%m/%d"),
            lambda text: datetime.strptime(text, "%Y-%m-%d"),
        ):
            try:
                return parser(clean)
            except ValueError:
                pass
        return None

    @staticmethod
    def _numeric_value(value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        match = re.fullmatch(r"\s*(\d+):(\d{2})\s*", str(value))
        if match:
            return float(int(match.group(1)) * 60 + int(match.group(2)))
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(match.group()) if match else None

