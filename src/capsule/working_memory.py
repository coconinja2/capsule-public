"""Query-focused, source-preserving views over immutable episodic memories."""
from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable


_STOP = set("a an the how many did do i my from of or and to is are what which in was were have has it on at this that for with can could would you your".split())


@dataclass(frozen=True)
class MemorySource:
    source_id: str
    text: str
    timestamp: str | None = None


@dataclass(frozen=True)
class MemorySpan:
    source_id: str
    start: int
    end: int
    text: str
    role: str
    timestamp: str | None

    def render(self) -> str:
        return f"[source={self.source_id}; date={self.timestamp or 'unspecified'}; offsets={self.start}:{self.end}]\n{self.text}"


@dataclass(frozen=True)
class WorkingMemory:
    text: str
    spans: tuple[MemorySpan, ...]
    token_count: int


def _spans(source: MemorySource, max_characters: int = 1600) -> Iterable[MemorySpan]:
    turns = list(re.finditer(r"(?m)^(user|assistant|system):[ \t]*", source.text))
    if turns:
        boundaries = [(m.start(), turns[i + 1].start() if i + 1 < len(turns) else len(source.text), m[1])
                      for i, m in enumerate(turns)]
        contextual = []
        for i, (start, end, role) in enumerate(boundaries):
            body = source.text[turns[i].end():end].strip()
            if role == "user" and i and len(body) < 120 and re.search(r"\b(yes|no|it|that|those|they)\b", body, re.I):
                start = max(boundaries[i - 1][0], start - 500)
                role = "user_context"
            contextual.append((start, end, role))
        boundaries = contextual
    else:
        boundaries = [(m.start(), m.end(), "observation")
                      for m in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", source.text)]
    for start, end, role in boundaries:
        while start < end:
            stop = min(start + max_characters, end)
            if stop < end:
                boundary = source.text.rfind(" ", start + max_characters // 2, stop)
                if boundary > start:
                    stop = boundary
            if source.text[start:stop].strip():
                yield MemorySpan(source.source_id, start, stop, source.text[start:stop], role, source.timestamp)
            if stop == end:
                break
            start = max(start + 1, stop - 160)


def pack_working_memory(
    query: str, sources: Iterable[MemorySource], *, max_tokens: int,
    count_tokens: Callable[[str], int], max_spans: int = 32, role_policy: str = "legacy_personal",
) -> WorkingMemory:
    """Rank smaller spans, prefer first-person observations, and retain provenance.

    This changes the query-time view, never the underlying episodes. Distinct
    sources are not merged merely because they mention similar objects.
    """
    if role_policy not in {"legacy_personal", "balanced"}:
        raise ValueError("Unknown role policy")
    if max_tokens < 1 or max_spans < 1:
        return WorkingMemory("", (), 0)
    sources = list(sources)
    if len({s.source_id for s in sources}) != len(sources):
        raise ValueError("Memory source IDs must be unique")
    # Reference time is metadata, not a lexical retrieval cue.
    semantic_query = re.sub(r"(?m)^Question date:[^\n]*\n?", "", query)
    words = sorted({w for w in re.findall(r"[\w-]+", semantic_query.lower()) if len(w) > 1 and w not in _STOP})
    spans = list(span for source in sources for span in _spans(source))
    if not words or not spans:
        return WorkingMemory("", (), 0)
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE VIRTUAL TABLE fragments USING fts5(text, tokenize='porter unicode61')")
        connection.executemany("INSERT INTO fragments(rowid,text) VALUES (?,?)", [(i + 1, s.text) for i, s in enumerate(spans)])
        matches = connection.execute(
            "SELECT rowid, bm25(fragments) FROM fragments WHERE fragments MATCH ? ORDER BY bm25(fragments), rowid",
            (" OR ".join('"' + word + '"' for word in words),),
        ).fetchall()
    finally:
        connection.close()
    candidates = [(spans[index - 1], -rank * (2.0 if role_policy == "legacy_personal" and spans[index - 1].role.startswith("user") else 1.0))
                  for index, rank in matches]
    if role_policy == "legacy_personal" and re.search(r"\b(i|me|my|we|our)\b", semantic_query, re.I):
        assertions = [candidate for candidate in candidates if candidate[0].role.startswith("user")]
        if assertions:
            candidates = assertions
    selected: list[MemorySpan] = []
    counts: dict[str, int] = defaultdict(int)
    seen: set[tuple[str, str]] = set()
    source_order = {source.source_id: i for i, source in enumerate(sources)}

    def render(items: list[MemorySpan]) -> str:
        ordered = sorted(items, key=lambda s: (source_order[s.source_id], s.start))
        return "\n\n".join(s.render() for s in ordered)

    while candidates and len(selected) < max_spans:
        best = max(range(len(candidates)), key=lambda i: candidates[i][1] / (1 + 0.35 * counts[candidates[i][0].source_id]))
        span, _ = candidates.pop(best)
        key = (span.source_id, " ".join(span.text.split()))
        if key in seen:
            continue
        seen.add(key)
        if any(s.source_id == span.source_id and max(0, min(s.end, span.end) - max(s.start, span.start)) > 0.5 * min(s.end - s.start, span.end - span.start) for s in selected):
            continue
        if count_tokens(render(selected + [span])) > max_tokens:
            continue
        selected.append(span)
        counts[span.source_id] += 1
    ordered = tuple(sorted(selected, key=lambda s: (source_order[s.source_id], s.start)))
    text = render(selected)
    return WorkingMemory(text, ordered, count_tokens(text))
