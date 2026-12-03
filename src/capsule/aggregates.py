"""Exact corpus-wide aggregates for questions that require complete coverage.

Inputs must be complete, non-overlapping source units, not retrieval snippets.
These operators count lexical occurrences, not semantic objects or ownership.
"""
from collections import Counter
from dataclasses import dataclass
import re
from typing import Iterable

from .working_memory import MemorySource

_WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_NUMBER_WORDS = dict(zip('one two three four five six seven eight nine ten'.split(), range(1, 11)))


@dataclass(frozen=True)
class WordFrequency:
    word: str
    count: int
    source_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class FrequencyEvidence:
    requested: int
    source_ids: tuple[str, ...]
    frequencies: tuple[WordFrequency, ...]
    cutoff_tied: bool

    def exact_answer(self) -> str | None:
        """Emit a verified lexical result without an LLM rewriting identifiers."""
        if self.cutoff_tied or not self.frequencies:
            return None
        return ', '.join(item.word for item in self.frequencies)

    def render(self) -> str:
        lines = ['Exact lexical word counts across the complete source collection.',
                 'Counting rule: case-insensitive word tokens; punctuation and numbers excluded.',
                 f'Sources scanned: {len(self.source_ids)}. Requested top count: {self.requested}.']
        for item in self.frequencies:
            lines.append(f'{item.word}: {item.count} occurrences')
        if self.cutoff_tied:
            lines.append('The cutoff is tied; all words with the cutoff count are listed.')
        return '\n'.join(lines)


def frequency_request(query: str) -> int | None:
    """Conservative intent gate; does not infer semantic item-count questions."""
    query = query.lower()
    match = re.search(r'\b(?:top\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+'
                      r'(?:most\s+)?(?:common|frequent|frequently(?:\s+appeared)?)\s+words\b', query)
    if not match:
        return None
    count = int(match[1]) if match[1].isdigit() else _NUMBER_WORDS[match[1]]
    return count if 1 <= count <= 100 else None


def word_frequency_evidence(sources: Iterable[MemorySource], count: int) -> FrequencyEvidence:
    if not 1 <= count <= 100:
        raise ValueError('Top count must be between 1 and 100')
    totals, provenance, ids = Counter(), {}, []
    for source in sources:
        if source.source_id in provenance:
            raise ValueError('Duplicate source IDs would double-count the source')
        counts = Counter(word.casefold() for word in _WORD.findall(source.text))
        totals.update(counts)
        provenance[source.source_id] = counts
        ids.append(source.source_id)
    ranked = sorted(totals.items(), key=lambda x: (-x[1], x[0]))
    cutoff = ranked[min(count, len(ranked)) - 1][1] if ranked else 0
    kept = [(word, n) for word, n in ranked if n >= cutoff]
    rows = tuple(WordFrequency(word, n, tuple((sid, provenance[sid][word]) for sid in ids if provenance[sid][word]))
                 for word, n in kept)
    return FrequencyEvidence(count, tuple(ids), rows, len(rows) > count)
