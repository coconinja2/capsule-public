# Cognitive memory path

## Research claim

Capsule does not claim to simulate a brain. It tests whether a small set of computational
mechanisms inspired by human memory improve long-horizon agent performance over a one-shot
retrieval baseline. Every mechanism is separable so it can be removed when it fails an ablation.

## Implemented mechanisms

1. **Event encoding** stores episodes separately from semantic state. Explicit goal, entity, time,
   context, and prediction-error changes mark event boundaries.
2. **Surprise weighting** measures novelty against recent episodes and accepts an external
   prediction-error signal. Surprise affects retrieval but never deletes low-surprise evidence.
3. **Pattern-separated bindings** retain exact key/value associations inside their source episode.
4. **Semantic consolidation** groups facts by subject/relation, selects the latest valid value,
   records supporting episodes, and retains superseded values.
5. **Hybrid recall** fuses SQLite FTS5 ranking with explicit entity/binding cues, retrieval feedback,
   and bounded spreading activation over shared entities, goals, facts, terms, and sequence.
6. **Gated workspace** reports which query cues have evidence and which remain unresolved.
7. **Deterministic operators** currently support distinct counting, date differences, minima such as
   personal-best times, exact bindings, and current consolidated state.
8. **Retrieval feedback** is appended as immutable events. Successful used episodes receive a small
   future ranking benefit; original episodes remain unchanged.

The public entry point is `CognitiveMemoryEngine` in `src/capsule/cognitive.py`.

## First external-data scan

The scan in `scripts/run_cognitive_retrieval_scan.py` uses the same deterministic 12 LongMemEval-S
cases as the original pilot, retrieves five sessions, and evaluates only official gold-session
coverage.

| Method | Recall-any@5 | Recall-all@5 |
|---|---:|---:|
| One-shot FTS5 | 91.7% | 91.7% |
| Hybrid lexical + associative | 100.0% | 91.7% |

The hybrid path recovered one of four required sessions for the prior total multi-session miss. It
did not recover the entire evidence set, so answer generation would still lack three required
updates. An initial associative-only version also displaced a relevant preference session and
dropped recall-all to 83.3%; keeping BM25 as a strong retrieval arm fixed that regression. This is
evidence against unconstrained spreading activation and for rank fusion with coverage checks.

This result has `N=12`, uses answer-session labels only for evaluation, and does not run an answer
model or official QA judge. It establishes integration behavior, not statistical superiority.

## Required next ablations

1. Add a structured-output episode/fact extractor and measure its precision before using its facts.
2. Replace session-sized episodes with turn/event episodes, then expand winning events back to their
   source session for the official retrieval metric.
3. Add evidence-set completion that searches for missing state versions rather than merely related
   text.
4. Run the full 500-question LongMemEval-S retrieval evaluation at fixed top-k and token budgets.
5. Generate answers using the same reader model for FTS5, hybrid recall, and hybrid plus operators.
6. Run the official judge and report question-type accuracy, latency, and context tokens.
7. Adapt structure-aware encoding to LongBench tables, code symbols, dialogue turns, and headings.

Acceptance remains empirical: a mechanism stays only if it improves answer accuracy, evidence
coverage, or token efficiency under a controlled same-model comparison.
