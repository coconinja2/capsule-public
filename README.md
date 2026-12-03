# Capsule

Research prototype for preserving an agent’s execution state and retrieving long-term memories across context resets. Its state layer tracks facts, plans, constraints, provenance, and checkpoint lineage. Its recall path stores episodes and supports lexical and associative retrieval.

## LongMemEval-S results

| Configuration | Result | Status |
|---|---:|---|
| Capsule GPT-4.1, 8K retrieved evidence | 373/500 (74.6%) | Complete |
| Capsule GPT-5.4, 44K episode replay | 468 correct / 496 judged; four unscored | Incomplete, stopped |
| Hindsight published result | 473/500 (94.6%) | External published reference |
| Hindsight public answers with our GPT-4o judge | 469/500 (93.8%) | Judge audit |

Capsule did not beat Hindsight’s published result. Even four correct answers in the unscored cases would give 472/500. The 97/100 development result is not a full benchmark score. Different reader models and budgets prevent a controlled architecture comparison.

The complete raw benchmark outputs remain private because they contain conversation transcripts and prompts. This public repository contains source code, tests, architecture notes, and aggregate result summaries. It has a fresh Git history without private archives or credentials.

**Paid API calls are disabled.** `API_DISABLED` is part of the project. Do not remove it or run model evaluations without explicit authorization and a spending cap. No API key is included.

Install development dependencies with `pip install -e '.[dev,bench]'`; the core offline tests pass without external data (51 tests). Some benchmark integration tests require upstream benchmark files and a cached tokenizer. Reproducing paid benchmark runs requires obtaining the public datasets separately and deliberately re-enabling API access.
