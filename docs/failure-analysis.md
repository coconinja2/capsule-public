# Failure analysis

Run analyzed: `20261106-224631-951d0d0c`, 10 seeds × 8 scenarios × 5 configurations = 400 cases. All prompts were capped at 700 estimated tokens. Full traces are in `benchmark_results/20261106-224631-951d0d0c.jsonl`.

## Observed ablations

- Sliding window failed all eight scenarios. Early constraints, completed steps, and corrections fell outside the tail; it also had no representation for current environment state.
- Rolling summary passed only unfinished work. Its untyped notes retained step labels, but it replaced the objective with later noise and did not represent scoped/superseded constraints, evidence, messages, or live observations.
- Structured capsule failed irrelevant-memory interference and stale environment. It preserved scoped state but had no original-evidence check and trusted the remembered process status.
- Capsule + evidence fixed interference by retrieving the project-specific original event. It still failed stale environment because evidence describes what was observed, not what exists now.
- Full Capsule passed all included deterministic validators by adding current-state reconciliation.

These outcomes are constructed ablations: each scenario isolates a capability, so success rates are not estimates of real-world prevalence.

## Bugs found during implementation

### Two-digit salary parsing

The first 400-case run scored Full Capsule at 87.5%. The friend-task `$70K` constraint was absent because the deterministic extractor accepted only three-digit `K` values. That broke task isolation. The regex now accepts two to four digits, and a regression test verifies scope and value. The invalidated trace remains in `benchmark_results/20261106-224538-71ad51fe.jsonl` for auditability; it is not the latest report.

### Unequal prompt budgets

The next run produced correct actions but serialized every provenance pointer into structured prompts, exceeding the 700-token cap. This made the baseline comparison unfair. Provenance remains in persistent storage, selected original events enter through evidence retrieval, and wholesale pointers are pruned from prompt-local state. A regression assertion now requires every baseline's mean prompt estimate to remain at or below 700. The superseded trace remains available as `benchmark_results/20261106-224602-5d6f81d6.jsonl` and is not reported as final.

### Connection lifecycle

Coverage runs surfaced unclosed in-memory SQLite connections. `EventStore` now supports explicit close, context management, and defensive finalization; the benchmark closes each scenario store.

## Remaining limitations

- No real-LLM run was performed, so completion quality, provider-token counts, inference cost, and model-induced extraction drift remain unmeasured.
- The offline extractor is task-aware deterministic infrastructure, not a substitute for evaluating LLM extraction.
- FTS5 is lexical; paraphrase retrieval may fail without query expansion or a semantic retriever.
- Wilson intervals treat the 80 baseline/scenario/seed cases as Bernoulli samples, although repeated seeds share scenario templates. They describe this run, not population-level generalization.
- The benchmark validates reconstructed state and continuation prerequisites, not complete tool-using agent outcomes.
- External official benchmarks have not been executed; there are no MemoryArena, LoCoMo-Plus, or LongMemEval scores.

