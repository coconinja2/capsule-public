# Architecture

## Boundaries

Capsule receives observations and returns context. It does not choose tools, schedule agents, or execute model actions.

```text
agent/orchestrator
      | append observations
      v
immutable event store -----> FTS5 evidence retrieval
      |                              |
      v                              v
typed capsule ----------> context reconstruction ---> next model invocation
      |                              ^
      v                              |
version/checkpoint       live environment reconciliation
```

The event store is authoritative history. A capsule is a versioned, fallible belief/state projection. `ContextState` is a bounded prompt projection and never substitutes for persistent memory.

## Invariants

1. Event rows cannot be updated or deleted; SQLite triggers enforce this below the Python API.
2. Capsule evidence pointers and active constraint origins must resolve before compaction commits.
3. Facts, hypotheses, plans, failures, and unresolved work use distinct record kinds.
4. Constraints carry scope, origin, active/hard flags, and supersession links.
5. Active hard constraints are not silently evicted. If they exceed the budget, the context explicitly reports uncertainty/overflow.
6. An unavailable live observation is not a contradiction. Only a successful current observation can create a verified correction.
7. Inter-agent messages remain attributed claims. Receipt alone does not make them facts.
8. Original evidence remains in SQLite when prompt-local summaries or pointers are pruned.

## Compaction transaction

The extractor creates a candidate capsule from the prior capsule and new immutable events. Pydantic validates its shape; the engine validates all referenced IDs; reconstruction builds the next state; only then is a lineage event appended. Any extractor or provenance error rejects the candidate and leaves the previous state usable.

The offline extractor is intentionally conservative and understands explicit structured payloads plus a small salary-constraint pattern used by the deterministic suite. Production research should use the strict structured-output adapter or an application-specific extractor.

## Retrieval and budgeting

SQLite FTS5 is the initial lexical retriever. Reconstruction allocates separate budgets to pinned constraints, capsule, evidence, recent tail, and reserve. Baseline benchmarking uses a shared final prompt cap. Provenance pointers are persistent metadata and are not duplicated wholesale into the model prompt.

## Reconciliation

The safe filesystem adapter resolves every observed path and rejects anything outside its allowlisted root. It is read-only. The reconciler compares remembered manifests and processes to current observations and emits issues separately from verified corrections.

## Replaceable interfaces

- `CapsuleExtractor`: deterministic mock or OpenAI-compatible structured output
- `EnvironmentAdapter`: safe filesystem, deterministic dictionary, or application adapter
- `MemoryBaseline`: context policy used by the benchmark harness
- Event retrieval can be replaced without changing schemas or evaluators

