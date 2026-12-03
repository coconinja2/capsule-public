# External benchmark feasibility

Assessment date: 2026-11-06. Pin upstream commits and record model, prompt, judge, dataset variant, and dependency versions before reporting any score.

## MemoryArena — priority 1

Best fit for Capsule's execution-continuity hypothesis. The official benchmark uses interdependent subtasks in a multi-session memory-agent-environment loop across shopping, progressive search, travel planning, and formal reasoning. The published dataset interface supplies task IDs, ordered questions/answers, and optional backgrounds.

Integration plan: implement Capsule as a memory method in the official loop; append each subtask interaction; reconstruct before the next subtask; leave the official agent, environments, and scoring unchanged. Report task-level final success and subtask progress separately. Do not leak answer fields into model context.

Status: readiness adapter implemented; official runtime not checked out, so no result is claimed. Official dataset license: CC-BY-4.0. The code URL is `https://github.com/ZexueHe/MemoryArena`; code/dependency licenses should be recorded from the pinned checkout.

## LoCoMo-Plus — priority 2

Best fit for implicit historical constraints because its cognitive category tests cue–trigger semantic disconnect. The official repository includes data construction and a six-category LLM-as-judge evaluation pipeline.

Integration plan: ingest sessions as immutable events, query Capsule at each trigger, generate answers with the same reader model/settings for A–E, and pass outputs to the official judge. Preserve original LoCoMo categories and cognitive results separately.

Status: readiness adapter implemented; no score claimed. The repository visible on 2026-11-06 did not expose a standard license file and its README only said to see the repository for license information. Treat redistribution/derivative dataset use as unlicensed until the authors clarify terms.

## LongMemEval

Useful for conversational retrieval, updates, temporal reasoning, and abstention, but less direct for execution continuity. The official release has 500 questions and S, M, and oracle variants; comparisons must never mix variants.

Integration plan: stream timestamped sessions into events; reconstruct memory-only context for each question; write `question_id`/`hypothesis` JSONL; run the official evaluator and retrieval metrics. Never expose `has_answer` or `answer_session_ids` to the test agent.

Status: readiness adapter implemented; no score claimed. Official code repository is MIT-licensed. Record the Hugging Face dataset card terms separately for the exact cleaned release.

## Why these are not bundled

MemoryArena brings environment dependencies; LoCoMo-Plus requires model and judge calls and currently has unclear licensing; LongMemEval requires large official datasets and its judge. Vendoring any of them would obscure provenance and make revisions hard to pin. The CLI therefore fails closed when its corresponding environment variable is absent.

