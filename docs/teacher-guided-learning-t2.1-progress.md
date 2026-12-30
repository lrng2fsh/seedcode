# T2.1 — Teacher-guided abstraction and prerequisite learning progress

Date: 2026-12-30
Status: development pilots complete; fresh confirmation protocol frozen but **not executed**. T2.0 workspace/checkpoints/history preserved unchanged as source; T2.1 branches are in a separate working copy. No graph growth, architecture change, pruning, new memory architecture, autonomous self-improvement or `main` merge.

## Integrity corrections completed

- Exact and normalized prompt-overlap audit implemented; T2.1 pilot train/dev/audit/final splits passed with zero overlaps after filtering.
- Fresh development diagnostics exclude submitted training prompts by exact and normalized digests.
- Independent evaluator isolation improved: separate process receives protocol via stdin and returns JSON via stdout; no protocol file is placed in the teacher workspace.
- Evaluator supports multiple checkpoint versions and computes retention delta against an earlier checkpoint on identical tasks.
- Teacher wall cost recorded; exact LLM token/API usage unavailable in the current harness.
- Student budget/cumulative accounting and checkpoint integrity tests updated; focused teacher tests: `13 passed`.

## Development pilot outcome

- Preserved initial checkpoint `v000001`; five branches each trained exactly 1,000 updates (matched budget).
- Results (106-task fresh development suite; baseline accuracy `0.000`):
  - fixed curriculum control: `0.0849`
  - direct examples: `0.1887`
  - contrastive examples: `0.2264`
  - symbol substitution: `0.3396`
  - progressive/interleaved: `0.2736`
- Training memorization reached `0.91–1.00`, while held-out development accuracy remained low; no family reached mastery and compute-to-mastery is `null`.
- Shortcut baselines: first-character `0.000`, last-value `0.000`, majority `0.069`, nearest-neighbor `0.172`.
- Critical transfer finding: standard unseen-symbol suite used `g–l`, overlapping the symbol-substitution training alphabet; on a fresh disjoint `m–r` suite every branch scored `0.000`. The apparent symbol-substitution gain is therefore not transfer to unfamiliar symbols.
- All branches/hypotheses and unsuccessful results retained; no training runs discarded.

## Evidence and next action

- Compact evidence: `docs/evidence/teacher-guided-learning-t2.1/` containing `pilot_results.json`, `transfer_breakdown.json`, `confirmation_protocol.json`, `findings.md`.
- Frozen confirmation protocol: selected `symbol_substitution` checkpoint `v000015`, baseline `v000001`; fresh seeds; **not executed**.
- Next action: independent review before any T2.1 confirmation execution. Do not run confirmation audit/final, retune until favorable, enable graph growth, or merge `main`.
