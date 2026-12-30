# T2.1 — Teacher-guided abstraction and prerequisite learning specification

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: development pilot complete; fresh confirmation protocol frozen but **not executed**. Preserve T2.0 student, all checkpoints, teaching history and negative evidence. No architectural change, external cognitive structures, graph growth, pruning, memory architectures, autonomous self-improvement or `main` merge.

## Integrity prerequisites

- Check exact and normalized prompt overlap across training/development/audit/final splits; filter or reject collisions.
- Fresh development diagnostics must exclude previously submitted training prompts by exact and normalized digest.
- Independent evaluation isolation must use real access boundaries: separate evaluator process receives the protocol only through stdin and returns results on stdout; protocol/result files are not stored in the teacher workspace.
- Distinguish held-out final accuracy from genuine retention by evaluating earlier and final checkpoints on the same comparable task suite.
- Account for teacher wall time and available teacher usage; token counts are recorded when available from the harness (the coding-agent interface does not expose exact token usage).

## Experimental design (development pilots)

- Preserve T2.0 workspace and branch from the identical initial checkpoint (`v000001`) in the T2.1 working copy.
- Focus domains: pattern abstraction and elementary numerical operations (sequence relationships and arithmetic).
- Diagnose initial capabilities before teaching.
- Compare matched 1,000-update development strategies:
  - fixed-curriculum control (preserved T2.0 lesson subset);
  - direct examples;
  - contrastive copy-failing pattern examples plus arithmetic contrasts;
  - symbol substitution;
  - progressive prerequisite stage + interleaved replay.
- Evaluate on fresh development tasks with all symbols verified representable by the fixed tokenizer. Include a dedicated unseen-symbol suite (`m–r`) that is absent from all training and the standard `g–l` suite.
- Include deterministic shortcut baselines: first-character copy, last-value copy, majority answer, nearest-neighbor memorization.
- Report training memorization, development performance, generalization regimes, development gain over initial checkpoint, compute-to-mastery, and teacher cost separately.
- Account for all experimental branches; no rejected branch is silently discarded.
- Keep all outputs and hypotheses within explicit budgets.
- Freeze a fresh independent confirmation protocol using baseline and selected checkpoint versions before any confirmation evaluation. Do not execute confirmation until independent review.
