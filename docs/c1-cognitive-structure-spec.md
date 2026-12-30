# C1 — Cognitive Structure Learning specification

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: minimal development proof of concept complete. T-series training/confirmation stopped; all prior implementations, checkpoints, protocols and negative evidence preserved. No full cognitive architecture, graph growth, hardware, large training run or `main` merge.

## Research question

Can explicit, incrementally acquired cognitive structures provide better abstraction, generalization and learning efficiency than neural weight updates alone, beginning with pattern abstraction?

## Component and literature audit

- **Reused SeedCode components:** M4.3 pattern task generation/solver, deterministic lesson verification, M4.3 shortcut baselines, teacher workspace checkpoint verification and atomic JSON persistence, scientific-memory/hypothesis conventions and restricted evaluation isolation. No new general-purpose engine.
- **DreamCoder / Stitch:** library-learning and reusable-abstraction ideas motivate compact reusable rule procedures and bounded hypothesis search; their full neural-guided library-learning stack is too large for the first test.
- **Neurosymbolic/program-synthesis practice:** explicit program/rule hypotheses plus independent deterministic execution give attributable symbolic accuracy; the PoC keeps the search space finite and interpretable.
- **Hyperdimensional computing / open cognitive architectures:** surveyed as alternative structured representations, but their frameworks add representation/storage complexity without a clear advantage for simple periodic abstraction; not adopted in this minimal experiment.
- **Existing SeedCode V3/V4 grammar/plan work:** useful for procedures, but retained untouched; C1 pattern abstraction needs only a small explicit rule schema.

## Minimal rule representation

A rule records:

- variables (`sequence`, period template `P`, period length `p`);
- relationships (`sequence[i] == sequence[i-p]`, `next = sequence[len mod p]`);
- constraints (`1 <= p <= min(max_period, len-1)`, observed support, simplest-period preference);
- reusable procedure (bounded constrained periodic search);
- supporting evidence (teaching/verification accuracy, search candidates, source).

Hypothesis space is bounded to periodic rules with periods 1–16 plus three deterministic shortcut schemas (`copy_first`, `copy_last`, `majority`). Discovery scores candidate schemas on independent teaching/verification examples; no per-example answers are hardcoded.

## Comparison and success thresholds

Methods:
- **A:** preserved weights-only T2.1 student checkpoint `v000015` (no new training).
- **B:** teacher-supplied explicit periodic rule schema.
- **C:** automatically discovered explicit rule schema.
- **D:** hybrid explicit-then-neural fallback, executed only if C passes.

Suites cover standard held-out patterns, unfamiliar symbols (`m–r`), variable lengths, competing periods, adversarial copy-failing cases and no-solution tasks requiring abstention. All periodic tasks are independently solver-verified; C1 tasks overlapping the neural student's earlier training prompts are excluded.

Predeclared success thresholds:
- solvable-suite exact accuracy >= 0.90;
- no-solution abstention >= 0.95 and false answers <= 0.05;
- average inference hypotheses <= 50;
- discovery candidate evaluations <= 500;
- rule storage <= 10 KB.

Early stop: if C fails thresholds, do not claim a cognitive-structure win and do not run D. D is only eligible after C passes.
