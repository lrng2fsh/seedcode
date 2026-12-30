# Teacher-guided learning — specification

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: T0 complete; T1 interfaces implemented and smoke-tested; T2 controlled experiment designed but **not executed**. All historical research and negative results are preserved. No graph growth, U1–U4, M5, or `main` merge is performed.

## Objective

Pivot SeedCode from repeated isolated training against manually designed curricula to a persistent, evolving neural student taught through ongoing sessions by an external coding agent. The student keeps weights, tokenizer identity, optimizer state, RNG state, learning history, checkpoint lineage, verified lessons and a mastery profile. The teacher can inspect, diagnose, teach, continue training, evaluate development performance and manage branches, but cannot access independent audit/final evaluation or silently reset/promote the student.

## Phase T0 — complete M4.3

- Reviewed the pattern benchmark's anti-copy construction and retained the frozen confirmation protocol unchanged.
- Executed the frozen single-seed confirmation without tuning against audit or final.
- Distinguished structured-action exactness from independent answer generation and audited positional-template shortcuts.
- Preserved historical M4.1 evidence and documented the arithmetic generator-defect implication.

## Phase T1 — teacher interface

The Python and minimal CLI interfaces must support:

1. Inspect student state, capabilities, tokenizer identity, branches and checkpoint lineage.
2. Examine teacher-visible development performance and diagnose representative failures.
3. Submit verified lessons/training examples with explicit verification evidence.
4. Continue training existing weights under explicit step, parameter-token and wall budgets.
5. Inspect learning curves and current gradients.
6. Evaluate newly submitted skills and previous development knowledge.
7. Save, branch, activate and restore checkpoints without silent resets.
8. Record teacher hypotheses and outcomes; unverified claims remain separate from demonstrated mastery.
9. Keep optimizer state, tokenizer identity, RNG state, history and lineage across sessions.
10. Keep independent audit/final evaluation inaccessible to the teacher.

Initial implementation keeps graph growth, pruning and selective freezing disabled. Interfaces exist only as explicit disabled proposals.

## Phase T2 — controlled experiment design (not executed)

Controlled comparison with paired student initialization and comparable student-training budgets:

- **Arm A — fixed curriculum:** existing deterministic/manual curriculum and fixed training schedule.
- **Arm B — static LLM-generated curriculum:** curriculum produced once by an external LLM, reviewed/verified before training, then applied without adaptation.
- **Arm C — adaptive coding-agent-directed teaching:** coding agent repeatedly inspects development evidence, diagnoses failures, submits verified lessons and continues training within explicit budgets.

Common requirements:
- same starting student checkpoint, tokenizer, architecture and seed for each paired arm;
- explicit matched student budgets (steps, parameter tokens, wall time, memory) with exact cost accounting;
- teacher/model API cost accounted separately from student training cost (tokens, calls, wall time);
- fresh independent audit and final suites unavailable to the teacher, with evaluation only after training freeze;
- no teacher edits to evaluator, no unsupported promotion, no silent student reset/rollback;
- mastery threshold and retention measured on held-out evaluation, with compute-to-mastery and teaching effectiveness reported;
- negative results and unmastered skills preserved.

Primary metrics: functional exact accuracy by family/regime, mastered family/levels, generalization gaps, retention of previously mastered skills, compute-to-mastery, teacher cost per improvement, and number/type of failed or shortcut lessons.

## Security and integrity boundaries

- Teacher-facing API accepts only development/lesson evaluation, never audit/final.
- Verified lesson submission requires non-empty verification evidence; unknown-token lessons are rejected against the fixed tokenizer identity.
- Training requires explicit positive step, parameter-token and wall budgets.
- Teacher experiments require an explicit wall and experiment-count budget; over-budget requests fail.
- Audit/final datasets and evaluator files are not exposed by the student workspace interface.
- Promotion and graph architecture changes are disabled; future proposals can be designed but not executed.

## Reused components / non-goals

Reuses existing `TinyCodeModel`, M4.2/M4.3 encoding and evaluation utilities, AdamW optimizer-state utilities, atomic persistence and restricted Python evaluation. Does not create another general-purpose learning engine. Does not alter historical frozen protocols/evidence. Does not run the full teacher effectiveness experiment in T1.
