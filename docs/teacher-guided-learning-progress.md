# Teacher-guided learning — progress and handoff

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: T0 complete; T1 persistent teacher interface implemented and smoke-tested; T2 design documented but **not executed**. Historical research/evidence preserved. No full teacher effectiveness experiment, graph growth, U1–U4, M5, or `main` merge.

Read [specification](teacher-guided-learning-spec.md) and [architecture](teacher-guided-learning-architecture.md).

## Phase T0 — M4.3 completion

- **Frozen confirmation preserved and executed unchanged:** protocol manifest SHA256 `7fa2592833bea4537ec77b79d2c34ecbca729cdcfa3d34b12fa1dfd5270ae97e`; fresh seeds `20290401–20290404`; solver verification `832/832`.
- **Confirmation results (single seed, no tuning):**
  - pattern direct: development/audit/final `0.75/0.75/0.75`; partial/offset/adversarial `1.0`, unseen symbols `0.0`.
  - C V3 structured actions: development/audit/final `0.60/0.60/0.60`; interpolation/unseen operands/unseen steps `1.0`, extrapolation/quadratic `0.0`.
  - neural-only exact and tool-assisted accuracy matched in both cases.
- **Shortcut/template review:** C's linear action target is constant across all 24 confirmation training sequences (`@add;@n4;@sub;@n4;@n3;`); a majority-template baseline alone scores `0.60`, exactly matching model accuracy. The result is template emission plus deterministic slot execution, not independent neural answer generation. Pattern targets are varied (majority baseline `0.1797`), but unseen-symbol generalization is zero.
- **Limitations preserved:** single-seed confirmation, small synthetic families, positional-template risk, unseen-symbol/extrapolation/quadratic failures. Evidence added to `docs/evidence/adaptive-neural-graph-m4.3/confirmation_result.json` and findings/progress.

## Phase T1 — implemented interface

- Persistent workspace with fixed tokenizer identity, immutable versioned checkpoints, branch pointers and checkpoint lineage.
- Continue-training flow persists optimizer state, Python/NumPy/Torch/CUDA RNG state, history and lesson provenance.
- Teacher API implemented in `seedcode/teaching/student.py`; CLI in `seedcode/teaching/cli.py`.
- Lesson submission requires verification evidence and rejects unknown tokens; teacher hypotheses require explicit budget and remain unverified; demonstrated mastery is updated only from actual evaluations.
- Budget enforcement for student steps/parameter-tokens/wall and teacher wall/experiment count.
- Audit/final access explicitly rejected; graph growth/pruning/selective freezing disabled with explicit proposal errors.
- T2 A/B/C controlled experiment design documented, including matched student budgets, separate teacher cost accounting, paired initialization, fresh independent evaluation and metrics (mastery, generalization, retention, compute-to-mastery, teaching effectiveness). T2 not executed.

## Verification evidence

- Focused tests: `tests/test_teacher_student.py` (`4 passed`) covering initialization, capabilities, disabled graph, lesson/budget/hypothesis/mastery integrity, gradient inspection, training, optimizer/RNG/checkpoint persistence, branching/restoring, and audit isolation.
- GTX 1060 CUDA smoke (workspace `outputs/t1-teacher-smoke`, compact report `docs/evidence/teacher-guided-learning-t1-smoke.json`):
  - initialized `117,952`-parameter fixed student on CUDA;
  - submitted/verified 3 lessons; inspected gradients (`total_grad_norm 9.52`, no missing grads);
  - trained 3 steps with explicit budgets (`peak CUDA 30.25 MB`);
  - evaluated lessons (`0.333`) and development (`0.014`), diagnosed failures;
  - created branch `smoke_branch`, restored `main` head, saved checkpoint, recorded hypothesis;
  - workspace artifacts include model/optimizer/RNG/lineage files and history.
- Full regression suite: `251 passed in 103.92s`.

## Limitations / review notes

- T1 teaches generic prompt/answer lessons via the fixed M4.3 text encoding/tokenizer; V3/V4 action/plan views remain available for future specialized lesson types but are not automatically enabled for teacher submissions.
- The smoke run is a wiring verification, not a learning-effect result.
- Checksum/lineage verification exists at checkpoint save/load; no concurrent multi-writer workspace locking is implemented (single teacher session assumption).
- Independent audit/final evaluation dataset isolation is enforced by API absence/guard; production deployment still needs separate evaluator process/filesystem permissions.

## Next action

Stop for independent review of T0 confirmation and T1 student/teacher interfaces. Do not execute the T2 teacher effectiveness experiment, enable graph growth/pruning/freezing, start M5/U1–U4, or merge `main` without approval.
