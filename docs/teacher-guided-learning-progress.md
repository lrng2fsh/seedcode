# Teacher-guided learning — progress and handoff

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: T0 complete; T1 persistent teacher interface implemented; T1.1 integrity corrections complete; T2.0 interactive teaching pilot executed and independently evaluated. Historical research/evidence preserved. No full A/B/C teacher effectiveness experiment, graph growth, U1–U4, M5, or `main` merge.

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

## T1.1 integrity corrections (completed 2026-12-30)

- Lessons now require independent deterministic solver verification for supported families; arbitrary claim strings are ignored/rejected.
- Mastery profile separates training memorization, development performance and independent mastery; evidence is tagged with checkpoint version and branch.
- Checkpoint publication is staged and atomically published; manifests, model/optimizer/RNG hashes and parent lineage are verified before load/restore.
- Workspace writer lock prevents concurrent writes; cumulative student budgets enforce projected per-update and total updates/input tokens/parameter tokens/wall/disk/memory; teacher budget resets are forbidden.
- Fresh development diagnostics are generated per examination with reserved prompt hashes; independent audit/final evaluation runs in a separate process using an external frozen protocol.
- Regression tests added in `tests/test_teacher_student.py` (11 tests).

## T2.0 interactive teaching pilot (completed 2026-12-30)

- One persistent 117,952-parameter student, seed 52, no reinitialization or structural growth.
- Limits: 20 sessions / 1,000 updates per session / 20,000 total updates; cumulative parameter-token, input-token, wall, disk and memory budgets configured.
- Result: 9 sessions, 4,900 updates, 311 verified lessons, cumulative student wall 49.61 s, peak CUDA 49.45 MB. Every session and hypothesis/outcome retained.
- Development exact accuracy progressed from `0.0000` to `0.3333` (mostly pattern recognition; training losses reached near zero).
- Independent frozen evaluation (separate evaluator process, checkpoint `v000011`, protocol `5d6a917b...`):
  - audit generalization `0.3779` overall: pattern `0.734`, sequence `0.200`, arithmetic `0.083`, rule composition `0.167`; no family mastered.
  - final retention `0.3644` overall: pattern `0.750`, sequence `0.125`, arithmetic `0.000`, rule composition `0.133`; no family mastered.
  - transfer regimes unseen symbols, unseen operands, unseen step sizes, extrapolation and quadratic rule composition all `0.0`.
- Evidence: `docs/evidence/teacher-guided-learning-t2.0/` (`pilot_evidence.json`, `independent_eval.json`, `independent_eval_protocol.json`, `findings.md`). Checkpoints remain local/uncommitted.

## T2.1 abstraction/prerequisite pilot (completed 2026-12-30)

- Additional integrity hardening: exact/normalized prompt overlap auditing and cross-split filtering; fresh diagnostics exclude submitted training prompts; evaluator isolation via stdin-only protocol and multi-checkpoint retention deltas; teacher wall cost recorded.
- Preserved T2.0 workspace as source; T2.1 copy branched all five strategies from identical checkpoint `v000001` and gave each a matched 1,000 updates.
- Development results: fixed control `0.0849`, direct `0.1887`, contrastive `0.2264`, symbol substitution `0.3396`, progressive/interleaved `0.2736`; training memorization `0.91–1.00`; no mastery.
- Fresh disjoint `m–r` symbol transfer was `0.000` for every branch, showing the apparent `g–l` symbol gain was training-alphabet overlap rather than transfer. All branches retained.
- Frozen confirmation protocol (`v000001` baseline vs selected `v000015`) is **not executed** pending independent review.
- Evidence: `docs/evidence/teacher-guided-learning-t2.1/`.

## Verification evidence

- Focused tests: `tests/test_teacher_student.py` (`13 passed`) covering initialization, capabilities, disabled graph, solver-verified lessons, separated mastery evidence, fresh diagnostics/evaluation exclusion, checkpoint tamper/lineage checks, locking and transactional staging, projected/cumulative budgets, teacher budget non-reset, gradient inspection, optimizer/RNG persistence, branching/restoring and separate-process evaluator smoke.
- GTX 1060 CUDA smoke (workspace `outputs/t1-teacher-smoke`, compact report `docs/evidence/teacher-guided-learning-t1-smoke.json`):
  - initialized `117,952`-parameter fixed student on CUDA;
  - submitted/verified 3 lessons; inspected gradients (`total_grad_norm 9.52`, no missing grads);
  - trained 3 steps with explicit budgets (`peak CUDA 30.25 MB`);
  - evaluated lessons (`0.333`) and development (`0.014`), diagnosed failures;
  - created branch `smoke_branch`, restored `main` head, saved checkpoint, recorded hypothesis;
  - workspace artifacts include model/optimizer/RNG/lineage files and history.
- Full regression suite: `260 passed in 125.16s`.

## Limitations / review notes

- T1 teaches generic prompt/answer lessons via the fixed M4.3 text encoding/tokenizer; V3/V4 action/plan views remain available for future specialized lesson types but are not automatically enabled for teacher submissions.
- The smoke run is a wiring verification, not a learning-effect result.
- Checksum/lineage verification exists at checkpoint save/load; no concurrent multi-writer workspace locking is implemented (single teacher session assumption).
- Independent audit/final evaluation dataset isolation is enforced by API absence/guard; production deployment still needs separate evaluator process/filesystem permissions.

## Next action

Stop for independent review of T0 confirmation and T1 student/teacher interfaces. Do not execute the T2 teacher effectiveness experiment, enable graph growth/pruning/freezing, start M5/U1–U4, or merge `main` without approval.
