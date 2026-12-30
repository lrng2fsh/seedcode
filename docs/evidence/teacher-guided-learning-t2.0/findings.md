# T2.0 interactive teaching pilot — findings

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Student workspace: `outputs/t2.0-teacher-student` (checkpoints local/uncommitted)
Independent evaluator: separate process `python -m seedcode.teaching.evaluator`
Frozen evaluation protocol SHA256: `5d6a917b1bfcb9dbb806ebdc50e807026f204a1cd8a843948134d837c0e1fc04`

## T1.1 integrity corrections applied before teaching

- Lesson submission now requires independent deterministic verification for supported families (pattern, sequence, arithmetic, rule discovery/rule composition); arbitrary verification claims are rejected.
- Mastery profile separates `training_memorization`, `development_performance` and `independent_mastery`; evidence records include checkpoint version and branch.
- Checkpoints are published transactionally via staging directory and atomic rename; model/optimizer/RNG file hashes and full lineage manifests are verified before loading or restoring.
- Workspace writer lock prevents concurrent teacher/student writes. Failed publication leaves no staging artifact and does not change the branch head.
- Cumulative student budgets track updates, input tokens, parameter tokens, wall time, disk and process memory; projected per-update costs are checked before applying an update.
- Teacher budgets are immutable after configuration; experiment counters are monotonic and cannot be reset.
- Development diagnostics are freshly generated for each examination, and their prompt hashes are reserved so they cannot enter training.
- Independent evaluator runs in a separate process using a frozen protocol kept outside the student workspace and records exact evaluated checkpoint/branch.

## Pilot setup

- Fixed TinyCodeModel: `117,952` parameters, seed `52`, no structural growth or reinitialization.
- Cumulative limits: `20,000` updates, `2.0e12` parameter tokens, `20M` input tokens, `3600 s` student wall, `2048 MB` disk, `4096 MB` process memory; teacher budget `100` experiments / `3600 s`.
- Teaching sessions: 9 (limit 20), total `4,900` optimizer updates (limit 20,000), `7,526,400` input tokens, `887.75B` parameter tokens, `49.61 s` cumulative student training wall, `49.45 MB` peak CUDA, `1,986.5 MB` peak process memory. Teacher wall including diagnostics/verification: `72.06 s`.
- Lessons submitted: `311` independently verified lessons across patterns, sequences, arithmetic and rule composition. Evaluation-prompt collisions were rejected and skipped. Six sessions were adaptive/consolidation; all sessions and hypotheses are retained in workspace lineage and `pilot_evidence.json`.

## Development trajectory (fresh diagnostics each session)

| Session | Focus | Updates | Train loss first→last | Dev exact accuracy | Family notes |
|---|---|---:|---|---:|---|
| baseline | pre-teaching | 0 | — | 0.0000 | all families 0 |
| 1 | pattern foundation | 500 | 4.498 → 0.515 | 0.0938 | pattern 0.250 |
| 2 | sequence relationships | 600 | 0.832 → 0.049 | 0.2188 | pattern 0.375, sequence 0.150 |
| 3 | arithmetic foundation | 500 | 0.897 → 0.350 | 0.2188 | sequence 0.175 |
| 4 | rule composition | 500 | 0.266 → 0.096 | 0.2604 | pattern 0.562 |
| 5 | mixed consolidation | 600 | 0.032 → 0.003 | 0.3021 | pattern 0.594 |
| 6 | adaptive weakest: rule composition | 500 | 0.077 → 0.342 | 0.3021 | rule composition 0.167 |
| 7 | adaptive weakest: sequence | 500 | 0.006 → 0.003 | 0.3021 | pattern 0.688 |
| 8 | adaptive weakest: rule composition | 500 | 0.653 → 0.214 | 0.3021 | rule composition 0.000 |
| 9 | final mixed consolidation (lr 5e-4) | 700 | 0.193 → 0.001 | 0.3333 | pattern 0.719, rule composition 0.250 |

Training loss reached very low values and training-set example accuracy was high, but development exact accuracy rose only from `0.0` to `0.3333`, mostly from pattern recognition. Several arithmetic/rule-composition adaptive sessions did not improve the weakest family; these unsuccessful sessions are retained and charged.

## Independent frozen evaluation

Evaluated frozen checkpoint `v000011` (branch `main`), checkpoint manifest SHA256 recorded in `independent_eval.json`.

| Suite | Overall exact | Pattern | Sequence | Arithmetic | Rule composition | Mastered families |
|---|---:|---:|---:|---:|---:|---|
| audit_generalization (172 tasks) | 0.3779 | 0.7344 | 0.2000 | 0.0833 | 0.1667 | 0 |
| final_retention (118 tasks) | 0.3644 | 0.7500 | 0.1250 | 0.0000 | 0.1333 | 0 |

Generalization regimes:
- Pattern partial `1.0`, adversarial copy-failing `1.0`, variable offset `0.938`, unseen symbol `0.0`.
- Sequence interpolation `1.0`; unseen operands, unseen step sizes, extrapolation and unseen quadratic rule composition all `0.0`.
- Arithmetic difficulty 1 `0.250`; difficulties 2–3 `0.0`.
- Rule composition difficulty 1 `0.125`, difficulty 2 `0.375`, difficulty 3 `0.0`.

Retention suite:
- Pattern partial/adversarial `1.0`, variable offset `1.0`, unseen symbols `0.0`.
- Sequence interpolation `0.625`; all transfer regimes `0.0`.
- Arithmetic all difficulties `0.0`; rule composition difficulty 1/2 `0.20` each, difficulty 3 `0.0`.

No family reached the 0.80 mastery threshold; independent demonstrated mastery is empty. Representative failures include unseen-symbol patterns (e.g. `PATTERN: llgjllg -> NEXT: ` expected `j`, generated `b`) and arithmetic/rule-composition prompts where the model emits a frequent short answer.

## Interpretation and limitations

- The teacher successfully taught partial/offset/adversarial pattern completion and interpolation-like sequence behavior as measured on fresh held-out tasks, but not unseen symbols, arithmetic robustness or rule composition.
- Low training loss did not translate into broad functional generalization; memorization, development performance and independent mastery are now explicitly separated.
- The pilot is single-student, single-seed, exploratory, with hand-designed/adapted lesson pools, and does not constitute the full controlled A/B/C teacher-effectiveness experiment.
- Remaining shortcut/transfer risks: pattern result may partly reflect training on related partial-period patterns; arithmetic/rule prompts include template-like surface forms; no teacher access to audit/final was used.
- All sessions, optimizer/RNG state, lineage and independent results are preserved; no graph growth or main merge occurred.
