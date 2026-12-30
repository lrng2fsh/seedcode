# Adaptive neural graph — M4.1 specification: learning calibration and evidence-driven structural growth

## Scope and constraints
M4.1 is a calibration and controlled-growth study following the completed M4 benchmark. It must preserve the original frozen M4 protocol, all M4 evidence (including negative results), and all existing tests/APIs. It does not implement M5, does not merge into `main`, and does not execute the full experiment during implementation. M4.1 uses fresh development, audit and final synthetic datasets; it must never tune against or reuse the previous M4 audit tasks/results. Use trusted local checkpoints only on the existing CUDA-enabled PyTorch/GTX 1060 or CPU fallback; do not change drivers or replace PyTorch.

## Objectives
1. Establish a functional learning baseline on simple deterministic synthetic tasks: pattern recognition, sequence prediction, arithmetic, rule discovery and rule composition.
2. Implement progressive difficulty with explicit mastery thresholds and independent held-out examples.
3. Determine whether an existing small transformer can achieve functional mastery before expanding its architecture.
4. Diagnose bottlenecks with learning curves, gradient statistics, train-versus-validation gaps and per-task failure patterns.
5. Compare fixed architecture, scheduled growth, plateau-triggered growth and targeted residual-adapter growth under matched computational budgets.
6. Add a conventional function-preserving growth control without graph execution to isolate graph-representation effects from weight-preserving initialization effects.
7. Measure functional accuracy, compute-to-mastery, generalization, retention and parameter efficiency.
8. Separate optimizer-migration effects from structural-growth effects.
9. Use fresh development, audit and final datasets, frozen before training; never tune on audit/final results.
10. Preserve all existing implementations, tests and experimental evidence.

## Task families and progressive difficulty
Five deterministic synthetic families share a character-level training-only tokenizer:
- `pattern_recognition`: repeating symbol/character patterns with longer horizons at higher difficulty.
- `sequence_prediction`: arithmetic/alternating numeric sequences with next-term prediction.
- `arithmetic`: integer expressions with increasing operand size, operation sets and nesting.
- `rule_discovery`: infer a simple input-to-output rule from examples and apply it to a new input.
- `rule_composition`: compose two simple rules and evaluate a new input.

Each family has ordered difficulty levels (default 1..3). Every split (`train`, `development`, `audit`, `final`) is generated from independent fresh seeds and deduplicated globally so exact prompts never overlap across splits. Audit and final examples are held out from training, curriculum progression, plateau detection and checkpoint selection.

## Mastery and curriculum
- A model answers a task by greedy generation of the expected short answer; functional accuracy is exact match after stripping the terminating newline. The training objective supervises answer tokens only (prompt tokens masked).
- Explicit protocol mastery threshold (default `0.80` on held-out development examples per family/level) and retention floor (default `0.50` on earlier levels) control progression.
- A family advances to the next difficulty only after its current-level development accuracy reaches the mastery threshold while earlier unlocked levels stay at/above the retention floor. Advancement is evaluated only on development data; audit/final remain untouched until after training freeze.
- Compute-to-mastery for a family/level is the first development evaluation checkpoint meeting the mastery threshold, reported as steps, training input tokens, parameter-tokens and attention-aware FLOP proxy; `null` means never mastered.
- Retention of a previously mastered family/level is its final development/audit accuracy at/above the mastery threshold; retention is `null`/undefined if no level was mastered.

## Arms and matched computational budgets
All arms start from paired base architectures/initial weights where applicable, use the same tokenizer, task pools, optimizer settings and evaluation cadence, and stop when the shared parameter-token/FLOP-proxy budget or max-step cap is reached. Actual compute is recorded and reported; compute-to-mastery is reported on the shared budget.
1. `fixed_arch`: fixed small TinyCodeModel; no growth and no boundary optimizer rebuild.
2. `fixed_migration`: fixed small TinyCodeModel with interval optimizer rebuild+migration only (no structural change), isolating optimizer-migration effects from growth.
3. `scheduled_graph`: GraphCodeModel with scheduled function-preserving identity-block growth and optimizer-state migration for unchanged parameters.
4. `plateau_graph`: GraphCodeModel with plateau-triggered function-preserving identity-block growth when development mastery/loss stops improving for the configured patience; optimizer migration on growth.
5. `targeted_adapter_graph`: GraphCodeModel with plateau-triggered targeted residual-adapter growth at an edge selected from gradient diagnostics; optimizer migration on growth.
6. `scheduled_conventional`: TinyCodeModel conventional function-preserving zero-output-projection block growth without graph execution, with the same scheduled growth steps/capacity as `scheduled_graph` and matching optimizer migration; this isolates graph representation from weight-preserving initialization.

Growth never exceeds the 5M parameter cap. All structural changes are transactional and preserve existing tensors; graph growth uses existing M2/M3 morphism/optimizer/candidate infrastructure. Conventional growth appends a zero-output-projection `TransformerBlock` to a new `TinyCodeModel` while copying all existing exact-shaped parameters without graph execution.

## Diagnostics and metrics
- Learning curves at evaluation checkpoints: step, training tokens, parameter-tokens, FLOP proxy, train loss, development loss/accuracy, gradient statistics (global mean/max norm, zero-gradient fraction, optional per-block/node norms), plateau state and active curriculum levels.
- Gradient diagnostics collected after backward before optimizer step; no NaN/Inf allowed in experiments.
- Per-task failure patterns by family/difficulty: correct, empty/too-short, wrong format/non-target type, wrong value, token edit distance, and first failure examples.
- Final metrics after training freeze on independent development, audit and final splits: exact-match functional accuracy by family/level, train-validation and audit/final generalization gaps, compute-to-mastery, retention, parameter count, parameter efficiency (mastered levels or accuracy per million parameters), and reconciled computational costs.
- Report comparisons: fixed vs scheduled/plateau/targeted growth at matched budget; scheduled graph vs conventional function-preserving control; fixed vs fixed_migration and decomposition of migration vs structural growth effects; paired per-seed differences with small-n descriptive uncertainty; calibration conclusion on whether the small fixed transformer achieved functional mastery before growth.
- Negative results, undefined retention and inconclusive comparisons are preserved explicitly.

## Tests and smoke requirements
- Unit/integration tests for all five task generators, split disjointness/fresh seeds, deterministic training tokenizer coverage, answer-only masking, progressive curriculum mastery/retention advancement, diagnostic structure, all growth policies and function preservation, conventional no-graph growth parity, optimizer migration/reset separation, budget stops, report metrics and paired comparisons.
- CPU and CUDA smoke runs on tiny configurations confirming all arms run, report generation works and non-graph conventional growth executes without graph modules.
- Full proposed experiment configuration is documented for review and not executed during implementation.

## Delivery gates
Record exact commands, environment, test counts, smoke results, commit SHA and limitations in `docs/adaptive-neural-graph-m4.1-progress.md`. Preserve M4 frozen protocol/evidence and existing tests. Stop for review before running the full M4.1 experiment or starting M5; no automatic promotion or `main` merge.
