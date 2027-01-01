# MeshConcept M2.2 — Specification

## 1. Purpose and scope

M2.2 tests five falsifiable hypotheses about a mesh of independent concept micro-models,
using matched-budget controls and a protocol frozen before confirmation:

- **H1 / Gate B (Environment B):** the mesh trains at >=2× lower estimated FLOPs than the
  strongest conventional modular baseline under matched total parameters and matched training
  examples, with positive measured wall-clock efficiency and no material accuracy regression.
- **H2 / Gate C (Environment D):** the frozen independent mesh acquires new concepts
  sequentially (>=95% new accuracy) without degrading old concepts (<=2 percentage points),
  composes old/new sequences (>=90%) and uses no more cumulative compute than 1.25× the best
  replay baseline.
- **H3 / Gate D (Environment B transfer):** related concepts reach mastery with >=25% fewer
  examples/FLOPs than random initialization and unrelated-weight/distillation controls, while
  preserving old checkpoints bitwise.
- **H4 / Gate E (Environment C):** learned concepts compose on held-out combinations, depths,
  unseen initial states and OOD initial states without per-composition retraining.
- **H5 / Gate F (Environment F):** active inference compute and latency stay bounded from 10
  to 100 concepts under bounded oracle routing, with storage/loading and routing overhead
  accounted for.

M2.2 does **not** implement agents, RSI, autonomous routing, external LLM use, M3, or any
claim of general intelligence. No work is merged into `main`.

## 2. Module layout

```
seedcode/meshconcept/m22/
  __init__.py      package marker
  world.py         M2.2 8-variable x 4-class world, catalog, families, splits, suites, E axes
  models.py        mesh/monolithic/modular models, architecture search, training, evaluation
  protocol.py      frozen protocol schema, defaults, fingerprints, save/load/verify
  experiments.py   Environments A-F runners and aggregation
  report.py        gate evaluation, decision, statistics, failed runs, CSV, markdown report
  research.py      development screening, frozen confirmation orchestration, artifact assembly
```

Reused infrastructure: M2.1 discrete concept world only for Environment A; M2.1
`ResourceTracker`/`ResourceBudget`/`StageCache`/checkpoint hashing; M2.1 plotting helpers;
existing `MicroModel` and persistence hash utilities. M2.1 code and evidence are untouched.

## 3. World and environments

### 3.1 M2.2 concept world (Environments B–F)

- 8 observable variables, each with 4 unordered categorical values; state is class indices
  `[N,8]`, encoded as 32 one-hot features.
- A concept updates one target variable using source variable, rule (`boost`, `reduce`,
  `set`) and threshold `{1,2,3}`. Family key `t{target}_s{source}_{rule}`.
- 504-concept catalog ordered for diversity; base 10 concepts threshold 1; related 10 share
  family with threshold 2; unrelated 10 use different families threshold 2.
- Disjoint state splits (train 3,000 / validation 600 / test 1,200 / OOD 500 / unseen initial
  pool 400), deterministic per dataset seed, fingerprints embedded in the protocol.
- Sequence suites: seq5/seq10/seq15 held-out, unseen combinations (adjacent pairs excluded
  from observed cyclic pairs), unseen initial states, OOD initial states, mixed old/new.
- Optional complexity axes (Environment E), applied in isolation: stochastic transitions
  (`noise_prob=0.20`, Bayes ceiling 0.80), context-dependent extra observable condition
  variable, partial observability hiding variables 6–7 (Bayes accuracy computed by enumerating
  hidden completions), and 30 distractor concepts trained only by dense baselines while mesh
  trains the 10 relevant models.

### 3.2 M2.1 reproduction (Environment A)

M2.1 discrete concept world reused unchanged, evaluated on the new confirmation dataset seeds
with corrected matched-example comparator budgets: mesh 800 steps/concept at batch 256;
monolithic/modular 8,000 steps at batch 256 (equal expected examples per concept). Reference
M2.1 matched-example accuracies are 1.0 and FLOPs ratios vs mesh 10.06 (monolithic) and 2.39
(modular), within 20% relative tolerance.

### 3.3 Environments summary

- **A:** M2.1 reproduction, Gate A.
- **B:** matched-budget efficiency (Gate B) and related-concept transfer with random/unrelated
  controls (Gate D). Transfer variants: from-scratch, related weight init, unrelated weight
  init, related-teacher distillation, unrelated-teacher distillation, plus exploratory shared
  encoder (frozen trunk/old heads, new heads only).
- **C:** composition on held-out suites for the Environment B models (Gate E), including
  step-boundary error propagation and OOD initial states; symbolic reference reported separately.
- **D:** continual acquisition over three 10-concept stages (base → related → unrelated) for
  frozen mesh, monolithic sequential/replay, modular sequential/replay (Gate C). Replay doubles
  per-step batch size and reports cumulative FLOPs; per-stage checkpoints are hashed.
- **E:** isolated complexity axes. Dense baselines are matched to mesh total parameters per
  trained concept; on the distractor axis dense baselines train all 40 concepts while mesh
  trains 10 relevant concepts, which is recorded as a sparse-relevance asymmetry.
- **F:** scaling 10/25/50/100 concepts under bounded oracle routing: individual/composition
  accuracy, fixed 5-step active parameters and latency, total params, training seconds,
  checkpoint storage, single/all-model loading time, oracle dict lookup vs linear scan overhead.

## 4. Models and matched-budget accounting

- `M22MonolithicNet`: concept one-hot concatenated with state one-hot; MLP predicting all 8
  variables; full network active per call.
- `M22ModularNet`: shared MLP trunk + stacked per-concept 2-layer heads; vectorized per-sample
  head selection; active parameters per call = trunk + one head.
- Independent mesh: one `MicroModel` (2-layer MLP, hidden 24 selected on dev) per concept,
  each trained only on its concept's labels and examples; only one model active per lookup.
- Checkpointed transfer uses `init_state` loading, optional teacher model with soft-target
  loss, and frozen-head masking plus exact row restoration so AdamW weight decay cannot alter
  untrainable heads.
- Training uses AdamW, cosine learning-rate decay, validation mastery threshold 0.99,
  validation-loss checkpoint selection; test data never influence training/early stopping.
- Matched total parameters via architecture search; matched examples via dense step budget
  `concept_steps * concept_batch * n / dense_batch`; primary Gate B trains both arms to the
  full matched example budget; mastery curves report compute-to-mastery separately.
- Estimated training FLOPs proxy = `6 * active_params * examples` (+ teacher inference
  `2 * teacher_params * examples` for distillation). This is a proxy, not measured hardware FLOPs.

## 5. Resource and artifact accounting

- `ResourceTracker` enforces the 8 GPU-hour aggregate cap, per-model parameter cap (25,000)
  and optional GPU memory/stage caps; M2.2 training loops call `tracker.check()` each step.
- Per-stage JSON records wall time, peak GPU allocated/reserved memory (CUDA), peak CPU RSS,
  training runs/steps/examples/estimated FLOPs, models trained, and evaluation calls.
- Staged artifacts are cached by protocol fingerprint (`stage_state.json`); `--force` reruns.
- Final artifacts under `outputs/meshconcept/m22/`: `protocol.json`, `environment.json`,
  `dataset_manifest.json`, `development_selection.json`, per-environment JSONs,
  `baseline_comparison.json`, `statistical_analysis.json`, `failed_experiments.json`,
  `learning_curves.json`, `resource_usage.json`, `confirmation_results.json`, `results.csv`,
  `report.md`, `plots/*.svg`, and `models/` checkpoints (not all committed). Archived copies
  without large checkpoints go to `docs/evidence/meshconcept-m22/`.

## 6. Integrity, seeds and statistics

- Development seed `20271231` used only for screening/selection before freezing.
- Confirmation seeds `20280101`, `20280111`; model seeds `42..46`; 10 paired runs per condition.
- Protocol hash and dataset/suite fingerprints are verified before confirmation; tampering
  raises.
- Paired descriptive statistics: mean, sample std (ddof=1), normal-approximation 95% CI;
  small-n variability, not high-powered significance. Post-hoc analyses are labelled
  exploratory and cannot alter frozen gates.
- Failed runs, incomplete mastery runs and failed gate checks are preserved in
  `failed_experiments.json`.
- Decision is one of `PROCEED`, `REVISE`, `STOP`, `BLOCKED` (smoke mode reports `SMOKE_ONLY`).

## 7. CLI and tests

```powershell
# CPU smoke mode (exercises all paths, artifacts, not a research result)
.venv\Scripts\seedcode.exe mesh research-m22 --device cpu --smoke --output outputs/meshconcept/m22_smoke

# Development screening only (before protocol freeze)
.venv\Scripts\seedcode.exe mesh research-m22 --device cuda --max-hours 8 --stage development --output outputs/meshconcept/m22

# Formal confirmation with the frozen protocol
.venv\Scripts\seedcode.exe mesh research-m22 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m22
```

Tests in `tests/meshconcept/test_m22_research.py` cover dataset split isolation and suite
seeding, matched-budget/parameter accounting, protocol freeze/tamper, checkpoint integrity,
transfer initialization controls and distillation, frozen shared-encoder retention, evaluation
independence (test labels do not affect training), resource-limit enforcement in training,
scaling catalog/active-compute accounting, end-to-end smoke and resume, and CLI CUDA error.

## 8. Known limitations

- Synthetic categorical world with manually named concepts and manual architecture choices;
  not language, open-ended learning, published NCM, or evidence of general intelligence.
- Dense architectures, optimizer, learning rate and matched-example budget selected on dev
  data; wall-clock timings include Python/GPU launch overhead and are hardware-specific.
- Primary Gate B compares matched-example training budgets; compute-to-mastery and
  matched-FLOPs control accuracies are reported separately and may disagree, which must be
  stated in the final report and decision.
- Scaling routing is a bounded oracle lookup; no learned router exists (M3 deferred), and
  linear capability-scan cost grows with N.
- Energy was not measurable with available instrumentation.
- M3, agents, RSI and merging to `main` are explicitly out of scope.
