# MeshConcept M2.3 — Specification

## 1. Mission and scope

M2.3 investigates the generalization failures found in M2.2 and tests whether they are caused
by independent weighting, insufficient state coverage, representation choice, lack of
compositional training, or shared-representation absence. It attempts to falsify MeshConcept
rather than defend it. The work is restricted to a synthetic categorical simulator, a local
GTX 1060, and at most 6.25 additional GPU-hours (cumulative M2.2 + M2.3 <= 8 GPU-hours).
M2.1/M2.2 code, protocols and evidence are preserved unchanged. No M3, learned routing,
autonomous discovery, agents, RSI, external LLMs or merge to `main`.

## 2. Module layout

```
seedcode/meshconcept/m23/
  __init__.py
  world.py          expanded disjoint splits, OOD/boundary/structural/extrapolation pools,
                    depth suites, training coverage pools, rollout generation, support diagnostics
  models.py         representations, independent mesh training, role-aware modular training,
                    sequence evaluation, frozen shared encoder hybrid, uncertainty/calibration
  diagnostics.py    Stage A failure diagnosis and diagnostic oracle controls
  experiments.py    arm builders, matched-budget/FLOPs cost accounting, evaluation helpers
  development.py    Stage A dev diagnosis and Stage B/C intervention screening
  confirmation.py   audit/final architecture comparison, transfer, retention
  scaling.py        Stage F 10/25/50/100 scaling revalidation
  protocol.py       frozen protocol schema, fingerprints, gates, budget guard
  report.py         gate evaluation, PIVOT/decision logic, statistics, failed runs, reporting
  research.py       orchestration, stage cache, resume, artifact assembly
tests/meshconcept/test_m23_research.py
```

Reused infrastructure: M2.2 world unchanged; M2.2 model primitives (`MicroModel`,
`M22MonolithicNet`, `M22ModularNet`), checkpoint hashing/loading, ResourceTracker/StageCache,
plots and environment collection.

## 3. Data and evaluation regimes

The M2.2 8-variable × 4-class categorical concept world is reused unchanged. For each dataset
seed M2.3 generates pairwise-disjoint pools:

- validation (600), ID test (1200), OOD test (>=3 class-3 boundary values, 500),
  unseen initial states (400);
- boundary states (exactly 2 class-3 values, 400);
- structural shift (all values <=2, 400);
- extrapolation beyond standard training boundary support (>=5 class-3 values, 400);
- stratified training coverage (1,000 states each for k=0,1,2 boundary counts, total 3,000);
- boundary-mixture training coverage (50% ID train + 50% new k=2 boundary states, 3,000).

Training-coverage pools exclude every evaluation state. Confirmation OOD states/answers are
never used for training. Sequence suites are seq1/5/10/15/20 held-out, unseen combinations,
unseen initial states, OOD initial states, boundary initial states, structural initial states,
extrapolation initial states. Depths 1/5/10/15/20 are reported separately; depth 20 is an
exploratory endpoint. Support diagnostics (exact-state overlap, boundary-count-level coverage,
mean nearest Hamming distance to training subset) classify coverage vs extrapolation.

Variable-role substitution swaps target/source variable values in evaluation states and
recomputes labels with the original rule. Role-based representations use only declared
target/source variable roles; no transition rule/threshold/answer is encoded. The same
role-aware view is given to baseline arm C_role.

## 4. Interventions

- **B1 state-space coverage:** standard ID, stratified k=0,1,2, boundary mixture (50/50),
  and curriculum standard-to-stratified. All matched training example budgets; no confirmation
  OOD states exposed. Selected on dev: boundary mixture (`D`).
- **B2 concept abstraction:** flat global one-hot control; canonical-all (all variables
  role-ordered); local-role (target+source one-hot, 8 dims); local-relative (target/source
  one-hot + cyclic relative difference one-hot, 12 dims). Selected on dev: local-role
  (`E`, hidden 32 matching ~14.8k total params).
- **B3 compositional training:** exact training-only rule rollouts (selected `F`), length-10
  rollouts, self-generated model rollouts, controlled prediction-error augmentation, scheduled
  exposure to imperfect intermediate states, local corrective training on base-model error
  states. All rollout/perturbation pools remove evaluation rows; exact rollouts start only from
  training initial states; generation time and FLOPs proxy are accounted.
- **B4 shared representations:** frozen shared encoder trained jointly with temporary heads
  (phase 1), then independent concept heads trained on frozen encoder features (phase 2);
  compared with conventional modular and independent mesh; encoder parameters/phase costs and
  retention are reported (`G`).
- **B5 uncertainty:** confidence/entropy calibration (ECE), input-distance OOD score, a
  lightweight logistic error estimator fit on validation features only, and selective
  prediction risk/coverage at coverage 0.5/0.8/1.0. Abstention never replaces full-coverage
  gate accuracy; no learned routing or symbolic answer fallback.

## 5. Controlled arms and development elimination

Arms frozen after development screening: A original M2.2-style independent mesh; B
conventional monolithic; C conventional modular; C_role role-aware conventional modular;
D mesh+coverage; E mesh+representation; F mesh+composition training; G shared hybrid; H
best justified combination (local_role + boundary_mixture + exact-rule rollout); symbolic
reference (correctness only). Development variants B1/B2/B3/B4 and combinations H1/H2/H3 are
recorded in `development_selection.json`; ineffective variants (e.g. canonical-all, shared
hybrid not selected for H) are eliminated from primary status but retained as comparisons/
ablation evidence. Development selected H3 on the dev seed only; thresholds remain fixed.

## 6. Accounting

- Matched examples: mesh concepts each receive `steps * batch`; joint baselines sample
  concepts uniformly with derived dense steps `steps * batch * 10 / dense_batch` (2800 at
  frozen config = 1,433,600 examples, identical to mesh total).
- Matched parameters: dense widths searched to match primary candidate H actual total params
  within the 100,000 per-model cap; total and active params recorded. M2.3 raises the M2.2 cap
  to correct 30/40-concept dense capacity confounds.
- Estimated FLOPs: `6 * active_params * examples` for training; teacher inference
  `2 * teacher_params * examples`; rollouts/perturbations reported with measured generation
  seconds and conservative proxy `8 * states`. Shared hybrid reports both phases plus encoder
  dependencies. Wall-clock measured separately, including rollout/perturbation prep and replay
  duplication; stage-level GPU/CPU memory, storage, loading, latency, routing overhead reported.
- Mastery: first validation evaluation with clean accuracy >=0.99 after minimum steps; test/
  audit/final states never used for mastery or checkpoint selection. Censored transfer values
  use planned budget when unseen concepts do not reach mastery; successful mastery times are
  reported separately.

## 7. Stages and artifacts

- **Stage A (diagnosis):** per-concept error rates, accuracy by boundary count, boundary/
  structural/extrapolation/role errors, state-space coverage, input/output distribution drift,
  intermediate-state errors, depth degradation, confidence calibration, concept-specific
  failures, representation capacity differences; seven diagnostic controls (fully learned
  composition, perfect intermediate inputs, one learned concept with oracle rest, one oracle
  transition with learned rest, controlled state perturbations, intermediate-state evaluation,
  identical training coverage). Oracle controls never count as learned capability.
- **Stage B/C (development):** screening on dev dataset seed `20290101`, model seed 42;
  root-cause report written before selecting interventions; `development_selection.json`
  records all variants, costs and selection rules.
- **Stage D (audit/final confirmation):** frozen protocol loaded/verified; audit dataset
  `20290111` (2 model seeds, integrity only, not gate-scored) and final datasets `20290121`,
  `20290131` × five model seeds = 10 paired runs. All arms evaluated on all regimes/depths.
- **Stage E:** transfer random vs related vs unrelated init for primary H with conventional
  modular and monolithic transfer baselines; three-batch sequential retention with frozen mesh
  and matched-capacity sequential/replay dense baselines; old checkpoint hashes; negative
  transfer and censored outcomes reported.
- **Stage F:** scaling 10/25/50/100 for primary H under bounded oracle routing; active params,
  latency, accuracy, storage/loading, routing overhead, support diagnostics; efficiency at
  equivalent compositional accuracy with all costs.

## 8. Integrity, CLI and tests

- Protocol and fingerprints verified before audit/confirmation; tampering raises. Separate
  development/audit/final datasets; seeds and dataset fingerprints recorded. Frozen
  thresholds are not modified after results. PIVOT/REVISE/PROCEED/STOP/BLOCKED logic and
  PIVOT conditions are pre-registered in the protocol/report.
- Persistent ResourceTracker with per-step budget checks, per-run confirmation cache and
  stage cache; failed/aborted attempts disclosed; CPU smoke mode and CUDA availability error.
- CLI: `seedcode mesh research-m23 --device cpu --smoke --output outputs/meshconcept/m23_smoke`
  and `seedcode mesh research-m23 --device cuda --max-hours 8 --stage all --output
  outputs/meshconcept/m23` (also `--stage development|audit|confirmation`, `--force`).
- Tests cover dataset/OOD isolation, representation correctness, matched-budget accounting,
  rollout isolation, checkpoint preservation, shared representation retention, transfer
  controls, uncertainty evaluation, protocol freezing/tamper, resource enforcement and
  end-to-end smoke/resume. Complete existing regression suite required.
- Deliverables: `m23_spec.md`, `m23_protocol.md`, `m23_progress.md`,
  `configs/meshconcept/m23_protocol_v1.json`, evidence archive
  `docs/evidence/meshconcept-m23/` (JSON/CSV/markdown/SVG, no large checkpoints committed),
  root-cause analysis, manifests, ablations, depth/OOD/transfer/retention/efficiency/scaling
  results, statistics, learning curves, resource usage, failed experiments, reproduction
  commands, commit hashes and final decision.

## 9. Limitations and out-of-scope

Synthetic world with manually named concepts; no claim of general intelligence, language or
published NCM. Role-based representations use declared concept metadata and are explicitly
given to role-aware baselines; coverage improvements are classified via support diagnostics
and not called extrapolation. Estimated FLOPs are proxies; energy unmeasured; wall-clock is
hardware-specific. Audit is an integrity split, not gate-scored. No M3, learned router,
autonomous discovery, agents, RSI, scaling to thousands/billions, cloud/paid APIs, or merge
to `main`.
