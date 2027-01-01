# MeshConcept M2.2 — Frozen Protocol (v1)

## Status and freeze record

- **Protocol file:** `configs/meshconcept/m22_protocol_v1.json`
- **Protocol id:** `meshconcept-m22-v1`
- **Protocol SHA-256:** `f9d1357e646db40e76c7b41cb360dcd89d7663f2d5ab5d8365de6f1241f48b03`
- **Frozen before formal confirmation:** yes. All configuration, thresholds, seeds, dataset
  fingerprints and gate rules below were written and committed before any confirmation
  (`confirmation_dataset_seeds = 20280101, 20280111`) training or evaluation was run.
- **Development data only:** `20271231` (screening selection recorded in
  `outputs/meshconcept/m22/development_selection.json`, copied to
  `docs/evidence/meshconcept-m22/development_selection.json`).
- **Formal confirmation data:** `20280101` and `20280111` (two independent dataset seeds).
- **Model seeds:** `42, 43, 44, 45, 46` (5 paired seeds; 10 paired runs per condition).
- **Cumulative experiment budget:** 8.0 GPU-hours (`resource_budget.max_hours = 8.0`),
  maximum 25,000 parameters per model, no per-stage wall cap, GPU memory cap unset.
- **Reuse boundary:** M2.1 is preserved unchanged. M2.2 reuses only the M2.1 discrete world
  for Environment A reproduction, M2.1 checkpoint hash utilities, and plotting helpers.

Any change to the JSON content changes the protocol hash and requires a new version with a
new pre-registered document. Confirmation results are evaluated only by loading and verifying
this frozen file and its dataset/suite fingerprints.

## Selected configuration from development screening

Development screening (dev dataset seed `20271231`, model seed `42`) compared three concept
architectures/training configurations with all 10 base concepts mastered and mean test
accuracy >= 0.99; selection rule was lowest total estimated FLOPs among qualifying candidates.
The selected configuration is:

```json
{"activation": "relu", "batch_size": 1024, "eval_every": 20, "hidden_dim": 24,
 "learning_rate": 0.01, "mastery_threshold": 0.99, "min_steps_before_mastery": 20,
 "num_hidden_layers": 2, "steps": 140, "stop_on_mastery": true}
```

Transfer budget screening compared 40 and 80 fine-tuning steps on dev data for related weight
initialization vs random initialization and unrelated-weight initialization. The 40-step
budget did not reach the 25% reduction threshold against both controls; 80 steps did (36.2%
fewer censored examples vs random, 50.7% vs unrelated). The frozen transfer configuration is:

```json
{"batch_size": 1024, "dense_batch_size": 512, "dense_eval_every": 200,
 "dense_learning_rate": 0.005, "dense_matched_steps": 2800,
 "distill_temperature": 1.0, "distill_weight": 0.5, "learning_rate": 0.01,
 "new_steps": 80, "shared_encoder_old_steps": 100}
```

`dense_matched_steps` is derived automatically as
`concept_steps * concept_batch * 10 / dense_batch = 140 * 1024 * 10 / 512 = 2800`, so the
joint dense baselines consume exactly the same expected number of training examples as the
10-concept mesh (`140 * 1024 * 10 = 1,433,600` examples).

## World and dataset integrity

Environments B–F use the M2.2 8-variable categorical world (`seedcode/meshconcept/m22/world.py`):
8 observable variables with 4 unordered class values each (32 one-hot input dimensions). A
concept is a local transition updating one target variable from one source variable using a
`boost`, `reduce`, or `set` rule and threshold in `{1,2,3}`. Concept families are unique
`(target, source, rule)` keys; base concepts use threshold 1, related concepts share the same
family with threshold 2, and unrelated concepts use different families with threshold 2.
Concepts are manually named; this is a synthetic simulator and **not** published Next Concept
Modeling or an external LLM benchmark.

State splits are sampled without replacement across train (3,000), validation (600), test
(1,200), OOD test (500; >=3 variables at boundary class 3) and unseen initial-state pool (400).
All splits are pairwise disjoint. Test/OOD/unseen data are never used for training, mastery,
early stopping or checkpoint selection. Every environment generates deterministic suites
from its dataset seed; fingerprints are embedded in the frozen protocol and re-verified at
load time. Environment A uses the M2.1 discrete concept world only, with new confirmation
dataset seeds and corrected matched-example comparator budgets.

## Arms and matched-budget accounting

Learned arms:

- **A. Monolithic** (`M22MonolithicNet`): concept-conditioned full-state predictor.
- **B. Monolithic + replay** (Environment D): monolithic trained sequentially with replay batches.
- **C. Conventional modular** (`M22ModularNet`): shared trunk with per-concept heads.
- **D. Independent mesh from scratch**: one independent micro-model per concept, trained only on
  that concept's examples. At inference only the routed model is active.
- **E. Independent mesh with frozen existing concepts** (Environment D): previous concept
  checkpoints are never modified.
- **F. Mesh with transfer from related concepts** (Environment B): new concept model initialized
  from the related old concept's weights, or trained with related old model distillation, plus
  random-init and unrelated-weight-init controls.
- **Symbolic reference:** exact rule execution; used only as a correctness reference and never
  counted as a learned baseline or in mesh advantage claims.

Accounting definitions (recorded for every run):

- **Matched examples:** every concept receives the same expected number of training examples.
  Joint baselines sample concepts uniformly, so their step budget is
  `concept_steps * concept_batch * n_concepts / dense_batch`. Primary Gate B arms train to this
  full matched example budget without early stopping so actual examples and estimated FLOPs are
  matched; validation mastery is still recorded during those runs. Compute-to-mastery is
  reported separately as a secondary condition from the first validation step reaching 0.99.
- **Matched total parameters:** dense baseline widths are searched (2 hidden layers) to
  minimize `|actual - mesh_total_params|`; actual counts and relative deviations are reported.
  Active parameters per call are also reported (mesh = one model; modular = trunk + one head;
  monolithic = full network).
- **Matched estimated FLOPs:** `6 * active_parameters * training_examples`, plus
  `2 * teacher_parameters * examples` for distillation. This is a documented proxy, not
  hardware FLOPs. Matched-FLOPs controls train dense baselines from scratch for the same
  estimated FLOPs as the mesh and are reported separately.
- **Matched target accuracy / mastery:** first validation evaluation with clean validation
  accuracy >= 0.99 and at least `min_steps_before_mastery` steps; budget-exhausted runs are
  reported as not mastered and use censored budget values for transfer examples/steps/FLOPs.
- **Resources:** measured training wall-clock on the same device, estimated FLOPs, total and
  active parameters, steps, examples, stage-level peak GPU/CPU memory, checkpoint storage,
  loading time, inference latency, routing overhead, and preprocessing/management overhead
  where measurable. Energy was not measurable with available instrumentation and is reported
  as unavailable. Failed runs are preserved in `failed_experiments.json`.

## Environments and pre-registered gates

Thresholds are taken verbatim from the frozen JSON. A gate is satisfied only if all of its
checks pass on all paired confirmation runs/datasets unless noted.

### Gate A — Environment A: M2.1 reproduction (corrected comparator budgets)

M2.1 discrete world, 10 concepts, 5 seeds × 2 confirmation datasets. Mesh trains 800 steps
per concept at batch 256; monolithic and modular baselines train 8,000 steps each at batch 256
(equal expected examples per concept: 10×800 = 8,000 updates-equivalent).
Required checks:

- mesh seq5/seq10 final-state accuracy >= 0.98 and within 0.02 absolute of M2.1 reference 1.0;
- monolithic and modular matched-example seq5/seq10 final-state accuracy >= 0.98;
- FLOPs ratios vs mesh within 20% relative tolerance of M2.1 reference ratios
  (monolithic 10.06, modular 2.39).

### Gate B — Environment B: matched-budget computational efficiency (H1)

10 base concepts, 5 seeds × 2 datasets, matched total parameters, matched examples (full
budget, `dense_matched_steps = 2800`, batch 512), mesh 140 steps per concept at batch 1024.
Required checks:

- estimated matched-example training FLOPs reduction vs strongest conventional modular
  baseline >= **2.0×** (modular FLOPs / mesh FLOPs >= 2.0);
- positive measured training wall-clock efficiency: modular wall seconds / mesh wall seconds
  >= **1.0**;
- no material accuracy regression: mesh seq5/seq10 final-state accuracy >= modular accuracy
  - 0.01;
- paired seed consistency: >= **80%** of paired runs satisfy FLOPs, wall and accuracy checks;
- independent dataset consistency: each confirmation dataset mean satisfies the FLOPs, wall
  and accuracy checks.

Secondary reported conditions (not part of the primary gate): compute-to-mastery FLOPs/wall
from validation curves, matched-FLOPs controls, total vs active parameter counts, storage,
latency and overhead.

### Gate C — Environment D: continual acquisition and retention (H2)

Three sequential 10-concept stages: base → related → new unrelated; matched per-concept
examples per stage. Arms: frozen independent mesh, monolithic sequential, monolithic+replay,
modular sequential, modular+replay. Required checks for the frozen mesh:

- stage-3 new-concept accuracy >= **0.95**;
- old-concept accuracy degradation <= **0.02** (2 percentage points);
- mixed old/new sequence final-state accuracy >= **0.90**;
- old checkpoints bitwise unchanged (`old_checkpoint_modification = 0`);
- cumulative training FLOPs <= **1.25×** the best replay baseline (monolithic or modular).

### Gate D — Environment B: transfer from related concepts (H3)

Base mesh trained first, then 10 related concepts (same family, threshold 2) fine-tuned for
80 steps at batch 1024. Variants: from-scratch random init (Arm D); related weight init (Arm F);
unrelated weight init control; related-teacher distillation; unrelated-teacher distillation
control; plus a separate exploratory shared-encoder variant (frozen trunk and old heads, new
heads only). Required checks (either weight-init mechanism or distillation mechanism must
satisfy, and old knowledge must be preserved):

- >= **25%** reduction in censored examples (or estimated FLOPs) to mastery vs random-init and
  vs unrelated-transfer/distillation controls;
- paired positive reduction in >= **80%** of paired runs;
- old-knowledge preservation: old concept checkpoints bitwise unchanged and accuracy
  degradation <= **0.0**.

Censored mastery uses the planned budget (80 steps, 81,920 examples) when a concept does not
reach validation accuracy 0.99; mastery never uses test data. The shared-encoder variant is
reported separately and cannot satisfy Gate D because no unrelated shared-encoder control is
pre-registered.

### Gate E — Environment C: compositional knowledge (H4)

Models from Environment B matched-example budget are evaluated on held-out suites:
seq5/seq10/seq15, unseen concept combinations, unseen initial states, OOD initial states
(including error propagation/boundary metrics). Required checks for mesh:

- mean held-out composition accuracy >= **0.90** across seq5, seq10, seq15, unseen
  combinations, unseen initial states;
- seq5 held-out >= 0.90 and seq10 held-out >= 0.90 (depth separated);
- OOD initial-state composition accuracy >= **0.80** (distribution-shift separated);
- compared against the strongest conventional baseline (monolithic or modular) and symbolic
  reference; symbolic is not a learned baseline.

### Gate F — Environment F: sparse scalability (H5)

Concept counts 10, 25, 50, 100 from the M2.2 catalog, 5 seeds × 2 datasets, bounded oracle
routing (direct concept-id lookup; no learned router — M3 not implemented). Active inference
compute and latency measured on a fixed 5-transition sequence over concepts 0–4; storage and
loading measured from saved per-concept checkpoints for one paired run per count; oracle dict
lookup and linear capability scan overhead reported separately. Required checks:

- all required concept counts present: 10, 25, 50, 100;
- active parameters per step (100 vs 10) <= **1.01×**;
- measured fixed-sequence latency per sequence (100 vs 10) <= **1.50×**;
- individual mean accuracy at 100 concepts >= 0.90 and composition mean accuracy at 100
  concepts >= 0.90;
- oracle routing dependence and linear-scan overhead documented as limitations.

## Statistical analysis

Primary results are paired by (dataset seed, model seed); 10 paired runs per condition are
reported as mean, sample standard deviation (ddof=1) and descriptive normal-approximation 95%
CI half-width. This small paired sample is reported as variability, not high-powered
significance. Per-seed paired ratios and per-dataset consistency are reported in
`statistical_analysis.json` and `confirmation_results.json`. Any analysis not specified here
is explicitly post-hoc/exploratory and cannot change the frozen gates.

## Decision rule

- **PROCEED:** Gates A–F all satisfied; recommends a separately reviewed M3 learned-routing
  experiment. M3 is never started automatically.
- **REVISE:** at least one hypothesis has a meaningful positive signal but not all essential
  gates are satisfied; requires a narrowly defined follow-up under a new frozen protocol.
- **STOP:** no meaningful efficiency, continual-learning or transfer advantage survives
  matched comparison.
- **BLOCKED:** environmental/resource constraints prevent credible evaluation; no results are
  fabricated.

## Required implementation and evidence

- Dedicated module: `seedcode/meshconcept/m22/` (`world.py`, `models.py`, `protocol.py`,
  `experiments.py`, `report.py`, `research.py`).
- CLI: `seedcode mesh research-m22 --device cpu --smoke --output outputs/meshconcept/m22_smoke`
  and `seedcode mesh research-m22 --device cuda --max-hours 8 --stage all --output
  outputs/meshconcept/m22`.
- Machine-readable artifacts under `outputs/meshconcept/m22/` and archived under
  `docs/evidence/meshconcept-m22/` (JSON, CSV, markdown, plots, manifests, resource usage,
  failed runs, learning curves, statistics, report). Large checkpoints are not committed.
