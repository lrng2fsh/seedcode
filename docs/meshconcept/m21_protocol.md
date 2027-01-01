# MeshConcept M2.1 — frozen confirmation protocol

Status: **frozen before formal confirmation (confirmation datasets and results not yet accessed)**.
Machine-readable protocol: `configs/meshconcept/m21_protocol_v1.json`
Protocol id: `meshconcept-m21-v1`
Protocol SHA-256: `238b84eee7e568f5e562c619e452a99972c31b1e882b47a36305f4c8936583fa`

The JSON file is authoritative: it embeds development/confirmation dataset, suite, split and
selection fingerprints plus fixed thresholds and a content hash. Confirmation verifies these
fingerprints before training. Thresholds, selections and the decision rule below are fixed for
the confirmation run and must not be changed after observing confirmation outcomes.

## Scope and exclusions

M2.1 investigates why Phase 1 failed (multiplication, composition, extrapolation) and whether
independent micro-models are more reliable on discrete concept prediction than continuous
arithmetic. M3 learned routing, dynamic allocation, NCM implementation, JEPA, autonomous
agents, recursive self-improvement, external LLMs, distributed infrastructure and large-scale
sparse activation are **not implemented**. Phase 1 evidence under
`docs/evidence/meshconcept-v01/` is preserved unchanged and is not reinterpreted as success.
Symbolic controls (F1/F2/F3/F4, symbolic baseline) are diagnostic tools only and are never
counted as learned MeshConcept capabilities.

## Data separation and seeds

| Purpose | Dataset seed | Suite seed |
|---|---|---|
| Development/screening only | 20261231 | 20261232 |
| Confirmation dataset 1 | 20270101 | 20270102 |
| Confirmation dataset 2 | 20270111 | 20270112 |

Model seeds for confirmation: **42, 43, 44, 45, 46** on each independent confirmation dataset
(10 paired confirmation runs per arm). Development screening used seed 42 on the development
dataset and validation-only selection; **no confirmation data was generated or evaluated before
this protocol was committed**. Test/confirmation splits are never used for hyperparameter
selection; confirmation results are evaluated once and preserved as-is.

## Development-derived selections (frozen)

### Representation (Stage C)

Screening on development data (seed 42, 1000 steps, reference 8→16→16→8 ReLU, validation
exact-match selection) ranked `C1 > C0s > C2 > C0 > C4 > C3`. Selected: **`C1` (normalized
scalar, 8-vector interface, fixed train-only input/target standardization, decode before
passing to another model)**. Development validation exact-match: C1 0.8459 vs C0 control
0.8322; test MAE C1 0.595 vs C0 0.853. C3 (digit classification over ±999) and C4 (integer
classification over [-100, 100]) are bounded discrete representations; fractional/out-of-range
targets are rounded/bounded and reported separately; they are not treated as general
arithmetic.

### Capacity/architecture/loss per primitive (Stage D)

Staged search: D1 capacity budgets {100, 250, 500, 1000, 2500, 5000, 10000} at 2 layers, ReLU,
MSE; D2 layers {1,2,3} × activations {ReLU, GELU, SiLU} at a ~1000-parameter reference (selected
global pair: 2 layers, ReLU); D3 losses {MSE, MAE, Huber} at the reference. Screening used 400
steps on the development dataset with validation-only checkpoint selection and per-op
validation reliability thresholds (`add/sub/gt/lt/min/max/abs/neg`: exact-match ≥ 0.99; `mul` ≥
0.95; `div`: MAE ≤ 0.10 and RMSE ≤ 0.25). Selection rule per op: smallest actual parameter
count meeting the validation threshold; otherwise the best validation score. Frozen selected
configurations (actual parameter count, not the nominal budget, is reported):

| Op | Target budget | Actual params | Hidden | Layers | Activation | Loss | Dev reliable? |
|---|---:|---:|---:|---:|---|---|---|
| abs | 2500 | 2528 | 42 | 2 | relu | mse | yes |
| add | 1000 | 1016 | 24 | 2 | gelu | mse | yes |
| div | 10000 | 9927 | 91 | 2 | relu | mse | no (dev val MAE 0.254) |
| gt | 500 | 503 | 15 | 2 | relu | mse | yes |
| lt | 100 | 96 | 4 | 2 | relu | mse | no (dev val exact 0.985) |
| max | 5000 | 4968 | 62 | 2 | relu | mse | no (dev val exact 0.985) |
| min | 5000 | 4968 | 62 | 2 | relu | mse | no (dev val exact 0.939) |
| mul | 1000 | 1016 | 24 | 2 | silu | mse | no (dev val exact 0.227) |
| neg | 500 | 503 | 15 | 2 | relu | mse | yes |
| sub | 1000 | 1016 | 24 | 2 | gelu | mse | yes |

All selected arithmetic models use representation C1, so input/output dims are 8/8. The
confirmation run reports every op regardless of development reliability; failing ops are
evidence, not grounds to alter the selection post hoc.

### Intermediate-domain condition (Stage E)

Conditions: **E0** original primitive training domain [-10, 10]; **E1** expanded integer domain
[-20, 20] excluding all leaf evaluation pools; **E2** composition-aware domain = E0 training
sets plus supplementary single-op examples collected from the four training-only composition
templates with leaf values drawn from training splits only, filtered against all leaf
evaluation operand pools (no held-out structures, no test operands; `gt`/`lt` do not occur in
the training-only templates and receive no supplementary examples). Development held-out
composition exact-match (seed 42): E0 0.5878, E1 0.5322, E2 0.5333; selection rule (highest
development held-out composition, ties prefer E0) selected **E0**. All three conditions are
still evaluated on confirmation data and reported separately, including fractional leaf
operands, in-domain/out-of-domain intermediate operands and fractional intermediate operands.

### Concept task configuration (Stage G)

Synthetic deterministic 7-variable observable world (material, temperature band, physical
state, location, movement state, integrity, container state), 25-dimensional concatenated
one-hot state encoding, 10 manually named deterministic concept transitions each updating one
target variable. All variables are observable; no hidden simulator variables are given to any
model; simulator rules generate targets only and are never called to obtain learned
predictions. Valid states exclude (ice & gas) and (container location & no container state);
all transitions preserve validity. Oracle routing is used for composition; concepts are
manually assigned, not emergent.

Development screening over hidden widths {16, 32, 64} (400 steps, old concepts, validation
exact-match) selected **hidden 32**, 2 layers, ReLU. Confirmation hyperparameters: independent
concept models 800 steps; joint monolithic/modular baselines 1000 steps; batch size 256,
AdamW lr 1e-3, cosine, weight decay 1e-4. Concept baselines:

- **Monolithic**: concept one-hot + state one-hot (35 inputs) → 114 → 114 → 25 per-variable
  logits (2 layers), mean cross-entropy over the 7 variables, predicts full next state.
- **Modular**: shared trunk 25→44→44 + 10 concept-specific heads 44→34→target vocabulary,
  jointly trained, oracle head.
- **MeshConcept**: 10 independent classifiers (25→32→32→target vocabulary), own weights,
  oracle routing; sequence execution encodes current state, calls the selected concept model,
  updates its target variable, and feeds the predicted state forward.
- **Symbolic**: exact simulator (correctness reference, not a learned baseline).

Retention: old concepts = heating, cooling, melting, freezing, movement; new concepts =
collision, breaking, opening, closing, containment. Baselines: monolithic sequential (old then
new concepts, no replay), monolithic replay (second stage mixes new and old concept batches
50/50 with the same new-example budget), frozen modular experts (joint trunk + old heads
trained, then trunk and old heads frozen and only new heads trained). MeshConcept freezes old
concept checkpoints and trains only new concept models; checkpoint hashes and isolated old
accuracy are verified.

Sequence suites (per dataset seed, generated deterministically from held-out test states):
`seq5_heldout` (300×5), `seq8_heldout` (200×8), `seq10_heldout` (300×10),
`unseen_combinations` (300×5 sequences avoiding 10 canonical observed adjacent concept pairs),
`unseen_initial_states` (300×5 from a held-out initial-state pool disjoint from the other
suites), `retention_mixed_sequences` (300×6 containing both old and new concepts). Unseen
initial states are disjoint from training/validation and from other suite pools; complete
transition sequences are never used for individual-transition training.

## Frozen gates and decision rule

### Gate A — primitive reliability (confirmed C1/selected-config mesh, 2 datasets × 5 seeds)

- add + sub in-domain exact-match ≥ **0.99** (mean);
- mul in-domain exact-match ≥ **0.95**;
- gt + lt (comparisons) exact-match ≥ **0.99**;
- min/max/abs/neg exact-match ≥ **0.99**;
- division numerical tolerances: in-domain raw MAE ≤ **0.10** and RMSE ≤ **0.25** (rounded
  division exact-match is reported separately and is not sufficient evidence of numerical
  correctness).

### Gate B — composition (confirmed fully learned mesh)

- held-out composition exact-match (mean of `comp_observed_combos`, `comp_unseen_combos`,
  `comp_unseen_structures`) ≥ **0.95**;
- meaningful improvement over the Phase 1 reference 0.3889 requires ≥ **+0.05** absolute;
- separately reported: fully learned (F0/Gate B), perfect-intermediate diagnostic (F1), unseen
  structures, depth 2–4, numerical extrapolation and composition suites, and F2/F3/F4.

### Gate C — concept prediction (confirmed mesh, 2 datasets × 5 seeds)

- individual concept transition accuracy ≥ **0.99** (mean);
- `seq5_heldout` final full-state accuracy ≥ **0.95**;
- `seq10_heldout` final full-state accuracy ≥ **0.90**;
- frozen concept checkpoints unchanged (manifest/tensor hashes);
- isolated frozen concept accuracy unchanged (max degradation ≤ 0.0).

### Gate D — architectural advantage

- accuracy-based advantages require a minimum **+0.05 absolute** improvement with a positive
  paired fraction ≥ **0.80** over the strongest relevant learned baseline:
  - concept sequence metric = mean of `seq5_heldout` and `seq10_heldout` final full-state
    accuracy; comparator = strongest of joint monolithic and joint modular (symbolic excluded);
  - concept retention metric = mean old-concept accuracy after/before new-concept learning;
    comparator = strongest of monolithic sequential, monolithic replay and frozen modular
    experts;
  - arithmetic composition comparator = recorded Phase 1 strongest non-mesh learned baseline
    0.3760 (`modular_matched_examples`); this is a preserved reference-only comparator, not a
    matched M2.1 baseline run;
- active-parameter efficiency is reported as a structural observation only.

### Decision rule

- **PROCEED**: (Gate C satisfied AND a concept-sequence or concept-retention advantage ≥ 5pp is
  satisfied) OR (Gate A and Gate B satisfied AND the arithmetic composition advantage ≥ 5pp is
  satisfied). PROCEED only recommends review for M3 learned routing; M3 is not implemented or
  started automatically.
- **REVISE**: no full PROCEED path, but at least one gate/advantage passes and a specific,
  experimentally isolated bottleneck is identified under this protocol.
- **STOP**: no meaningful advantage over conventional alternatives within the research budget,
  or an integrity check fails.

## Budget and integrity

- Default aggregate GPU budget cap: **8 hours** (`resource_budget.max_hours = 8.0`); stage wall
  time, peak CPU/GPU memory, training steps, examples and estimated FLOPs proxy are recorded in
  `resource_usage.json`. Per-model parameter cap 25,000. Stage cache supports resume; a CPU
  smoke mode exercises every path with minimal compute and never yields a research decision.
- Confirmation results are evaluated once; if a confirmation experiment fails, its result is
  preserved. Any subsequent experiment requires a new protocol and fresh confirmation data.
- No claim of intelligence, emergent concepts, learned reasoning or RSI is made from these
  synthetic tasks.
