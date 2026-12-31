# MeshConcept Phase 1 — pre-registered research protocol (v1)

Status: **frozen before the formal benchmark**.
Machine-readable protocol: `configs/meshconcept/protocol_v1.json`
Protocol id: `meshconcept-phase1-v1`
Version: `0.1.0`
Protocol SHA-256: `e17b629b34f998a676db0dbce7b4c6ce80611b4404e148733d81043a326977c2`

The JSON file is authoritative: it embeds dataset/suite fingerprints, thresholds and a
content hash. The benchmark verifies fingerprints at start and refuses to run if generators
differ. Thresholds, domains, rounding and the decision rule below must **not** be changed
after observing results. Any amendment must be recorded here with a date and reason while
outcomes are still unobserved; none was made before the formal run.

## Scope

Phase 1 implements **M0** (independent micro-models), **M1** (model communication) and
**M2** (compositional generalization), plus the basic five-old/five-new retention experiment
required by section 12 of the specification. **M3–M7 are deferred** and not implemented:
learned routing, dynamic model allocation, NCM, full continual learning, large-scale sparse
activation. No recursive self-improvement, autonomous research agents, external LLM APIs,
NLP, RL, JEPA, distributed clusters, web dashboards or unrestricted architecture evolution.

## Hypothesis

Independently trained miniature neural networks, each owning its own weights and communicating
through standardized numerical interfaces, provide a measurable advantage over a
parameter-matched monolithic network in compositional generalization, knowledge retention, or
active-parameter efficiency, while meeting bounded primitive accuracy criteria. Oracle routing
is a deterministic control and is not evidence of learned reasoning. A negative result is
accepted and reported without changing criteria.

## Frozen settings

| Setting | Value |
|---|---|
| Seeds | 42, 43, 44, 45, 46 |
| Steps per primitive micro-model / primary dense arm | 1000 |
| Composition fine-tuning steps (dense baselines only) | 250 |
| Batch size | 256 |
| Optimizer / schedule | AdamW, cosine, lr 1e-3, weight decay 1e-4 |
| Validation evaluation interval | every 100 steps; best validation checkpoint retained |
| Matched-examples dense multiplier | 10x primitive steps and 10x composition steps |
| Dataset seed / suite seed | 20261231 / 20261232 |
| Micro-model architecture | 8 -> 16 -> 16 -> 8, ReLU, 552 trainable parameters |
| Dense monolithic (Baseline A) | op one-hot + 8 vector -> 62 -> 62 -> 8, 5,588 params |
| Dense modular (Baseline D) | shared trunk 8->16->16 + 10 heads 16->20->8, 5,496 total / 924 active per call |

### Numerical domain and rounding

- Primitive training operands: integers in `[-10, 10]`.
- Extrapolation operands: integers in `[-20, 20]` with at least one used operand outside
  `[-10, 10]`.
- Primitive division requires `|b| >= 1`. Generated expressions require
  `|denominator| >= 0.5`; invalid assignments are rejected.
- Exact-match accuracy: `round_half_away_from_zero(prediction) ==
  round_half_away_from_zero(target)`.
- Input/output representation: explicit 8-vector; slot 0/1 operands; slot 0 canonical value;
  remaining output slots trained toward zero; no normalization in Phase 1.

### Dataset splits

- Deterministic complete-grid partition per primitive: 60% train, 15% validation, 25% held-out
  test. For binary ops the valid ordered pair grid is shuffled and split; for unary ops the
  used operand values are partitioned so no used value leaks across splits. Division excludes
  `b = 0`. Extrapolation pairs are drawn without replacement from the wider-range pool disjoint
  from the in-domain grid (500 per primitive).
- Expression suites: `comp_observed_combos` (300), `comp_unseen_combos` (300),
  `comp_unseen_structures` (300), `comp_extrapolation` (300, wider-range operands with at
  least one leaf outside training range), `depth_2` / `depth_3` / `depth_4` (300 each),
  `retention_combined` (300), and M1 suites `m1_add_mul` (200), `m1_sub_abs` (200),
  `m1_mul_gt` (200), `m1_full_diamond` (300).
- All datasets and suites are generated deterministically; fingerprints are embedded in the
  protocol and verified by the symbolic baseline before training (`targets_verified` must be
  100%).

### Training conditions

- **MeshConcept (Baseline B):** 10 independent micro-models, each trained with its own
  optimizer and initialized/trained on its own primitive split only. No composition examples
  are shown to micro-models. Oracle routing over explicit DAGs.
- **Monolithic (Baseline A):** one op-conditioned network trained on mixed primitive batches
  for 1000 steps, then unrolled oracle-routed composition fine-tuning on the four
  `COMPOSITION_TRAIN_TEMPLATES` for 250 steps.
- **Conventional modular (Baseline D):** shared trunk + per-op expert heads, jointly trained
  with the same primitive and composition schedule as Baseline A.
- **Controls:** `*_no_composition` snapshots (before composition fine-tuning) and
  `*_matched_examples` arms (10x steps so each operation receives as many examples as a mesh
  micro-model, at higher compute). These conditions are reported separately, never treated as
  equivalent.
- **Symbolic (Baseline C):** exact deterministic arithmetic; correctness reference only, not
  a learned system.
- Composition test structures are excluded from all composition training. Composition
  training uses exactly the four `COMPOSITION_TRAIN_TEMPLATES` (depth 2 merge) with fresh
  in-domain operands; test suites add unseen op combinations and depth-3 structures.

### Retention experiment

Old capabilities: `add, sub, mul, abs, neg`. New capabilities: `div, min, max, gt, lt`.

1. Train five old micro-models; evaluate and save weights; record hashes.
2. Train only five new micro-models (old checkpoints untouched by construction).
3. Verify old checkpoint hashes; reload old models and re-evaluate them; evaluate new models
   and the `retention_combined` suite (300 expressions mixing old and new capabilities).
4. Compare to monolithic sequential training without replay (same old/new stage schedule) and
   monolithic training with 50/50 replay (same new examples plus equal replay examples per
   step), each in primary and 5x matched-examples variants (5x = number of ops in each stage).

## Pre-registered definitions

- `add_sub_in_domain_exact_match`: mean held-out in-domain test exact-match of `add` and `sub`.
- `heldout_composition_exact_match`: unweighted mean exact-match over
  `comp_observed_combos`, `comp_unseen_combos`, `comp_unseen_structures`.
- `generalization_gap_primitive`: mean over primitives of (in-domain test exact-match minus
  extrapolation exact-match).
- `generalization_gap_composition`: `comp_observed_combos` exact-match minus
  `comp_unseen_structures` exact-match.
- `old_capability_retention`: mean over the five old ops of (after test exact-match / before
  test exact-match); undefined if any before value is zero. `retention_combined_exact_match`
  is reported alongside it as system-level evidence.
- `active_parameters_per_call`: parameters participating in one model invocation (mesh 552,
  monolithic 5,588, modular 924).

## Pre-registered success criteria (fixed thresholds)

| Criterion | Threshold |
|---|---|
| Add/sub in-domain exact-match | mean >= 0.99 |
| Held-out composition exact-match | mean >= 0.95 |
| Frozen micro-model checkpoints | unchanged manifests, tensor and weights-file hashes |
| Isolated frozen-model performance | no degradation (`max_degradation <= 0.0`) |
| Reproducibility | all five seeds individually meet both accuracy thresholds and seed-42 add retrain matches saved tensor hash |
| Primary advantage | at least one of the three metrics below |

Primary advantage metrics (paired by seed, five seeds):

1. **Composition:** mesh mean `heldout_composition_exact_match` minus the strongest non-mesh
   neural baseline mean on the same suites (strongest baseline chosen by highest mean) is at
   least **+0.05** absolute, positive in at least **80%** (4/5) of seeds.
2. **Retention:** mesh mean `old_capability_retention` minus the strongest sequential
   monolithic baseline mean is at least **+0.05** absolute, positive in at least **80%** of
   seeds. Replay baselines are reported separately and are not part of this comparator.
3. **Active parameters:** mesh active parameters per call are at most **25%** of Baseline A
   active parameters per call, with total parameter budgets within **10%** of each other.

## Decision rule

- `proceed`: all pre-registered criteria are satisfied (including at least one primary
  advantage). This only recommends review of the evidence; M3+ are not started automatically.
- `stop`: a hard integrity criterion fails (frozen checkpoints or isolated frozen-model
  performance), or either primary accuracy threshold fails. Record the failure, preserve the
  evidence, and do not proceed to M3.
- `revise`: accuracy and integrity pass but reproducibility or all primary advantages are not
  satisfied; revise without changing thresholds ex post.
- Any run whose settings differ from this protocol is labelled `formal_protocol_run: false`
  and receives recommendation `not_a_formal_run`; it is never used for promotion.

## Metrics recorded

Training loss, validation loss, test loss (MSE and RMSE), exact-match accuracy, MAE, RMSE,
composition accuracy, generalization gap, knowledge retention, total and active parameters,
training time, inference latency, peak CPU memory, peak GPU memory (explicitly `null` when
CUDA is unavailable), checkpoint size, model loading time, number of activated models,
expression depth and estimated training compute (`6 * active_params * examples` proxy).
Unavailable/undefined metrics are reported as `null`/`n/a`; no measurements are fabricated.
