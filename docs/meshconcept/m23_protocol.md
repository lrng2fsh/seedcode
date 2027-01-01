# MeshConcept M2.3 — Frozen Protocol (v1)

## Status and freeze record

- **Protocol file:** `configs/meshconcept/m23_protocol_v1.json`
- **Protocol id:** `meshconcept-m23-v1`
- **Protocol SHA-256:** `44cb492cc08dbd7f58c02e34e0e6dc1877e37b3128c7be62f48e39dad3312a2a`
- **Frozen before formal audit/confirmation:** yes. Development screening was run only on
  development dataset seed `20290101` (model seed `42`); the protocol, selected arms, frozen
  thresholds, seeds and dataset fingerprints were written and committed before any audit
  (`20290111`) or confirmation (`20290121`, `20290131`) run.
- **M2.2 historical evidence preserved unchanged** (`db227a7`/`aca6607`).
- **Seeds:** model seeds `42, 43, 44, 45, 46`; development dataset `20290101`; audit dataset
  `20290111`; final confirmation datasets `20290121`, `20290131`. Audit is a separate integrity
  split and is not used for gate scoring or threshold changes.
- **Budget:** M2.3 cap **6.25 GPU-hours**; M2.2 recorded 1.748 GPU-hours, so the cumulative
  program cap of 8.0 GPU-hours is respected. Maximum 100,000 parameters per model (correcting
  the M2.2 25,000 cap that prevented matched 30/40-concept dense capacities). Persistent
  resource accounting, resume cache and per-step budget enforcement apply to all stages.

Any content change changes the protocol hash and requires a new frozen version.

## Development screening record (dev dataset seed 20290101 only)

Stage A diagnosis was run before intervention selection (`stage_a_root_cause_dev.json`):
original M2.2-style mesh vs conventional modular on identical standard training coverage.
Representative development results (single dev seed/model seed):

- Original mesh: ID individual 1.000, OOD individual 0.717, seq5 0.937, seq10 0.917,
  seq15 0.840, seq20 0.860, OOD initial-state composition 0.403, boundary initial 0.797,
  extrapolation initial 0.223.
- Conventional modular (flat, matched 14,920 params): ID 1.000, OOD individual 0.979,
  seq5 0.997, seq10 0.993, seq15 0.990, seq20 0.990, OOD initial-state 0.943, boundary
  initial 0.977, extrapolation initial 0.847.
- Conventional modular role-aware (same role representation given to baselines): OOD
  initial-state 0.900, held-out mean 0.983.
- Root-cause diagnostics measured state-space coverage (`k>=3` OOD outside standard training
  boundary-count support), intermediate-state drift/error, boundary errors, and calibration;
  oracle replacement/perfect-input controls confirm errors are sensitive to intermediate-state
  distribution shift (diagnostic only; never counted as learned ability).

Intervention screening used matched example budgets and Gate B margin score (minimum normalized
margin over OOD initial-state, held-out mean, seq5/10/15; ties lower cost):

- **B1 selected:** `B1_boundary_mixture` (50% M2.2 ID train + 50% boundary k=2 states;
  stratified and curriculum variants also evaluated). Development OOD initial-state 1.0,
  held-out mean 1.0, seq5/10/15/20 1.0.
- **B2 selected:** `B2_local_role` (declared target/source role view, 8 input dims, hidden 32;
  canonical-all and local-relative variants also evaluated). Development OOD initial-state
  0.833, held-out mean 0.970, individual OOD 0.949.
- **B3 selected:** `B3_rollout_exact` (50/50 training-only exact-rule rollout states from
  training initial states + coverage states; all evaluation rows excluded; self-rollout,
  error augmentation, scheduled exposure, length-10 rollout and local-corrective variants also
  evaluated). Development OOD initial-state 0.993, held-out mean 1.0.
- **B4 shared hybrid (arm G):** frozen shared encoder trained jointly, then independent concept
  heads on frozen features; development OOD initial-state 0.773, held-out mean 0.905; retained
  as a comparison arm but not selected for the combination.
- **H combination selected:** `H3_all_three` = `local_role` + `boundary_mixture` +
  `rollout`; development OOD initial-state 1.0, held-out mean 1.0, seq5/10/15/20 1.0,
  individual OOD 1.0. Ablations D/E/F isolate coverage, representation and rollout mechanisms.

Selected frozen arms:

| Arm | Description | Frozen config |
|---|---|---|
| A | Original M2.2-style independent mesh | flat, hidden 24, standard train |
| B | Conventional monolithic | flat, architecture matched to H total params |
| C | Conventional modular | flat, architecture matched to H total params |
| C_role | Conventional modular role-aware control | same `local_role` view as E/H |
| D | Mesh + coverage (B1) | flat, hidden 24, `boundary_mixture` |
| E | Mesh + abstraction (B2) | `local_role`, hidden 32, standard train |
| F | Mesh + composition training (B3) | flat, hidden 24, exact-rule rollout mix |
| G | Shared representation hybrid (B4) | frozen encoder (16 hidden) + independent heads (24) |
| H (primary) | Best combination | `local_role`, hidden 32, `boundary_mixture` + exact-rule rollout |
| symbolic | Correctness reference | exact rule; never counted as learned |

Frozen base training config: hidden 24 (or arm-specific above), 2 layers, ReLU, lr 0.01,
batch 1024, 140 steps, eval every 20, mastery threshold 0.99, no early stop in primary
matched-example arms. Frozen dense matched examples: 140×1024×10/512 = 2,800 steps at batch
512, lr 0.005, full budget. Transfer: 80 fine-tuning steps, batch 1024, lr 0.01, eval every 5,
min 5 steps. All thresholds are in the frozen JSON and match this document.

## World and evaluation regimes

M2.2 8-variable × 4-class categorical world reused without modification. Every dataset seed
generates pairwise-disjoint validation, ID test, OOD test (>=3 boundary class-3 values),
unseen initial pool, boundary pool (exactly 2 class-3 values), structural-shift pool (all
values <=2), extrapolation pool (>=5 class-3 values) and stratified training coverage pool
(k=0,1,2 boundary counts, 1,000 states each). Training-coverage pools exclude all evaluation
states. Confirmation OOD states and answers are never used to construct training data.

Evaluation regimes reported separately: ID unseen examples; unseen concept combinations;
unseen initial states; boundary initial states; structural distribution shift; role
substitution; extrapolation beyond standard training boundary support; sequence depths 1, 5,
10, 15 and 20 (depth 20 exploratory). Support diagnostics report exact-state overlap and
boundary-count coverage for every regime; improved coverage is never described as genuine
extrapolation.

Role-based representations (`canonical_all`, `local_role`, `local_relative`) use only the
declared target/source variable roles; no rule, threshold or answer is encoded. The same
`local_role` representation is provided to the role-aware conventional modular baseline
(`C_role`).

Rollout training uses exact rule transitions from training-only initial states and random
concept sequences; all states overlapping any evaluation pool are removed. Rollout wall-time
and a conservative FLOPs proxy are included in costs. Oracle controls in Stage A are
diagnostic only and never counted as learned capability.

## Pre-registered gates (verbatim thresholds in JSON)

### Gate A — Reproduction and diagnosis

- original mesh individual ID accuracy >= 0.98;
- arm A seq10 accuracy within 0.20 absolute of M2.2 reference 0.8907;
- original mesh OOD initial-state accuracy <= 0.85 (failure reproduced);
- strongest conventional modular OOD initial-state accuracy >= 0.80 (contrast reproduced);
- all seven diagnostic controls present: fully learned composition, perfect intermediate
  inputs, one learned concept with oracle rest, one oracle transition with learned rest,
  controlled state perturbations, intermediate-state evaluation, identical training coverage.

### Gate B — Generalization (primary candidate H)

- OOD initial-state accuracy >= 0.80;
- held-out composition mean >= 0.90;
- seq5 >= 0.95; seq10 >= 0.90; seq15 >= 0.90; seq20 reported exploratory only;
- compared with the strongest conventional modular baseline (C or C_role by held-out
  accuracy): candidate held-out and OOD accuracy within 0.01 regression of that baseline.
  Improvement over M2.2 alone is not sufficient.

### Gate C — Continual learning

- new-concept accuracy >= 0.95; old degradation <= 0.02; old checkpoints bitwise unchanged;
- mixed old/new sequence accuracy >= 0.90;
- cumulative FLOPs <= 1.25× best properly matched replay baseline. Conventional retention
  baselines use matched 30-concept capacity (no M2.2 25k cap confound) and replay updates
  both new and replayed concept weights.

### Gate D — Knowledge transfer

- related weight initialization reduces censored examples or FLOPs to mastery by >= 25%
  versus random init and versus unrelated initialization;
- paired positive fraction >= 0.80; old knowledge/checkpoints preserved;
- conventional modular and monolithic transfer baselines are run and reported (censored
  outcomes separated from successful mastery times; negative transfer reported).

### Gate E — Computational efficiency at equivalent compositional accuracy

- primary candidate held-out compositional accuracy within 0.01 of the strongest conventional
  modular baseline (C or C_role);
- matching example budgets with all intervention costs (rollout generation, preprocessing,
  shared representation phases, replay, etc.): estimated training FLOPs ratio modular /
  candidate >= 2.0;
- positive measured wall-clock efficiency (modular total seconds / candidate total seconds
  >= 1.0);
- paired success fraction >= 0.80 and per-dataset consistency. Estimated FLOPs and measured
  wall-clock are reported separately; matched-example cost is not used for superiority when
  accuracy differs materially (>0.01). Matched-FLOPs controls and compute-to-mastery are
  reported as secondary conditions.

### Gate F — Architectural preservation

- independently addressable concept models for primary candidate H;
- revalidate scaling 10/25/50/100 concepts under bounded oracle routing: active parameters
  per fixed-step invocation ratio 100/10 <= 1.01, measured latency ratio 100/10 <= 1.50,
  individual accuracy at 100 >= 0.90, composition accuracy at 100 >= 0.90;
- old checkpoints unchanged when adding concepts (no unnecessary retraining of unrelated
  concepts); shared representation dependencies accounted (none for H; G costs tracked);
- oracle-routing dependence and linear-scan overhead documented (M3 learned router not
  implemented).

## Statistical analysis and decision rule

Paired by (dataset seed, model seed), five model seeds × two confirmation datasets = 10
paired runs. Report mean, sample std (ddof=1), normal-approximation 95% CI; small-n
descriptive variability, not high-powered significance. Censored transfer outcomes use the
frozen planned budget when validation mastery is not reached; successful mastery times are
reported separately. Failed/aborted runs are preserved in resource/evidence logs.

Decision rule (pre-registered):

- **PROCEED:** all Gates A–F satisfied by primary candidate H; recommend a separately reviewed
  M3 learned-routing experiment (never started automatically).
- **PIVOT:** Gate F fails, OR (Gate B or Gate E fails and a shared/hybrid or conventional
  modular baseline satisfies all Gate B generalization thresholds with >= 2 percentage-point
  held-out accuracy advantage over H); identify properties to preserve vs abandon.
- **REVISE:** at least one essential gate has a meaningful positive signal but not all gates
  are satisfied and PIVOT does not hold; identify the smallest justified follow-up under a new
  frozen protocol.
- **STOP:** no meaningful architectural advantage survives fair comparison and PIVOT does not
  hold.
- **BLOCKED:** environmental/resource constraints prevent credible evaluation.

## Required deliverables and commands

Module `seedcode/meshconcept/m23/`; CLI `seedcode mesh research-m23` with `--stage
development|audit|confirmation|all`, `--smoke`, `--force`, `--protocol`, `--max-hours`.
Docs `m23_spec.md`, `m23_protocol.md`, `m23_progress.md`; evidence
`docs/evidence/meshconcept-m23/`; no large checkpoints committed; complete regression suite
must pass. Stop after M2.3 and await independent review; do not merge `main` or start M3.
