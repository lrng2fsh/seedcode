# MeshConcept M5 — Frozen Protocol (v1)

**Protocol file:** `configs/meshconcept/m5_protocol_v1.json`
**Protocol ID:** `meshconcept-m5-v1`
**Schema:** `meshconcept-m5-protocol-v1`
**Protocol SHA-256 (content hash):** `2fb27b69856b1a813b9281875854e2107c44fc9ddab20fd72c247f576f348802`
**Frozen before audit/confirmation:** yes (configuration and implementation committed
before the formal confirmation run; development screening used only the development
seed family). Any later change to protocol content requires a new protocol version and
must be disclosed; reporting-only code fixes are disclosed with commit hashes and do not
alter protocol content or historical evidence.

## 1. Provenance and integrity

- M2.1–M4 implementations, configs, protocols, evidence and checkpoints are preserved
  unchanged. Frozen historical hashes verified at M5 Stage A:
  - M3 protocol SHA-256: `b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05`
  - M4 protocol SHA-256: `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`
- M4 commit `a7f9afd` integrity audit: **QUALIFIED** independence. The commit hardened
  stochastic-target abstention after an aborted partial confirmation on the same frozen
  M4 confirmation seeds; the original partial run was not archived, its 0.141 GPU-h and
  qualitative discrepancies are disclosed in M4 progress/final evidence, and historical
  M4 evidence is preserved without silent revision. M5 replicates the affected
  abstention/no-relation/changing/outside-language profiles on fresh untouched seeds
  (base `55_000_000`, 8 scenarios) and requires all replication checks to pass.
- M5 does not modify or overwrite M4 evidence, checkpoints or protocol files.

## 2. Seeds and split independence

| Split | Seed base | Use |
|---|---:|---|
| Development | `60_000_000` | Development screening only; used to select representation policy/engine/thresholds before freeze |
| Audit | `70_000_000` | Isolation/integrity audit checks; never confirmation evidence |
| Confirmation 1 | `120_000_000` | Independent formal confirmation family 1 |
| Confirmation 2 | `130_000_000` | Independent formal confirmation family 2 |
| M4 audit replication | `55_000_000` | Fresh untouched M4 abstention replication only |
| Smoke | `1_000_000` / `3_000_000` / `4_000_000` / `5_000_000` | Dedicated low seed family; never touches formal dev/audit/confirmation seeds |

Paired model seeds: `(42, 43, 44, 45, 46)` (at least five). Split seed sets are pairwise
disjoint and verified programmatically by the protocol fingerprint check and tests.
Confirmation uses both fresh confirmation families; Stage H lifelong opportunities are
combined across both families (`13 + 12 = 25`). Smoke uses reduced stage counts and
produces only `SMOKE_ONLY`.

Scenario suites are generated deterministically from sorted stage-count keys (so JSON
key sorting cannot change fingerprints), and each scenario has an evaluator-side hidden
spec fingerprint stored in the frozen protocol's `scenario_spec_fingerprints`. The
protocol content hash covers all counts, seeds, suites, fingerprints, thresholds,
environment settings, definitions and resource budgets; loading rejects any hash
mismatch or recomputed fingerprint mismatch.

## 3. Stage coverage and counts (formal confirmation per seed family)

- **Stage A — Reference, integrity, M4 audit, integration**: M3 reference reproduction on
  CPU/GPU; historical protocol/checkpoint integrity; M5 static/runtime isolation and
  internal/external evidence audits; M4 integrity audit + fresh-seed replication;
  M4-discovered categorical relation -> M5 Factory/promotion/registration/router/M3
  bridge integration; context-memory persistence check.
- **Stage B — Autonomous acquisition** (counts per family unless noted):
  - categorical positives: atomic 2, conjunction 2, switch 2, composition 1, multiple 1,
    misleading 1;
  - numerical positives: linear 2, quadratic 2, threshold_relu 2, interaction 2,
    saturation 2, conditional_linear 2, misleading 1;
  - physics 2;
  - negative controls: categorical no_relation/unidentifiable/changing/outside_language
    (1 each), numerical no_relation/unidentifiable/changing (1 each);
  - noisy numerical linear_noisy 1 (public Gaussian observation noise `std=0.05`).
- **Stage C — Representation comparison**: symbolic-friendly categorical atomic 1,
  switch 1; numerical linear 1, threshold_relu 1; physics 1; neural-friendly numerical
  outside_language 2, linear_noisy 1. All constructed candidates (symbolic,
  compositional when applicable, neural, hybrid) are evaluated on the same fresh
  independent validation rows; automatic selection is compared with each fixed arm.
- **Stage D — Compositional discovery**: all 10 hidden M5 catalog profiles
  (`nested_affine`, `nested_product`, `bilinear_shift`, `conditional_product`,
  `conditional_plus_repeat`, `nested_conditional`, `repeated_transform`, `deep_gate`,
  `ternary_mix`, `conditional_bilinear`) plus one numerical outside-language control;
  reusable abstraction benchmark on a two-concept motif.
- **Stage E — Context-aware memory**: per family one categorical pair (atomic source;
  related same-structure different-parameter target; incompatible multi-relation target
  with same public output context and different structure) and one numerical pair
  (linear source; related same-structure target; incompatible nonlinear target). Five
  modes × three context kinds (identical/related/incompatible).
- **Stage F — Safe promotion**: duplicate-pair case (acquire same relation twice in one
  registry) and rollback case (promote then contradict and quarantine/revision).
- **Stage G — Routing integration**: new concepts categorical atomic 2, switch 1;
  numerical linear 1, threshold_relu 1, linear_noisy 1 (ensures mixed symbolic/hybrid
  registry); `existing_tasks=4`, `queries_per_concept=4`; routing uses public behavioral
  examples and automatic descriptors, no manual map; existing baseline artifact hashes
  checked before/after; quarantined exclusion checked; integration cost recorded.
- **Stage H — Lifelong**: 13 opportunities in confirmation 1 and 12 in confirmation 2
  (combined 25), alternating categorical atomic/conjunction/switch and numerical
  linear/threshold_relu/interaction/saturation; retention re-evaluation; mixed
  downstream tasks; full-replay shared-network baseline.
- **Stage I — Baselines/architecture**: combined Stage C fixed/automatic arms, M4
  rediscovery without permanent acquisition (3 downstream tasks per selected baseline
  scenario), monolithic neural predictor, replay comparison, complete M5 cost and
  baseline matrix (including reported ablations).
- **Stage J — World-model integration**: categorical composition episode; pre-acquisition
  unknown transition; post-acquisition two-concept chain externally verified,
  counterfactual and bounded planning; explicit uncertainty/failure recognition;
  internal predictions never independent evidence.

## 4. Environment configuration and budgets

```
categorical:        max_experiments 240, initial_observations 24
numerical:          max_experiments 200, initial_observations 28
physics:            max_experiments 200, initial_observations 24
m5_compositional:   max_experiments 240, initial_observations 24
factory:            neural_steps 50, hybrid_steps 24, hidden_dim 16,
                    max_model_params 100000, max_candidates 5
validation:         queries 16, budget 20
compositional_search: max_search_cost 30000, time_budget_seconds 8.0
context_memory:     compatibility_threshold 0.72,
                    observation_compatibility_threshold 0.93
resource_budget:    max_hours 8.0, max_parameters_per_model 100000,
                    separately tracked from M2/M3/M4
```

Isolation requirements: M4 worker process boundary preserved; M5 compositional worker
process boundary required; agent modules forbidden hidden imports; evaluator separate.
Experiment/query/validation budgets are enforced and recorded. Stage cache fingerprints
include protocol hash, split, stage and smoke flag; resuming reuses valid cached stages.
Formal run must not exceed 8 GPU-hours; GPU-hours are tracked separately and reported in
`resource_usage.json`/`environment.json`. Smoke runs only exercises paths with minimal
compute and is not a research result.

## 5. Frozen thresholds

### Gate A — Reference/integrity/M4 audit
- M3 reference reproduction accuracy (min of individual/seq5/seq10/OOD5) `>= 0.90`
- M4 relation discovery functional = true
- checkpoint integrity unchanged = true
- isolation and leakage audit pass = true
- M4 integrity audit resolved or qualified (fresh replication all correct + historical
  evidence git-clean) = true
- historical M3/M4 protocol fingerprints preserved = true
- context memory persistent = true

### Gate B — Autonomous acquisition
- categorical complete acquisition `>= 0.85` (identifiable only)
- numerical complete acquisition `>= 0.80` (identifiable only)
- downstream reuse success `>= 0.85` (all identifiable cases)
- no human-supplied concept identity or representation decisions = true
- negative controls abstain/reject without concept creation (reported; unidentifiable
  correctness also enforced by Gate F)

### Gate C — Representation reliability
- automatic selection gap to best fixed representation on each scenario `<= 0.02`
- symbolic, neural and hybrid candidates constructed = true
- total resource cost and complexity reported = true
- no forced neural when unsupported / selected representation valid = true

### Gate D — Compositional discovery
- novel composition success `>= 0.75`
- reusable abstractions demonstrated = true
- held-out validation required (all successful compositions validated) = true
- search cost and out-of-language control results reported = true

### Gate E — Context-aware memory
- incompatible unfiltered negative transfer reduced by context filtering (filtered
  degradation < unfiltered degradation)
- incompatible filtered degradation vs scratch `<= 0.05`
- compatible savings > 0 (identical or related context)
- contradictory evidence preserved = true (persisted contradictions/rejected records)

### Gate F — Safe promotion
- false promotion rate `<= 0.05` (false promotions / acquisition universe)
- unnecessary creation rate `<= 0.05` (duplicate pair cases)
- correct abstention on unidentifiable controls = true (status `ABSTAINED`, 0 created)
- quarantine and rollback demonstrated = true

### Gate G — Routing integration
- new-concept routing success `>= 0.90`
- existing routing degradation `<= 0.02`
- existing checkpoints unchanged = true
- total integration cost reported = true

### Gate H — Lifelong acquisition
- opportunities `>= 25`
- acquisition success `>= 0.80`
- existing knowledge degradation `<= 0.02`
- mixed downstream task success `>= 0.85`
- registry growth and duplicate creation reported = true

### Gate I — Architectural contribution
- measurable advantage required (cumulative reuse cost vs M4 rediscovery or valid
  retention advantage) = true
- strong conventional alternatives compared (fixed arms, monolithic neural, replay, M4
  rediscovery, baseline matrix) = true
- symbolic-only matching/exceeding evidence reported = true

### Gate J — World model
- pre-acquisition unknown handling = true
- post-acquisition multi-step composition prediction correct = true
- composition predictions externally verified = true
- counterfactual correct, bounded planning success, unknown/uncertainty/failure handling
  explicit = true
- internal predictions never treated as independent evidence = true

## 6. Decision rule

- `PROCEED`: all Gates A–J satisfied under the frozen protocol (recommend separately
  reviewed M6; do not merge `main`, do not start M6 automatically).
- `REVISE`: meaningful progress but essential gates fail.
- `PIVOT`: core acquisition, compositional discovery and lifelong acquisition fail
  together, indicating a substantially different architecture is needed.
- `STOP`: no meaningful architectural advantage survives fair comparison.
- `BLOCKED`: isolation/leakage audit failed or essential confirmation data missing.

Smoke runs report `SMOKE_ONLY`, never a research decision. Failed/abstained/rejected
configurations and negative transfer observations are preserved in
`failed_experiments.json` and reports, not filtered out.

## 7. Reproduction commands

```powershell
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --smoke --output outputs/meshconcept/m5_smoke
.venv\Scripts\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m5 --protocol configs/meshconcept/m5_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --stage development --output outputs/meshconcept/m5_dev --protocol configs/meshconcept/m5_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --stage audit --output outputs/meshconcept/m5_audit --protocol configs/meshconcept/m5_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m5 --device cpu --demo --output outputs/meshconcept/m5_demo
```

Individual stages: `--stage stage_a|stage_b|stage_c|stage_d|stage_e|stage_f|stage_g|stage_h|stage_j`.
Resume: rerunning the same command reuses valid `StageCache` artifacts; `--force` ignores
cache and persistent resource state. `--max-hours` may not exceed 8.
