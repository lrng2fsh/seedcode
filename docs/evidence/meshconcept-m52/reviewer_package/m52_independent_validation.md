# MeshConcept M5.2 — Independent Architectural Validation and Scientific Confirmation

## Decision: REVISE

The frozen M5.2 independent evaluation supports several architectural components but does
**not** support a `PROCEED` to M6. Under the pre-registered decision rule, `REVISE` is
returned because:

- **Gate C (autonomous acquisition, downstream reuse, abstention)** failed.
- **Gate E (architectural efficiency)** failed materially: `mesh_full` was about 15.5×
  slower to acquire than `symbolic_cached`, while achieving substantially higher accuracy.

Gates A, B, D, F, G, H, I, J and K passed in both the formal development run (seeds 42–46)
and the untouched post-freeze confirmation run (5 fresh evaluator-generated seeds). The
decision is identical for the development evidence, the post-freeze confirmation evidence,
and the standalone reviewer scorer recomputation.

| Gate | Development (42–46) | Confirmation (fresh seeds) | Meaning |
|---|---|---|---|
| A | PASS | PASS | evaluator integrity, 66/66 mutations rejected, all 28 requirements covered, zero record issues |
| B | PASS | PASS | executable SAFER/ACL isolation denies all 7 protected categories; canaries pass |
| C | **FAIL** | **FAIL** | A_threshold missed on 2/5 dev and 3/5 confirmation seeds; dev unidentifiable control falsely acquired; reuse 0.90 / 0.887 |
| D | PASS | PASS | neural advantage on families B and C (paired bootstrap CI excludes zero); no advantage on A or D |
| E | **FAIL** | **FAIL** | mesh_full cold median 3.035s / 3.071s vs symbolic_cached 0.196s / 0.199s (~15.5× slower), accuracy 0.975 / 1.0 vs 0.292 |
| F | PASS | PASS | 125 opportunities, acquisition/retention/mixed 1.0/1.0/1.0, zero duplicates; scaling 10/25/50/100 |
| G | PASS | PASS | 270 rows, 5 families, disjoint unseen inputs, accuracy 0.926 |
| H | PASS | PASS | significant transfer benefits on ≥2 families, but mixed/negative arms preserved |
| I | PASS | PASS | external process predictions, 19/21 verified plan logs, all 5 negative control types rejected |
| J | PASS | PASS | 20/19 promoted with 0 false promotions; real-observation quarantine/rollback verified |
| K | PASS | PASS | M2.3/M4/M5 fresh-seed reproductions VERIFIED, M3 QUALIFIED (source/contract audit) |

## Scope and frozen evidence

- Implementation branch: `research/meshconcept-m52-validation`.
- Formal v2 freeze commit `bc43e049793ee2d74b15e3a8ea49fde846b52056`, freeze manifest
  `freeze_manifest_v2.json` SHA-256 `c95bc9f7…`, implementation hashes 180 files.
- Fresh post-freeze confirmation seed manifest `confirmation_seed_manifest_v2.json`
  SHA-256 `c2df5985…`; seeds `881296191, 941569442, 813713529, 1035605988, 806027438`,
  generated in a separate process after freeze verification; none overlap development
  seeds `42–46` or v1 confirmation seeds.
- Formal CUDA run: all stages A–J plus post-freeze confirmation completed, exit code 0.
  Wall elapsed ~1.36 h; CUDA-synchronised elapsed ~1.36 h (v1+v2 combined ~2.72 h, within
  the 8 GPU-hour / 24 wall-hour budgets; no cloud or paid APIs). Evidence ledgers verified
  (2254 dev and 2252 confirmation entries) and integrity manifests verified (21,986
  dev files; confirmation manifest too).
- Standalone reviewer scorer (`scripts/m52_independent_score.py`, no MeshConcept ordering
  or PASS flags imported) reproduces all 11 gate statuses and the `REVISE` decision exactly
  for both development and confirmation raw evidence.

### Formal v1 infrastructure failure (preserved)

The first freeze (`eb15d866…`, seeds `645d44b3…`) completed but was preserved as
`failed_runs/formal_v1/` (and `outputs/meshconcept/m52_formal_v1_failed/`). Its strict
evaluator failed closed (`BLOCKED`) because `mesh_no_memory` warm re-acquisition
overwrote the cold artifact directory, producing 21 dev / 19 confirmation artifact hash
mismatches. The defect was fixed in commit `bc43e04` by separating warm re-acquisition
artifacts; thresholds, benchmarks, learners and evaluator criteria were unchanged. V1
seeds were forbidden for v2 and the full run was repeated under v2 freeze.

## Gate findings and scientific interpretation

### A. Evaluator, defects and mutation testing

The strict evaluator derives every gate from unique validated records, recomputed
artifact/checkpoint hashes, committed raw predictions, execution logs and measured
resources. The old M5.1 defects (e.g. `None == None` checkpoint acceptance, self-reported
boolean gates, empty I/J acceptance) are reproduced as accepted by the old evaluator and
rejected by M5.2. The mutation harness has a valid synthetic base fixture passing all
gates and **66/66 negative mutations rejected across 28/28 mandatory requirements**,
including duplicate/replay, invalid/NaN/boolean/negative resources, units, timing,
zero-justifications, equal access/budget, derived accuracy, isolation canaries, external
planning logs and negative controls, quarantine and historical claims. M5.1 defect
reproduction records and Family C out-of-language grammar verification are archived.

### B. Genuine OS/filesystem isolation

On Windows, a SAFER restricted token (`runas /trustlevel:0x20000`, Administrators
deny-only) plus ACL-protected evaluator directories (inheritance removed; only
Administrators/SYSTEM retained) was probed with actual restricted child processes. All
seven protected categories were denied to the learner with `PermissionError`, the
evaluator parent read and hash-verified every file, the learner read/wrote public files,
the permitted-field canary passed and the leaky canary failed. This is executable
permission evidence, not merely process separation.

### C. Autonomous acquisition (failed)

Identifiable tasks were acquired with public data only, downstream reuse was routed to the
registered concept, and negative controls were tested. However:

- `A_threshold` (identifiable continuous threshold task) was **not acquired** on dev seeds
  44 and 46 (2/5) and confirmation seeds 881296191, 941569442, 1035605988 (3/5).
- On dev seed 45, the unidentifiable negative control `D_unidentifiable` was **falsely
  acquired by a neural candidate**; confirmation controls abstained 20/20.
- Numerical acquisition accuracy was 0.87 dev / 0.838 confirmation; downstream reuse was
  0.90 / 0.887 (below 0.85 threshold combined with the all-identifiable-acquired
  requirement).

Gate C therefore fails. This is a real limitation in threshold acquisition and
abstention reliability, not an evaluator artifact.

### D. Neural contribution (supported on B and C only)

Matched 11-baseline comparisons (280 steps, hidden 40, shared public view) show:

- **Family A** (in-language): symbolic_cached = 1.0; neural arms no advantage (diff ≤ 0).
- **Family B** (nonlinear continuous): independent_neural +0.8125 dev / +0.825 confirmation
  and hybrid_symbolic_neural +0.7125 / +0.7225 vs symbolic_cached 0.15–0.275, paired
  bootstrap 95% CIs well above zero.
- **Family C** (out-of-language, empirically verified outside M4 grammar):
  independent_neural +0.245 / +0.229 and hybrid +0.260 / +0.270, CIs above zero.
- **Family D** noisy linear: no advantage (both 1.0).

Gate D passes on 2 families; symbolic remains superior/equal where in-language, and the
neural advantage is concentrated on nonlinear/out-of-language families.

### E. Architectural efficiency (failed)

The complete 11-baseline cold/warm matrix has valid resources/units/justifications,
matched information access and budget ids, and zero record issues. Median cold acquisition
times (dev / confirmation):

| Architecture | Cold median (s) | Warm reuse median (s) | Accuracy median |
|---|---:|---:|---:|
| symbolic_cached | 0.196 / 0.199 | 0.010 / 0.011 | 0.292 / 0.292 |
| symbolic_abstractions | 0.201 / 0.202 | 0.010 / 0.011 | 0.292 / 0.292 |
| monolithic_neural | 0.977 / 0.986 | 0.050 / 0.051 | 0.975 / 0.938 |
| monolithic_replay | 0.981 / 0.990 | 0.052 / 0.051 | 0.975 / 0.938 |
| modular_neural | 1.944 / 1.958 | 0.066 / 0.065 | 0.938 / 0.975 |
| independent_neural | 2.931 / 2.963 | 0.136 / 0.138 | 1.000 / 1.000 |
| hybrid_symbolic_neural | 3.101 / 3.121 | 0.056 / 0.055 | 0.958 / 0.975 |
| mesh_full | 3.035 / 3.071 | 0.049 / 0.049 | 0.975 / 1.000 |
| mesh_no_memory | 3.051 / 3.079 | 5.140 / 5.154 | 0.975 / 1.000 |
| mesh_no_transfer | 3.053 / 3.078 | 0.049 / 0.050 | 0.975 / 1.000 |
| mesh_no_composition | 3.045 / 3.036 | 0.048 / 0.050 | 0.975 / 1.000 |

`mesh_full` is far more accurate than symbolic but ~15.5× more expensive to acquire. The
pre-registered efficiency target (25% lower cold cost than the best competitor with ≤2pp
accuracy loss) is decisively not met. Warm reuse is cheap (~0.049s) and memory ablation
`mesh_no_memory` correctly re-acquires at ~5.14s, but cold acquisition cost remains the
architectural weakness.

### F. Continual learning (supported)

Gate F used 25-opportunity sequences per seed (125 rows across related, shifted,
unrelated, conflicting and superseding families): acquisition 1.0, retention 1.0,
degradation 0.0, mixed accuracy 1.0, zero duplicates. Scaling sizes 10/25/50/100 across
all seeds also retained prior concepts at 1.0 with replay/modular comparisons recorded.

### G. Composition and reusable abstractions (supported with limits)

270 rows across 5 families (unseen orders, role permutation, depths 1/3/5/10/20) with
disjoint train/test keys reached 0.926 accuracy. Most symbolic/hybrid/mesh architectures
composed at 1.0, including depth 20. The distilled composite neural network matched
orders/role swaps but failed depth scaling (mean depth accuracy ~0.2), showing that
adaptive/hybrid composition is useful while pure distillation is limited.

### H. Knowledge transfer (supported overall, mixed arms)

Eight arms on categorical, continuous and periodic families with strict normalization/
reparameterization compatibility and preserved source checkpoint hashes. Paired benefits
appeared on ≥2 families (e.g. symbolic_reuse on continuous +0.535 dev / +0.70 confirmation
and large example savings; partial_layer and related_init improvements), satisfying Gate
H. Negative evidence is preserved: categorical related/frozen/partial/distillation arms
did not save examples and distillation reduced accuracy; symbolic reuse reduced periodic
accuracy despite large example savings. `unrelated_init` was consistently non-beneficial.

### I. External prediction and planning (supported with real failures detected)

Learner and environment run in separate processes; the transition model is a learned MLP
whose weights are saved/hashed in the artifact, trained only on public rollouts.
Predictions were committed before external actions (dev accuracy 1.0, confirmation
0.993). Planning used the learned model, committed a plan hash, executed in a fresh
environment process and verified terminal goal state in hashed logs: 19 dev / 21
confirmation plan logs verified. All five required negative control types were rejected,
including **internal predicted success with external failure** (G_collision on 5 dev seeds
and 4 confirmation seeds, plus G_move dev seed 46). These failures are recorded as genuine
evidence that internal model success is not external success; successful plans alone were
counted in verified plan rows.

### J. Safe promotion, quarantine and rollback (supported)

Promotion decisions used only public train/validation data; independent test truth
measured false promotions: 20/20 dev and 19/19 confirmation promoted concepts were correct —
0 false promotions. False-promotion Wilson 95% intervals were [0, 0.161] dev and
[0, 0.168] confirmation (exact binomial [0, 0.168] / [0, 0.176]) over 20/19 promoted
concepts. One confirmation false rejection is preserved. A real external contradiction
quarantined an ACTIVE concept and restored active registry state with a hashed log;
duplicate prevention was verified.

### K. Historical foundations

Fresh-seed targeted reproductions (confirmation seeds in the 700M+ range) derived by the
strict evaluator:

- M2.3 held-out local-role concept generalization: **VERIFIED** (1.0 dev & confirmation).
- M3 role binding/knowledge-gap/planner contract: **QUALIFIED** (0.75; source/contract
  audit only, not full routing/planning reproduction).
- M4 finite-language discovery on fresh external interventions: **VERIFIED** (1.0 both).
- M5 autonomous acquisition/reuse targeted reproduction: **VERIFIED** (1.0 both).

Historical limitations and M3 partial status remain visible; no blanket invalidation of
earlier milestones is claimed.

## Reviewer package and limitations

The reviewer package (`docs/evidence/meshconcept-m52/`) contains the frozen manifests,
mutation matrix, isolation logs/probe artifact, raw evidence (gzip-compressed full raw JSON
for dev and confirmation), full resource matrix gzip, per-seed/family statistics,
historical reproduction, failed/negative results, formal reports, v1 failed run, and the
standalone scorer. It can recompute all gate statuses from raw evidence and protocol
without importing MeshConcept reporting code.

Limitations: benchmarks are synthetic finite families; M3 is only contract-audited;
acquisition failures are concentrated in threshold tasks and one false-positive control;
neural transfer benefits are mixed; cold acquisition cost is dominated by neural search;
and external planning failures on collision tasks show the learned model does not solve
all hidden environmental dynamics. These limitations are reasons for `REVISE`, not
grounds to proceed to M6 without targeted fixes and another independent confirmation.
