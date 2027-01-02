# MeshConcept M5.3 — Adaptive Acquisition and Computational Efficiency: Independent Validation

## Decision: PIVOT

The frozen M5.3 independent evaluation does **not** justify `PROCEED` to M6. Under the
pre-registered decision rule, the final post-freeze confirmation decision is **PIVOT**:

- **Gate E (architectural efficiency/competitive advantage) failed** in both development
  and confirmation. The accuracy-qualified conventional baseline
  `symbolic_first_fallback` matched adaptive MeshConcept's accuracy and had lower total
  cold acquisition cost (`9.919 s` vs `12.246 s` in confirmation; `10.728 s` vs
  `13.029 s` in development). Adaptive MeshConcept is not on the accuracy/cost Pareto
  frontier.
- **Gate J (external all-attempt verification) failed** in confirmation (`15/25 = 0.60`
  successful external executions, below the 0.70 threshold), with failures recorded in the
  denominator rather than filtered out.
- **Gate G (reuse benefit) and Gate H (statistical false-promotion bound) also failed in
  confirmation**, while **Gate C (autonomous acquisition) passed**: all 85 identifiable
  tasks were acquired, all 30 controls abstained, categorical accuracy was 0.992,
  numerical 0.936, downstream reuse 0.956, and threshold success 0.98 across four
  threshold families. Because Gate C passed, the STOP rule ("both C and G fail") was not
  triggered; the failed Gate E with a cheaper accuracy-qualified conventional baseline
  triggers PIVOT.

Gates **A, B, C, D, F, I and K** passed in both development and confirmation; **E failed**
in both; **H failed** in both; **G** passed development but failed confirmation; **J**
passed development (`19/25 = 0.76`) but failed confirmation. The standalone reviewer scorer
recomputed every gate and the PIVOT decision identically from raw evidence for both splits.

| Gate | Development (53–57) | Confirmation (fresh v3 seeds) | Meaning |
|---|---|---|---|
| A | PASS | PASS | Evaluator integrity: 63/63 negative mutations rejected, 44/44 requirements, zero record issues |
| B | PASS | PASS | Actual threshold learner workload runs under restricted token; all 7 protected categories denied |
| C | PASS | PASS | All 85 identifiable acquired, 30/30 controls abstained; cat 0.972/0.992, num 0.958/0.936, reuse 0.962/0.956, threshold 1.00/0.98 |
| D | PASS | PASS | Adaptive vs original eager paired cost reduction 76.2% / 79.5%, mean accuracy change +7.6pp / +11.6pp |
| E | **FAIL** | **FAIL** | `symbolic_first_fallback` accuracy-qualified; adaptive total cold cost 13.029 s / 12.246 s vs 10.728 s / 9.919 s (+21.5% / +23.5%); not Pareto-optimal |
| F | PASS | PASS | 125 opportunities, 5 seeds, 7 families; acquisition 0.991/0.991, retention 1.000/1.000, mixed 0.995/0.996, zero duplicates |
| G | PASS | **FAIL** | 8/8 ablations change behavior; 3/4 reuse ablations benefited dev, only 2/4 confirmation (memory 0.235, composition 0.075); neural gain 0.785/0.425; no-abstention promotes 10 controls |
| H | **FAIL** | **FAIL** | Dev 2/80 false promotions (2.5%, exact 95% upper 0.087); confirmation 2/80 (2.5%, exact upper 0.087 > 5%), although controls 30/30 abstain and quarantine works |
| I | PASS | PASS | Adaptive-own composition 1.000 both; 45 rows, 5 seeds, 5 families, depths 1/3/5/10/20, role permutation, disjoint keys |
| J | PASS | **FAIL** | Prediction 0.986/1.000; successful external plans 19/25 (0.76) / 15/25 (0.60), 6/9 internal-success-external-failure, 1 failed-no-plan in confirmation; four controls rejected |
| K | PASS | PASS | History M2.3/M4/M5 VERIFIED, M3 QUALIFIED; neural regression, retention and quarantine checks pass |

## Scope, freezes and preserved runs

- Branch: `research/meshconcept-m53-adaptive`, created from M5.2 commit
  `9e0e1a233baefe1e4518fd8b70cbc0441616e4f6`. No merge to `main`, no M6 work, no cloud or
  paid APIs.
- Final implementation commit: `aa93dd0dc5a00177fd31153a7585b40b5e7f100f`.
- Final v3 freeze: `docs/evidence/meshconcept-m53/freeze_manifest.json`, SHA-256
  `2c31aa4071f874685ccaf9d68af4f8640a8972e4007f1fb328d3c51b7f4ddb83` (206
  implementation/config/benchmark files verified unchanged).
- Fresh post-freeze confirmation seed manifest:
  `docs/evidence/meshconcept-m53/confirmation_seed_manifest.json`, SHA-256
  `74b59e93a8ac010781c53f4c0ecd9a5fad320d9a881b31d244d1165ed97ab502`, seeds
  `963996133, 884916416, 1087055637, 952935690, 720053892`; generated in a separate
  process after v3 freeze verification, excluding development seeds 53–57, prior M5.2
  seeds and all v1/v2 M5.3 confirmation seeds.
- Formal CUDA run (`--device cuda --max-hours 8 --stage all`) completed exit 0 with both
  development and untouched structural-holdout confirmation modules. The v3 run used
  ~1.213 wall/GPU-estimate hours; cumulative across the preserved v1, v2 and v3 formal
  runs is ~3.706 GPU-estimate hours and ~3.706 wall hours, within the 8 GPU-hour / 24
  wall-hour budgets.
- Evidence integrity: ledgers verified with 2417 entries per run and zero issues;
  integrity manifests verified 37,894 development files and 18,846 confirmation files with
  zero issues. Raw confirmation evidence has zero record-integrity issues and the
  standalone scorer agrees on all 11 gate statuses and the decision.
- Preserved post-confirmation reporting-defect runs (each required a new freeze and fresh
  seeds under the protocol):
  - **v1** (commit `7073d0c`, seeds `781007228, 748252041, 1042132616, 1035101434,
    1095030742`): top-level summary/report mixed the development gate table with the
    confirmation decision and kept the development decision-rule label; raw gates and
    scorer were correct. Preserved in
    `docs/evidence/meshconcept-m53/failed_runs/formal_v1_reporting_defect/`.
  - **v2** (commit `fbd6919`, seeds `969547017, 1132222694, 874419013, 1146559417,
    839851332`): the frozen confirmation report labelled its own gate scope as
    development/UNKNOWN because `decision_source` was omitted; gates and scorer were
    correct. Preserved in
    `docs/evidence/meshconcept-m53/failed_runs/formal_v2_reporting_label/`.
  - v3 is the final run under commit `aa93dd0`; both reports now correctly show
    `post-freeze confirmation` scope and the confirmation decision rule.

## Gate findings and interpretation

### A. Evaluator integrity and mutation coverage

The synthetic base fixture passes all 11 gates, and **63/63 negative mutations are
rejected**, covering **44/44 mandatory requirements** (duplicate/replayed records,
fabricated/NaN/negative resources, unit and timing errors, zero-value justifications,
information-access leakage, artifact/checkpoint hash misuse, isolation/canary breaks,
external all-attempt omissions/reclassified controls, quarantine/rollback failures,
self-reported PASS flags and historical overclaims). M5.2 failure weaknesses were
reproduced under the preserved original eager policy and retained as negative evidence.
Benchmark leakage audit passed.

### B. Executable restricted-context isolation

The actual threshold-discovery learner workload (`threshold_discovery.fit_threshold_model`,
not merely a probe) ran inside a Windows SAFER restricted token with ACL-protected
evaluator directories. It learned a threshold/piecewise model to 1.0 held-out accuracy
while all seven protected categories (hidden environment implementation, ground-truth
equation, confirmation manifest, evaluator-only file, expected answer, hidden scenario
label, other-architecture results) raised `PermissionError` inside the learner process.
The evaluator parent read and hash-verified every protected file; public files were
readable/writable; permitted and leaky canaries behaved correctly.

### C. Autonomous acquisition (passed)

Development and confirmation results are in the table above. Confirmation details:

- All 85 identifiable tasks had accepted artifacts; 30/30 negative controls abstained.
- Categorical accuracy 0.9917, numerical accuracy 0.9359, downstream reuse 0.9630.
- Threshold success 0.98 across four families with 5 seeds each
  (`threshold_categorical` 10/10, `threshold_continuous` 29/30 accepted by the threshold
  specialist, `threshold_multivariate` 5/5, `threshold_noisy` 5/5). One continuous
  threshold task was acquired by the general symbolic route with accepted artifact and
  1.0 accuracy; the threshold-specialist criterion still exceeded 0.90.
- Gap diagnosis on 50 controlled cases (10 categories × 5 seeds) achieved 1.0 diagnosis
  and action accuracy, with zero wrong consequences.

### D. Progressive acquisition efficiency (passed)

On 50 paired scenarios (5 seeds × 10 task kinds), adaptive acquisition reduced cumulative
cold cost from `59.802 s` to `12.245 s` (79.5%; dev 76.2%) versus original M5.2 eager, with
mean paired accuracy change `+0.1155` (95% paired bootstrap CI `[0.0329, 0.2075]`) and no
systematic accuracy loss (median change 0.0, some individual regressions preserved in raw
evidence). Information access and budgets were matched and record integrity passed.

### E. Competitive advantage against conventional baselines (failed)

The complete 10-architecture cold/warm matrix (50 paired scenarios per split) has matched
access/budget, valid resources/units/justifications and zero record issues. Confirmation
(dev in parentheses where useful):

| Architecture | Mean accuracy | Total cold cost (s) | Median cold (s) | Median warm reuse (s) | Storage (bytes) |
|---|---:|---:|---:|---:|---:|
| symbolic_cached | 0.4855 | 2.097 | 0.0181 | 0.0034 | 882 |
| symbolic_abstractions | 0.8625 | 4.404 | 0.0576 | 0.0030 | 2,494 |
| **symbolic_first_fallback** | **0.9347** | **9.919** | **0.0638** | **0.0033** | **2,496** |
| adaptive_m53_mesh | 0.9347 | 12.246 | 0.0766 | 0.0036 | 10,490 |
| shared_monolithic_conditioned | 0.7938 | 34.275 | 0.6756 | 0.0352 | 12,337 |
| monolithic_replay | 0.8019 | 36.767 | 0.6719 | 0.0347 | 11,581 |
| conventional_modular | 0.8375 | 40.242 | 0.8059 | 0.0423 | 12,754 |
| independent_neural_matched | 0.7171 | 42.206 | 0.8358 | 0.1002 | 20,528 |
| conventional_hybrid | 0.8192 | 58.194 | 1.3054 | 0.0341 | 11,594 |
| original_m52_mesh | 0.8192 | 59.802 | 1.3384 | 0.0337 | 22,066 |

`symbolic_first_fallback` is the only accuracy-qualified baseline (within the 2pp margin;
it indeed has exactly equal mean accuracy on all 50 paired scenarios) and is 23.5% cheaper
in cumulative cold cost than adaptive MeshConcept in confirmation (21.5% cheaper in
development). The Pareto frontier is `symbolic_abstractions`, `symbolic_cached`,
`symbolic_first_fallback`; adaptive MeshConcept is dominated. The adaptive controller's
warm reuse is very cheap (3.6 ms median) and its memory is comparable to baselines, but its
cold acquisition path still runs expensive symbolic/neural search on many tasks where a
simple symbolic-first cascade is sufficient. This is a genuine architectural result, not
a unit/accounting artifact.

### Controller comparisons A–E (development policy experiment)

| Controller | Mean accuracy | Total acquisition (s) | Accepted rate | Note |
|---|---:|---:|---:|---|
| A original eager | 0.787 | 54.961 | 0.800 | expensive baseline |
| B fixed symbolic-first | 0.801 | 10.420 | 0.818 | cheaper than adaptive on this suite |
| C budget-aware adaptive | 0.799 | 11.414 | 0.818 | 79.2% cheaper than A, but 9.5% above B |
| D learned stump | 0.801 | 18.800 | 0.818 | 3.337 s training overhead; **not justified** |
| E oracle diagnostic | 0.863 | 21.500 | 0.891 | diagnostic-only, uses hidden truth; excluded from deployable claim |

The learned controller selected `is_continuous` with threshold 0.5, but its training and
amortized cost made it worse than deterministic B/C; it is reported honestly as not
justified. The adaptive controller's cost reduction versus eager is robust, but it does
not beat the simpler fixed symbolic-first cascade.

### F. Continual learning, retention and scaling (passed)

Confirmation Gate F used 125 opportunities across 5 fresh seeds and 7 families
(related, related continuous/threshold, context, conflicting, novel, composition):
acquisition accuracy 0.9907, retention 1.000 (degradation 0.0), mixed accuracy 0.9956,
zero duplicates. Development scaling at sizes 10/25/50/100 (5 seeds) retained concepts at
~0.99–1.00 while adaptive acquisition cost stayed roughly flat per task (e.g. seed 53 total
0.69 s at size 10, 3.11 s at size 100) and reuse/adaptation counts increased. Prior
concepts survived new related, conflicting and unrelated tasks.

### G. Reuse benefit and ablations (failed in confirmation; passed dev)

All 8 real ablations changed decision behavior in confirmation (counts 5–45 per ablation):
`no_persistent_memory`, `no_concept_retrieval`, `no_related_adaptation`,
`no_compositional_reuse`, `no_symbolic_discovery`, `no_neural_fallback`,
`no_uncertainty_abstention`, `no_progressive_budget_allocation`. Full adaptive controls
promoted 0/10 controls while `no_uncertainty_abstention` promoted 10/10; neural fallback
accuracy gain was 0.425 (above the 0.20 threshold; dev 0.785). Reuse-related cost
reductions in confirmation:

| Reuse ablation | Related-task cost reduction | Accuracy change | Benefited (>=25%, <=2pp) |
|---|---:|---:|---|
| no_concept_retrieval | 31.1% | +0.06pp | yes |
| no_related_adaptation | 30.9% | +0.06pp | yes |
| no_persistent_memory | 23.5% | +0.06pp | **no** |
| no_compositional_reuse | 7.5% | 0.0pp | **no** |

Only 2 of 4 reuse ablations benefited at the pre-registered 25% cost threshold (dev had
3/4 with memory 45.6%); confirmation therefore fails Gate G. Reuse helps retrieval and
adaptation, not enough for composition/memory at the required margin on fresh holdout
seeds.

### H. Safe promotion, statistical bound and quarantine (failed)

Independent test truth measured **2 false promotions out of 80 promoted concepts** in
confirmation (2.5% point estimate), both on `B_periodic_holdout` where validation looked
strong (0.80/0.875) but independent test accuracy was only 0.35/0.55; dev had 2/80 as
well. The exact binomial 95% upper bound is **0.0874 > 0.05** in both runs, so the
pre-registered statistical support criterion fails even though the point estimate is 2.5%.
Appropriate abstention on controls was 30/30 (1.0) in both splits, and a real
external-contradiction quarantine/rollback log restored active registry state with a
controller QUARANTINE trace. The false promotions are real overconfident threshold-model
promotions under periodic holdout data, not evaluator artifacts.

### I. Composition (passed)

Adaptive MeshConcept was evaluated separately on 45 confirmation rows across 5 seeds,
5 families (unseen order FG/GF, role permutation, depth 1/3/5/10/20, composite after
unseen components) with disjoint train/test keys and accepted component artifacts. Its
own accuracy was **1.000** in both development and confirmation. Baselines reported
separately (never aggregated): `symbolic_cached` 0.835, `symbolic_first_fallback` 0.996,
`independent_neural_matched` 1.000, `original_m52_mesh` 1.000 in confirmation. The
adaptive and several baselines solve the composition suite; composition is not the
differentiating failure.

### J. External prediction and all-attempt planning (failed confirmation; passed dev)

Predictions are committed before external actions and external executions are verified
from hashed logs. Confirmation prediction accuracy was 1.000 across 7 fresh holdout
families and 5 seeds. All 25 eligible planning attempts are in the denominator:
**15/25 = 0.60 successful** external executions, **9 internal-success-external-failure**,
**1 failed-no-plan** (G_collision holdout seed 884916416), and 10 appropriate abstentions
(resource/unreachable tasks). The four pre-designated control types (`invalid_action`,
`wrong_prediction`, `unreachable_goal`, `unexpected_change`) were all rejected and were
not reclassified after outcome. Development was 19/25 (0.76) with 6
internal-success-external-failure and 0 failed-no-plan. The confirmation external failures
are concentrated on `G_accel_holdout` (4/5), `G_collision_holdout` (3 failed + 1
failed-no-plan + 1 success), `G_friction_holdout` (1), and `G_changing_holdout` (1).
Internal model success is therefore not external success, and the honest all-attempt
denominator fails the 0.70 threshold.

### K. Historical foundations and regression (passed)

Fresh-seed targeted reproductions in confirmation: M2.3 **VERIFIED** (0.9959), M3
**QUALIFIED** (0.75; source/contract audit only), M4 **VERIFIED** (1.0), M5 **VERIFIED**
(1.0); no historical errors. Neural contribution regression is supported on families B
(mean +0.5125, CI [0.385, 0.640]), C (+0.7083, CI [0.625, 0.792]) and threshold holdout
(+0.2143, CI [0.098, 0.338]), not on in-language A (-0.1375) or noisy D (0.0). Gate F
retention and quarantine/rollback regression checks pass.

## Thirteen final questions

1. **Did the corrected evaluator and mutation suite prove its own integrity?** Yes:
   Gate A passes with 63/63 negative mutations rejected across 44/44 mandatory
   requirements and zero record-integrity issues.
2. **Was the actual learner workload isolated from protected evaluator data?** Yes: Gate B
   passes with the real threshold-discovery learner running under the restricted token,
   held-out accuracy 1.0, all seven protected categories denied and canaries/hashes
   verified.
3. **Can MeshConcept acquire identifiable concepts autonomously and abstain on controls?**
   Yes in both splits: Gate C passes (confirmation all 85 identifiable acquired, 30/30
   controls abstained, categorical 0.992, numerical 0.936, downstream reuse 0.956,
   threshold specialist 0.98 across four families).
4. **Does progressive budget-aware acquisition reduce cost versus the original eager
   policy?** Yes: Gate D passes, with 76.2% / 79.5% paired cumulative acquisition cost
   reduction and no systematic accuracy degradation.
5. **Does adaptive MeshConcept beat matched conventional baselines on accuracy-constrained
   cost?** **No** — Gate E fails. `symbolic_first_fallback` matches accuracy exactly and is
   cheaper (9.919 s vs 12.246 s confirmation; 10.728 s vs 13.029 s development), and
   adaptive is not on the Pareto frontier.
6. **Which controller is justified among A–E?** A fixed symbolic-first cascade is cheapest
   on the policy suite; adaptive C cuts cost ~79% vs eager but costs ~9.5% more than fixed
   B; learned stump D is not justified once its training/amortized cost is included; oracle
   E is diagnostic-only and excluded from deployable evidence.
7. **Do memory, retrieval, adaptation and composition each deliver measurable reuse
   benefit?** **Not all at the pre-registered level** — Gate G failed in confirmation:
   retrieval (31.1%) and adaptation (30.9%) passed, persistent memory (23.5%) and
   composition (7.5%) did not reach 25% cost reduction; all eight ablations changed real
   behavior, neural fallback gain was 0.425, and no-abstention promoted 10 controls while
   full promoted 0.
8. **Does abstention/promotion satisfy the statistical false-promotion bound?** **No** —
   Gate H fails: 2/80 false promotions in confirmation (2.5% point estimate) with exact
   95% binomial upper bound 0.0874 > 0.05; controls abstained 30/30 and quarantine/rollback
   worked.
9. **Does continual learning retain prior concepts and scale?** Yes: Gate F passes with
   125 opportunities, retention 1.000, degradation 0.0, mixed accuracy 0.9956, zero
   duplicates; development sizes 10/25/50/100 retained ~0.99–1.00.
10. **Does MeshConcept-specific composition generalize to unseen orderings, roles and
    depths 1–20?** Yes: Gate I passes with adaptive-own accuracy 1.000 on 45 rows,
    5 seeds, 5 families, all required depths and role permutation with per-architecture
    results reported separately.
11. **Did external verification use all eligible attempts and reject pre-designated
    controls?** It used the honest denominator and rejected all four pre-designated
    controls, but **Gate J failed** in confirmation: 15/25 = 0.60 external plan success,
    9 internal-success-external-failure, 1 failed-no-plan, 10 appropriate abstentions;
    development was 19/25 = 0.76.
12. **Do historical foundations and neural/retention/quarantine regressions hold?** Yes:
    Gate K passes; M2.3/M4/M5 VERIFIED, M3 QUALIFIED; neural advantage holds on families
    B, C and threshold holdout (not A/D); retention and quarantine checks pass.
13. **What is the final pre-registered decision and is M6 justified?** **PIVOT** — not
    PROCEED. Adaptive acquisition itself works (C/D pass), but a simpler accuracy-qualified
    symbolic-first baseline is cheaper (E), reuse benefit is incomplete on fresh seeds (G),
    the false-promotion upper bound exceeds 5% (H), and external all-attempt plan success
    is below 70% (J). M6 is not justified; the architecture should be redirected toward
    cheaper acquisition/fallback and stronger identifiability/external verification
    before another independent confirmation.

## Reviewer package and limitations

The reviewer package (`docs/evidence/meshconcept-m53/`) contains v3 freeze/confirmation
manifests, preserved v1/v2 failed-defect runs and manifests, raw evidence gzip for dev
and confirmation, full resource matrices, decision traces, mutation matrix, actual
isolation workload artifact, gap diagnosis, neural method results, continual scaling,
all eight ablations, composition per-architecture summaries, all-attempt external records,
per-seed/family statistics, failed/negative summaries, formal/confirmation reports,
standalone scorer and the frozen protocol. The standalone scorer can recompute all gates
and the PIVOT decision from raw evidence without importing MeshConcept reporting code.

Limitations: benchmarks are synthetic finite families; M3 remains contract-audited
QUALIFIED; the threshold specialist still misses some threshold tasks (acquired via the
general symbolic route); the neural fallback helps family B/C but not in-language A/D;
external planning failures remain concentrated in environment dynamics (especially
collision/acceleration); and the two preserved formal runs show how reporting consistency
defects were handled by new freezes rather than post-hoc edits. These limitations support
PIVOT, not PROCEED.
