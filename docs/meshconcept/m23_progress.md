# MeshConcept M2.3 — Progress Report and Final Decision

## 1. Executive summary

- **Branch:** `research/meshconcept`; M2.1 (`db227a7`) and M2.2 (`aca6607`) implementations,
  protocols and evidence are preserved unchanged. No work was merged into `main`.
- **Frozen protocol:** `configs/meshconcept/m23_protocol_v1.json`, SHA-256
  `44cb492cc08dbd7f58c02e34e0e6dc1877e37b3128c7be62f48e39dad3312a2a`, frozen and committed
  at `b645b33` before any audit/confirmation run. Development dataset seed `20290101`
  (model seed 42 only); audit seed `20290111` (2 model seeds, integrity only, not gate-scored);
  final confirmation seeds `20290121`, `20290131` × 5 paired model seeds `42..46` (10 paired
  runs per condition).
- **Implementation commits:** protocol/code freeze `b645b33`; reporting/artifact assembly
  fixes `f14182f` and `1fab6f8` (no protocol, threshold, dataset or training-selection changes
  after freeze). Final `environment.json` records `1fab6f8`; formal confirmation training and
  evaluation ran under the frozen protocol after `b645b33`.
- **Recorded M2.3 compute:** **2,277.0 s = 0.6325 GPU-hours** of the 6.25 h M2.3 cap (M2.2
  recorded 1.748 GPU-hours, so cumulative program compute is **2.381 GPU-hours ≤ 8.0**);
  427,980 training steps; 335,718,400 training examples; estimated FLOPs proxy 11.56 TFLOPs;
  peak CUDA allocated 28.89 MB; NVIDIA GTX 1060 6GB. Stage breakdown includes development
  screening, 2 audit runs, 10 final runs (architecture, transfer, retention) and scaling
  (see `resource_usage.json`). CPU smoke mode (`outputs/meshconcept/m23_smoke`, ~39.5 s wall)
  is separate from the GPU budget. Early development invocations that failed before entering
  a tracked training stage (budget-validation error and a pre-training TypeError) consumed no
  GPU training compute; no confirmation attempt was aborted.
- **Final decision: `PROCEED`** — all six pre-registered gates are satisfied by primary
  candidate H under matched-budget comparison. This recommends a **separately reviewed M3
  learned-routing experiment only**; M3 is not started. Caveats in §11–§12 (declared-role
  metadata, coverage vs extrapolation, synthetic world, baseline limitations) qualify the
  scope of this conclusion.

| Gate | Result | Reason |
|---|---|---|
| A — Reproduction and diagnosis | **PASS** | Original mesh reproduces M2.2 failure (ID 1.0, OOD initial-state 0.415, seq10 0.882); modular OOD 0.916; all seven diagnostic controls present |
| B — Generalization | **PASS** | H: held-out mean 1.000, OOD initial-state 1.000, seq5/10/15/20 1.000; beats strongest conventional modular C (held-out 0.977, OOD 0.916) |
| C — Continual learning | **PASS** | H new accuracy 1.000, old degradation 0.000, mixed sequence 1.000, old checkpoints unchanged, cumulative FLOPs 0.891× best replay |
| D — Knowledge transfer | **PASS** | Related init reduces censored examples 41.9% vs scratch and 44.4% vs unrelated; 10/10 paired runs positive; old checkpoints unchanged |
| E — Efficiency | **PASS** | H vs strongest modular C at equivalent/better accuracy: 3.73× lower estimated FLOPs, 4.06× faster measured wall-clock; 10/10 paired runs and both datasets |
| F — Preservation | **PASS** | H remains independent per-concept mesh; 100 concepts individual/composition 1.000; active params constant 1,476; latency ratio 1.168×; oracle routing documented |

## 2. Stage A — Failure reproduction and root-cause diagnosis

Development diagnosis (`stage_a_root_cause_dev.json`) and final confirmation diagnostics
(`diagnostic_results.json`, 10 final runs) reproduce M2.2 failures before/independent of
interventions:

- **Original-style mesh A** (flat 32-d one-hot, hidden 24, standard ID train): individual ID
  1.000, individual OOD 0.694 ± 0.025, individual boundary 0.98, individual structural 1.0;
  sequence held-out mean 0.9225 ± 0.0250, seq5 0.958, seq10 0.882, seq15 0.870, seq20 0.821,
  OOD initial-state 0.415 ± 0.026, boundary initial 0.744, extrapolation initial 0.183,
  role substitution 1.000.
- **Conventional modular C** (flat, matched params): individual OOD 0.978, held-out mean
  0.977, OOD initial-state 0.916, extrapolation initial 0.838; **monolithic B**: individual
  OOD 0.867, held-out 0.914, OOD initial 0.630.
- **Measured contributors:** boundary-to-OOD accuracy drop 28.05 pp (std 1.75); OOD individual
  degradation 30.59 pp vs modular 2.23 pp; standard training contains only boundary-count
  levels k=0,1 while multi-step learned rollouts drift to boundary states outside that support
  (26.9% of learned final-step states outside standard training k-levels; mean boundary count
  1.06); intermediate-state target accuracy learned-state 0.9771 vs oracle-state 0.9794
  (drop 0.23 pp); confidence calibration ECE ID 0.0046 vs OOD 0.2203 (overconfidence on OOD);
  per-concept errors vary by concept/source-target role.
- **Diagnostic controls present in all 10 final runs:** fully learned composition, perfect
  intermediate inputs (oracle intermediate states; diagnostic only), one learned concept with
  oracle rest, one oracle transition with learned rest (mean gain over fully learned measured),
  controlled state perturbations (accuracy curve by number of variables forced to class 3),
  intermediate-state evaluation, identical training coverage for mesh vs modular. Oracle
  execution is never counted as a learned capability.
- **Mechanistic interpretation:** M2.3 supports a compound cause rather than a single one:
  (i) insufficient state-space coverage of boundary/high-boundary states encountered during
  composition, leading to local OOD errors and error propagation; (ii) independent small
  models see only concept-local examples and miss invariant/relative structure unless given a
  role-based view; (iii) a shared trunk generalizes better on the same standard data because
  it is trained jointly across concepts (represented by modular C; shared hybrid G was
  weaker than C/H at matched or higher cost). The interventions in Stage B directly address
  (i) and (ii); no task answers or rules are encoded.

## 3. Development screening and interventions (dev dataset only)

Development used seed `20290101`, model seed 42; root-cause report was written before
intervention selection. All variants used matched 143,360 examples/concept (1,433,600 total).

- **B1 coverage:** standard baseline held-out 0.919/OOD init 0.403; `B1_boundary_mixture`
  (50% ID + 50% boundary k=2) held-out 1.000/OOD init 1.000/individual OOD 1.000;
  `B1_stratified` (k=0,1,2 balanced) also 1.000/1.000; `B1_curriculum` held-out 1.000 but
  OOD init 0.817 and extrapolation 0.353. Selected: boundary mixture (`D`).
- **B2 abstraction:** `B2_canonical_all` held-out 0.956/OOD init 0.407/individual OOD 0.727;
  `B2_local_relative` 0.950/0.640/0.882; `B2_local_role` (target+source one-hot, 8 input dims,
  hidden 32) 0.970/0.833/0.949. Selected: local role (`E`); role view given to C_role baseline.
- **B3 compositional training:** exact-rule rollout (`B3_rollout_exact`) held-out 1.000/OOD
  init 0.993/individual OOD 0.997; length-10 rollout 1.000/0.993/0.997; error augmentation
  1.000/1.000/1.000; scheduled exposure 1.000/0.867/0.944; self-rollout 1.000/0.990/0.996;
  local corrective 1.000/0.967/0.988. Selected confirmation-feasible: exact-rule rollout (`F`)
  by pre-registered margin/cost tie-break (error augmentation is reported as an equally
  performing dev ablation; the selected rollout variant is simpler and cheaper).
- **B4 shared representation hybrid G:** frozen shared encoder (16 hidden) trained jointly
  then independent heads (24 hidden) on frozen features: dev held-out 0.905/OOD init 0.773;
  17.89e9 FLOPs / 18.8 s vs ~12.8e9 / 3.5 s for independent mesh variants. Retained as arm G
  comparison but not selected for H; in confirmation G reached held-out 0.9545/OOD init
  0.8787 with 17.89e9 FLOPs/18.85 s (worse than H and C at higher cost). No full three-batch
  retention run was needed to establish G's frozen-encoder design; unit tests verify encoder
  and old-head preservation under frozen transfer, and the frozen encoder design requires new
  heads only (encoder parameters are accounted). This is reported as a comparison arm, not the
  selected candidate.
- **H combination:** `H1` coverage+composition, `H2` coverage+representation, `H3` all three
  all reached dev held-out/OOD/seq 1.000; `H3_all_three` selected by lowest total seconds
  (3.54 s) and gives arm H = `local_role` + `boundary_mixture` + exact-rule rollout.

## 4. Stage C/D — Architecture comparison and generalization (confirmation)

10 paired confirmation runs; values mean ± sample std; seq20 exploratory. Symbolic reference
is exact (1.000) and not learned.

| Arm | Held-out mean | OOD initial | seq1 | seq5 | seq10 | seq15 | seq20 | Ind. OOD | Role subst. | Est. FLOPs (all costs) | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A original mesh | 0.9225 ± 0.0250 | 0.4150 ± 0.0261 | 1.000 | 0.958 | 0.882 | 0.870 | 0.821 | 0.6941 | 1.000 | 12.83e9 | 3.93 |
| D coverage | 1.0000 ± 0 | 0.9907 ± 0.0130 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.9981 | 1.000 | 12.83e9 | 3.91 |
| E abstraction | 0.9844 ± 0.0043 | 0.8887 ± 0.0160 | 1.000 | 0.993 | 0.968 | 0.978 | 0.964 | 0.9667 | 1.000 | 12.70e9 | 3.88 |
| F composition | 1.0000 ± 0 | 0.9810 ± 0.0074 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.9949 | 1.000 | 12.83e9 | 3.77 |
| **H combination** | **1.0000** | **1.0000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.0000** | **1.000** | **12.70e9** | **3.81** |
| B monolithic | 0.9139 ± 0.0219 | 0.6303 ± 0.0528 | 0.999 | 0.944 | 0.880 | 0.851 | 0.813 | 0.8669 | n/a | 126.59e9 | 18.99 |
| C modular | 0.9770 ± 0.0148 | 0.9160 ± 0.0570 | 1.000 | 0.989 | 0.967 | 0.962 | 0.947 | 0.9777 | n/a | 47.33e9 | 15.45 |
| C_role role-aware modular | 0.9730 ± 0.0257 | 0.8400 ± 0.1490 | 1.000 | 0.985 | 0.957 | 0.961 | 0.930 | 0.9419 | n/a | 26.82e9 | 24.40 |
| G shared hybrid | 0.9545 ± 0.0169 | 0.8787 ± 0.0561 | 0.998 | 0.978 | 0.934 | 0.921 | 0.904 | 0.9620 | n/a | 17.89e9 | 18.85 |

Other generalization regimes (H): boundary initial-state 1.000, structural 1.000,
extrapolation initial-state 1.000, individual extrapolation 1.000; D extrapolation
initial-state 0.936, C 0.838, A 0.183. **Gate B checks all pass**: H OOD init 1.000 >=0.80,
held-out 1.000 >=0.90, seq5 1.000 >=0.95, seq10/15 1.000 >=0.90; strongest conventional
modular by held-out accuracy is C (0.977; C_role 0.973); H exceeds C by 2.3 pp held-out and
8.4 pp OOD (no material regression). Ablations show coverage D alone reaches 0.991 OOD init
and composition F reaches 0.981 OOD init; role representation E alone improves held-out to
0.984 but OOD init .889; H combining all three reaches 1.000 and is the primary candidate.
A selected arm is not superior merely because it beats M2.2; it must beat the strongest
conventional baseline and thresholds, which H does in this world.

**Interpretation of extrapolation vs coverage (important):** H's actual training pool
(6,000 states: 3,000 boundary-mixture + 3,000 training-only exact-rule rollout states) has
boundary-count levels `{0,1,2,3}`; it excludes all evaluation states (exact overlap 0.0 on
every evaluation pool) but covers 71.5% of OOD-test states' boundary-count levels (k=3
covered; k>=4 not) and 0% of extrapolation-pool boundary levels (>=5), yet H achieves 1.000
on both OOD and extrapolation. This is possible because H's declared-role representation only
uses target/source role variables, so variables outside the concept's causal roles cannot
affect its prediction; the improvement is **invariant role-relative generalization plus
coverage of boundary/training-sequence states**, not arbitrary high-dimensional extrapolation
or memorization of test states. `training_support_diagnostics.json` records exact support
metrics per confirmation run. The role-aware modular baseline C_role receives the same
representation (and no rules/answers) and still scores below H; role metadata is a
manually designed invariance that must be counted as such.

## 5. Stage E — Continual learning and retention (Gate C: PASS)

Three sequential 10-concept batches (base → related → unrelated), 10 paired runs; dense
baselines have matched 30-concept capacity (requested 44,280 params, cap 100,000; no M2.2 cap
confound) and replay updates both new and replayed concept weights.

| Arm | Old before | Old after s3 | Stage3 new | Old degradation | Mixed s3 final-state | Cumulative FLOPs | Cumulative s | Old checkpoints unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H frozen mesh | 1.000 | 1.000 | **1.000** | **0.000** | **1.000** | 38.09e9 | 11.61 | **yes** |
| Monolithic sequential | 0.996 | 0.566 | 0.995 | 0.430 | 0.257 | 204.52e9 | 10.67 | no |
| Monolithic replay | 0.996 | 0.999 | 0.997 | 0.000 | 0.910 | 381.77e9 | 13.11 | no |
| Modular sequential | 0.999 | 0.503 | 0.995 | 0.496 | 0.252 | 22.62e9 | 5.81 | no |
| Modular replay | 0.999 | 0.997 | 0.996 | 0.0025 | 0.938 | 42.72e9 | 7.03 | no |

Gate C checks: new 1.000 >=0.95; old degradation 0.000 <=0.02; mixed 1.000 >=0.90; old
checkpoint hashes unchanged; cumulative FLOPs ratio 0.891 ≤1.25 vs best replay baseline
(modular replay; monolithic replay is much larger). H preserves independent weights and avoids
retraining unrelated concepts; shared-representation arm G is not the selected candidate and
its frozen encoder design is separately unit-tested for exact preservation.

## 6. Stage E — Knowledge transfer (Gate D: PASS)

Primary H base models transferred to 10 related concepts (threshold 2), 80-step budget,
training-only H pool; 10 paired runs:

- From scratch: censored examples 23,859 ± 1,432; mastered 100%; test accuracy 1.000.
- Related weight init: censored examples **13,824 ± 965**; mastered 100%; test accuracy 1.000.
- Unrelated weight init: censored examples 24,986 ± 2,156; mastered 89% ± 3%; test accuracy
  0.9886 ± 0.0052.
- Mean reductions: **41.9%** fewer examples/FLOPs vs scratch; **44.4%** vs unrelated; 10/10
  paired runs positive; old checkpoints bitwise unchanged, old degradation 0.0.
- Conventional transfer baselines (reported, not gate-scored): conventional modular transfer
  (frozen pretrained trunk + old heads, related-family head init, trainable new heads only at
  matched total examples 819,200) did not reach mastery within budget (0% mastered, final test
  0.791, old degradation 0.0; preserved in `failed_experiments.json` as censored); conventional
  monolithic transfer (expanded base model, all weights fine-tuned without replay) mastered
  100% with 207,872 ± 19,932 censored examples, final test 0.991, but old knowledge degraded
  15.7 ± 2.7 pp. Thus mesh related initialization is strong vs random/unrelated controls and
  avoids monolithic forgetting, while the conventional modular head-only baseline was weak under
  the frozen budget (reported limitation; not a claim of universal superiority over all
  conventional transfer methods).

## 7. Stage F — Computational efficiency (Gate E: PASS)

At equivalent/better compositional accuracy (H held-out 1.000 vs strongest modular C 0.977;
within 0.01 requirement and actually higher), matched total params (H 14,760; C 14,772;
B 14,717; C_role 14,764; all within 0.4%), and matched total examples (1,433,600; H includes
rollout generation prep 0.035 s and proxy FLOPs):

- **Estimated training FLOPs (all costs):** H 12.696e9 vs C 47.326e9 → **3.73×** reduction
  (threshold >=2.0); monolithic B 126.59e9 → 9.97×.
- **Measured wall-clock:** H 3.81 s total (3.42–4.19 95% CI) vs C 15.45 s (14.0–16.9) →
  **4.06×** positive efficiency; both datasets pass; 10/10 paired success.
- **Dense compute-to-mastery observations (separate from matched-example gate):** C mastered
  at 400 steps (6.76e9 estimated FLOPs), C_role at 200 steps (1.92e9), B at 1,000–1,200 steps
  (49.73e9); mesh H per-concept mastery histories were recorded during training but were not
  persisted in the final arm records, so a complete mesh compute-to-mastery aggregate is a
  documented artifact limitation (see §11); transfer/retention costs and dense histories are
  preserved. This is reported as a secondary condition and does not alter the frozen Gate E
  matched-example result, but the compute-to-mastery comparison is not evidence that H is
  cheaper to reach mastery than all modular baselines.

## 8. Stage F — Scaling revalidation and preservation (Gate F: PASS)

Primary H, 10 paired scaling runs per count (2 seeds × 1 dataset for scaling per protocol),
fixed 5-transition sequence over concepts 0–4, bounded oracle routing (no learned router):

| Concepts | Individual acc | Composition acc | Active params/step | Latency ms/seq5 | Total params | Train s | Storage bytes | Load all ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.0000 | 1.0000 | 1,476 | 0.1165 | 14,760 | 3.5 | 92,394 | 25.3 |
| 25 | 1.0000 | 1.0000 | 1,476 | 0.0983 | 36,900 | 9.0 | 230,999 | 62.2 |
| 50 | 1.0000 | 1.0000 | 1,476 | 0.0925 | 73,800 | 17.8 | 462,010 | 127.3 |
| 100 | 1.0000 | 1.0000 | 1,476 | 0.1361 | 147,600 | 40.2 | 924,024 | 262.2 |

Active params ratio 100/10 = **1.000**; latency ratio **1.168** (<=1.50); 100-concept
individual/composition accuracy 1.000; H remains an independently addressable per-concept
mesh with old checkpoints unchanged on concept addition. Oracle dict lookup vs linear scan
overhead recorded (linear scan grows with N); no learned routing (M3 deferred). Role metadata
(declared target/source variables) is the only per-concept routing/dependency input; no shared
encoder is used by H.

## 9. Uncertainty / competence evaluation (B5, supplementary)

`uncertainty_results.json` (post-confirmation, saved H scaling checkpoints on dataset
20290121, no retraining, not gate-scored): ID test accuracy 1.000, mean confidence 0.998,
ECE 0.0016; OOD test accuracy 1.000, ECE 0.0018; selective prediction at coverage 0.5/0.8/1.0
all accuracy 1.000/risk 0.0 (no abstention needed on these correct predictions; abstention is
not used for gate accuracy). OOD detection from confidence/entropy is near chance
(AUROC 0.497/0.495) because the model is confidently correct on the role-relevant
distribution; input-distance to training reference detects OOD better (AUROC 0.893). A
lightweight logistic error estimator fit only on validation features (validation error rate 0)
did not provide useful OOD detection (AUROC 0.012, effectively anti-correlated/degenerate);
reported honestly as a limitation of validation-only error fitting when validation errors are
absent. No learned routing or symbolic fallback was added.

## 10. Failed runs, integrity and resource accounting

- `failed_experiments.json` preserves 20 entries: 10 `unrelated_weight_init` transfer runs
  not fully mastered, and 10 conventional modular transfer baseline runs that did not reach
  mastery within the frozen budget. There were no failed gate checks (all gates passed).
- Development/audit/final/role-aware/control runs are all retained; no unsuccessful run was
  silently discarded. `failed_experiments.json` and `resource_usage.json` disclose the artifact
  assembly/reporting fixes (`f14182f`, `1fab6f8`) made after confirmation; those changes did
  not change protocol, thresholds, training data, model hyperparameters or gate decisions.
- Stage A oracle controls are diagnostic only and excluded from learned capability claims.
  Cross-dataset/seed paired CIs are in `statistical_analysis.json`; 10 paired runs are
  descriptive, not high-powered significance.
- Compute: 2,277.0 s M2.3 (0.633 GPU-hours) + M2.2 1.748 = 2.381 GPU-hours <= 8; persistent
  ResourceTracker per-step checks and 100,000 per-model cap enforced; aborted/failed attempts
  before tracked training consumed no GPU budget.

## 11. Limitations and scope of the PROCEED decision

- **Declared-role metadata:** local-role/canonical/relative representations use only declared
  target/source variable roles, not transition rules/thresholds/answers. This is a manually
  designed invariance; role-aware baselines (C_role) receive the same view. It is a legitimate
  abstraction experiment but not evidence that arbitrary task structure can be discovered
  without metadata.
- **Coverage vs extrapolation:** H's training pool includes boundary k=2 and training-only
  rollouts whose states reach k=3; confirmation OOD/extrapolation pools have exact overlap 0
  with training, but boundary-count-level coverage is 71.5% for OOD and 0% for >=5-boundary
  extrapolation; role-relative representation makes irrelevant-variable shifts harmless on
  role-relevant values. Report as invariant/coverage generalization, not general extrapolation.
  Support diagnostics are in `training_support_diagnostics.json`; architecture artifacts
  computed support diagnostics against standard base train for convenience, so use the
  dedicated file for actual H training-pool support.
- **Synthetic world:** small manually named categorical simulator; no claim of language,
  open-ended learning, general intelligence, published NCM, agents or RSI. Energy unmeasured;
  estimated FLOPs are proxy counts; wall-clock is GTX-1060-specific.
- **Development screening:** one dev dataset/seed for selection; confirmation uses 2 datasets
  ×5 seeds; audit seed is a separate integrity check, not gate scoring.
- **Intervention coverage gaps:** B2 covered canonical/local-relative/local-role variants
  (factorized/learned invariant embeddings overlap the shared hybrid G, which was weaker and
  more expensive); B3 covered exact/length-10/self rollouts, error augmentation, scheduled
  exposure and local corrective training, but a separate multi-step consistency objective and
  B5 selective-abstention policy were not included as confirmation gate arms (B5 reported
  supplementarily); B4 G was not subjected to a full 3-batch retention run because its frozen
  encoder construction and unit-tested preservation were used; H remains the selected
  independent candidate.
- **Baseline limitations:** conventional modular head-only transfer failed mastery under the
  frozen transfer budget; conventional monolithic transfer mastered but forgot old concepts;
  dense retention baselines were matched-capacity and replay-update both new and replayed
  concepts. Mesh compute-to-mastery aggregate for base arms was not persisted (see §7).
  These limits do not reverse pre-registered gates but bound generality of claims.
- **M3 not started:** PROCEED recommends only a separately reviewed M3 learned-routing
  experiment; no learned router, autonomous discovery, curiosity agent or recursive
  self-improvement was implemented. Nothing merged to `main`.

## 12. Deliverables, tests and reproduction

- Code: `seedcode/meshconcept/m23/{world,models,diagnostics,experiments,development,
  confirmation,scaling,protocol,report,research}.py`, CLI `seedcode mesh research-m23`.
- Docs/config: `docs/meshconcept/m23_spec.md`, `m23_protocol.md`, this progress report;
  `configs/meshconcept/m23_protocol_v1.json` (hash `44cb492c…312a2a`).
- Evidence: `docs/evidence/meshconcept-m23/` includes protocol, environment, dataset
  manifest, development selection, Stage A root-cause report, architecture comparison,
  diagnostic results, intervention ablations, representation comparisons, composition-depth,
  OOD, retention, transfer, scaling, efficiency, baseline comparison, statistical analysis,
  failed experiments (20 entries), learning curves, resource usage, uncertainty/support
  diagnostics, results.csv, report.md and SVG plots. Large checkpoints remain untracked under
  ignored `outputs/meshconcept/m23/models/`.
- Tests: `tests/meshconcept/test_m23_research.py` covers dataset/OOD pool isolation (disjoint
  pools, boundary/structural/extrapolation definitions, support diagnostics, role
  substitution), representation correctness/parameter accounting, matched-example/rollout
  isolation, checkpoint integrity/tamper, independent model preservation, frozen shared
  encoder/old-head retention, transfer initialization controls, uncertainty metrics/estimator,
  protocol freeze/tamper/cumulative budget guards, resource-limit enforcement, and end-to-end
  CPU smoke/resume + CUDA-unavailable CLI error. Complete regression suite: **342 passed in
  461.29 s** on final code.
- Reproduction commands: see `report.md` §10 and `m23_protocol.md`.

**Stop after M2.3 and await independent review. Do not merge into `main`; do not start M3
automatically.**
