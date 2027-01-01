# MeshConcept M3 — Progress Report and Final Decision

## 1. Executive summary

- **Branch:** `research/meshconcept`. M2.1/M2.2/M2.3 implementations, frozen protocols and
  evidence are preserved unchanged (`db227a7`, `aca6607`, `bbd9af6`, prior commits). No merge
  into `main`, no M4, no automatic concept creation, no curiosity engine or RSI.
- **Frozen protocol:** `configs/meshconcept/m3_protocol_v1.json`, SHA-256
  `b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05`, frozen and committed at
  `733a288` before audit/confirmation. Development dataset seed `20290101` (model seed 42);
  audit seed `20290111` (2 model seeds, integrity only, not gate scoring); final confirmation
  datasets `20290121`, `20290131` × 5 model seeds `42..46` (10 paired runs).
- **Implementation/report commits:** protocol/code/development freeze `733a288` (formal
  confirmation training and evaluation ran under this commit); reporting-only fix `45982ea`
  for D1 declared-role metric extraction in gate evaluation (no protocol, threshold, data,
  model or cached-run changes; see §9 for transparent disclosure). Final `environment.json`
  records `45982ea`.
- **Recorded M3 compute:** **1,381.3 s = 0.3837 GPU-hours** of the 8.0 h M3 budget (tracked
  separately from historical M2; M2.1–M2.3 used 2.381 GPU-hours under their own budgets);
  130,200 training steps; 133,324,800 training examples; estimated FLOPs proxy 1.18 TFLOPs;
  peak CUDA allocated 70.80 MB; NVIDIA GTX 1060 6GB. Includes development screening, audit
  (2 runs, 100-concept library), final confirmation (2× 250-concept libraries, 10 runs) and
  all routing/planning/role/gap/sparse/incremental experiments.
- **Final decision: `PROCEED`** — all seven pre-registered gates A–G are satisfied (D3 fully
  hidden roles remains exploratory and is not a formal gate). This recommends a separately
  reviewed **M4 Knowledge Gap Detection and Discovery only**; M4 is not started.

| Gate | Result | Reason |
|---|---|---|
| A — Reference integrity | **PASS** | Frozen M2.3 H library: individual/OOD/composition/deep/OOD-initial 1.000 on both datasets; 250/250 checkpoints unchanged; continual old/new/mixed 1.000/1.000/1.000; active params 1,476; 100-concept 1.000; leakage audit pass |
| B — Learned routing | **PASS** | Primary hierarchical compatibility retrieval: task success 1.000, identifiable selection 1.000, oracle gap 0.000; consistent datasets; no concept identity channel |
| C — Compositional routing | **PASS** | Primary bounded graph search: seq5 1.000, seq10 0.995 (seq15/20 1.000/0.980); alternative goal-verified plans fraction 1.000; no oracle identities |
| D — Sparse computation | **PASS** | 100 concepts: candidate retrieval mean 12.61 (0.126 fraction, p95 15), model executions/query 1.0 (p95 1), cost-proxy reduction 3.83×; 250 concepts 3.96×; no exhaustive routine execution |
| E — Incremental registration | **PASS** | 10→25→50→100→250: new-concept 1.000 (new-only 1.000), existing degradation 0.000, checkpoints unchanged, cumulative registration cost 0.535× full retrain |
| F — Knowledge gap | **PASS** | Precision 1.000, recall 0.9625, FPR solvable known 0.000, FPR unfamiliar known 0.000, AUROC 0.9997; ambiguous/inconclusive/outside-competence reported separately |
| G — Role identification | **PASS** | D1 declared-role 1.000; D2 predefined partial-hidden conditions (standard/irrelevant/ambiguous bindings) 1.000; hidden role labels not read; D3 fully hidden 1.000 exploratory |

## 2. Development screening and protocol freeze (dev dataset only)

Development ran on dataset seed `20290101` (model seed 42), with no confirmation/audit data
used for selection. Frozen reference library: M2.3 H architecture (`local_role`, hidden 32,
2 layers, 140 steps, `boundary_mixture` + exact-rule rollout training, library seed 2029),
up to 250 concepts. Development results are archived in
`docs/evidence/meshconcept-m3/development_selection.json`:

- **Stage A:** individual ID/OOD/boundary/structural/extrapolation 1.000; oracle-routed
  seq5/10/15/20 and OOD-initial seq5 1.000; 100-concept individual/composition 1.000;
  checkpoints 250/250 unchanged; continual reproduction old/new/mixed 1.000/1.000/1.000;
  active params 1,476.
- **Router selection rule** (maximize task success then identifiable selection accuracy, then
  minimize candidate fraction/latency; random/exhaustive/oracle excluded): selected
  `hierarchical_compatibility_retrieval` (1.000/1.000, candidate fraction 0.27) over
  compatibility-all (1.000/1.000, 1.0), hybrid (1.000/1.000, 0.5), learned embedding
  (0.955/0.944), neural classifier (0.920/0.885), KNN (0.573/0.500), random (0.113/0.081),
  exhaustive control (1.000, executes all concepts, not learned) and oracle reference (1.000,
  not learned).
- **Planner selection rule** (maximize minimum normalized seq5/0.90, seq10/0.85 margin; ties
  minimize mean expansions): selected `bounded_graph` (beam 24, action_k 8, expansion
  budget 900), achieving 1.000 at depths 1/3/5/10/15/20; greedy/beam/learned/retrieval/
  goal-conditioned modes compared.
- **Gap detector threshold sweep** on dev: threshold 0.5 selected (max recall under
  precision>=0.90, FPR<=0.05); support-distance threshold 0.30; dev precision 1.000,
  recall 0.9875, FPR known/unfamiliar 0.0.
- **Stage D role dev:** D1 1.000; D2 standard/irrelevant/ambiguous 1.000 (variable
  permutation D2 0.525 because target declarations intentionally not permuted); D3 all
  variants 1.000 exploratory (560 attempts/task).
- **Sparse/incremental dev:** 100-concept candidate fraction 0.126, exec/query 1.0, proxy
  ratio 3.85×; 250-concept ratio 3.96×; incremental hierarchical new 1.000/old deg 0.000,
  cost ratio 0.519 vs full retrain; embedding-row registration failed (preserved).

## 3. Stage A — Reference reproduction and registry integrity

Both confirmation dataset seeds reproduced the frozen M2.3 H library exactly (within 0.0
deviation): individual ID/OOD/boundary/structural/extrapolation 1.000; seq5/10/15/20 and
OOD initial-state seq5 1.000; 100-concept individual and composition 1.000; active params
1,476 (ratio 100 vs 10 = 1.0); continual learning reproduction old 1.000, stage2/3 new 1.000,
old degradation 0.0, mixed sequence 1.000; old checkpoint hashes unchanged; 250/250 library
checkpoints verified unchanged before and after all routing experiments. Registry stores
lightweight metadata separately from checkpoints (metadata storage, retrieval time, lazy model
loads, loaded counts, checkpoint bytes measured), supports incremental register/remove, and
exposes only role-visibility-filtered descriptors/embeddings/tables to the router. Leakage
audit passed on every run (task-feature concept-order invariance, no forbidden metadata keys,
disjoint train/evaluation pools, no identity channel). Audit split runs on separate seed
`20290111` (100-concept library, 2 seeds) completed all paths and are archived.

## 4. Stage B — Single-concept routing architectures (Gate B: PASS)

10 paired runs; values mean ± std. Task inputs contain only initial state, desired goal and
changed mask; no concept id/name/order/rule is supplied; success is verified against the goal,
accepting any valid solution.

| Architecture | Task success | Identifiable selection | Candidates/query | Model execs/query | Router params | Train s | Counted learned |
|---|---:|---:|---:|---:|---:|---:|---|
| Random selection | 0.1390 ± 0.0132 | 0.0993 ± 0.0181 | 10.00 | 1.0 | 0 | 0.00 | yes (control) |
| Exhaustive concept evaluation | 1.0000 ± 0 | 1.0000 ± 0 | 10.00 | 10.0 | 0 | 0.00 | no (control) |
| Nearest-neighbor retrieval | 0.5657 ± 0.0261 | 0.4899 ± 0.0324 | 10.00 | 1.0 | 0 | 0.00 | yes |
| Learned embedding similarity | 0.9585 ± 0.0084 | 0.9422 ± 0.0165 | 10.00 | 1.0 | 7,072 | 1.04 | yes |
| Lightweight neural classifier | 0.8995 ± 0.0273 | 0.8593 ± 0.0354 | 10.00 | 1.0 | 9,482 | 0.64 | yes |
| Learned compatibility scoring | 1.0000 ± 0 | 1.0000 ± 0 | 10.00 | 1.0 | 2,801 | 1.35 | yes |
| **Hierarchical compatibility retrieval (primary)** | **1.0000 ± 0** | **1.0000 ± 0** | **2.81 ± 0.01** | **1.0** | **2,801** | **1.35** | **yes** |
| Hybrid retrieval + reranking | 0.9980 ± 0.0016 | 0.9970 ± 0.0023 | 5.00 | 1.0 | 2,801 | 1.35 | yes |
| Oracle reference | 1.0000 ± 0 | 1.0000 ± 0 | 1.00 | 1.0 | 0 | 0.00 | no (reference) |

Gate B checks pass: primary task success 1.000 >=0.95, identifiable selection 1.000 >=0.95,
gap below oracle 0.000 <=0.05, both independent datasets identical, leakage audit passes.
Training histories/learning curves and steps-to-mastery 95% (compatibility scorer reached at
step 40; embedding/classifier did not reach 0.95 validation task success in dev history) are
preserved in `learning_curves.json`/`routing_comparisons.json`.

## 5. Stage C — Multi-concept compositional routing (Gate C: PASS)

Primary planner `bounded_graph` (beam 24, action_k 8, budget 900) across depths:

| Depth | Primary task success | Alternative-path fraction | Mean expansions | Budget-exhausted fraction | Greedy | Beam |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 0.47 | 5.1 | 0.000 | 1.000 | 1.000 |
| 3 | 1.0000 ± 0 | 0.97 | 46.9 | 0.000 | 0.870 | 1.000 |
| 5 | 1.0000 ± 0 | 1.00 | 83.1 | 0.000 | 0.770 | 0.990 |
| 10 | 0.9950 ± 0.0053 | 1.00 | 211.8 | 0.010 | 0.595 | 0.910 |
| 15 | 1.0000 ± 0 | 1.00 | 256.9 | 0.020 | 0.550 | 0.880 |
| 20 | 0.9800 ± 0 | 1.00 | 261.1 | 0.010 | 0.470 | 0.830 |

Gate C: seq5 1.000 >=0.90; seq10 0.995 >=0.85; all successful plans verified by external
goal equality and alternative plan fraction among seq5/seq10 successes 1.000 >=0.05; no
oracle concept identities during inference. Distractor-condition (40 registered concepts,
5-step) success 0.8688 ± 0.0198; controlled 5% prediction-noise diagnostic 5-step success
0.9950 ± 0.0065. Search budget exhausted is reported and never equated with missing knowledge.

## 6. Stage D — Role identification (Gate G: PASS; D3 exploratory)

| Variant | D1 declared | D2 source hidden | D2 attempts | D3 fully hidden (exploratory) | D3 attempts | D3 multiple-valid fraction |
|---|---:|---:|---:|---:|---:|---:|
| standard | 1.0000 ± 0 | 1.0000 ± 0 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |
| irrelevant_variables | — | 1.0000 ± 0 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |
| ambiguous_bindings | — | 1.0000 ± 0 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |
| variable_permutation | — | 0.4333 ± 0.0878 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |
| role_substitution | — | 0.4333 ± 0.0878 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |
| unseen_variable_identifiers | — | 0.4333 ± 0.0878 | 70.0 | 1.0000 ± 0 | 560.0 | 1.00 |

Gate G passes: D1 declared-role success 1.000 >=0.90; D2 predefined partially hidden
conditions (`standard`, `irrelevant_variables`, `ambiguous_bindings`; source hidden, target
declared) mean 1.000 >=0.85; hidden role labels never read during inference; role binding vs
causal discovery distinction documented. D2 variable-permutation/role-substitution variants
drop to 0.433 because target declarations remain tied to original variable ids, explicitly
exposing dependence on declared target roles. D3 fully hidden roles successfully bind through
permitted candidate pair search in this small library (560 attempts/task) and every task has
multiple valid bindings in this local-role world; D3 is exploratory, demonstrates role
binding only, and is not evidence of causal-structure discovery or arbitrary role learning.
Role binding latency and hidden-field audit are recorded in every run.

## 7. Stage E — Preliminary knowledge-gap detection (Gate F: PASS)

Pooled across 10 final runs (4200 evaluation tasks; 10× repeats of 420-task suite):

- Known solvable: known single 800/800 SOLVED; known composition depth3 400/400 SOLVED;
  no-action 200/200 SOLVED; known concepts on unfamiliar inputs 400/400 SOLVED.
- Withheld primitive concepts: 800 cases; **770 POTENTIAL_KNOWLEDGE_GAP**, 30
  OUTSIDE_COMPETENCE (support-distance/mismatch boundary), 0 SOLVED; precision 1.000,
  recall 0.9625, FPR on solvable known tasks 0.000, FPR on unfamiliar known inputs 0.000,
  AUROC 0.9997, 770 creation recommendations all true positives and 0 unnecessary.
- Ambiguous/underspecified goals: 400/400 AMBIGUOUS; missing required observation: 400/400
  INSUFFICIENT_EVIDENCE; impossible goals: 400/400 OUTSIDE_COMPETENCE; stochastic/unpredictable
  repeated-outcome evidence: 400/400 OUTSIDE_COMPETENCE; no withheld concepts mislabeled as
  known or vice versa. `POTENTIAL_KNOWLEDGE_GAP` is a hypothesis, not proof of a missing
  concept; ambiguous, inconclusive, search-exhausted and outside-competence cases are reported
  separately. PR curve, risk-vs-coverage, detection latency (mean expansions/model executions)
  are in `knowledge_gap_detection.json`. Detector features use retrieval/compatibility, support
  distance, model uncertainty, verification, search evidence and observation masks; no oracle
  labels or hidden roles.

## 8. Stage F — Sparse computation and incremental registration (Gates D/E: PASS)

**Sparse computation (Gate D):**

| Concepts | Candidate retrieval mean / p95 | Candidate fraction | Model execs/query mean / p95 | Executions total | Exhaustive execs/query | Cost-proxy reduction | Cold wall reduction | Sparse task success |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 12.61 / 15.00 | 0.126 | 1.0 / 1.0 | 240 per run | 100 | **3.83 ± 0.01×** | 1.11 ± 0.06× | 1.000 |
| 250 | 31.21 / 33.00 | 0.125 | 1.0 / 1.0 | 160 per run | 250 | **3.96 ± 0.02×** | 2.40 ± 0.10× | 1.000 |

Gate D passes: 100 registered concepts; no exhaustive model execution for routine queries;
p95 executions 1.0 <=5; mean candidate fraction 0.126 <=0.35; inference cost proxy reduction
3.83× >=2.0. Estimated inference cost proxy includes capability retrieval, compatibility
feature/MLP reranking, lazy loading, selected concept execution and verification overhead.
Measured cold wall-clock reduction at 100 concepts is only 1.11× (one run 0.998) because tiny
models and lazy checkpoint loading/kernel-launch overhead dominate; at 250 concepts it is
2.40×. Both proxy and measured wall-clock are reported separately; no claim of wall-clock
superiority at 100 tiny concepts is made beyond the pre-registered cost-proxy gate.

**Incremental registration (Gate E):** 10→25→50→100→250 concepts, frozen checkpoints,
10 paired runs:

| Mechanism | New-concept task success | Existing degradation | Router update s | Total registration/update s |
|---|---:|---:|---:|---:|
| Hierarchical/descriptor registration (primary) | 1.0000 ± 0 | 0.0000 ± 0 | 0.000 | 0.782 ± 0.010 |
| Embedding-row registration without retraining | 0.1771 ± 0.0401 | 0.2293 ± 0.0409 | 4.953 | 5.735 |
| Incremental router updates (new + 20% replay) | 1.0000 ± 0 | 0.0000 ± 0 | 0.488 | 1.271 |
| Local routing updates (new tasks only) | 1.0000 ± 0 | 0.0000 ± 0 | 0.491 | 1.273 |
| Full router retraining (260 steps, all N) | 1.0000 ± 0 | 0.0000 ± 0 | 3.324 | 4.107 |

New-only necessary tasks achieved 1.000 for primary; existing concept checkpoints bitwise
unchanged; primary cumulative registration cost 3.82 s vs full retraining at final count 250
7.30 s → ratio **0.535 ± 0.016** <=0.99. Embedding-row local updates failed new-concept
accuracy/degraded old routing because the frozen query encoder from 10 concepts did not cover
new concept vocabulary—reported honestly and preserved. Incremental/local updates and full
retrain also succeed on new tasks; the hierarchical descriptor mechanism is cheapest and is
selected. Registry stores metadata/lazily loaded checkpoints; all models remain independently
addressable.

## 9. Stage G — World-model interface, failed runs, integrity disclosures and resources

- **World interface validation:** all interfaces (`observe`, `predict`, `retrieve_concepts`,
  `plan`, `execute_prediction`, `verify`, `detect_knowledge_gap`) validated; external
  observations carry source external, internal predictions marked internal; verification
  against a deliberately mismatched external observation failed while matching external
  observation passed; the internal world model never validates its own predictions as ground
  truth. No full physics simulator/curiosity engine built.
- **Failed/imperfect experiments:** `failed_experiments.json` preserves **270** entries:
  230 composition-mode/depth configurations below 90% success (e.g., greedy/beam at deep
  horizons) and 40 incremental mechanism stages below new-accuracy/degradation thresholds
  (embedding/local mechanisms). No gate check failed in the final assembly; alternative
  imperfect configurations and unsuccessful mechanisms are not discarded.
- **Reporting bug disclosure:** initial final assembly reported `REVISE` solely because the
  gate evaluator looked for D1 declared-role success under the wrong nested key (D1 result is
  stored at `roles.D1_declared_roles.task_success_rate`, not `.standard`). The cached run data
  contain D1 success 1.000 on all 10 runs. Fix `45982ea` corrected only metric extraction in
  `report.py`; no protocol, threshold, dataset, model, cached run or resource entry changed.
  Re-assembly with cached runs produced `PROCEED` with all gates A–G passing. This bug and
  correction are disclosed so the decision history is transparent.
- **Resource accounting disclosure:** persistent ResourceTracker recorded 1,381.3 s
  (0.3837 GPU-hours) of 8.0 h M3 budget; peak CUDA allocated 70.8 MB. Development run was
  wrapped by an outer tracking stage while its inner dev stages were also appended, so
  development wall is double-counted by ~78.8 s in the reported total (reported total is
  conservative; actual compute is lower, still far below 8 h). All confirmation/audit runs,
  libraries and experiments are tracked; CPU smoke mode runs are separate and not part of
  GPU budget. No confirmation or audit attempt was aborted; early development attempts before
  tracking failed before training and consumed no GPU compute.
- **Learning histories / compute-to-mastery:** router training histories (compatibility,
  embedding, classifier) and incremental full-retrain histories are in
  `learning_curves.json`, with steps-to-mastery >=0.95 validation task success and estimated
  training FLOPs; all router budgets are matched to task counts/configs and reported.
- **Shortcut/leakage audit:** concept-order-reversal invariance of task features, absence of
  forbidden metadata keys in router public views, disjoint state pools, no identity input
  channel and evaluation task seeds independent of model seeds all passed on every run;
  random/concept-order-blind controls are far below learned primary.

## 10. Decision, interpretation and limitations

**Final decision: `PROCEED`.** All pre-registered gates A–G are satisfied under the frozen
protocol. The recommendation is a separately reviewed **M4 Knowledge Gap Detection and
Discovery**; M4 is not started automatically.

Scope and limitations:

- Synthetic 8-variable categorical world and small local-role frozen concept models; no claim
  of general intelligence, language, open-ended learning, autonomous discovery, agents or RSI.
- Declared target/source variable roles are manually supplied for D1/hierarchical retrieval
  and are essential to its sparse candidate retrieval; D2 withholds source roles and succeeds
  on predefined conditions, but D2 under variable permutations drops because target
  declarations remain unpermuted; D3 fully hidden roles succeeds only via exhaustive
  permitted-pair binding search in this 10-concept/horizon-1 benchmark and does not establish
  causal structure discovery. Role metadata dependence is explicit, not hidden.
- Sparse inference cost proxy advantage 3.83× at 100 concepts passes the frozen gate; measured
  cold wall-clock advantage is small (1.11×) at 100 tiny concepts due to loading/launch
  overhead and larger (2.40×) at 250; no cherry-picked wall-clock claim is made.
- M3 H concept models accurately realize all 16 local role-value pairs, so natural
  known-concept generalization failure is rare; outside-competence is represented by missing
  information, noisy/ambiguous observations, impossible goals and unfamiliar inputs, reported
  separately from potential missing-concept hypotheses.
- Knowledge-gap detection is preliminary: potential gap is a hypothesis derived from evidence
  and supervised training tasks, not proof of a missing concept; no concept models are created
  automatically.
- Probe/synthetic benchmark size limits statistical power; 10 paired runs are descriptive
  (mean/std/CI), not high-powered significance.
- No M4, learned router automatic concept creation, curiosity engine, large physics simulator,
  cloud/paid APIs, external LLMs or merge to `main` was performed.

## 11. Deliverables, tests and reproduction

- Code: `seedcode/meshconcept/m3/` (`registry.py`, `embeddings.py`, `planner.py`,
  `role_binding.py`, `verification.py`, `knowledge_gap.py`, `world_interface.py`, `audit.py`,
  `benchmarks.py`, `experiments.py`, `router_experiments.py`, `scaling_incremental.py`,
  `protocol.py`, `development.py`, `research.py`, `report.py`), CLI `seedcode mesh
  research-m3`.
- Docs/config: `docs/meshconcept/m3_spec.md`, `m3_protocol.md`, this progress report;
  `configs/meshconcept/m3_protocol_v1.json` (hash `b9253035…fed05`).
- Evidence: `docs/evidence/meshconcept-m3/` contains frozen protocol, environment, dataset
  manifest, development selection/resource, Stage A reference report, routing comparisons,
  composition routing, role identification, knowledge-gap detection (metrics/curves/confusion),
  sparse computation, incremental registration, world-interface validation, leakage audit,
  baseline comparison, statistical analysis, failed experiments (270 entries), learning
  curves, resource usage, results.csv, report.md and SVG plots. Large checkpoints remain
  untracked under ignored `outputs/meshconcept/m3/models/`.
- Tests: `tests/meshconcept/test_m3_research.py` covers registry integrity/lazy loading/role
  visibility/removal/checkpoint tamper, frozen checkpoint integrity, routing/identity leakage
  and hierarchical retrieval, role binding D1/D2/D3 without hidden fields, multi-step planning,
  alternative goal-verified solutions, search-budget enforcement, gap feature classification
  and benchmark categories, detector metrics, incremental registry/checkpoint preservation,
  resource-limit enforcement, protocol freeze/tamper and end-to-end smoke/resume/CUDA error.
  Complete regression suite: **352 passed in 406.42 s** on final code after the report fix.
- Reproduction commands: see `report.md` §11 and `m3_protocol.md`.

**Stop after M3 and await independent review. Do not merge into `main`; do not start M4
automatically.**
