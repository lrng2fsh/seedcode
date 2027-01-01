# MeshConcept M3 — Frozen Protocol (v1)

## Status and freeze record

- **Protocol file:** `configs/meshconcept/m3_protocol_v1.json`
- **Protocol id:** `meshconcept-m3-v1`
- **Protocol SHA-256:** `b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05`
- **Frozen before formal audit/confirmation:** yes. Development screening used only
  development dataset seed `20290101` (model seed 42). The protocol, selected router/planner/
  detector settings, thresholds, seeds and dataset fingerprints were written and committed
  before any audit (`20290111`) or confirmation (`20290121`, `20290131`) run.
- **Historical preservation:** M2.1/M2.2/M2.3 implementations, frozen protocols and
  evidence remain unchanged (`db227a7`, `aca6607`, `bbd9af6` and prior commits).
- **Seeds:** model seeds `42..46`; development dataset `20290101`; audit dataset `20290111`
  (integrity only, not gate-scored); final confirmation datasets `20290121`, `20290131`.
- **Budget:** M3 max **8.0 GPU-hours**, tracked separately from historical M2 research;
  persistent ResourceTracker, resumable stage/run caches, per-step budget checks, 100,000
  per-model parameter cap, CPU smoke mode, CUDA availability error.
- **Reference library:** M2.3 H architecture frozen as concept checkpoint library:
  representation `local_role` (8-d target+source one-hot), hidden 32, 2 layers, ReLU, lr 0.01,
  batch 1024, 140 steps, eval every 20, no early stop, coverage `boundary_mixture`,
  composition training `rollout` (length 5, max 3000 states), library training seed 2029;
  library size up to 250; incremental concept counts `[10, 25, 50, 100, 250]`.

## Development screening record (dev dataset seed 20290101 only)

- **Stage A reproduction:** 10-concept frozen library individual ID/OOD/boundary/structural/
  extrapolation all 1.000; oracle-routed seq5/10/15/20 and OOD initial-state seq5 all 1.000;
  100-concept individual and composition 1.000; checkpoint integrity 250/250 unchanged;
  continual-learning reproduction old 1.000/new 1.000/mixed 1.000/old degradation 0.0;
  active params per concept 1,476 (ratio 1.0 at 100 vs 10).
- **Stage B routing architecture comparison (primary selected):** hierarchical capability/
  role retrieval + learned compatibility reranker selected over learned embedding similarity
  (0.955 task success / 0.944 identifiable dev), neural classifier (0.920 / 0.885),
  nearest-neighbor (0.573 / 0.500), random (0.113 / 0.081), compatibility-all (1.000 / 1.000
  but candidate fraction 1.0), hybrid retrieval+rerank (1.000 / 1.000 candidate fraction 0.5),
  exhaustive control (1.000 but executes every concept), and oracle reference (1.000, never
  counted learned). Hierarchical achieved 1.000 task success / 1.000 identifiable with mean
  2.7 candidate retrieval fraction 0.27 at 10 concepts.
- **Stage C planner comparison:** `bounded_graph` selected by maximum minimum normalized
  Gate C margin across seq5 (0.90) and seq10 (0.85), then minimum mean expansions. Dev primary
  bounded_graph achieved 1.000 task success at all depths 1/3/5/10/15/20, alternative
  goal-verified plan fraction 0.39 at depth1 and 1.00 at depth10/15/20, zero search-budget
  exhaustion, no oracle concept identities. Primary planner config: beam_width 24, action_k 8,
  expansion_budget 900. Distractor-condition (40 concepts) 5-step success 0.850; controlled
  5% prediction-noise diagnostic recorded separately.
- **Stage D role identification:** declared-role D1 standard 1.000; source-hidden D2 standard
  1.000, irrelevant variables 1.000, ambiguous bindings 1.000 (variable-permutation D2 0.525
  because target declarations are intentionally not permuted; this exposes declared-role
  dependence); fully hidden D3 all variants 1.000 (exhaustive role-binding search, 560
  attempts/task) — exploratory only, not formal gate. Hidden role fields never read in D2/D3.
- **Stage E knowledge-gap detection:** dev precision 1.000, recall 0.9875, FPR on solvable
  known tasks 0.0, FPR on unfamiliar known inputs 0.0, AUROC 0.9999, 79/79 withheld cases
  recommended potential gap, 0 unnecessary creation recommendations; ambiguous (40),
  inconclusive (40), outside-competence (81: impossible/stochastic/1 withheld) reported
  separately. Threshold 0.5 selected by sweep maximizing recall subject to precision>=0.90
  and FPR<=0.05; support-distance threshold 0.30.
- **Stage F sparse/incremental:** 100 concepts candidate mean 12.55 (fraction 0.126, p95 15),
  concept model executions/query mean/p95 1.0; cost-proxy reduction vs exhaustive 3.85×;
  cold wall-clock reduction 1.195×; 250 concepts candidate mean 31.24 (fraction 0.125, p95
  33), executions/query 1.0, proxy reduction 3.96×, cold wall ratio 2.52×. Incremental
  10→25→50→100→250: hierarchical registration new-concept task success 1.000, existing
  degradation 0.000, new-only task success 1.000, checkpoints unchanged, cumulative
  registration cost ratio 0.519 vs full router retraining; embedding-row local update failed
  accuracy (preserved in failed experiments), full/incremental/local compatibility updates
  all evaluated and reported.
- **Leakage/shortcut audit:** concept-order invariance of task features, no forbidden metadata
  exposure, disjoint train/evaluation state pools, no concept identity channel in router
  inputs — all passed. World-interface separation checks passed.

## World, tasks, registry and integrity rules

M2.2/M2.3 8-variable × 4-class categorical world reused unchanged. Dataset seeds generate
pairwise-disjoint training/validation/test/unseen/OOD/boundary/structural/extrapolation pools;
training and evaluation tasks use disjoint state pools and independent task RNG seeds.
Concept registry stores metadata separately from checkpoints (internal id, checkpoint path,
architecture, schemas, visibility-controlled roles, behavior capability signature on 16 local
role-value pairs, learned embedding, capability descriptors, training distribution,
competence, uncertainty, related references, dependencies, version, resources, validation
history, hash), supports incremental registration/removal and lazy loading. Router public
views never expose concept names, rules, thresholds, internal ids as inputs or hidden roles.

Task inference inputs: initial state, desired goal/outcome, observations/masks, permitted
horizon/constraints and repeated observations where applicable. Concept identity is withheld.
Task success is goal-equality verified; any valid concept/plan is accepted (ambiguous valid
solutions scored by any valid solution; identifiable subset reported separately).

Role conditions: D1 declared roles available; D2 source withheld/target declared, hidden
fields never read, permitted source candidates searched; D3 both withheld, exploratory
permitted-pair search. Role binding is distinguished from causal structure discovery.

Knowledge gap classes: SOLVED, SEARCH_EXHAUSTED, INSUFFICIENT_EVIDENCE, AMBIGUOUS,
OUTSIDE_COMPETENCE, POTENTIAL_KNOWLEDGE_GAP. Independent symbolic bounded verifier is used
only for benchmark ground-truth labels; inference uses external goal/observation verification,
compatibility scores, support distance, uncertainty and search evidence. A gap is a hypothesis,
never proof of a missing concept; ambiguous/inconclusive cases are reported separately.

## Pre-registered gates (verbatim thresholds in JSON)

### Gate A — Reference integrity
- mesh individual ID >=0.98; heldout composition mean >=0.90; OOD initial-state >=0.90;
  deviations from M2.3 reference (1.0) <=0.05;
- checkpoint integrity unchanged (including post-experiment verification);
- continual new >=0.95, old degradation <=0.02, mixed sequence >=0.90;
- active parameter ratio <=1.01; 100-concept individual/composition >=0.90;
- no evaluation leakage (state/task isolation + leakage audit pass).

### Gate B — Learned routing (primary router)
- single-concept task success >=0.95; identifiable valid-concept selection accuracy >=0.95;
- gap below oracle task success <=0.05;
- consistent across independent datasets; concept identity leakage checks pass.

### Gate C — Compositional routing (primary planner mode)
- unseen five-step success >=0.90; unseen ten-step success >=0.85; depths 1/3/15/20 reported;
- successful handling of alternative valid solutions: goal-equality-verified alternative plan
  fraction among successful seq5/seq10 >=0.05 (pre-registered);
- no oracle concept identities during inference.

### Gate D — Sparse computation
- at least 100 registered concepts; no exhaustive execution of all concept models for routine
  queries; p95 concept-model executions/query <=5.0; mean candidate retrieval fraction <=0.35;
- estimated inference cost proxy (including retrieval, compatibility reranking, lazy loading,
  selected concept execution and verification overhead) reduction vs exhaustive evaluation
  >=2.0×; measured cold wall-clock reduction reported separately.

### Gate E — Incremental registration
- at least 100 concepts; new-concept task success >=0.90 (including new-only necessary tasks);
- existing routing degradation <=0.02; existing concept checkpoints unchanged;
- cumulative registration cost vs full router retraining ratio <=0.99;
- compare full retraining, incremental router updates, local routing updates, embedding-based
  registration without retraining, and hierarchical/descriptor registration.

### Gate F — Preliminary knowledge gap detection
- precision on potential missing-concept cases >=0.90; recall >=0.80;
- FPR on solvable known-concept tasks <=0.05;
- FPR on unfamiliar known inputs <=0.10 (distinguish unknown concept from unfamiliar
  application of known concept);
- ambiguous and inconclusive cases reported separately; PR curve, risk-vs-coverage, AUROC,
  detection latency, unnecessary creation recommendations reported.

### Gate G — Role identification
- D1 declared-role task success >=0.90;
- D2 predefined partially hidden conditions (`standard`, `irrelevant_variables`,
  `ambiguous_bindings`, source hidden, target declared) mean task success >=0.85;
- D3 fully hidden roles exploratory (not formal gate); no hidden role labels during inference;
  role binding vs causal discovery distinction reported.

## Statistical analysis and decision rule

Paired by (dataset seed, model seed): five model seeds × two confirmation datasets = 10 runs.
Report mean, sample std (ddof=1), normal-approximation 95% CI; small-n descriptive variability,
not high-powered significance. Preserve all failed/imperfect configurations and unnecessary
gap recommendations in `failed_experiments.json`. Failed/aborted attempts are disclosed in
`m3_progress.md`; resource usage is persistent and stage/run resumable.

- **PROCEED:** all gates A–G satisfied (D3 exploratory); recommend separately reviewed M4
  Knowledge Gap Detection and Discovery, never started automatically.
- **REVISE:** meaningful progress but essential gates insufficient and no PIVOT condition.
- **PIVOT:** evidence favors a substantially different routing or knowledge architecture:
  primary fails Gate B or C while another learned routing architecture exceeds primary task
  success by >=5 percentage points; explain preserved/abandoned properties.
- **STOP:** learned single-concept and compositional routing gates both fail; no meaningful
  advantage survives fair comparison.
- **BLOCKED:** environmental/resource constraints prevent credible evaluation.

## Commands / deliverables

`seedcode mesh research-m3 --device cpu --smoke --output outputs/meshconcept/m3_smoke`;
`seedcode mesh research-m3 --device cuda --max-hours 8 --stage development|audit|confirmation|all
--output outputs/meshconcept/m3` (`--force`, `--protocol`, `--quiet`). Deliverables:
`docs/meshconcept/m3_spec.md`, `m3_protocol.md`, `m3_progress.md`,
`configs/meshconcept/m3_protocol_v1.json`, `docs/evidence/meshconcept-m3/` (JSON/CSV/markdown/
SVG, no large checkpoints). Run complete regression suite. Stop after M3; no merge to `main`,
no M4, no autonomous concept creation.
