# MeshConcept M5.3 — Adaptive Acquisition and Computational Efficiency (Specification)

## Mission and starting point

Develop and independently validate an adaptive knowledge-acquisition architecture that
minimizes unnecessary computation while preserving accuracy, generalization, continual
learning and independent verification. Starting branch `research/meshconcept-m52-validation`,
starting commit `9e0e1a233baefe1e4518fd8b70cbc0441616e4f6`; new branch
`research/meshconcept-m53-adaptive`. Do not merge, do not begin M6, preserve all previous
evidence including failed runs.

M5.2 returned REVISE: Gates A/B/D/F/G/H/I/J/K passed, Gate C (threshold acquisition and
one false unidentifiable control) and Gate E (cold cost ~15.5x symbolic cache) failed.
M5.3 tests H1 adaptive acquisition, H2 knowledge reuse, H3 identifiability, H4
architectural advantage and H5 continual improvement, without assuming any are true.

## Core implementation

- **Progressive controller** (`acquisition_controller.py`): budget-aware sequence with
  applicability/cost/expected-gain/validation/uncertainty checks:
  knowledge gap diagnosis -> existing concept retrieval -> adaptation -> composition ->
  low-cost symbolic -> extended threshold/piecewise symbolic -> small neural -> larger
  neural -> hybrid residual -> independent validation -> promotion/abstention/quarantine.
  Decisions supported: REUSE, ADAPT, COMPOSE, DISCOVER_SYMBOLIC, TRAIN_NEURAL,
  TRAIN_HYBRID, COLLECT_MORE_EVIDENCE, ABSTAIN, QUARANTINE. Every decision records
  available observations, diagnosed gap, existing candidate concepts, representation,
  estimated/actual cost, expected information gain, validation performance, uncertainty,
  escalation/stop reason and remaining budget in hashed decision traces.
- **Threshold/piecewise discovery** (`threshold_discovery.py`): general axis-aligned
  piecewise affine/categorical trees using observed data only; supports single/multiple
  thresholds, unknown locations, piecewise continuous, discontinuous, noisy boundaries,
  multivariate conditions, unseen names/ranges, categorical intervals. No benchmark
  formula/parameters hard-coded.
- **Identifiability** (`identifiability.py`): repeated-input conflicts, uncertain key
  fractions, rank deficiency/insufficient observations, OOD test ranges, residual noise,
  competing-hypothesis disagreement, evidence sufficiency and uncertainty; neural
  approximation is never treated as proof of identifiability.
- **Gap diagnosis** (`gap_diagnosis.py`): ten controlled categories (missing concept,
  incorrect routing, insufficient training, incorrect composition, context mismatch,
  conflicting observations, measurement noise, insufficient observations,
  unidentifiable relationship, out-of-distribution) with controlled tests/confusion
  matrix and consequences of errors.
- **Knowledge reuse** (`concept_reuse.py`): persistent registry, routing, prior-guided
  adaptation, pair/repeated composition, duplicate prevention and explicit behavioural
  reuse; ablations remove real stages.
- **Resource-aware neural training** (`progressive_training.py`, `resource_estimator.py`):
  small/large capacity with early stopping, actual updates/examples/time/failed candidate
  cost, related initialization/partial-layer/frozen transfer, distillation, residual only
  when symbolic explanatory value exists, CPU vs GPU tiny-model timing.
- **Controller comparisons**: A original M5.2 eager, B fixed symbolic-first cascade,
  C budget-aware adaptive, D learned representation-selection stump (only if development
  data justifies; includes its training/amortized cost), E oracle diagnostic upper bound
  (marked diagnostic-only and excluded from deployable evidence).

## Corrected independent evaluator (M5.3)

Preserves original M5.2 evaluator/evidence. New corrected Gates A–K:
- **A** evaluator integrity: synthetic base fixture passes all gates; every mandatory
  condition has negative mutations rejected.
- **B** isolation: actual threshold-discovery learner workload executes under the
  restricted token, prohibited reads denied from real learner process, parent hashes and
  canaries verified.
- **C** acquisition reliability: all identifiable tasks acquired with accepted artifacts,
  controls abstain, categorical >=0.85, numerical >=0.80, downstream reuse >=0.85,
  identifiable threshold success >=0.90 across >=2 independent threshold families.
- **D** adaptive efficiency: paired adaptive vs original eager (matched access/budget),
  >=30% cumulative acquisition cost reduction with <=2pp accuracy degradation.
- **E** competitive advantage: accuracy-constrained comparison against all conventional
  baselines (within 2pp accuracy margin), Pareto frontier analysis; >=25% cost reduction
  vs cheapest accuracy-qualified conventional baseline, or predeclared Pareto dominance
  if none qualified. Reports storage/memory separately; no unrelated unit comparison.
- **F** continual: >=25 opportunities, >=2 families, >=5 seeds, acquisition >=0.80,
  retention degradation <=0.02, mixed >=0.85, zero duplicates; scaling 10/25/50/100
  measured separately.
- **G** reuse benefit: all 8 ablations change real behavior; >=3 of 4 reuse ablations
  show >=25% related-task cost reduction with <=2pp accuracy change; neural fallback
  gain >=0.20 on neural-needed tasks; no_abstention creates false promotions while full
  creates none.
- **H** abstention/promotion: zero/observed false-promotion rate <=5% with exact binomial
  95% upper <=5% (statistical support distinguished from point estimate), controls
  abstain >=95%, real external-contradiction quarantine/rollback log and controller
  QUARANTINE trace verified.
- **I** composition: MeshConcept adaptive rows evaluated separately; >=0.75 own accuracy
  across unseen orderings/role permutation/depths 1/3/5/10/20, disjoint train/test keys,
  >=5 seeds; per-architecture results reported separately and never aggregated into
  MeshConcept's own score.
- **J** external verification: all eligible planning attempts in denominator; outcomes
  derived from hashed external execution logs; failures/internal-success-external-failure
  reported separately; four pre-designated negative controls never reclassified after
  outcome; prediction/plan thresholds frozen.
- **K** regression: neural contribution vs symbolic on ≥2 families, Gate F retention,
  quarantine/rollback, and fresh-seed historical M2.3/M3/M4/M5 classifications.

## Benchmarks and baselines

Preserve M5.2 families; add independently designed threshold/piecewise, noisy boundary,
multivariate, unseen-name/range, categorical interval tasks and fresh controls; opaque
public task ids and stripped hidden/family/expected metadata (leakage audit). Confirmation
uses structural holdout scenarios (new variable names/ranges/thresholds/composition
components/MiniWorld dynamics) plus post-freeze fresh seeds.

Ten baselines: symbolic_cached, symbolic_abstractions, symbolic_first_fallback,
shared_monolithic_conditioned, monolithic_replay, conventional_modular,
independent_neural_matched (matched total updates/width), conventional_hybrid,
original_m52_mesh, adaptive_m53_mesh. Matched public view, tuning/data and measured
actual resource budgets; corrected M5.2 comparability limitations.

Ablations: no_memory, no_retrieval, no_adaptation, no_composition, no_symbolic,
no_neural, no_abstention, no_progressive; each verified to change decision path/behavior.

## Budget, freeze and confirmation

8 GPU-hours / 24 wall hours, existing GTX 1060 / CUDA venv, no cloud/paid APIs. Freeze
implementation/benchmarks/evaluator/thresholds/statistics before untouched confirmation
seeds; structural holdout split; preserve failed runs; new freeze required if defect found
after confirmation. Deliver `docs/meshconcept/m53_spec.md`, `m53_protocol.md`,
`m53_progress.md`, `m53_independent_validation.md`,
`configs/meshconcept/m53_protocol_v1.json`, `docs/evidence/meshconcept-m53/`, reviewer
package and standalone scorer. CLI:
`seedcode mesh research-m53 --device cpu --smoke --output outputs/meshconcept/m53_smoke`
and `seedcode mesh research-m53 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m53`.
