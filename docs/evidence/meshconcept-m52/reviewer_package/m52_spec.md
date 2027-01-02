# MeshConcept M5.2 — Independent Architectural Validation and Scientific Confirmation (Specification)

## Purpose

M5.1 independently audited the historical M5 evidence and returned **REVISE**. M5.2 is a
new, pre-registered validation study of the MeshConcept architecture. It is not a rerun of
the old M5 reporting code: the evaluator, benchmark, baselines, isolation boundary and
confirmation process are re-built and frozen before the formal confirmation seeds exist.

M5.2 must answer five questions with independent evidence:

1. Can the system acquire concepts autonomously from public task observations, reuse the
   registered concepts downstream and abstain on unidentifiable/noisy/conflicting tasks?
2. Does the full MeshConcept architecture provide a measurable contribution over ten
   strong, matched conventional baselines under a complete cold/warm resource matrix?
3. Which neural and knowledge-transfer mechanisms actually contribute, and which fail?
4. Do continual learning, composition/abstraction, external prediction/planning,
   promotion/quarantine/rollback and historical foundations survive strict independent
   evidence?
5. Is M6 justified (`PROCEED`), are material issues still outstanding (`REVISE`), does
   another architecture look better (`PIVOT`), are central hypotheses unsupported
   (`STOP`), or is independent evidence unavailable (`BLOCKED`)?

## Scope and constraints

- Work only on `research/meshconcept-m52-validation`; do not merge to `main` or begin M6.
- Preserve all M2.1–M5/M5.1 artifacts and historical decisions.
- Budgets: at most 8 additional GPU-hours and 24 wall-clock research hours; no cloud or
  paid LLM APIs.
- Formal experiments use paired seeds `42–46` on development; post-freeze confirmation
  uses fresh evaluator-generated seeds in `700,000,000+` not overlapping development or
  forbidden seeds.
- Failed runs and negative results are preserved.

## Evaluator defects to correct

The M5.1 audit found that the original evaluator accepted self-reported booleans, empty
gates, `None == None` checkpoint hashes, invalid/missing resources, duplicate records and
had no genuine external-verification or permission-isolation evidence. M5.2 fixes these:

- Real 64-hex SHA-256 hashes of existing artifact, checkpoint, before/after and historical
  checkpoint files are independently recalculated; equal before/after hashes are rejected
  when change is required.
- All raw records have a canonical unique `record_id` over identity fields
  `(benchmark_family, scenario, seed, architecture, configuration, execution_attempt,
  implementation_commit)`; duplicate IDs, duplicate identities and replayed payloads are
  rejected.
- Accuracy is derived from committed raw predictions plus external observations, never
  trusted from a self-reported field. Commitment sequence must precede outcome sequence.
- Resources require finite non-negative numeric values, correct integer types (booleans
  rejected), explicit units, cold/warm separation, timing consistency (`timing <= wall`,
  `acquisition <= wall`, cold `reuse_seconds=0`, warm `acquisition_seconds=0`), and
  zero-value justifications.
- Evaluator-only fields (`hidden_equation`, `ground_truth`, `expected_answer`, etc.) are
  forbidden from prediction inputs/observed fields; target alias leakage is rejected.
- Permission isolation, planning execution, quarantine/rollback and historical claims have
  executable artifacts/logs verified by the evaluator.

## Required experimental components

### A. Evaluator and evidence integrity
- `seedcode/meshconcept/m52/independent_evaluator.py`: strict A–K gate evaluator.
- `mutation_testing.py`: synthetic fixture that passes every gate plus executable negative
  mutations covering all 28 material requirements (at least 66 mutations).
- `evidence_integrity.py`: hash-chained append-only JSONL ledger and integrity manifest.
- `research.py` reproduces the old M5.1 defects and records both old acceptance and strict
  M5.2 rejection.

### B. Isolation
- Windows SAFER restricted token (`runas /trustlevel:0x20000`, Administrators deny-only)
  plus ACL-protected evaluator directories (inheritance removed; only
  Administrators/SYSTEM retain access).
- Executable probe in `isolation.py` verifies the restricted learner cannot read seven
  protected categories (hidden environment implementation, ground-truth equation,
  confirmation manifest, evaluator-only file, expected answer, hidden scenario label,
  other architecture results), while the evaluator parent reads and hashes them, and the
  learner can read/write public files. A permitted-field canary passes and a leaky canary
  fails. No plain process separation is claimed as security.

### C. Benchmark families A–G
- **A**: in-language categorical/numerical relations (linear, quadratic, threshold,
  conditional, switch).
- **B**: smooth nonlinear continuous functions (periodic, interaction, saturation,
  piecewise, high-dimensional).
- **C**: out-of-language tasks empirically verified not exactly fitted by the M4 grammar
  (radial, quartic, periodic, ternary parity).
- **D**: reliability challenges (measurement noise, label noise, confounding, changing
  regime, unidentifiable, stochastic transition, partial observability); abstention
  controls are expected for unidentifiable/changing/stochastic/partial tasks.
- **E**: composed components and reusable abstractions: unseen orderings, role
  permutation, depths 1/3/5/10/20.
- **F**: continual sequences of sizes 10/25/50/100 with related/shifted/unrelated/
  conflicting/superseding tasks, retention evaluated over all previous concepts.
- **G**: interactive MiniWorld with legal actions, friction change, perturbation,
  unreachable/resource-constrained goals and a separate environment process.

### D. Eleven matched baselines and neural contribution
Baselines: `symbolic_cached`, `symbolic_abstractions`, `monolithic_neural`,
`monolithic_replay`, `modular_neural`, `independent_neural`,
`hybrid_symbolic_neural`, `mesh_full`, `mesh_no_memory`, `mesh_no_transfer`,
`mesh_no_composition`. All receive only `public_view(task)`; paired cold and warm runs
share information-access hash and budget id (`steps=280, hidden=40` formal; `70/20` smoke)
and measure every required resource with explicit units. Gate D compares neural-based arms
against `symbolic_cached` per family/seed with paired bootstrap intervals.

### E. Knowledge transfer (8 arms)
`scratch`, `related_init`, `unrelated_init`, `frozen_feature`, `partial_layer`,
`distillation_replay`, `symbolic_reuse`, `compositional_reuse` across categorical,
continuous and periodic families with matched budgets, strict normalization/reparameterization
compatibility, and preserved source checkpoints. Negative/mixed results are retained.

### F. Continual learning and composition
- Gate F: at least 25 sequential opportunities per paired seed across >=2 families,
  acquisition >=0.80, retention degradation <=0.02, mixed retention+acquisition >=0.85,
  zero duplicates; plus 10/25/50/100 scaling against replay and modular neural.
- Gate G: composition/abstraction on unseen inputs with disjoint train/test keys, >=2
  families, accuracy >=0.75; includes role permutation and depths 1–20.

### G. External prediction/planning and safe promotion
- Gate I: learner imports only an external JSON-line MiniWorld client process, acquires a
  neural transition model from public rollouts only, commits predictions before external
  actions, plans with the learned model, commits a plan hash, executes it in a fresh
  external process and verifies terminal state/goal in a hashed execution log. All five
  negative controls required: invalid action, wrong prediction, unreachable goal,
  unexpected environmental change, internal success with external failure.
- Gate J: promotion decision uses only public train/dev validation while independent test
  truth measures false promotions/false rejections across multiple concepts/families;
  real external contradiction triggers quarantine/rollback in the M5 registry with a
  hashed log; duplicate prevention and lifecycle checks are demonstrated.

### H. Historical reproduction
- Actual fresh-seed targeted reproduction for M2.3 (modular local-role held-out state
  generalization), M4 (discovery on fresh external interventions) and M5 (autonomous
  acquisition evaluation), plus a source/contract audit for M3; classifications are
  derived by the evaluator from measured metrics/predictions (VERIFIED/QUALIFIED/...).

### I. Statistics
- Paired seeds >=5; Wilson 95% and exact binomial Clopper–Pearson intervals for binary
  rates; paired bootstrap intervals for paired accuracy/example differences; family/
  scenario/seed grouped aggregation; cluster-aware bootstrap where applicable.

### J. Freeze and post-freeze confirmation
- Freeze manifest (`protocol.py`) records implementation commit, SHA-256 of every
  `seedcode/meshconcept/**/*.py` source file, protocol and benchmark generator files.
- After the freeze commit, a separate evaluator process verifies the freeze and generates
  five fresh paired seeds (`confirmation.py --generate`), never overlapping development
  seeds.
- Confirmation re-runs all experimental modules under the frozen hashes on the fresh
  seeds, writes raw evidence, strict gate results, report, ledger verification and
  integrity manifest. Freeze tampering is rejected.

## Deliverables

- `configs/meshconcept/m52_protocol_v1.json`
- `seedcode/meshconcept/m52/*` modules and CLI `seedcode mesh research-m52`
- `docs/meshconcept/m52_spec.md`, `m52_protocol.md`, `m52_progress.md`,
  `m52_independent_validation.md`
- `docs/evidence/meshconcept-m52/` with freeze/confirmation manifests, mutation coverage,
  isolation logs, resource matrix, statistics, historical reproduction, failed/negative
  results, reviewer package and standalone independent scoring script
- Tests `tests/meshconcept/test_m52_validation.py`
- Commands:
  - `seedcode mesh research-m52 --device cpu --smoke --output outputs/meshconcept/m52_smoke`
  - `seedcode mesh research-m52 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m52`
