# MeshConcept M3 — Specification

## 1. Mission and scope

M3 investigates whether MeshConcept can autonomously identify, select and compose frozen
concept models without being supplied concept identities at inference, and whether it can
produce a preliminary, non-oracle assessment that available knowledge may be insufficient.
It attempts to falsify six hypotheses:

- **H1 autonomous concept selection:** a learned router selects the relevant concept from
  initial state/goal observations alone.
- **H2 compositional routing:** the router constructs useful sequences of existing concepts
  for previously unseen goals.
- **H3 sparse activation:** routing avoids executing every concept model.
- **H4 incremental routing:** new concepts can be registered without retraining the whole
  routing system or modifying existing concept checkpoints.
- **H5 unknown-concept recognition:** the system distinguishes potential missing knowledge
  from routing failures, search exhaustion, ambiguity, missing information, stochasticity and
  unfamiliar application of known concepts.
- **H6 role discovery:** dependence on manually declared source/target variable roles is
  progressively reduced (D1 declared, D2 partially hidden, D3 fully hidden exploratory).

M3 uses the successful M2.3 H architecture as a **frozen reference concept library** and
preserves M2.1/M2.2/M2.3 code, protocols and evidence unchanged. M3 budget is 8 GPU-hours
tracked separately from historical M2 research. No M4, automatic concept creation, curiosity
engine, full physics simulator, agents, RSI, cloud/paid APIs, external LLMs, or merge to
`main`.

## 2. Components and architecture

```
seedcode/meshconcept/m3/
  __init__.py
  registry.py            ConceptRegistry metadata, lazy checkpoint loading, descriptors,
                         role-visibility views, registration/removal, integrity checking
  embeddings.py          task features, capability descriptors, compatibility scorer,
                         embedding similarity, classifier, KNN, hierarchical/hybrid routers,
                         exhaustive control, local embedding registration
  router.py (in embeddings) learned routing architectures
  planner.py             greedy/beam/bounded/learned/retrieval/goal-conditioned planning,
                         search-budget enforcement, model execution counts
  role_binding.py        D1/D2/D3 role-binding evaluation; hidden fields never read
  verification.py        independent symbolic benchmark verifier; prediction/observation
                         verification separation
  knowledge_gap.py       gap evidence features, logistic detector, benchmark metrics
  world_interface.py     observe/predict/retrieve_concepts/plan/execute_prediction/verify/
                         detect_knowledge_gap interfaces with explicit state separation
  audit.py               identifier-leakage/shortcut audit and world-interface validation
  benchmarks.py          task generators (single, composition, role, gap categories)
  experiments.py         frozen library builder, Stage A reference evaluation
  router_experiments.py  router training/evaluation, composition, role, gap runners
  scaling_incremental.py sparse computation and incremental registration experiments
  protocol.py            frozen protocol schema/fingerprints/gates/budget guard
  development.py         dev-only screening and selection
  research.py            orchestration, cache/resume, artifact assembly
  report.py              gate evaluation, statistics, failed runs, CSV, markdown report
```

Flow: Observation/Goal → Task representation (initial+goal one-hot+changed mask) →
Router/capability retrieval (metadata descriptors, no concept identity input) → Sparse
candidate retrieval → concept selection/composition (search) → independent frozen concept
models (lazy checkpoints) → predicted outcome/trajectory → verification/uncertainty
(external goal/observation vs internal prediction) → verified solution / retry alternative /
potential knowledge-gap hypothesis.

The router never learns the underlying transition rules or replaces concept models; it
identifies and organizes frozen knowledge. Task inputs contain no concept identifier, name,
registry index/order, transition rule, threshold or hidden role label. Task success is
verified by goal equality, accepting any valid concept/path.

## 3. Concept registry

Metadata and checkpoints are separated. Each entry stores unique internal concept id,
checkpoint directory reference, architecture, input/output schemas, declared target/source
variable roles (visibility-controlled), behavior signature on the 16 generic local role-value
pairs (capability descriptor), learned embedding, capability descriptors, training
distribution summary, competence measurements, uncertainty statistics, related concept
references, dependency information, model version, resource requirements, validation history
and tensor hash. Registry supports incremental registration and removal; model weights load
lazily from disk and only selected models are executed. Registry metadata storage, retrieval
time, checkpoint bytes, loaded model count and loading seconds are measured. Public router
views expose only role-visibility-filtered roles, behavior tables, embeddings and signatures;
no names/rules/thresholds/internal ids are supplied as inference inputs.

## 4. Task and benchmark design

The M2.2/M2.3 8-variable × 4-class categorical world is reused unchanged. Dataset seeds:
development `20290101` (screening only), audit `20290111` (integrity only, not gate-scored),
final confirmation `20290121`, `20290131`; model seeds `42..46`. Within each seed,
training/validation/test/unseen/OOD/boundary/structural/extrapolation pools are disjoint.
Task generators use independent RNG seeds; training tasks use training/validation pools and
evaluation tasks use disjoint test/unseen/OOD pools. Fingerprints are recorded per task suite.

- Single-concept tasks: initial state + goal from a library concept; some tasks ambiguous
  (multiple valid concepts), score all valid solutions and report identifiable subset.
- Composition tasks: depth 1/3/5/10/15/20 unseen goals generated by reference sequences;
  success accepts any goal-reaching plan up to depth; alternative-path fraction measured;
  distractor-condition (40 concepts) and noisy prediction injection diagnostics.
- Role tasks: standard, irrelevant variable context, ambiguous bindings, variable
  permutation, role substitution and unseen-variable-identifier variants.
- Knowledge-gap categories: known single, known composition depth 3, no action, known concept
  on unfamiliar inputs, withheld primitive concept (independently verified unsolvable within
  horizon 1), impossible goal under available actions, ambiguous/underspecified goal,
  missing required observation, stochastic/unpredictable repeated-outcome evidence.
- Incremental registration: start with 10 concepts, add to 25/50/100/250 using frozen
  checkpoints; tasks for new concepts exclude old-solvable tasks where new-only tasks exist.

## 5. Routing, planning and role-binding controls

Stage B compares: random selection; exhaustive concept evaluation; nearest-neighbor concept
retrieval; learned embedding similarity; lightweight neural classifier; learned query-to-
concept compatibility scoring; hierarchical capability/role retrieval; hybrid retrieval and
reranking; plus oracle routing as an upper-bound reference (never counted as learned).
Supervised routing labels are used only on training tasks.

Stage C compares greedy, beam search, bounded graph search, learned sequential routing,
retrieval followed by planning, goal-conditioned greedy and goal-conditioned beam, and
hybrid retrieval planning. Search expansions, model executions/forward calls, latency,
budget/horizon exhaustion, distractor/allowed paths and noise recovery are measured.

Stage D role conditions: D1 uses declared roles plus primary router; D2 withholds source
roles (target declared) and searches permitted source candidates without reading hidden
fields; D3 withholds both roles and searches permitted target/source pairs (exploratory, not
formal gate). Hidden role fields are never accessed when withheld. Role binding is explicitly
distinguished from causal structure discovery; ambiguous valid bindings are counted.

## 6. Knowledge-gap evidence and detector

Evidence features: verification outcome, single-step model match coverage/current minimum
mistake, descriptor minimum mismatch, search completeness/budget/horizon exhaustion, changed
variable count/support by library target roles, compatibility max/margin/entropy, candidate
model confidence/uncertainty from capability descriptors, support distance to training states,
boundary fraction, observation masking fractions, repeated-observation disagreement. A
lightweight logistic detector (fit on training gap tasks only) produces a gap score; rule-
based separation keeps non-gap categories distinct. Output labels: `SOLVED`,
`SEARCH_EXHAUSTED`, `INSUFFICIENT_EVIDENCE`, `AMBIGUOUS`, `OUTSIDE_COMPETENCE`,
`POTENTIAL_KNOWLEDGE_GAP` (hypothesis only). Independent symbolic bounded verifier is used
only for benchmark ground truth/audit labels; it is never used as inference answers.
Metrics: precision, recall, FPR/FNR, AUROC, PR curve, risk-vs-coverage, per-category
confusion, detection latency, unnecessary creation recommendations, ambiguous/inconclusive
counts.

## 7. Verification and world-model interface

`verify_goal`/`verify_against_observation` compare predicted states to external goals or
externally supplied observations; a model never validates its own prediction as ground truth.
`world_interface.py` exposes `observe()`, `predict()`, `retrieve_concepts()`, `plan()`,
`execute_prediction()`, `verify()`, `detect_knowledge_gap()` with separate storage of external
observations, internal predictions, actual outcomes, uncertainty and verification evidence.
`audit.py` validates that an internally predicted state can fail external verification and
records separation checks.

## 8. Matched budgets and resource accounting

All learned routers/concept models/checkpoints use matched training/evaluation tasks and
record parameter counts, examples, steps, estimated FLOPs proxy (`6 * params * examples` for
training; inference cost proxy includes router compatibility feature/MLP and selected concept
execution; exhaustive control counts all concept executions), learned-history curves and
compute-to-mastery (first validation task success >=0.95 where applicable), wall-clock,
peak GPU/CPU memory, registry metadata/checkpoint storage, loading latency, routing/search
overhead, end-to-end task success, active/concept execution counts. Sparse inference claims
require lower estimated inference cost than exhaustive evaluation and report measured cold
wall-clock separately; no oracle dictionary lookup is claimed as learned routing.

## 9. Integrity, CLI and tests

Protocol/fingerprints are frozen before audit/confirmation; thresholds are never relaxed after
results. Separate training/development/audit/confirmation data; leakage/shortcut audit checks
observation/goal-only features, metadata visibility, split isolation and concept-order
invariance. Failed/imperfect alternative configurations and unnecessary gap recommendations
are preserved in `failed_experiments.json`. Persistent ResourceTracker, resumable stage/run
caches, CPU smoke mode, CUDA validation and resource limits are implemented.

CLI: `seedcode mesh research-m3 --device cpu --smoke --output outputs/meshconcept/m3_smoke`
and `seedcode mesh research-m3 --device cuda --max-hours 8 --stage all --output
outputs/meshconcept/m3` (stages development/audit/confirmation/all, --force, --protocol).

Tests cover registry integrity/lazy loading/visibility, frozen checkpoints, routing/leakage,
role binding, multi-step planning and alternative valid solutions, unknown-concept detection,
incremental registration, search-budget enforcement, verification independence, resource
enforcement, protocol freeze/tamper and end-to-end smoke/resume/CUDA error. Required
deliverables: `m3_spec.md`, `m3_protocol.md`, `m3_progress.md`,
`configs/meshconcept/m3_protocol_v1.json`, `docs/evidence/meshconcept-m3/` with architecture
diagrams, registry specs, routing/composition/role/gap/scaling/incremental results, confusion
matrices, learning curves, compute-to-mastery, statistics, resource usage, failed
experiments, manifests, frozen protocol, reproduction commands, commit hashes and decision.
No large checkpoints committed.
