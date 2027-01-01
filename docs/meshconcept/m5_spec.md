# MeshConcept M5 — Autonomous Concept Creation and Dynamic Knowledge Expansion

**Branch:** `research/meshconcept` (never merged to `main`)
**Predecessors:** M2.1–M4 preserved unchanged (code, protocols, evidence, checkpoints)
**Status of this document:** design specification for M5, including the mandatory M4
integrity audit qualification. Formal results and final decision live in
`docs/meshconcept/m5_progress.md` and `docs/evidence/meshconcept-m5/`.

## 1. Scope and non-goals

M5 extends M4 finite-language relationship discovery into a complete autonomous
knowledge-acquisition lifecycle. An agent must be able to notice an unexplained
prediction failure, investigate through controlled external experiments, construct
competing executable concepts in more than one representation, select a representation
from evidence, validate independently, promote safely, remember the result with its
applicability context, retrieve it for later tasks, discover novel compositions and
reusable abstractions, route to heterogeneous concepts without a hand-written
task-to-concept map, survive lifelong acquisition without degrading existing knowledge,
and use the resulting library in a preliminary expandable world model.

M5 remains deliberately bounded:

- No external LLM, cloud service or paid API is used.
- No unrestricted self-modification, recursive self-improvement or autonomous agent loop
  is implemented.
- The concept language is a declared finite primitive/typed-expression vocabulary plus
  small neural/hybrid approximators learned from public observations only. "Novel
  composition" means new nested/conditional compositions of declared primitives, not
  arbitrary invention.
- Synthetic environments are finite; no general intelligence or consciousness claim is
  made.
- M5 does not merge into `main` and does not start M6. A `PROCEED` result only recommends
  a separately reviewed M6 (MeshWorld).

## 2. Starting state and mandatory M4 integrity audit

M4 finished with 8/8 gates passing, 38/38 categorical, 52/52 numerical, 8/8 physics,
48/48 identifiable open-ended, F1 99.43%, false validation 0/174, 25.89% active-experiment
savings, 30.93% related-reuse savings, 369 tests, 0.2027 GPU-hours formal
(+0.141 h aborted partial), decision `PROCEED`, final evidence commit `3465723`.

The mandatory M5 audit of M4 commit `a7f9afd` found:

1. `a7f9afd` hardened stochastic-target abstention and was authored *after* an aborted
   partial confirmation run had already executed some stages on the frozen M4
   confirmation seeds.
2. The original partial run was not archived in the repository. Its resource total
   (~0.141 GPU-h) and qualitative results (11/12 abstention correctness on
   `confirmation_1` stage F and a stochastic direction defect on some categorical
   unidentifiable seeds) were disclosed in M4 progress.
3. The final clean M4 formal run was executed in a wiped workspace under `a7f9afd` on the
   same frozen confirmation seeds and achieved all gates.
4. **Conclusion: M4 same-seed confirmation independence is QUALIFIED, not a fully clean
   pre-registration.** Historical M4 code, protocol, evidence and checkpoints are
   preserved unchanged; no silent revision was made.

M5 responds by: (a) preserving M4 evidence untouched; (b) replicating the
abstention/no-relation/changing/outside-language profiles on fresh untouched seeds with
base `55_000_000` (8/8 correct, 0 false validations); and (c) using fresh disjoint M5
seed families: development `60_000_000`, audit `70_000_000`, confirmation
`(120_000_000, 130_000_000)`, with smoke using an isolated low seed family
(`1_000_000`, `3_000_000`, `4_000_000`, `5_000_000`) so smoke can never inspect formal
seeds. Implementation and the frozen protocol are committed before audit/confirmation;
formal confirmation runs in a fresh workspace.

## 3. Architecture

```
                       public schema / public observations only
                                         |
                             +-----------v-----------+
                             |   Acquisition Loop    |
                             | gap detection         |
                             | M4 investigator / M5  |
                             | compositional search  |
                             +-----------+-----------+
                                         |
                +------------------------+------------------------+
                |                                                 |
      +---------v---------+                             +---------v---------+
      | Standard M4 env   |                             | m5_compositional  |
      | worker/client     |                             | isolated process  |
      | (categorical /    |                             | (typed nested     |
      | numerical/physics)|                             | expression world) |
      +---------+---------+                             +---------+---------+
                |                                                 |
                +------------------------+------------------------+
                                         | external observations
                             +-----------v-----------+
                             |   Concept Factory     |
                             | symbolic              |
                             | compositional DAG     |
                             | neural MLP            |
                             | hybrid symbolic+MLP   |
                             +-----------+-----------+
                                         | selection split only
                             +-----------v-----------+
                             | Representation        |
                             | Selector (accuracy    |
                             | first, MDL/Pareto,    |
                             | symbolic preference)  |
                             +-----------+-----------+
                                         |
                         fresh environment instance, independent validation
                                         |
                             +-----------v-----------+
                             | Promotion Manager     |
                             | duplicate / capability|
                             | snapshot / checks     |
                             +-----------+-----------+
                                |                 |
                       rejected/quarantined    ACTIVE
                                                 |
                    +----------------------------+-----------------------------+
                    |                            |                             |
          +---------v---------+      +-----------v-----------+      +----------v---------+
          | Unified Registry  |      | Unified Router        |      | Context-Aware      |
          | lazy artifacts    |<---->| auto descriptors      |      | Memory             |
          | lifecycle/snapshot|      | behavior examples     |      | GENERAL/CONTEXT/   |
          | heterogeneous     |      | M3 bridge             |      | EPISODIC/HYPOTH/   |
          +---------+---------+      +-----------+-----------+      | REJECTED           |
                    |                            |                  +----------+---------+
                    |                            |                             |
          +---------v---------+      +-----------v-----------+      +----------v---------+
          | Rollback Manager  |      | Lifelong Learning     |      | Abstraction Engine |
          | quarantine/restore|      | replay baseline       |      | sequences/subexpr  |
          | revision          |      | mixed tasks           |      | benefit-gated      |
          +-------------------+      +-----------------------+      +--------------------+
                                                 |
                                    +------------v------------+
                                    | Expandable World Model  |
                                    | OBSERVED/PREDICTED/     |
                                    | HYPOTHETICAL/VALIDATED/ |
                                    | UNCERTAIN/UNKNOWN       |
                                    +-------------------------+
```

### 3.1 Isolation and evidence boundaries

- M4 process-isolated worker/client (`IsolatedEnvironmentClient`) and M3/M4 checkpoint
  preservation remain in force.
- `m5_compositional` runs in its own isolated worker process
  (`seedcode/meshconcept/m5/environment_worker.py`), with client-side whitelist,
  experiment budgets and no hidden-spec attribute in the client.
- Agent modules listed in `m5/audit.py` are statically audited to forbid imports of
  hidden worker/oracle/benchmark/protocol/orchestration modules.
- Internal predictions are never admitted as external evidence: `EvidenceStore` and
  `ContextAwareMemory.store_observations` reject `source="internal"`; the world model
  records external verification separately.
- Hidden specifications, ground truth and scenario fingerprints are only in evaluator
  modules (`environment_oracle.py`, `protocol.py`, `experiments.py`, `report.py`,
  `research.py`), never passed into agent objects; public payloads are key-audited.

### 3.2 Heterogeneous concept interface

`ConceptRecord` carries identity/version, representation type, input/output schemas,
variable roles, dependencies, applicability conditions, environmental context, training
and validation evidence, competence, uncertainty, computational requirements, provenance,
related concepts, lifecycle status, artifact path/SHA-256, behavior signature and event
history. `BaseConcept` defines `predict`, schema validation, batch prediction,
deterministic behavioral signature on canonical probes, manifests, save/load and
latency/computational profiles.

Representations:

| Representation | Implementation | When appropriate |
|---|---|---|
| `SYMBOLIC` | Executable M4 hypothesis or typed M5 expression AST | In-language exact relations; preferred when accuracy-equivalent |
| `COMPOSITIONAL` | DAG of child concepts with explicit wiring steps | Nested/conditional compositions and reusable abstractions |
| `NEURAL` | Small torch MLP (categorical classification or continuous regression) | No adequate symbolic candidate; noisy/complex/outside-language approximations |
| `HYBRID` | Symbolic core + small neural residual model | Symbolic structure useful but incomplete/noisy residual remains |

Lifecycle statuses: `DISCOVERED → CANDIDATE → TRAINING → VALIDATING → APPROVED → ACTIVE`,
with `REJECTED`, `INCONCLUSIVE`, `REVISED`, `DEPRECATED`, `QUARANTINED`, `SUPERSEDED`.
Only `ACTIVE` (usable) concepts are routed/executed; quarantined/rejected knowledge is
preserved for audit and revision but excluded from routing/planning.

## 4. Acquisition lifecycle

For each opportunity the loop emits a complete trace with: initial knowledge snapshot,
public initial observation, prediction/failure evidence, knowledge-gap assessment,
competing hypotheses, selected experiments, external evidence, discovered relationship,
representation candidate metrics, representation selection, training history, fresh
independent validation, promotion decision, registry update (before/after), routing
result, subsequent task and examples, downstream reuse result, and historical capability
verification (existing artifacts unchanged).

1. **Standard environments** (`categorical`, `numerical`, `physics`): M4 adaptive
   investigator runs on the isolated worker; supported statuses become discovery bundles;
   `NO_RELATIONSHIP`, `UNIDENTIFIABLE`, `CHANGING_CONDITIONS` abstain; continuous
   `OUTSIDE_HYPOTHESIS_LANGUAGE` produces a statistical-approximation bundle trained on
   an extended public random sample; noisy numerical opportunities use a public noise
   wrapper and approximation path with noise-aware validation tolerances.
2. **Compositional environment** (`m5_compositional`): public endogenous screen
   (8 repeats per candidate to avoid false target positives), controlled-intervention
   relevance screen holding all other inputs fixed while varying one candidate across its
   domain over repeated public contexts, full grid exploration over the discovered
   relevant inputs, random public confirmation rows, typed expression synthesis, fresh
   independent validation and optional DAG compilation.
3. **Presentation/training evidence**: only public discovery rows (split into training
   and a held-out selection split) are passed to the Factory; final validation uses a
   fresh environment instance and separate queries.
4. **Downstream reuse**: a subsequent prediction task is specified by target schema and
   public behavioral examples; the router selects a concept automatically; predictions
   are checked against fresh external observations; historical artifacts are hashed
   before/after to verify no existing knowledge changed.

### 4.1 Negative controls

No-relation, unidentifiable (latent stochastic), changing-conditions and
outside-symbolic-language controls must abstain or be safely rejected (no false
promotion) with no concept created; `in_language` identifiable cases must be acquired.

## 5. Concept Factory and representation selection

### 5.1 Candidate construction

- **Symbolic**: compiled executable M4 hypothesis or M5 expression.
- **Compositional**: typed expression compiled into a `CompositionalConcept` DAG of
  primitive child concepts; executable and serializable.
- **Neural**: compact MLP trained with Adam/early stopping on public discovery rows,
  respecting parameter/FLOP/step accounting and resource caps; optional related-concept
  weight initialization for transfer.
- **Hybrid**: symbolic core (discovered relation or least-squares/constant fallback)
  plus a residual MLP trained on residuals; predictions add residual (regression) or
  use confident learned correction with symbolic fallback (classification).

### 5.2 Selection rule

Candidates are evaluated on the held-out selection split with accuracy, RMSE, success,
complexity, parameters, storage, training cost, inference latency, uncertainty,
compositional compatibility and transfer potential. Selection is accuracy-first:
eligible candidates are within 2 percentage points of the best validation accuracy;
among eligible candidates the MDL/Pareto rule prefers the lowest-cost symbolic candidate
when capability is equivalent, otherwise the lowest-cost eligible candidate. Candidate
construction, selection and cost history are recorded in the trace. Final performance is
judged only on the separate fresh independent validation (never used for selection).

### 5.3 Resource and budget guards

Protocol limits: max 8 GPU-hours tracked separately from M2/M3/M4; per-model parameter cap
100,000; model storage bytes and estimated FLOPs recorded; validation query budget
(`queries=16`, `budget=20`); acquisition experiment budgets (categorical/ compositional
240, numerical/physics 200); compositional search cost and time budgets; registry size
and abstraction proposal caps; StageCache fingerprints invalidate stale stages; persistent
`ResourceTracker` state supports resumption.

## 6. Independent validation, promotion, duplicate prevention and rollback

- **Validation**: fresh isolated environment instance, fresh query actions, external-only
  observations, budget enforcement, held-out accuracy/RMSE, schema checks and evidence
  IDs. Categorical success threshold `>=0.95`; continuous success threshold based on
  tolerance and scale.
- **Promotion**: all checks must pass (independent external evidence, fresh instance,
  held-out performance, intervention generalization, schema, applicability, uncertainty,
  resource compliance, no existing regression, no duplicate, existing capability not
  sufficient). A pre-promotion registry snapshot is taken; only passing candidates become
  `ACTIVE`.
- **False promotion control**: promotion requires validation passed; any promoted concept
  whose validation did not pass is counted as a false promotion and would fail Gate F.
- **Duplicate prevention**: behavioral equivalence probes over active concepts with same
  input/output schemas; equivalent creation is rejected/reused, counted in
  unnecessary-creation rate (limit `<=5%`).
- **Rollback**: on new contradicting evidence, `RollbackManager.handle_failure` marks the
  concept `QUARANTINED`, preserves evidence/history/version, restores the pre-promotion
  snapshot while retaining the quarantined record, leaves unrelated active concepts and
  artifacts unchanged, and supports controlled revision/revalidation as a new version.

## 7. Context-aware scientific memory

`ContextAwareMemory` separates `GENERAL`, `CONTEXT_SPECIFIC`, `EPISODIC`, `HYPOTHETICAL`
and `REJECTED` knowledge. Context descriptors are hidden-free: public schema, variable
metadata, marginal statistics and pairwise observational dependence structure (NMI for
categorical, absolute correlation for continuous) computed from public external
observations. Compatibility combines marginal similarity and observed dependence
structure (shared strongest dependence pair plus top-k overlap). General/hypothetical
knowledge reuses under compatible context (`threshold=0.72`); episodic/context-specific
observations require stricter similarity (`0.93`); rejected knowledge is never retrieved;
hypothetical knowledge is excluded by default. Contradictions and rejections are appended
to persistent audit trails rather than deleting records; persistence round-trips through
atomic JSON. Stage E compares no memory, unfiltered memory (both hypotheses and
observations), related hypotheses only, context-filtered memory, and context-filtered
memory plus related concepts across identical, structurally related and incompatible
contexts. Incompatible unfiltered reuse produces measurable negative transfer; filtered
reuse rejects incompatible context, matches scratch performance within 0%, preserves
contradictions and still saves experiments in compatible/related contexts.

## 8. Compositional discovery, abstraction and world model

- **Typed expression language**: modular-4 variables/constants, unary shifts/multiplication/
  negation, binary add/sub/mul, conditional gate with threshold; deterministic library-
  first synthesis over variables selected by the public relevance screen with budgeted
  genetic fallback. Search cost, exact-on-training and held-out validation are reported;
  out-of-language controls report failure of exact symbolic search and any approximation
  used.
- **Abstractions**: `AbstractionEngine` mines frequent concept sequences and common
  subexpressions, detects behavioral redundancies, builds compositional abstractions and
  gates proposals on measurable benefit (accuracy preserved and planning-step or
  inference-cost reduction) with reuse support and duplicate/proliferation guards.
- **Expandable world model**: records observed, predicted, hypothetical, validated,
  uncertain and unknown transitions. Internal rollouts are always marked internal and
  never independent evidence; external observations verify or refute predictions, record
  prediction failures, support bounded planning with active concepts only, and handle
  missing/inapplicable concepts as explicit `UNKNOWN`.

## 9. Routing and lifelong acquisition

- **Routing**: automatically builds descriptors from concept schema, roles, capability
  tags, behavior probes and deterministic hashed embedding; no manual task-to-concept
  mapping. Behavioral example observations in a query disambiguate concepts that share
  variable names across contexts. Applicability/context checks, duplicate descriptor
  handling, quarantined exclusion and M3 bridge consumption are automatic; integration
  costs (descriptor, embedding, index, registration, route time) are measured.
- **Lifelong**: sequential opportunities execute in one persistent registry; existing
  active concepts are re-evaluated after each step for retention; mixed downstream tasks
  require all concepts acquired by an episode; registry growth/duplication is tracked;
  a conventional shared-network full-replay learner receives the same observations at
  each step for comparison. Gate H requires at least 25 combined opportunities across
  both independent confirmation seed families, `>=80%` acquisition, `<=2pp` existing
  degradation and `>=85%` mixed downstream success.

## 10. Baselines and architectural comparison

Required baselines: M4 discovery without permanent acquisition (rediscovery from scratch
per downstream task), symbolic caching (fixed symbolic arm), symbolic + compositional
abstractions, monolithic neural predictor, monolithic continual replay, conventional
modular neural (fixed neural per-concept arm), independent neural mesh (per-concept
networks), hybrid registry (fixed hybrid arm), MeshConcept without knowledge reuse,
without context-aware memory, without abstraction, and complete M5. Stage I reports the
baseline matrix, costs, fixed-arm success/accuracy, M4 rediscovery experiments, replay
retention, and an explicit statement when symbolic-only matches or exceeds automatic
selection on the evaluated suite. Advantages must be measurable (reuse cost vs
rediscovery cost, retention vs replay, representation adaptivity) rather than asserted.

## 11. Pre-registered gates A–J (summary)

| Gate | Requirement (frozen thresholds) |
|---|---|
| A Reference/integrity/M4 audit | M3 reproduction >=0.90, M4 functional, checkpoints unchanged, isolation/leakage pass, M4 audit qualified/replicated, M3/M4 fingerprints preserved, memory persistent |
| B Autonomous acquisition | categorical complete >=0.85, numerical >=0.80, downstream reuse >=0.85, no human identity/representation supplied, negative controls correct |
| C Representation reliability | automatic within 2pp of best fixed on every scenario; symbolic/neural/hybrid constructed; costs/complexity reported; no forced neural without support |
| D Compositional discovery | novel composition success >=0.75, reusable abstractions demonstrated, held-out validation, search cost and out-of-language reported |
| E Context memory | unfiltered negative transfer reduced by filtering, incompatible filtered degradation vs scratch <=5%, compatible savings >0, contradictions preserved |
| F Safe promotion | false promotion <=5%, unnecessary creation <=5%, unidentifiable abstention correct, quarantine/rollback demonstrated |
| G Routing integration | new-concept routing >=90%, existing degradation <=2pp, checkpoints unchanged, integration cost reported |
| H Lifelong | >=25 opportunities, acquisition >=80%, existing degradation <=2pp, mixed downstream >=85%, registry growth/duplication reported |
| I Architectural contribution | measurable MeshConcept-specific advantage vs strong conventional alternatives; symbolic-only evidence reported honestly |
| J World model | pre-acquisition unknown, verified post-acquisition multi-step/counterfactual transitions, planning, explicit uncertainty/unknown, internal never independent evidence |

Final decision rule: all gates pass → `PROCEED`; meaningful progress with failed gates →
`REVISE`; core acquisition/composition/lifelong fail together → `PIVOT`; no advantage →
`STOP`; isolation/resource/missing-data failure → `BLOCKED`. `PROCEED` does not merge or
start M6.

## 12. Module map

| Module | Responsibility |
|---|---|
| `concept_interface.py` | Shared heterogeneous concept/record interface, lifecycle, schema helpers |
| `symbolic_concept.py` | Executable symbolic M4/M5 concepts, save/load |
| `neural_concept.py` | Torch MLP concept, save/load, profile |
| `hybrid_concept.py` | Symbolic core + neural residual concept |
| `compositional_concept.py` | DAG compositional concept with child artifacts |
| `candidate_training.py` | Candidate training, histories, FLOPs, related initialization |
| `representation_selector.py` | Evaluation, probe generation, MDL/Pareto selection |
| `hypothesis_expansion.py` | Typed mod-4 AST evaluator, library-first synthesis, GP fallback, subexpressions |
| `environment_worker.py` / `environment_client.py` / `environment_oracle.py` | Process-isolated `m5_compositional` environment + evaluator oracle |
| `concept_factory.py` | Discovery bundle, candidate construction, selection, compositional compile |
| `validation.py` | Fresh-instance independent external validation with query budget |
| `promotion.py` | Validation/promotion checks, duplicate capability handling, snapshots |
| `rollback.py` | Quarantine, snapshot restore, investigation, revision/revalidation |
| `registry_integration.py` | Persistent registry, lazy artifact loading, duplicates, snapshots |
| `routing_integration.py` | Auto descriptors, behavioral routing, M3 bridge, cost accounting |
| `context_memory.py` | Typed memory, hidden-free context/dependence compatibility, contradictions |
| `acquisition_loop.py` | End-to-end standard/compositional acquisition, noisy path, traces |
| `abstraction.py` | Frequent sequences/subexpressions/redundancies, benefit-gated abstractions |
| `lifelong_learning.py` | Sequential acquisition, retention, mixed tasks, replay learner |
| `world_model.py` | Preliminary expandable world model and bounded internal planning |
| `baselines.py` | M4 rediscovery, monolithic neural, fixed-arm evaluation helpers |
| `benchmarks.py` | Trace sanitization/scoring, acquisition suite execution |
| `audit.py` | M5 isolation/leakage audit, internal/external audit, M4 integrity audit |
| `protocol.py` | Frozen M5 protocol, deterministic suite generation, fingerprints, tamper checks |
| `experiments.py` | Stages A–J and baseline comparison artifacts |
| `report.py` | Gate evaluation, statistics, failed experiments, CSV/markdown report |
| `research.py` | Orchestration, development screening, audit/confirmation, cache/resume, demo |
| `cli.py` (mesh `research-m5`) | CLI entry points, smoke/development/audit/confirmation/demo |

## 13. Limitations and honest interpretation

- Synthetic finite worlds and bounded expression/template vocabularies; no claim of
  general intelligence, open-ended invention, consciousness or recursive self-improvement.
- Symbolic representations are preferred when accuracy-equivalent; where symbolic-only
  matches or exceeds automatic selection, that is reported as evidence against the
  necessity of neural candidates for those tasks. Neural/hybrid value is assessed on
  noisy/outside-symbolic-language cases.
- Context compatibility can only use public observations; distinct relations with
  identical observed dependence structure cannot be distinguished by context alone and
  rely on behavioral validation/examples.
- M4 same-seed confirmation remains qualified as documented; M5 uses fresh disjoint seed
  families and commits protocol/implementation before formal confirmation.
- Smoke runs use reduced counts and dedicated seeds; they exercise paths and produce
  `SMOKE_ONLY`, never research conclusions.
