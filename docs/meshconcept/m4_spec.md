# MeshConcept M4 — Specification
## Autonomous Knowledge Gap Investigation and Relationship Discovery

### 1. Purpose and scope

M4 extends the frozen M2.1–M3 system without modifying any historical implementation,
protocol, evidence or checkpoint.  M3 produced a learned router, compositional planner,
role binder and a *preliminary* supervised knowledge-gap detector.  M4 asks a narrower
scientific question: can a bounded, evidence-driven agent **investigate** an unexplained
failure, generate and discriminate competing executable hypotheses inside a declared
hypothesis language, choose informative interventions, recover dependencies and roles,
use persistent scientific memory and related knowledge, and abstain when a relationship
is outside its language, unidentifiable or nonstationary?

M4 does **not** create arbitrary new concepts permanently, does not build an external-LLM
or cloud pipeline, does not start M5 and does not merge to `main`.

### 2. Hard separation and isolation boundary

```
                 public JSON-lines protocol (whitelisted)
  Agent process  <---------------------------------------->  Worker subprocess
  (investigator,                                             (hidden spec, equations,
   hypotheses,                                                parameters, RNG state,
   designer, memory,                                          latent variants, initial
   validation, baselines)                                     observations, interventions)
        |                                                             ^
        | external observations / validation only                    |
        v                                                             |
  Evaluator / benchmark oracle  ------- hidden ground truth only ----+
  (research harness; never passes hidden specs to agent objects)
```

- `seedcode/meshconcept/m4/environments/worker.py` runs as a separate Python process.
  It owns hidden scenario specs (`hidden_specs.py`) and hidden world implementations
  (`categorical.py`, `numerical.py`, `physics.py`, `stochastic.py`).
- Agent-facing code uses only `IsolatedEnvironmentClient` (`environments/isolation.py`)
  with whitelisted commands `describe`, `reset`, `experiment` and `close`.  The client
  holds only public schema, seeds and counters; it never holds hidden relation/equation
  objects.
- The normal worker rejects evaluator-only commands (`ground_truth`, `true_values`).
  `oracle.py` builds hidden worlds in the evaluator/benchmark process and computes
  ground truth and held-out scores; it is never imported by agent modules.
- Agent modules are statically audited for forbidden imports and runtime public payloads
  are scanned for hidden keys/values.  `audit.py` owns these checks.

### 3. Public observations, budgets and compute

`Observation` contains `observation_id`, `variables` (public dictionary), `intervention`
(public dictionary), `source` (`external` only for environment observations), `step` and
generic metadata.  `SimulatedPrediction` is separate and always has `source="internal"`.

Each environment reset returns a fixed passive initial batch:
- categorical: 8 generic variables `v0..v7`, values in `{0,1,2,3}`, all manipulable
  (`initial_observations=24`, default active budget 240);
- numerical: 6 continuous inputs `x0..x5` in `[-2,2]` and 2 responses `y0,y1`
  (`initial_observations=28`, active budget 200);
- minimal physics: 2 continuous inputs `x0,x1` (generic names; hidden role assignment is
  force/initial-velocity) and response `y0` (acceleration), budget 200.

All interventions use standard do-intervention semantics.  In the categorical SCM,
intervening on an endogenous variable cuts its incoming equation; otherwise its
equation is evaluated topologically.  Un-intervened exogenous variables are sampled from
the hidden baseline distribution (which may contain a misleading latent correlation in
passive sampling only).  Active experiment counts include main and independent-validation
queries; the passive reset batch is reported separately and identically for all methods.

### 4. Supplied hypothesis language (documented inductive bias)

All representations are JSON-serialisable and executable through `hypotheses.py` /
`hypothesis_language.py`; no opaque closures are stored.

Categorical unary primitive bank (deduplicated by its 4-value table):
`const(c)`, `add(k)` mod 4, `neg()`, `gate_inc(t)`, `gate_dec(t)`, `gate_set(t,v)`.

Categorical templates:
1. `atomic`: `y = p(x_i)`.
2. `conjunction_gated`: `y = p(x_i)` if `x_i >= t_i and x_j >= t_j` else `x_i`.
3. `switch`: `y = p_if(x_i)` if `x_j >= t` else `p_else(x_i)`.

Continuous templates (fitted by least squares / grid search):
`constant`, `linear` (1–2 variables), `quadratic` (one variable), `threshold_relu`
(one variable with grid knot), `interaction` (bilinear pair), `saturation`
(`a + b*tanh(x_i)`), `conditional_linear` (two branches split by a context threshold),
and one supplied `physics_friction` template (1-D Coulomb block dynamics).  The physics
template is enumerated alongside generic continuous templates for any two-input
continuous interface; physical variable roles are searched over both assignments and
are not supplied as labels.

**Important distinction:** M4 discovers rules *inside this supplied language*.  It does
not claim to invent a genuinely new representation.  Deterministic functions that cannot
be expressed in the language terminate in `OUTSIDE_HYPOTHESIS_LANGUAGE` /
`SEARCH_EXHAUSTED`; stochastic/latent-context targets must terminate in `UNIDENTIFIABLE`
or an explicit uncertain/inconclusive verdict rather than a false validated rule.

### 5. Investigation loop

1. **Initial observation and existing prediction:** reset passive batch; evaluate
   retrieved memory/prior hypotheses and the default constant predictor; record
   prediction mismatch/failure.
2. **Endogenous screening / candidate verification:** categorical variables are probed
   with controlled interventions and repeated to identify deterministic endogenous
   targets; rare collision false candidates are re-verified and rejected as exogenous.
   Continuous outputs are checked for input dependence; repeated identical controlled
   actions separate deterministic, stochastic and step-changing responses.
3. **Prior reuse (optional):** related prior hypotheses are adapted to current external
   observations using their public structure only; a quick independent validation can
   accept the target before full screening.  All other variables are still screened, so
   the agent is never told how many relationships exist.  Failed priors are rejected and
   retained.
4. **Competing executable hypotheses:** the generator enumerates all supported
   in-language hypotheses consistent with external observations.  Behaviourally
   duplicate candidates are merged; the remaining version space is explicit.
5. **Active selection:** a policy chooses a controlled experiment using entropy /
   expected information gain, pairwise disagreement, uncertainty, coverage/novelty,
   counterfactual difference or composite `adaptive`.  External observation filters the
   version space.  Repeated inconsistent evidence triggers regime-change or stochastic
   checks.
6. **Independent validation:** before acceptance, unseen interventions are run on a
   **fresh isolated environment process** with the same public scenario structure and a
   new sampling seed.  Only external validation observations can accept a relation; a
   post-validation current-environment stationarity probe catches nonstationary
   relations.  Errors are retained and can trigger rejection, revision or abstention.
7. **Final report / trace:** status, executable relations, dependency report, rejected
   explanations, validation reports and a complete investigation trace are produced.

### 6. Stages A–H and gates

- **A — Reference/isolation:** frozen M3 protocol hash preserved; M2.3 H reference
  library reproduction (individual/OOD/composition); checkpoints unchanged; complete
  isolation/leakage audit.
- **B — Genuine unexplained diagnosis:** controlled known/given-prior, genuinely novel
  in-language, outside-language and unidentifiable cases; precision/recall/false
  discovery and separation of `SEARCH_EXHAUSTED` from missing knowledge.
- **C — Discovery:** categorical (atomic/conjunction/switch/composition/misleading),
  numerical (linear/quadratic/threshold/interaction/saturation/conditional/misleading)
  and separately reported minimal physics; validations on unseen interventions and fresh
  environment instances.
- **D — Experiment efficiency:** controlled selection-policy benchmark plus full
  discovery adaptive-vs-random contrast; all policies record experiments, redundancy,
  predictions evaluated/compute and wall time.
- **E — Dependency/roles:** relevant-variable F1, irrelevant variables, directed edges,
  interactions, conditional dependencies, multi-intervention consistency, variable
  permutation/substitution invariance; no manual target-specific roles.
- **F — Validation/memory:** false-validation rate on outside/unidentifiable/changing
  episodes; independent verifier rejects wrong hypotheses; persistent memory lifecycle
  (`PROPOSED`, `UNDER_INVESTIGATION`, `REJECTED`, `INCONCLUSIVE`, `REVISED`,
  `VALIDATED`), rejection/contradiction retention, stale-memory override, deterministic
  checkpoint replay/resumption.
- **G — Knowledge reuse:** scratch, existing frozen-concept composition, related concept
  init, unrelated init control, previous experimental memory, related+persistent memory;
  target experiment reduction vs scratch, negative transfer reporting and frozen
  checkpoint integrity.
- **H — Open-ended episodes:** open-ended seeds spanning 0/1/multiple/composition/
  within-language/outside-language/unidentifiable/changing/misleading correlations;
  target count, identity, relevant variables and experiment sequence are not supplied;
  all runs bounded by budget.

### 7. Baselines

Strong baselines use only the public isolated interface: random experimentation,
exhaustive in-language hypothesis search, coverage exploration, conventional
uncertainty active learning, evolutionary symbolic regression (continuous schemas),
small MLP predictor with permutation importance (continuous schemas, paired across
seeds), relevant causal/dependency polynomial baseline (continuous schemas), and the
MeshConcept arms without memory, without reuse and complete investigator.  Discrete
categorical N/A entries are reported explicitly rather than replaced by deliberately
weak implementations.

### 8. Resources and reproducibility

- M4 budget: **8 GPU-hours**, tracked separately from M2/M3 via persistent
  `ResourceTracker` (`stages/resource_state.json`).
- CLI rejects `--max-hours > 8`; per-experiment/model/worker budgets enforced.
- `StageCache` gives resumable stage execution; CPU `--smoke` exercises every path with
  minimal compute and reports `SMOKE_ONLY`.
- Deterministic scenario seeds, spec fingerprints, protocol SHA-256, per-stage cache
  keys, paired model seeds and two independent confirmation seed families are recorded
  in `configs/meshconcept/m4_protocol_v1.json` and output manifests.

### 9. Known limitations

- Supplied language is finite; M4 is not open-ended representation invention.
- Synthetic worlds are small and controlled; statistical power is descriptive.
- Physics uses a simplified 1-D friction law; acceleration identifies mass and `mu*g`,
  while `mu` and `g` form an equivalence class.
- Previous experimental memory reuse is only beneficial when prior external
  observations remain compatible; negative transfer is reported honestly.
- No external LLM/cloud/paid API, no permanent autonomous concept creation, no M5, no
  merge to `main`.
