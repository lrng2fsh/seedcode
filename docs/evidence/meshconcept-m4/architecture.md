# M4 Architecture

## 1. Process and module boundary

```mermaid
flowchart LR
  subgraph Agent["Agent process (public interface only)"]
    I[Investigator loop]
    HG[Hypothesis generator / executable specs]
    ED[Experiment designer<br/>random/coverage/disagreement/EIG/uncertainty/novelty/counterfactual/adaptive]
    DD[Dependency & permutation analysis]
    MEM[Scientific memory + resume checkpoints]
    VAL[Independent external validation]
    BASE[Strong baselines / ablations]
  end
  subgraph Worker["Isolated worker subprocess (hidden state)"]
    W[JSON-lines worker]
    HS[Hidden scenario spec generator]
    CW[Categorical SCM]
    NW[Numerical world]
    PW[1-D friction physics]
  end
  subgraph Evaluator["Evaluator / benchmark harness (separate, never injected into agent)"]
    OR[Oracle: hidden ground truth, validation grids, scoring]
    SU[Scenario suites / seed splits]
  end
  I -->|describe/reset/experiment<br/>public JSON lines| W
  HG --> I
  ED --> I
  I --> DD
  I --> MEM
  I --> VAL
  VAL -->|fresh worker instance| W
  BASE --> I
  W --> HS --> CW & NW & PW
  SU --> OR
  W -. hidden outcome .-> WE[Public Observation<br/>source=external]
  WE --> I
  OR -->|evaluator-only scoring| SU
```

Key properties:
- The parent agent process never imports hidden world/spec/oracle modules; static
  import audit and runtime whitelist probe enforce this.
- The worker owns hidden equations, parameters, latent relation sets, RNG state and
  baseline correlations.  Public descriptions expose only schema/bounds/budget.
- The evaluator/oracle independently builds hidden worlds to score semantic
  equivalence and to select structured transfer pairs; it never passes hidden truth
  into the agent.

## 2. Investigation data flow

```mermaid
flowchart TD
  A[Initial passive observations] --> B[Existing knowledge/prediction check]
  B --> C{Prediction satisfied?}
  C -->|yes, validated prior| D[Reuse target relation<br/>still screen other variables]
  C -->|failure / no prior| E[Endogenous / determinism screening]
  E --> F[Prior adaptation if related prior available]
  F --> G[Enumerate all in-language consistent candidates]
  G --> H{Behaviour classes > 1?}
  H -->|yes| I[Active experiment selection]
  I --> J[External observation]
  J --> G
  H -->|no| K[Independent fresh-env validation<br/>unseen actions]
  K -->|pass + stationarity| L[VALIDATED relation]
  K -->|mismatch| M[Regime-change / stochastic / search-exhaustion checks]
  M -->|change| N[CHANGING_CONDITIONS abstain]
  M -->|nondeterministic| O[UNIDENTIFIABLE abstain]
  M -->|deterministic outside language| P[OUTSIDE_HYPOTHESIS_LANGUAGE<br/>SEARCH_EXHAUSTED abstain]
  M -->|new data| G
  L --> Q[Scientific memory update]
  Q --> R[Trace + dependency report + validation report]
```

## 3. Supported statuses and lifecycle

- Result statuses: `VALIDATED`, `NO_RELATIONSHIP`, `OUTSIDE_HYPOTHESIS_LANGUAGE`,
  `UNIDENTIFIABLE` / `UNIDENTIFIABLE_STOCHASTIC`, `CHANGING_CONDITIONS`, `PARTIAL`,
  `INCONCLUSIVE`, `INCONCLUSIVE_BUDGET`, `IN_PROGRESS` (checkpointed).
- Scientific-memory hypothesis lifecycle: `PROPOSED`, `UNDER_INVESTIGATION`,
  `REJECTED`, `INCONCLUSIVE`, `REVISED`, `VALIDATED`.  Entries are append-only;
  rejections/contradictions are retained and stale validated entries are marked
  `REVISED` when contradicted.

## 4. M3/M2.3 preservation

M4 reuses M3 infrastructure for environment collection, persistent resource tracking,
stage caching and M3 reference-library reproduction (`seedcode.meshconcept.m3.*`,
`m23.*`, `m22.*`).  Historical protocols/configs and evidence are read-only; Stage A
verifies the M3 frozen protocol hash and M3 reference checkpoint integrity.
