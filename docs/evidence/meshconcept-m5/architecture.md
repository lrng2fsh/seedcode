# M5 Architecture Diagrams

## 1. End-to-end autonomous acquisition and knowledge-expansion architecture

```mermaid
flowchart TD
    A[Public schema / public observations only] --> B[Acquisition Loop]
    B --> C{Environment}
    C -->|categorical / numerical / physics| D[Process-isolated M4 worker/client]
    C -->|m5_compositional| E[Process-isolated M5 worker/client]
    D --> F[External observations]
    E --> F
    F --> G[Concept Factory]
    G --> G1[Symbolic M4/M5 executable concept]
    G --> G2[Compositional DAG]
    G --> G3[Neural MLP]
    G --> G4[Hybrid symbolic core + residual MLP]
    G1 --> H[Representation Selector: accuracy first, 2pp tolerance, MDL/Pareto, symbolic preference]
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I[Fresh isolated instance independent validation]
    I --> J[Promotion Manager: checks, duplicate prevention, pre-promotion snapshot]
    J -->|rejected/inconclusive| K[Preserved failure/rejection evidence]
    J -->|passes| L[ACTIVE concept in Unified Concept Registry]
    L --> M[Unified Router: auto descriptors + behavioral examples]
    L --> N[Context-Aware Memory: GENERAL/CONTEXT_SPECIFIC/EPISODIC/HYPOTHETICAL/REJECTED]
    L --> O[Abstraction Engine]
    L --> P[Expandable World Model]
    N --> B
    O --> B
    M --> Q[Downstream reuse / mixed planning]
    R[Rollback Manager] -->|contradiction| L
    S[Lifelong acquisitions 5/10/25/50/100] --> B
```

## 2. Evidence and isolation boundary

```mermaid
flowchart LR
    subgraph Hidden/Evaluator only
      HS[hidden_specs / environment_oracle]
      PR[protocol / experiments / report / research]
    end
    subgraph Public Agent boundary
      AL[acquisition_loop / concept_factory / selector / validation]
      RG[registry / router / context_memory / world_model]
    end
    subgraph Process-isolated workers
      W4[M4 worker: categorical/numerical/physics]
      W5[M5 worker: m5_compositional]
    end
    W4 -->|public observations only| AL
    W5 -->|public observations only| AL
    AL --> RG
    HS -->|fingerprints only in frozen protocol| PR
    PR -->|evaluation/oracles, never passed to agents| W4
    PR -->|evaluation/oracles, never passed to agents| W5
    AL -->|static audit forbids hidden imports| PR
```

Static agent import audit, runtime worker probes, forbidden-key scan, internal/external
evidence separation and M4 isolation preservation all passed (`isolation_audit.json`,
`audit_results.json`).

## 3. Lifecycle and safe promotion state machine

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED
    DISCOVERED --> CANDIDATE
    CANDIDATE --> VALIDATING
    VALIDATING --> REJECTED: failed checks / duplicate
    VALIDATING --> INCONCLUSIVE: missing independence/freshness
    VALIDATING --> APPROVED: all promotion checks pass
    APPROVED --> ACTIVE: registered with snapshot/artifact hash
    ACTIVE --> QUARANTINED: contradicting external evidence
    QUARANTINED --> REVISED: controlled revision
    REVISED --> VALIDATING: revalidation as new version
    ACTIVE --> DEPRECATED
    ACTIVE --> SUPERSEDED
```

Only `ACTIVE` concepts are executable/routable/plannable; quarantined/rejected knowledge
is retained with evidence and history, never silently deleted.
