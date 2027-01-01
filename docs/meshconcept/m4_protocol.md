# MeshConcept M4 — Frozen Protocol

## 1. Identity and freeze procedure

- Protocol id: `meshconcept-m4-v1`
- Frozen file: `configs/meshconcept/m4_protocol_v1.json`
- Schema: `meshconcept-m4-protocol-v1`
- Hash: SHA-256 of canonical protocol content, stored in `protocol_sha256` and verified
  on every load (`load_m4_protocol` / `verify_m4_fingerprints`); frozen value
  `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`.
- The protocol fixes stage counts, environment budgets, hypothesis language contract,
  thresholds, decision rule, paired seeds, independent split bases and scenario-suite /
  transfer-pair fingerprints **before** the audit and confirmation runs.
- `development` screening runs on the development seed family only and records the
  selected primary policy and threshold snapshot in `development_selection.json`; audit
  uses the separate audit seed family; final scoring uses two independent confirmation
  seed families. No confirmation data are used to select thresholds or policies.

## 2. Splits and seeds

- Paired model/policy seeds: `42, 43, 44, 45, 46`.
- Development seed base: `11_000_000` (screening only).
- Audit seed base: `22_000_000` (integrity/path validation only, not gate scoring).
- Confirmation seed bases: `33_000_000` and `44_000_000` (two independent environment
  families; all final gate metrics pool both).
- Search offsets within a split are separated so development, audit and both confirmation
  scenario-seed sets are disjoint (verified by protocol fingerprint tests).
- Scenario specs are a deterministic function of `(environment, scenario_seed)` hidden
  in the worker; the agent receives only opaque integer seed/public schema. The evaluator
  separately computes spec fingerprints in the frozen protocol.

## 3. Environment and budget configuration

| Environment | Public schema | Initial passive batch | Default active experiment budget |
|---|---|---:|---:|
| Categorical SCM | 8 categorical `v0..v7`, all manipulable | 24 | 240 |
| Numerical | 6 continuous inputs `x0..x5` ∈ [-2,2], 2 outputs `y0,y1` | 28 | 200 |
| Minimal physics | 2 continuous generic inputs `x0,x1`, output `y0` | 24 | 200 |

Worker process boundary is mandatory: hidden specs/equations/parameters/RNG/latent
variants exist only in the worker. Allowed agent commands are `describe`, `reset`,
`experiment`, `close`. Evaluator-only commands require a separate evaluator/oracle
context and are rejected by the normal worker.

## 4. Stage plan and counts

The exact per-stage profile counts are stored in `stage_counts` and the resolved
scenario seed lists in `fingerprints.splits`. In summary:

- **Gate B diagnosis:** known-solvable (categorical/numerical), genuinely novel
  in-language, outside-language, unidentifiable; expected labels `EXPLAINED`,
  `GENUINE_UNEXPLAINED`, `SEARCH_EXHAUSTED`, `UNIDENTIFIABLE`.
- **Gate C discovery:** 5 seeds each for categorical atomic/conjunction/switch plus
  composition/misleading; 4 seeds each for six numerical templates plus misleading; 4
  minimal-physics tasks reported separately.
- **Gate D selection:** controlled hypothesis-discrimination benchmark over 16 tasks,
  budget 20 experiments, all eight policies; plus full-discovery adaptive-vs-random
  paired contrast over categorical profiles.
- **Gate E permutation/dependency:** categorical and numerical identifiable scenarios
  re-run through a public variable-relabeling wrapper with a random bijection.
- **Gate F validation/memory:** outside/unidentifiable/changing abstention suite;
  memory lifecycle/persistence; deterministic checkpoint resume on a composition target;
  true-vs-wrong independent validation tests.
- **Gate G reuse:** paired source → structurally related target (parameter shift),
  unrelated concept control, previous same-relation experimental memory, and related +
  persistent memory; categorical atomic and numerical linear pairs.
- **Gate H open-ended:** categorical and numerical episodes covering in-language
  templates, composition, multiple relationships, misleading correlations, 0
  relationships, outside language, unidentifiable and changing conditions.  The agent is
  not told the number/identity of relationships, relevant variables or experiment
  sequence.

## 5. Frozen thresholds and decision rule

- Gate A: M3 reproduction ≥ 0.90; M3 frozen protocol preserved; M3 reference checkpoints
  unchanged; isolation/leakage audit pass.  Inconclusive diagnoses are allowed and
  reported separately.
- Gate B: genuine-unexplained precision ≥ 0.90, recall ≥ 0.80, false discovery on
  solvable known ≤ 0.05, search-exhaustion vs missing-knowledge distinction accuracy
  ≥ 0.80.
- Gate C: categorical discovery success ≥ 0.85; numerical ≥ 0.80; unseen-intervention
  and independent-instance validation required; physics reported separately; no hidden
  equation/label access.
- Gate D: ≥ 25% fewer total experiments than random at equivalent discovery accuracy
  (full-discovery paired contrast preferred; selection-policy comparison also reported);
  adaptive competitive with the strongest info-gain/disagreement/uncertainty baselines;
  total predictions/wall compute reported; advantage must not be random-only.
- Gate E: relevant-variable F1 ≥ 0.90; predictive success after variable permutation
  ≥ 0.85; no manual task-specific roles; unidentifiable abstention ≥ 0.80.
- Gate F: false validation rate ≤ 0.05; rejected hypotheses and contradictions retained;
  stale validated memory overridden by new external evidence; abstention correctness
  ≥ 0.75; independent verification rejects deliberately wrong hypotheses.
- Gate G: ≥ 20% fewer target discovery experiments with related prior knowledge vs
  scratch (cost reduction, target measurement; source+target cumulative reported too);
  frozen checkpoints unchanged; unrelated and existing-concept conventional controls
  compared; negative transfer reported.
- Gate H: ≥ 75% success on predefined identifiable open-ended episodes; no-relation
  episode correctness ≥ 0.80; no supplied identity/experiment sequence; all episodes
  within experiment budget.

Decision rule:
- `PROCEED` only if all Gates A–H pass under the frozen protocol.
- `BLOCKED` if isolation/leakage fails or essential confirmation data are missing.
- `PIVOT` if core discovery (C), reuse (G) and open-ended (H) fail together.
- `STOP` if no meaningful advantage survives fair comparison against strong baselines.
- `REVISE` if meaningful progress exists but some gates remain insufficient.

No merge into `main`; no M5; no automatic permanent concept creation; no external LLM,
cloud or paid API; maximum 8 GPU-hours.

## 6. Frozen language contract

Categorical primitive families: `const`, `add`, `neg`, `gate_inc`, `gate_dec`,
`gate_set`.  Templates: `atomic`, `conjunction_gated`, `switch`.

Continuous templates: `constant`, `linear`, `quadratic`, `threshold_relu`,
`interaction`, `saturation`, `conditional_linear`, `physics_friction`.

The supplied language is the complete in-language search space.  Outside-language
targets are not forced into a nearest wrong rule: after search exhaustion the agent
must emit `OUTSIDE_HYPOTHESIS_LANGUAGE` / `SEARCH_EXHAUSTED`.  No genuinely new
representation is claimed.

## 7. Reproduction commands

```powershell
# CPU smoke (minimal compute, all paths, decision SMOKE_ONLY)
.venv\Scripts\seedcode.exe mesh research-m4 --device cpu --smoke --output outputs/meshconcept/m4_smoke

# Formal confirmation (frozen protocol, CUDA, budget cap 8 GPU-hours)
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m4
```

Individual stages are supported by `--stage development|audit|confirmation|all` and
`scientific stages A-H` (`stage_a` … `stage_h`).  `--force` ignores the stage cache;
normal reruns resume completed cached stages.  All resource accounting is appended to
`stages/resource_state.json` under the separate M4 budget.
