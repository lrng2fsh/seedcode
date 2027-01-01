# MeshConcept M5 — Progress, Formal Results and Decision

**Branch:** `research/meshconcept` (never merged to `main`; M6 not started)
**Formal decision:** **PROCEED**
**Frozen protocol:** `configs/meshconcept/m5_protocol_v1.json`, ID `meshconcept-m5-v1`,
SHA-256 `2fb27b69856b1a813b9281875854e2107c44fc9ddab20fd72c247f576f348802`
**Formal run commit:** `fd2192e7435cf63e41204739d1d65b51c78becd7` (clean working tree,
`git_dirty=false`)
**Formal compute:** `0.205951` GPU-hours on NVIDIA GeForce GTX 1060 (8 GPU-hour cap;
tracked separately from M2/M3/M4), wall 741.42 s, elapsed overhead 768.02 s
**Tests:** 383 passed in 600.76 s (369 pre-existing M2.1–M4 tests + 14 new M5 tests)
**Evidence archive:** `docs/evidence/meshconcept-m5/`

## 1. Starting state and M4 integrity audit

M5 started from M4 final evidence commit `3465723` (8/8 gates, 38/38 categorical, 52/52
numerical, 8/8 physics, 48/48 identifiable open-ended, F1 99.43%, false validation
0/174, 25.89% active-experiment savings, 30.93% related-reuse savings, 369 tests,
0.2027 GPU-h formal + 0.141 GPU-h aborted partial, `PROCEED`). M2.1–M4 code, protocols,
evidence and checkpoints were preserved unchanged; historical M3/M4 protocol hashes were
verified at Stage A (`b9253035…fed05`, `cc27f1e2…92bf98`).

**Mandatory audit of M4 commit `a7f9afd`:** commit `a7f9afd` hardened stochastic-target
abstention after an aborted partial M4 confirmation run on the frozen confirmation seeds;
the original partial run was not archived in the repository; its 0.141 GPU-h cost and
qualitative discrepancies (11/12 abstention correctness on `confirmation_1` stage F and
a stochastic direction defect on some categorical unidentifiable seeds) were disclosed in
M4 progress. Historical M4 evidence is unchanged and no silent revision was made.
**Independence conclusion: QUALIFIED, not a fully clean pre-registration.** M5
replicated the affected profiles on fresh untouched seeds (base `55_000_000`): **8/8
correct abstention/no-relation behavior, 0 false validations**
(`docs/evidence/meshconcept-m5/m4_integrity_audit.md`). M5 used disjoint fresh seed
families: development `60_000_000`, audit `70_000_000`, confirmation
`(120_000_000, 130_000_000)`; smoke used a dedicated low family
`(1_000_000, 3_000_000, 4_000_000, 5_000_000)`. Protocol and implementation were
committed (`fd2192e`) before the formal confirmation run.

## 2. Implementation delivered

New package `seedcode/meshconcept/m5/` (25 modules) implements:

- Heterogeneous concept interface, lifecycle/records, registry with persistent lazy
  artifact loading, snapshots, duplicate detection and SHA-256 integrity.
- Concept types: symbolic (M4/M5 executable), neural MLP, hybrid symbolic+residual,
  compositional DAG.
- Autonomous Concept Factory constructing competing candidates from public observations
  only, training/resource histories, accuracy-first representation selection within 2pp
  followed by MDL/Pareto with symbolic preference.
- Separate process-isolated `m5_compositional` worker/client/oracle with hidden typed
  nested-expression catalog; static/runtime isolation audits forbid agent hidden imports
  and reject hidden commands/keys.
- Typed mod-4 expression evaluator and deterministic library-first compositional
  synthesis with genetic fallback, public endogenous/relevance/grid/random exploration
  protocols, search cost tracking and out-of-language controls.
- Independent fresh-instance validation with budgeted external queries; automatic
  promotion checks, duplicate prevention, snapshots; quarantine/rollback with evidence
  and history preservation and controlled revision.
- Context-aware memory with GENERAL/CONTEXT_SPECIFIC/EPISODIC/HYPOTHETICAL/REJECTED
  types, hidden-free public context/dependence descriptors, compatibility filtering,
  persistent contradictions/rejections.
- Unified router with automatic descriptors/behavioral examples, M3 bridge, quarantine
  exclusion, integration cost accounting.
- Conceptual abstraction (frequent sequences/subexpressions/redundancies, benefit-gated
  proposals), lifelong sequential acquisition (retention, mixed tasks, monolithic replay
  baseline), expandable world model with explicit transition statuses and bounded
  internal planning, baselines and Stage A–J orchestration/reporting.
- CLI `seedcode mesh research-m5` with smoke/development/audit/confirmation/single-stage
  modes, resume-capable StageCache, persistent ResourceTracker, `--demo` and `--max-hours`
  cap; 14 new M5 tests covering interfaces, construction, selector, composition,
  abstraction, context memory/negative transfer, duplicates, validation, false promotion,
  registration, routing, frozen checkpoints, quarantine/rollback, sequential acquisition,
  mixed planning, internal/external evidence, isolation, resource accounting, protocol
  freeze/tamper, resumption, end-to-end CPU smoke and CUDA error.

## 3. Development screening and protocol freeze

Development screening on the development seed family (60M, CPU) selected the evidence-
driven MDL/Pareto representation policy, acquisition engine and context-memory policy;
its 8-scenario development summary had max automatic gap 0.000659 (within 2pp), candidate
types symbolic/neural/hybrid, selections SYMBOLIC 5 / NEURAL 2 / HYBRID 1, and was frozen
into `configs/meshconcept/m5_protocol_v1.json` before audit/confirmation. The protocol
contains all stage counts, suite seeds, evaluator-side scenario fingerprints, thresholds,
environment config and resource budget; content hash/fingerprint tamper checks pass and
split seed sets are pairwise disjoint. No protocol content changed after formal
confirmation.

## 4. Formal confirmation results (Gates A–J)

Formal command executed in a fresh output workspace from clean `fd2192e`:

```powershell
.venv\Scripts\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs\meshconcept\m5 --protocol configs\meshconcept\m5_protocol_v1.json
```

Result: `formal_protocol_run=true`, **decision `PROCEED`**, all 10 gates true.

| Gate | Result | Key formal numbers (two independent confirmation families) |
|---|---|---|
| A Reference/integrity/M4 audit | **PASS** | M3 reproduction 1.0 (>=0.90); checkpoints unchanged; isolation/leakage all 12 checks true; M4 audit QUALIFIED + 8/8 fresh-seed replication, 0 false validations; historical fingerprints preserved; memory persistent |
| B Autonomous acquisition | **PASS** | categorical 18/18 = 1.0 (>=0.85); numerical 28/28 = 1.0 (>=0.80, includes noisy); physics 4/4 = 1.0; downstream reuse 46/46 = 1.0 (>=0.85); 14/14 negative controls ABSTAINED, 0 concepts; no human identity/representation supplied |
| C Representation reliability | **PASS** | max auto gap to best fixed 0.017466 (<=0.02); types symbolic/neural/hybrid; selections SYMBOLIC 10 / HYBRID 4 / NEURAL 2; costs/complexity reported; no forced neural |
| D Compositional discovery | **PASS** | 20/20 novel compositions = 1.0 (>=0.75); 20/20 exact symbolic; held-out validation 100%; reusable abstractions accepted in both families (0.5 planning-step reduction, accuracy preserved); search cost total 3,152; 2/2 out-of-language symbolic failures reported |
| E Context memory | **PASS** | incompatible unfiltered degradation +126.3% mean (success 50%/0% vs scratch 100%) vs context-filtered 0.0% (<=5%); related-context savings +27.7% (29.4%/26.0%); contradictions/rejected preserved; hypothetical/episodic separated; identical-context savings -10.5% disclosed |
| F Safe promotion | **PASS** | false promotions 0/100 = 0.0 (<=0.05); unnecessary creation 0/2 = 0.0 (<=0.05); unidentifiable abstention correct; rollback/quarantine 2/2 all checks including snapshot restore, evidence/history, unrelated unchanged, revision supported |
| G Routing integration | **PASS** | new-concept routing 1.0 (>=0.90) both families; existing degradation 0.0 (<=0.02); checkpoints unchanged; integration cost reported (descriptor/index ~0.013–0.014 s, 52 route calls, mean 1.29/0.80 ms); mixed SYMBOLIC+HYBRID registry; quarantined excluded |
| H Lifelong acquisition | **PASS** | 25 opportunities (13+12); acquisition 1.0 (>=0.80); existing degradation 0.0 (<=0.02); mixed downstream 1.0 (>=0.85); registry 25 active, duplicates 0; historical final accuracy ~1.0 |
| I Architectural contribution | **PASS** | measurable reuse advantage vs 240 M4 rediscovery experiments; 12-entry baseline matrix (M4 rediscovery, fixed symbolic/neural/hybrid, monolithic neural accuracy 0.9445/success 0.667, replay 19,500 steps/5.304M examples/208.74 s accuracy 1.0, ablations, complete M5); honest symbolic-only/replay disclosures |
| J World model | **PASS** | both families: pre-acquisition UNKNOWN, post-acquisition multi-step correct, externally verified, counterfactual correct, planning succeeds, explicit uncertainty/failure, internal never independent evidence |

### Statistical summary

Descriptive means over paired seeds/scenarios: categorical acquisition 1.0 (n=18,
95% CI 1.0–1.0); numerical 1.0 (n=28, CI 1.0–1.0); physics 1.0 (n=4); compositional 1.0
(n=20); representation selected accuracy 0.87135 (n=16, CI 0.7575–0.9852, broad due to
outside-language approximations); lifelong acquisition 1.0 and mixed downstream 1.0
(n=25). Full CLI/CSV/JSON evidence and plots are in `docs/evidence/meshconcept-m5/`.

## 5. Failed/imperfect configurations and honest limitations

- No identifiable formal acquisition failed; all 46 identifiable Stage B cases completed
  acquisition and downstream reuse. All negative controls abstained with 0 concepts.
- 36 preserved entries in `failed_experiments.json`: 18 expected negative-control
  abstentions/safely non-promoted configurations grouped as incomplete/abstained, 15
  fixed-representation failures, 3 unfiltered-memory negative-transfer failures.
- **Context memory:** eliminates incompatible negative transfer (0.0% filtered vs +126.3%
  unfiltered degradation), related transfer saves ~27.7%; identical-context reuse was
  not uniformly cheaper (-10.5% mean savings due to M4 prior-prevalidation/screening
  overhead in one family) — disclosed, not hidden. Stage E sample sizes are small.
- **Representations:** fixed symbolic is near-exact on its 10 applicable in-language
  scenarios (accuracy 0.99998) and higher than automatic overall (0.87135 over 16
  scenarios) because automatic also handles noisy/outside-language cases where symbolic
  is unavailable; on noisy/outside-language deterministic relations neural/hybrid
  approximations were imperfect and safely rejected. Claims of neural necessity are not
  made for in-language tasks.
- **Replay baseline:** conventional shared-network full replay also retained 100%
  accuracy on the clean synthetic 25-task suite (at 19,500 training steps / 5.304M
  examples / 208.74 s); M5's measured lifelong advantage is persistent reuse,
  inspectable heterogeneous concepts, zero duplicate creations and lower retraining
  demand, not higher retention accuracy.
- **Abstraction:** measurable benefit is planning-step reduction (0.5) and reuse support;
  inference-cost reduction on the tiny 4-row microbenchmark was slightly negative
  (~-10%) and is reported.
- **World model / compositional search:** synthetic finite worlds, bounded expression
  and MLP capacities; compositional abstraction benchmark is small; no general
  intelligence, consciousness, open-ended invention or recursive self-improvement claim.
- **M4 audit:** same-seed M4 confirmation remains QUALIFIED; M5 used fresh disjoint
  families and committed protocol/implementation before formal confirmation.
- **Smoke:** dedicated low-seed CPU smoke reports `SMOKE_ONLY`; its Gate A/H false are
  expected compute/count-limited smoke artifacts (minimal M3 steps, 2 opportunities),
  not research results. Archived separately in `evidence/meshconcept-m5/smoke/`.
- No external LLM, cloud or paid API was used. No unrestricted self-modification,
  RSI or autonomous-agent loop exists.

## 6. Reproduction and archival

- Formal command, individual stage/audit/demo/smoke commands and test command are in
  `docs/evidence/meshconcept-m5/reproduction.md` and `docs/meshconcept/m5_protocol.md`.
- CLI demo (`--demo`, development seed 60002005 only) shows 0→1 concepts, candidates
  SYMBOLIC/NEURAL/HYBRID, selected SYMBOLIC, validation accuracy 1.0, downstream REUSED,
  existing artifacts unchanged; archived in `evidence/meshconcept-m5/demo/`.
- 12 complete sanitized acquisition traces (6 ACQUIRED, 3 ABSTAINED, 2 NO_PROMOTION/
  REJECTED, 1 ROLLED_BACK_QUARANTINED) are in `evidence/meshconcept-m5/traces/` and
  `acquisition_traces.json`; raw per-split stage outputs are in `raw_stages/`.
- Protocol/config/environment/dataset manifests, M4 audit, all stage artifacts, CSV,
  report, plots, statistics, failed experiments, resource accounting, commits and
  decision are archived under `docs/evidence/meshconcept-m5/`.
- Full regression suite: **383 passed** in 600.76 s. Formal resource usage:
  **0.205951 GPU-hours** (well under 8 GPU-hour M5 cap, tracked separately).
- M5 work is committed on `research/meshconcept`; **not merged to `main`**, and **M6 is
  not started**. A `PROCEED` outcome only recommends a separately reviewed M6
  (MeshWorld).
