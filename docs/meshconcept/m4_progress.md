# MeshConcept M4 — Progress Report and Final Decision

## 1. Executive summary

- **Branch:** `research/meshconcept`. Historical M2.1–M2.3 and M3 implementations,
  protocols, evidence and frozen concept checkpoints are preserved unchanged. No merge
  into `main`, no M5, no permanent autonomous concept creation, no external LLM/cloud/
  paid API.
- **Frozen protocol:** `configs/meshconcept/m4_protocol_v1.json`, SHA-256
  `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`.  Frozen and committed
  (`a5952e5`) before the formal audit/confirmation. Development screening used seed base
  `11_000_000`, audit `22_000_000`, and two independent confirmation environment families
  `33_000_000` and `44_000_000`; paired model/policy seeds `42..46`.
- **Commits:** freeze + implementation `a5952e5`; stochastic-abstention hardening
  `a7f9afd` (formal confirmation ran under this commit); reporting-only fixes after the
  run `dabb2c2` (descriptive statistics for boolean success outcomes) and
  `efcc5f0` (render resolved device name).  Reporting fixes changed no protocol,
  threshold, data, model, cached stage results or resource measurements; re-assembly
  from cached stages produced the same gates/decision.  `environment.json` records
  `efcc5f0`.
- **Formal M4 compute:** reported in `resource_usage.json`: **729.9 s = 0.2027 GPU-hours**
  (8 h M4 budget tracked separately from historical M2/M3); 14,234 evaluation calls;
  5,640 training steps; 4,346,880 training examples; estimated FLOPs proxy 38.46 GFLOPs;
  peak CUDA allocated 18.26 MB on NVIDIA GTX 1060 6GB.  An earlier aborted partial
  confirmation attempt (before stochastic-abstention hardening) consumed a further
  ~507.5 s = 0.1410 GPU-hours; combined M4 GPU accounting is ~0.344 GPU-hours, far below
  the 8 h cap.  CPU smoke/development-screening time is separate and not GPU-counted.
- **Final decision: `PROCEED`** — all eight pre-registered gates A–H pass under the
  frozen protocol.  This recommends separately reviewed follow-up only; M4 does not
  merge or start M5 automatically.

| Gate | Result | Key observed evidence |
|---|---|---|
| A — Reference/isolation | **PASS** | Frozen M3 protocol hash preserved; M3 reference reproduction 1.000; M3 reference checkpoints unchanged; complete isolation/leakage audit pass |
| B — Unexplained diagnosis | **PASS** | 56 cases: genuine precision 1.000, recall 1.000, false discovery on known-solvable 0.000; search-exhaustion vs missing-knowledge accuracy 1.000; labels `EXPLAINED` 16/16, `GENUINE_UNEXPLAINED` 20/20, `SEARCH_EXHAUSTED` 12/12, `UNIDENTIFIABLE` 8/8 |
| C — Relationship discovery | **PASS** | Categorical 38/38 (1.000); numerical 52/52 (1.000); physics separately 8/8 (1.000); all validated relations passed unseen-intervention fresh-instance validation; no hidden access |
| D — Experiment efficiency | **PASS** | Full-discovery adaptive vs random: 25.89% fewer experiments on both-success pairs (threshold ≥25%); adaptive success 0.9167 vs random 0.8333; controlled selection benchmark adaptive 2.00 exp (tied best with EIG/disagreement/uncertainty; random 2.56, coverage 3.19); compute/wall recorded |
| E — Dependency/roles | **PASS** | Relevant-variable F1 0.9943 (≥0.90); permutation predictive success 1.000 (26 scenarios; threshold ≥0.85); unidentifiable abstention 1.000 (20 cases pooled); interactions 35, conditional instances 27, multi-intervention accuracy 1.000; no manual task-specific roles |
| F — Validation/memory | **PASS** | False validation 0/174 pooled cases (0.000 ≤0.05); abstention correctness 1.000; independent verification rejects wrong hypotheses; rejected entries/contradictions retained; stale validated memory overridden by new evidence; deterministic checkpoint replay/resume matches uninterrupted result with no duplicate evidence IDs |
| G — Knowledge reuse | **PASS** | 16 transfer pairs: related concept init 30.93% fewer target discovery experiments vs scratch (scratch 32.94 → related 22.75; threshold ≥20%); frozen M3 reference checkpoints 21/21 intact; unrelated and existing-composition controls reported; negative transfer reported honestly |
| H — Open-ended episodes | **PASS** | 68 episodes; identifiable success 48/48 (1.000, threshold ≥0.75); no-missing-relationship correctness 8/8; abstention/unidentifiable/changing success 12/12; all-episode success 1.000; within budget (max 120 total queries); no identity/sequence supplied |

## 2. Development screening and protocol freeze

Development screening ran only on the development seed family and selected the composite
`adaptive` experiment-selection policy.  In the controlled 16-task selection benchmark
on development (budget 20): adaptive mean experiments 2.00, success 1.00; expected
information gain 2.00/1.00; max-disagreement 2.00/1.00; uncertainty 2.00/1.00;
counterfactual 2.19/1.00; coverage 3.19/1.00; novelty 2.88/1.00; random 2.56/1.00.
The selection threshold snapshot and policy comparison are archived in
`development_selection.json`.  All thresholds were frozen before audit/confirmation and
were not changed after seeing confirmation data.

## 3. Stage A — Reference reproduction and isolation

- Loaded frozen M3 protocol (`b9253035…fed05`), verified its fingerprint and preserved
  hash; no historical M3/M2 files modified.
- Built a fresh 10-concept M2.3 H-architecture reference library and reproduced M3
  Stage A evaluation: individual test-ID accuracy 1.000, seq5/seq10/OOD-initial 1.000;
  min reproduction accuracy **1.000** (threshold 0.90); all reference checkpoints
  unchanged during/after reproduction.  Inconclusive outcomes are allowed and reported
  separately in diagnosis/validation stages.
- Isolation/leakage audit passed: static AST import audit of all agent modules (no
  hidden worker/spec/world/evaluator imports), runtime normal-worker whitelist probe
  (`ground_truth`/hidden commands rejected, generic invalid/budget errors), recursive
  public-payload hidden-key scan, agent client no hidden spec attribute, separate worker
  PID, and separate evaluator oracle.  Hidden equations/parameters/latent sets/RNG and
  ground truth remain in worker/evaluator only.

## 4. Stage B — Genuine unexplained diagnosis (Gate B: PASS)

56 controlled cases across two confirmation families:
- Known-solvable with valid prior: 16/16 `EXPLAINED` (no unnecessary knowledge-gap
  claim).
- Genuinely novel in-language relation with mismatching prior: 20/20
  `GENUINE_UNEXPLAINED` (precision 1.000, recall 1.000).
- Deterministic outside-language relation with mismatching prior: 12/12
  `SEARCH_EXHAUSTED` — explicitly distinguished from missing in-language knowledge.
- Unidentifiable latent-context relation: 8/8 `UNIDENTIFIABLE` (never falsely validated
  or collapsed into search exhaustion).
- False discovery rate on solvable known cases: **0.000** (threshold ≤0.05);
  search-exhaustion vs missing-knowledge accuracy **1.000**.

## 5. Stage C — Relationship discovery (Gate C: PASS)

Two independent confirmation families, 98 discovery cases:

| Domain | n | Success | Notes |
|---|---:|---:|---|
| Categorical | 38 | **1.000** | atomic 10/10, conjunction 10/10, switch 10/10, composition 4/4, misleading correlation 4/4 |
| Numerical | 52 | **1.000** | linear 8/8, quadratic 8/8, threshold-ReLU 8/8, interaction 8/8, saturation 8/8, conditional-linear 8/8, misleading correlation 4/4 |
| Minimal physics (separate) | 8 | **1.000** | physics template selected for all; mass and `mu*g` product relative errors ≤0.0014; `(mu,g)` equivalence class reported |

- Discovery success requires exact target/output set match and semantic equivalence on
  a held-out validation grid plus passed independent validation; not merely training
  fit. Relevant-variable F1 across categorical/numerical discoveries was 0.9966
  (one conjunction case had an extra irrelevant variable in its relation representation
  while still behaviorally equivalent, lowering that case's F1).
- Every validated relation passed unseen-intervention validation on a **fresh isolated
  environment instance** with the same public scenario structure and a new sampling
  seed (main validation evidence is external only). Categorical/numerical/physics
  validation passed for all validated cases; no hidden equations or labels were
  supplied to the agent.
- Physics is reported separately and not merged into the numerical gate threshold.  The
  generic continuous generator enumerates the friction template alongside equation
  templates and searches both public variable-role assignments without semantic role
  names.

## 6. Stage D — Experiment efficiency (Gate D: PASS)

- **Full-discovery adaptive-vs-random paired contrast:** 12 categorical scenarios
  (atomic/conjunction/switch across two confirmation families). Adaptive success 0.9167,
  random success 0.8333; on pairs where both succeeded mean experiment reduction
  **25.89%** (threshold ≥25%).  Both policies used the same investigator, hypothesis
  generator, validation and budget; only experiment selection differed.  Random
  failed/ran to budget on harder scenarios while adaptive stayed within budget.
- **Controlled selection-policy benchmark (16 tasks, budget 20):**

| Policy | Mean experiments | Success | Redundant actions | Predictions evaluated | Wall s |
|---|---:|---:|---:|---:|---:|
| Adaptive | 2.00 | 1.00 | 0.00 | 10.06 | 0.144 |
| Expected information gain | 2.00 | 1.00 | 0.00 | 10.06 | 0.136 |
| Max disagreement | 2.00 | 1.00 | 0.00 | 10.06 | 0.134 |
| Uncertainty | 2.00 | 1.00 | 0.00 | 10.06 | 0.147 |
| Counterfactual | 2.19 | 1.00 | 0.00 | 12.00 | 0.179 |
| Coverage | 3.19 | 1.00 | 0.94 | 13.69 | 0.208 |
| Novelty | 2.88 | 1.00 | 0.69 | 13.06 | 0.189 |
| Random | 2.56 | 1.00 | 0.38 | 12.44 | 0.005 |

Adaptive is competitive with the strongest information-gain/disagreement/uncertainty
baselines; the Gate D advantage is not merely versus random.  Note: in this controlled
benchmark adaptive's reduction vs random is 21.95% (<25%); the pre-registered Gate D
metric uses the full-discovery paired contrast (25.89%) where selection affects actual
experiment cost.  Both are reported transparently.

## 7. Stage D/E — Dependency, roles and invariants (Gate E: PASS)

- Relevant-variable F1 mean **0.9943** (threshold ≥0.90) across discovery and
  permutation scenarios; factor-level relevant/irrelevant variable recovery, directed
  input→output edges, 35 interaction relations, 27 conditional-relation instances and
  1.000 multi-intervention consistency (n=98 dependency reports).
- **Variable-permutation robustness:** 26 categorical/numerical scenarios re-run
  end-to-end through a public relabeling wrapper with a random variable-name bijection;
  recovered relations mapped back by the inverse bijection achieved **1.000** predictive
  success and 1.000 relevant-variable F1 (threshold ≥0.85).  Syntactic permutation
  equivariance also holds for every discovered relation.
- **No manually supplied task-specific roles:** public interfaces use generic variable
  identifiers; categorical targets/parents are discovered from interventions; physics
  searches both role assignments; reports record
  `manual_task_specific_roles_supplied=false`.
- **Unidentifiable handling:** 20/20 pooled unidentifiable/outside/changing cases handled
  correctly (1.000; threshold ≥0.80); outside deterministic structure →
  `OUTSIDE_HYPOTHESIS_LANGUAGE`/`SEARCH_EXHAUSTED`; latent stochastic mixture →
  `UNIDENTIFIABLE`; deterministic regime switch → `CHANGING_CONDITIONS`.

## 8. Stage E — Internal simulation vs external evidence

All separation checks passed: internal `SimulatedPrediction` has `source="internal"`,
is stored separately and rejected by the external evidence store; external observations
carry `source="external"` only; independent validation uses fresh environment instances
and external observations; no provenance violations across confirmation results.
Total external observations and internal predictions are reported separately in
`internal_simulation.json`.

## 9. Stage F — Memory, resumption and validation (Gate F: PASS)

- **False validation:** 0/174 pooled unique validation/abstention/permutation cases
  (rate **0.000** ≤0.05); independent verification rejects deliberately wrong
  hypotheses while accepting true ones; abstention correctness 1.000.
- **Scientific memory lifecycle:** all six states observed
  (`PROPOSED`, `UNDER_INVESTIGATION`, `REJECTED`, `INCONCLUSIVE`, `REVISED`,
  `VALIDATED`); rejected entry and its contradiction retained; stale validated entry
  overridden to `REVISED` with recorded contradiction after new external evidence;
  revision subsequently validated; persistent reload preserved entries and external
  prior observations; non-external observations rejected from prior memory.
- **Resumable investigation:** categorical composition investigation stopped after one
  target (`IN_PROGRESS`), persisted checkpoint; fresh process resumed by deterministic
  replay of main actions, completed `VALIDATED` with the same two relation expressions
  as an uninterrupted run, and produced no duplicate evidence observation IDs.
- **Validation semantics:** acceptance requires behaviorally unique/consistent
  hypotheses plus fresh-instance external validation.  Failed prior/competitor
  validation attempts are retained in traces but do not poison the final accepted
  relation's validation status.

## 10. Stage G — Knowledge reuse (Gate G: PASS)

16 paired source→related-target/control episodes (categorical atomic and numerical
linear relations, two independent confirmation families):

| Variant | Mean target experiments | Reduction vs scratch | Success rate |
|---|---:|---:|---:|
| Scratch | 32.94 | — | 0.9375 |
| Related concept init | **22.75** | **+30.93%** | 1.0000 |
| Unrelated concept init (control) | 33.44 | −1.52% | 0.9375 |
| Existing frozen-concept composition | 32.31 | +1.90% | 0.9375 |
| Related + persistent memory | 41.00 | −24.48% | 0.7500 |
| Previous experimental memory (same-relation clone) | — | +5.23% vs same-relation scratch | 1.0000 |

- Related prior hypotheses were adapted from public executable specs and validated
  before full screening; all other variables were still screened so the agent was never
  told the number of hidden relationships.  Related initialization achieved **30.93%**
  fewer target discovery experiments than scratch (threshold ≥20%).
- Unrelated priors and conventional existing-concept composition were compared as
  controls; unrelated priors produced negative transfer in 2/16 pairs.
- Related+persistent memory was a deliberately demanding arm (prior external
  observations came from parameter-shifted source environments and often conflicted);
  incompatible prior observations were discarded and the arm showed negative transfer
  in 4/16 pairs with 0.75 success — reported honestly rather than hidden.  Previous
  experimental memory on an exactly compatible same-relation clone gave a modest 5.23%
  savings, showing observation-only reuse is weaker than executable hypothesis reuse.
- Frozen checkpoint integrity: M3 reference library manifest (21 files) unchanged before
  and after Stage G knowledge reuse.

## 11. Stage H — Open-ended episodes (Gate H: PASS)

68 open-ended episodes across categorical and numerical worlds, two independent
confirmation families:
- Identifiable episodes: 48/48 success (**1.000** ≥0.75 threshold), spanning
  atomic/conjunction/switch, composition chains, multiple independent relationships,
  misleading passive correlations and all six identifiable numerical templates.
- No-missing-relationship episodes: 8/8 correctly `NO_RELATIONSHIP` with no false
  validated relation.
- Abstention episodes: 12/12 success across outside-language, unidentifiable latent
  mixture and changing conditions (2 per family for outside/identifiable; all correct).
- All-episode success 1.000; all runs within budget (maximum total main+validation
  queries 120, categorical budget 240 / continuous budget 200).  No hidden target
  identity, relevant variables, relationship count or experiment sequence was supplied.
- Uncertainty calibration: 368 scored cases, ECE **0.0335**, mean confidence 0.958,
  mean accuracy 0.981; low-confidence bin (0.60–0.80) contained 3 failed/partial cases
  (accuracy 0.0), high-confidence bin 0.99 accuracy.

## 12. Baselines and failures

- Strong baseline comparison includes random experimentation, exhaustive in-language
  hypothesis search, coverage exploration, conventional uncertainty active learning,
  evolutionary symbolic regression, small neural predictor (paired across five seeds),
  relevant causal/dependency polynomial baseline, and MeshConcept arms without memory,
  without reuse and complete investigator.  Continuous-only baselines report explicit
  categorical N/A rather than weak substitutes.  Full table: `docs/evidence/
  meshconcept-m4/baselines.md` / `baseline_comparison.json`.
- In the small standard baseline scenario subset, several policy arms tie because the
  selected scenario seeds are already uniquely determined by passive data plus
  validation; the separate full-discovery contrast and controlled selection benchmark
  (`experiment_selection.json`) provide the discriminating efficiency comparison.
  Continuous baselines: symbolic regression predictive success 0.20 (5 scenarios;
  variable F1 1.00), neural predictor predictive success 0.00 (9 runs; variable F1
  1.00, 16 extra experiments, 32-param MLP), dependency polynomial baseline 0.40
  predictive success (F1 0.90); these are preserved as imperfect baseline results.
- `failed_experiments.json` preserves **22** failed/imperfect configurations: failed
  scoring cases, non-optimal selection policies, negative-transfer arms and baseline
  failures.  No aborted/failed attempt was silently dropped.

## 13. Decision, interpretation and limitations

**Final decision: `PROCEED`.**  All pre-registered Gates A–H pass under the frozen
protocol.  Recommendation is limited to a separately reviewed follow-up; M4 is not
merged into `main` and M5 is not started.

Limitations and disclosures:
- Discoveries are **inside the declared finite hypothesis language** (three categorical
  templates over a primitive bank, seven continuous templates + one supplied friction
  template).  No genuinely new representation is claimed; outside-language structure
  must abstain (`OUTSIDE_HYPOTHESIS_LANGUAGE` / `SEARCH_EXHAUSTED`).
- Synthetic worlds are small/controlled; 38 categorical, 52 numerical, 8 physics and
  68 open-ended confirmation episodes are descriptive, not high-powered population
  estimates.
- Gate D full-discovery reduction (25.89%) is close to the 25% threshold; controlled
  selection benchmark reduction vs random is 21.95% while adaptive ties the strongest
  deterministic active baselines.  Random failed/ran to budget on some full-discovery
  cases (success 0.833 vs adaptive 0.917); the 25.89% is computed on pairs where both
  succeeded as pre-registered.
- Related+memory negative transfer and the modest previous-experimental-memory savings
  are reported as negative results; the Gate G claim rests on related executable
  hypothesis reuse (30.93%).
- Physics identifies mass and `mu*g` product separately but not `mu` and `g`
  individually (equivalence class); reported separately from numerical gate.
- Reporting-only fixes after formal confirmation (`dabb2c2` boolean success statistics,
  `efcc5f0` resolved device label) and an aborted partial confirmation run
  (~0.141 GPU-h) are disclosed transparently; no protocol/threshold/data/model/cached
  stage results changed and re-assembly from cached stages reproduced all gates and
  `PROCEED`.
- No external LLM/cloud/paid API, no permanent autonomous concept creation, no M5, no
  merge to `main`.

## 14. Deliverables, tests and reproduction

- Code: `seedcode/meshconcept/m4/` (`environments/{isolation,worker,hidden_specs,
  categorical,numerical,physics,stochastic,oracle}.py`, `observation.py`, `evidence.py`,
  `internal_simulation.py`, `hypothesis_language.py`, `hypotheses.py`,
  `hypothesis_generator.py`, `experiment_designer.py`, `dependency_discovery.py`,
  `scientific_memory.py`, `validation.py`, `knowledge_reuse.py`, `investigator.py`,
  `baselines.py`, `benchmarks.py`, `protocol.py`, `experiments.py`, `research.py`,
  `report.py`, `audit.py`); CLI `seedcode mesh research-m4` (stages
  `development|audit|confirmation|all|stage_a..stage_h`, `--smoke`, `--force`,
  `--max-hours` capped at 8).
- Docs/config: `docs/meshconcept/m4_spec.md`, `m4_protocol.md`, this progress report;
  `configs/meshconcept/m4_protocol_v1.json`.
- Evidence: `docs/evidence/meshconcept-m4/` includes architecture diagrams (Mermaid),
  environment specs, isolation audit, hypothesis representation, experiment selection,
  discovery, dependency recovery, memory, internal simulation, knowledge reuse,
  open-ended results, baselines, efficiency curves, false discovery, uncertainty
  calibration, resource usage, failed experiments, frozen protocol, reproduction,
  commit hashes, final decision, **8 complete investigation traces** (4 successful:
  categorical switch, conjunction, numerical linear, physics; 4 unsuccessful/abstention:
  outside-language, unidentifiable, changing, no-relation) in `traces/` and
  `investigation_traces.json`, all copied JSON/CSV/plots/report/scientific memory.
- Tests: `tests/meshconcept/test_m4_research.py` covers environment isolation/static +
  runtime hidden leakage, interventions/budgets/process boundary, executable hypothesis
  generation/competing evaluation, numeric/physics template/equivalence, experiment
  policies/selection comparison, internal vs external separation, dependency/
  permutation/multi-intervention, categorical/numerical/physics discovery with
  independent validation, outside/unidentifiable/changing abstention, wrong-hypothesis
  rejection and false-validation scoring, persistent memory lifecycle/rejected/stale
  override/prior observations, deterministic checkpoint resume, diagnosis labels,
  related savings/controls/negative transfer, budget/compute/resource limits, protocol
  freeze/fingerprint disjoint splits/tamper, scoring/calibration/failed-experiment
  helpers, and end-to-end CPU smoke/cached resume/CUDA error.  Final complete regression
  suite: **369 passed in 510.75 s (8 min 30 s)** on final code after the reporting-only
  fixes (352 historical tests + 17 new M4 tests).

## 15. Reproduction

```powershell
# CPU smoke (minimal compute, all paths, decision SMOKE_ONLY)
.venv\Scripts\seedcode.exe mesh research-m4 --device cpu --smoke --output outputs/meshconcept/m4_smoke

# Formal frozen-protocol confirmation (CUDA, max 8 GPU-hours)
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m4
```

Individual protocol stages `development`, `audit`, `confirmation` and scientific stages
`stage_a` … `stage_h` are supported; cached stages resume automatically.

**Stop after M4 and await independent review. Do not merge into `main`; do not start M5
automatically.**
