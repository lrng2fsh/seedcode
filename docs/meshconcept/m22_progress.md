# MeshConcept M2.2 — Progress Report and Final Decision

## 1. Executive summary

- **Branch:** `research/meshconcept`. M2.1 is preserved unchanged (including its original
  pre-registered `PROCEED` and post-hoc `REVISE` history at commit `db227a7`); no work was
  merged into `main`.
- **Protocol:** `configs/meshconcept/m22_protocol_v1.json`, SHA-256
  `f9d1357e646db40e76c7b41cb360dcd89d7663f2d5ab5d8365de6f1241f48b03`, frozen and committed
  at `97c386b` before any formal confirmation run. Development seed `20271231`; confirmation
  dataset seeds `20280101`, `20280111`; paired model seeds `42, 43, 44, 45, 46` (10 paired
  runs per condition).
- **Formal confirmation:** completed on CUDA (NVIDIA GTX 1060 6GB), implementation commit
  `47ae31dd984b8bc8955739adcc684e57a2820ab6`, protocol-compliant. All A–F environments completed.
- **Recorded compute:** **6,293.5 s = 1.748 GPU-hours** of the 8.0 GPU-hour cap; 1,020,947
  training steps; 604,747,264 training examples; estimated FLOPs proxy 35.78 TFLOPs; peak
  CUDA allocated memory 25.38 MB. See §8 for disclosure of an aborted shell invocation.
- **Final decision: `REVISE`.**

| Gate | Hypothesis | Result | Reason |
|---|---|---|---|
| A — Environment A reproduction | M2.1 reproducibility with corrected budgets | **PASS** | All three arms 1.0 seq5/seq10 accuracy; FLOPs ratios 10.06 / 2.39 match references |
| B — Environment B efficiency | H1 computational efficiency | **FAIL** | >=2× FLOPs and >3× wall-clock advantage under matched examples, but mesh composition accuracy regressed 7.1 pp vs modular (threshold 1 pp) |
| C — Environment D continual | H2 acquisition without forgetting | **FAIL** | New accuracy 1.0, old degradation 0, checkpoints unchanged, cumulative FLOPs 0.062× replay; mixed old/new sequence 0.8987 vs 0.90 threshold |
| D — Environment B transfer | H3 transfer from related concepts | **PASS** | Related weight init reduces censored examples 40.5% vs scratch and 53.4% vs unrelated; 100% paired runs positive; old checkpoints bitwise unchanged |
| E — Environment C composition | H4 compositional knowledge | **FAIL** | Held-out mean 0.9248 (>=0.90), seq5 0.956; seq10 0.8907 (<0.90) and OOD 0.3707 (<0.80); strongest modular baseline 0.9935 |
| F — Environment F scaling | H5 sparse scalability | **PASS** | 100 concepts: individual 0.9993, composition 0.9210, active params constant 1,492, latency ratio 1.037×, oracle routing documented |

The decision is `REVISE` because at least one hypothesis has a meaningful signal (A, D, F pass;
B has strong matched-example compute/wall advantages; C almost passes) but not all essential
gates are satisfied. Frozen thresholds were not relaxed after seeing results.

## 2. Protocol freeze and development selection

Development screening (`outputs/meshconcept/m22/development_selection.json`, archived in
`docs/evidence/meshconcept-m22/`) used only dev dataset seed `20271231` and model seed `42`:

- Concept screening compared hidden 32/steps 100, hidden 24/steps 140, hidden 32/steps 160 with
  lr 0.01/0.01/0.005 (batch 1024, ReLU, 2 layers). All reached 1.0 mean test accuracy and
  100% mastery; hidden 24/steps 140 selected by lowest total estimated FLOPs.
- Dense baseline dev check: matched total 14,920 params; modular 14,910 params mastered at
  step 400; monolithic 14,972 params mastered at step 1,200 and test accuracy 0.99525.
- Transfer pilot tested 40 vs 80 fine-tuning steps. At 40 steps related init reduced censored
  examples only 20.0% vs random and 20.0% vs unrelated (below 25%); at 80 steps it reduced
  36.2% vs random and 50.7% vs unrelated. Frozen budget: 80 steps.
- Derived dense matched-example budget: `140 * 1024 * 10 / 512 = 2800` steps, matching
  1,433,600 expected examples for both mesh and joint baselines.

Frozen thresholds are in `configs/meshconcept/m22_protocol_v1.json` and `m22_protocol.md`.
Confirmation was loaded from the frozen JSON and dataset/suite fingerprints verified.

## 3. Environment A — M2.1 reproduction (Gate A: PASS)

10 paired runs (2 dataset seeds × 5 model seeds), corrected matched-example budgets (mesh 800
steps/concept at batch 256; monolithic/modular 8,000 steps each at batch 256):

| Arm | Individual acc | seq5/seq10 final-state acc | Est. training FLOPs | FLOPs ratio vs mesh | Train seconds |
|---|---:|---:|---:|---:|---:|
| Mesh | 1.0000 | 1.0000 | 24.54e9 | n/a | 25.27 |
| Monolithic matched examples | 1.0000 | 1.0000 | 246.85e9 | 10.0601 | 46.02 |
| Modular matched examples | 1.0000 | 1.0000 | 58.60e9 | 2.3882 | 175.77 |

All Gate A checks pass: seq5/seq10 accuracy >=0.98, absolute difference from M2.1 reference 1.0
is 0.0 (<=0.02), and FLOPs ratios are within 20% relative tolerance of M2.1 references 10.06
and 2.39. Environment A is a reproducibility bridge only, not a new M2.2 efficiency claim.

## 4. Environment B — matched-budget efficiency (Gate B: FAIL)

10 paired runs, matched total parameters (~14.9k; monolithic 14,972, modular 14,910, mesh
14,920 = 10 × 1,492), matched examples (1,433,600 total for mesh and each joint baseline),
full-budget training (no early stopping for the primary matched-example condition).
Mesh training wall includes per-model training/validation; test/OOD evaluation and checkpoint
I/O are excluded consistently.

| Arm | Individual acc | seq5/seq10 final-state acc | Total params | Active params/call | Est. FLOPs (matched-example budget) | Train seconds | Compute-to-mastery FLOPs | Mastered fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mesh (10 × independent) | 0.9997 ± 0.0011 | 0.9233 ± 0.0232 | 14,920 | 1,492 | 12.83e9 | 3.57 ± 0.25 | 5.92e9 ± 0.43e9 | 0.90 ± 0.32 |
| Monolithic | 0.9997 ± 0.0003 | 0.8725 ± 0.0154 | 14,972 | 14,972 | 128.78e9 | 18.64 ± 0.95 | 48.75e9 ± 6.21e9 | 1.00 |
| Modular (strongest conventional) | 1.0000 ± 0.0000 | 0.9940 ± 0.0060 | 14,910 | 3,219 | 27.69e9 | 11.81 ± 0.47 | 3.96e9 | 1.00 |
| Monolithic matched-FLOPs control | 0.3949 ± 0.0318 | n/a | — | — | 12.83e9 | 1.86 ± 0.09 | — | — |
| Modular matched-FLOPs control | 1.0000 ± 0.0000 | n/a | — | — | 12.84e9 | 5.57 ± 0.48 | — | — |

Pre-registered Gate B check outcomes:

- **FLOPs reduction vs modular (PASS):** modular/mesh = **2.1575×** (>=2.0); monolithic/mesh
  = 10.0349×. This is structural under matched examples (active parameter ratio).
- **Measured wall-clock efficiency (PASS):** modular/mesh = **3.3187×** (95% descriptive CI
  3.2532–3.3842); paired ratio >1 in all runs.
- **No material accuracy regression (FAIL):** mesh seq5/seq10 final-state accuracy 0.9233 vs
  modular 0.9940, a **−0.0707** difference (95% CI −0.0840 to −0.0574), far beyond the
  allowed 0.01 regression. Individual accuracy is essentially equal (0.9997 vs 1.0000), but
  multi-step composition accuracy is worse.
- **Paired seed consistency (FAIL):** 0/10 paired runs satisfy the combined FLOPs + wall +
  accuracy check because every run fails the accuracy check.
- **Independent dataset consistency (FAIL):** both datasets have mean accuracy_ok = 0.0;
  FLOPs ratio 2.1575 and wall ratios 3.3360 / 3.3013 pass individually.

Secondary compute-to-mastery observations (exploratory, not used to override the gate):
modular reaches mastery with fewer FLOPs (3.96e9 vs mesh 5.92e9; modular/mesh = 0.668), and
the matched-FLOPs modular control reaches individual accuracy 1.0 within mesh's matched-example
FLOPs budget. Thus H1 is supported only for matched-example training cost and wall-clock at
equal individual accuracy; it is not a blanket compute-to-mastery or compositional-accuracy
advantage. The pre-registered Gate B accuracy check is the binding failure.

## 5. Environment B — transfer from related concepts (Gate D: PASS)

Base 10-concept mesh trained, then 10 related concepts (same family, threshold 2) fine-tuned
for 80 steps at batch 1024; 10 paired runs. Censored values use 80 steps / 81,920 examples /
planned FLOPs when validation accuracy 0.99 is not reached; test data never drive mastery.

| Variant | Censored steps | Censored examples | Censored FLOPs | Mastered fraction | Test accuracy |
|---|---:|---:|---:|---:|---:|
| From scratch (Arm D) | 59.9 ± 3.0 | 61,286 ± 3,091 | 548.6e6 ± 27.7e6 | 0.54 ± 0.11 | 0.9829 ± 0.0023 |
| Related weight init (Arm F) | 35.6 ± 4.5 | 36,454 ± 4,578 | 326.3e6 ± 41.0e6 | 0.91 ± 0.11 | 0.9934 ± 0.0023 |
| Unrelated weight init control | 76.4 ± 1.1 | 78,234 ± 1,101 | 700.3e6 ± 9.9e6 | 0.11 ± 0.03 | 0.7916 ± 0.0120 |
| Related-teacher distillation | 80.0 ± 0.0 | 81,920 ± 0 | 977.8e6 ± 0 | 0.00 | 0.8745 ± 0.0120 |
| Unrelated-teacher distillation control | 80.0 ± 0.0 | 81,920 ± 0 | 977.8e6 ± 0 | 0.00 | 0.6579 ± 0.0219 |

- Related weight initialization reduces censored examples **40.52%** vs random init and
  **53.40%** vs unrelated-weight transfer, positive in **10/10** paired runs; old concept
  checkpoints are bitwise unchanged and old accuracy degradation is 0.0. Gate D passes via
  weight-initialization transfer only.
- Distillation does **not** satisfy Gate D: 0% mastered under the 80-step budget and worse
  censored examples than random init (−33.67% reduction); the soft teacher from the related
  old concept did not transfer better than direct weight initialization.
- Shared-encoder exploratory variant: new-concept accuracy **0.5161 ± 0.0458**, old-concept
  accuracy degradation **0.0** (frozen trunk and old heads restored exactly). It was not
  eligible for Gate D because no unrelated shared-encoder control was pre-registered.
- Old-knowledge preservation: all old hashes unchanged across all transfer variants.

## 6. Environment C — compositional knowledge (Gate E: FAIL)

Evaluated on the matched-example Environment B models (10 paired runs) on held-out suites:

| Arm | Held-out mean | seq5 | seq10 | seq15 | Unseen combos | Unseen initial | OOD initial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mesh | **0.9248 ± 0.0248** | 0.9560 | 0.8907 | 0.8830 | 0.9490 | 0.9453 | **0.3707 ± 0.0329** |
| Monolithic | 0.8736 ± 0.0191 | 0.9203 | 0.8247 | 0.7980 | 0.9160 | 0.9090 | 0.2463 ± 0.0410 |
| Modular (strongest baseline) | **0.9935 ± 0.0064** | 0.9963 | 0.9917 | 0.9870 | 0.9970 | 0.9953 | **0.9673 ± 0.0216** |
| Symbolic reference | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Pre-registered checks: held-out mean 0.9248 >=0.90 (pass); seq5 0.9560 >=0.90 (pass); **seq10
0.8907 <0.90 (fail)**; **OOD initial states 0.3707 <0.80 (fail)**. Strongest conventional
baseline is modular at 0.9935; mesh minus baseline = **−0.0687**. Symbolic execution is a
correctness reference and is not counted as a learned baseline.

Interpretation: short in-distribution composition is reasonably strong (seq5 0.956, unseen
combos/initial states ~0.95), but errors accumulate over longer sequences, final exact accuracy
drops below 0.90 at depth 10, and OOD initial states expose a large generalization gap
(0.37 vs modular 0.97). H4 is therefore not fully supported by the frozen gate. A likely
mechanism (exploratory) is state drift toward boundary/OOD states with multiple class-3
variables during multi-step rollouts; per-concept models were trained on ID states only and
independently; modular's shared trunk generalizes better across states. This was not tuned
after confirmation.

## 7. Environment D — continual acquisition (Gate C: FAIL)

Three sequential 10-concept stages (base → related → unrelated), matched per-concept examples
per stage; 10 paired runs:

| Arm | Old before | Old after s2 | Old after s3 | Stage3 new acc | Old degradation | Mixed s3 final-state acc | Cumulative FLOPs | Cumulative seconds | Old checkpoints unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mesh frozen | 0.9995 | 0.9995 | 0.9995 | **1.0000** | **0.0000** | **0.8987 ± 0.0199** | 17.52e9 | 5.12 | **yes** |
| Monolithic sequential | 0.9933 | 0.8296 | 0.5502 | 0.9945 | 0.4431 | 0.1223 | 154.84e9 | 14.4 | no |
| Monolithic replay | 0.9933 | 0.9984 | 0.9981 | 0.9953 | 0.0001 | 0.8563 | 282.09e9 | 16.7 | no |
| Modular sequential | 0.8967 | 0.5197 | 0.4606 | 0.4544 | 0.4361 | 0.0587 | 391.64e9 | 42.3 | no |
| Modular replay | 0.8967 | 0.9012 | 0.9005 | 0.4938 | 0.0004 | 0.1553 | 652.73e9 | 43.8 | no |

Pre-registered checks for the frozen mesh: new-concept accuracy 1.0000 >=0.95 (pass); old
degradation 0.0000 <=0.02 (pass); old checkpoints bitwise unchanged (pass); cumulative FLOPs
ratio 0.0621 vs best replay (monolithic replay; <=1.25, pass); **mixed old/new sequence
final-state accuracy 0.8987 <0.90 (fail, short by 0.0013)**. Mixed stage3 step accuracy is
0.9612, mixed stage2 final-state accuracy is 0.9160; error-boundary rate 0.0174. The miss is
narrow relative to seed variability (std 0.0199), but the threshold was frozen and is not
relaxed post-hoc. H2 therefore fails only on the mixed-sequence accuracy criterion; retention,
new acquisition, checkpoint integrity and cumulative compute all pass. Dense baselines are
not combinatorial baselines; their low accuracy in Environment D reflects sequential/replay
training under the frozen 25,000-parameter cap and dense architecture search (requested
44,760 total mesh params capped at <=25,000; recorded in architecture metadata).

## 8. Environment E — isolated complexity axes (exploratory, not gate-scored)

| Axis | Mesh clean acc | Monolithic clean acc | Modular clean acc | Mesh label acc | Bayes ceiling |
|---|---:|---:|---:|---:|---:|
| Context-dependent (+observable condition) | 0.9985 ± 0.0013 | 0.9911 | 0.9982 | 0.9985 | n/a |
| Distractor concepts (30 unrelated) | 0.9995 ± 0.0010 | 0.9933 | 0.6222 ± 0.0563 | 0.9995 | n/a |
| Partially observable (2 hidden vars) | 0.9100 ± 0.0010 | 0.8823 | 0.9079 | 0.9100 | **0.9098** |
| Stochastic transitions (20% wrong-class noise) | 0.9963 ± 0.0024 | 0.9790 | 0.9902 | 0.7917 ± 0.0023 | **0.8000** |

Axes are applied in isolation. Mesh is near the Bayes ceiling on the partially observable axis
(0.9100 vs ceiling 0.9098) and near the noisy-label ceiling (label accuracy 0.7917 vs 0.80);
all arms remain high on clean labels under noise. On distractors, dense baselines train all
40 concepts under the frozen per-model cap (requested 59,680 total params capped <=25,000),
while mesh trains only the 10 relevant concepts; modular drops to 0.6222, monolithic 0.9933,
mesh 0.9995. This is descriptive and does not override Gates B/C/E.

## 9. Environment F — scaling under bounded oracle routing (Gate F: PASS)

10 paired runs per concept count; fixed 5-transition sequence over concepts 0–4; bounded oracle
routing (direct concept-id lookup, no learned router); storage/loading measured from saved
per-concept checkpoints for one paired run per count.

| Concepts | Individual acc | Composition acc | Active params/step (fixed seq5) | Latency ms/seq5 | Total params | Train seconds | Storage bytes | Load one ms | Load all ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.9993 ± 0.0007 | 0.9040 ± 0.0099 | 1,492 | 0.1057 ± 0.0103 | 14,920 | 1.6 | 93,314 | 2.93 | 30.5 |
| 25 | 0.9991 ± 0.0006 | 0.9205 ± 0.0118 | 1,492 | 0.1061 ± 0.0059 | 37,300 | 3.9 | 233,299 | 2.99 | 66.8 |
| 50 | 0.9991 ± 0.0006 | 0.9195 ± 0.0089 | 1,492 | 0.1123 ± 0.0108 | 74,600 | 7.9 | 466,610 | 2.72 | 168.4 |
| 100 | 0.9993 ± 0.0003 | **0.9210 ± 0.0060** | **1,492** | **0.1096 ± 0.0058** | 149,200 | 15.9 | 933,224 | 2.77 | 266.1 |

Gate F checks: all counts present (pass); active params per step ratio 100/10 = **1.000**
(<=1.01, pass); measured latency ratio 100/10 = **1.037** (<=1.50, pass); individual accuracy
at 100 = 0.9993 >=0.90 and composition accuracy at 100 = 0.9210 >=0.90 (pass); oracle routing
limitation documented (pass). Oracle dict lookup ~0.000083 ms/step vs linear capability scan
~0.000139 ms/step at N=100 (microbenchmark; scan cost grows with N and is reported separately).
Storage grows linearly (~933 KB for 100 tiny models); loading all grows linearly (~266 ms).
H5 passes only under bounded oracle routing; no learned router was implemented (M3 deferred).

## 10. Statistical analysis, failed runs and integrity disclosures

- Paired descriptive analysis in `statistical_analysis.json` reports mean, sample std
  (ddof=1) and normal-approximation 95% CI across 10 paired runs; small-n and descriptive, not
  high-powered significance. Example: Environment B mesh−modular seq5/seq10 difference
  −0.0707 (95% CI −0.0840 to −0.0574); modular/mesh wall ratio 3.3187 (CI 3.2532–3.3842).
- `failed_experiments.json` preserves **58** entries: 45 transfer-variant/concept runs not
  fully mastered within the frozen 80-step budget, 7 Environment F concept runs not all
  mastered (individual accuracy nevertheless 0.9993), and 6 failed gate checks (Gate B 3,
  Gate C 1, Gate E 2). No failed run was silently discarded.
- **Disclosed aborted attempt:** the first formal confirmation invocation was killed by an
  operator shell timeout after 600 s during Environment A; SIGTERM prevented stage persistence,
  so that aborted wall-clock (~10 min) is not included in `resource_usage.json`. The retry
  reused no incomplete stage, and Environment A was re-run to completion from scratch.
  Including the aborted ~10 min, total wall compute is still ~1.9 h <8 h.
- Two implementation failures occurred before the successful Env B/C run and are visible in
  the evidence: (1) the first retry crashed immediately in Env B due to an undefined `base`
  reference in the matched-example budget line (recorded zero-second `m22_env_b_c` stage);
  (2) the next retry hit the frozen 25,000-parameter cap on the 30-concept shared-encoder
  model after 52.6 s of partial Env B/C compute (recorded in `resource_usage.json`). Fixes
  were committed (`7f8812d`, `47ae31d`); Env B/C was then rerun from scratch and the partial
  stage compute remains recorded in the budget. Environment A was not rerun after its
  successful completion.
- Environment B accuracy check uses seq5/seq10 composition accuracy (pre-registered). The
  individual-accuracy result is reported too; Gate B fails only because of the
  composition-accuracy regression. Compute-to-mastery and matched-FLOPs controls are
  reported separately and are not used to overwrite the frozen gate.
- Frozen per-model parameter cap (25,000) prevented exact matched-total-parameter baselines for
  30-concept (Env D) and 40-concept (Env E distractor) dense models; requested and capped
  counts are in architecture metadata and the limitation is noted in the report.

## 11. Decision and recommended follow-up

**Final decision: `REVISE`.**

Rationale: Gate A reproduces M2.1; Gate D demonstrates genuine related-concept transfer via
weight initialization (40.5% / 53.4% fewer examples to mastery vs random/unrelated controls)
with exact old-checkpoint preservation; Gate F demonstrates bounded active inference and
accuracy at 100 concepts under oracle routing. However H1's efficiency claim fails the
pre-registered compositional-accuracy non-regression check (mesh 0.9233 vs modular 0.9940 on
seq5/seq10), H2 misses the mixed-sequence threshold narrowly (0.8987 vs 0.90), and H4 fails
seq10 depth (0.8907 vs 0.90) and OOD initial states (0.3707 vs 0.80), with modular decisively
stronger on composition/OOD. The evidence therefore supports a narrowly defined follow-up
under a **new frozen protocol** rather than proceeding to M3:

1. Isolate compositional/OOD generalization of independent concept models under state drift
   and boundary-value states (e.g., controlled ID/boundary curriculum or per-concept
   calibration; matched-budget comparisons against modular), including depth 10 and OOD
   initial-state thresholds.
2. Re-test mixed old/new sequence retention with adequate power (more seeds/datasets) around
   the 0.90 threshold; do not relax the frozen threshold post-hoc.
3. Separate matched-example efficiency, matched-FLOPs efficiency and compute-to-mastery claims
   explicitly; treat individual vs compositional accuracy as distinct endpoints.

No M3, learned router, agent, RSI, or merge to `main` was started.

## 12. Deliverables, tests and reproduction

- Code: `seedcode/meshconcept/m22/{world,models,protocol,experiments,report,research}.py`,
  CLI `seedcode mesh research-m22` in `seedcode/meshconcept/cli.py`.
- Protocol/docs: `configs/meshconcept/m22_protocol_v1.json`,
  `docs/meshconcept/m22_protocol.md`, `docs/meshconcept/m22_spec.md`, this progress report.
- Evidence archive: `docs/evidence/meshconcept-m22/` contains protocol, environment,
  dataset manifest, development selection, per-environment JSONs, baseline comparison,
  statistical analysis, failed experiments (58 entries), learning curves, resource usage,
  confirmation results, results.csv, report.md and SVG plots. Large model checkpoints remain
  under ignored `outputs/meshconcept/m22/models/` and are not committed.
- Output workspace: `outputs/meshconcept/m22/` (formal run); `outputs/meshconcept/m22_smoke/`
  (CPU smoke, `SMOKE_ONLY`, not a research result).
- Tests: `tests/meshconcept/test_m22_research.py` covers dataset isolation, matched-budget
  accounting, checkpoint integrity, transfer controls, clipped shared-encoder retention,
  evaluation independence, resource-limit enforcement, scaling accounting, protocol freeze/
  tamper, smoke artifacts/resume and CUDA error handling. Full suite result: **332 passed**
  (including the M2.2 tests), final verification run recorded after the last code changes.
- Reproduction commands: see `docs/meshconcept/m22_protocol.md` and `report.md` §11.

**Stop after M2.2 and await independent review. Do not merge into `main`; do not start M3
automatically.**
