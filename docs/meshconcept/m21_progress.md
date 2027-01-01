# MeshConcept M2.1 — progress, formal results and handoff

Status: **M2.1 complete (Stages A–G + post-hoc fairness qualification).**
Final research decision: **REVISE** (the frozen pre-registered rule output `PROCEED`, but the
post-hoc matched-training-examples diagnostic shows that the pre-registered concept-sequence
accuracy advantage was a comparator training-budget confound; see
[post-hoc qualification](m21_post_hoc_qualification.md)). **M3 learned routing was not
implemented or started. Do not merge into `main`.**

- Branch: `research/meshconcept` (not merged)
- Frozen protocol: `configs/meshconcept/m21_protocol_v1.json`,
  SHA-256 `238b84eee7e568f5e562c619e452a99972c31b1e882b47a36305f4c8936583fa`;
  human-readable [m21_protocol.md](m21_protocol.md)
- Formal run workspace (gitignored): `outputs/meshconcept/m21/`
- Compact committed evidence: [`docs/evidence/meshconcept-m21/`](../evidence/meshconcept-m21/)
- Phase 1 evidence preserved unchanged: [`docs/evidence/meshconcept-v01/`](../evidence/meshconcept-v01/)
- Implementation commit recorded by the formal confirmation run:
  `2c92f5991e94fb004dd83afdd768d0cdd0626593` (M2.1 implementation `c584c4e`, protocol freeze
  `2c92f59`); post-hoc diagnostic and report fixes were added after the confirmation run and
  are documented in the post-hoc addendum.

## Environment, tests and compute

- Environment: Windows, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118 (CUDA 11.8), NVIDIA
  GeForce GTX 1060 6 GB; device `cuda` for the formal run.
- Tests on final code: `python -m pytest tests/meshconcept -q` → **54 passed**;
  `python -m pytest tests -q` → **322 passed in 170.84 s** (268 pre-existing SeedCode
  regression tests + 54 MeshConcept tests, including CPU/CUDA smoke tests when available).
- CPU smoke mode: `seedcode mesh research-m21 --device cpu --max-hours 1 --output
  outputs/meshconcept/m21_smoke --smoke` exercises all stages with minimal compute and yields
  `SMOKE_ONLY` (not a research decision).
- **Actual recorded compute usage** (`resource_usage.json`, including development screening,
  the Stage A reproduction, confirmation and the post-hoc diagnostic; failed dev attempt
  included): wall **6055.7 s (1.68 GPU-hours)** of the 8-hour budget; training steps
  **1,280,600**; training examples **330,393,600**; estimated FLOPs proxy
  **8.286 × 10¹²**; peak CUDA allocated **27.2 MB**; budget max 8.0 h, max parameters/model
  25,000. Largest stages: post-hoc matched-example diagnostic 2320.9 s, G concept 1146.2 s,
  E domain confirmation 740.9 s, C representation confirmation 481.6 s, Stage A reproduction
  415.5 s.
- Formal benchmark command (reproducible; protocol defaults):
  `seedcode mesh research-m21 --device cuda --max-hours 8 --output outputs/meshconcept/m21 --stage all`
  (development screening was run first with `--stage development`; protocol was frozen and
  committed before confirmation data were generated/evaluated).
- CLI commands added: `seedcode mesh diagnose`, `representation-sweep`, `capacity-sweep`,
  `propagation-test`, `concept-test`, `confirm`, `research-m21`.
- Stage cache (`stages/stage_state.json`) makes every stage resumable; `--force` reruns.
  Requesting CUDA when unavailable exits with code 2 and a clear error (tested). No external
  LLM, database, distributed infrastructure, M3 routing, agents, RSI, JEPA, full NCM or
  large-scale allocation was added.

## Stage A — Phase 1 seed-42 reproduction

- Re-ran the existing Phase 1 benchmark for seed 42 in a separate workspace
  (`outputs/meshconcept/m21/phase1_reproduction`); existing `outputs/meshconcept/v01` was not
  overwritten. Runtime 414.9 s; implementation commit `c584c4eb…`.
- Compared all seed-42 mesh metrics with `docs/evidence/meshconcept-v01/summary.json`:
  **within tolerance (1e-6), max absolute difference 1.1e-16, no discrepancies**
  (add/sub 1.0000, primitive test exact 0.8124, held-out comp 0.3778, primitive extrapolation
  0.4958, mul 0.0180, M1 0.2379, retention 1.0/combined 0.43).
- Checkpoint tensor-state hashes match the recorded formal run for **10/10** primitives;
  weights-file byte hashes match 8/10 (two safetensors files differ in header/serialization
  bytes while tensor content is identical); manifest hashes include timestamps and are not
  compared.
- Environment/protocol records: Python 3.12.0, PyTorch 2.7.1+cu118, CUDA 11.8, GTX 1060,
  Phase 1 protocol SHA-256 `e17b629b…77c2`, 10 dataset fingerprints, all checkpoint hashes.

## Stage B — Primitive failure diagnostics (Phase 1 seed-42 models)

- Multiplication: train MAE 7.03, validation 5.98, held-out test 6.23, **test exact-match
  0.018**, extrapolation MAE 68.34; prediction bias 0.17 (test), max |error| 34.5; non-finite
  predictions 0%. Objective/interface ablation (add/sub/mul, reference 16×2 ReLU, 1000 steps)
  test MAE C0/C0s/C2 for mul = 6.05 / 6.35 / 6.18. → failure is dominated by **underfitting/
  optimization on raw MSE with large output dynamic range plus extrapolation**, not merely
  unused input/output slots; removing unused dims did not fix multiplication.
- Other Phase 1 primitives: add test exact 1.0 / extrap 0.642; sub 1.0 / 0.740; div 0.686 /
  0.242 (MAE 0.787); min 0.964 / 0.472; max 0.883 / 0.418; gt 0.973 / 0.870; lt 1.0 / 0.998;
  abs 0.800 / 0.316; neg 0.800 / 0.254. Non-finite fraction 0 everywhere.
- Unused dimensions: reference input uses 1–2 of 8 slots and 1 of 8 output slots; 7/8 of the
  target entries are trained zeros; compact C2 reduces parameters from 552 to 337 (binary) /
  321 (unary), but did not rescue multiplication. Per-op learning curves, error by operand
  magnitude and sign, bias, max error and prediction-vs-target scatter are in
  `primitive_diagnostics.json` and `plots/` (31 SVGs, including the objective ablation).

## Stage C — Representations

- Development screening (seed 42, dev data, 1000 steps, validation-only selection) ranked
  `C1 > C0s > C2 > C0 > C4 > C3`; selected **C1 (train-only standardized 8-vector)** by mean
  validation exact-match 0.8459 vs C0 0.8322.
- Confirmation (2 independent datasets × 5 seeds, paired runs):
  | Rep | Test exact | Add/Sub | Mul | Comparisons | Extrap exact | Test MAE | Train s |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | C0 | 0.8207 ± 0.2875 | 0.9716 | 0.0577 | 0.9995 | 0.5079 | 0.8043 | 237.7 |
  | C1 | 0.7945 ± 0.2746 | 0.9149 | 0.1135 | 0.9991 | 0.3821 | 0.5969 | 236.6 |
  (Mean ± std across the 10 dataset×seed runs; high std reflects the mixed 10-operation mean.
  Full per-op means/stds are in `representation_results.json`.) C1 improved multiplication only
  slightly and lowered test MAE, but **overall exact-match and extrapolation exact-match were
  lower than C0 on confirmation**; development validation selection did not translate into a
  confirmation exact-match gain. Normalization is not a material overall improvement here.
- C3 (digit classification, ±999) and C4 (integer classification, [-100, 100]) had much lower
  development test exact (0.327 / 0.349) and large parameter counts (mean 1,799 / 3,734);
  fractional/out-of-vocabulary targets are rounded/counted separately; classification outputs
  are integer-valued and division rounded accuracy is not treated as numerical correctness.
- Encode/decode cost measured and included: C1 mean ~0.006 ms/sample; C2 ~0.005; C3 ~0.017;
  C4 ~0.006; C0 ~0.006 (dev screening, recorded in results).

## Stage D — Capacity and training sweep

- Staged search (D1 7 budgets × 10 ops at 2 layers ReLU MSE; D2 3 layers × 3 activations
  [ReLU/GELU/SiLU] at ~1000-param reference → selected 2 layers ReLU; D3 MSE/MAE/Huber losses;
  400 steps, seed 42, validation-only selection).
- Frozen selected configurations (actual parameter count, all representation C1 unless noted):
  add 1016 (h24,L2,gelu,mse; dev reliable), sub 1016 (h24,L2,gelu,mse; reliable), abs 2528
  (h42,L2,relu; reliable), gt 503 (h15,L2,relu; reliable), neg 503 (h15,L2,relu; reliable);
  **no passing configuration** for mul 1016 (h24,L2,silu; dev val exact 0.227), div 9927
  (h91,L2,relu; dev val MAE 0.254), lt 96 (h4,L2,relu; dev val exact 0.985), min 4968
  (h62,L2,relu; 0.939), max 4968 (h62,L2,relu; 0.985) — these are best-validation fallbacks,
  not reliable sizes.
- Confirmation (10 paired runs; mean ± std): add **0.9982 ± 0.0038** (pass ≥0.99), sub
  **1.0000** (pass), gt **0.9964 ± 0.0047** (pass), lt **0.8820 ± 0.2305** (fail), mul
  **0.3189 ± 0.0713** (fail ≥0.95), div exact 0.8743, raw **MAE 0.2086 ± 0.0179 / RMSE 0.6404
  ± 0.0311** (fail ≤0.10 / ≤0.25), min 1.0000, max 1.0000, abs 0.9000 ± 0.1054, neg 0.7400
  ± 0.0966. Extrapolation exact remains low (add 0.600, sub 0.630, mul 0.034, div 0.680,
  min 0.527, max 0.539, gt 0.967, lt 0.786, abs 0.121, neg 0.024).
- Training compute per run measured (≈2.4 s per primitive model; total steps 100,000,
  estimated FLOPs proxy recorded in `capacity_results.json`).

## Stage E — Intermediate-domain compatibility

- Development selection (seed 42): E0 held-out composition 0.5878, E1 0.5322, E2 0.5333 →
  **E0 selected** (ties rule prefers E0; E1/E2 did not improve dev composition).
- Confirmation (10 paired runs; E0 selected configuration stream):
  | Condition | Held-out comp | Observed | Unseen combos | Unseen struct | Comp extrap | Wide leaf | Far leaf | Fractional leaf | In-domain intermed | Out-of-domain intermed | Fractional intermed | Depth 2/3/4 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | E0 | **0.5123** ±0.0279 | 0.5777 | 0.6930 | 0.2663 | 0.0663 | 0.4903 | 0.2718 | 0.8280 | 0.8968 | 0.3104 | 0.9309 | 0.5813/0.4517/0.2730 |
  | E1 | 0.4786 ±0.0466 | 0.5120 | 0.6650 | 0.2587 | 0.0887 | **0.8553** | **0.5168** | 0.7631 | 0.8665 | **0.5335** | 0.9123 | 0.6293/0.4237/0.2580 |
  | E2 | **0.5393** ±0.0399 | **0.6603** | 0.6917 | 0.2660 | **0.1147** | 0.5261 | 0.3030 | 0.8093 | 0.8872 | 0.3488 | 0.9281 | 0.5830/0.4480/0.2677 |
- E2−E0 held-out composition **+0.0270** (below the 5pp meaningful-improvement threshold;
  observed combos +0.0827, comp extrapolation +0.0483, out-of-domain intermediate +0.0384,
  unseen structures −0.0003, fractional leaf −0.0187). E1−E0 **−0.0338**; E1 greatly improved
  wide/far leaf and out-of-domain intermediate operands (+0.245 far leaf, +0.223 ood
  intermediate) but did not improve composition.
- Leakage checks: training-operand overlap with all leaf evaluation pools (in-domain test,
  wide, far, fractional) = **0** for E0, E1, E2 on confirmation data. E2 supplementary
  operands came only from the four training-only templates with training-split leaves and
  were filtered against all leaf evaluation pools; gt/lt receive no E2 supplementary examples.

## Stage F — Error propagation diagnostics

- Fully learned F0 mean-depth exact-match **0.7842**, perfect-intermediate-inputs F1
  **0.8209**, fully symbolic F4 **1.0000** (all depths). By depth (F0 / F1 exact):
  depth1 0.8936/0.8936, d2 0.7320/0.7510, d3 0.8020/0.8540, d4 0.6160/0.6760, d5
  0.8110/0.8490, d8 0.8170/0.8760, d10 0.8180/0.8470. F0 vs F1 MAE gap is largest at depth 4
  (3.06 vs 1.90); upstream error accumulation accounts for roughly 3.7pp mean-depth
  exact-match loss and larger MAE growth at some depths, but individual-node model error
  (visible in F1) remains substantial.
- Operation attribution (mean over depths): F3 fix-benefit ranking mul (+0.0765 exact),
  max (+0.0631), div (+0.0328), abs (+0.0326), neg (+0.0323), add (+0.0309), sub (+0.0302),
  min (+0.0302), lt (+0.0273), gt (+0.0231). F2 single-learned accuracy: add 0.987, sub
  0.991, div 0.988, min 0.985, abs 0.990, neg 0.974, max 0.919, lt 0.944, mul 0.880, gt 0.991.
  Node MAE F0/F1: neg 3.95/2.49, max 3.84/3.51, mul 1.97/1.49, lt 0.28/0.33, add 0.19/0.06.
- F5 controlled noise: multiplication amplifies operand noise strongly (amplification ratio
  ≈9× at all noise levels); comparisons suppress it at larger noise (gt 0.03–0.46, lt
  0.01–0.58); abs/neg/add/sub/min/max/div ratios ≈0.4–0.85. Symbolic noise injected into
  non-root intermediates grows with depth (e.g., noise std 0.5: depth2 MAE 0.70, depth4 1.11,
  depth10 0.38; depth1 0). F1/F2/F3/F4 and F5 are diagnostic controls only and never counted
  as learned MeshConcept capabilities. F2/F3 used seed 42 across both datasets to bound
  compute; F0/F1/F4 and F5 used all five seeds/datasets as applicable.

## Stage G — Discrete concept prediction and retention

- Synthetic 7-variable discrete observable state world (5,544 valid states, 10 manually named
  deterministic transitions; all variables observable; simulator only generates targets).
- Concept model screening (dev, seed 42, old concepts, 400 steps): hidden widths 16/32/64 had
  validation accuracy 0.945/1.000/1.000 → **hidden 32**, 2 layers, ReLU selected; individual
  steps 800, joint baseline steps 1000 (frozen protocol).
- Confirmation Gate C (mesh, 10 runs): individual transition accuracy **1.0000 ± 0.0000**,
  seq5 final state **1.0000**, seq8 **1.0000**, seq10 **1.0000**, unseen combinations
  **1.0000**, unseen initial states **1.0000**; invalid-state frequency 0; frozen old concept
  checkpoints unchanged (10/10 runs) and isolated old accuracy unchanged (degradation 0.0).
  **Gate C passes.**
- G2 joint baselines at the pre-registered baseline budget (1000 steps, mean over 10 runs):
  | Arm | Individual | seq5 final | seq8 | seq10 | Unseen combos | Unseen initial | Step accuracy | Latency ms/seq10 | Active params/step |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | mesh | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.26 | 1996.8 |
  | monolithic | 0.9389 | 0.7527 | 0.7095 | 0.6383 | 0.7847 | 0.7613 | 0.8397 | 0.06 | 20089 |
  | modular | 0.9436 | 0.7583 | 0.6750 | 0.6297 | 0.7847 | 0.7500 | 0.8439 | 0.21 | 4769 |
  | symbolic | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0 |
  (Total params: mesh 19,969; monolithic 20,089; modular 19,579.)
- G3 retention (mean over 10 runs): mesh old-before/after 1.0/1.0, old retention **1.0**,
  new accuracy **1.0**, mixed-sequence final state **1.0**, frozen unchanged yes, isolated
  unchanged yes, parameter growth **9,935** (total 19,969), new-stage 4,000 steps. Monolithic
  sequential: old 0.8906→0.8563 (retention 0.9656), new 0.9925, mixed final state 0.6723.
  Monolithic replay (same new examples + equal replay examples): old 0.8906→0.9998 (retention
  1.2395), new 0.9911, mixed 0.9863. Frozen modular experts: old retention 1.0, new 0.7686,
  mixed final state 0.4993, frozen unchanged yes, parameter growth 8,175.
- G4 training compute (pre-registered budget): mesh FLOPs proxy 24.54B/run, monolithic 30.86B,
  modular 7.33B; sequence inference includes state encoding + oracle routing + execution.

### Post-hoc matched-training-examples qualification (added after confirmation)

The protocol's joint baselines received 1,000 total steps while each of 10 independent mesh
concept models received 800 steps (8,000 total); per concept the dense baselines received ~100
updates vs 800. After observing the pre-registered result, both dense baselines were retrained
for **8,000 steps** (matched expected per-concept examples) across all 10 confirmation runs:

| Arm | Steps | Individual | seq5/seq10 final state | Mesh − baseline | FLOPs proxy/run | Ratio vs mesh |
|---|---:|---:|---:|---:|---:|---:|
| mesh | 800 each | 1.0000 | 1.0000 | reference | 24.54B | ×1.00 |
| monolithic (matched examples) | 8000 | 1.0000 | 1.0000 | 0.0000 | 246.85B | ×10.06 |
| modular (matched examples) | 8000 | 1.0000 | 1.0000 | 0.0000 | 58.60B | ×2.39 |

**The pre-registered concept-sequence accuracy advantage (+0.3045) does not survive matched
per-concept training examples.** It was a training-budget confound. Under matched examples and
equal accuracy, mesh shows a training-compute (FLOP proxy) efficiency signal only (2.39× less
than modular, 10.06× less than monolithic), which was not a pre-registered Gate D criterion.
See [m21_post_hoc_qualification.md](m21_post_hoc_qualification.md).

## Gates and decisions

| Gate | Pre-registered result | Key evidence |
|---|---|---|
| A primitive reliability | **not satisfied** | add/sub 0.9991 ✓; mul 0.3189 ✗; comparisons 0.9392 ✗; other ops 0.9100 ✗; div MAE 0.2086/RMSE 0.6404 ✗ |
| B composition | **not satisfied** | held-out 0.5123 < 0.95; +0.1234 over Phase 1 0.3889 (meaningful improvement ✓) |
| C concept reliability/composition | **satisfied** | individual/seq5/seq10 all 1.0000; frozen + isolated unchanged ✓ |
| D architectural advantage | **satisfied under frozen comparators; not robust** | pre-registered concept sequence +0.3045 vs under-trained comparator; concept retention ✗ vs replay; arithmetic composition +0.1363 reference-only; post-hoc matched-example accuracy difference 0.0000 |

- Frozen pre-registered decision-rule output: **PROCEED** (Gate C + Gate D concept sequence
  advantage; Gate D retention false but not required).
- **Final research decision: REVISE.** Reasons: (1) the pre-registered concept-sequence
  accuracy advantage is a comparator training-budget confound — with matched examples dense
  baselines also reach 1.0000; (2) Gate A primitive reliability still fails (mul, division,
  comparisons, abs/neg) and Gate B composition is 0.5123 (though +12.3pp over Phase 1);
  (3) the remaining signal (training-FLOPs-proxy efficiency at matched accuracy and examples,
  plus concept frozen-model retention) is not a pre-registered superiority threshold and needs
  a new frozen protocol; (4) concept retention advantage over replay is false (replay retention
  1.2395, mixed 0.9863 vs mesh 1.0). A narrowly defined follow-up is justified; **do not start
  M3 learned routing**.

## Answers to the ten required questions (summary; full text in `report.md`)

1. **Multiplication failure:** dominated by underfitting/optimization on raw-MSE large-range
   targets and extrapolation (train MAE 7.03, test 6.23, extrap MAE 68.3, exact 1.8%);
   unused-dimension ablation (C0/C0s/C2 mul MAE 6.05/6.35/6.18) did not fix it.
2. **Minimum reliable size:** development found reliable configs for add (1016), sub (1016),
   gt (503), abs (2528), neg (503); no reliable size for mul (fallback 1016), div (9927), min
   (4968), max (4968), lt (96); confirmation kept add/sub/gt reliable, abs/neg/lt/mul/div
   below threshold.
3. **Normalization:** C1 selected on dev validation (0.8459 vs 0.8322) but on confirmation test
   exact was 0.7945 vs C0 0.8207 (add/sub 0.9149 vs 0.9716, extrap 0.3821 vs 0.5079), while
   test MAE improved (0.5969 vs 0.8043) and mul improved (0.1135 vs 0.0577). No material
   overall exact-match improvement.
4. **Intermediate-domain coverage:** E2−E0 held-out composition +0.0270 (below +0.05); E1−E0
   −0.0338. E2 helped observed combos (+0.083) and comp extrapolation (+0.048); E1 greatly
   improved wide/far leaf and out-of-domain intermediate operands but not composition.
5. **Accumulated-error share:** F0 0.7842 → F1 perfect inputs 0.8209 mean-depth exact (≈3.7pp);
   depth-4 MAE 3.06→1.90; remaining errors are individual-node errors (ranking mul, max, neg
   high; F5 mul amplifies noise ≈9×).
6. **Concept vs arithmetic composition:** independent concept models reached 100% on all
   individual/5/8/10-step/unseen suites on this deterministic discrete world, versus 0.5123
   arithmetic held-out composition; not directly comparable, and matched-example dense concept
   baselines also reach 100%.
7. **Outperforming conventional modular networks:** no robust accuracy superiority: frozen
   comparator showed +0.3045 on seq5/seq10, but matched-example baselines equal 1.0000; only
   estimated training-FLOPs efficiency (2.39× vs modular, 10.06× vs monolithic) remains at
   equal accuracy, not pre-registered. Retention vs replay not better; arithmetic reference
   comparison +0.1363 is not a matched M2.1 baseline run.
8. **Benefits beyond freezing experts:** frozen modular experts retained old accuracy 1.0
   (unchanged) but mixed-sequence accuracy was 0.4993 vs mesh 1.0; monolithic replay reached
   0.9863 mixed and higher old-retention ratio; matched-example retention baselines not rerun.
9. **Computational costs:** recorded in `resource_usage.json` (1.68 GPU-hours total, peak CUDA
   27.2 MB, 1,280,600 training steps, 330.4M examples, 8.29e12 FLOPs proxy); concept mesh
   training 24.54B FLOPs proxy/run vs matched monolithic 246.85B and modular 58.60B; sequence
   latency 0.26 ms/10-step sequence for mesh vs 0.06 monolithic and 0.21 modular (encoding and
   routing included; PC timing includes launch overhead).
10. **Proceed to learned routing?** No. Final recommendation **REVISE**; pre-registered rule
    output PROCEED is recorded but qualified by the matched-example confound. M3 not started.

## Unresolved issues and limitations

- Pre-registered concept baseline budget did not match per-concept training examples; any
  future concept superiority claim must use matched examples and measured compute in a new
  protocol. Matched-example retention baselines (sequential/replay/frozen modular with 8000
  steps) were not run.
- Arithmetic primitives remain unreliable for multiplication, division, and several other
  operations; composition (0.5123) is far from 0.95. E2 helps only modestly; deeper structural
  composition and extrapolation remain weak.
- C1 normalization did not improve confirmation exact-match over C0; development selection on
  1000-step seed-42 validation did not transfer.
- F2/F3 attribution used seed 42 only across both datasets (compute-bound); F5 is absolute
  Gaussian noise, not calibrated model error; propagation depth suites use in-domain operands
  and fixed templates.
- Concept world is tiny, deterministic and fully observable with manually named concepts;
  NCM-inspired only, not published NCM; no hidden-variable or realistic-physics claim.
- Dense concept baselines and mesh have different parameter/active budgets; matched-example
  compute uses the 6×params×examples proxy, not hardware FLOPs or wall-clock matching.
- No claims for language, RL, JEPA, RSI, NCM implementation, large-scale sparse activation or
  general intelligence.

## Reproduction and evidence

See [m21_protocol.md](m21_protocol.md) for full commands and protocol details. Summary:

```powershell
# development screening and selection
.venv\Scripts\seedcode.exe mesh research-m21 --device cuda --max-hours 8 --output outputs/meshconcept/m21 --stage development
# formal confirmation + post-hoc matched-examples qualification + report assembly (uses frozen protocol)
.venv\Scripts\seedcode.exe mesh research-m21 --device cuda --max-hours 8 --output outputs/meshconcept/m21 --stage all
# CPU smoke test
.venv\Scripts\seedcode.exe mesh research-m21 --device cpu --max-hours 1 --output outputs/meshconcept/m21_smoke --smoke
# tests
.venv\Scripts\python.exe -m pytest tests/meshconcept -q
.venv\Scripts\python.exe -m pytest tests -q
```

Required artifacts in `outputs/meshconcept/m21/`: `protocol.json`, `environment.json`,
`phase1_reproduction.json`, `primitive_diagnostics.json`, `representation_results.json`,
`capacity_results.json`, `domain_results.json`, `propagation_results.json`,
`concept_results.json`, `retention_results.json`, `baseline_comparison.json`,
`confirmation_results.json`, `resource_usage.json`, `dataset_manifest.json`, `results.csv`,
`report.md`, `models/` (600 checkpoint files), `traces/`, `plots/` (38 SVGs).
Committed concise evidence is under `docs/evidence/meshconcept-m21/`.

**Stop after M2.1 and await independent review. Do not merge into `main`; do not start M3
automatically.**
