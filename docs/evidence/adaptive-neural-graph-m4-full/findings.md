# Adaptive neural graph M4 full benchmark — research findings

- Date: 2026-12-30
- Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, CUDA NVIDIA GeForce GTX 1060 6 GB.
- Branch: `research/adaptive-neural-graph`
- Frozen protocol SHA256: `f0cf59eee6aba387253753c1a171f45247ced31481d174dbbf4d09aabb575d88`
- Workspace: `outputs/m4-adaptive-graph-gpu` (local run artifacts; not committed)
- Exact configuration: three paired seeds 42/43/44; six arms A–F; 200 optimizer steps; interval 40; evaluation/checkpoint every 10; context 192; batch 8; hidden 64; 2 initial layers, 2 scheduled growth blocks; max 5M parameters; AdamW lr 1e-3, wd 0.01, warmup 10; training-only tokenizer; 96/24/12/8/24 train/validation/development/audit/final docs; functional variants 8, max generation 64; composition 16; depth-three 16; matched-compute fractions 0.2/0.4/0.6/0.8/1.0 with 10% max mismatch tolerance; budgets wall 14400 s, disk 4096 MB, memory 4096 MB, parameter-token 1.2e12, FLOP proxy 5e13.
- Run status: completed without interruption (`GRAPH_RUN_EXIT=0`), 18/18 arms trained and evaluated, `training_frozen.json` present, `report.json` and `results.json` generated.

## Aggregate results (mean over seeds 42, 43, 44)

| Arm | Initial val loss | Final val loss (std) | Loss reduction | Learning efficiency | Audit functional | Composition | Depth-three | Final untouched token acc. | Final test loss | Mean wall (s) | Mean FLOP proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A fixed small transformer | 4.5445 | 2.2887 (0.0273) | 2.2558 | 0.0619 | 0.0 | 0.0 | 0.0 | 0.3377 | 2.4330 | 37.33 | 6.762e11 |
| B fixed larger transformer | 4.5378 | 2.2754 (0.0096) | 2.2624 | 0.0337 | 0.0 | 0.0 | 0.0 | 0.3333 | 2.4434 | 46.80 | 1.077e12 |
| C conventional layer growth + inheritance | 4.5445 | 2.2713 (0.0282) | 2.2732 | 0.0392 | 0.0 | 0.0 | 0.0 | 0.3133 | 2.4378 | 50.12 | 1.029e12 |
| D graph growth (function-preserving) | 4.5445 | 2.2996 (0.0274) | 2.2449 | 0.0387 | 0.0 | 0.0 | 0.0 | 0.3324 | 2.4484 | 55.32 | 1.035e12 |
| E graph growth (random init) | 4.5445 | 2.9697 (0.0154) | 1.5748 | 0.0272 | 0.0 | 0.0 | 0.0 | 0.2900 | 3.0403 | 57.49 | 1.069e12 |
| F graph wrapper fixed | 4.5378 | 2.2754 (0.0096) | 2.2624 | 0.0337 | 0.0 | 0.0 | 0.0 | 0.3333 | 2.4434 | 50.42 | 1.077e12 |

Notes: functional accuracy was 0.0 on every evaluated suite (development, audit functional, audit composition, audit depth-three, final functional) for every seed and arm. Prompt coverage was 1.0 and unsupported tasks were 0 across all suites/arms. Retention is therefore undefined (`null`) for every arm/seed; it was not treated as a passing retention claim.

## Screening gate and paired comparisons

- Strongest accuracy baseline: **C** (lowest mean final validation loss among non-D arms: 2.2713).
- Strongest efficiency baseline: **A** (highest mean learning efficiency: 0.0619).
- Screening gate: **not qualified** (`false`). Reasons:
  1. D did not meet the pre-registered 5% efficiency advantage threshold vs strongest efficiency baseline A (D mean efficiency 0.0387 vs A 0.0619; relative gain -37.4%).
  2. D did not show positive paired efficiency gain on enough seeds vs A (0/3 positive seeds; paired mean gain -0.02313, normal approximate 95% interval [-0.02321, -0.02304]).
  3. Retention is undefined because the reference model solved zero tasks on every audit suite.
- D vs accuracy baseline C (final validation loss, lower better): D was worse on all three paired seeds; mean loss gain -0.02828 (D - C), 0/3 positive seeds, 95% approx interval [-0.04618, -0.01038].
- D vs efficiency baseline A (final validation loss): D was worse on all three seeds (mean D - A = +0.01096).
- B vs F: fixed larger transformer B and fixed graph-wrapper F have identical validation losses, final test losses, accuracies and FLOP proxy on all three paired seeds (exact equality in per-seed results); F's mean wall time was 50.42 s vs B's 46.80 s, showing retained graph-wrapper wall overhead without accuracy benefit in this run.
- D vs random-init control E: D substantially outperformed E on validation loss (2.2996 vs 2.9697), confirming that function-preserving initialization mattered relative to random reinitialization; this did not translate into an advantage over fixed-growth baselines or into functional accuracy.

## Compute validation

- Matched-compute: all five thresholds (0.2, 0.4, 0.6, 0.8, 1.0) were within the pre-registered 10% maximum mismatch tolerance for every seed (`all_seeds_thresholds_within_tolerance=true`); max mismatches by threshold were 7.90%, 7.90%, 7.45%, 4.94%, and 3.68% respectively.
- Cost reconciliation: every arm result total reconciled exactly to training + checkpoint-selection + checkpoint-saving + evaluation + search wall time, FLOP proxy and token accounting. Workspace budget totals matched the sum of arm totals exactly:
  - wall: 892.47 s
  - attention-aware FLOP proxy: 1.7891×10^13
  - tokens charged: 26,202,333
  - parameter-tokens: 1.034209×10^12
  - peak CUDA allocated: 82.31 MB
  - peak process memory: 1956.08 MB
  - peak disk: 1035.83 MB
- All configured budgets were respected.

## Scientific interpretation and limitations

- The primary M4 hypothesis was not supported in this exploratory three-seed run: adaptive graph growth D did not improve validation loss, learning efficiency or functional accuracy over the strongest fixed/accuracy/efficiency baselines, and functional accuracy was zero on all suites.
- The run is exploratory; three seeds are small-n and uncertainty intervals are descriptive, not statistical significance. Retention and functional-skill claims are inconclusive/undefined because no arm solved any functional task.
- Negative results and invalid/undefined comparisons are preserved verbatim in `report.json` and `summary.json`; no settings were changed after observing results, and no policy was promoted.
- No M5 work, architecture changes or `main` merge was performed.
