# M4.1 full three-seed GPU experiment — findings

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, CUDA on NVIDIA GeForce GTX 1060 6 GB.
Workspace: `outputs/m4.1-full-gpu` (checkpoints/results remain local; compact reports are in this directory)
Protocol SHA256: `522b84eb3b097d15c649158b3da7cfbbfa9cf891869278863a32a573325ff79f`
Frozen split seeds: train `20280101`, development `20280102`, audit `885769052`, final `1840555069` (fresh; prior V4/M4 audit data not reused).
Status: completed without interruption (`M41_EXIT=0`), 18/18 seed/arm runs finalized.

## Pre-execution verification and corrections

- **All six arms implemented intended controls:** `fixed_arch` (no growth/no rebuild), `fixed_migration` (optimizer rebuild/migrate only), `scheduled_graph` (function-preserving graph identity-block growth at steps 100/200), `plateau_graph` (development plateaus only), `targeted_adapter_graph` (gradient-targeted residual adapter at development plateau), and `scheduled_conventional` (no-graph zero-output-projection block growth at steps 100/200).
- **Dataset isolation:** five task families generated with independent fresh seeds, globally deduplicated disjoint prompts across train/development/audit/final, training-only character tokenizer, protocol fingerprints persisted in `protocol.json`.
- **Mastery definition:** mastery thresholds use exact functional answer correctness on held-out development examples, not prediction loss. No mastery was achieved; compute-to-mastery is `null` for every family/level.
- **Matched compute and evaluation accounting:** the original proposed safety cap (`2e12` parameter-tokens) did not bind before 300 steps. Before execution (without observing results or changing task/model/curriculum settings), the budget was corrected to a shared binding cap of `54,500,000,000` parameter-tokens and `1,000,000,000,000` attention-aware FLOP proxy; all arms were trained to the same comparable budget/step regime. Evaluation generation and processed-context compute are separately accounted in `costs.selection_evaluation`, `costs.final_evaluation`, and `costs.total`. Cost reconciliation checks passed for all 18 results.
- **Frozen protocol:** `protocol.json`, `init.json`, and `tokenizer.json` were written before training and verified unchanged after training. `training_frozen.json` was written after all training and before any independent audit/final evaluation; every arm was loaded from its saved checkpoint for audit/final evaluation.
- **Reproducibility artifacts:** per-seed/per-arm JSON results, frozen model checkpoints (graph safetensors artifacts; Tiny `.pt` with config/state/hash), history/diagnostics, failure examples, and comparison reports are preserved. No model checkpoints are committed to Git.

## Aggregate results (mean over paired seeds 52, 53, 54)

| Arm | Mastered levels | Dev exact acc | Audit exact acc | Final exact acc | Dev loss | Audit loss | Audit retention | Mean parameter-tokens | Mean total FLOP proxy | Mean wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_arch | 0.0 | 0.0556 | 0.0222 | 0.0250 | 2.2358 | 2.2014 | null | 54,027,878,400 | 563,497,458,517 | 17.72 |
| fixed_migration | 0.0 | 0.0556 | 0.0222 | 0.0250 | 2.2358 | 2.2014 | null | 54,027,878,400 | 563,497,458,517 | 17.38 |
| plateau_graph | 0.0 | 0.0556 | 0.0222 | 0.0250 | 2.2389 | 2.2079 | null | 54,239,559,680 | 574,115,116,843 | 17.71 |
| targeted_adapter_graph | 0.0 | 0.0556 | 0.0222 | 0.0250 | 2.2358 | 2.2014 | null | 54,041,907,200 | 563,715,756,875 | 17.72 |
| scheduled_conventional | 0.0 | 0.0556 | 0.0222 | 0.0278 | 2.2278 | 2.1877 | null | 54,706,372,608 | 628,854,518,955 | 19.72 |
| scheduled_graph | 0.0 | 0.0500 | 0.0194 | 0.0278 | 2.2023 | 2.1539 | null | 54,706,372,608 | 628,168,514,005 | 19.51 |

Functional accuracy by difficulty (mean across five families; development / audit):

| Arm | D1 dev | D2 dev | D3 dev | D1 audit | D2 audit | D3 audit |
|---|---:|---:|---:|---:|---:|---:|
| fixed_arch | 0.1167 | 0.0500 | 0.0000 | 0.0417 | 0.0250 | 0.0000 |
| fixed_migration | 0.1167 | 0.0500 | 0.0000 | 0.0417 | 0.0250 | 0.0000 |
| plateau_graph | 0.1167 | 0.0500 | 0.0000 | 0.0417 | 0.0250 | 0.0000 |
| targeted_adapter_graph | 0.1167 | 0.0500 | 0.0000 | 0.0417 | 0.0250 | 0.0000 |
| scheduled_conventional | 0.1167 | 0.0500 | 0.0000 | 0.0417 | 0.0250 | 0.0000 |
| scheduled_graph | 0.1083 | 0.0333 | 0.0083 | 0.0250 | 0.0333 | 0.0000 |

Representative fixed_arch family/level accuracies (development / audit): pattern_recognition D1 `0.375/0.125`, D2 `0.208/0.125`, D3 `0/0`; arithmetic D1 `0.083/0.083`, D2/D3 `0/0`; rule_discovery D1 `0.042/0`, higher levels `0`; rule_composition D1 `0.042/0`, D2 `0.042/0`, D3 `0`; sequence_prediction all levels `0` on audit. Full per-family/level values are in `report.json`.

## Mastery progression and compute-to-mastery

- No arm achieved mastery on any family/difficulty: all `mastery_events` empty, all progression events empty, compute-to-mastery is `null` for all 5 families × 3 levels.
- Consequently retention is `null`/undefined for every arm and seed (reference/model solved zero mastered tasks); it was not counted as a retention success.
- Budget stop: scheduled arms stopped at budget around 54.7B parameter-tokens (steps 233); fixed arms hit the 300-step cap at 54.03B; plateau/targeted stopped at 300 steps or budget on one seed. All arms are within the shared comparable compute regime.

## Paired comparisons

- **Optimizer migration effect** (`fixed_migration` vs `fixed_arch`): mean differences exactly `0.0` for development accuracy, audit accuracy, and development loss on all three paired seeds.
- **Structural growth effect** (`scheduled_graph` vs `fixed_migration`): mean development accuracy `-0.00556`, audit accuracy `-0.00278`, development loss `-0.02544` (scheduled graph slightly lower loss but lower functional accuracy; per-seed audit differences `+0.0083, 0.0, -0.0167`), mastered levels `0.0`.
- **Graph representation effect** (`scheduled_graph` vs `scheduled_conventional`): mean development accuracy `-0.00556`, audit accuracy `-0.00278`, loss `-0.02544`; graph representation did not improve functional metrics over the conventional function-preserving control.
- **Plateau growth vs fixed migration**: mean development and audit accuracy differences `0.0`.
- **Targeted adapter vs fixed migration**: mean development and audit accuracy differences `0.0`; growth triggered on seed 53 only.
- **Fixed versus adaptive architecture:** adaptive growth arms showed no functional advantage; all remained at 0 mastered levels and far below the 0.80 mastery threshold.

## Failure categories and representative incorrect predictions

All-arm outcome counts over development/audit/final final evaluations:
- Development: wrong value `1663`, wrong pattern `344`, empty/unsupported `23`, format/non-numeric `12`, correct `118`.
- Audit: wrong value `1638`, wrong pattern `396`, empty/unsupported `70`, format/non-numeric `9`, correct `47`.
- Final: wrong value `1694`, wrong pattern `385`, empty/unsupported `23`, format/non-numeric `2`, correct `56`.

Representative development failures (`fixed_arch`, seed 52):
- Prompt `PATTERN: ebebebeb -> NEXT: ` expected `e`, generated `a\n` (wrong_pattern).
- Prompt `PATTERN: efefefefef -> NEXT: ` expected `e`, generated `a\n` (wrong_pattern).
- Prompt `PATTERN: ebebebebeb -> NEXT: ` expected `e`, generated `a\n` (wrong_pattern).

## Compute and cost reconciliation

- All 18 result totals equal training + selection-evaluation + final-evaluation wall and attention-aware FLOP proxy; parameter-token and token categories are distinct and reconciled.
- Summed result totals across the experiment: wall `329.29 s`, input tokens `7,669,248`, selection processed tokens `2,760,556`, final processed tokens `3,104,953`, evaluation tokens `5,883,664`, parameter-tokens `977,249,906,688`, total attention-aware FLOP proxy `10,565,546,471,136`; maximum peak CUDA memory `71.93 MB`; maximum process memory `1,917.23 MB`.
- No configured budget was violated; evaluation compute was accounted for separately from training compute.

## Scientific interpretation

This is a negative/inconclusive exploratory result. The fixed small transformer did not achieve functional mastery on any synthetic family/level, and neither graph growth nor conventional function-preserving growth or optimizer migration produced a functional advantage under the matched compute budget. The result does not support promoting graph architecture for V4 or claiming learning efficiency; the primary unresolved bottleneck remains functional learning on simple tasks. Negative results, undefined retention, empty mastery progression and out-of-tolerance/unsupported comparisons are preserved verbatim in the compact JSON reports.
