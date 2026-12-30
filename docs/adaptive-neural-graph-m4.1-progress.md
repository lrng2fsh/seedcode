# Adaptive neural graph — M4.1 progress and handoff

Status: M4.1 designed, implemented, regression-tested, CPU/CUDA smoke-tested and the full three-seed GPU experiment executed and recorded. The result is an exploratory negative/inconclusive finding (no functional mastery, no growth/migration advantage). M5 has not been started; `main` has not been modified. The original frozen M4 protocol and evidence remain unchanged in `docs/adaptive-neural-graph-m4-full/` and `docs/adaptive-neural-graph-progress.md`.

Read [M4.1 specification](adaptive-neural-graph-m4.1-spec.md) in full.

## Milestones
- [x] M4.1 task families, split isolation and training-only tokenizer
- [x] Progressive curriculum with mastery/retention thresholds
- [x] Growth policies (fixed, scheduled, plateau, targeted adapter, conventional no-graph control)
- [x] Optimizer-migration separation control
- [x] Diagnostics, matched-budget metrics and report
- [x] Regression tests and CPU/CUDA smoke evidence
- [x] Proposed full experiment configuration for review
- [x] Full three-seed M4.1 GPU experiment executed and recorded (negative/inconclusive)

## Implementation summary
- Package: `seedcode/experiments/adaptive_graph/m41/`
  - `tasks.py`: five deterministic families (`pattern_recognition`, `sequence_prediction`, `arithmetic`, `rule_discovery`, `rule_composition`), ordered difficulty levels 1..3, independent fresh train/development/audit/final seeds with globally deduplicated disjoint prompts, answer-only supervised token masks, and a training-only character tokenizer with coverage verification.
  - `protocol.py`: frozen self-hashed `M41Protocol` with seeds, task/split settings, mastery/retention thresholds, plateau settings, scheduled growth steps, adapter width, budgets, fresh random audit/final seeds when omitted, and immutable protocol serialization/loading.
  - `growth.py`: function-preserving graph identity growth, targeted residual-adapter growth using per-node gradient diagnostics, and a conventional no-graph `TinyCodeModel` growth control (`conventional_grow_transformer`) that appends a zero-output-projection `TransformerBlock` while copying existing weights and outputs; parent immutability and RNG preservation.
  - `runner.py`: all six arms (`fixed_arch`, `fixed_migration`, `scheduled_graph`, `plateau_graph`, `targeted_adapter_graph`, `scheduled_conventional`); progressive curriculum advancement only on development mastery/retention; plateau-triggered growth; schedule-triggered growth; optimizer migration isolated via `fixed_migration`; matched parameter-token/FLOP budgets with graceful budget stop; gradient statistics, learning curves, train/validation gaps, per-task failure categories, generalization/retention/parameter-efficiency metrics, compute-to-mastery, and paired comparison report.
- No frozen M4 protocol/settings/evidence were altered. No M5 code, architecture changes to existing models, or `main` merge.

## Evidence log
- Date: 2026-12-30
- Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, CUDA available on NVIDIA GeForce GTX 1060 (6144 MB).
- Focused M4.1 tests:
  - `.venv\Scripts\python.exe -m pytest tests/test_adaptive_graph_m41.py -q`
  - Result: `7 passed in 13.72s` (includes CPU and CUDA all-arm smoke tests).
- Full regression suite:
  - `.venv\Scripts\python.exe -m pytest -q`
  - Result: `236 passed in 104.75s (0:01:44)`
- M4.1 CPU smoke (`seeds=(5,)`, tiny 1-level tasks, 2 steps, all 6 arms):
  - protocol `78a73fbbe930c2f0...`, wall `4.31s`; all six arms ran; fixed params `6576`, scheduled graph/conventional params `9856`, targeted adapter params `6724`; retention `None` (no mastery); calibration conclusion correctly reported no fixed-transformer mastery and inconclusive/negative growth comparison for this tiny smoke.
- M4.1 CUDA smoke (same tiny config, `device=cuda`, all 6 arms):
  - protocol `5b91274a167adf80...`, wall `4.84s`, peak CUDA memory `18.69 MB`; same arm/parameter outcomes demonstrated CUDA execution.
- Unit/integration coverage includes task family generation, split disjointness/fresh seeds, tokenizer coverage/answer masking, protocol hash tamper rejection, progressive mastery/retention advancement and compute-to-mastery, all growth policies including plateau/targeted triggers, conventional no-graph parity with graph parity, targeted edge selection from gradient stats, budget stop, diagnostics/failure patterns, parameter efficiency, retention-undefined behavior, report comparisons, and CPU/CUDA smoke.

## Full M4.1 experiment evidence (executed 2026-12-30)

- **Workspace and protocol:** `outputs/m4.1-full-gpu` (checkpoints/results local, not committed); protocol SHA256 `522b84eb3b097d15c649158b3da7cfbbfa9cf891869278863a32a573325ff79f`; fresh split seeds train `20280101`, development `20280102`, audit `885769052`, final `1840555069`. Protocol/init/tokenizer were persisted before training and verified unchanged; checkpoints were saved per seed/arm, all 18 models were frozen in `training_frozen.json`, and independent audit/final evaluation loaded only frozen checkpoints. No prior M4/V4 audit tasks/seeds were reused.
- **Pre-execution verification and defect corrections:** all six arms implemented intended controls; datasets were disjoint/deduplicated with training-only tokenizer; mastery used exact functional correctness (not loss); protocol was persisted before training; all models frozen before audit/final; per-seed results, checkpoints and diagnostics preserved. The proposed safety cap (`2e12` parameter-tokens) did not bind before 300 steps, so before observing results the shared budget was corrected to a binding comparable cap of `54,500,000,000` parameter-tokens and `1,000,000,000,000` attention-aware FLOP proxy; evaluation compute is accounted separately in result costs and cost reconciliation passed for all 18 runs. No task/model/curriculum setting was changed after results.
- **Run:** `M41_EXIT=0`; 18/18 finalized; all configured budgets respected; no runtime failures.
- **Aggregate results (mean of seeds 52/53/54):**
  - `fixed_arch`: dev acc `0.0556`, audit `0.0222`, final `0.0250`, dev loss `2.2358`, mastered levels `0.0`, retention `null`, mean parameter-tokens `54,027,878,400`, FLOP proxy `563,497,458,517`, wall `17.72 s`.
  - `fixed_migration`: identical metrics to fixed_arch (`0.0556 / 0.0222 / 0.0250`, loss `2.2358`, masteries `0`); optimizer migration had zero measured effect.
  - `plateau_graph`: dev `0.0556`, audit `0.0222`, final `0.0250`, loss `2.2358`; growth triggered on seed 53 only.
  - `targeted_adapter_graph`: dev `0.0556`, audit `0.0222`, final `0.0250`, loss `2.2358`; adapter growth triggered on seed 53 only.
  - `scheduled_conventional`: dev `0.0556`, audit `0.0222`, final `0.0278`, loss `2.2278`; 2 scheduled block growths per seed, stopped at comparable budget (~step 233).
  - `scheduled_graph`: dev `0.0500`, audit `0.0194`, final `0.0278`, loss `2.2023`; 2 scheduled block growths per seed, stopped at comparable budget.
- **Mastery/progression/compute-to-mastery/retention:** no mastery events, no progression events, all compute-to-mastery entries `null`, all retention values `null`/undefined (no mastered family/level). Fixed small transformer did not achieve functional mastery; growth comparisons are negative/inconclusive.
- **Paired comparisons:** optimizer migration `fixed_migration vs fixed_arch` mean diff `0.0` on dev/audit accuracy and loss; structural growth `scheduled_graph vs fixed_migration` mean dev acc `-0.00556`, audit acc `-0.00278`, loss `-0.02544`; graph vs conventional `scheduled_graph vs scheduled_conventional` mean dev acc `-0.00556`, audit acc `-0.00278`, loss `-0.02544`; plateau/targeted vs fixed migration accuracy diffs `0.0`.
- **Accuracy by difficulty (mean across five families; dev/audit):** fixed/conventional/plateau/targeted/migration D1 `0.1167/0.0417`, D2 `0.0500/0.0250`, D3 `0/0`; scheduled_graph D1 `0.1083/0.0250`, D2 `0.0333/0.0333`, D3 `0.0083/0`. Per-family/level values in `report.json`.
- **Failures:** all-arm development/audit/final category counts dominated by wrong value (`1663/1638/1694`), wrong pattern (`344/396/385`), empty/unsupported (`23/70/23`), format/non-numeric (`12/9/2`), correct (`118/47/56`). Representative seed-52 fixed_arch failures: `PATTERN: ebebebeb -> NEXT: ` expected `e`, generated `a\n`; `PATTERN: efefefefef -> NEXT: ` expected `e`, generated `a\n`.
- **Cost reconciliation:** all 18 results reconcile exactly; totals across runs wall `329.29 s`, input tokens `7,669,248`, selection processed tokens `2,760,556`, final processed tokens `3,104,953`, evaluation tokens `5,883,664`, parameter-tokens `977,249,906,688`, attention-aware FLOP proxy `10,565,546,471,136`; max peak CUDA `71.93 MB`, max process memory `1,917.23 MB`.
- **Evidence committed (no checkpoints):** `docs/evidence/adaptive-neural-graph-m4.1-full/{protocol.json,init.json,tokenizer.json,training_frozen.json,report.json,results.json,summary.json,findings.md}`. Local model checkpoints remain in `outputs/m4.1-full-gpu` and are not committed.
- **Interpretation:** negative/inconclusive exploratory result; no functional mastery or architecture/growth/migration advantage. Preserve negative results and undefined retention; no policy promotion. Full metrics and methodology details are in `docs/evidence/adaptive-neural-graph-m4.1-full/findings.md`.

## Proposed full M4.1 experiment configuration (historical proposal; executed with binding budget correction recorded above)
Use the Python API with fresh audit/final split seeds generated and frozen at protocol creation (audit/final seeds omitted below on purpose; do not reuse M4 seeds/results):

```python
from seedcode.experiments.adaptive_graph.m41 import create_m41_protocol, run_m41_experiment, save_m41_report
from seedcode.neural_graph.budgets import ResourceBudget

settings = dict(
    seeds=(52, 53, 54),
    max_difficulty=3,
    train_examples_per_level=24,
    development_examples_per_level=8,
    audit_examples_per_level=8,
    final_examples_per_level=8,
    data_seed=20280101,
    development_seed=20280102,
    # audit_seed / final_seed intentionally fresh random at create_m41_protocol
    context_length=192,
    batch_size=8,
    hidden_size=64,
    num_layers=2,
    num_heads=4,
    dropout=0.0,
    max_parameters=5_000_000,
    max_steps=300,
    eval_every=25,
    mastery_threshold=0.80,
    retention_floor=0.50,
    plateau_patience=3,
    plateau_min_improvement=0.01,
    scheduled_growth_steps=(100, 200),
    adapter_width=8,
    max_growth_events=2,
    learning_rate=0.001,
    weight_decay=0.01,
    warmup_steps=10,
    min_lr=0.0,
    functional_max_tokens=16,
    budget=ResourceBudget(
        max_parameter_tokens=2_000_000_000_000,
        max_estimated_flops=50_000_000_000_000,
        max_wall_seconds=7200.0,
        max_disk_mb=2048.0,
        max_memory_mb=4096.0,
    ),
    device="cuda",
)
protocol = create_m41_protocol(**settings)
report = run_m41_experiment(protocol, device="cuda")
save_m41_report(report, "outputs/m4.1-calibration-report.json")
```

Proposed resource estimate (not measured): tokenizer vocab 76; base 2-block model 117,248 parameters; 3/4-block grown models 167,232 / 217,216 parameters; 18 arm/seed runs (6 arms × 3 seeds), 300 steps each, 460,800 input tokens per arm; ≈1.35×10^12 parameter-tokens total, ≈1.2×10^13 attention-aware training FLOP proxy plus evaluation; peak CUDA memory well under 1 GB plus context; no large checkpoints are saved by the M4.1 runner (only JSON results/report), disk small; provisional wall estimate 15–45 minutes on the GTX 1060; budgets provide safety caps.

## Limitations
- The five synthetic families and exact-match answer scoring are calibration tools, not broad code benchmarks; three seeds are exploratory and the result is negative/inconclusive.
- Workspace runner executed the full experiment with checkpoint/freeze support; no interactive CLI resume was needed for this uninterrupted run. The M4.1 workspace and checkpoints are local (not committed).
- Plateau/targeted growth did not trigger on every seed under the corrected matched compute budget (they did not reach plateau condition before budget/step end on seeds 52/54); no functional mastery was reached so compute-to-mastery and retention remain null/undefined.
- Growth comparisons remain underpowered/inconclusive given zero mastery and small seed count; they do not support graph architecture or efficiency claims.
- Negative results, undefined retention and inconclusive comparisons are preserved; no promotion or M5 work follows.

## Next action
Stop for independent review of the completed full M4.1 experiment and evidence in `docs/evidence/adaptive-neural-graph-m4.1-full/`. Do not start M5, merge `main`, tune against audit data, or execute additional experiments without approval.
