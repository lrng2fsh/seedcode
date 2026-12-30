# Adaptive neural graph — progress and handoff

Status: M1 implemented, M1 review findings addressed, M2 implemented, M2 review findings addressed, M3 implemented and verified, M3 architectural review findings addressed, M4 matched-budget benchmark implemented with CPU/CUDA smoke evidence, and M4 scientific review findings addressed. Commits: M1 `78c5515`, M1 review fixes `74888aa`, M2 implementation `7a6b213`, M3 implementation `77f5594`, M3 review fixes + M4 implementation `eb74e8a`, M4 scientific review fixes `8370748` (progress evidence commit follows). Baseline: `275e4493890bdb2e67925706432063ebe1471e11` (merged PR #9). Branch: `research/adaptive-neural-graph`. M5 has not been started, the full experiment has not been executed, and `main` has not been merged.

Read [implementation specification](adaptive-neural-graph-spec.md) in full.

## Milestones
- [x] M1 equivalent graph model and parity tests
- [x] M2 function-preserving growth
- [x] M3 persistence and training intervals
- [x] M4 matched-budget benchmark
- [ ] M5 bounded graph evolution
- [ ] M6 continual learning and curiosity

## Coding agent starting instruction
M1–M4 (including the M4 scientific-review corrections) are implemented only on `research/adaptive-neural-graph`. Inspect actual source and tests, preserve TinyCodeModel and default behavior, and stop for review before M5. Do not start M5 or M6, run the full experiment without approval, merge `main`, change GPU drivers, replace PyTorch, fabricate evidence, or tune against audit tasks. Full-scale M4 experiments have not been run; the M4 evidence below is protocol/CLI validation, corrected-methodology tests and small CPU/CUDA smoke only. For the next milestone, review the M4 scientific-review evidence and explicit methodology corrections first.

## M1 implementation summary
- `seedcode/neural_graph/schema.py`: frozen `NodeSpec`, `EdgeSpec`, `GraphSpec`; canonical JSON (`sort_keys`, compact separators, no NaN/Infinity), deterministic node/edge ordering and SHA256; `GraphSpec.create` / `to_dict` / `from_dict` / `canonical_json`.
- `seedcode/neural_graph/validation.py`: allowlisted node types (`input`, `transformer_block`, `identity`, `residual_adapter`, `sum`, `output`), model-config checks, unique input/output, typed ports, contiguous sum ports, duplicate/unknown edges, cycles, reachability both directions, unsupported schema versions, deterministic Kahn topological order with node-id tie breaking, parameter estimate and 5M budget cap.
- `seedcode/neural_graph/nodes.py`: `IdentityNode`, zero-output-projection `ResidualAdapterNode`, shape-checked `SumNode`, and module factory reusing existing `TransformerBlock`.
- `seedcode/neural_graph/compiler.py`: validated compilation to `CompiledGraph` with `nn.ModuleDict` keyed by stable node IDs and hidden-tensor execution in topological order.
- `seedcode/neural_graph/model.py`: `GraphCodeModel` wraps embeddings, positional embeddings, dropout, final LayerNorm and tied LM head; hidden computation runs through the compiled graph. Implements `forward`, `generate`, `param_count`, `footprint_mb`, `save`, `load`, and `from_transformer(parent)` (copies all parent parameters/buffers, tying, device, dtype and training mode without mutating parent).
- `seedcode/neural_graph/persistence.py`: M1 checkpoint round trip (graph spec + graph SHA256 + state dict, atomic temp-file replace, hash validation on load).
- `seedcode/neural_graph/morphism.py`, `mutation.py`, `optimizer_state.py`: M2/M3 functionality added in later commits.
- `tests/test_neural_graph.py`: M1 parity and validation coverage.

## M1 review findings addressed (`74888aa`)
1. Node ID validation now rejects periods/underscores and reserved attribute names (`keyword`, `nn.Module`/`nn.ModuleDict` attributes and wrapper names); edge IDs are explicit, validated and included in canonical serialization.
2. `GraphCodeModel.from_transformer` saves and restores global CPU and CUDA RNG state around construction/copy; `apply_morphism` does the same around seeded new-module initialization.
3. Duplicate model-configuration and node-parameter keys (including non-string keys) are rejected before canonical serialization.
4. Graph topology is authoritative for layer count: `GraphCodeModel.config.num_layers` is synchronized to the number of `transformer_block` nodes; `GraphSpec.model_config.num_layers` remains source metadata and this semantic is documented.
5. Hidden-tensor execution logic is consolidated in `CompiledGraph.execute_hidden`; `GraphCodeModel._run_hidden` only validates shape and delegates.
6. `SumNode` validates tensor type, shape, dtype and device compatibility at runtime.
7. `load_graph_model` uses `torch.load(..., weights_only=True)` with a compatibility fallback only when that keyword is unsupported.

Regression tests for all seven findings were added to `tests/test_neural_graph.py`.

## M2 implementation summary (`7a6b213`)
- `morphism.py`: immutable `MorphismRecord` with deterministic canonical JSON/SHA256, parent graph hash, parent checkpoint state hash, operation, seed, changed/added/removed IDs, tensor mapping, and parameter delta. `state_dict_sha256` hashes sorted state tensors.
- `mutation.py`:
  - `insert_identity_block(graph_or_model, edge_id, seed=...)` splits the selected edge and inserts a pre-norm `transformer_block` with zero attention output projection (`attn.proj`) and zero MLP final projection (`mlp.2`), other parameters seeded normally.
  - `add_residual_adapter(graph_or_model, edge_id, width, seed=...)` inserts a residual adapter with zero residual output projection.
  - `apply_morphism(parent_model, operation, edge_id, width=None, seed=...)` constructs the child `GraphCodeModel`, copies unchanged wrapper/old-node tensors by stable node ID, preserves tied embeddings, device, dtype and training mode, leaves the parent unchanged, and returns the full model-level record with tensor mapping. Unsupported operations raise `GrowthNotImplementedError`; invalid edges and budget excesses raise `GraphValidationError`.
  - `mutate_graph` dispatches only the allowlisted M2 operations.

## M2 review findings addressed (`77f5594`)
1. Schema v2 requires explicit edge IDs. `migrate_graph_dict(data, expected_sha256=...)` explicitly migrates legacy v1 graphs (including original M1 edges without `id`) only after verifying the original legacy hash computed by `legacy_graph_sha256`; legacy v1 graphs that already had edge IDs preserve those IDs. `load_graph_model` uses this migration for old `.pt` checkpoints, and mismatched/tampered legacy hashes are rejected.
2. Graph-only vs model-level growth semantics are explicit in `MorphismRecord.scope` (`"graph_only"` or `"model"`) and `weight_preserving_initialization` (must be false for graph-only and true for model-level). Graph-level calls return topology-only records with empty tensor mappings; only `apply_morphism` performs weight-preserving initialization. Old records without these fields remain readable via `from_dict`.
3. Configurable parameter budgets propagate through `GraphCodeModel.max_parameters`, graph-only mutations (`max_parameters=`), `apply_morphism` (defaults to the parent model budget, or explicit override), legacy `.pt` checkpoint save/load, and M3 artifact manifests/loading (manifest budget by default, optional load override). Validation rejects growth/loading above the active budget.
4. `state_dict_sha256` and `tensor_sha256` use deterministic raw byte views that work for FP32/FP16/BF16 (including scalar/empty tensors); the FP32 state-dict hash remains compatible with the M2 numpy-based byte layout.
5. Legacy checkpoint loading, artifact loading, `GraphCodeModel.from_transformer`, growth, and trainer checkpoint loading preserve global CPU/CUDA RNG state around model construction/initialization; verified by regression tests including failing/corrupt loads.
6. Outdated milestone instructions and the old M3 `NotImplementedError` stub test were replaced with current M1–M3 status and implementation checks.

Regression tests for these findings are in `tests/test_neural_graph_m3.py`.

## M3 implementation summary (`77f5594`)
- `schema.py`: `adaptive-neural-graph-v2`; `migrate_graph_dict`, `legacy_graph_sha256`, `GraphMigrationError`; current v2 requires edge IDs.
- `morphism.py`: deterministic FP32/FP16/BF16 `state_dict_sha256` / `tensor_sha256`; explicit scope/weight-preserving fields on `MorphismRecord`.
- `persistence.py`:
  - Legacy `.pt` checkpoint save/load remains supported (`save_graph_model`, `load_graph_model`, including verified v1 migration, stored budget, and RNG preservation); `GraphCodeModel.load` accepts either a legacy file or an artifact directory.
  - Immutable artifact directories contain canonical `graph.json`, `weights.safetensors`, and self-hashing `manifest.json`. Manifest fields include manifest/graph/tensor/weights/tokenizer hashes, config, dtype, seed, parent version and parent hashes, mutation, metrics, implementation commit, max parameters, and tied-weight reconstruction metadata.
  - Safetensors omits tied `head.weight`; loading reconstructs the tied parameter and verifies tensor-state hashes, graph/file hashes, manifest self-hash, required keys, dtype, and model key sets. Safetensors is an optional graph feature dependency (`pyproject.toml` extra `graph = ["safetensors>=0.4"]`), imported lazily with an explicit error if unavailable.
  - Writes use same-directory temp files + fsync + `os.replace`; standalone artifacts publish a completed staging directory; store commits publish complete version directories; incomplete/interrupted writes clean staging and never change the active pointer. Legacy `.pt` writes are atomic as well.
  - `GraphArtifactStore`: immutable version directories plus atomic `active.json` pointer; parent/lineage metadata; `activate`, `rollback` (to parent or explicit version), `lineage`, `verify`, `load`, `list_versions`. Rollback only moves the pointer.
- `artifact_index.py`: optional stdlib `sqlite3` `ArtifactIndex` mirroring manifests into `graph_versions`, `graph_nodes`, `graph_edges`, `tensor_refs`, `mutation_records`, `active_models`. It stores hashes/shapes/dtypes/references only, never weight blobs; manifests remain authoritative and portable without the index.
- `optimizer_state.py`: stable parameter IDs (sorted `named_parameters` keys; tied duplicates omitted), `optimizer_parameter_ids`, `OptimizerMigrationReport`, `migrate_optimizer_state`, `create_adamw_optimizer`, `rebuild_adamw_optimizer`, `optimizer_state_by_parameter_id`. AdamW moments/step migrate only for unchanged parameter IDs with matching shape/dtype; new or mismatched IDs start fresh; dropped IDs are reported; `reset=True` clears all state as the explicit matched control.
- `interval_trainer.py`: `GraphTrainingConfig`, `GlobalStepScheduler`, `GraphIntervalTrainer`. Topology is fixed within each interval; interval boundaries rebuild AdamW and migrate (or explicitly reset) optimizer state; scheduled growth only occurs at validated interval boundaries and manual `apply_structural_change` rejects non-boundary calls. Scheduler global progress (`global_step`), data position and RNG state are preserved across boundaries and checkpoint resume and are never reset by the reset control; only optimizer state is reset in `reset_optimizer_on_growth=True` mode. Trainer checkpoints atomically publish a model artifact plus hashed trainer state/manifest (`optimizer` state, scheduler config/global step, RNG, data position, losses/LR history, boundary/growth records) and restore exact continuation.

## M3 architectural review findings addressed (`eb74e8a`)
1. Multi-operation structural mutations are transactional in `GraphIntervalTrainer` and `apply_morphism_plan`: all operations are applied to a local candidate chain and the optimizer/artifact boundary commits complete before model, optimizer, growth records, processed-boundary state or boundary history are changed. Any failure (including optional `GraphArtifactStore` commit failure) restores the old state and active artifact pointer; regression tests cover failed second operations, optimizer/moment preservation and unchanged artifact versions.
2. Training checkpoints persist and verify `dataset`, `tokenizer`, `split` and `batch_source` fingerprints. `GraphTrainingConfig` carries dataset/tokenizer/split/batch-source hashes; trainer state, checkpoint manifest and `expected_fingerprints` on resume reject any mismatch (including changed or tampered batch-source contents and external expected fingerprints).
3. Trainer checkpoint replacement is crash-recoverable with immutable checkpoint versions under `versions/<id>/` and an atomic `active.json` pointer. `save_checkpoint` never overwrites previous versions; `recover_trainer_checkpoint` explicitly selects the latest complete version after a crash/corrupt pointer. Tests cover pointer-write crashes, missing/corrupt pointers, interrupted writes and stale staging cleanup.
4. `GraphArtifactStore` verifies parent manifest, graph and tensor hashes at commit time and throughout lineage (`verify_lineage`, enabled by default in `verify`/`load`/`activate`). Parent overrides and mutation parent hashes must match the verified parent manifest; tampered ancestor weights/manifests/link fields are rejected.
5. `GraphArtifactStore` is integrated with training boundary persistence: when a trainer receives a store, it commits an initial version, pre-boundary trained snapshots when needed, and each growth operation version with parent/mutation hashes and boundary metrics; boundary history records artifact versions/manifest hashes. Tests verify lineage, model hashes and rollback to an earlier boundary.
6. Manual and scheduled boundary mutations have deterministic interaction: scheduled operations at a boundary run first in configured order, then manual operations; scheduled operations execute exactly once. Manual calls at an already processed scheduled boundary apply only the manual operation and never repeat/duplicate scheduled growth.
7. Configurable `ResourceBudget`/`ResourceMonitor` supports wall-time, disk, memory, token, parameter-token and estimated-FLOP budgets across graph training, trainer checkpoints and M4 workspace cumulative accounting. Tests cover each budget kind, deterministic memory/wall checks, disk promotion prevention, and workspace cumulative parameter-token budget exhaustion.

Regression tests for these seven findings are in `tests/test_neural_graph_review_fixes.py` (7 tests).

## M4 implementation summary (`eb74e8a`)
- `seedcode/experiments/adaptive_graph/`:
  - `protocol.py`: frozen, self-hashed `AdaptiveGraphProtocol` (`adaptive-neural-graph-m4-protocol-v1`) including seeds, architecture/growth schedule, data/suite fingerprints, pre-registered screening-gate thresholds and budgets. `create_protocol` freezes development/audit/final suite seeds before training; `load_protocol` verifies immutability.
  - `data.py`: deterministic synthetic sequence and code corpora split before windowing, deduplicated/disjoint splits, training-only `CharTokenizer` construction, dataset/tokenizer/split fingerprints and paired deterministic batch schedules.
  - `evaluation.py`: existing original functional exam (`make_suite`/`examine`), withheld composition (`procedural`) and depth-three (`deep_audit`) secondary suites, final untouched functional/corpus test evaluation, greedy generation with generated-token vs processed-context-token accounting, context-pair units, attention-aware FLOP proxies, retention-undefined propagation, prompt coverage/unsupported-task reporting, and suite fingerprint verification.
  - `arms.py`: all six arms A–F: A fixed small transformer; B fixed larger transformer at final grown capacity; C **conventional TinyCodeModel layer-count growth with exact-shape weight inheritance** (controlled layer-growth baseline, explicitly NOT full SeedCode population evolution/mutation/crossover/selection search); D graph growth with function-preserving initialization and optimizer migration; E same graph schedule with random initialization control; F graph wrapper fixed at final capacity. Paired seeds/data order/initial weights where applicable (A/C/D/E share base initial weights; B/F share final initial weights), memory/wall/disk/compute budgets, immutable trainer checkpoints and boundary artifact persistence.
  - `benchmark.py`: fresh workspace initialize, resumable run, resume, post-training freeze-before-audit evaluation, and report generation. Workspace contains `protocol.json`, `tokenizer.json`, per-seed/arm `result.json`/`progress.json`/checkpoints, `training_frozen.json`, `report.json`, `results.json` and workspace cumulative `budget_state.json`.
  - Report includes per-seed metrics, learning curves, parameter growth/mutation events, GPU/process/disk memory usage, functional accuracy/retention (null/undefined when reference solved zero tasks), prompt coverage/unsupported task IDs, final untouched test metrics, matched-token and matched-compute paired comparisons with per-seed differences and small-n uncertainty, both strongest accuracy and strongest efficiency baselines, aggregate statistics, pre-registered screening gate, and consistent cost accounting (training, checkpoint selection, checkpoint saving, post-freeze evaluation, search/rejected overhead).
- CLI: opt-in `graph-init`, `graph-run`, `graph-resume` and `graph-report` in `seedcode/api/cli.py`, preserving all prior default commands and behavior.

## M4 scientific review findings addressed (`8370748`)
1. Autoregressive evaluation now counts actual processed context tokens for every generation forward pass separately from generated tokens, tracks `forward_calls` and context-pair units `sum(B*T^2)`, and uses attention-aware FLOP proxies: forward `2*N*T + 4*L*H*sum(B*T^2)` and training `6*N*T + 12*L*H*sum(B*T^2)`. Reports distinguish generated tokens, processed context tokens, target tokens and context-pair units.
2. Retention is `None`/undefined whenever the reference model solved zero tasks on a suite (`retention_defined=false`, `reference_solved=0`). The screening gate rejects undefined retention with an explicit reason instead of treating it as automatically passing.
3. Matched-compute reporting uses nearest evaluation checkpoints to shared cumulative parameter-token thresholds, finer configurable evaluation/checkpoint intervals (protocol default `eval_every=10`; configurable fractions default `0.2..1.0`), explicit per-arm/per-threshold compute mismatch (`abs(selected-target)/target`), and a pre-registered maximum mismatch tolerance (`matched_compute_max_mismatch_fraction=0.10` default; configurable and persisted in protocol hash). Out-of-tolerance comparisons are flagged invalid.
4. Arm C is clearly labeled `conventional_layer_growth_weight_inheritance` in protocol/report/CLI documentation as conventional TinyCodeModel layer-count growth with exact-shape weight inheritance, explicitly not full SeedCode population evolution.
5. Reports identify both the strongest accuracy baseline (lowest mean final validation loss among non-D arms) and strongest efficiency baseline (highest mean learning efficiency among non-D arms). D's claimed efficiency advantage is tested against the strongest efficiency baseline (relative improvement and positive paired efficiency gain), while paired loss/accuracy and retention are reported against the strongest accuracy baseline.
6. Reports include per-seed paired differences for both baselines with small-n descriptive uncertainty (sample std, standard error, normal approximate interval, min/max), functional prompt coverage and unsupported task counts/IDs per suite, and explicit retention-defined flags.
7. Cost accounting now separates and consistently reconciles training updates, checkpoint selection validation, checkpoint saving, post-freeze evaluation, and search/rejected-trial overhead. Totals reconcile category-by-category for wall time, tokens charged (training input, selection processed, evaluation generated and evaluation processed distinct), parameter tokens and attention-aware FLOP proxy; workspace budget usage matches summed result costs.

Regression coverage added in `tests/test_adaptive_graph_m4.py` (8 tests total): processed-token/attention-FLOP unit accounting, undefined retention when reference solved zero, unsupported-task/coverage reporting, protocol matched-compute tolerance validation and nearest-checkpoint selection, dual-baseline gate selection, arm C labeling, per-seed paired differences/uncertainty, cost reconciliation and workspace-budget agreement.

## M4 evidence log
- Date: 2026-12-30
- Environment: Windows 10 (10.0.19045), `.venv`, Python `3.12.0`, PyTorch `2.7.1+cu118`, `safetensors 0.8.0`, CUDA available on `NVIDIA GeForce GTX 1060`.
- Focused tests command:
  - `.venv\Scripts\python.exe -m pytest tests/test_neural_graph.py tests/test_neural_graph_m2.py tests/test_neural_graph_m3.py tests/test_neural_graph_review_fixes.py tests/test_adaptive_graph_m4.py -q`
  - Result: `54 passed in 34.33s`
- Full suite command:
  - `.venv\Scripts\python.exe -m pytest -q`
  - Result: `229 passed in 92.43s (0:01:32)`
- Skipped tests: none in this environment (CUDA tests executed on GTX 1060; explicit skip guards remain for CPU-only machines).
- M3 review regression coverage: transactional multi-op failure preserving model/optimizer/growth/boundary/artifact state; dataset/tokenizer/split/batch-source checkpoint fingerprint verification; immutable checkpoint versions + atomic pointer + explicit recovery + corrupt/missing pointer recovery + interrupted write cleanup; artifact lineage parent manifest/graph/tensor/override/mutation hash verification; training boundary `GraphArtifactStore` integration with lineage/rollback; manual vs scheduled boundary ordering/once-only behavior; all six budget kinds and workspace cumulative budget enforcement.
- M4 protocol/data coverage: frozen protocol round trip and tamper rejection; training-only tokenizer equality to tokenizer fit on train split; documented charset coverage without evaluation prompts in training; deduplicated disjoint splits; deterministic paired batch schedules; suite fingerprints; six-arm topology/initial-pairing/capacity and growth-schedule checks.
- M4 smoke CLI (CPU, 2 paired seeds × 6 arms, `max_steps=2`, hidden 16, context 128, tiny evaluation settings):
  - Workspace: `C:\Users\kevinx\AppData\Local\Temp\opencode\m4-science-cpu-smoke`
  - Commands: `graph-init` with `--seeds 42 43 --max-steps 2 --interval-steps 1 --eval-every 1 --context 128 --batch-size 2 --hidden 16 --layers 1 --heads 2 --growth-blocks 1 --learning-rate 0.01 --train-doc-count 16 --validation-doc-count 6 --development-doc-count 4 --audit-doc-count 4 --final-doc-count 6 --functional-variants 1 --functional-max-tokens 4 --composition-count 4 --deep-count 4 --development-suite-seed 111 --audit-seed 222 --final-seed 333 --device cpu --max-wall-seconds 600 --max-disk-mb 512 --max-memory-mb 4096 --max-parameter-tokens 500000000 --max-estimated-flops 5000000000 --matched-compute-fractions 0.2 0.4 0.6 0.8 1.0 --matched-compute-max-mismatch-fraction 0.10`, then `graph-run --workspace ... --device cpu`, then `graph-report --workspace ...`.
  - Result: exit 0, protocol `b2a915039fddb277...`, 12 arm results, CPU wall for init+run+report `24.88s`; first-arm accounting example: evaluation `generated_tokens=160` vs `processed_tokens=11,600`, `context_pair_units=876,528`, `forward_calls=162`, attention-aware eval proxy `217,198,592`, total proxy `293,507,072`; `retention_defined` all suites false (reference solved zero tasks); prompt coverage 1.0 all suites; strongest accuracy baseline `C`, strongest efficiency baseline `A`; matched-compute tolerance 0.10 with tiny-grid mismatch flagged out-of-tolerance (`False`). Workspace budget usage: `parameter_tokens=54,419,456`, `estimated_flops=4,658,661,344`, `tokens=162,097`, `peak_process_memory_mb=417.30`, `peak_disk_mb=9.73`, `wall_seconds=7.81`; screening gate `qualified=false` (smoke only).
- M4 smoke CLI (CUDA GTX 1060, 1 seed × 6 arms, same tiny settings except `--device cuda`):
  - Workspace: `C:\Users\kevinx\AppData\Local\Temp\opencode\m4-science-cuda-smoke`
  - Result: exit 0, protocol `efaf242715a6c186...`, 6 arm results, CUDA wall for init+run+report `22.41s`; first-arm accounting: evaluation `generated_tokens=160`, `processed_tokens=11,600`, `context_pair_units=876,528`, `forward_calls=162`, eval proxy `217,198,592`, peak device memory `18.48 MB`; training proxy `33,914,880`; total proxy `293,507,072`; workspace budget usage: `parameter_tokens=27,209,728`, `estimated_flops=2,410,515,488`, `tokens=84,935`, `peak_device_memory_mb=18.88`, `peak_process_memory_mb=1,908.14`, `peak_disk_mb=4.87`, `wall_seconds=5.15`; strongest accuracy baseline `B`, strongest efficiency baseline `A`; screening gate `qualified=false` (smoke only). Device/CPU transfer and CUDA generation paths exercised.
- Resumability/tamper tests: partial workspace stops after selected training arms without freezing/evaluating audit data; `graph-resume` completes remaining arms and evaluation; tampered protocol/tokenizer rejected; mid-arm checkpoint resume exercised in the test suite; all arms freeze before audit evaluation marker is validated.
- Smoke functional accuracy was zero (expected for tiny 2-step models and 1-variant/4-token evaluation); smoke validates protocol, arms, checkpointing, budgets, corrected evaluation accounting, retention/coverage reporting, costs, reports and CLI, not scientific performance. No full-scale experiment was executed.
- M4 limitations: full-scale benchmark results, calibrated wall-time/VRAM measurements and scientific conclusions are pending; smoke uses tiny models/steps and subset seeds; arm C is conventional TinyCodeModel layer-growth with weight inheritance, not full SeedCode population evolution; growth schedules are fixed and pre-registered so autonomous-versus-random/fixed schedule search is later work; parameter-token work and attention-aware FLOPs are explicitly proxies (forward `2*N*T + 4*L*H*sum(B*T^2)`, training `6*N*T + 12*L*H*sum(B*T^2)`) rather than measured hardware FLOPs; tiny 2-step smoke matched-compute checkpoints are intentionally too coarse for the 10% mismatch tolerance, so the report flags those comparisons invalid; three seeds are exploratory, undefined retention is not treated as success, and the screening gate is not statistical significance or promotion; no M5/M6 or `main` merge.

## M4 full-experiment commands and estimated resources (GTX 1060 6 GB)
No full-scale run was executed. The following pre-registered-style command is suitable after review; it uses fresh random audit/final suite seeds frozen in `protocol.json` at init (pass `--audit-seed`/`--final-seed` only to replay an existing audit protocol, never to tune). Use a fresh workspace:

```powershell
git fetch origin
git switch research/adaptive-neural-graph
git pull
.venv\Scripts\python.exe -m pytest -q

$ws = "outputs\m4-adaptive-graph-gpu"
if (Test-Path $ws) { throw "Use a fresh workspace: $ws" }
.venv\Scripts\python.exe -m seedcode.api.cli graph-init --workspace $ws --seeds 42 43 44 --max-steps 200 --interval-steps 40 --eval-every 10 --context 192 --batch-size 8 --hidden 64 --layers 2 --heads 4 --growth-blocks 2 --max-parameters 5000000 --learning-rate 0.001 --weight-decay 0.01 --dropout 0.0 --warmup-steps 10 --train-doc-count 96 --validation-doc-count 24 --development-doc-count 12 --audit-doc-count 8 --final-doc-count 24 --functional-variants 8 --functional-max-tokens 64 --composition-count 16 --deep-count 16 --device cuda --max-wall-seconds 14400 --max-disk-mb 4096 --max-memory-mb 4096 --max-parameter-tokens 1200000000000 --max-estimated-flops 50000000000000 --matched-compute-fractions 0.2 0.4 0.6 0.8 1.0 --matched-compute-max-mismatch-fraction 0.10
.venv\Scripts\python.exe -m seedcode.api.cli graph-run --workspace $ws --device cuda
# If interrupted (Ctrl-C/power loss): rerun the frozen workspace with:
.venv\Scripts\python.exe -m seedcode.api.cli graph-resume --workspace $ws --device cuda
.venv\Scripts\python.exe -m seedcode.api.cli graph-report --workspace $ws
```

Estimated resources for those exact settings (calculated from model/window counts and attention-aware proxies; not a measured full run):
- Models: vocab 99; A/base 118,720 parameters (2 blocks); B/F/final 218,688 parameters (4 blocks); D/C/E grow 118,720 → 218,688 at boundaries 40 and 80.
- Training work: 18 arm runs (3 seeds × 6 arms), 3,600 optimizer steps total; 307,200 input tokens per arm; parameter-token work per seed ≈ A 36.47B, B 67.18B, C/D/E 57.97B, F 67.18B; total ≈ 1.034×10^12 parameter-tokens; attention-aware training FLOP proxy for the three seeds ≈ 8.95×10^12 (formula `6*N*T + 12*L*H*sum(B*T^2)`; not measured FLOPs). Evaluation generation/corpus cost depends on stopping lengths; worst-case rough estimate for this protocol is ≈1.2×10^13 proxy FLOPs, so the 5×10^13 workspace cap leaves headroom.
- Matched-compute resolution: `eval-every 10` produces 21 checkpoints per arm (steps 0,10,...,200), 378 checkpoint versions across 18 arms; shared thresholds are 0.2/0.4/0.6/0.8/1.0 of the minimum arm's final parameter-token work with explicit mismatch reporting and a pre-registered 10% maximum mismatch tolerance. Tiny 2-step smoke cannot meet 10%; the full command must verify `matched_compute.all_seeds_thresholds_within_tolerance` in the report before using matched-compute conclusions.
- Memory: parameters+optimizer < 10 MB; expected peak CUDA allocated ≪ 1 GB plus PyTorch CUDA context (< ~1 GB total observed on tiny smoke 18.9 MB allocated with ~1.9 GB process RSS); 4 GB workspace budget leaves headroom under 6 GB VRAM.
- Disk: 378 checkpoint version directories plus boundary artifact snapshots estimated roughly 0.8–1.8 GB with attention-aware checkpoint state; 4 GB disk budget is conservative. Verify free space before running.
- Wall time: provisional estimate roughly 15–60 minutes on the GTX 1060 depending on evaluation generation and checkpoint serialization throughput; CPU fallback may take multiple hours. The 4-hour `--max-wall-seconds` budget is a safety cap; run a small pilot first if timing on the target machine is unknown. Do not claim efficiency from equal steps; use `report.json` matched-token and matched-compute comparisons, dual strongest baselines, uncertainty fields, coverage/unsupported tasks, retention-defined flags and reconciled cost accounting.

## M3 evidence log
- Date: 2026-12-30
- Environment: Windows 10 (10.0.19045), `.venv`, Python `3.12.0`, PyTorch `2.7.1+cu118`, CUDA available on `NVIDIA GeForce GTX 1060`, `safetensors 0.8.0` (installed locally for graph feature; optional extra `graph` added to `pyproject.toml`).
- Focused tests command:
  - `.venv\Scripts\python.exe -m pytest tests/test_neural_graph.py tests/test_neural_graph_m2.py tests/test_neural_graph_m3.py -q`
  - Result: `39 passed in 11.85s`
- Full suite command:
  - `.venv\Scripts\python.exe -m pytest -q`
  - Result: `214 passed in 72.41s (0:01:12)`
- Skipped tests: none in this environment (CUDA tests executed on GTX 1060; explicit skip guards remain for machines without CUDA).
- Legacy migration/compatibility: old v1 edge-less graphs migrate to v2 with deterministic edge IDs only after original-hash verification; legacy v1 graphs with IDs preserve IDs; tampered legacy hashes/graphs rejected; legacy `.pt` checkpoints load with budget and RNG preservation and FP32 logits/loss parity.
- Schema/growth semantics: graph-only growth records have `scope="graph_only"`, `weight_preserving_initialization=False` and empty tensor mappings; model-level growth records have `scope="model"` and `True`; backward-compatible record parsing verified.
- Budget propagation: parent custom budget rejects over-budget growth; explicit override allows growth and persists in artifact manifest and legacy checkpoint; artifact load override rejects under-budget loading; near-cap graph growth respects default 5M cap and explicit larger budget.
- Hashing: deterministic FP32/FP16/BF16 (and scalar/empty) state/tensor hashes; FP32 state hash matches previous byte layout; half-precision artifact roundtrips preserve dtype/state hash and tied weights.
- Artifact roundtrip: manifest fields/hashes and active pointer verified; safetensors omits `head.weight` and load reconstructs tied identity; logits/loss parity with source model; standalone artifact directory also loads via `GraphCodeModel.load`.
- Corruption rejection: manifest content tamper, manifest self-hash tamper, graph-file tamper, weights-file tamper, missing files, self-consistent manifest with wrong tensor hash, and corrupt active pointer all rejected with explicit artifact errors.
- Interrupted writes/atomicity: injected failure during weights write leaves prior active version loadable, removes staging/partial target, ignores stale staging directories; legacy checkpoint write failure leaves old file bytes intact.
- Rollback/lineage: parent→identity-block child→adapter grandchild chain records parent manifest/graph/checkpoint lineage and mutation scope; pointer-only rollback to parent/grandparent restores exact model hashes; immutable version bytes unchanged.
- Optimizer migration/reset: all unchanged matching-shape/dtype parameters retain AdamW moments and step (cloned, non-aliased), new parameters remain fresh until first step, mismatched shape/dtype resets state, dropped IDs reported; explicit reset clears all state and restores step count to 1 after first new step.
- Trainer intervals: schedule boundary validation, mid-interval structural change rejection, boundary rebuild/migration, new-node state initialized normally, global-step LR schedule continuity, and reset-control match on scheduler/data/global progress with distinct optimizer state/losses; boundary checkpoint resume does not reapply growth.
- Uninterrupted vs resumed training: dropout-enabled graph training with two scheduled growth boundaries; saving after one mid-interval step and resuming restores losses, LR history, data position, RNG (CPU/CUDA), optimizer state, graph hash, boundary history and final weights within tolerance (and exact final CPU RNG state).
- CPU/CUDA transfer: artifact saved on CPU loads on CUDA with tied identity/state hash and logits/loss parity; artifact saved on CUDA loads back on CPU with exact state hash; legacy CUDA checkpoint loads on CPU.
- Optional SQLite index: indexes versions/nodes/edges/tensor refs/mutations/active model; tensor_refs contain text hashes/shapes/dtypes only; artifact directory remains loadable after copying without the DB.
- Known limitations (at M3 completion): M3 added no M4 benchmark, architecture search, removal operators, or M5/M6 evolution; trainer uses a global-step warmup/cosine schedule rather than persisting arbitrary external `torch.optim.lr_scheduler` internals; data position is resumable for sequence/callable batch sources; RNG restoration covers PyTorch CPU/CUDA RNG (the graph trainer does not use Python/numpy RNG); reset control resets optimizer state at every interval boundary including no-growth boundaries, while scheduler progress, data position and RNG are preserved for both migrate and reset controls; SQLite index is optional and not authoritative; safetensors is required for M3 artifacts only (legacy `.pt` checkpoints still load without it if PyTorch can load them).

## M2 evidence log
- Date: 2026-12-29
- Environment: Windows, `.venv`, PyTorch `2.7.1+cu118`; CUDA available on `NVIDIA GeForce GTX 1060`.
- Focused tests command:
  - `.venv\Scripts\python.exe -m pytest tests/test_neural_graph.py tests/test_neural_graph_m2.py -q`
  - Result: `21 passed in 9.11s`
- Full suite command:
  - `.venv\Scripts\python.exe -m pytest -q`
  - Result: `196 passed in 66.70s`
- Trained-parent tests: a TinyCodeModel parent was trained with AdamW on a fixed batch (loss verified to decrease) before conversion/growth; parity was checked on independent batch tensors at `atol=1e-6, rtol=1e-5`.
- Identity block insertion: eval logits/loss parity before/after; new `attn.proj` and `mlp.2` weights/biases exactly zero; other new parameters nonzero; `parameter_delta == 3280` for hidden 16; new output projections receive nonzero gradients; freezing all old parameters and training only the new block reduced loss and made projections nonzero; unchanged tensors copied exactly by node ID; parent TinyCodeModel and GraphCodeModel weights unchanged; tied weights retained; same seed reproduces identical child weights and record SHA; different seed changes new weights.
- Residual adapter insertion: eval parity; new `up` projection zero and `down` nonzero; `parameter_delta == 280` for hidden 16/width 8; output projection gradients nonzero; freezing old parameters and training only the adapter reduced loss and produced nonzero `up`; record deterministic; parent unchanged.
- Repeated growth: identity block → identity block → residual adapter from a trained parent chain preserved eval parity with the original parent, synchronized `config.num_layers` to the topology (4 blocks at the final step), unique edge IDs, and chained parent graph/checkpoint hashes.
- Validation/budget: missing edge and invalid adapter width rejected; unsupported operations rejected; a valid graph at 4,999,904 parameters rejects identity-block and adapter growth that would exceed the 5M cap.
- Deterministic records: canonical JSON round trip, equal SHA for repeated graph-level/mutation calls with equal seed/parent, different SHA for different seed, and model-level tensor mapping marks all new-node state keys as `None` while unchanged keys map to themselves.
- CUDA smoke: M1 transformer-to-graph parity plus M2 identity and residual-adapter growth parity on GTX 1060 passed; child/new parameters retained CUDA device and float32 dtype.
- Skipped tests: none in this environment (CUDA tests executed; explicit skip guards remain for machines without CUDA).
- Known limitations: M2 supports only edge-splitting identity-block and residual-adapter growth; no arbitrary width/head changes, no removal, no architecture search, no M3 persistence/manifest/safetensors, no M4 benchmarks. New-node initialization is deterministic for a given parent graph, edge and seed, but stochastic training trajectories are not expected to match the parent after optimizer steps.

## M1 evidence log
- Date: 2026-12-29
- Environment: Windows, Python virtualenv `.venv`, PyTorch `2.7.1+cu118`; CUDA available on `NVIDIA GeForce GTX 1060` (smoke test ran, not skipped).
- Focused tests command:
  - `.venv\Scripts\python.exe -m pytest tests/test_neural_graph.py -q`
  - Result: `9 passed in 8.08s`
- Full suite command:
  - `.venv\Scripts\python.exe -m pytest -q`
  - Result: `184 passed in 68.86s`
- CPU FP32 parity: fixed-seed eval logits and loss match TinyCodeModel at `atol=1e-6, rtol=1e-5`; parameter count matches (`7376` for the test config); parent state dict unchanged; weight tying identity (`head.weight is tok_emb.weight`) preserved; causal prefix invariance and context bound checked.
- Gradient and optimizer parity: all corresponding parameter gradients and one AdamW step match at `atol=1e-6, rtol=1e-5` with dropout disabled.
- CUDA smoke: eval logits/loss parity on GTX 1060 passed at `atol=1e-6, rtol=1e-5`; model parameters and buffers retained CUDA device and float32 dtype.
- Serialization/checkpoint: reordered node/edge inputs produce identical canonical JSON/SHA256; frozen specs reject mutation; checkpoint round trip restores graph hash, config, parameter count, tied weights and logits/loss.
- Validation: invalid graph cases rejected (cycle, duplicate ID/edge, missing/duplicate input or output, unsupported node type/schema, unknown endpoints, bad ports, disconnected node, sum arity/ports, invalid model config, bad adapter params, parameter budget exceeded). All allowlisted node types compile; sequential `from_transformer` uses one `transformer_block` node per existing block.
- Skipped tests: none in this environment (CUDA smoke executed; tests include explicit skip condition for machines without CUDA).
- Known limitations (at M1 completion): M1 only; no structural growth, architecture search, optimizer migration, safetensors/manifest DB index, benchmarks, or evolution. Checkpoint format is M1 torch checkpoint; M3 persistence requirements were future work at that point (now implemented in `77f5594`). `GraphCodeModel` state-dict keys use `node_modules.block_i.*`; parent `TinyCodeModel` keys remain unchanged.

## Next action
Stop for review before M5. M5 (bounded graph evolution) and M6 require review of the M4 scientific-review corrections and evidence plus explicit go-ahead; the full three-seed M4 experiment has not been executed and requires approval on a fresh workspace with the resource caps above. Do not merge `main`, execute the full experiment, or start M5 automatically.
