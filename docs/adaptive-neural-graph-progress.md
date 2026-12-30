# Adaptive neural graph — progress and handoff

Status: M1 implemented, M1 review findings addressed, M2 implemented, M2 review findings addressed, and M3 implemented and verified. Commits: M1 `78c5515`, M1 review fixes `74888aa`, M2 implementation `7a6b213`, M3 implementation `77f5594` (progress evidence commit follows). Baseline: `275e4493890bdb2e67925706432063ebe1471e11` (merged PR #9). Branch: `research/adaptive-neural-graph`. M4 has not been started and `main` has not been merged.

Read [implementation specification](adaptive-neural-graph-spec.md) in full.

## Milestones
- [x] M1 equivalent graph model and parity tests
- [x] M2 function-preserving growth
- [x] M3 persistence and training intervals
- [ ] M4 matched-budget benchmark
- [ ] M5 bounded graph evolution
- [ ] M6 continual learning and curiosity

## Coding agent starting instruction
M1–M3 are implemented only on `research/adaptive-neural-graph`. Inspect actual source and tests, preserve TinyCodeModel and default behavior, and stop for review before M4. Do not start M4, merge `main`, change GPU drivers, replace PyTorch, fabricate evidence, or tune against audit tasks without explicit review/go-ahead. For the next milestone, follow the M4 section of the specification and review the M3 evidence below first.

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
- Known limitations: M3 adds no M4 benchmark, architecture search, removal operators, or M5/M6 evolution; trainer uses a global-step warmup/cosine schedule rather than persisting arbitrary external `torch.optim.lr_scheduler` internals; data position is resumable for sequence/callable batch sources; RNG restoration covers PyTorch CPU/CUDA RNG (the graph trainer does not use Python/numpy RNG); reset control resets optimizer state at every interval boundary including no-growth boundaries, while scheduler progress, data position and RNG are preserved for both migrate and reset controls; SQLite index is optional and not authoritative; safetensors is required for M3 artifacts only (legacy `.pt` checkpoints still load without it if PyTorch can load them).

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
Stop for review before M4. M4 (matched-budget benchmark/CLI) and later milestones require review of the M3 evidence and explicit go-ahead. Do not merge `main` or start M4 automatically.
