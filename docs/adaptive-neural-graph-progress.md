# Adaptive neural graph — progress and handoff

Status: M1 implemented, review findings addressed, and M2 implemented and verified. Commits: M1 `78c5515`, M1 review fixes `74888aa`, M2 implementation `7a6b213` (progress evidence commit follows). Baseline: `275e4493890bdb2e67925706432063ebe1471e11` (merged PR #9). Branch: `research/adaptive-neural-graph`. M3 has not been started.

Read [implementation specification](adaptive-neural-graph-spec.md) in full.

## Milestones
- [x] M1 equivalent graph model and parity tests
- [x] M2 function-preserving growth
- [ ] M3 persistence and training intervals
- [ ] M4 matched-budget benchmark
- [ ] M5 bounded graph evolution
- [ ] M6 continual learning and curiosity

## Coding agent starting instruction
Implement M1 only on research/adaptive-neural-graph. Inspect existing source and tests, follow the specification, preserve TinyCodeModel and default behavior, add parity and validation tests, run the full suite and available CUDA smoke, record evidence here, and commit the changes. Stop before M2 for review. Do not merge main, change GPU drivers, replace PyTorch, fabricate evidence, or tune against audit tasks.

## M1 implementation summary
- `seedcode/neural_graph/schema.py`: frozen `NodeSpec`, `EdgeSpec`, `GraphSpec`; canonical JSON (`sort_keys`, compact separators, no NaN/Infinity), deterministic node/edge ordering and SHA256; `GraphSpec.create` / `to_dict` / `from_dict` / `canonical_json`.
- `seedcode/neural_graph/validation.py`: allowlisted node types (`input`, `transformer_block`, `identity`, `residual_adapter`, `sum`, `output`), model-config checks, unique input/output, typed ports, contiguous sum ports, duplicate/unknown edges, cycles, reachability both directions, unsupported schema versions, deterministic Kahn topological order with node-id tie breaking, parameter estimate and 5M budget cap.
- `seedcode/neural_graph/nodes.py`: `IdentityNode`, zero-output-projection `ResidualAdapterNode`, shape-checked `SumNode`, and module factory reusing existing `TransformerBlock`.
- `seedcode/neural_graph/compiler.py`: validated compilation to `CompiledGraph` with `nn.ModuleDict` keyed by stable node IDs and hidden-tensor execution in topological order.
- `seedcode/neural_graph/model.py`: `GraphCodeModel` wraps embeddings, positional embeddings, dropout, final LayerNorm and tied LM head; hidden computation runs through the compiled graph. Implements `forward`, `generate`, `param_count`, `footprint_mb`, `save`, `load`, and `from_transformer(parent)` (copies all parent parameters/buffers, tying, device, dtype and training mode without mutating parent).
- `seedcode/neural_graph/persistence.py`: M1 checkpoint round trip (graph spec + graph SHA256 + state dict, atomic temp-file replace, hash validation on load).
- `seedcode/neural_graph/morphism.py`, `mutation.py`, `optimizer_state.py`: explicit M2/M3 placeholders that raise `NotImplementedError`; no growth or optimizer migration implemented.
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
  - `add_residual_adapter(graph_or_model, edge_id, width, seed=...)` inserts a residual adapter with zero output projection.
  - `apply_morphism(parent_model, operation, edge_id, width=None, seed=...)` constructs the child `GraphCodeModel`, copies unchanged wrapper/old-node tensors by stable node ID, preserves tied embeddings, device, dtype and training mode, leaves the parent unchanged, and returns the full model-level record with tensor mapping. Unsupported operations raise `GrowthNotImplementedError`; invalid edges and budget excesses raise `GraphValidationError`.
  - `mutate_graph` dispatches only the allowlisted M2 operations.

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
- Known limitations: M1 only; no structural growth, architecture search, optimizer migration, safetensors/manifest DB index, benchmarks, or evolution. Checkpoint format is M1 torch checkpoint; M3 persistence requirements remain future work. `GraphCodeModel` state-dict keys use `node_modules.block_i.*`; parent `TinyCodeModel` keys remain unchanged.

## Next action
Stop for review before M3. M3 (persistence/manifests/training intervals/optimizer-state migration) and later milestones require review of M2 evidence and explicit go-ahead.
