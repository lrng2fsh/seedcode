# Adaptive neural graph — progress and handoff

Status: M1 implemented and verified. Implementation commit: `78c5515` (docs evidence commit follows). Baseline: `275e4493890bdb2e67925706432063ebe1471e11` (merged PR #9). Branch: `research/adaptive-neural-graph`. No adaptive graph experimental results exist; M2 has not been started.

Read [implementation specification](adaptive-neural-graph-spec.md) in full.

## Milestones
- [x] M1 equivalent graph model and parity tests
- [ ] M2 function-preserving growth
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
Stop for review before M2. M2 requires review of M1 evidence and explicit go-ahead to implement function-preserving graph growth.
