# Adaptive neural graph — M4.2 progress and handoff

Status: completed through fresh three-seed confirmation. M4.2 tested only the existing fixed TinyCodeModel architecture using existing M4.1 task/tokenizer/evaluation components. Existing frozen M4/M4.1 evidence, code and negative results are preserved. No U1–U4, M5, graph-growth, new learning architecture or `main` merge work was added.

Read [M4.2 specification](adaptive-neural-graph-m4.2-spec.md) and compact evidence in [docs/evidence/adaptive-neural-graph-m4.2/](evidence/adaptive-neural-graph-m4.2/findings.md).

## Environment and commands

- Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, CUDA on NVIDIA GeForce GTX 1060 6 GB.
- Workspace: `outputs/m4.2-investigation` (checkpoints remain local and uncommitted).
- Implementation: `seedcode/experiments/adaptive_graph/m42/`; tests: `tests/test_adaptive_graph_m42.py`.
- Stage execution used the Python API in the `.venv`, with each stage JSON written atomically: `stage0_diagnostics.json`, `stage1_memorization.json`, `stage2_extended.json`, `stage3_capacity.json`, `confirmation_protocol.json`, `stage4_confirmation.json`.
- Test evidence: `tests/test_adaptive_graph_m42.py` passes (4 tests); full regression suite: `241 passed in 100.86s`.

## Stage outcomes

- [x] **Stage 0 — mechanical diagnostics + deterministic solvers:** all six checks passed in 2.33 s (answer masking; tokenizer round-trip/newline; causal alignment; finite nonzero embedding/block/final-norm gradients; oracle greedy decoding; deterministic solvers 150/150 tasks). A latent double-`randint` arithmetic generator defect was corrected in `m41/tasks.py` during solver verification, before training.
- [x] **Stage 1 — memorization ladder:** 1, 10 and 100 examples reached 100% training exact match in 100, 100 and 300 steps respectively (step caps 500/1,500/3,000); best held-out development accuracies 0.0625, 0.1563, 0.5313; total 117.14 s; max peak CUDA 144.22 MB.
- [x] **Stage 2 — extended 117K training:** 117,248 parameters; trained to 10,000 steps in 134.03 s; training exact accuracy reached 100% by step 1,000, but held-out dev accuracy saturated at 0.5313 from step 300 through step 10,000 (10,000-step run total wall 149.43 s including evaluations; 30.72M input tokens; 3.60T parameter-tokens; 30.73T FLOP proxy; 81.25 MB peak CUDA; 1,910 MB process memory). Development failures remained sequence `wrong_value`.
- [x] **Stage 3 — conditional capacity scaling:** 117K/500K/2M/5M fixed models at 1,000 steps. All reached 100% train accuracy; dev accuracy was 0.5313/0.5000/0.5000/0.5313 respectively. Larger capacity gave no held-out gain at higher wall time/FLOPs/memory (18.3 s → 80.95 s; 81 → 402 MB peak CUDA).
- [x] **Stage 4 — fresh frozen confirmation:** confirmation protocol manifest SHA256 `60fe5bca67534f7611d084409fa042b2de47113f60d5d76ecfa2f45b8bcc3f46`, fresh split seeds train `20290201`, development `20290202`, audit `20290203`, final `20290204`. Selected fixed 117K / 1,000 steps, pattern_recognition + sequence_prediction levels 1–2. Paired seeds 52–54: mean dev 0.5417, audit 0.5000, final 0.5000. Pattern recognition D1/D2 = 1.0/1.0, sequence prediction D1/D2 = 0.0/0.0 on both audit and final for all seeds. Audit errors were wrong_value 15 + empty_or_unsupported 1 per seed; final errors were wrong_value 16 per seed.
- [x] **Compact evidence committed:** `docs/evidence/adaptive-neural-graph-m4.2/{stage0_diagnostics.json,stage1_memorization.json,stage2_extended.json,stage3_capacity.json,confirmation_protocol.json,stage4_confirmation.json,summary.json,findings.md}`. No checkpoints committed.

## Interpretation and limitations

- Fixed-architecture learning is mechanically intact: it memorizes simple examples and generalizes perfectly to held-out pattern recognition, but does not generalize sequence prediction under these settings.
- Capacity scaling is negative: 117K is as good as or better than 5M for held-out accuracy and much cheaper.
- These results use the small synthetic M4.1 families, levels 1–2, one training family pair and three seeds; they are not evidence about graph growth, broad code learning, or other task families. Stage 3 used a single seed as an exploratory capacity comparison.
- Stage 2's 10,000-step run is a single reproducible run; its accuracy plateau is clear, but seed variance was not estimated at that budget.
- No graph or adaptive mechanism was tested in M4.2. All raw stage histories and failure examples remain in the local workspace and compact reports.

## Next action

Stop for independent review of M4.2. Do not start M5, U1–U4, graph-growth claims, additional tuning on confirmation data, or merge `main` without approval.
