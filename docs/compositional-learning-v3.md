# V3 compositional learning experiment

V2.5's user-run CUDA experiment (835,712 parameters, 1,000 updates, three paired seeds) solved 0/48 original-audit tasks per arm. Copy-slot IR solved 12/18 recall, 6/18 each number, variable and wording probes, but zero new compositions and multi-slot probes. All validation-loss optima occurred by step 400. The next experiment tests learning representations and sampling strategies rather than merely scaling capacity.

## Protocol

Four arms share model dimensions, a vocabulary (including prefix actions), initialization seed, optimizer, batch, padded context, update count, and evaluation schedule.

| Arm | Target | Training data | Sampling |
|---|---|---|---|
| v25 | V2.5 copy IR text | Original V2.5 | Uniform |
| fixed | Atomic prefix actions | Original V2.5 | Uniform |
| procedural | Atomic prefix actions | Original + procedural | Uniform |
| adaptive | Atomic prefix actions | Original + procedural | Staged, feedback weighted |

The V2.5-style arm shares the expanded vocabulary for parameter-count parity; it is not a byte-identical replay of V2.5. The prefix action stream predicts operation, argument index, numeric span index or bounded literal. A deterministic stack grammar masks invalid arity/position actions and out-of-range slots; it never receives expected output, operator semantics from the instruction, or evaluation results. The same frozen functional checkpoint is also evaluated **without** the mask, to isolate decoding effects. Invalid, incomplete and wrong answers are counted; no resampling or repair. The compiler remains restricted.

Procedural examples have independently checked arithmetic oracles, variable names, numeric values and surface phrasing. Training contains primitives and two-operation compositions, except four reserved ordered operator pairs (multiply-add, subtract-multiply, negate-subtract, add-negate). The legacy training corpus is checked for these pairs as well. Development uses only non-reserved pairs with disjoint numeric ranges and new wording. The post-freeze composition audit generates 24 tasks over reserved pairs, new numbers, fresh evaluation inputs and distinct prompts; it adds to, not replaces, the original independent four-family audit. Its domain is narrow scalar arithmetic; it is not a general coding benchmark. Algebraically equivalent expressions can pass functional scoring.

Adaptive sampling begins with legacy and primitive tasks, then adds nested tasks and retains legacy exposure. At each checkpoint, eight fixed training-only probes (four primitive, four compound) are executed in the restricted evaluator. Failure rate weights future group sampling, with a bounded multiplier [1,2]. All arms run the same probes at the same scheduled steps; only adaptive uses the resulting weights. This is execution-informed supervised sampling, **not** reinforcement learning or model-written training algorithms.

Both loss-best and functional-best checkpoints are stored for every arm. Functional selection maximizes the count of fully solved development tasks, then partial-case accuracy, then validation loss. The primary baseline is loss-best; all other primary arms are functional-best. Compare matching checkpoint criteria across arms to avoid confounding selection with representation. Audit is generated only after all checkpoints are frozen. No audit values update weights, selection, sampling or thresholds. An explicit audit seed is for replay only.

Training compute is matched by parameter × padded input tokens, not exact hardware FLOPs: target counts and variable-length decoding work differ. Selection-generated token counts and wall time are logged. Mask ablation is inference-only. Raw task-level audit and development reports are produced locally; aggregate results are in composition.json. No automatic promotion or updates to the research engine. The gate retains the original 25% functional and two-skill-family criteria plus a 25% withheld-composition threshold; at least two-thirds of a minimum three seeds must qualify. Qualification is exploratory, not evidence of recursive self-improvement.

## Windows / GTX 1060

Keep your existing CUDA PyTorch and driver. In the active virtual environment:

```powershell
git fetch origin
git switch seedcode/compositional-learning-v3
git pull
python -m pip install -e . --no-deps
python -m pytest -q
python -m seedcode.api.cli compose --help
python -m seedcode.api.cli compose --output outputs/v3-gpu --steps 400 --seeds 42 43 44 --hidden 128 --layers 4 --heads 4 --context 192 --batch-size 16 --log-every 100 --max-tokens 128 --device cuda
```

Choose a new output directory for every run. Use `--require-qualified` to exit 2 if no arm passes. The default run draws a fresh audit seed. Submit `outputs/v3-gpu/composition.json` plus per-arm task reports if diagnosis is needed.

