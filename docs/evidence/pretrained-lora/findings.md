# Small pretrained code-model LoRA pilot

Date: 2026-12-30
Protocol frozen before run: `docs/evidence/pretrained-lora/protocol.json`.

- Model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`, FP16, CUDA.
- Training data: 349 non-overlapping verified examples (pattern 138, sequence 36, arithmetic 89, rule-composition 86) generated from fresh seeds and filtered against the held-out development prompts.
- LoRA: r=8, alpha=16, dropout=0.05, attention + MLP projections; 200 optimizer updates, batch 2, lr 1e-4, max length 160, seed 123.
- Peak CUDA: 1,617 MB. Training wall: 73.4 s.

## Result

| Metric | Frozen base | LoRA-adapted |
|---|---:|---:|
| Development exact accuracy | 0.1397 (19/136) | **0.1029 (14/136)** |
| Training loss (first → last) | — | 15.36 → 1.50 |

Per-family held-out accuracy:
- Pattern: base `0.000` → LoRA `0.000`
- Sequence: base `0.250` → LoRA `0.225`
- Arithmetic: base `0.375` → LoRA `0.208`
- Rule composition: base `0.000` → LoRA `0.000`

The adapters were disabled to confirm the base weights remained unchanged (`0.1397` after training).

## Interpretation

The predeclared LoRA budget reduced training loss but **did not improve held-out development accuracy**; it worsened it. The negative result is preserved. No further budget was added to search for a favorable result. The next step if continuing would require a larger/different data mixture or stronger pretrained model, not more updates on this run.
