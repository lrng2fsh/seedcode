# 1.5B prompt-format diagnosis

Date: 2026-12-30
Protocol frozen before run: `docs/evidence/pretrained-prompt-diagnosis/protocol.json`.
No weight updates.

## Results (136 fresh development tasks)

| Variant | Accuracy | Pattern | Sequence | Arithmetic | Rule composition | Wall |
|---|---:|---:|---:|---:|---:|---:|
| prior 1.5B few-shot baseline | 0.4338 | 0.208 | 0.675 | 0.792 | 0.125 | 36.8 s |
| explicit per-family instructions | 0.4338 | 0.188 | 0.675 | 0.833 | 0.125 | 43.1 s |
| short-reasoning `ANSWER:` format | 0.0000 | 0.000 | 0.000 | 0.000 | 0.000 | 462.2 s |

Peak CUDA was ~2.99 GB for both variants. The short-reasoning variant spent its 64-token budget on narrative reasoning and did not emit the requested `ANSWER:` field in the evaluated batch, so strict answer-field parsing scored zero.

## Interpretation

- Clearer family-level instructions improved arithmetic slightly (`0.792 → 0.833`) but did not improve overall held-out accuracy.
- Asking for brief reasoning before an explicit `ANSWER:` field failed with this small 1.5B model and token budget.
- No further prompt tuning was performed. The next training decision, if any, is a small 1.5B LoRA run with a larger clean dataset and predeclared budget.
