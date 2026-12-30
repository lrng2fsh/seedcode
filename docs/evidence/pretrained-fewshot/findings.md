# Pretrained model few-shot prompting study

Date: 2026-12-30
Protocol frozen before run: `docs/evidence/pretrained-fewshot/protocol.json`.
No weight updates were performed.

## Results (136 fresh development tasks)

| Model / setting | Accuracy | Correct | Wall | Peak CUDA | Pattern | Sequence | Arithmetic | Rule composition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.5B few-shot** | 0.2279 | 31/136 | 17.0 s | 974 MB | 0.146 | 0.275 | 0.375 | 0.167 |
| **1.5B zero-shot** | 0.2941 | 40/136 | 29.9 s | 2,967 MB | 0.000 | 0.550 | 0.708 | 0.042 |
| **1.5B few-shot** | **0.4338** | **59/136** | 36.8 s | 2,990 MB | 0.208 | 0.675 | 0.792 | 0.125 |

The Qwen2.5-Coder-1.5B-Instruct model fits on the GTX 1060 for inference in FP16 (~3.0 GB peak). Few-shot examples improve both models substantially; the 1.5B model reaches 43.4% overall exact accuracy, with strong arithmetic (79.2%) and sequence (67.5%) performance but weak pattern (20.8%) and rule-composition (12.5%) performance.

Comparison to earlier zero-shot 0.5B `0.1397`: 0.5B few-shot improved to `0.2279`; 1.5B few-shot improved to `0.4338`.

## Interpretation

The pretrained-model track is viable on the hardware and is sensitive to prompt context and model size. The 1.5B model is clearly stronger than the from-scratch tiny model, but it still fails most pattern and rule-composition tasks. No fine-tuning was performed in this experiment.
