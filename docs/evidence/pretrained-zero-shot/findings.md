# Pretrained Qwen2.5-Coder-0.5B zero-shot development evaluation

Date: 2026-12-30
Protocol: `docs/evidence/pretrained-zero-shot/protocol.json` (frozen before scored inference)
Model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`, FP16, CUDA, greedy decoding, max 8 new tokens.

## Results

136 fresh development tasks: 48 pattern, 40 sequence, 24 arithmetic, 24 rule-composition.
Exact-match accuracy: **19/136 = 0.1397** (wall 9.6 s, peak CUDA 979 MB).

| Family | Correct | Total | Accuracy |
|---|---:|---:|---:|
| pattern_recognition | 0 | 48 | 0.000 |
| sequence_prediction | 10 | 40 | 0.250 |
| arithmetic | 9 | 24 | 0.375 |
| rule_composition | 0 | 24 | 0.000 |

Representative outputs:
- `PATTERN: caeacae -> NEXT:` → `NEXT: 2023` (expected `a`)
- `SEQ: 5 9 13 17 21 -> NEXT:` → `19` (expected `25`)
- `CALC: 6 - 5 =` → `3` (expected `1`)
- `COMPOSE: f(x)=x+3, g(x)=2*x -> f(g(2))=` → `f(g(2)) = f(` (expected `7`)

The run initially used right-padding in a batched smoke call, which produced invalid generation warnings; it was discarded and rerun with left padding. The recorded run is the corrected left-padded evaluation.

This zero-shot result is a mixed/weak baseline: the pretrained backbone is runnable and shows some arithmetic/sequence ability, but it is not task-ready. A small LoRA adaptation is a reasonable next experiment, with held-out evaluation and the same integrity checks.
