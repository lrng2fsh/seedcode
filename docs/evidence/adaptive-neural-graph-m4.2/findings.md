# M4.2 fixed-architecture learnability and scaling — findings

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, CUDA on NVIDIA GeForce GTX 1060 6 GB.
Workspace: `outputs/m4.2-investigation` (model checkpoints remain local and are not committed; compact evidence is in this directory).
Scope: fixed-architecture TinyCodeModel learnability/scaling only. No graph growth, no new learning architecture, no U1–U4/M5 work, no `main` merge, and no changes to frozen M4/M4.1 evidence.

## Stage 0 — mechanical diagnostics

All six checks passed in 2.33 s:

- answer-only label masking (`-100` on prompt and padding, answer/newline targets aligned): passed;
- training-only tokenizer round-trip, no unknown tokens, supervised newline terminator: passed;
- causal prefix alignment (dropout disabled): passed (`prefix_max_diff=2.98e-8`, future-change max diff `0.0`);
- finite, non-missing gradients for embeddings, blocks and final norm (tied head gradient reported under embeddings): passed;
- deterministic greedy decoding with controlled oracle maintains prompt/answer alignment: passed;
- deterministic rule-based solvers: passed on all 150 generated tasks across five families, three difficulties and all four splits without using stored labels.

During solver verification, a latent arithmetic generator defect was found: the multiplication prompt and answer called `randint` separately, so some generated answers did not solve the displayed prompt. This was corrected in `seedcode/experiments/adaptive_graph/m41/tasks.py` before M4.2 training; frozen M4.1 evidence was not altered or rerun.

## Stage 1 — memorization ladder

Passed in 117.14 s using the fixed ~117K model on pattern/sequence examples:

| Examples | Step cap | Passed | Steps to 100% train exact match | Best held-out dev accuracy | Wall (s) | Peak CUDA (MB) |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 500 | yes | 100 | 0.0625 | 8.99 | 22.08 |
| 10 | 1,500 | yes | 100 | 0.1563 | 23.15 | 57.19 |
| 100 | 3,000 | yes | 300 | 0.5313 | 114.04 | 144.22 |

The model can memorize the supervised patterns and showed partial held-out learning on the 100-example set.

## Stage 2 — extended training of the fixed 117K model

One reproducible run on pattern_recognition + sequence_prediction levels 1–2 (134.03 s, 117,248 parameters):

| Step | Train loss | Train exact acc | Dev exact acc | Peak CUDA (MB) |
|---:|---:|---:|---:|---:|
| 300 | 1.0092 | 0.9375 | 0.5313 | 81.25 |
| 1,000 | 0.0035 | 1.0000 | 0.5313 | 81.25 |
| 3,000 | 0.0002 | 1.0000 | 0.5313 | 81.25 |
| 10,000 | 0.00001 | 1.0000 | 0.5313 | 81.25 |

Evaluation cost separated from training: total wall 149.43 s, input tokens 30,720,000, parameter-tokens 3,601,858,560,000, total attention-aware FLOP proxy 30,725,143,331,840. Held-out accuracy saturated by step 300; further optimization steps produced no generalization gain. Development errors remained dominated by wrong values on sequence generation (for example `SEQ: 4 5 6 7 8 -> NEXT: ` expected `9`, generated `7\n`).

## Stage 3 — fixed-capacity scaling (1,000 steps)

Conditional scaling was justified by Stage 2 learning; all capacities were compared on the same fixed pattern/sequence split:

| Capacity | Parameters | Train acc | Dev acc | Wall (s) | FLOP proxy | Peak CUDA (MB) |
|---|---:|---:|---:|---:|---:|---:|
| 117K | 117,248 | 1.000 | 0.5313 | 18.30 | 3.07e12 | 81.25 |
| 500K | 473,280 | 1.000 | 0.5000 | 38.19 | 1.15e13 | 211.84 |
| 2M | 1,831,296 | 1.000 | 0.5000 | 51.69 | 3.93e13 | 289.12 |
| 5M | 4,533,856 | 1.000 | 0.5313 | 80.95 | 9.24e13 | 401.71 |

Larger fixed capacity did not improve held-out accuracy and cost substantially more wall time, FLOPs and memory. This is a negative scaling result.

## Stage 4 — frozen independent confirmation

The confirmation protocol (`confirmation_protocol.json`, manifest SHA256 `60fe5bca67534f7611d084409fa042b2de47113f60d5d76ecfa2f45b8bcc3f46`) was frozen after development pilots and before confirmation training, with fresh split seeds `train=20290201`, `development=20290202`, `audit=20290203`, `final=20290204`. Development selection chose fixed 117K, 1,000 steps, pattern_recognition + sequence_prediction levels 1–2. Seeds 52, 53, 54 were executed and evaluated only from saved frozen checkpoints.

| Seed | Dev exact acc | Audit exact acc | Final exact acc |
|---|---:|---:|---:|
| 52 | 0.5313 | 0.5000 | 0.5000 |
| 53 | 0.5313 | 0.5000 | 0.5000 |
| 54 | 0.5625 | 0.5000 | 0.5000 |
| **Mean** | **0.5417** | **0.5000** | **0.5000** |

Audit and final accuracy were identical on every seed and split by family: pattern_recognition D1 `1.0`, pattern_recognition D2 `1.0`, sequence_prediction D1 `0.0`, sequence_prediction D2 `0.0` (8 tasks per family/difficulty). Audit category counts per seed were 16 correct, 15 wrong_value, 1 empty_or_unsupported; final counts were 16 correct, 16 wrong_value. Representative audit failure: `SEQ: 9 13 17 21 25 -> NEXT: ` expected `29`, generated `-31\n`.

## Scientific interpretation

- Fixed-architecture learning is mechanically functional and can reach 100% training exact match plus partial held-out learning on the simplest pattern/sequence subset; pattern recognition generalizes perfectly on the fresh confirmation split.
- Sequence prediction did not generalize (0/16 on audit and final), even though training accuracy reached 100%; the model's held-out performance is family-specific rather than broad task mastery.
- Increasing fixed model capacity from 117K to ~5M gave no functional generalization gain and much higher cost.
- This is useful evidence that the learning bottleneck is not merely model capacity, but it does not support graph growth or a broader architecture claim. No graph or adaptive-architecture experiment was run in M4.2.
- All negative results, limits and failure examples are preserved in the stage JSON reports. No checkpoints are committed.
