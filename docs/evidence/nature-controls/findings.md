# Biological retention controls — findings

Date: 2026-12-30
Protocol frozen before execution in `protocol.json`.

## Setup

- Existing fixed TinyCodeModel (~117K parameters), GTX 1060, CPU/GPU local only.
- Three seeds (`52, 53, 54`), five arms, matched 800 optimizer updates per run (400 Task A + 400 Task B), batch size 8.
- Task A: M4.3 pattern training examples (80) and fresh pattern development tasks (54 after fixing overlap filtering); Task B: M4.3 sequence training examples (60) and fresh sequence development tasks (51).
- Arms: baseline, episodic replay consolidation (25% A replay during B), uncertainty-gated updates (top-loss half of candidate batch), EWC homeostasis (`lambda=5`), selective freezing of `tok_emb` and `blocks.0` during B.
- Predeclared success gate: retention gain >= 0.10 absolute on Task A training accuracy, while Task B development acquisition loss <= 0.05 absolute.

## Aggregate results (mean of 3 seeds)

| Arm | A train after A | A train after B | A dev after B | B dev after B | Retention gain vs baseline | Acquisition delta |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.900 | 0.000 | 0.000 | 0.013 | 0.000 | 0.000 |
| replay_consolidation | 0.900 | 0.908 | 0.537 | 0.020 | **+0.908** | **+0.007** |
| uncertainty_gated | 0.900 | 0.000 | 0.000 | 0.007 | 0.000 | -0.007 |
| ewc_homeostasis | 0.900 | 0.008 | 0.000 | 0.013 | +0.008 | 0.000 |
| selective_freeze | 1.000 | 0.000 | 0.000 | 0.007 | 0.000 | -0.007 |

Total experiment wall ~168.5 s. Replay had no extra optimizer updates; its mean wall was lower than baseline due to shorter sequence batches.

## Interpretation

- **Replay passes the predeclared retention gate** and preserves Task A development performance (`0.537` after B) without a meaningful Task B acquisition loss (`0.020` vs `0.013` baseline). It prevents catastrophic forgetting in this small interference test.
- **Uncertainty gating, EWC and selective freezing fail to preserve Task A.** The negative results are retained. EWC with the predeclared lambda was too weak; freezing early layers alone was insufficient.
- Task B development accuracy remains near floor in all arms (`0.007–0.020`), so this experiment demonstrates **stability/retention**, not broad transfer or new-skill learning. No claim of general continual learning is made.

This is a narrow paired control result, not an R2 confirmation or a scientific claim of general intelligence.
