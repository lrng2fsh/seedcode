# M4 Resource Usage

- Device: `cuda`
- Total wall time: 729.9 s
- GPU hours (M4 separate budget, cap 8 h): **0.2027 h**
- Training steps: 5,640; training examples: 4,346,880
- Estimated training FLOPs proxy: 38455080960.0
- Evaluation calls: 14,234
- Peak GPU allocated: 18.2642 MB
- M4 accounting counters: `{"experiments_main": 1386, "experiments_validation": 336, "hypotheses_generated": 2681, "hypothesis_generations": 56, "internal_simulations": 168, "memory_reads": 16, "memory_writes": 44, "validation_checks": 56}`

| Stage | Wall s | Training steps | Evaluation calls |
|---|---|---|---|
| m4_stage_a | 18.55 | 4,200 | 0 |
| m4_audit_categorical_composition | 4.58 | 0 | 42 |
| m4_audit_numerical_conditional_linear | 0.85 | 0 | 12 |
| m4_audit_physics_physics | 0.85 | 0 | 9 |
| m4_audit_diag_known_solvable_categorical | 0.75 | 0 | 18 |
| m4_audit_diag_genuine_unexplained_categorical | 3.27 | 0 | 70 |
| m4_confirmation_confirmation_1_stage_b | 32.48 | 0 | 960 |
| m4_confirmation_confirmation_1_stage_c | 118.03 | 0 | 1,735 |
| m4_confirmation_confirmation_1_stage_d | 17.63 | 0 | 0 |
| m4_confirmation_confirmation_1_stage_f | 36.12 | 0 | 751 |
| m4_confirmation_confirmation_1_stage_g | 83.30 | 0 | 1,706 |
| m4_confirmation_confirmation_1_stage_h | 48.89 | 0 | 1,011 |
| m4_confirmation_confirmation_2_stage_b | 34.84 | 0 | 892 |
| m4_confirmation_confirmation_2_stage_c | 87.39 | 0 | 1,366 |
| m4_confirmation_confirmation_2_stage_d | 13.74 | 0 | 0 |
| m4_confirmation_confirmation_2_stage_f | 30.04 | 0 | 821 |
| m4_confirmation_confirmation_2_stage_g | 87.76 | 0 | 2,164 |
| m4_confirmation_confirmation_2_stage_h | 43.00 | 0 | 1,140 |
| m4_baseline_comparison | 57.63 | 1,440 | 1,386 |
| m4_audit_categorical_composition | 4.51 | 0 | 42 |
| m4_audit_numerical_conditional_linear | 0.86 | 0 | 12 |
| m4_audit_physics_physics | 0.78 | 0 | 9 |
| m4_audit_diag_known_solvable_categorical | 0.76 | 0 | 18 |
| m4_audit_diag_genuine_unexplained_categorical | 3.27 | 0 | 70 |

Full persistent resource state: `resource_usage.json` (per-stage records and totals);
`environment.json` records hardware/software/commit.
