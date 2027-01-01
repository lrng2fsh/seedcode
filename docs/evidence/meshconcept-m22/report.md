# MeshConcept M2.2 — Independent Knowledge Acquisition and Computational Efficiency

- Protocol: `meshconcept-m22-v1` SHA-256 `f9d1357e646db40e76c7b41cb360dcd89d7663f2d5ab5d8365de6f1241f48b03`
- Formal protocol-compliant run: **yes**
- Seeds: 42, 43, 44, 45, 46; confirmation dataset seeds: 20280101, 20280111
- Selected concept config: {"activation": "relu", "batch_size": 1024, "eval_every": 20, "hidden_dim": 24, "learning_rate": 0.01, "mastery_threshold": 0.99, "min_steps_before_mastery": 20, "num_hidden_layers": 2, "steps": 140, "stop_on_mastery": true}
- Selected transfer config: {"batch_size": 1024, "dense_batch_size": 512, "dense_eval_every": 200, "dense_learning_rate": 0.005, "dense_matched_steps": 2800, "distill_temperature": 1.0, "distill_weight": 0.5, "learning_rate": 0.01, "new_steps": 80, "shared_encoder_old_steps": 100}
- Implementation commit: `47ae31dd984b8bc8955739adcc684e57a2820ab6`; device: cuda (NVIDIA GeForce GTX 1060)

## 1. Final research decision

### **REVISE**

- Failed gates: gate_b_efficiency, gate_c_continual, gate_e_composition. At least one hypothesis has a meaningful signal, but not all essential hypotheses are proven; a narrowly defined follow-up under a new frozen protocol is required.

| Gate | Satisfied | Detail |
|---|---|---|
| gate_a_reproduction | yes | all checks passed |
| gate_b_efficiency | no | failed: no_material_accuracy_regression, paired_seed_consistency, independent_dataset_consistency |
| gate_c_continual | no | failed: mixed_old_new_sequence_accuracy |
| gate_d_transfer | yes | all checks passed |
| gate_e_composition | no | failed: seq10_depth_accuracy, ood_initial_state_accuracy |
| gate_f_scalability | yes | all checks passed |

All comparisons are paired by (dataset seed, model seed). Symbolic execution is a correctness reference and is excluded from learned-baseline advantage claims. M3 learned routing was not implemented; all routing is bounded oracle routing.

## 2. Environment A — M2.1 reproduction with corrected comparator budgets

| Arm (matched examples) | Individual accuracy | seq5/seq10 final-state | Estimated FLOPs | FLOPs ratio vs mesh | Train seconds |
|---|---|---|---|---|---|
| mesh | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 24,537,907,200 ± 0 | n/a | 25.27 ± 12.46 |
| monolithic_matched_examples | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 246,853,632,000 ± 0 | 10.06 ± 0.00 | 46.02 ± 0.92 |
| modular_matched_examples | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 58,601,472,000 ± 0 | 2.39 ± 0.00 | 175.77 ± 23.16 |

Reference M2.1 matched-example values: mesh 1.0, monolithic 1.0 (FLOPs ratio 10.06), modular 1.0 (FLOPs ratio 2.39).
- mesh_reproduction_min: observed=1.0000 threshold=0.9800 satisfied=yes
- monolithic_reproduction_min: observed=1.0000 threshold=0.9800 satisfied=yes
- modular_reproduction_min: observed=1.0000 threshold=0.9800 satisfied=yes
- mesh_vs_m21_reference: observed=0.0000 threshold=0.0200 satisfied=yes
- monolithic_flops_ratio_matches_m21: observed=10.0601 threshold=10.0600 satisfied=yes
- modular_flops_ratio_matches_m21: observed=2.3882 threshold=2.3900 satisfied=yes

## 3. Environment B — matched-budget efficiency

| Arm | Individual accuracy | seq5/seq10 final-state | Total params | Active params/call | Estimated FLOPs (budget) | Train seconds | Mastery FLOPs | Mastered fraction |
|---|---|---|---|---|---|---|---|---|
| mesh | 0.9997 ± 0.0011 | 0.9233 ± 0.0232 | 14,920 ± 0 | 1,492 ± 0 | 12,833,587,200 ± 0 | 3.57 ± 0.25 | 5,917,709,653 ± 427,786,240 | 0.90 ± 0.32 |
| monolithic | 0.9997 ± 0.0003 | 0.8725 ± 0.0154 | 14,972 ± 0 | 14,972 ± 0 | 128,783,155,200 ± 0 | 18.64 ± 0.95 | 48,753,623,040 ± 6,208,714,633 | 1.00 ± 0.00 |
| modular | 1.0000 ± 0.0000 | 0.9940 ± 0.0060 | 14,910 ± 0 | 3,219 ± 0 | 27,688,550,400 ± 0 | 11.81 ± 0.47 | 3,955,507,200 ± 0 | 1.00 ± 0.00 |
| monolithic_matched_flops | 0.3949 ± 0.0318 | n/a | n/a | n/a | 12,832,321,536 ± 0 | 1.86 ± 0.09 | n/a | n/a |
| modular_matched_flops | 1.0000 ± 0.0000 | n/a | n/a | n/a | 12,835,620,864 ± 0 | 5.57 ± 0.48 | n/a | n/a |

Matched conditions: total parameters are matched by architecture search (actual counts reported); matched examples give joint baselines `concept_steps * concept_batch * n_concepts / dense_batch` steps; matched-FLOPs controls train dense baselines from scratch for the same estimated FLOPs as mesh and are reported independently. Compute-to-mastery uses validation accuracy (0.99) and never test data.
- flops_reduction_vs_modular: satisfied=yes (details: {"condition": "matched_example_training_budget", "threshold_min_ratio": 2.0, "observed_modular_over_mesh": 2.1575067024128685, "secondary_compute_to_mastery_flops_ratio": 0.6684185997148302, "monolithic_over_mesh": 10.03485254691689})
- positive_wall_clock_efficiency: satisfied=yes (details: {"threshold_min_ratio": 1.0, "observed_modular_over_mesh": 3.3108575182147693})
- no_material_accuracy_regression: satisfied=no (details: {"max_regression": 0.01, "mesh_accuracy": 0.9233333333333332, "modular_accuracy": 0.9939999999999998, "monolithic_accuracy": 0.8724999999999999})
- paired_seed_consistency: satisfied=no (details: {"min_fraction": 0.8, "observed_fraction": 0.0})
- independent_dataset_consistency: satisfied=no (details: {"per_dataset": {"20280101": {"mean_flops_ratio": 2.1575067024128685, "mean_wall_ratio": 3.336047993311724, "mean_accuracy_ok": 0.0}, "20280111": {"mean_flops_ratio": 2.1575067024128685, "mean_wall_ratio": 3.3013488311698524, "mean_accuracy_ok": 0.0}}})

## 4. Environment B — related-concept transfer and Gate D

| Variant | Censored steps to mastery | Censored examples | Censored FLOPs | Mastered fraction | Test accuracy |
|---|---|---|---|---|---|
| from_scratch | 59.9 ± 3.0 | 61,286 ± 3,091 | 548,635,853 ± 27,673,997 | 0.54 ± 0.11 | 0.9829 ± 0.0023 |
| related_weight_init | 35.6 ± 4.5 | 36,454 ± 4,578 | 326,339,789 ± 40,984,001 | 0.91 ± 0.11 | 0.9934 ± 0.0023 |
| unrelated_weight_init | 76.4 ± 1.1 | 78,234 ± 1,101 | 700,347,187 ± 9,854,066 | 0.11 ± 0.03 | 0.7916 ± 0.0120 |
| distillation | 80.0 ± 0.0 | 81,920 ± 0 | 977,797,120 ± 0 | 0.00 ± 0.00 | 0.8745 ± 0.0120 |
| distillation_unrelated | 80.0 ± 0.0 | 81,920 ± 0 | 977,797,120 ± 0 | 0.00 ± 0.00 | 0.6579 ± 0.0219 |

- weight_initialization_mechanism: mechanism=`related_weight_init`, reduction examples vs random=0.4052, vs unrelated=0.5340, paired positive fraction=1.00, old knowledge preserved=yes, satisfied=yes.
- distillation_mechanism: mechanism=`distillation`, reduction examples vs random=-0.3367, vs unrelated=0.0000, paired positive fraction=0.00, old knowledge preserved=yes, satisfied=no.
- Shared-encoder exploratory variant: new concepts accuracy 0.5161 ± 0.0458, old degradation 0.0000 ± 0.0000. No unrelated shared-encoder control was run, so it is not used for Gate D.
- Gate D satisfied: **yes**; best mechanism: `related_weight_init`.

## 5. Environment C — compositional knowledge (Gate E)

- mesh: arm=mesh, heldout_composition_mean=0.9248 ± 0.0248, ood_initial_states=0.3707 ± 0.0329, seq10_heldout=0.8907 ± 0.0282, seq15_heldout=0.8830 ± 0.0401, seq5_heldout=0.9560 ± 0.0259, unseen_combinations=0.9490 ± 0.0238, unseen_initial_states=0.9453 ± 0.0204
- monolithic: arm=monolithic, heldout_composition_mean=0.8736 ± 0.0191, ood_initial_states=0.2463 ± 0.0410, seq10_heldout=0.8247 ± 0.0219, seq15_heldout=0.7980 ± 0.0352, seq5_heldout=0.9203 ± 0.0164, unseen_combinations=0.9160 ± 0.0178, unseen_initial_states=0.9090 ± 0.0192
- modular: arm=modular, heldout_composition_mean=0.9935 ± 0.0064, ood_initial_states=0.9673 ± 0.0216, seq10_heldout=0.9917 ± 0.0069, seq15_heldout=0.9870 ± 0.0146, seq5_heldout=0.9963 ± 0.0058, unseen_combinations=0.9970 ± 0.0037, unseen_initial_states=0.9953 ± 0.0072
- symbolic: arm=symbolic, heldout_composition_mean=1.0000 ± 0.0000, ood_initial_states=1.0000 ± 0.0000, seq10_heldout=1.0000 ± 0.0000, seq15_heldout=1.0000 ± 0.0000, seq5_heldout=1.0000 ± 0.0000, unseen_combinations=1.0000 ± 0.0000, unseen_initial_states=1.0000 ± 0.0000

- heldout_composition_accuracy: observed=0.9248 threshold=0.9000 satisfied=yes
- seq5_depth_accuracy: observed=0.9560 threshold=0.9000 satisfied=yes
- seq10_depth_accuracy: observed=0.8907 threshold=0.9000 satisfied=no
- ood_initial_state_accuracy: observed=0.3707 threshold=0.8000 satisfied=no
- Strongest conventional baseline on held-out composition: `modular` at 0.9935; mesh minus baseline -0.0687. Gate E satisfied: no.

## 6. Environment D — continual acquisition (Gate C)

| Arm | Old before | Old after s2 | Old after s3 | Stage3 new accuracy | Old degradation | Mixed seq accuracy | Cumulative FLOPs | Cumulative seconds | Old checkpoints unchanged |
|---|---|---|---|---|---|---|---|---|---|
| mesh_frozen | 0.9995 ± 0.0010 | 0.9995 ± 0.0010 | 0.9995 ± 0.0010 | 1.0000 ± 0.0001 | 0.0000 ± 0.0000 | 0.8987 ± 0.0199 | 17,517,846,528 ± 549,501,375 | 5.1 ± 0.8 | yes |
| monolithic_sequential | 0.9933 ± 0.0034 | 0.8296 ± 0.0221 | 0.5502 ± 0.0293 | 0.9945 ± 0.0023 | 0.4431 ± 0.0287 | 0.1223 ± 0.0204 | 154,844,344,320 ± 8,702,654,013 | 14.4 ± 2.5 | no |
| monolithic_replay | 0.9933 ± 0.0034 | 0.9984 ± 0.0007 | 0.9981 ± 0.0011 | 0.9953 ± 0.0016 | 0.0001 ± 0.0003 | 0.8563 ± 0.0228 | 282,092,666,880 ± 19,392,507,360 | 16.7 ± 3.1 | no |
| modular_sequential | 0.8967 ± 0.0309 | 0.5197 ± 0.0253 | 0.4606 ± 0.0500 | 0.4544 ± 0.0761 | 0.4361 ± 0.0476 | 0.0587 ± 0.0074 | 391,639,449,600 ± 0 | 42.3 ± 7.1 | no |
| modular_replay | 0.8967 ± 0.0309 | 0.9012 ± 0.0298 | 0.9005 ± 0.0296 | 0.4938 ± 0.0526 | 0.0004 ± 0.0010 | 0.1553 ± 0.0288 | 652,732,416,000 ± 0 | 43.8 ± 7.4 | no |

- new_concept_accuracy: satisfied=yes ({"threshold": 0.95, "observed": 0.9999666666666667})
- old_accuracy_degradation: satisfied=yes ({"threshold_max": 0.02, "observed": 0.0})
- mixed_old_new_sequence_accuracy: satisfied=no ({"threshold": 0.9, "observed": 0.8986666666666666})
- old_checkpoints_unchanged: satisfied=yes ({"observed": true})
- cumulative_flops_vs_replay: satisfied=yes ({"threshold_max_ratio": 1.25, "observed_ratio": 0.062099616844885776, "comparator": "monolithic_replay", "mesh_cumulative_flops": 17517846528.0, "replay_cumulative_flops": 282092666880.0})

## 7. Environment E — isolated complexity axes

| Axis | Mesh acc (clean) | Monolithic acc | Modular acc | Mesh acc (labels) | Bayes ceiling | Mesh seconds | Mesh FLOPs | Mesh params |
|---|---|---|---|---|---|---|---|---|
| context_dependent | 0.9985 ± 0.0013 | 0.9911 ± 0.0035 | 0.9982 ± 0.0015 | 0.9985 ± 0.0013 | n/a | 1.88 ± 0.07 | 6,577,213,440 ± 226,867,913 | 14,920 ± 0 |
| distractor_concepts | 0.9995 ± 0.0010 | 0.9933 ± 0.0036 | 0.6222 ± 0.0563 | 0.9995 ± 0.0010 | n/a | 1.86 ± 0.28 | 6,031,785,984 ± 541,111,548 | 14,920 ± 0 |
| partially_observable | 0.9100 ± 0.0010 | 0.8823 ± 0.0082 | 0.9079 ± 0.0025 | 0.9100 ± 0.0010 | 0.9098 | 2.54 ± 0.58 | 6,485,606,400 ± 176,804,209 | 13,000 ± 0 |
| stochastic | 0.9963 ± 0.0024 | 0.9790 ± 0.0061 | 0.9902 ± 0.0022 | 0.7917 ± 0.0023 | 0.8000 | 1.96 ± 0.23 | 6,865,969,152 ± 831,161,253 | 14,920 ± 0 |

Axes are isolated: stochastic transitions use 20% uniform wrong-class noise (Bayes ceiling 0.80); context-dependent rules add one observable condition variable; partially observable hides variables 6–7 (Bayes ceiling computed over hidden completions); distractors add 30 concepts trained only by dense baselines while mesh trains the 10 relevant models. No axis combines multiple changes.

## 8. Environment F — concept scaling under bounded oracle routing (Gate F)

| Concepts | Individual accuracy | Composition accuracy | Active params/step (fixed seq5) | Latency ms/seq5 | Total params | Train seconds | Storage bytes | Load one ms | Load all ms | Oracle lookup ms/step | Linear scan ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.9993 ± 0.0007 | 0.9040 ± 0.0099 | 1,492 ± 0 | 0.1057 ± 0.0103 | 14,920 ± 0 | 1.6 ± 0.1 | 93,314 ± 0 | 2.93 ± 0.00 | 30.5 ± 0.0 | 0.000118 ± 0.000035 | 0.000196 ± 0.000051 |
| 25 | 0.9991 ± 0.0006 | 0.9205 ± 0.0118 | 1,492 ± 0 | 0.1061 ± 0.0059 | 37,300 ± 0 | 3.9 ± 0.2 | 233,299 ± 0 | 2.99 ± 0.00 | 66.8 ± 0.0 | 0.000085 ± 0.000019 | 0.000144 ± 0.000005 |
| 50 | 0.9991 ± 0.0006 | 0.9195 ± 0.0089 | 1,492 ± 0 | 0.1123 ± 0.0108 | 74,600 ± 0 | 7.9 ± 0.4 | 466,610 ± 0 | 2.72 ± 0.00 | 168.4 ± 0.0 | 0.000103 ± 0.000052 | 0.000188 ± 0.000145 |
| 100 | 0.9993 ± 0.0003 | 0.9210 ± 0.0060 | 1,492 ± 0 | 0.1096 ± 0.0058 | 149,200 ± 0 | 15.9 ± 1.0 | 933,224 ± 0 | 2.77 ± 0.00 | 266.1 ± 0.0 | 0.000083 ± 0.000019 | 0.000139 ± 0.000006 |

- concept_counts_present: satisfied=yes ({"required": ["10", "25", "50", "100"], "present": ["10", "25", "50", "100"]})
- active_inference_compute_bounded: satisfied=yes ({"threshold_max_ratio": 1.01, "observed_ratio": 1.0})
- measured_latency_ratio_100_vs_10: satisfied=yes ({"threshold_max_ratio": 1.5, "observed_ratio": 1.037053720438648})
- accuracy_at_100_concepts: satisfied=yes ({"threshold_individual": 0.9, "threshold_composition": 0.9, "observed_individual": 0.9993083333333335, "observed_composition": 0.921})
- oracle_routing_limitation_documented: satisfied=yes ({"observed": true, "note": "All M2.2 scaling uses bounded oracle routing; no learned router is implemented (M3 deferred). Linear capability scan cost is reported."})
- Oracle-routing dependence: all scaling results use bounded oracle routing; no learned router (M3) was implemented. Linear capability-scan overhead grows with N and is reported separately from the constant-time oracle dictionary lookup.

## 9. Statistical analysis, failures and resource usage

- Paired descriptive analysis (mean, sample std, normal-approximation 95% CI) is in `statistical_analysis.json`. Ten paired runs (2 datasets × 5 seeds) are a small sample and are reported as variability, not high-powered significance.
- Failed gate checks and incomplete-mastery runs are preserved in `failed_experiments.json` (58 entries); nothing was silently discarded.
- Recorded M2.2 compute: wall 6293.5 s (1.75 GPU-hours) of the 8.0000 h budget; peak CUDA allocated 25.4 MB; training steps 1020947; training examples 604747264; estimated FLOPs proxy 35,781,105,879,040.

## 10. Limitations and integrity notes

- The M2.2 world is a small deterministic categorical simulator with manually named concepts; results do not establish language, open-ended or general intelligence, nor published Next Concept Modeling.
- Environments and transfer mechanisms are synthetic; baseline architectures, optimizers and candidate sets were selected on development data and frozen before confirmation. Matched examples, matched FLOPs and matched target accuracy are distinct conditions and are reported separately; wall-clock timing includes Python/GPU launch overhead and is hardware-specific (GTX 1060).
- Estimated FLOPs use 6 × active params × examples (teacher inference cost added for distillation); they are not measured hardware FLOPs. Peak GPU/CPU memory is stage-level. Energy was not measurable with available instrumentation and is reported as unavailable.
- The frozen per-model parameter cap (25,000) makes exact total-parameter matching infeasible for dense baselines serving 30 concepts (Environment D) or 40 concepts (Environment E distractor axis): their architecture search requests the matched mesh total (44,760 / 59,680) but is capped at <=25,000, and both requested and actual counts are recorded in the per-arm architecture fields. Environment B (10 concepts) is matched exactly (~14.9k total parameters).
- Oracle routing is a deterministic control throughout; no claim of autonomous routing, emergent specialization, RSI, agents or external LLM use is made. M3 was not started and nothing was merged into main.

## 11. Reproduction

```powershell
# development screening and selection (before protocol freeze)
.venv\Scripts\seedcode.exe mesh research-m22 --device cuda --max-hours 8 --output outputs/meshconcept/m22 --stage development
# formal confirmation using configs/meshconcept/m22_protocol_v1.json
.venv\Scripts\seedcode.exe mesh research-m22 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m22
# CPU smoke mode
.venv\Scripts\seedcode.exe mesh research-m22 --device cpu --smoke --output outputs/meshconcept/m22_smoke
```

Artifacts: `protocol.json`, `environment.json`, `dataset_manifest.json`, `env_a_reproduction.json`, `env_b_efficiency_transfer.json`, `env_c_composition.json`, `env_d_continual.json`, `env_e_complexity.json`, `env_f_scaling.json`, `baseline_comparison.json`, `statistical_analysis.json`, `failed_experiments.json`, `learning_curves.json`, `resource_usage.json`, `results.csv`, `report.md`, `models/`, `plots/`.

**Stop after M2.2 and await independent review. Do not merge into `main`; do not start M3 automatically.**
