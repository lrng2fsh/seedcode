# MeshConcept M2.3 — Concept Generalization, Abstraction and Compositional Reliability

- Protocol: `meshconcept-m23-v1` SHA-256 `44cb492cc08dbd7f58c02e34e0e6dc1877e37b3128c7be62f48e39dad3312a2a`
- Formal protocol-compliant run: **yes**
- Seeds: 42, 43, 44, 45, 46; development dataset `20290101`, audit dataset `20290111`, confirmation datasets `20290121, 20290131`
- Primary candidate arm: **H** (`mesh_best_combination`)
- Implementation commit: `1fab6f87d19512010b667df01b017c053dc2baf8`; device: `cuda (NVIDIA GeForce GTX 1060)`
- M2.2 historical evidence preserved unchanged; prior M2.2 recorded compute 1.748 GPU-hours; M2.3 budget 6.25 h (cumulative program cap 8 h).

## 1. Final research decision

### **PROCEED**

- All pre-registered gates A-F are satisfied by the primary candidate under matched-budget comparison. Recommend a separately reviewed M3 learned-routing experiment; M3 is not started automatically.

| Gate | Satisfied | Detail |
|---|---|---|
| gate_a_diagnosis | yes | all checks passed |
| gate_b_generalization | yes | all checks passed |
| gate_c_continual | yes | all checks passed |
| gate_d_transfer | yes | all checks passed |
| gate_e_efficiency | yes | all checks passed |
| gate_f_preservation | yes | all checks passed |

All comparisons use paired (dataset seed, model seed) runs. Symbolic execution and oracle controls are correctness/diagnostic references only and are never counted as learned capability. No learned routing or M3 was implemented.

## 2. Stage A — M2.2 failure reproduction and root-cause diagnosis

| Indicator | Mean | Std |
|---|---|---|
| boundary_to_ood_drop_pp | 28.0485 | 1.7465 |
| calibration_mesh_id_ece | 0.0046 | 0.0006 |
| calibration_mesh_ood_ece | 0.2203 | 0.0376 |
| fraction_learned_states_outside_train_support_final_step | 0.2687 | 0.0158 |
| in_distribution_near_perfect | n/a | n/a |
| intermediate_state_error_drop_pp | 0.2300 | 0.3268 |
| mean_learned_step_target_accuracy | 0.9771 | 0.0093 |
| mean_oracle_step_target_accuracy | 0.9794 | 0.0078 |
| modular_ood_individual_degradation_pp | 2.2280 | 1.4588 |
| ood_individual_degradation_pp | 30.5860 | 2.4768 |
| state_drift_mean_boundary_count_last_step | 1.0647 | 0.0264 |

Development root-cause measurements (`stage_a_root_cause_report.json`):

- Standard ID accuracy for original mesh vs modular: 1.0000 vs 1.0000; OOD individual: 0.7170 vs 0.9786.
- Boundary (k=2) mesh accuracy: 0.9798; structural shift: 1.0000; role substitution: 1.0000 (modular 1.0000).
- Intermediate-state target accuracy: mesh learned-state 0.9847 vs oracle-state 0.9873; modular 0.9973 vs oracle-state 0.9977.
- State drift: mean boundary count in learned trajectory last step 1.0500; fraction of learned states outside standard training boundary levels at final step 0.2800.
- Calibration ECE (mesh): ID 0.0048, OOD 0.1946.
- Diagnostic controls present: controlled_state_perturbations, fully_learned_composition, identical_training_coverage, intermediate_state_evaluation, one_learned_concept_oracle_rest, one_oracle_transition_learned_rest, perfect_intermediate_inputs.
- Interpretation (evidence-based): failures arise from (1) training coverage limited to states with <=1 boundary value while multi-step rollouts drift into boundary/OOD states, (2) compounded intermediate-state errors, and (3) independent per-concept models not sharing the cross-concept training signal/capacity of the modular trunk. Oracle controls quantify local vs propagated error; they do not count as learned capability.

## 3. Stage C/D — Controlled architecture comparison and generalization

| Arm | Total params | Active/call | Held-out mean | OOD init | seq1 | seq5 | seq10 | seq15 | seq20 (expl.) | Ind. OOD | Role subst. | Est. FLOPs (all costs) | Total seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 14,920 ± 0 | 1,492 ± 0 | 0.9225 ± 0.0250 | 0.4150 ± 0.0261 | 1.0000 ± 0.0000 | 0.9580 ± 0.0174 | 0.8820 ± 0.0409 | 0.8700 ± 0.0407 | 0.8210 ± 0.0520 | 0.6941 ± 0.0248 | 1.0000 ± 0.0000 | 12,833,587,200 ± 0 | 3.93 ± 0.78 |
| B | 14,717 ± 0 | 14,717 ± 0 | 0.9139 ± 0.0219 | 0.6303 ± 0.0528 | 0.9990 ± 0.0016 | 0.9437 ± 0.0173 | 0.8803 ± 0.0302 | 0.8505 ± 0.0445 | 0.8130 ± 0.0530 | 0.8669 ± 0.0187 | n/a | 126,589,747,200 ± 0 | 18.99 ± 1.95 |
| C | 14,772 ± 0 | 5,502 ± 0 | 0.9770 ± 0.0148 | 0.9160 ± 0.0570 | 1.0000 ± 0.0000 | 0.9893 ± 0.0075 | 0.9667 ± 0.0258 | 0.9620 ± 0.0251 | 0.9470 ± 0.0293 | 0.9777 ± 0.0146 | n/a | 47,326,003,200 ± 0 | 15.45 ± 2.34 |
| C_role | 14,764 ± 0 | 3,118 ± 0 | 0.9730 ± 0.0257 | 0.8400 ± 0.1490 | 1.0000 ± 0.0000 | 0.9853 ± 0.0157 | 0.9570 ± 0.0378 | 0.9605 ± 0.0404 | 0.9295 ± 0.0645 | 0.9419 ± 0.0546 | n/a | 26,819,788,800 ± 0 | 24.40 ± 3.13 |
| D | 14,920 ± 0 | 1,492 ± 0 | 1.0000 ± 0.0000 | 0.9907 ± 0.0130 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9981 ± 0.0023 | 1.0000 ± 0.0000 | 12,833,587,200 ± 0 | 3.91 ± 0.79 |
| E | 14,760 ± 0 | 1,476 ± 0 | 0.9844 ± 0.0043 | 0.8887 ± 0.0160 | 1.0000 ± 0.0000 | 0.9927 ± 0.0044 | 0.9683 ± 0.0128 | 0.9775 ± 0.0101 | 0.9635 ± 0.0183 | 0.9667 ± 0.0053 | 1.0000 ± 0.0000 | 12,695,961,600 ± 0 | 3.88 ± 0.50 |
| F | 14,920 ± 0 | 1,492 ± 0 | 1.0000 ± 0.0000 | 0.9810 ± 0.0074 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9949 ± 0.0026 | 1.0000 ± 0.0000 | 12,833,707,200 ± 0 | 3.77 ± 0.57 |
| G | 11,880 ± 0 | 1,908 ± 0 | 0.9545 ± 0.0169 | 0.8787 ± 0.0561 | 0.9983 ± 0.0024 | 0.9780 ± 0.0132 | 0.9337 ± 0.0208 | 0.9210 ± 0.0386 | 0.9035 ± 0.0384 | 0.9620 ± 0.0155 | n/a | 17,891,328,000 ± 0 | 18.85 ± 2.52 |
| H | 14,760 ± 0 | 1,476 ± 0 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 12,696,081,600 ± 0 | 3.81 ± 0.62 |

Symbolic reference (not learned): held-out mean 1.0000, OOD initial-state 1.0000, seq20 1.0000.

- Gate B ood_initial_state_accuracy: satisfied=yes ({"threshold": 0.8, "observed": 1.0})
- Gate B heldout_composition_accuracy: satisfied=yes ({"threshold": 0.9, "observed": 1.0})
- Gate B seq5_accuracy: satisfied=yes ({"threshold": 0.95, "observed": 1.0})
- Gate B seq10_accuracy: satisfied=yes ({"threshold": 0.9, "observed": 1.0})
- Gate B seq15_accuracy: satisfied=yes ({"threshold": 0.9, "observed": 1.0})
- Gate B compared_with_strongest_modular: satisfied=yes ({"strongest_modular_arm": "C", "candidate_heldout": 1.0, "strongest_modular_heldout": 0.9769999999999998, "heldout_difference": 0.023000000000000242, "candidate_ood": 1.0, "strongest_modular_ood": 0.9159999999999998, "max_regression": 0.01})

### Ablation / mechanism comparison (development screening)
| Variant | Gate margin score | Held-out mean | OOD init | seq5 | seq10 | seq15 | Ind. OOD | Est. FLOPs | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| B1_boundary_mixture | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,833,587,200 | 3.50 |
| B1_curriculum | 1.0208 | 1.0000 | 0.8167 | 1.0000 | 1.0000 | 1.0000 | 0.9348 | 12,833,587,200 | 3.50 |
| B1_stratified | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,833,587,200 | 3.60 |
| B2_canonical_all | 0.5083 | 0.9557 | 0.4067 | 0.9733 | 0.9500 | 0.9050 | 0.7266 | 12,833,587,200 | 3.51 |
| B2_local_relative | 0.8000 | 0.9497 | 0.6400 | 0.9633 | 0.9500 | 0.9050 | 0.8822 | 13,100,236,800 | 3.54 |
| B2_local_role | 1.0351 | 0.9697 | 0.8333 | 0.9833 | 0.9667 | 0.9350 | 0.9492 | 12,695,961,600 | 3.69 |
| B3_error_augmentation | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,833,611,200 | 3.81 |
| B3_local_corrective | 1.0526 | 1.0000 | 0.9667 | 1.0000 | 1.0000 | 1.0000 | 0.9880 | 12,878,347,200 | 3.60 |
| B3_rollout_exact | 1.0526 | 1.0000 | 0.9933 | 1.0000 | 1.0000 | 1.0000 | 0.9970 | 12,833,707,200 | 3.56 |
| B3_rollout_length10 | 1.0526 | 1.0000 | 0.9933 | 1.0000 | 1.0000 | 1.0000 | 0.9974 | 12,833,827,200 | 4.17 |
| B3_scheduled_exposure | 1.0526 | 1.0000 | 0.8667 | 1.0000 | 1.0000 | 1.0000 | 0.9436 | 12,833,707,200 | 3.71 |
| B3_self_rollout | 1.0526 | 1.0000 | 0.9900 | 1.0000 | 1.0000 | 1.0000 | 0.9958 | 12,878,347,200 | 4.07 |
| B4_shared_hybrid | 0.8944 | 0.9050 | 0.7733 | 0.9233 | 0.8967 | 0.8050 | 0.9162 | 17,891,328,000 | 18.82 |
| H1_coverage_composition | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,833,707,200 | 3.59 |
| H2_coverage_representation | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,695,961,600 | 3.70 |
| H3_all_three | 1.0526 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12,696,081,600 | 3.54 |
| baseline_A_original | 0.5042 | 0.9193 | 0.4033 | 0.9367 | 0.9167 | 0.8400 | 0.7170 | 12,833,587,200 | 4.00 |

Development selection: B1=`B1_boundary_mixture`, B2=`B2_local_role`, B3=`B3_rollout_exact`, H-combination=`H3_all_three`. Selected arms A–H are frozen in the protocol.

## 4. Stage E — Retention across three concept batches (Gate C)

| Arm | Old before | Old after s3 | Stage3 new | Old degradation | Mixed s3 final-state | Cumulative FLOPs | Cumulative seconds | Old checkpoints unchanged |
|---|---|---|---|---|---|---|---|---|
| mesh_frozen | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 38088244800.0000 ± 0.0000 | 11.6149 ± 1.7650 | yes |
| modular_replay | 0.9993 ± 0.0022 | 0.9971 ± 0.0018 | 0.9961 ± 0.0029 | 0.0025 ± 0.0020 | 0.9380 ± 0.0167 | 42724454400.0000 ± 4271624052.8079 | 7.0321 ± 1.1890 | no |
| modular_sequential | 0.9993 ± 0.0022 | 0.5034 ± 0.0395 | 0.9951 ± 0.0033 | 0.4959 ± 0.0384 | 0.2520 ± 0.0341 | 22618828800.0000 ± 2649148778.2746 | 5.8114 ± 1.2811 | no |
| monolithic_replay | 0.9963 ± 0.0030 | 0.9994 ± 0.0003 | 0.9965 ± 0.0033 | 0.0000 ± 0.0000 | 0.9100 ± 0.0181 | 381773414400.0000 ± 49787121648.2494 | 13.1104 ± 1.7221 | no |
| monolithic_sequential | 0.9963 ± 0.0030 | 0.5663 ± 0.0346 | 0.9948 ± 0.0033 | 0.4299 ± 0.0336 | 0.2567 ± 0.0371 | 204521472000.0000 ± 19282469299.9273 | 10.6683 ± 1.6980 | no |

Conventional baselines use matched capacities for 30 concepts (no frozen 25k M2.2 cap confound) and replay baselines update both new and replayed concept weights.

- Gate C new_concept_accuracy: satisfied=yes ({"threshold": 0.95, "observed": 1.0})
- Gate C old_accuracy_degradation: satisfied=yes ({"threshold_max": 0.02, "observed": 0.0})
- Gate C mixed_old_new_sequence_accuracy: satisfied=yes ({"threshold": 0.9, "observed": 1.0})
- Gate C old_checkpoints_unchanged: satisfied=yes ({"observed": true})
- Gate C cumulative_flops_vs_best_replay: satisfied=yes ({"threshold_max_ratio": 1.25, "observed_ratio": 0.8914858091201276, "comparator": "modular_replay", "mesh_cumulative_flops": 38088244800.0, "replay_cumulative_flops": 42724454400.0})

## 5. Stage E — Related-concept transfer and conventional transfer baselines

- from_scratch: censored examples `23,859 ± 1,432`, mastered fraction `1.00 ± 0.00`, test accuracy `1.0000 ± 0.0000`.
- related_weight_init: censored examples `13,824 ± 965`, mastered fraction `1.00 ± 0.00`, test accuracy `1.0000 ± 0.0000`.
- unrelated_weight_init: censored examples `24,986 ± 2,156`, mastered fraction `0.89 ± 0.03`, test accuracy `0.9886 ± 0.0052`.
- Mean reductions (related vs scratch/unrelated): examples `0.419` / `0.444`; FLOPs `0.419` / `0.444`.
- conventional_modular_transfer: method `pretrained shared trunk + old heads frozen; new related head rows initialized from corresponding related-family old head weights; trainable new heads only`; censored examples `819,200 ± 0`, mastered `0.00 ± 0.00`, final test accuracy `0.7908 ± 0.0044`, old degradation `0.0000 ± 0.0000`.
- conventional_monolithic_transfer: method `fine-tune monolithic base model initialized from base checkpoint with expanded concept one-hot weights; all weights trainable (no replay)`; censored examples `207,872 ± 19,932`, mastered `1.00 ± 0.00`, final test accuracy `0.9913 ± 0.0015`, old degradation `0.1567 ± 0.0273`.
- Gate D reduction_vs_scratch: satisfied=yes ({"min_reduction": 0.25, "mean_examples_reduction": 0.41879004337158554, "mean_flops_reduction": 0.41879004337158554})
- Gate D improvement_over_unrelated: satisfied=yes ({"min_reduction": 0.25, "mean_examples_reduction": 0.44427192270295296, "mean_flops_reduction": 0.44427192270295296})
- Gate D paired_seed_fraction: satisfied=yes ({"threshold": 0.8, "observed": 1.0})
- Gate D old_knowledge_preserved: satisfied=yes ({"observed": true})
- Gate D conventional_transfer_baselines_reported: satisfied=yes ({"observed": true})

## 6. Stage F — Computational efficiency (Gate E)

- Gate E matched_example_flops_reduction: satisfied=yes ({"condition": "matched_example_training_budget_with_all_intervention_costs", "threshold_min_ratio": 2.0, "observed_modular_over_candidate": 3.7276070437354467, "candidate_flops": 12696081600.0, "modular_flops": 47326003200.0, "strongest_modular_arm": "C"})
- Gate E positive_wall_clock_efficiency: satisfied=yes ({"threshold_min_ratio": 1.0, "observed_modular_over_candidate": 4.056340041400158, "candidate_seconds": 3.8082167600281536, "modular_seconds": 15.447422130033374})
- Gate E no_material_accuracy_regression: satisfied=yes ({"max_regression": 0.01, "candidate_heldout": 1.0, "modular_heldout": 0.9769999999999998})
- Gate E paired_seed_consistency: satisfied=yes ({"min_fraction": 0.8, "observed_fraction": 1.0})
- Gate E independent_dataset_consistency: satisfied=yes ({"per_dataset": {"20290121": {"mean_flops_ratio": 3.727607043735447, "mean_wall_ratio": 4.092651584879016, "mean_accuracy_ok": 1.0}, "20290131": {"mean_flops_ratio": 3.727607043735447, "mean_wall_ratio": 4.034691527557817, "mean_accuracy_ok": 1.0}}})

Cost accounting includes model training, rollout/perturbation generation, preprocessing, shared representation phases, replay duplication, and estimated FLOPs as a documented proxy; measured wall-clock is reported separately. Matched-example costs are only used as an efficiency claim when accuracy is equivalent within the frozen 0.01 regime.

## 7. Stage F — Scaling revalidation and architectural preservation (Gate F)

| Concepts | Individual acc | Composition acc | Active params/step | Latency ms/seq5 | Total params | Train seconds | Storage bytes | Load one ms | Load all ms | Oracle lookup ms/step | Linear scan ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1,476 ± 0 | 0.1165 ± 0.0137 | 14,760 ± 0 | 3.5 ± 0.0 | 92,394 ± 0 | 3.34 ± 0.00 | 25.3 ± 0.0 | 0.000076 ± 0.000001 | 0.000150 ± 0.000014 |
| 25 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1,476 ± 0 | 0.0983 ± 0.0117 | 36,900 ± 0 | 9.0 ± 0.1 | 230,999 ± 0 | 2.49 ± 0.00 | 62.2 ± 0.0 | 0.000105 ± 0.000042 | 0.000142 ± 0.000008 |
| 50 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1,476 ± 0 | 0.0925 ± 0.0055 | 73,800 ± 0 | 17.8 ± 0.3 | 462,010 ± 0 | 2.64 ± 0.00 | 127.3 ± 0.0 | 0.000075 ± 0.000000 | 0.000155 ± 0.000018 |
| 100 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1,476 ± 0 | 0.1361 ± 0.0529 | 147,600 ± 0 | 40.2 ± 6.9 | 924,024 ± 0 | 2.73 ± 0.00 | 262.2 ± 0.0 | 0.000124 ± 0.000069 | 0.000208 ± 0.000099 |

- Gate F concept_counts_present: satisfied=yes ({"required": ["10", "25", "50", "100"], "present": ["10", "25", "50", "100"]})
- Gate F active_inference_compute_bounded: satisfied=yes ({"threshold_max_ratio": 1.01, "observed_ratio": 1.0})
- Gate F measured_latency_ratio_100_vs_10: satisfied=yes ({"threshold_max_ratio": 1.5, "observed_ratio": 1.16787131944852})
- Gate F accuracy_at_100_concepts: satisfied=yes ({"threshold_individual": 0.9, "threshold_composition": 0.9, "observed_individual": 1.0, "observed_composition": 1.0})
- Gate F independently_addressable_models: satisfied=yes ({"candidate_arm": "H", "candidate_kind": "mesh", "observed": true})
- Gate F unrelated_retraining_avoidance: satisfied=yes ({"old_checkpoints_unchanged": true})
- Gate F oracle_routing_limitation_documented: satisfied=yes ({"observed": true, "note": "Oracle routing only; no learned router (M3 deferred)."})

Bounded oracle routing only; no learned router was implemented (M3 deferred). Linear capability-scan overhead grows with N and is reported separately.

## 8. Statistical analysis, failed runs and resource usage

- Paired descriptive statistics (mean, sample std, normal-approximation 95% CI) are in `statistical_analysis.json`; small-n intervals are variability, not high-powered significance.
- `failed_experiments.json` preserves 20 failed gate checks/incomplete-mastery entries; nothing was silently dropped.
- Recorded M2.3 compute: wall 2277.0 s (0.633 GPU-hours) of 6.25 h M2.3 budget; peak CUDA allocated 28.9 MB; training steps 427980; examples 335718400; estimated FLOPs proxy 11,560,165,355,520.
- Oracle controls are diagnostic only and never counted as learned. Aborted/failed attempts recorded by the persistent tracker are disclosed in `m23_progress.md`; development data was never used for confirmation scoring.

## 9. Limitations

- Synthetic 8-variable categorical world with manually specified concepts; no claim of language, open-ended intelligence, agents, RSI, or published Next Concept Modeling.
- Interventions were screened on one development dataset seed; confirmation uses two independent datasets and five paired model seeds, with a separate audit dataset used only for integrity checks (not gate scoring).
- Role-based representations use declared target/source variable roles and no rules/answers; role-aware conventional modular baselines receive the same representation. Coverage interventions may convert extrapolation into interpolation; support diagnostics report exact-state overlap and boundary-count coverage for each regime, and improved coverage is not called extrapolation.
- Estimated FLOPs are proxy counts (`6 * active params * examples` plus rollout/teacher terms), not hardware counters. Energy was not measurable.
- Censored transfer outcomes use frozen planned budgets when mastery is not reached; successful mastery times are reported separately in transfer runs.
- No M3, learned routing, autonomous discovery, agents or RSI was implemented; nothing was merged into `main`.

## 10. Reproduction

```powershell
# CPU smoke mode
.venv\Scripts\seedcode.exe mesh research-m23 --device cpu --smoke --output outputs/meshconcept/m23_smoke
# development screening and protocol selection (before freeze)
.venv\Scripts\seedcode.exe mesh research-m23 --device cuda --max-hours 8 --stage development --output outputs/meshconcept/m23
# audit integrity check (after freeze, not gate scoring)
.venv\Scripts\seedcode.exe mesh research-m23 --device cuda --max-hours 8 --stage audit --output outputs/meshconcept/m23
# formal confirmation with frozen protocol
.venv\Scripts\seedcode.exe mesh research-m23 --device cuda --max-hours 8 --stage confirmation --output outputs/meshconcept/m23
# or all stages
.venv\Scripts\seedcode.exe mesh research-m23 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m23
```

Artifacts: protocol, environment, dataset manifest, development selection, root-cause report, per-environment/architecture/ablation/transfer/retention/scaling JSONs, baseline comparison, statistical analysis, failed experiments, learning curves, resource usage, results.csv, report.md, plots/.

**Stop after M2.3 and await independent review. Do not merge into `main`; do not start M3 automatically.**
