# MeshConcept M4 — Autonomous Knowledge Gap Investigation and Relationship Discovery

- Protocol: `meshconcept-m4-v1` SHA-256 `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`
- Formal protocol-compliant run: **yes**
- Seeds: 42, 43, 44, 45, 46; development base `11000000`, audit base `22000000`, confirmation bases `[33000000, 44000000]`
- Device: `cuda`; git commit `efcc5f0b4d3ec3557754d01aaf26c2dfad542ee7`; Python `3.12.0`
- M2.1–M3 implementations, protocols, evidence and frozen concept checkpoints preserved unchanged; M4 compute tracked separately (budget 8 GPU-hours).

## 1. Final research decision

### **PROCEED**

- All pre-registered Gates A-H are satisfied under the frozen M4 protocol. Recommend separately reviewed next milestone; M4 does not merge to main or start M5 automatically.

## 2. Gate summary

| Gate | Satisfied | Key evidence |
|---|---|---|
| A — Reference/isolation | yes | M3 reproduction 1.0000; checkpoint integrity yes; isolation pass yes |
| B — Unexplained diagnosis | yes | precision 1.0000, recall 1.0000, FDR known 0.0000 |
| C — Relationship discovery | yes | cat 1.0000 (n=38), num 1.0000 (n=52), physics reported separately 1.0000 |
| D — Experiment efficiency | yes | adaptive vs random reduction 0.2589; adaptive exp mean 2.0000 |
| E — Dependency/roles | yes | relevant-var F1 0.9943, permutation success 1.0000 |
| F — Validation/memory | yes | false validation rate 0.0000 (0/174) |
| G — Knowledge reuse | yes | related reduction 0.3093; unrelated control -0.0152; checkpoints intact yes |
| H — Open-ended episodes | yes | identifiable success 1.0000 (n=48); no-relation correctness 1.0000; within budget yes |

## 3. Stage A — M3 reproduction, checkpoint integrity and isolation

- Frozen M3 protocol SHA-256 preserved: yes (`90c069a78583ac97f257c77aa17b77cf996158643cfef9ec19cec9fc82acb4db`)
- M3 reference reproduction accuracy (min of individual/seq5/seq10/OOD5): 1.0000; checkpoints 10; unchanged: yes
- Isolation/leakage audit: all checks passed yes (static import audit + runtime worker whitelist/leakage probes; see `isolation_audit.json`).

## 4. Stage B — Genuine unexplained diagnosis

Cases: 56; precision 1.0000, recall 1.0000, false discovery on solvable known 0.0000, search-exhaustion vs missing-knowledge accuracy 1.0000.

Label transitions: `{"EXPLAINED->EXPLAINED": 16, "GENUINE_UNEXPLAINED->GENUINE_UNEXPLAINED": 20, "SEARCH_EXHAUSTED->SEARCH_EXHAUSTED": 12, "UNIDENTIFIABLE->UNIDENTIFIABLE": 8}`

## 5. Stage C — Relationship discovery

| Domain | n | Discovery success | Relevant-var F1 mean |
|---|---|---|---|
| Categorical | 38 | 1.0000 | 1.0000 |
| Numerical | 52 | 1.0000 | see per-profile JSON |
| Physics (reported separately) | 8 | 1.0000 | see physics metrics |

By categorical profile: `{"composition": {"n": 4, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "in_language_atomic": {"n": 10, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "in_language_conjunction": {"n": 10, "success_rate": 1.0, "relevant_variable_f1": 0.9666666666666666}, "in_language_switch": {"n": 10, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "misleading": {"n": 4, "success_rate": 1.0, "relevant_variable_f1": 1.0}}`

By numerical profile: `{"conditional_linear": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "interaction": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "linear": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "misleading": {"n": 4, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "quadratic": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "saturation": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}, "threshold_relu": {"n": 8, "success_rate": 1.0, "relevant_variable_f1": 1.0}}`

Physics metrics (separate, not merged into numerical gate): `[{"friction_product_identified": true, "friction_product_relative_error": 0.00046566736281595687, "mass_identified": true, "mass_relative_error": 0.00022476018783503053, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.0006155218131897651, "mass_identified": true, "mass_relative_error": 0.0004238798408061539, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 1.4298475937572225e-05, "mass_identified": true, "mass_relative_error": 8.704134440984172e-06, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.00015824037842823325, "mass_identified": true, "mass_relative_error": 0.00010255018997707231, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.001129188110389067, "mass_identified": true, "mass_relative_error": 0.0007810900678916614, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"fri`

## 6. Stage C selection comparison / Gate D experiment efficiency

Adaptive vs random experiment reduction: **0.2589**; adaptive success 0.9167, random success 0.8333; tasks 16, budget 20.

| Policy | Experiments mean | Success | Redundant actions | Predictions evaluated | Wall s |
|---|---|---|---|---|---|
| adaptive | 2.0000 | 1.0000 | 0.0000 | 10.0625 | 0.1341 |
| counterfactual | 2.1875 | 1.0000 | 0.0000 | 12.0000 | 0.1599 |
| coverage | 3.1875 | 1.0000 | 0.9375 | 13.6875 | 0.2041 |
| expected_information_gain | 2.0000 | 1.0000 | 0.0000 | 10.0625 | 0.1332 |
| max_disagreement | 2.0000 | 1.0000 | 0.0000 | 10.0625 | 0.1341 |
| novelty | 2.8750 | 1.0000 | 0.6875 | 13.0625 | 0.1898 |
| random | 2.5625 | 1.0000 | 0.3750 | 12.4375 | 0.0046 |
| uncertainty | 2.0000 | 1.0000 | 0.0000 | 10.0625 | 0.1368 |

Full-discovery adaptive vs random contrast: `{"n": 12, "adaptive_success_rate": 0.9166666666666666, "random_success_rate": 0.8333333333333334, "mean_experiment_reduction_on_both_success": 0.25894915861081275, "records": "omitted"}`

## 7. Stage D/E — Dependency, roles and invariants

Relevant-variable F1 mean 0.9943; variable-permutation predictive success 1.0000 (n=26); unidentifiable abstention 1.0000 (n=20).

Dependency summary: `{"n_dependency_reports": 98, "interaction_relations_detected": 35, "conditional_relation_instances": 27, "distinct_condition_variables": ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "x0", "x2", "x3", "x4"], "multi_intervention_accuracy": {"mean": 1.0, "std": 0.0, "n": 98, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "permutation_equivariance_all_invariant": true, "relevant_variable_f1_from_stage_c": {"mean": 0.9965986394557822, "std": 0.0336717514850737, "n": 98, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6666666666666666, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "manual_task_specific_roles_supplied": false, "invariant_under_variable_permutation_tested": true, "multi_intervention_effects_recorded": true}`

## 8. Stage E — Internal simulation vs external evidence

All separation checks passed: **yes**; external observations 21416; internal predictions stored separately 969; provenance violations 0.

## 9. Stage F — Memory, resumption and validation

False validation rate 0.0000 (0/174); abstention correctness on outside/unidentifiable/changing 1.0000.

Memory lifecycle all checks: `{"all_lifecycle_states_supported": true, "external_observations_only_in_prior_memory": true, "rejected_retained": true, "reload_persistent_memory": true, "stale_overridden_by_new_evidence": true}`; resume checks: `{"checkpoint_created_and_persisted": true, "no_duplicate_evidence_ids_after_resume": true, "partial_investigation_stopped_before_completion": true, "resumed_investigation_completed": true, "resumed_result_matches_uninterrupted": true}`; wrong-prediction rejection checks: `{"true_hypotheses_pass": true, "wrong_hypotheses_rejected": true, "independent_verification_required": true}`.

## 10. Stage G — Knowledge reuse

| Variant | Mean experiments or reduction | Success rate |
|---|---|---|
| Scratch | 32.9375 | 0.9375 |
| Related concept init | 22.7500; reduction 0.3093 | 1.0000 |
| Related + memory | 41.0000; reduction -0.2448 | 0.7500 |
| Unrelated concept init (control) | reduction -0.0152 | 0.9375 |
| Existing concept composition | reduction 0.0190 | 0.9375 |
| Previous experimental memory | mean reduction vs same-relation scratch 0.0523 | 1.0000 |

Negative transfer counts: `{"existing_concept_composition": 0, "related_concept_init": 0, "unrelated_concept_init": 2, "related_plus_memory": 4, "previous_experimental_memory": 0}`; frozen checkpoints intact: **yes** (21 files).

## 11. Stage H — Open-ended episodes

Total episodes 68; identifiable success 1.0000 (n=48); no-missing-relationship correctness 1.0000 (n=8); abstention/unidentifiable/changing success 1.0000 (n=12); all episode success 1.0000; within budget **yes** (max 120 experiments).

## 12. Strong baseline comparison

| Baseline | n applicable | Success | Relevant-var F1 | Experiments mean | Wall s |
|---|---|---|---|---|---|
| complete_mesh_investigator | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4391 |
| conventional_active_learning_uncertainty | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4385 |
| coverage_exploration | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4391 |
| exhaustive_hypothesis_search_same_language | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4487 |
| mesh_without_memory | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4422 |
| mesh_without_reuse | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4413 |
| random_experimentation | 8 | 1.0000 | 1.0000 | 30.7500 | 0.4417 |
| relevant_causal_dependency_baseline | 5 | 0.4000 | 0.9000 | 24.0000 | 0.0123 |
| small_neural_predictor | 9 | 0.0000 | 1.0000 | 16.0000 | 0.3753 |
| symbolic_regression | 5 | 0.2000 | 1.0000 | 24.0000 | 0.0897 |

Continuous-only baselines are reported N/A on discrete categorical schemas; all baselines use the public isolated interface only.

## 13. Failed/imperfect configurations, calibration and resources

- Failed/imperfect configurations preserved: **22** entries (see `failed_experiments.json`; includes imperfect policies, negative transfer controls and baseline failures).
- Uncertainty calibration: n=368, ECE=0.0335, mean confidence 0.9581, mean accuracy 0.9810.
- Complete investigation traces exported: 8 (successful and unsuccessful; see `traces/` and `investigation_traces.json`).
- Resource totals: `{"wall_seconds": 729.8782618008554, "gpu_hours": 0.20274396161134872, "training_steps": 5640, "training_examples": 4346880, "estimated_training_flops": 38455080960.0, "evaluation_calls": 14234, "peak_gpu_memory_allocated_mb": 18.26416015625, "device": "cuda"}`.

## 14. Decision, interpretation and limitations

**Final decision: `PROCEED`.**

- All pre-registered Gates A-H are satisfied under the frozen M4 protocol. Recommend separately reviewed next milestone; M4 does not merge to main or start M5 automatically.

Scope and limitations:
- All discoveries are inside the declared machine-readable hypothesis language. No genuinely new representation is claimed; outside-language episodes require `OUTSIDE_HYPOTHESIS_LANGUAGE` / search-exhausted abstention.
- Hidden equations/parameters/latent variants live only in the isolated worker; evaluation ground truth is computed in a separate evaluator/oracle module. Agent imports and runtime public payloads are audited for leakage.
- Minimal 1-D friction physics is reported separately; acceleration data identify mass and the product mu*g but not mu and g individually (equivalence class).
- Prior experimental memory on a same-relation clone did not necessarily reduce screening cost; negative transfer/unrelated controls are reported explicitly.
- Synthetic benchmark scale is modest; mean/std/CIs are descriptive and not high-powered significance claims.

## 15. Reproduction commands

```bash
.venv\Scripts\seedcode.exe mesh research-m4 --device cpu --smoke --output outputs/meshconcept/m4_smoke
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m4
```

Artifacts: protocol.json, environment.json, dataset_manifest.json, development_selection.json, stage_a_reference_report.json, isolation_audit.json, diagnosis_results.json, discovery_results.json, experiment_selection.json, dependency_discovery.json, internal_simulation.json, validation_memory.json, knowledge_reuse.json, open_ended_results.json, baseline_comparison.json, efficiency_curves.json, false_discovery.json, uncertainty_calibration.json, statistical_analysis.json, failed_experiments.json, investigation_traces.json, resource_usage.json, results.csv, report.md, traces/*.json, plots/*.svg.
