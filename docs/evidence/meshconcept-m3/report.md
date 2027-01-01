# MeshConcept M3 — Intelligent Concept Routing and Preliminary Knowledge Gap Detection

- Protocol: `meshconcept-m3-v1` SHA-256 `b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05`
- Formal protocol-compliant run: **yes**
- Seeds: 42, 43, 44, 45, 46; development dataset `20290101`, audit dataset `20290111`, confirmation datasets `20290121, 20290131`
- Frozen reference library: M2.3 H architecture (local_role, hidden 32, 140 steps, coverage boundary_mixture + rollout); max concepts 250
- Primary learned router: `hierarchical_compatibility_retrieval`; primary planner mode: `bounded_graph`
- Implementation commit: `45982ea974427d81797b8a83c1329f1ec34b7cbd`; device: `cuda (NVIDIA GeForce GTX 1060)`
- M2.1/M2.2/M2.3 historical evidence and frozen protocols preserved unchanged; M3 compute budget tracked separately from historical M2 research.

## 1. Final research decision

### **PROCEED**

- All pre-registered gates A-G are satisfied (D3 fully hidden roles remains exploratory). Recommend separately reviewed M4 Knowledge Gap Detection and Discovery; M4 is not started automatically.

| Gate | Satisfied | Detail |
|---|---|---|
| gate_a_reference | yes | all checks passed |
| gate_b_learned_routing | yes | all checks passed |
| gate_c_compositional_routing | yes | all checks passed |
| gate_d_sparse_computation | yes | all checks passed |
| gate_e_incremental_registration | yes | all checks passed |
| gate_f_knowledge_gap | yes | all checks passed |
| gate_g_role_identification | yes | all checks passed |

Oracle routing, symbolic verification and exhaustive concept evaluation are references/controls only and are never counted as learned routing. All per-seed results are paired by (dataset seed, model seed); uncertainty intervals are descriptive for n=10 runs.

### Architecture diagram

```
Observation / Goal (no concept identity)
        -> Task representation (initial + goal one-hot + changed mask)
        -> Concept Router / Capability Retrieval (metadata descriptors)
        -> Candidate Concept Retrieval (sparse)
        -> Concept Selection / Composition (greedy/beam/bounded search)
        -> Independent Frozen Concept Models (lazy checkpoint loading)
        -> Predicted Outcome / Trajectory
        -> Verification / Uncertainty (external goal/observation vs internal)
             +-> Verified solution | Retry alternative | Knowledge-gap hypothesis
Concept Registry: IDs/checkpoints/architecture/schemas/roles (visibility-
controlled)/behavior descriptors/embeddings/competence/uncertainty/resources
```

## 2. Stage A — Reference reproduction and frozen registry

- Registry separates lightweight metadata from checkpoint weights, supports incremental registration/removal, lazy model loading and exposes only role-visibility-controlled public views to the router. No rule, threshold, concept name or hidden role field is a router input.
| Dataset | Ind. ID | Ind. OOD | seq5 | seq10 | seq15 | seq20 | OOD init | Ind@100 | Comp@100 | Active params | CKPT OK | Continual mixed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20290121 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1476 | yes | 1.0000 |
| 20290131 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1476 | yes | 1.0000 |

- Gate A reference_individual_id: satisfied=yes ({"threshold": 0.98, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A reference_heldout_composition: satisfied=yes ({"threshold": 0.9, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A reference_ood_initial_state: satisfied=yes ({"threshold": 0.9, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A reproduction_within_m23_tolerance: satisfied=yes ({"tolerance": 0.05, "observed_deviations": {"individual": 0.0, "heldout": 0.0, "ood": 0.0}})
- Gate A checkpoint_integrity: satisfied=yes ({"observed": true})
- Gate A continual_new_accuracy: satisfied=yes ({"threshold": 0.95, "observed": {"n": 4, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0]}})
- Gate A continual_old_degradation: satisfied=yes ({"threshold_max": 0.02, "observed": {"n": 2, "mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "ci95_halfwidth": 0.0, "values": [0.0, 0.0]}})
- Gate A continual_mixed_sequence: satisfied=yes ({"threshold": 0.9, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A sparse_active_parameter_ratio: satisfied=yes ({"threshold_max": 1.01, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A scaling_100_individual: satisfied=yes ({"threshold": 0.9, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A scaling_100_composition: satisfied=yes ({"threshold": 0.9, "observed": {"n": 2, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0]}})
- Gate A no_evaluation_leakage: satisfied=yes ({"observed": true})

## 3. Stage B — Single-concept routing architectures

| Architecture | Task success | Identifiable sel. | Candidates/query | Model execs/query | Router params | Train s | Router+verify ms/query | Counted learned |
|---|---|---|---|---|---|---|---|---|
| exhaustive_concept_evaluation | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 10.00 ± 0.00 | 10.00 ± 0.00 | 0 ± 0 | 0.00 ± 0.00 | 0.023 ± 0.004 | no |
| hierarchical_compatibility_retrieval | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 2.81 ± 0.01 | 1.00 ± 0.00 | 2,801 ± 0 | 1.35 ± 0.03 | 0.039 ± 0.006 | yes |
| hybrid_retrieval_reranking | 0.9980 ± 0.0016 | 0.9970 ± 0.0023 | 5.00 ± 0.00 | 1.00 ± 0.00 | 2,801 ± 0 | 1.35 ± 0.03 | 0.042 ± 0.003 | yes |
| learned_compatibility_scoring | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 10.00 ± 0.00 | 1.00 ± 0.00 | 2,801 ± 0 | 1.35 ± 0.03 | 0.028 ± 0.004 | yes |
| learned_embedding_similarity | 0.9585 ± 0.0084 | 0.9422 ± 0.0165 | 10.00 ± 0.00 | 1.00 ± 0.00 | 7,072 ± 0 | 1.04 ± 0.06 | 0.029 ± 0.004 | yes |
| lightweight_neural_classifier | 0.8995 ± 0.0273 | 0.8593 ± 0.0354 | 10.00 ± 0.00 | 1.00 ± 0.00 | 9,482 ± 0 | 0.64 ± 0.03 | 0.029 ± 0.003 | yes |
| nearest_neighbor_retrieval | 0.5657 ± 0.0261 | 0.4899 ± 0.0324 | 10.00 ± 0.00 | 1.00 ± 0.00 | 0 ± 0 | 0.00 ± 0.00 | 0.022 ± 0.003 | yes |
| oracle_reference | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0 ± 0 | 0.00 ± 0.00 | 0.023 ± 0.003 | no |
| random | 0.1390 ± 0.0132 | 0.0993 ± 0.0181 | 10.00 ± 0.00 | 1.00 ± 0.00 | 0 ± 0 | 0.00 ± 0.00 | 0.176 ± 0.013 | yes |

Task inputs contain only initial state and desired goal/changed mask; no concept id/name/order/rule is supplied. Task success is verified against the goal, accepting any valid solution. Oracle routing is an upper reference only.

- Gate B single_concept_task_success: satisfied=yes ({"threshold": 0.95, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate B identifiable_selection_accuracy: satisfied=yes ({"threshold": 0.95, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate B within_five_points_of_oracle: satisfied=yes ({"threshold_max_gap": 0.05, "oracle_observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "observed_gap": {"n": 10, "mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "ci95_halfwidth": 0.0, "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
- Gate B independent_dataset_consistency: satisfied=yes ({"per_dataset": {"20290121": {"task_success_rate": 1.0, "identifiable_selection_accuracy": 1.0, "oracle_task_success_rate": 1.0, "gap_below_oracle": 0.0}, "20290131": {"task_success_rate": 1.0, "identifiable_selection_accuracy": 1.0, "oracle_task_success_rate": 1.0, "gap_below_oracle": 0.0}}})
- Gate B no_concept_identity_leakage: satisfied=yes ({"observed": true})

## 4. Stage C — Multi-concept compositional routing

| Depth | Planner mode | Task success | Alternative-path fraction | Mean expansions | Latency ms/task | Budget-exhausted fraction |
|---|---|---|---|---|---|---|
| 1 | beam | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 5.1 ± 0.0 | 0.27 ± 0.02 | 0.000 ± 0.000 |
| 1 | bounded_graph **(primary)** | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 5.1 ± 0.0 | 0.26 ± 0.02 | 0.000 ± 0.000 |
| 1 | goal_conditioned_beam | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 5.1 ± 0.0 | 0.28 ± 0.04 | 0.000 ± 0.000 |
| 1 | goal_conditioned_greedy | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 0.6 ± 0.0 | 0.16 ± 0.02 | 0.000 ± 0.000 |
| 1 | greedy | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 0.6 ± 0.0 | 0.17 ± 0.01 | 0.000 ± 0.000 |
| 1 | hybrid_retrieval_planning | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 5.1 ± 0.0 | 0.37 ± 0.03 | 0.000 ± 0.000 |
| 1 | learned_sequential | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 0.6 ± 0.0 | 0.22 ± 0.02 | 0.000 ± 0.000 |
| 1 | retrieval_planning | 1.0000 ± 0.0000 | 0.47 ± 0.04 | 5.1 ± 0.0 | 0.33 ± 0.03 | 0.000 ± 0.000 |
| 3 | beam | 1.0000 ± 0.0000 | 0.97 ± 0.00 | 78.6 ± 4.6 | 1.07 ± 0.06 | 0.000 ± 0.000 |
| 3 | bounded_graph **(primary)** | 1.0000 ± 0.0000 | 0.97 ± 0.00 | 46.9 ± 1.6 | 0.99 ± 0.06 | 0.000 ± 0.000 |
| 3 | goal_conditioned_beam | 1.0000 ± 0.0000 | 0.97 ± 0.00 | 78.6 ± 4.6 | 1.03 ± 0.05 | 0.000 ± 0.000 |
| 3 | goal_conditioned_greedy | 0.8700 ± 0.0000 | 0.97 ± 0.01 | 1.7 ± 0.0 | 0.47 ± 0.03 | 0.000 ± 0.000 |
| 3 | greedy | 0.8700 ± 0.0000 | 0.97 ± 0.01 | 1.7 ± 0.0 | 0.51 ± 0.05 | 0.000 ± 0.000 |
| 3 | hybrid_retrieval_planning | 1.0000 ± 0.0000 | 0.97 ± 0.00 | 78.6 ± 4.6 | 1.13 ± 0.06 | 0.000 ± 0.000 |
| 3 | learned_sequential | 0.8650 ± 0.0135 | 0.99 ± 0.01 | 1.7 ± 0.0 | 0.64 ± 0.05 | 0.000 ± 0.000 |
| 3 | retrieval_planning | 1.0000 ± 0.0000 | 0.97 ± 0.00 | 78.6 ± 4.6 | 1.19 ± 0.25 | 0.000 ± 0.000 |
| 5 | beam | 0.9900 ± 0.0105 | 1.00 ± 0.00 | 132.7 ± 28.5 | 1.44 ± 0.25 | 0.000 ± 0.000 |
| 5 | bounded_graph **(primary)** | 1.0000 ± 0.0000 | 1.00 ± 0.00 | 83.1 ± 22.3 | 1.30 ± 0.25 | 0.000 ± 0.000 |
| 5 | goal_conditioned_beam | 0.9900 ± 0.0105 | 1.00 ± 0.00 | 132.7 ± 28.5 | 1.43 ± 0.24 | 0.000 ± 0.000 |
| 5 | goal_conditioned_greedy | 0.7700 ± 0.0211 | 1.00 ± 0.00 | 2.5 ± 0.1 | 0.66 ± 0.03 | 0.000 ± 0.000 |
| 5 | greedy | 0.7700 ± 0.0211 | 1.00 ± 0.00 | 2.5 ± 0.1 | 0.74 ± 0.17 | 0.000 ± 0.000 |
| 5 | hybrid_retrieval_planning | 0.9900 ± 0.0105 | 1.00 ± 0.00 | 132.7 ± 28.5 | 1.51 ± 0.23 | 0.000 ± 0.000 |
| 5 | learned_sequential | 0.8060 ± 0.0241 | 1.00 ± 0.00 | 2.4 ± 0.2 | 0.85 ± 0.09 | 0.000 ± 0.000 |
| 5 | retrieval_planning | 0.9900 ± 0.0105 | 1.00 ± 0.00 | 132.7 ± 28.5 | 1.52 ± 0.23 | 0.000 ± 0.000 |
| 10 | beam | 0.9100 ± 0.0105 | 1.00 ± 0.00 | 316.1 ± 11.9 | 2.90 ± 0.08 | 0.095 ± 0.005 |
| 10 | bounded_graph **(primary)** | 0.9950 ± 0.0053 | 1.00 ± 0.00 | 211.8 ± 18.6 | 2.49 ± 0.09 | 0.010 ± 0.000 |
| 10 | goal_conditioned_beam | 0.9100 ± 0.0105 | 1.00 ± 0.00 | 316.1 ± 11.9 | 2.87 ± 0.12 | 0.095 ± 0.005 |
| 10 | goal_conditioned_greedy | 0.5950 ± 0.0264 | 1.00 ± 0.00 | 5.5 ± 0.0 | 1.30 ± 0.07 | 0.000 ± 0.000 |
| 10 | greedy | 0.5950 ± 0.0264 | 1.00 ± 0.00 | 5.5 ± 0.0 | 1.34 ± 0.18 | 0.000 ± 0.000 |
| 10 | hybrid_retrieval_planning | 0.9100 ± 0.0105 | 1.00 ± 0.00 | 316.1 ± 11.9 | 2.98 ± 0.07 | 0.095 ± 0.005 |
| 10 | learned_sequential | 0.6460 ± 0.0337 | 1.00 ± 0.00 | 5.1 ± 0.1 | 1.77 ± 0.07 | 0.000 ± 0.000 |
| 10 | retrieval_planning | 0.9100 ± 0.0105 | 1.00 ± 0.00 | 316.1 ± 11.9 | 2.93 ± 0.09 | 0.095 ± 0.005 |
| 15 | beam | 0.8800 ± 0.0000 | 1.00 ± 0.00 | 379.9 ± 13.5 | 3.40 ± 0.18 | 0.130 ± 0.011 |
| 15 | bounded_graph **(primary)** | 1.0000 ± 0.0000 | 1.00 ± 0.00 | 256.9 ± 9.7 | 3.06 ± 0.36 | 0.020 ± 0.021 |
| 15 | goal_conditioned_beam | 0.8800 ± 0.0000 | 1.00 ± 0.00 | 379.9 ± 13.5 | 3.47 ± 0.25 | 0.130 ± 0.011 |
| 15 | goal_conditioned_greedy | 0.5500 ± 0.0105 | 1.00 ± 0.00 | 8.2 ± 0.0 | 1.70 ± 0.15 | 0.000 ± 0.000 |
| 15 | greedy | 0.5500 ± 0.0105 | 1.00 ± 0.00 | 8.2 ± 0.0 | 1.74 ± 0.23 | 0.000 ± 0.000 |
| 15 | hybrid_retrieval_planning | 0.8800 ± 0.0000 | 1.00 ± 0.00 | 379.9 ± 13.5 | 3.74 ± 0.50 | 0.130 ± 0.011 |
| 15 | learned_sequential | 0.5780 ± 0.0466 | 1.00 ± 0.00 | 7.8 ± 0.5 | 2.65 ± 0.18 | 0.000 ± 0.000 |
| 15 | retrieval_planning | 0.8800 ± 0.0000 | 1.00 ± 0.00 | 379.9 ± 13.5 | 3.48 ± 0.17 | 0.130 ± 0.011 |
| 20 | beam | 0.8300 ± 0.0105 | 1.00 ± 0.00 | 401.8 ± 7.4 | 3.72 ± 0.24 | 0.170 ± 0.011 |
| 20 | bounded_graph **(primary)** | 0.9800 ± 0.0000 | 1.00 ± 0.00 | 261.1 ± 1.6 | 3.16 ± 0.25 | 0.010 ± 0.011 |
| 20 | goal_conditioned_beam | 0.8300 ± 0.0105 | 1.00 ± 0.00 | 401.8 ± 7.4 | 3.58 ± 0.16 | 0.170 ± 0.011 |
| 20 | goal_conditioned_greedy | 0.4700 ± 0.0527 | 1.00 ± 0.00 | 11.8 ± 0.9 | 2.31 ± 0.53 | 0.000 ± 0.000 |
| 20 | greedy | 0.4700 ± 0.0527 | 1.00 ± 0.00 | 11.8 ± 0.9 | 2.33 ± 0.43 | 0.000 ± 0.000 |
| 20 | hybrid_retrieval_planning | 0.8300 ± 0.0105 | 1.00 ± 0.00 | 401.8 ± 7.4 | 3.79 ± 0.13 | 0.170 ± 0.011 |
| 20 | learned_sequential | 0.4820 ± 0.0239 | 1.00 ± 0.00 | 11.5 ± 0.4 | 3.55 ± 0.57 | 0.000 ± 0.000 |
| 20 | retrieval_planning | 0.8300 ± 0.0105 | 1.00 ± 0.00 | 401.8 ± 7.4 | 3.81 ± 0.32 | 0.170 ± 0.011 |

Primary mode: `bounded_graph`. Distractor-condition success: 0.8688 ± 0.0198; noisy-prediction diagnostic success: 0.9950 ± 0.0065. Success requires verified goal equality and accepts alternative valid paths; oracle identities are never supplied.

- Gate C seq5_success: satisfied=yes ({"threshold": 0.9, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate C seq10_success: satisfied=yes ({"threshold": 0.85, "observed": {"n": 10, "mean": 0.9949999999999999, "std": 0.0052704627669473035, "ci95": [0.9917333333333332, 0.9982666666666665], "ci95_halfwidth": 0.0032666666666666695, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 0.99, 0.99, 0.99, 0.99]}})
- Gate C alternative_valid_solutions_goal_verified: satisfied=yes ({"threshold_min_alternative_fraction": 0.05, "observed_alternative_fraction_seq5_seq10": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "verification_source_goal_equality": true})
- Gate C no_oracle_identities_during_inference: satisfied=yes ({"observed": true})

## 5. Stage D — Role identification

| Variant | D2 success | D2 attempts | D3 exploratory success | D3 attempts | D3 multiple-valid fraction |
|---|---|---|---|---|---|
| standard | 1.0000 ± 0.0000 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |
| irrelevant_variables | 1.0000 ± 0.0000 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |
| ambiguous_bindings | 1.0000 ± 0.0000 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |
| variable_permutation | 0.4333 ± 0.0878 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |
| role_substitution | 0.4333 ± 0.0878 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |
| unseen_variable_identifiers | 0.4333 ± 0.0878 | 70.0 ± 0.0 | 1.0000 ± 0.0000 | 560.0 ± 0.0 | 1.00 ± 0.00 |

D1 declared-role task success: 1.0000 ± 0.0000. D2 withholds source roles and never reads hidden role fields; target roles remain declared. D3 withholds both roles and exhaustively searches permitted variable pairs; it is exploratory and demonstrates role binding, not causal structure discovery.

- Gate G declared_roles_task_success: satisfied=yes ({"threshold": 0.9, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate G partially_hidden_roles_task_success: satisfied=yes ({"threshold": 0.85, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "conditions": ["standard", "irrelevant_variables", "ambiguous_bindings"]})
- Gate G no_hidden_role_labels_during_inference: satisfied=yes ({"observed": true})
- Gate G role_binding_distinguished_from_causal_discovery: satisfied=yes ({"observed": true})

## 6. Stage E — Preliminary knowledge gap detection

| Metric | Mean ± std |
|---|---|
| precision | 1.0000 ± 0.0000 |
| recall | 0.9625 ± 0.0000 |
| false_positive_rate | 0.0000 ± 0.0000 |
| false_positive_rate_on_solvable_known_tasks | 0.0000 ± 0.0000 |
| false_positive_rate_on_unfamiliar_known_inputs | 0.0000 ± 0.0000 |
| auroc_score | 0.9997 ± 0.0005 |
| false_positive_rate_on_solvable_known_tasks | 0.0000 ± 0.0000 |

| Category (pooled across runs) | Count | SOLVED | SEARCH_EXHAUSTED | INSUFFICIENT_EVIDENCE | AMBIGUOUS | OUTSIDE_COMPETENCE | POTENTIAL_KNOWLEDGE_GAP |
|---|---|---|---|---|---|---|---|
| ambiguous_goal | 400 | 0 | 0 | 0 | 400 | 0 | 0 |
| impossible_goal | 400 | 0 | 0 | 0 | 0 | 400 | 0 |
| information_missing | 400 | 0 | 0 | 400 | 0 | 0 | 0 |
| known_composition | 400 | 400 | 0 | 0 | 0 | 0 | 0 |
| known_single | 800 | 800 | 0 | 0 | 0 | 0 | 0 |
| known_unfamiliar_inputs | 400 | 400 | 0 | 0 | 0 | 0 | 0 |
| no_action | 200 | 200 | 0 | 0 | 0 | 0 | 0 |
| stochastic_outcome | 400 | 0 | 0 | 0 | 0 | 400 | 0 |
| withheld_concept | 800 | 0 | 0 | 0 | 0 | 30 | 770 |

POTENTIAL_KNOWLEDGE_GAP is a hypothesis, not proof of a missing concept. SEARCH_EXHAUSTED, INSUFFICIENT_EVIDENCE, AMBIGUOUS and OUTSIDE_COMPETENCE are reported separately. Independent symbolic verification is used only for benchmark ground-truth labels; inference uses observation/goal verification, compatibility, support distance, uncertainty and search evidence.

- Gate F missing_concept_precision: satisfied=yes ({"threshold": 0.9, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "pooled": 1.0})
- Gate F missing_concept_recall: satisfied=yes ({"threshold": 0.8, "observed": {"n": 10, "mean": 0.9625, "std": 0.0, "ci95": [0.9625, 0.9625], "ci95_halfwidth": 0.0, "values": [0.9625, 0.9625, 0.9625, 0.9625, 0.9625, 0.9625, 0.9625, 0.9625, 0.9625, 0.9625]}, "pooled": 0.9625})
- Gate F false_positive_rate_solvable_known: satisfied=yes ({"threshold_max": 0.05, "observed": {"n": 10, "mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "ci95_halfwidth": 0.0, "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
- Gate F distinguish_unfamiliar_known_inputs: satisfied=yes ({"threshold_max_fpr": 0.1, "observed_fpr": {"n": 10, "mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "ci95_halfwidth": 0.0, "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
- Gate F ambiguous_and_inconclusive_reported_separately: satisfied=yes ({"ambiguous_reported": true, "inconclusive_reported": true})

## 7. Stage F — Sparse computation and incremental registration

### Sparse computation (Gate D)

| Concepts | Candidate retrieval mean | Candidate p95 | Model execs/query mean | Model execs p95 | Cost proxy reduction vs exhaustive | Cold wall reduction | Sparse task success | Exhaustive execs/query |
|---|---|---|---|---|---|---|---|---|
| 100 | 12.61 ± 0.03 | 15.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3.83 ± 0.01 | 1.11 ± 0.06 | 1.0000 ± 0.0000 | 100.0 ± 0.0 |
| 250 | 31.21 ± 0.18 | 33.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 3.96 ± 0.02 | 2.40 ± 0.10 | 1.0000 ± 0.0000 | 250.0 ± 0.0 |

Sparse inference includes capability retrieval, compatibility reranking, lazy model loading, selected concept execution and verification. Cold wall-clock reduction is reported separately from the estimated cost proxy; the proxy is the pre-registered inference-cost check. No exhaustive model execution is used for routine queries.

- Gate D registered_concepts: satisfied=yes ({"threshold": 100, "observed": {"n": 10, "mean": 100.0, "std": 0.0, "ci95": [100.0, 100.0], "ci95_halfwidth": 0.0, "values": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}})
- Gate D no_exhaustive_model_execution: satisfied=yes ({"observed": true})
- Gate D p95_concept_model_executions: satisfied=yes ({"threshold_max": 5.0, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate D mean_candidate_retrieval_fraction: satisfied=yes ({"threshold_max": 0.35, "observed": {"n": 10, "mean": 0.12614583333333335, "std": 0.00028548339987630986, "ci95": [0.1259688888888889, 0.12632277777777778], "ci95_halfwidth": 0.00017694444444444306, "values": [0.12641666666666668, 0.12641666666666668, 0.12641666666666668, 0.12641666666666668, 0.12641666666666668, 0.12587500000000001, 0.12587500000000001, 0.12587500000000001, 0.12587500000000001, 0.12587500000000001]}})
- Gate D inference_cost_reduction_vs_exhaustive: satisfied=yes ({"threshold": 2.0, "observed_proxy_ratio": {"n": 10, "mean": 3.832546539424167, "std": 0.008341104786905765, "ci95": [3.827376669115731, 3.837716409732603], "ci95_halfwidth": 0.005169870308436103, "values": [3.82463347262554, 3.82463347262554, 3.82463347262554, 3.82463347262554, 3.82463347262554, 3.8404596062227934, 3.8404596062227934, 3.8404596062227934, 3.8404596062227934, 3.8404596062227934]}, "observed_wall_clock_ratio_cold": {"n": 10, "mean": 1.1082028729550184, "std": 0.0552311961652968, "ci95": [1.0739702229105508, 1.142435522999486], "ci95_halfwidth": 0.03423265004446752, "values": [1.0899541543838513, 1.1015107537745432, 1.204542460392103, 1.0954275121949042, 1.093401313505108, 1.138350586198226, 1.132910774792478, 0.9982661719965837, 1.1570998346526467, 1.070565167659739]}})

### Incremental registration (Gate E)

| Mechanism | New-concept task success | Existing degradation | Router update s | Total registration/update s |
|---|---|---|---|---|
| hierarchical_registration | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.000 ± 0.000 | 0.782 ± 0.010 |
| embedding_registration_no_retrain | 0.1771 ± 0.0401 | 0.2293 ± 0.0409 | 4.953 ± 0.038 | 5.735 ± 0.042 |
| incremental_router_updates | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.488 ± 0.005 | 1.271 ± 0.013 |
| local_routing_updates | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.491 ± 0.011 | 1.273 ± 0.013 |
| full_router_retraining | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 3.324 ± 0.029 | 4.107 ± 0.034 |

Registration-cost comparison (final count 250): hierarchical cumulative registration 3.820 s vs full router retraining 7.299 s (ratio 0.523). Existing concept checkpoints are bitwise unchanged across registration.

- Gate E registered_concepts: satisfied=yes ({"threshold": 100, "observed": {"n": 10, "mean": 250.0, "std": 0.0, "ci95": [250.0, 250.0], "ci95_halfwidth": 0.0, "values": [250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0]}})
- Gate E new_concept_routing_accuracy: satisfied=yes ({"threshold": 0.9, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate E new_concept_only_task_success: satisfied=yes ({"threshold": 0.9, "observed": {"n": 10, "mean": 1.0, "std": 0.0, "ci95": [1.0, 1.0], "ci95_halfwidth": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}})
- Gate E existing_routing_degradation: satisfied=yes ({"threshold_max": 0.02, "observed": {"n": 10, "mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "ci95_halfwidth": 0.0, "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}})
- Gate E checkpoints_unchanged: satisfied=yes ({"observed": true})
- Gate E cumulative_registration_cost_vs_full_retrain: satisfied=yes ({"threshold_max_ratio": 0.99, "observed_ratio": {"n": 10, "mean": 0.5352527803756221, "std": 0.015723763450661385, "ci95": [0.5255070908204376, 0.5449984699308066], "ci95_halfwidth": 0.009745689555184518, "values": [0.5234306488674878, 0.5243126440559819, 0.5281756490717456, 0.5119450301418453, 0.5235741986048287, 0.5522741216419896, 0.5505027807492744, 0.5523755395071931, 0.5552447903820287, 0.5306924007338463]}})

## 8. Stage G — Preliminary world-model interface

- Interfaces: observe, predict, retrieve_concepts, plan, execute_prediction, verify, detect_knowledge_gap.
- Separation checks: {"external_observations_have_source_external": true, "internal_predictions_marked_internal": true, "prediction_and_observation_stored_separately": true, "verification_does_not_use_prediction_as_ground_truth": true, "verification_evidence_count": 2, "verified_matching_external_observation": true}.
- External observations, internal predictions, actual outcomes, uncertainty and verification evidence are stored separately; the internal world model never validates its own predictions as ground truth. No full physics simulator or autonomous curiosity engine was built.

## 9. Statistical analysis, failed experiments and resources

- Paired statistics per (dataset seed, model seed), n=10 runs; mean, sample std, normal-approximation 95% CI in `statistical_analysis.json` (descriptive variability, not high-powered significance).
- `failed_experiments.json` preserves 270 entries: failed gate checks, imperfect alternative router/planner/mechanism configurations and unnecessary gap recommendations; nothing silently dropped.
- Recorded M3 compute: wall 1381.3 s (0.384 GPU-hours) of 8.00 h M3 budget (tracked separately from historical M2 research); peak CUDA allocated 70.8 MB; training steps 130200; examples 133324800; estimated FLOPs proxy 1,180,724,428,800.
- Learning histories are stored for compatibility, embedding, classifier routers and full router retraining in `learning_curves.json`; router compute-to-mastery (steps to >=0.95 validation task success) and estimated training FLOPs are recorded per architecture/training history.
- Aborted/failed attempts are disclosed in `m3_progress.md`; development selection is recorded before protocol freeze.

## 10. Limitations and scope

- Synthetic 8-variable categorical world and small local-role concept models; no claim of language, open-ended intelligence, general intelligence, autonomous concept discovery, RSI, agents or published NCM.
- Declared variable roles are manually specified and enable D1 routing/hierarchical retrieval; role-based representations use only declared target/source roles. D2/D3 infer bindings only over permitted variable candidates; D3 is exploratory and demonstrates role binding, not causal discovery or arbitrary structure learning.
- Sparse computation reduces candidate/activation work; on tiny models and GTX 1060 the measured cold wall-clock advantage can be smaller than the estimated cost-proxy advantage due to lazy checkpoint loading and kernel launch overhead. Both are reported separately.
- Frozen M2.3 H concept models are accurate on all 16 local role-value pairs, so natural known-concept input-generalization failure is rare in this library; outside-competence cases are represented by missing information, noisy/ambiguous observations, impossible goals and unfamiliar inputs, and reported separately from potential missing-concept gaps.
- Human-supervised routing labels are used to train learned routers on training tasks only; no concept identity is supplied at inference. Symbolic verifier/oracle controls are benchmark ground truth/reference only and never counted as learned capability.
- No M4, learned router automatic concept creation, curiosity engine, full physics simulator, or merge to `main` was performed.

## 11. Reproduction

```powershell
# CPU smoke mode
.venv\Scripts\seedcode.exe mesh research-m3 --device cpu --smoke --output outputs/meshconcept/m3_smoke
# development screening (dev dataset only, before freeze)
.venv\Scripts\seedcode.exe mesh research-m3 --device cuda --max-hours 8 --stage development --output outputs/meshconcept/m3
# audit integrity check (after freeze, not gate scoring)
.venv\Scripts\seedcode.exe mesh research-m3 --device cuda --max-hours 8 --stage audit --output outputs/meshconcept/m3
# formal confirmation with frozen protocol
.venv\Scripts\seedcode.exe mesh research-m3 --device cuda --max-hours 8 --stage confirmation --output outputs/meshconcept/m3
```

Artifacts: protocol, environment, dataset manifest, development selection, stage_a_reference_report, routing_comparisons, composition_routing, role_identification, knowledge_gap_detection, sparse_computation, incremental_registration, world_interface_validation, baseline_comparison, statistical_analysis, failed_experiments, learning_curves, resource_usage, results.csv, report.md, plots/.

**Stop after M3 and await independent review. Do not merge into `main`; do not start M4 automatically.**
