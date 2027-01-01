# M4 Dependency, Role and Invariant Recovery — Results

- Relevant-variable F1 mean: 0.9943 (threshold >= 0.90)
- Variable-permutation predictive success: 1.0000 on 26 scenarios (threshold >= 0.85)
- Unidentifiable abstention rate: 1.0000 on 20 cases
- Manual task-specific role labels supplied: no
- Dependency summary: `{"conditional_relation_instances": 27, "distinct_condition_variables": ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "x0", "x2", "x3", "x4"], "interaction_relations_detected": 35, "invariant_under_variable_permutation_tested": true, "manual_task_specific_roles_supplied": false, "multi_intervention_accuracy": {"mean": 1.0, "n": 98, "std": 0.0, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, "multi_intervention_effects_recorded": true, "n_dependency_reports": 98, "permutation_equivariance_all_invariant": true, "relevant_variable_f1_from_stage_c": {"mean": 0.9965986394557822, "n": 98, "std": 0.0336717514850737, "values": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6666666666666666, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}}`

The permutation benchmark re-runs discovery through a public variable-relabeling client
wrapper (random bijection of public names) and maps recovered relations back by the
inverse bijection before semantic scoring.  This validates predictive success after
variable permutation/substitution, not just syntactic equivariance.  Directed edges,
interaction/conditional structures, irrelevant variables, multi-intervention consistency
and permutation equivariance are recorded per case in `dependency_discovery.json` and
`discovery_results.json`.
