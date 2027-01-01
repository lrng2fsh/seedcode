# M4 Strong Baseline Comparison

Baselines use only the public isolated environment interface.  Scenarios evaluated:
`[{"environment": "categorical", "profile": "in_language_atomic", "seed": 33102005}, {"environment": "categorical", "profile": "in_language_conjunction", "seed": 33104001}, {"environment": "categorical", "profile": "in_language_switch", "seed": 33106020}, {"environment": "numerical", "profile": "linear", "seed": 33114000}, {"environment": "numerical", "profile": "threshold_relu", "seed": 33122005}, {"environment": "numerical", "profile": "conditional_linear", "seed": 33110000}, {"environment": "numerical", "profile": "interaction", "seed": 33112020}, {"environment": "physics", "profile": "physics", "seed": 33124000}]`.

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

- Random experimentation, exhaustive in-language search, coverage exploration,
  conventional uncertainty active learning, MeshConcept without memory, without reuse and
  complete investigator are evaluated across the scenario subset.
- Symbolic regression (evolutionary generic expression grammar), small neural predictor
  (with permutation-importance variable ranking; paired across five seeds on the linear
  scenario), and the continuous relevant causal/dependency polynomial baseline apply to
  continuous/physics schemas; categorical discrete N/A entries are explicitly reported
  rather than replaced by deliberately weak implementations.
- Baseline failures/imperfections are retained in `failed_experiments.json`.
