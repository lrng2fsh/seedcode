# M4 Stage B/C — Diagnosis and Relationship Discovery

## Stage B — Genuine unexplained diagnosis

- Cases: 56
- Precision (genuine unexplained): 1.0000
- Recall (genuine unexplained): 1.0000
- False discovery rate on solvable known cases: 0.0000
- Search-exhaustion vs missing-knowledge accuracy: 1.0000
- Label transitions: `{"EXPLAINED->EXPLAINED": 16, "GENUINE_UNEXPLAINED->GENUINE_UNEXPLAINED": 20, "SEARCH_EXHAUSTED->SEARCH_EXHAUSTED": 12, "UNIDENTIFIABLE->UNIDENTIFIABLE": 8}`

Genuinely novel in-language relations are diagnosed `GENUINE_UNEXPLAINED` / missing
knowledge; deterministic outside-language cases are diagnosed `SEARCH_EXHAUSTED`
(`OUTSIDE_HYPOTHESIS_LANGUAGE`); unidentifiable cases are diagnosed `UNIDENTIFIABLE`;
known-solvable cases with matching prior are `EXPLAINED`.

## Stage C — Discovered relationships

| Domain | n | Discovery success | Validation passed |
|---|---:|---:|---:|
| Categorical | 38 | 1.0000 | see `discovery_results.json` |
| Numerical | 52 | 1.0000 | see `discovery_results.json` |
| Physics (reported separately) | 8 | 1.0000 | see `physics_metrics` |

Categorical by profile: `{"composition": {"n": 4, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "in_language_atomic": {"n": 10, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "in_language_conjunction": {"n": 10, "relevant_variable_f1": 0.9666666666666666, "success_rate": 1.0}, "in_language_switch": {"n": 10, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "misleading": {"n": 4, "relevant_variable_f1": 1.0, "success_rate": 1.0}}`

Numerical by profile: `{"conditional_linear": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "interaction": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "linear": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "misleading": {"n": 4, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "quadratic": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "saturation": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}, "threshold_relu": {"n": 8, "relevant_variable_f1": 1.0, "success_rate": 1.0}}`

Physics metrics (mass/product identification and mu-g equivalence class): `[{"friction_product_identified": true, "friction_product_relative_error": 0.00046566736281595687, "mass_identified": true, "mass_relative_error": 0.00022476018783503053, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.0006155218131897651, "mass_identified": true, "mass_relative_error": 0.0004238798408061539, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 1.4298475937572225e-05, "mass_identified": true, "mass_relative_error": 8.704134440984172e-06, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.00015824037842823325, "mass_identified": true, "mass_relative_error": 0.00010255018997707231, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.001129188110389067, "mass_identified": true, "mass_relative_error": 0.0007810900678916614, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.0006962066404030819, "mass_identified": true, "mass_relative_error": 0.000405596410293087, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.0013395397603475218, "mass_identified": true, "mass_relative_error": 0.0005965627704220809, "mu_g_equivalence_class_reported": true, "template_is_physics": true}, {"friction_product_identified": true, "friction_product_relative_error": 0.0001825983944572458, "mass_identified": true, "mass_relative_error": 0.00016446224279228607, "mu_g_equivalence_class_reported": true, "template_is_physics": true}]`

Every validated relation was independently checked on unseen interventions in a fresh
isolated environment instance with the same public scenario structure and a new
sampling seed; the agent never received hidden equations or labels.  See
`discovery_results.json`, `results.csv` and the investigation traces for concrete rules,
validation rows and rejected competitors.
