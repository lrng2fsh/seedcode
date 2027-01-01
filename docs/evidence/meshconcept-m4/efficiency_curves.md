# M4 Experiment Efficiency and Selection Policies

## Controlled hypothesis-discrimination comparison

- Tasks: 16; budget: 20 experiments per task.
- Adaptive vs random experiment reduction in this controlled benchmark:
  0.2195.
- Strong deterministic baselines include expected information gain, maximum disagreement,
  uncertainty, counterfactual, coverage and novelty; all policies record compute
  (predictions evaluated) and wall time.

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

## Full-discovery adaptive vs random contrast (Gate D primary metric)

- Paired categorical scenarios (atomic/conjunction/switch): 12
- Adaptive discovery success: 0.9167
- Random discovery success: 0.8333
- Mean experiment reduction on both-success pairs:
  **0.2589**
- Gate D threshold: >= 0.25 fewer experiments at equivalent discovery accuracy.

Efficiency curves and per-case contrast records are in `efficiency_curves.json`,
`experiment_selection.json`, `learning_curves.json` and `plots/selection_efficiency_curves.svg`,
`plots/experiment_selection_efficiency.svg`.
