# M4 Experiment Selection and Efficiency

## Policies

`experiment_designer.py` implements eight policies over public action candidates and
executable competing hypotheses:

1. **random** — uniform random available action.
2. **coverage** — maximize minimum feature distance to previous actions.
3. **max_disagreement** — maximize weighted pairwise disagreement between hypothesis
   predictions.
4. **expected_information_gain** — exact mutual information `I(H;Y)` over the posterior
   (discrete); variance-based proxy for continuous predictions.
5. **uncertainty** — entropy of predicted outcomes (discrete) / weighted predictive
   standard deviation (continuous).
6. **novelty** — mean feature distance plus unseen-action bonus.
7. **counterfactual** — disagreement with the currently top-weighted hypothesis (or
   distance from ensemble mean for continuous).
8. **adaptive** — composite of EIG, disagreement, uncertainty, coverage/novelty with an
   explicit redundancy penalty for previously used actions.

Posterior weights use a complexity prior `exp(-lambda * complexity)`. All policies
record experiment count, success, redundant-action count, predictions evaluated (compute
proxy), wall time, final posterior entropy and solved-fraction efficiency curves.

## Two complementary evaluations

1. **Controlled hypothesis-discrimination benchmark** (`run_experiment_selection_comparison`)
   — random in-language candidate sets and an action pool; policies select experiments
   until surviving hypotheses are behaviorally unique on a full pairwise evaluation pool.
   It isolates selection quality and reports compute/redundancy/curves for all eight
   policies.  This is used to compare adaptive against strong info-gain, disagreement and
   uncertainty baselines (ensuring any advantage is not merely versus random).
2. **Full-discovery adaptive-vs-random contrast** — paired categorical scenarios
   (atomic/conjunction/switch) run end-to-end through the same investigator with only the
   experiment-selection policy changed.  Total experiments include main + independent
   validation queries and both policies must achieve equivalent discovery success.  Gate
   D's ≥25% reduction threshold uses this full-discovery contrast; the synthetic
   selection comparison reduction is also reported.

## Artifacts

- `experiment_selection.json`: policy comparison, efficiency curves, full-discovery
  contrast records.
- `efficiency_curves.json`, `learning_curves.json`, `plots/selection_efficiency_curves.svg`,
  `plots/experiment_selection_efficiency.svg`, `plots/discovery_success_by_profile.svg`.
- `failed_experiments.json` retains non-optimal policy configurations.
