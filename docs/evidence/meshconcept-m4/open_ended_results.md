# M4 Open-Ended Episodes

- Episodes: 68
- Identifiable episode success: **1.0000** on 48 episodes (threshold >= 0.75)
- No-missing-relationship correctness: 1.0000 on 8 episodes
- Abstention/unidentifiable/changing success: 1.0000 on 12 episodes
- All-episode success: 1.0000
- Within budget: **yes**; max total experiments used 120 (budgets {'categorical': 240, 'numerical': 200, 'physics': 200})
- No hidden identity/relevant-variable/experiment-sequence supplied: n/a
- False validations in open-ended suite: see false_discovery.json

| Profile | n | Success rate |
|---|---|---|
| changing | 4 | 1.0000 |
| composition | 4 | 1.0000 |
| conditional_linear | 4 | 1.0000 |
| in_language_atomic | 4 | 1.0000 |
| in_language_conjunction | 4 | 1.0000 |
| in_language_switch | 4 | 1.0000 |
| interaction | 4 | 1.0000 |
| linear | 4 | 1.0000 |
| misleading | 4 | 1.0000 |
| multiple_in_language | 4 | 1.0000 |
| no_relation | 8 | 1.0000 |
| outside_language | 4 | 1.0000 |
| quadratic | 4 | 1.0000 |
| saturation | 4 | 1.0000 |
| threshold_relu | 4 | 1.0000 |
| unidentifiable | 4 | 1.0000 |

Episodes include 0, 1, multiple relationships, composition chains, within-language
templates, outside-language functions, unidentifiable latent mixtures, changing regimes
and misleading passive correlations across categorical and numerical environments.
Full per-episode scores/evidence: `open_ended_results.json`, `results.csv`.
