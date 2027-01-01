# M4 Knowledge Reuse

- Pairs: 16
- Scratch mean target experiments: 32.9375
- Related concept init mean experiments: 22.7500
  → reduction vs scratch **0.3093** (threshold >= 0.20)
- Related + persistent memory mean experiments: 41.0000
  → reduction vs scratch -0.2448
- Unrelated concept control reduction: -0.0152
- Existing frozen-concept composition reduction: 0.0190
- Previous experimental memory mean reduction vs same-relation scratch:
  0.0523
- Success rates: `{"existing_concept_composition": 0.9375, "previous_experimental_memory": 1.0, "related_concept_init": 1.0, "related_plus_memory": 0.75, "scratch": 0.9375, "unrelated_concept_init": 0.9375}`
- Negative transfer counts: `{"existing_concept_composition": 0, "previous_experimental_memory": 0, "related_concept_init": 0, "related_plus_memory": 4, "unrelated_concept_init": 2}`
- Frozen reference checkpoints intact: **yes**
  (21 files)

Related priors are adapted from public executable specs only; unrelated priors are real
concepts discovered by the same agent in unrelated source scenarios.  All other public
variables are still screened after prior acceptance, so no hidden relation count is
assumed.  Target cost is reported for the transfer step; cumulative source+target cost is
also recorded per pair.  Previous experimental memory is only beneficial when prior
external observations remain compatible; incompatible cases are discarded as negative
transfer and reported.

| Env | Profile | Pair | Source seed | Related target | Scratch | Related | Unrelated | Related+memory | Prev memory |
|---|---|---|---|---|---|---|---|---|---|
| categorical | in_language_atomic | 0 | 33500005 | 33800218 | 31 | 21 | 31 | 21 | 33 |
| categorical | in_language_atomic | 1 | 33503000 | 33803995 | 31 | 21 | 31 | 21 | 33 |
| categorical | in_language_atomic | 2 | 33506002 | 33806367 | 32 | 22 | 32 | 22 | 31 |
| categorical | in_language_atomic | 3 | 33509010 | 33809166 | 33 | 22 | 33 | 22 | 28 |
| categorical | in_language_atomic | 4 | 33512002 | 33812170 | 31 | 23 | 31 | 23 | 32 |
| categorical | in_language_atomic | 5 | 33515005 | 33815166 | 31 | 26 | 31 | 26 | 32 |
| numerical | linear | 6 | 33518006 | 33818540 | 18 | 16 | 22 | 89 | 18 |
| numerical | linear | 7 | 33521008 | 33821416 | 18 | 16 | 18 | 89 | 18 |
| categorical | in_language_atomic | 0 | 44500005 | 44800062 | 33 | 20 | 33 | 20 | 31 |
| categorical | in_language_atomic | 1 | 44503011 | 44803994 | 33 | 21 | 33 | 21 | 67 |
| categorical | in_language_atomic | 2 | 44506018 | 44806626 | 29 | 22 | 29 | 22 | 30 |
| categorical | in_language_atomic | 3 | 44509010 | 44809029 | 33 | 24 | 33 | 24 | 67 |
| categorical | in_language_atomic | 4 | 44512000 | 44812045 | 69 | 21 | 69 | 21 | 30 |
| categorical | in_language_atomic | 5 | 44515013 | 44815372 | 69 | 57 | 69 | 57 | 30 |
| numerical | linear | 6 | 44518005 | 44818892 | 18 | 16 | 22 | 89 | 18 |
| numerical | linear | 7 | 44521003 | 44821063 | 18 | 16 | 18 | 89 | 18 |
