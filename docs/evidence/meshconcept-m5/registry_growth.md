# Registry Growth, Duplicate Prevention and Lazy Loading

## Formal lifelong registry growth

| Step | Registry concepts | Active concepts | Acquisition success so far | Replay cumulative steps |
|---:|---:|---:|---:|---:|
| 5 | 5 | 5 | 1.0 | 900 |
| 10 | 10 | 10 | 1.0 | 3,300 |
| 15 | 15 | 15 | 1.0 | 7,200 |
| 20 | 20 | 20 | 1.0 | 12,600 |
| 25 | 25 | 25 | 1.0 | 19,500 |

- Final Stage H registry: 25 total/25 active, all symbolic, storage ~27,975 bytes,
  0 duplicate creations, 25 promotion snapshots, 25 registration events.
- Duplicate prevention: behavior-probe equivalence checks reject equivalent creations;
  Stage F duplicate-pair unnecessary creation rate 0.0; Stage H duplicate count 0.
- Retrieval/duplicate prevention for already-known relations exercised by Stage F and
  acquisition existing-capability check; no duplicate concepts in formal registries.
- Lazy loading: registry persists metadata and concept artifacts separately; only
  metadata loaded on reopen, artifacts loaded on demand; verified in M5 tests and
  registry snapshots; frozen artifact SHA-256 hashes verified unchanged across stages.
- Failed promotion/quarantine records preserved with history/evidence (Stage F).

Artifacts: `registry_growth.json`, `lifelong_results.json`, `promotion_rollback.json`.
