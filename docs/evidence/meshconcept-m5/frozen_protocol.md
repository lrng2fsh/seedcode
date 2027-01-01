# Frozen M5 Protocol

- File: `configs/meshconcept/m5_protocol_v1.json`
- Protocol ID: `meshconcept-m5-v1`; schema `meshconcept-m5-protocol-v1`
- **SHA-256:** `2fb27b69856b1a813b9281875854e2107c44fc9ddab20fd72c247f576f348802`
- Frozen before audit/confirmation and before formal run; formal run environment recorded
  clean git commit `fd2192e7435cf63e41204739d1d65b51c78becd7`, `git_dirty=false`.
- Exact content copied as `protocol.json`, including thresholds, stage counts,
  environment config, definitions, resource budget, deterministic suites and
  evaluator-side scenario spec fingerprints.
- Seeds: dev `60_000_000`, audit `70_000_000`, confirmation `(120_000_000, 130_000_000)`,
  M4 fresh replication `55_000_000`, smoke dedicated low family
  `(1_000_000, 3_000_000, 4_000_000, 5_000_000)`. Paired seeds `(42,43,44,45,46)`.
- Splits verified pairwise disjoint; content hash and recomputed fingerprints tamper
  checked; tests confirm tampered thresholds rejected.
- Validation config: queries 16, budget 20; factory neural_steps 50, hybrid_steps 24,
  hidden_dim 16, max_model_params 100,000, max_candidates 5; context thresholds 0.72 /
  0.93; compositional search max cost 30,000 / 8 s; max hours 8.
- Historical M3/M4 protocol hashes preserved (`b9253035...fed05`,
  `cc27f1e2...92bf98`).
- No protocol content changed after formal confirmation. Any reporting-only fix would
  be disclosed with commit hash and would not alter historical evidence.
