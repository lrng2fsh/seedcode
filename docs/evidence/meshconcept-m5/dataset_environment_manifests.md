# Dataset and Environment Manifests

## Dataset manifest (`dataset_manifest.json`)

- Protocol `meshconcept-m5-v1`, SHA-256 `2fb27b69856b1a813b9281875854e2107c44fc9ddab20fd72c247f576f348802`.
- Development seed base `60_000_000`; audit `70_000_000`; confirmation bases
  `[120_000_000, 130_000_000]`; paired model seeds `[42,43,44,45,46]`.
- Complete deterministic suites for all stages and splits are embedded with suite seeds
  and evaluator-side hidden spec fingerprints (hashes only, not hidden specs); splits
  verified pairwise disjoint and development/audit/confirmation disjoint.
- M5 formal confirmation: 64 Stage B cases (32 per family), 16 Stage C scenarios,
  20 Stage D compositional scenarios + 2 out-of-language controls, Stage E 2 pairs per
  family (categorical + numerical, 5 modes × 3 contexts), Stage F duplicate+rollback per
  family, Stage G 6 new concepts/family (categorical & numerical incl. hybrid noisy),
  Stage H 25 combined lifelong opportunities, Stage J composition per family, Stage A
  reference/integrity/integration.
- Scenario families: M4 isolated worlds (categorical 8-variable mod-4; numerical 6-input
  continuous; physics friction) plus M5 hidden compositional world with 6 categorical
  variables domain {0,1,2,3}, 3 hidden inputs, 10 nested typed expressions.
- Benchmark environment specs and public observation schema documented in
  `docs/meshconcept/m5_spec.md` / `m5_protocol.md`; no hidden spec passed to agents.

## Environment manifest (`environment.json`)

- Device cuda, NVIDIA GeForce GTX 1060, CPU count 8, Python 3.12.0, NumPy 2.5.5,
  psutil 7.2.2, Windows 10, branch `research/meshconcept`, commit
  `fd2192e7435cf63e41204739d1d65b51c78becd7`, `git_dirty=false`,
  finished `2027-01-01T14:44:13+00:00`.
- Resource totals and per-stage accounting included.
- Public environment isolation verified by `isolation_audit.json` and `audit_results.json`:
  separate worker processes for M4 worlds and M5 compositional world, whitelist client,
  hidden-command rejection, generic invalid request errors, no hidden keys in describe/
  reset/public state, no hidden spec attributes, static agent import audit passed,
  internal observations rejected as external evidence.
