# Safe Promotion, Quarantine and Rollback Evidence

## Automatic promotion checks

Every promoted concept passes all checks: independent external evidence, fresh
environment instance, held-out predictive performance, relevant intervention
generalization, valid input/output schema, known applicability conditions, acceptable
uncertainty, resource compliance (parameter cap 100,000), no material existing regression
(<=0.02), no duplicate, existing capability not already sufficient. Pre-promotion registry
snapshot is created before registration; artifacts hashed.

## Formal Stage F and cross-stage promotion audit

- **False promotions:** 0 / 100 acquisition universe (rate **0.0**, threshold <=0.05).
  Any promoted concept failing independent validation would count as false promotion.
- **Unnecessary creation:** 0 / 2 duplicate-pair cases (rate **0.0**, threshold <=0.05).
  Acquiring the same relation a second time in the same registry reuses existing
  capability/detects duplicate and creates no new concept (second status ABSTAINED,
  registry growth 0).
- **Unidentifiable abstention:** all categorical/numerical unidentifiable controls
  `ABSTAINED` with 0 concepts created; Gate F true.
- **Quarantine/rollback:** both confirmation families passed all checks:
  - concept marked `QUARANTINED`;
  - validation evidence and history preserved (8 history entries each);
  - pre-promotion snapshot restored;
  - unrelated active concepts and their artifact hashes unchanged;
  - quarantine investigation records contradiction evidence;
  - controlled revision/revalidation supported via new version id.
- No frozen historical checkpoint or artifact was modified; existing artifact hashes
  verified in every trace.

Artifacts: `promotion_rollback.json`, `raw_stages/confirmation_*_stage_f.json`,
`confirmation_results.json` Gate F.
