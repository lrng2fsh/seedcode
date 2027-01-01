# M5.1 progress

## Completed

- Recorded clean starting tree, HEAD and historical commit; hashed M2.3, M3, M4 and M5 evidence artifacts, protocols and available M5 checkpoint files in `historical_inventory.json`.
- Reproduced defects A–D before code changes. The weight-copy reproduction showed the returned target checkpoint equal to the source after three recorded target steps.
- Reproduced an original M5 CPU smoke from a detached worktree at `fd2192e`; raw outputs are in `docs/evidence/meshconcept-m51/historical_smoke`.
- Ran a corrected M5 CPU smoke. Gates B, F, I and J changed from pass to fail because required independent evidence is missing; see `before_after_gates.json`. Both smoke runs use reduced protocol counts.
- Traced neural transfer call sites: neither M5 acquisition call passes `related_concept`; preserved evidence has no `related_init_from` marker. The confirmed post-training overwrite is not shown to have run in historical M5 research.
- Ran a five-seed, matched-step development comparison of scratch, related, unrelated and frozen-feature initialization on one synthetic cubic family. Related initialization had worse mean extrapolation RMSE than scratch (1.654 vs 1.434); no transfer benefit is claimed.
- Corrected transfer order and strict compatibility; introduced pre-event prediction commitments; disabled unsupported external planning and cost pass claims.
- Added CPU regressions and a synthetic independent gate mutation harness. Twenty of twenty tested violations or missing-evidence mutations were rejected. This is test coverage of the harness, not benchmark validity.
- Replaced binary all-success normal intervals with Wilson intervals; dependent-scenario inference remains outstanding.
- Added an explicit environmental intervention plan with commitment and outcome-only verification. A development smoke executed one plan externally; negative controls and the raw M5 planning subcheck reject mismatches. Gate J remains unresolved because independent evidence provenance is not yet audited.
- Added a strict eleven-baseline resource-matrix validator. It rejects missing units, unmatched information access and absent cold/warm records; no complete measured matrix has yet been produced.
- Applied the validator to the preserved M5 CPU smoke baseline matrix: it rejected the matrix with 26 missing-coverage or missing-measurement findings (`resource_audit_historical.json`). This is a structural audit of smoke evidence, not a formal cost comparison.
- Added a post-promotion development probe: one promoted concept was correct on four unique fresh external inputs, an intentionally false control failed, and a defective concept was quarantined after an actual contradictory observation. Gate F remains unresolved because this does not meet the new coverage requirement.
- Located the repository CUDA environment: `.venv/Scripts/python.exe`, PyTorch 2.7.1+cu118, GTX 1060 6 GB. The system Python uses CPU-only PyTorch.
- Added corrected statistical analysis (Wilson, exact Clopper-Pearson, paired and cluster-aware bootstrap) and recomputed the historical M5 all-success intervals; see `statistical_audit.json` and `confirmation_statistical_analysis.json`.
- Added permitted-field, public-command and misleading-metadata leakage canaries; all canaries pass, but same-identity filesystem reads of hidden source remain possible (`permission_isolation_proven=false`).
- Added fresh adversarial benchmark families (unfamiliar names, permuted roles, irrelevant columns, decoy confounders, misleading metadata, hidden intermediate fields, changing/unidentifiable/no-relation/outside-language/multiple/composition scenarios) and ran one-seed development coverage; see `adversarial_dev/adversarial_benchmarks.json`.
- Extended targeted historical foundation checks for M2.3, M3 and M4 and recorded passing targeted test runs (M2.3 10/10, M3 10/10, M4 17/17). These are source checks and test runs, not formal reproduction.
- Froze implementation commit `e1899462137e75296b4566e4ac7b2ecf456ae83c` in `freeze_manifest.json`, generated 15 fresh confirmation seeds in a separate evaluator process after freeze (`confirmation_seed_manifest.json`), and ran formal adversarial confirmation (5 paired seeds x 3 families): 14/15 expected behaviors satisfied, 0 false promotions, 1 unidentifiable seed produced NO_PROMOTION instead of ABSTAINED. This records defect M51-I; confirmation seeds were not reused for tuning.
- Fixed M51-I in development commit `4e51160b075433f92a1fadaf5ff7a0ce2048d20f`: added a public repeated-identical-intervention nondeterminism check before accepting categorical hypotheses, plus a regression test. Re-froze at `freeze_manifest_v2.json` (SHA-256 `6f7abb3e...`), generated new untouched seeds in `confirmation_seed_manifest_v2.json` (SHA-256 `d2d84387...`), and ran v2 confirmation: 15/15 expected behaviors satisfied, 0 false promotions, unidentifiable 5/5 ABSTAINED. V1 evidence is preserved separately.

## Outstanding

- OS-level hidden-ground-truth permission isolation and a genuine separate evaluator identity.
- Independent false-concept promotion evaluation across enough concepts and environment families; multi-family formal confirmation of external planning and real-observation rollback.
- Eleven fair architectural baselines and a complete measured cold/warm resource matrix; current strict validator rejects the historical smoke matrix.
- Independent end-to-end reproduction of M2.3, M3 and M4 formal results beyond source checks and test runs.

These are substantive scientific gaps. Historical PASS flags do not fill them, and M6 is not justified.
