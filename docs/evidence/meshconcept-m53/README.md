# MeshConcept M5.3 evidence package

This directory contains the frozen v3 manifests, untouched post-freeze confirmation seed
manifest, archived raw/gate evidence, preserved v1/v2 reporting-defect runs, and reviewer
package for M5.3.

## Final result

- Formal v3 freeze: `freeze_manifest.json` (SHA-256 `2c31aa40…`, commit `aa93dd0`).
- Fresh confirmation seeds: `confirmation_seed_manifest.json` (SHA-256 `74b59e93…`),
  seeds `963996133, 884916416, 1087055637, 952935690, 720053892`.
- Final confirmation gates: **A, B, C, D, F, I, K PASS; E, G, H, J FAIL**; final
  decision **PIVOT**. Development gates: A/B/C/D/F/G/I/J/K PASS, E/H FAIL; development
  decision PIVOT. Standalone reviewer scorer agrees exactly on all gates and decision for
  both splits; zero record issues.
- Preserved v1 run (`failed_runs/formal_v1_reporting_defect/`): top-level summary/report
  mixed development gate table with confirmation decision and retained development
  decision-rule label; fixed in `fbd6919`.
- Preserved v2 run (`failed_runs/formal_v2_reporting_label/`): confirmation report
  mislabelled its own gate scope/source because `decision_source` was omitted; fixed in
  `aa93dd0`.

## Frozen and historical manifests

- `freeze_manifest.json`, `confirmation_seed_manifest.json`: final formal v3 freeze and
  untouched confirmation seeds.
- `freeze_manifest_v1.json`, `confirmation_seed_manifest_v1.json`: preserved v1 freeze and
  seeds.
- `freeze_manifest_v2.json`, `confirmation_seed_manifest_v2.json`: preserved v2 freeze and
  seeds.
- `protocol_frozen.json`: copy of `configs/meshconcept/m53_protocol_v1.json`.
- `failed_runs/formal_v1_reporting_defect/`,
  `failed_runs/formal_v2_reporting_label/`: selected summaries/reports from preserved runs;
  full output trees remain under `outputs/meshconcept/m53_formal_v1_reporting_defect/` and
  `outputs/meshconcept/m53_formal_v2_reporting_label/`.

## Archived formal evidence

- `formal_summary.json`, `formal_final_decision.json`, `formal_report.md`,
  `independent_gate_results.json`, `reviewer_score_development.json`
- `confirmation_results.json`, `confirmation_report.md`, `reviewer_score_confirmation.json`
- `raw_evidence_dev.json.gz`, `confirmation_raw_evidence.json.gz` (full raw evidence for all
  gates, policies, ablations, continual streams and composition)
- `resource_matrix_dev.json.gz`, `resource_matrix_confirmation.json.gz` (full cold/warm
  baseline matrix), `baseline_architecture_summary.json` (development summary),
  `per_seed_family_statistics.json`
- `baseline_experiments_dev.json.gz`,
  `baseline_experiments_confirmation.json.gz`, `policy_comparison_summary.json`,
  `ablation_summary.json`, `composition_summary.json`, `continual_scaling_summary.json`
- `gap_diagnosis.json`, `neural_training_methods.json`,
  `historical_reproduction.json`, `m52_weakness_reproduction.json`
- `external_all_attempt_records_dev.json`,
  `external_all_attempt_records_confirmation.json`, `external_summary.json`
- `mutation_coverage.json`, `mutation_coverage_matrix.json`
- `isolation.json`, `actual_workload_permission_probe.json`
- `evaluator_defects.json`, `benchmark_leakage_audit.json`
- `failed_or_negative_results.json` (all failing gates, external failures and preserved
  v1/v2 reporting defects)
- `smoke_summary.json` (CPU smoke execution check)
- Full artifact root and uncompressed raw/matrix files remain under
  `outputs/meshconcept/m53/` in the repository working directory.

## Reviewer workflow

1. Verify freeze and manifests: `freeze_manifest.json` and
   `confirmation_seed_manifest.json` hashes and source file hashes.
2. Decompress raw evidence (`raw_evidence_dev.json.gz` or
   `confirmation_raw_evidence.json.gz`) or use the uncompressed files under
   `outputs/meshconcept/m53/`.
3. Recompute gates independently without importing MeshConcept reporting/PASS flags:
   `python docs/evidence/meshconcept-m53/reviewer_package/independent_score.py RAW_JSON protocol_frozen.json ARTIFACT_ROOT`
4. Compare gate statuses/decision with `independent_gate_results.json` or
   `confirmation_results.json` and with `m53_independent_validation.md`.

## Smoke and tests

CPU smoke command:

`seedcode mesh research-m53 --device cpu --smoke --output outputs/meshconcept/m53_smoke`

Smoke uses one seed and reduced budgets, so paired-seed gates fail by design; it is an
execution check, not scientific confirmation. Tests: `tests/meshconcept/test_m53_validation.py`.
