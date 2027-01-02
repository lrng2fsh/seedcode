# MeshConcept M5.2 evidence package

This directory contains the frozen v2 manifests, untouched post-freeze confirmation seed
manifest, archived raw/gate evidence, failed v1 run, and reviewer package for M5.2.

## Final result

- Formal v2 freeze: `freeze_manifest_v2.json` (SHA-256 `c95bc9f7…`, commit `bc43e04`).
- Fresh confirmation seeds: `confirmation_seed_manifest_v2.json` (SHA-256 `c2df5985…`),
  seeds `881296191, 941569442, 813713529, 1035605988, 806027438`.
- Both development and confirmation strict evaluator results: Gates A, B, D, F, G, H, I,
  J, K PASS; **Gate C FAIL**; **Gate E FAIL**; final decision **REVISE**.
- Standalone reviewer scorer agrees exactly on every gate and decision for both runs.

## Frozen and historical manifests

- `freeze_manifest_v2.json`, `confirmation_seed_manifest_v2.json`: final formal v2 freeze
  and untouched confirmation seeds.
- `freeze_manifest.json`, `confirmation_seed_manifest.json`: preserved v1 freeze/seeds.
- `protocol_frozen.json`: copy of `configs/meshconcept/m52_protocol_v1.json`.
- `failed_runs/formal_v1/`: preserved v1 failed infrastructure run (mesh_no_memory warm
  reacquisition overwrote cold artifacts -> fail-closed BLOCKED). Full v1 output remains at
  `outputs/meshconcept/m52_formal_v1_failed/`.

## Archived formal evidence

- `formal_summary.json`, `formal_final_decision.json`, `formal_report.md`,
  `independent_gate_results.json`, `reviewer_score_development.json`
- `confirmation_results.json`, `confirmation_report.md`, `reviewer_score_confirmation.json`
- `raw_evidence_dev.json.gz`, `confirmation_raw_evidence.json.gz` (full raw evidence)
- `resource_matrix_dev.json.gz` (full cold/warm matrix), `per_seed_family_statistics.json`
  (resource medians by architecture/family, Gate D/H/C/D intervals, statistical summary)
- `mutation_coverage.json`, `mutation_coverage_matrix.json`
- `isolation.json`, `permission_probe_artifact.json`
- `evaluator_defects.json`, `family_c_verification.json`
- `historical_reproduction.json`
- `failed_or_negative_results.json` (Gate C failures, Gate E cost failure, mixed H/G/I
  results, v1 failure summary)
- `smoke_summary.json` (post-fix CPU smoke run)
- Full artifact root and uncompressed raw/matrix files remain under
  `outputs/meshconcept/m52/` in the repository working directory.

## Reviewer workflow

1. Verify freeze and manifests: `freeze_manifest_v2.json` and
   `confirmation_seed_manifest_v2.json` hashes and source file hashes.
2. Decompress raw evidence (`raw_evidence_dev.json.gz` or
   `confirmation_raw_evidence.json.gz`) or use the uncompressed files under
   `outputs/meshconcept/m52/`.
3. Recompute gates independently without importing MeshConcept reporting/PASS flags:
   `python docs/evidence/meshconcept-m52/reviewer_package/independent_score.py RAW_JSON protocol_frozen.json ARTIFACT_ROOT`
4. Compare gate statuses/decision with `independent_gate_results.json` or
   `confirmation_results.json` and with `m52_independent_validation.md`.

## Smoke and tests

CPU smoke command verified end-to-end:

`seedcode mesh research-m52 --device cpu --smoke --output outputs/meshconcept/m52_smoke`

Smoke records `REVISE` because one seed cannot satisfy paired-seed gates C/D/E/H; it is an
execution check, not scientific confirmation. Tests: `tests/meshconcept/test_m52_validation.py`.
