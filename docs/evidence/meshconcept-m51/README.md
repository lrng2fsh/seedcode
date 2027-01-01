# M5.1 independent reviewer package

The original M5 PROCEED decision remains at `docs/evidence/meshconcept-m5/final_decision.md`. This package records an independent **REVISE** assessment without changing that historical file.

## Reference commits and tree

- Formal historical source: `fd2192e7435cf63e41204739d1d65b51c78becd7`.
- Audit starting HEAD: `0387616cccab87b37306527ca689c65cbca1f3fe` on `research/meshconcept`; starting tree was clean.
- Audited correction and evidence commit: `8a1e0bde78f81f4c8e34c964c25d68655b411887`.
- V1 implementation freeze commit: `e1899462137e75296b4566e4ac7b2ecf456ae83c`; freeze manifest SHA-256 `ed99359f...`; confirmation seed manifest SHA-256 `434795fa...`; v1 result 14/15 (M51-I).
- M51-I fix commit and v2 freeze: `4e51160b075433f92a1fadaf5ff7a0ce2048d20f`; freeze manifest v2 SHA-256 `6f7abb3e8748457424a1c6d97514ad86bc13fa0ada413544bb691051473d0030`; confirmation seed manifest v2 SHA-256 `d2d84387390c067923f8dcd0a4f9547191a7dc462e0126a7794fe4835f6c52b7`; v2 result 15/15, 0 false promotions.
- Audit branch: `research/meshconcept-m51-audit`.
- `historical_inventory.json` lists file hashes for M2.3, M3, M4 and M5 evidence, protocol hashes and available M5 checkpoint hashes. `audit_environment.json` lists the actual CUDA Python environment and dependency versions.

## Reproduce

From the repository root using `.venv/Scripts/python.exe`:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/meshconcept/test_m51_audit.py
& .\.venv\Scripts\python.exe -m seedcode.meshconcept.m51.gate_mutation
& .\.venv\Scripts\python.exe -m seedcode.api.cli mesh research-m51 --device cpu --smoke --output outputs/meshconcept/m51_smoke
& .\.venv\Scripts\python.exe -m seedcode.meshconcept.m51.confirmation --generate --freeze docs/evidence/meshconcept-m51/freeze_manifest.json --manifest <new_seed_manifest.json> --paired-seeds 5
& .\.venv\Scripts\python.exe -m seedcode.meshconcept.m51.confirmation --freeze docs/evidence/meshconcept-m51/freeze_manifest.json --manifest docs/evidence/meshconcept-m51/confirmation_seed_manifest.json --output-dir <dir> --max-experiments 120
```

Do not reuse `confirmation_seed_manifest.json` seeds after changing implementation; the frozen confirmation is historical evidence.

`defects_before.json` is the captured output of the defect reproduction script **before** source correction. Rerunning that script on corrected source is not the same experiment. `historical_smoke/` contains raw original-commit CPU smoke results. `corrected_smoke/` contains raw corrected M5 CPU smoke results. `before_after_gates.json` compares their gate statuses. Both smoke runs are explicitly non-formal.

`original_claim_inventory.json` maps the historical Gate A–J claims to the current audit disposition. `audit_ledger.json` provides source references, reproduction procedures, correction status and unresolved uncertainty for each finding.

`planning_dev/` contains one corrected development smoke with a committed environmental intervention and observed external terminal goal. It is not part of the frozen historical confirmation and is not evidence of general planning reliability.

`promotion_dev.json` contains a single-case development probe with post-promotion external observations, a deliberately false control and a real-observation rollback. It does not estimate a general false-promotion rate.

`transfer_development.json` contains five paired development seeds for scratch, related, unrelated and frozen-feature initialization. Its one synthetic family is insufficient for a transfer-learning benefit claim.

`resource_audit_historical.json` shows why the preserved M5 smoke baseline matrix cannot support a measured cost-advantage claim under the complete M5.1 resource contract.

`statistical_audit.json` recomputes the historical M5 all-success binary intervals with Wilson and exact Clopper-Pearson methods; `confirmation_statistical_analysis.json` adds a cluster-aware bootstrap over the five paired-seed confirmation clusters.

`leakage_audit.json` records permitted-field, public-command and misleading-metadata canaries; all canaries pass but same-identity filesystem reads of hidden source remain possible, so OS permission isolation is unproven.

`adversarial_dev/adversarial_benchmarks.json` contains one-seed development coverage of the fresh adversarial families. `historical_foundation_audit.json` contains targeted M2.3/M3/M4 source checks and recorded test runs (10/10, 10/10, 17/17), classified QUALIFIED rather than fully reproduced.

`freeze_manifest.json` freezes the implementation and benchmark generator hashes at commit `e1899462137e75296b4566e4ac7b2ecf456ae83c`. `confirmation_seed_manifest.json` contains 15 fresh seeds generated after the freeze by a separate evaluator process (5 paired seeds x 3 families). `confirmation_results.json` is the v1 frozen run: 14/15 expected behaviors satisfied, 0 false promotions, one unidentifiable scenario produced `NO_PROMOTION` instead of `ABSTAINED` (defect M51-I). It is preserved unchanged.

`freeze_manifest_v2.json`, `confirmation_seed_manifest_v2.json`, `confirmation_results_v2.json` and `confirmation_statistical_analysis_v2.json` record the M51-I fix freeze at commit `4e51160...` and fresh untouched confirmation seeds: 15/15 expected behaviors satisfied, 0 false promotions, unidentifiable 5/5 `ABSTAINED`. V1 seeds were not reused.

The independent gate calculation source is `seedcode/meshconcept/m51/independent_evaluator.py`; it takes an M5.1 raw-evidence contract and never imports M5's reporter. `gate_mutation.json` contains synthetic test mutations. These tests check fail-closed behavior only; they do not establish the truth of a scientific claim.

## Limitations

OS-level hidden-truth permission isolation, an eleven-baseline measured resource study, multi-family formal planning/promotion confirmation, historical-suite confirmation and full retrospective M2.3/M3/M4 reproduction remain absent. The v2 confirmation resolved M51-I on fresh seeds, but broader unidentifiable-family coverage and all other unresolved findings remain. No claim of M6 readiness follows from this package.
