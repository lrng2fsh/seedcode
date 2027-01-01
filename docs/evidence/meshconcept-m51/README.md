# M5.1 independent reviewer package

The original M5 PROCEED decision remains at `docs/evidence/meshconcept-m5/final_decision.md`. This package records an independent **REVISE** assessment without changing that historical file.

## Reference commits and tree

- Formal historical source: `fd2192e7435cf63e41204739d1d65b51c78becd7`.
- Audit starting HEAD: `0387616cccab87b37306527ca689c65cbca1f3fe` on `research/meshconcept`; starting tree was clean.
- Audited correction and evidence commit: `8a1e0bde78f81f4c8e34c964c25d68655b411887`.
- Audit branch: `research/meshconcept-m51-audit`.
- `historical_inventory.json` lists file hashes for M2.3, M3, M4 and M5 evidence, protocol hashes and available M5 checkpoint hashes. `audit_environment.json` lists the actual CUDA Python environment and dependency versions.

## Reproduce

From the repository root using `.venv/Scripts/python.exe`:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/meshconcept/test_m51_audit.py
& .\.venv\Scripts\python.exe -m seedcode.meshconcept.m51.gate_mutation
& .\.venv\Scripts\python.exe -m seedcode.api.cli mesh research-m51 --device cpu --smoke --output outputs/meshconcept/m51_smoke
```

`defects_before.json` is the captured output of the defect reproduction script **before** source correction. Rerunning that script on corrected source is not the same experiment. `historical_smoke/` contains raw original-commit CPU smoke results. `corrected_smoke/` contains raw corrected M5 CPU smoke results. `before_after_gates.json` compares their gate statuses. Both smoke runs are explicitly non-formal.

`original_claim_inventory.json` maps the historical Gate A–J claims to the current audit disposition. `audit_ledger.json` provides source references, reproduction procedures, correction status and unresolved uncertainty for each finding.

`planning_dev/` contains one corrected development smoke with a committed environmental intervention and observed external terminal goal. It is not part of the frozen historical confirmation and is not evidence of general planning reliability.

`promotion_dev.json` contains a single-case development probe with post-promotion external observations, a deliberately false control and a real-observation rollback. It does not estimate a general false-promotion rate.

`transfer_development.json` contains five paired development seeds for scratch, related, unrelated and frozen-feature initialization. Its one synthetic family is insufficient for a transfer-learning benefit claim.

`resource_audit_historical.json` shows why the preserved M5 smoke baseline matrix cannot support a measured cost-advantage claim under the complete M5.1 resource contract.

The independent gate calculation source is `seedcode/meshconcept/m51/independent_evaluator.py`; it takes an M5.1 raw-evidence contract and never imports M5's reporter. `gate_mutation.json` contains synthetic test mutations. These tests check fail-closed behavior only; they do not establish the truth of a scientific claim.

## Limitations

No corrected implementation freeze, independent confirmation seed manifest, hidden-truth permission boundary, eleven-baseline study or full retrospective M2.3/M3/M4 reproduction is present. The source audit ledger and `docs/meshconcept/m51_independent_audit.md` identify unresolved findings. No claim of M6 readiness follows from this package.
