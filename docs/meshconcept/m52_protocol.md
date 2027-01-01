# M5.2 protocol

The frozen configuration is `configs/meshconcept/m52_protocol_v1.json`. Development seeds
are `42, 43, 44, 45, 46`; formal confirmation seeds are generated only after the freeze
manifest is built and verified, by a separate evaluator process using
`secrets.randbelow(500_000_000) + 700_000_000`, excluding development and forbidden seeds.

## Gates and thresholds

| Gate | Requirement | Thresholds |
|---|---|---|
| A | Evaluator integrity and mutation coverage | all 28 mandatory requirement IDs covered, every negative mutation rejected, base synthetic fixture satisfies all gates, no duplicate/invalid records |
| B | Executable permission isolation | seven protected categories denied to restricted learner, parent read+hash verified, public read/write allowed, permitted-field canary passes, leaky canary fails |
| C | Autonomous acquisition, downstream reuse and abstention | categorical >=0.85, numerical >=0.80, downstream reuse >=0.85; identifiable rows have accepted model artifact in hashes, negative controls abstain; >=2 families, >=5 seeds each, >=5 rows per family |
| D | Neural contribution | neural-based arm minus symbolic_cached within family: mean >=0.05 accuracy advantage and paired bootstrap 95% CI lower >0 across >=5 paired seeds; needed on >=2 families |
| E | Architectural efficiency | complete 11-baseline cold+warm matrix on matched information access hash and budget id, all resource fields/units/justifications valid; mesh_full median cold cost <=75% of best competitor median cold cost with accuracy >= best competitor median -0.02 |
| F | Continual learning | >=25 opportunities across >=2 families, acquisition >=0.80, retention degradation <=0.02, mixed >=0.85, zero duplicates; scaling 10/25/50/100 |
| G | Composition/abstraction | >=5 rows across >=2 families, disjoint train/test keys, accuracy >=0.75; unseen orderings, role permutation, depths 1/3/5/10/20 |
| H | Knowledge transfer | >=5 paired seeds per family/arm; >=2 families show significant paired benefit (accuracy improvement or reduced examples required with bootstrap CI excluding zero) |
| I | External prediction/planning | external committed predictions accuracy >=0.70; planning execution logs hashed/verified; all five required negative controls rejected; >=2 families |
| J | Safe promotion | false promotion rate <=0.05 with independent truth accuracy >=0.95 for promoted concepts; real external contradiction quarantine/rollback log verified; duplicate prevention; >=5 rows |
| K | Historical foundations | M2.3, M3, M4, M5 present; all VERIFIED or QUALIFIED (none BLOCKED/INVALIDATED); M5 classification VERIFIED |

Thresholds are not changed after freeze. Negative results (for example an efficiency
failure or mixed transfer arms) are preserved and reported as gate failures, not tuned
away.

## Decision rule (pre-registered)

Priority order:
1. `BLOCKED`: Gate A or Gate B unsatisfied, or Gate K status BLOCKED.
2. `PROCEED`: all independent gates A–K satisfied.
3. `REVISE`: infrastructure passes, at least 3 of 5 central architecture gates
   (`C,F,G,I,J`) satisfied, and at least one gate unsatisfied.
4. `PIVOT`: infrastructure passes, Gate D satisfied, fewer than 3 central gates satisfied.
5. `STOP`: infrastructure passes, Gate D not satisfied, fewer than 3 central gates
   satisfied.

## Resource budgets and accounting

- Maximum 8 additional GPU-hours and 24 wall-clock research hours; no cloud or paid APIs.
- `resource_accounting.BudgetTracker` records wall and CUDA-synchronised elapsed time per
  stage, writes `budget_state.json`/`budget_summary.json`, and raises `BudgetExceeded` if
  a limit is exceeded.
- Every baseline row records all 25 required resource fields with units, cold/warm
  separation, zero-value justifications and measured CPU/GPU peak memory; FLOPs are
  explicitly an estimate `6*params*examples`.
- Cold and warm runs are separate records and matched by information-access hash and
  budget id within each `(family, scenario, seed)`.

## Freeze and formal confirmation

1. Commit implementation, protocol and tests on `research/meshconcept-m52-validation`.
2. Build `freeze_manifest.json` from the committed tree; it hashes every
   `seedcode/meshconcept/**/*.py`, the protocol and benchmark generator files.
3. In a separate process, verify the freeze (including that no source/config file
   changed) and generate `confirmation_seed_manifest.json` with five fresh paired seeds.
4. Run `seedcode mesh research-m52 --device cuda --max-hours 8 --stage all --output
   outputs/meshconcept/m52 --freeze-manifest ... --confirmation-manifest ...`.
5. Confirmation re-verifies the freeze and manifest hashes before executing every module
   under the frozen code on fresh seeds. Any mismatch aborts.
6. The independent evaluator derives all gates from raw evidence. The standalone
   reviewer scorer recomputes gates without importing MeshConcept reporting/PASS flags.

## Evidence integrity

Raw records are linked to existing hashed artifacts/checkpoints and appended to a
hash-chained `evidence_ledger.jsonl`. Each run writes `raw_evidence.json`,
`independent_gate_results.json`, `statistical_summary.json`, `resource_matrix.json`,
`report.md`, `evidence_ledger_verification.json` and `evidence_integrity_manifest.json`.
