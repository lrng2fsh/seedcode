# M4 Internal Simulation vs External Evidence

## Separation contract

- `Observation` returned by the isolated environment always has `source="external"`.
- `InternalSimulator(hypothesis).simulate(action)` returns `SimulatedPrediction` with
  `source="internal"` and metadata `not_evidence=True`.
- `EvidenceStore`:
  - accepts only `Observation(source="external")`;
  - rejects `source="internal"` in `add_observation`;
  - rejects `source="external"` in `add_internal_prediction`;
  - stores internal predictions in a separate list and reports
    `internal_predictions_separate`.
- Independent validation (`validation.py`) always spawns/uses external environment
  observations on unseen interventions in a fresh environment instance.  Internal
  simulated outcomes are never used to pass validation.
- In the investigation trace, internal simulation predictions are recorded only as
  explanatory predictions and counted separately from external validation evidence.

## Audit checks (`internal_simulation.json`)

`run_stage_e` aggregates all confirmation results and runs
`audit.internal_external_separation_audit()`:

- internal prediction rejected as evidence;
- internal prediction marked `source="internal"`;
- external observation count excludes internal predictions;
- simulated prediction rejects an `"external"` label;
- validation evidence only contains external observations;
- every recorded validation used an independent environment instance;
- no provenance violations across all result evidence summaries;
- external observations and internal simulations both recorded separately.

The artifact stores total external observations, total internal predictions kept in a
separate store, validation report count, provenance violations (must be empty), and the
full audit checks.  Passing this audit is a prerequisite for credible Stage F false
validation claims.


## Confirmation results

- All separation checks passed: **yes**
- External observations total: 21416
- Internal predictions stored separately: 969
- Validation reports checked: 331
- Provenance violations: 0
- Checks: `{"external_observation_count_excludes_internal": true, "external_observations_recorded": true, "internal_prediction_marked_internal": true, "internal_prediction_rejected_as_evidence": true, "internal_predictions_never_used_as_validation_evidence": true, "internal_simulations_recorded_separately": true, "no_provenance_violations_across_results": true, "simulated_prediction_rejects_external_source_label": true, "validation_evidence_only_external": true, "validation_uses_independent_environment_instances": true}`
