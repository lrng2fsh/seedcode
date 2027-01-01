# Expandable Preliminary World Model Evidence

## Explicit transition statuses

`ExpandableWorldModel` distinguishes `OBSERVED`, `PREDICTED`, `HYPOTHETICAL`, `VALIDATED`,
`UNCERTAIN`, `UNKNOWN`. Internal simulations are tagged internal and are never admitted
as independent evidence; external observations are required for validation and failure
recognition. Missing/inapplicable concepts or missing inputs yield explicit `UNKNOWN`.

## Formal Stage J (both confirmation families)

Each family:
- **Pre-acquisition transition:** no acquired concept -> `UNKNOWN` (true).
- **Post-acquisition multi-step composition:** two-concept chain predicted internally ->
  matched fresh external observation (`post_acquisition_multi_step_correct=true`).
- **External verification:** both chain steps verified against fresh external
  observations (`composition_predictions_externally_verified=true`), validated_states=2.
- **Counterfactual:** intervention trajectory `HYPOTHETICAL`, matched fresh external
  observation (`counterfactual_correct=true`), hypothetical_states=2.
- **Bounded planning:** internal plan reached goal (`planning_success=true`);
  `verified_externally=false` recorded until external check.
- **Uncertainty/failure handling:** unknown transition explicit (unknown_transitions=1),
  deliberately contradicting external observation recognized as `PREDICTION_FAILURE` /
  `UNCERTAIN` (prediction_failures=1, uncertain_states=1).
- **Internal never independent evidence:** flag true in both families;
  `world_model_summary.internal_predictions_never_evidence=true`.

Both families: predicted_states=6, validated_states=2, hypothetical_states=2,
uncertain_states=1, unknown_transitions=1, prediction_failures=1.

Artifacts: `world_model_integration.json`, `raw_stages/confirmation_*_stage_j.json`,
`confirmation_results.json` Gate J.
