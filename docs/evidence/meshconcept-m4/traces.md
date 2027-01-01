# M4 Complete Investigation Traces

8 complete traces were exported (successful and unsuccessful).
Each trace object contains all required fields:
`["initial_observation", "existing_prediction", "prediction_failure", "competing_hypotheses", "selected_experiment", "observed_result", "evidence_update", "rejected_explanations", "final_discovered_relationship", "independent_validation"]`.

| Trace | Environment | Profile | Seed | Status | Success |
|---|---|---|---|---|---|
| trace_1 | categorical | in_language_switch | 33018003 | VALIDATED | yes |
| trace_2 | categorical | in_language_conjunction | 33016002 | VALIDATED | yes |
| trace_3 | numerical | linear | 33020001 | VALIDATED | yes |
| trace_4 | physics | physics | 33124000 | VALIDATED | yes |
| trace_5 | categorical | outside_language | 33026000 | OUTSIDE_HYPOTHESIS_LANGUAGE | yes |
| trace_6 | categorical | unidentifiable | 33030004 | UNIDENTIFIABLE_STOCHASTIC | yes |
| trace_7 | categorical | changing | 33300022 | CHANGING_CONDITIONS | yes |
| trace_8 | categorical | no_relation | 33364009 | NO_RELATIONSHIP | yes |

Individual full trace JSON files are in `traces/trace_*.json`; the combined artifact is
`investigation_traces.json` (also copied).  Each trace records initial observations,
existing prediction, prediction failure, competing executable hypotheses, selected
experiment, observed external result, evidence update, rejected explanations, final
discovered relationship and independent validation.
