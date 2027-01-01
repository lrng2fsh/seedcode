# Complete Acquisition Traces (12)

Formal run `acquisition_traces.json` contains **12 complete acquisition traces** covering
success, abstention, rejected/no-promotion and rollback. Individual sanitized JSON files
are in `traces/`; private `_` keys are excluded from all archived traces. Each trace
includes the required lifecycle fields: `initial_knowledge`, `initial_observation`,
`failed_prediction`, `knowledge_gap_assessment`, `competing_hypotheses`,
`selected_experiments`, `external_evidence`, `discovered_relationship`,
`candidate_representations`, `representation_selection`, `training_history`,
`independent_validation`, `promotion_decision`, `registry_update`, `routing_result`,
`subsequent_task`, `downstream_reuse_result`, `historical_capability_verification`.

| Trace | Source stage | Environment / profile | Seed | Status | Selected representation | Promotion | Downstream reuse |
|---|---|---|---:|---|---|---|---|
| trace_1 | stage_b | categorical / composition | 120001000 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |
| trace_2 | stage_b | categorical / in_language_atomic | 120002011 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |
| trace_3 | stage_b | categorical / in_language_atomic | 120002025 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |
| trace_4 | stage_b | categorical / in_language_conjunction | 120003006 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |
| trace_25 | stage_b | categorical / changing | 120015000 | ABSTAINED | — | — | — |
| trace_26 | stage_b | categorical / no_relation | 120016014 | ABSTAINED | — | — | — |
| trace_27 | stage_b | categorical / outside_language | 120017013 | ABSTAINED | — | — | — |
| trace_71 | stage_c | numerical / outside_language | 120029004 | NO_PROMOTION | HYBRID | REJECTED | — |
| trace_72 | stage_c | numerical / outside_language | 120029014 | NO_PROMOTION | HYBRID | REJECTED | — |
| trace_101 | stage_f_rollback | categorical / rollback | 120048000 | ROLLED_BACK_QUARANTINED | SYMBOLIC | ACTIVE then quarantined | REUSED |
| trace_5 | stage_b | categorical / in_language_conjunction | 120003017 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |
| trace_6 | stage_b | categorical / in_language_switch | 120004009 | ACQUIRED | SYMBOLIC | ACTIVE | REUSED |

## Outcome diversity

- **ACQUIRED (6):** categorical composition, atomic (2), conjunction (2), switch —
  symbolic concepts promoted to ACTIVE, independent validation passed, downstream reuse
  REUSED, existing artifacts unchanged.
- **ABSTAINED (3):** categorical changing-conditions, no-relation, outside-language
  negative controls — 0 concepts created, no false promotion.
- **NO_PROMOTION / REJECTED (2):** numerical outside-language representation-comparison
  scenarios — hybrid selected by Factory but rejected at independent validation/promotion
  due to insufficient held-out performance; no false promotion.
- **ROLLED_BACK_QUARANTINED (1):** categorical rollback case — promoted symbolic concept
  quarantined after contradicting evidence, evidence/history preserved, pre-promotion
  snapshot restored, unrelated active concept unchanged, controlled revision supported.

Raw trace files (12): `traces/trace_1.json`, `traces/trace_2.json`,
`traces/trace_3.json`, `traces/trace_4.json`, `traces/trace_5.json`,
`traces/trace_6.json`, `traces/trace_25.json`, `traces/trace_26.json`,
`traces/trace_27.json`, `traces/trace_71.json`, `traces/trace_72.json`,
`traces/trace_101.json`. Full trace records in `acquisition_traces.json`.
