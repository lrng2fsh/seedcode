# M4 False Discovery and False Validation

- False-validation rate over pooled confirmation/abstain/permutation cases:
  **0.0000** (0/174); threshold <= 0.05.
- Abstention correctness on outside/unidentifiable/changing episodes:
  1.0000.
- Independent verification wrong-hypothesis rejection:
  `{"independent_verification_required": true, "true_hypotheses_pass": true, "wrong_hypotheses_rejected": true}`
- Stage B false discovery on solvable known cases: 0.0000
- Memory lifecycle checks: `{"all_lifecycle_states_supported": true, "external_observations_only_in_prior_memory": true, "rejected_retained": true, "reload_persistent_memory": true, "stale_overridden_by_new_evidence": true}`
- Resume benchmark checks: `{"checkpoint_created_and_persisted": true, "no_duplicate_evidence_ids_after_resume": true, "partial_investigation_stopped_before_completion": true, "resumed_investigation_completed": true, "resumed_result_matches_uninterrupted": true}`
- Rejected hypotheses retained: yes
- Stale validated memory overridden by new evidence: yes

Outside-language deterministic structure ends in `OUTSIDE_HYPOTHESIS_LANGUAGE` /
`SEARCH_EXHAUSTED`; latent stochastic targets end in `UNIDENTIFIABLE`; nonstationary
targets are flagged `CHANGING_CONDITIONS`; incorrect hypotheses are rejected by fresh
instance validation.  See `false_discovery.json` and `validation_memory.json`.
