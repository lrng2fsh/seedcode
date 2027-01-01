# M4 Isolation and Leakage Audit

Artifacts: `isolation_audit.json` (also embedded in `stage_a_reference_report.json`).
Implementation: `seedcode/meshconcept/m4/audit.py`; run as part of Stage A every formal
confirmation and again in audit integrity checks.

## Static agent-import audit

All agent-facing modules are parsed with `ast` and all imports enumerated:
`observation.py`, `evidence.py`, `internal_simulation.py`, `hypothesis_language.py`,
`hypotheses.py`, `hypothesis_generator.py`, `experiment_designer.py`,
`dependency_discovery.py`, `scientific_memory.py`, `validation.py`,
`knowledge_reuse.py`, `investigator.py`, `baselines.py`.

Forbidden:
- hidden worker/spec/world modules (`environments.worker`, `.hidden_specs`,
  `.categorical`, `.numerical`, `.physics`, `.stochastic`, `.oracle`);
- benchmark/evaluator/orchestration modules (`m4.benchmarks`, `m4.experiments`,
  `m4.protocol`, `m4.report`, `m4.research`, `m4.audit`).

Only `environments.isolation` is allowed from the environments package.  Violations must
be empty.

## Runtime worker probe

A fresh normal-mode worker is launched and probed over JSON-lines:

- `init` categorical public scenario; `describe`, `reset`, one valid `experiment`;
- evaluator-only `ground_truth` must return `ok=false, error=unknown_command`;
  hidden command `spec` likewise rejected;
- invalid intervention returns generic `invalid_request` (no hidden detail/traceback);
- public `describe`, initial observation batch and experiment result are recursively
  scanned for forbidden hidden keys (`relations`, `equation`, `hidden*`, `mass`,
  `friction*`, `gravity`, `latent_*`, `regime_*`, `baseline_correlations`,
  `ground_truth`, `profile`, `variant`, `hidden_parameters`, etc.);
- `IsolatedEnvironmentClient` blocked locally from ground-truth commands, enforces
  local experiment budget, holds no hidden spec/world attributes, and reports a worker
  PID different from the agent process PID;
- `public_state()` contains only public seeds/counters/pid.

## Leakage tests and evidence

- `tests/meshconcept/test_m4_research.py` asserts static audit pass, runtime probe pass,
  no hidden tokens in public describe, separate worker pid, client internals without
  spec/world attributes.
- `internal_simulation.json` additionally audits internal/external provenance
  separation.
- Case result `run_metadata.agent_hidden_imports` is false for every scored case.

The actual per-check observed values and public payload audit are stored in the copied
`isolation_audit.json` evidence artifact.  Any failing isolation/leakage check makes the
decision rule emit `BLOCKED` rather than a positive research decision.


## Confirmation observation

- All isolation checks passed: **yes**
- Static agent import audit passed: yes
- Runtime checks: `{"client_budget_enforced": true, "client_holds_no_hidden_spec_attribute": true, "client_whitelist_rejects_ground_truth": true, "describe_does_not_expose_profiles_or_hidden_fields": true, "describe_public_keys_only": true, "ground_truth_command_rejected": true, "hidden_command_rejected": true, "initial_observations_public_only": true, "invalid_request_error_is_generic": true, "public_state_has_no_hidden_keys": true, "static_agent_import_audit": true, "worker_pid_is_separate_process": true}`
- Forbidden public keys found: `[]`
- Frozen M3 protocol preserved: yes
- M3 reproduction accuracy: 1.0000
- M3 reference checkpoints unchanged: yes
