# M5.3 progress

## Starting state

- Branch created from `research/meshconcept-m52-validation` at starting commit
  `9e0e1a233baefe1e4518fd8b70cbc0441616e4f6`; branch `research/meshconcept-m53-adaptive`.
- Inspected M5.2 report/progress/evidence and M5.2 evaluator, baselines, acquisition,
  composition, external verification and research source. Preserved all M5.2 artifacts
  including failed v1 run.
- CUDA verified: PyTorch 2.7.1+cu118, GTX 1060 available.

## Implemented (pre-freeze development)

- Corrected M5.3 independent evaluator with Gates A–K, accuracy-constrained baseline
  comparison/Pareto frontier, MeshConcept-specific composition, all-attempt external
  planning denominator, actual-learner isolation workload, statistical false-promotion
  bound, neural/retention/quarantine/historical regression checks.
- Mutation harness: base synthetic fixture passes all 11 gates; 63/63 mutations rejected
  covering 44/44 mandatory requirements.
- Actual leaf workflow executed inside restricted Windows token: threshold discovery
  learned to 1.0 held-out accuracy while all seven protected categories denied from within
  real learner process; parent hashes/canaries verified.
- Progressive acquisition controller with budget/cost/gain/applicability checks, complete
  decision traces and all required decisions; general threshold/piecewise discovery;
  identifiability/abstention checks; ten-category gap diagnosis controlled tests (10/10
  diagnosis and action accuracy); concept registry/adaptation/composition/duplicate
  prevention; resource-aware staged neural training; learned-policy and oracle diagnostic
  comparisons; ten matched baselines with corrected comparability limitations; continual
  streams 10/25/50/100 with related/unrelated/context/conflicting/novel tasks; eight real
  ablations; composition with unseen orders/role permutation/depths 1–20; external
  regression with all-attempt denominator and pre-designated controls; historical
  reproduction; M5.2 weakness reproduction; leakage audit; budget/integrity/reporting;
  CLI `research-m53`; smoke pipeline.

## Development verification before freeze

- CPU smoke command completed exit 0 with zero record-integrity issues; single-seed smoke
  fails paired-seed gates by design and is an execution check only.
- Full dry-run of freeze verification + fresh structural-holdout confirmation completed
  exit 0 in smoke mode with zero record-integrity issues (single smoke seed fails
  paired-seed gates by design).
- Fixed development findings before freeze: split-specific neural task lookup, bounded
  confirmation training seeds for legacy NumPy seeding, sequential-stream composition
  target positioned after reusable components, Gini-guided categorical threshold splits,
  identifiability uncertain-key fraction catching false unidentifiable acquisition,
  cheap adaptation/composition applicability guards, actual restricted-context workload
  isolation, and all-attempt external planning accounting with stronger transition
  training.
- Final test suite: 11/11 passed in `tests/meshconcept/test_m53_validation.py`.
- Standalone reviewer scorer (`scripts/m53_independent_score.py`) matched evaluator gate
  statuses on synthetic fixture and smoke raw evidence.

## Final formal validation (v3, commit `aa93dd0`)

- Preserved v1 formal run (commit `7073d0c`): top-level summary/report mixed development
  gate table with confirmation decision and kept development decision-rule label; raw
  gates/scorer were correct. Fixed in `fbd6919` and preserved under
  `docs/evidence/meshconcept-m53/failed_runs/formal_v1_reporting_defect/`.
- Preserved v2 formal run (commit `fbd6919`): confirmation report omitted
  `decision_source` and mislabelled its own gate scope as development/UNKNOWN; fixed in
  `aa93dd0` and preserved under
  `docs/evidence/meshconcept-m53/failed_runs/formal_v2_reporting_label/`.
- Final v3 freeze: `freeze_manifest.json` SHA-256
  `2c31aa4071f874685ccaf9d68af4f8640a8972e4007f1fb328d3c51b7f4ddb83`, 206 files verified.
- Final v3 confirmation seeds: `963996133, 884916416, 1087055637, 952935690, 720053892`
  (`confirmation_seed_manifest.json` SHA-256 `74b59e93…`), generated after freeze in a
  separate process, excluding development/prior seeds.
- Formal CUDA run completed exit 0. Final confirmation gates: **A, B, C, D, F, I, K
  PASS; E, G, H, J FAIL**; final decision **PIVOT**. Development gates: A/B/C/D/F/G/I/J/K
  PASS, E/H FAIL; development decision PIVOT.
- Standalone reviewer scorer matched every gate and decision on both raw evidence splits;
  zero record-integrity issues; ledgers (2417 entries) and integrity manifests (37,894
  dev / 18,846 confirmation files) verified.
- Tests: 11/11 passed in `tests/meshconcept/test_m53_validation.py`; CPU smoke execution
  check verified on final code. Evidence archived under `docs/evidence/meshconcept-m53/`,
  with detailed findings and all 13 final questions answered in
  `docs/meshconcept/m53_independent_validation.md`.
