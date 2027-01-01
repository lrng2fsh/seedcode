# Novel Compositional Discovery Evidence

## Formal Stage D (10 hidden M5 catalog profiles × 2 independent confirmation families)

- **20/20 complete acquisition success (1.00, threshold 0.75)** across all catalog
  profiles: `nested_affine`, `nested_product`, `bilinear_shift`, `conditional_product`,
  `conditional_plus_repeat`, `nested_conditional`, `repeated_transform`, `deep_gate`,
  `ternary_mix`, `conditional_bilinear`.
- **20/20 exact symbolic compositional expressions found** and validated on fresh
  independent held-out interventions (tolerance 0 categorical).
- **Search cost:** total 3,152 evaluations across 20 scenarios (mean 157.6; per-split
  summary `raw_stages/confirmation_*_stage_d.json` records 1,576 per 10-scenario family).
- Method: public endogenous screen (8 repeats), controlled-intervention relevance screen
  over repeated public contexts, full 4^k grid over discovered relevant variables,
  random public exploration rows, typed library-first synthesis with budgeted genetic
  fallback, restricted to discovered relevant variables.
- **Out-of-symbolic-language controls:** 2 numerical outside-language scenarios reported;
  2/2 exact symbolic search failures (no exact in-language expression), statistical
  approximation attempted and safely not promoted. Reported in Gate D and
  `compositional_discovery.json`.
- Compositional DAG candidates compile from found expressions and agree with symbolic
  expressions; M5 also acquires compositional concepts through the same Factory/
  validation/promotion pipeline.
- **Reusable abstractions** demonstrated in both families (see `abstraction.md`).
- Depths include nested conditionals/gates and deeper compositions beyond M4 templates;
  hidden worlds remained in an isolated worker process and were not imported by agents.

Artifacts: `compositional_discovery.json`, `raw_stages/confirmation_*_stage_d.json`.
