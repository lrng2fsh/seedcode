# Statistical Analysis

Method: descriptive mean/std/95% normal-approximation confidence intervals over paired
scenario families/seeds; paired model seeds `(42,43,44,45,46)`; two independent
confirmation seed families (`120_000_000`, `130_000_000`); all families disjoint from
development/audit/smoke. Full values: `statistical_analysis.json`.

| Metric | n | Mean | 95% CI |
|---|---:|---:|---|
| Categorical complete acquisition success | 18 | 1.000 | [1.000, 1.000] |
| Numerical complete acquisition success | 28 | 1.000 | [1.000, 1.000] |
| Physics complete acquisition success | 4 | 1.000 | [1.000, 1.000] |
| Compositional discovery success | 20 | 1.000 | [1.000, 1.000] |
| Representation selected final accuracy | 16 | 0.87135 | [0.75753, 0.98517] |
| Lifelong acquisition success | 25 | 1.000 | — |
| Lifelong mixed downstream success | 25 | 1.000 | — |

Additional formal counts:
- Stage B total cases 64 (25 identifiable categorical? see Gate B: categorical_n=18
  identifiable positives, numerical_n=28 including noisy, physics_n=4, negative controls
  14 all abstained; downstream reuse 1.0).
- Stage C 16 scenarios; automatic max gap 0.017466.
- Stage D 20 scenarios; exact symbolic 20; search cost total 3,152.
- Stage F false-promotion universe 100, false promotions 0; unnecessary creation 0/2.
- Stage G new-concept routing 1.0; existing degradation 0.0.
- Stage E incompatible unfiltered degradation +126.3% mean vs filtered 0.0% (see
  `context_memory.md` for per-family detail and identical-context negative savings
  disclosure).
- Failed/imperfect configurations preserved: 36 entries (18 abstention/negative-control
  or incomplete entries, 15 fixed-representation failures, 3 unfiltered-memory negative
  transfer failures); see `failed_experiments.json`.
- Uncertainty: synthetic finite benchmarks; small n for Stage E/F/J families and broad
  `representation_selected_accuracy` CI due to outside-language approximation cases.
  Confidence intervals are descriptive, not claims of population generality.
