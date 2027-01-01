# Autonomous Acquisition Evidence

## Formal Stage B (both confirmation seed families, 64 total cases)

| Category | Cases | Complete acquisition success |
|---|---:|---:|
| Categorical identifiable positives (atomic, conjunction, switch, composition, multiple, misleading) | 18 | **1.00 (18/18)** |
| Numerical identifiable positives (linear, quadratic, threshold_relu, interaction, saturation, conditional_linear, misleading) | 26 | **1.00 (26/26)** |
| Numerical noisy linear observations (`noise_std=0.05`) | 2 | **1.00 (2/2)** |
| Physics | 4 | **1.00 (4/4)** |
| Negative controls: categorical no_relation/unidentifiable/changing/outside_language, numerical no_relation/unidentifiable/changing | 14 | **All ABSTAINED, 0 concepts created** |
| Downstream reuse across all identifiable cases | 46 | **1.00 (46/46)** |

- Gate B checks (formal): categorical complete acquisition 1.0 (threshold 0.85);
  numerical complete acquisition 1.0 (threshold 0.80); downstream reuse 1.0 (threshold
  0.85); no human-supplied concept identity/representation; negative controls all
  abstained with 0 creations.
- Every trace records all required lifecycle fields (initial knowledge, initial
  observation, failed prediction, gap assessment, competing hypotheses, selected
  experiments, external evidence, discovered relationship, candidate representations,
  representation selection, training history, independent validation, promotion decision,
  registry update, routing result, subsequent task, downstream reuse, historical
  capability verification). Existing artifact hashes verified unchanged (degradation 0.0).
- No human-supplied concept names, variable roles, hidden specs or representation choices
  were passed to agent modules; discovery came from isolated public experiments and the
  Factory selected representation automatically.

## Safety/negative controls

- No-relation, unidentifiable (latent stochastic), changing-conditions and categorical
  outside-language scenarios all abstained (`ABSTAINED`) with zero created concepts.
- Numerical outside-language deterministic relations produce statistical approximation
  candidates but fail independent validation and are rejected (`NO_PROMOTION`,
  `REJECTED`) rather than falsely promoted.

## Acquisition lifecycle trace validity

- Formal `acquisition_traces.json`: 12 complete diverse traces: 6 ACQUIRED, 3 ABSTAINED,
  2 NO_PROMOTION/REJECTED, 1 ROLLED_BACK_QUARANTINED (details in `traces.md`).
- Formal `acquisition_results.json` (Stage B combined) and `results.csv` contain all
  scenario-level scores for both seed families; per-split raw data in
  `raw_stages/confirmation_*_stage_b.json`.
- `failed_experiments.json` preserves abstentions/negative controls, fixed-arm failures
  and unfiltered-memory negative transfer observations (36 recorded entries; not filtered).
