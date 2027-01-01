# M4 Dependency, Role and Invariant Recovery

Artifacts: `dependency_discovery.json`, `discovery_results.json` (`dependency_report`
per case), `stage_a` isolation audit; tests in `test_m4_research.py`.

## What is recovered

From external intervention/observation evidence and validated executable relations:

- **Relevant variables** per target and **irrelevant variables** (variables that are
  observed but have no discovered direct functional dependence);
- **Directed edges** input → output, justified by controlled interventions (intervening
  on an input changes the target; no reverse label is assumed);
- **Interactions** (conjunction-gated, switch, bilinear interaction, conditional branch);
- **Conditional dependencies** and condition-variable sets;
- **Multi-intervention consistency**: predictions checked on external observations with
  two or more simultaneous interventions where the target was not intervened;
- **Variable permutation/substitution invariance**:
  - syntactic equivariance: relabeling hypotheses by a random bijection and relabeling
    actions produces identical predictions;
  - full discovery under a public `VariableRelabelingClient` wrapper: the investigator
    recovers the relation in permuted public names, mapped back to original names for
    scoring against ground truth.

## No manually supplied roles

- Categorical interface exposes generic `v0..v7`; the response target and relevant
  parents are discovered from repeated controlled interventions and hypothesis search.
- Continuous interface exposes generic `x0..x5`/`y0,y1`; physics exposes generic
  `x0,x1`/`y0` and the friction template searches both role assignments.
- Dependency reports record `manual_task_specific_roles_supplied=false`; agent metadata
  records `manual_task_specific_roles_supplied=false`.
- Stage D permits unidentifiable/physics equivalence classes rather than forcing a role
  label.

## Permutation benchmark

A random variable bijection is applied through the public relabeling wrapper on
categorical and numerical identifiable scenarios.  The discovery result is mapped back
by the inverse bijection and scored for semantic relation equivalence and relevant-variable
F1.  The Gate E thresholds and actual numbers are in `confirmation_results.json`
(`gate_e_dependency_roles`) and `dependency_discovery.json`.
