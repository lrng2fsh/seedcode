# M5.3 protocol

Frozen configuration: `configs/meshconcept/m53_protocol_v1.json`. Development seeds
`53–57`; untouched confirmation seeds generated after freeze verification in a separate
process (`secrets.randbelow + 700,000,000`), excluding development and forbidden seeds,
with structural holdout benchmark scenarios.

## Thresholds

- **A** all mandatory mutation requirements rejected; base synthetic fixture passes all gates.
- **B** actual learner workload under restricted token with held-out accuracy >=0.80,
  all seven protected categories denied, parent reads/hashes and canaries verified.
- **C** categorical >=0.85, numerical >=0.80, downstream reuse >=0.85, all identifiable
  acquired, all controls abstained, threshold success >=0.90 across >=2 threshold families
  with >=5 seeds each.
- **D** adaptive vs original eager paired cost reduction >=30%, accuracy degradation <=2pp
  (`mean(adaptive - original) >= -0.02`), matched access/budget, >=5 paired seeds.
- **E** accuracy-qualified conventional baselines have mean accuracy within 2pp of
  adaptive (`adaptive - baseline <= 0.02`); pass requires >=25% lower adaptive total cold
  acquisition cost than cheapest qualified conventional baseline and adaptive on Pareto
  frontier; if no baseline is qualified require adaptive accuracy >= best baseline +2pp
  and cost <= cheapest baseline cost and on frontier.
- **F** >=25 opportunities, >=2 families, >=5 seeds, acquisition >=0.80, retention
  degradation <=0.02, mixed >=0.85, zero duplicates.
- **G** all 8 ablations change behavior; >=3 of 4 reuse ablations (memory/retrieval/
  adaptation/composition) achieve >=25% related-task cost reduction with <=2pp accuracy
  change; neural fallback accuracy gain >=0.20; full controls promoted 0 while
  no_abstention promotes >0; reuse/adapt/compose decisions >0.
- **H** false promotion rate <=5% and exact binomial 95% upper bound <=5%; appropriate
  abstention rate >=95%; quarantine/rollback log and controller QUARANTINE trace verified.
- **I** adaptive MeshConcept own accuracy >=0.75 with >=5 rows, >=2 families, >=5 seeds,
  depths 1/3/5/10/20, role permutation, disjoint input keys, accepted artifacts;
  >=2 architectures reported separately.
- **J** external prediction accuracy >=0.70; all eligible planning attempts in denominator
  with success rate >=0.70; all task-expected categories present (selective omission
  rejected); logs verified; four pre-designated negative controls rejected.
- **K** historical milestones M2.3/M3/M4/M5 all VERIFIED/QUALIFIED with M5 VERIFIED;
  neural contribution advantage >=0.05 supported on >=2 families; Gate F retention and
  quarantine/rollback regression checks pass.

## Decision rule (pre-registered)

Priority: `BLOCKED` if Gate A/B unsatisfied or Gate K status BLOCKED; `PROCEED` if all
A–K pass; `STOP` if both Gate C (acquisition reliability) and Gate G (reuse benefit)
fail; `PIVOT` if Gate E fails because an accuracy-qualified conventional baseline has
equal or lower cumulative acquisition cost; otherwise `REVISE`.

## Statistics and budgets

Paired groups `(family, scenario, seed, budget_id, information_access_hash)`. Wilson 95%
and exact Clopper–Pearson intervals for binary rates; paired percentile bootstrap (2000
resamples) for paired effects; cluster-aware family/scenario aggregation. Budgets: 8 GPU
hours, 24 wall hours, explicit observation/search/storage bounds, no paid APIs/cloud.
Budgets are recorded by `BudgetTracker`; cached results invalidate when source/protocol/
benchmark/seed/freeze hashes change.

## Freeze/confirmation workflow

1. Commit code/config/tests on `research/meshconcept-m53-adaptive`.
2. Build freeze manifest (hashes all `seedcode/meshconcept/**/*.py` and protocol).
3. Separate process verifies freeze and generates fresh confirmation seed manifest.
4. Formal run verifies freeze/manifest, executes development stages and untouched
   confirmation modules with structural holdout scenarios; recomputes gates with
   corrected evaluator; writes report/ledger/integrity manifest.
5. Standalone reviewer scorer recomputes gates from raw evidence without importing
   MeshConcept reporting/PASS flags.
