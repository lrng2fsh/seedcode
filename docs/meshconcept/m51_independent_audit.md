# Independent audit of DeepSeek's MeshConcept M5

## Decision: REVISE

The original M5 **PROCEED** report remains historical evidence, but its world-model, planning, transfer and architectural-cost claims do not survive source inspection. The independent evidence is insufficient to justify M6. This is a scientific assessment of the current evidence, not a claim that MeshConcept cannot work.

### Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| M51-A | High | Target-trained neural weights were overwritten by source weights after optimization. M5 acquisition did not invoke this path. | Lifecycle fixed; a single-family development study found no extrapolation benefit. |
| M51-B | Critical | Prediction used post-event external observation variables. | Prediction commitment implemented; formal confirmation pending. |
| M51-C | Critical | Internal goal-state comparison was mislabeled external planning verification. | Corrected development smoke executes a committed intervention; formal confirmation absent. |
| M51-D | Critical | Arbitrary cost proxy was compared with experiment count. | Invalid pass path removed; strict measured-cost validator added; matched costs absent. |
| M51-E | Critical | Several research gates checked presence or self-reported flags rather than the claimed property. | Partial fail-closed corrections; independent confirmation absent. |
| M51-F | High | Promotion correctness was defined by the same validation system; fresh process reused the scenario seed. | One fresh-observation control and real contradiction rollback tested; false-promotion rate unresolved. |
| M51-G | High | Worker source and ground truth share readable repository; process separation does not prove secrecy. | Unresolved. |
| M51-H | High | Original normal confidence intervals collapsed to 100%–100% on all-success binary samples. | Wilson, exact binomial and cluster-bootstrap corrections implemented and reported; sample sizes remain small. |
| M51-I | High | V1 fresh post-freeze confirmation: 1/5 unidentifiable scenarios produced a spurious hypothesis and `NO_PROMOTION` instead of `ABSTAINED` (0 false promotions). | Fixed with repeated-intervention nondeterminism check; v2 new freeze and untouched seeds confirmed 15/15 (unidentifiable 5/5 ABSTAINED). V1 preserved. |

The executable pre-correction reproduction is `python -m seedcode.meshconcept.m51.defect_reproduction`; its original output is preserved in `defects_before.json`. The independent gate calculator is `python -m seedcode.meshconcept.m51.independent_evaluator RAW_JSON configs/meshconcept/m51_protocol_v1.json`. It deliberately does not import M5 reporting logic. Its synthetic mutation report is `gate_mutation.json`.

### Original claim disposition

The original CPU smoke behavior is **reproduced**: original reporter passes B–G, I and J and fails A and H in smoke mode. This does not independently reproduce M5's formal success rates. Persistent registry and bounded symbolic acquisition paths are visibly implemented, but genuine open-ended representation invention is not established. The expression search uses a finite grammar. M5 acquisition never supplied `related_concept` to the candidate factory, so the defective weight-transfer path is not shown to affect the historical results. Stage E's related-context savings concern M4 prior hypotheses and experiments, not neural checkpoint transfer. Original external planning verification was invalid; a corrected development smoke has since executed one committed intervention successfully. Heterogeneous superiority over symbolic caching and conventional neural alternatives is not established.

### Formal adversarial confirmation (post-freeze)

Implementation commit `e1899462137e75296b4566e4ac7b2ecf456ae83c` was frozen in `freeze_manifest.json`. After that freeze, a separate evaluator process generated 15 fresh seeds (`confirmation_seed_manifest.json`) for three families (unfamiliar-variable acquisition, misleading-correlation acquisition, unidentifiable-relationship abstention), five paired seeds each. The v1 frozen run (`confirmation_results.json`) satisfied 14/15 expected behaviors: unfamiliar 5/5, misleading 5/5, unidentifiable 4/5; 0 false promotions; overall Wilson 95% 0.702–0.988, exact binomial 0.681–0.998, cluster-aware bootstrap (5 paired-seed clusters) 0.80–1.00. One unidentifiable scenario returned `NO_PROMOTION` after a spurious hypothesis with failed promotion instead of `ABSTAINED` (M51-I). This genuine negative finding was preserved; v1 seeds were not reused for tuning.

M51-I was fixed in commit `4e51160b075433f92a1fadaf5ff7a0ce2048d20f` by adding a public repeated-identical-intervention nondeterminism check before accepting categorical hypotheses. A new freeze (`freeze_manifest_v2.json`, SHA-256 `6f7abb3e...`) and fresh evaluator-generated seeds (`confirmation_seed_manifest_v2.json`, SHA-256 `d2d84387...`) were used for v2 confirmation (`confirmation_results_v2.json`): 15/15 expected behaviors satisfied, 0 false promotions, unidentifiable 5/5 `ABSTAINED`; overall Wilson 95% 0.796–1.000, exact binomial 0.782–1.000. All-success percentile cluster bootstrap is degenerate and is not reported as certainty; cluster-level Wilson 95% is 0.566–1.000.

Information-flow canaries pass (`leakage_audit.json`): permitted prediction fields exclude target aliases/future/evaluator-only fields, public commands exclude ground-truth commands, and decoy metadata does not disclose true profiles. However, hidden source files remain readable by the same OS identity, so permission isolation is unproven. Targeted M2.3/M3/M4 checks and test runs are recorded in `historical_foundation_audit.json`; all three are classified QUALIFIED, not independently reproduced end to end. M3 gap features include self-referential `verified_success`; M4 supplies a finite hypothesis language and harness-built related priors, and its fresh validation process reuses the same scenario seed.

The targeted [historical foundation audit](../evidence/meshconcept-m51/historical_foundation_audit.json) classifies M2.3 and M4 as **QUALIFIED** and M3 as **NOT AUDITED**. None was independently reproduced end to end here. M2.3 explicitly documents an oracle-routing limitation; M4 supplies a finite hypothesis language. The M5 code calls M4's investigator and uses its discovered relation spec, so M4 evidence independence remains consequential. No earlier milestone is automatically invalidated by M5 defects.

### Answers required for the decision

1. **Survived:** the original smoke execution behavior and existence of persistent registry, bounded discovery and routing code. Formal performance claims are not independently confirmed.
2. **Invalidated:** external planning verification, valid cost advantage calculation, and post-training related initialization as a transfer-learning experiment.
3. **Material defects:** M51-B through M51-E change the interpretation or gate status of reported results; M51-H overstated statistical certainty; M51-I was a post-freeze abstention defect, fixed and confirmed in v2. M51-A is a confirmed dormant implementation defect in the audited acquisition path.
4. **Reusable knowledge:** registration and reuse occur in code; post-freeze adversarial acquisition succeeded 10/10 on identifiable transformed families in v2, but independent generality beyond the supplied benchmarks is still limited.
5. **Knowledge gaps:** bounded gap-handling logic exists; unidentifiable abstention passed 5/5 in v2 fresh confirmation, though ground-truth-independent recognition across broader families remains unproven.
6. **Neural value:** a five-seed single-family development comparison found no related-initialization extrapolation benefit; broader neural value remains unestablished.
7. **Heterogeneous advantage:** unestablished against the required strong alternatives; no complete eleven-baseline resource matrix exists.
8. **External world-model verification:** original prediction and planning claims fail scrutiny; the corrected commitment and one externally executed intervention passed a development planning subcheck, not the full provenance gate or formal confirmation.
9. **Earlier milestones:** targeted checks and test runs classify M2.3, M3 and M4 as QUALIFIED; no full independent reproduction and no blanket invalidation.
10. **M6:** not justified by current evidence.

### Reviewer limitations

The corrected CPU smoke and focused regressions test implementation paths. They do not substitute for a frozen benchmark, inaccessible ground truth, eleven baselines or fresh formal confirmation. The synthetic mutation harness is intentionally labeled synthetic. No inference about transfer or architecture superiority is drawn from it.
