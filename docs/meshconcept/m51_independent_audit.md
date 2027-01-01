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
| M51-H | High | Original normal confidence intervals collapsed to 100%–100% on all-success binary samples. | Wilson correction implemented; dependent-scenario inference unresolved. |

The executable pre-correction reproduction is `python -m seedcode.meshconcept.m51.defect_reproduction`; its original output is preserved in `defects_before.json`. The independent gate calculator is `python -m seedcode.meshconcept.m51.independent_evaluator RAW_JSON configs/meshconcept/m51_protocol_v1.json`. It deliberately does not import M5 reporting logic. Its synthetic mutation report is `gate_mutation.json`.

### Original claim disposition

The original CPU smoke behavior is **reproduced**: original reporter passes B–G, I and J and fails A and H in smoke mode. This does not independently reproduce M5's formal success rates. Persistent registry and bounded symbolic acquisition paths are visibly implemented, but genuine open-ended representation invention is not established. The expression search uses a finite grammar. M5 acquisition never supplied `related_concept` to the candidate factory, so the defective weight-transfer path is not shown to affect the historical results. Stage E's related-context savings concern M4 prior hypotheses and experiments, not neural checkpoint transfer. Original external planning verification was invalid; a corrected development smoke has since executed one committed intervention successfully. Heterogeneous superiority over symbolic caching and conventional neural alternatives is not established.

The targeted [historical foundation audit](../evidence/meshconcept-m51/historical_foundation_audit.json) classifies M2.3 and M4 as **QUALIFIED** and M3 as **NOT AUDITED**. None was independently reproduced end to end here. M2.3 explicitly documents an oracle-routing limitation; M4 supplies a finite hypothesis language. The M5 code calls M4's investigator and uses its discovered relation spec, so M4 evidence independence remains consequential. No earlier milestone is automatically invalidated by M5 defects.

### Answers required for the decision

1. **Survived:** the original smoke execution behavior and existence of persistent registry, bounded discovery and routing code. Formal performance claims are not independently confirmed.
2. **Invalidated:** external planning verification, valid cost advantage calculation, and post-training related initialization as a transfer-learning experiment.
3. **Material defects:** M51-B through M51-E change the interpretation or gate status of reported results; M51-H overstated statistical certainty. M51-A is a confirmed dormant implementation defect in the audited acquisition path.
4. **Reusable knowledge:** registration and reuse occur in code; independent generality beyond the supplied benchmark is unproven.
5. **Knowledge gaps:** bounded gap-handling logic exists; ground-truth-independent recognition is unproven.
6. **Neural value:** a five-seed single-family development comparison found no related-initialization extrapolation benefit; broader neural value remains unestablished.
7. **Heterogeneous advantage:** unestablished against the required strong alternatives.
8. **External world-model verification:** original prediction and planning claims fail scrutiny; the corrected commitment and one externally executed intervention passed a development planning subcheck, not the full provenance gate or formal confirmation.
9. **Earlier milestones:** not independently audited here; no blanket invalidation.
10. **M6:** not justified by current evidence.

### Reviewer limitations

The corrected CPU smoke and focused regressions test implementation paths. They do not substitute for a frozen benchmark, inaccessible ground truth, eleven baselines or fresh formal confirmation. The synthetic mutation harness is intentionally labeled synthetic. No inference about transfer or architecture superiority is drawn from it.
