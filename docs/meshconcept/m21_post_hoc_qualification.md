# M2.1 post-hoc qualification — matched-training-examples concept baselines

Status: **post-hoc diagnostic, added after the pre-registered M2.1 confirmation result was
observed**. It does not modify the frozen protocol (`configs/meshconcept/m21_protocol_v1.json`,
SHA-256 `238b84eee7e568f5e562c619e452a99972c31b1e882b47a36305f4c8936583fa`) or its thresholds.

## Why this diagnostic was added

The frozen protocol trained each independent concept micro-model for `individual_steps = 800`
optimizer steps (one model per concept, so 8,000 total steps across 10 concepts), while joint
dense concept baselines (monolithic and modular) were trained for `baseline_steps = 1000` total
optimizer steps over all 10 concepts. Because joint baselines sample concepts uniformly, each
concept in those baselines received roughly `1000 / 10 = 100` updates on average, versus 800
updates for the corresponding independent micro-model. The pre-registered comparison therefore
did not match training examples per concept (Section 11 of the M2.1 specification requires
separate matched-example / matched-compute comparison conditions and the strongest relevant
baseline).

The pre-registered gate comparison reported a large concept-sequence advantage for mesh
(1.0000 vs monolithic 0.6955 on the seq5/seq10 final-state metric), which triggered the
protocol's `PROCEED` rule. A single-run probe showed that this advantage disappeared once the
dense baselines received the same per-concept training examples; the diagnostic was then
formalized and run across all confirmation runs.

## Diagnostic definition

For every confirmation run (dataset seeds 20270101 and 20270111 × model seeds 42–46), the joint
monolithic and modular concept baselines were retrained with
`matched_steps = individual_steps × 10 = 8000` optimizer steps at batch size 256 (same total
and expected per-concept examples as the 10 independent concept models at 800 steps each).
Everything else (architecture, loss, seed, data splits, sequence suites) was unchanged.
Metric: mean of `seq5_heldout` and `seq10_heldout` final full-state accuracy, paired by run.

## Result (10 paired runs per arm, mean ± std)

| Arm | Steps | Individual accuracy | seq5/seq10 final-state accuracy | Mesh − baseline | Positive fraction |
|---|---:|---:|---:|---:|---:|
| mesh (10 independent models) | 800 each | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | reference | — |
| monolithic (matched examples) | 8000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 | 0.00 |
| modular (matched examples) | 8000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 | 0.00 |

All six suites (seq5, seq8, seq10, unseen combinations, unseen initial states) reach 1.0000
for both matched-example baselines as well.

Estimated training compute (6 × active params × examples proxy, per confirmation run):

| Arm | Estimated FLOPs proxy | Ratio vs mesh |
|---|---:|---:|
| mesh (10 × 800 steps, 1996.9 active params mean) | 24.54 × 10⁹ | ×1.00 |
| monolithic (8000 steps, 20,089 params) | 246.85 × 10⁹ | ×10.06 |
| modular (8000 steps, 4,769.0 active params/step) | 58.60 × 10⁹ | ×2.39 |

## Interpretation

- The pre-registered concept-sequence **accuracy advantage does not survive matching
  per-concept training examples**. It was a training-budget confound in the frozen comparator,
  not evidence that independent concept models compose more accurately than conventional
  dense nets on this synthetic task.
- Under matched examples and equal (1.0) accuracy, MeshConcept used a smaller estimated
  training FLOPs proxy (2.39× less than modular, 10.06× less than monolithic) because each
  micro-model is small and receives gradients only from its own concept. This is a
  training-compute efficiency signal, but it was **not** a pre-registered Gate D threshold, it
  uses the `6 * params * examples` proxy rather than measured hardware FLOPs/wall time, and it
  is not evidence of compositional superiority. It would require a new pre-registered protocol
  with matched-accuracy compute comparisons.
- `concept_retention` advantage was not satisfied even under the frozen protocol
  (monolithic_replay old-retention 1.2395 vs mesh 1.0000; replay mixed-sequence 0.9863 vs mesh
  1.0000, a 1.4pp difference below the 5pp threshold). Matched-example retention baselines
  were not rerun and remain an unresolved comparison.
- Consequently the final research recommendation is **REVISE**, while the frozen rule's output
  `PROCEED` is preserved in `confirmation_results.json` (`pre_registered_decision`) together
  with the qualification (`post_hoc_qualification`, `decision: REVISE`). No M3 work was started.
