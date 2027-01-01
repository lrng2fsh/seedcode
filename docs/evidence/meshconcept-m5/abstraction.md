# Abstraction Evidence

`AbstractionEngine` mines frequent concept sequences, common subexpressions, behavioral
redundancies, builds compositional abstractions and accepts only benefit-gated proposals
(accuracy preserved and planning-step or inference-cost reduction) with reuse support,
duplicate and proliferation guards.

## Formal Stage D abstraction benchmark (both families)

- Frequent two-concept motif support 4/4 per family.
- Accepted abstraction in both confirmation families: 1 each, `accuracy_preserved=true`.
- **Planning-step reduction 0.5 (50%)**; inference-cost reduction was slightly negative
  due to compositional object overhead (~-10% on tiny 4-row microbenchmark), so the
  accepted measurable benefit is driven by the planning-step metric and reuse support.
  This is reported transparently rather than hidden.
- Proliferation guard: min reuse support 3, benefit threshold 0.10, duplicate check
  applied, state memorization prevented, accepted 1 / rejected 0 per family.
- Mechanism comparison includes repeated primitive execution, symbolic compositional
  abstraction, cached execution, distilled neural abstraction and hybrid availability;
  neural/hybrid abstractions are not promoted without measured gain over exact symbolic
  composition.
- No redundant active concepts detected in benchmark registry; duplicate prevention and
  abstraction caps prevent proliferation.

Artifacts: `abstraction_results.json`, `raw_stages/confirmation_*_stage_d.json`
(abstraction section), `confirmation_results.json` Gate D.
