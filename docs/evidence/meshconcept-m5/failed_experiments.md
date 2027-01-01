# Failed Experiments, Abstentions and Negative Transfer Preserved

`failed_experiments.json` contains **36** preserved entries (no filtering):

- **18** `incomplete_or_failed_acquisition_or_abstention`: expected negative-control
  abstentions (no_relation/unidentifiable/changing/outside_language) and safely
  non-promoted approximate configurations, not false acquisitions. Gate B/F verified
  abstention correctness and zero false promotions; the generic failure type in the
  reporting helper groups abstentions with failures intentionally to avoid hiding them.
- **15** `fixed_representation_failed`: fixed neural/hybrid arms failing success criteria
  on noisy/outside-language representation scenarios (compare automatic selection and
  fixed symbolic).
- **3** `negative_transfer_unfiltered_memory`: unfiltered incompatible-context memory
  causing negative transfer/failed discovery (see `context_memory.md`); this is the
  motivating evidence for context filtering.

Also preserved:
- No-relation/unidentifiable/changing categorical and numerical controls all ABSTAINED
  with 0 concepts created.
- Numerical outside-language deterministic relations attempted neural/hybrid
  approximation and were rejected (`NO_PROMOTION`) after fresh validation; no false
  promotion.
- Identical-context memory savings were negative in one family (mean -10.5%); disclosed
  in `context_memory.md` and `baselines.md`.
- Replay baseline retained 100% accuracy, tying MeshConcept accuracy on the clean
  synthetic lifelong suite (compute/structure advantage reported, no accuracy advantage
  claimed).
- One shared official-smoke run used dedicated low seed family and is explicitly
  `SMOKE_ONLY`; its Gate A/H failures are compute/count-limited smoke artifacts (Stage A
  M3 reproduction uses minimal smoke steps; Stage H opportunities=2), not research
  failures. Formal confirmation is separate and all gates passed.

Artifact: `failed_experiments.json`.
