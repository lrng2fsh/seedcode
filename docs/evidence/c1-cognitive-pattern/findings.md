# C1 pattern-abstraction proof of concept — findings

Date: 2026-12-30

## Result

The automatically discovered explicit periodic rule (C) met all predeclared thresholds on independently verified development suites. The preserved weights-only student (A) handled familiar-surface patterns but failed unfamiliar-symbol (`0.000`), variable-length (`0.100`), competing-period (`0.000`) and no-solution abstention (`0.000`) cases.

| Method | Solvable exact accuracy | No-solution abstention | Storage | Wall |
|---|---:|---:|---:|---:|
| A weights-only `v000015` | 0.4659 | 0.0000 | 778,773 B checkpoint | 0.96 s |
| B teacher-supplied rule | 1.0000 | 1.0000 | 622 B | 0.0011 s |
| C discovered rule | 1.0000 | 1.0000 | 1,305 B | 0.0011 s |
| D hybrid | 1.0000 | 0.0833 | — | 0.10 s |

- C discovery: 242 candidate evaluations across bounded periodic/shortcut families; inference averaged 6.43 hypotheses per example (p95 16); no hardcoded per-example solutions.
- Deterministic shortcut baselines: copy-first `0.148`, copy-last `0.011`, majority `0.102` solvable accuracy; all attempted answers on unsolvable tasks.
- Hybrid D's neural fallback produced 11 false answers on 12 no-solution tasks, showing that explicit rules should abstain unless a calibrated neural confidence gate is available.

The rule stores variables, equality relationships, bounded constraints, a reusable procedure and supporting teaching/verification search evidence. The experiment stayed within a small synchronous search and reused existing SeedCode verification, benchmark and persistence components.

## C2 pre-work corrections (re-run)

- Teaching and verification examples are now disjoint after overlap filtering (3 discovery / 3 verification).
- Conflicting admissible periods now return an explicit ambiguous-abstention state; ambiguous tasks are included in the suite.
- Rule JSON now includes executable semantics and is verified after serialization/restore.
- Corrected result: C solvable `1.000`, abstention `1.000`; A weights-only solvable `0.5079`, abstention `0.000`. C1 remains selection among predefined rule families, not program synthesis.
