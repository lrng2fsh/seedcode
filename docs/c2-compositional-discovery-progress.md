# C2 — Compositional Knowledge Discovery progress

Date: 2026-12-30
Status: minimal CPU development pilot complete and stopped at predeclared failure threshold; awaiting independent review. No neural training, graph growth, autonomous modification or `main` merge.

## Implemented

- `seedcode/cognitive/c2_dsl.py`: typed bounded DSL evaluator, JSON AST serialization/restoration, bottom-up enumerative synthesis with budget and ambiguity handling, reusable subexpression extraction.
- `seedcode/cognitive/c2_evaluator.py`: independent task generator/solvers for numeric pattern, linear, quadratic, composition and ambiguous tasks.
- `seedcode/cognitive/c2_proof_of_concept.py`: A/B/C comparison, unsupported-discovery abstention check, candidate/time/storage accounting.
- C1 corrections in `pattern_rules.py` / `proof_of_concept.py`: disjoint teaching/verification split, ambiguous conflict abstention, executable serialized semantics, regenerated evidence.
- `tests/test_cognitive_c2.py` and updated C1 tests.

## CPU development pilot results

Predeclared limits: AST size <= 9, `50,000` candidate cap per synthesis, `20 s` per family.

| Method | Solvable held-out accuracy | Ambiguous abstention | Discovery wall | Program storage |
|---|---:|---:|---:|---:|
| A C1 predefined rule selection | 0.250 | 0.000 | ~0 s | n/a |
| B primitive synthesis | 0.500 | 1.000 | 1.92 s | 192 B |
| C synthesis with reuse | 0.500 | 1.000 | 2.03 s | 472 B |

Per-family synthesis:
- B: linear verified (`200` candidates, AST size 3), composition verified (`5,352` candidates, size 5); pattern and quadratic exhausted the `50,000` candidate budget.
- C: linear verified (`200` candidates), composition verified (`6,766` candidates); pattern and quadratic exhausted the `50,000` candidate budget.
- Reuse benefit: **not demonstrated**; helper library did not let C solve quadratic or reduce candidates.
- Unsupported inconsistent teaching set: no program verified (correct abstention), but only after search budget exhaustion.

Status: **failed predeclared thresholds** because held-out solvable accuracy `0.50 < 0.90` and reuse benefit was absent. Stopped rather than expanding search; negative result preserved.

## Evidence

- `docs/evidence/c2-cognitive-discovery/c2_poc_results.json`
- Corrected C1 evidence: `docs/evidence/c1-cognitive-pattern/`
- Full regression suite: `267 passed in 124.02s`.
