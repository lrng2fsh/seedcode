# C1 — Cognitive Structure Learning progress

Date: 2026-12-30
Status: minimal development proof of concept complete; awaiting independent review. T-series training/confirmation stopped. All historical checkpoints, protocols and negative evidence preserved. No full cognitive architecture, graph growth, pruning, new memory architecture or `main` merge.

## Implementation

- `seedcode/cognitive/pattern_rules.py`: bounded explicit periodic rule representation with variables, relationships, constraints, procedure, evidence, discovery and deterministic execution.
- `seedcode/cognitive/proof_of_concept.py`: C1 benchmark suites, independent solver checks, deterministic shortcut baselines, weights-only A evaluation using preserved checkpoint `v000015`, teacher-supplied B, discovered C and conditional hybrid D.
- `tests/test_cognitive_c1.py`: 4 focused tests covering rule structure, bounded discovery, solver-verified suites and PoC execution. Full regression suite: `264 passed in 120.26s`.

## Development proof-of-concept results

Suites after excluding 14 prompts overlapping the neural student's earlier training: teaching 15, standard 20, unfamiliar symbols 24, variable lengths 20, competing periods 5, adversarial 19, no-solution 12. All tasks independently solver-verified.

- **C automatically discovered rule passed all predeclared thresholds:** solvable accuracy `1.000`, no-solution abstention `1.000`, `740` total inference hypotheses (`avg 6.43`, p95 `16`), `242` discovery candidates, `1,305` rule bytes, `0.0011 s` execution wall.
- **B teacher-supplied rule:** solvable `1.000`, abstention `1.000`, storage `622` bytes, zero discovery candidates, `0.0011 s`.
- **A preserved weights-only student:** solvable `0.4659`; standard `1.000`, adversarial `1.000`, unfamiliar symbols `0.000`, variable lengths `0.100`, competing periods `0.000`, no-solution abstention `0.000`; checkpoint storage `778,773` bytes, `0.96 s` evaluation.
- **D hybrid:** solvable `1.000`, but on no-solution tasks confident neural fallback made 11/12 false answers (abstention `0.083`); hybrid is not safer for abstention without a calibrated confidence gate. C passed thresholds before D was run.
- **Deterministic shortcut baselines:** copy-first `0.148`, copy-last `0.011`, majority `0.102` solvable accuracy; all failed no-solution abstention.
- Storage: discovered rule is ~596× smaller than the preserved neural checkpoint; total CPU execution/search is sub-millisecond/millisecond-scale versus ~1 s neural evaluation.

## Evidence

- `docs/evidence/c1-cognitive-pattern/c1_poc_results.json`
- `docs/evidence/c1-cognitive-pattern/{discovered_rule.json,teacher_rule.json,suites.json}`
- `docs/evidence/c1-cognitive-pattern/findings.md`

## Limitations

- This is a single-seed, synthetic pattern-abstraction development PoC, not a broad cognitive architecture or independent confirmation.
- The periodic rule family is small and directly aligned with the initial domain; results show what explicit structure can do under a bounded search space, not open-ended concept discovery.
- No retention or full A/B/C teacher-effectiveness claim; D was tested only as a minimal fallback and was worse on no-solution abstention.
- Next action: independent review before extending to other domains or enabling hybrid learning.
