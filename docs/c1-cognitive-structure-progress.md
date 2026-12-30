# C1 — Cognitive Structure Learning progress

Date: 2026-12-30
Status: minimal development proof of concept complete; awaiting independent review. T-series training/confirmation stopped. All historical checkpoints, protocols and negative evidence preserved. No full cognitive architecture, graph growth, pruning, new memory architecture or `main` merge.

## Implementation

- `seedcode/cognitive/pattern_rules.py`: bounded explicit periodic rule representation with variables, relationships, constraints, procedure, evidence, discovery and deterministic execution.
- `seedcode/cognitive/proof_of_concept.py`: C1 benchmark suites, independent solver checks, deterministic shortcut baselines, weights-only A evaluation using preserved checkpoint `v000015`, teacher-supplied B, discovered C and conditional hybrid D.
- `tests/test_cognitive_c1.py`: 4 focused tests covering rule structure, bounded discovery, solver-verified suites and PoC execution. Full regression suite at C2: `267 passed in 124.02s`.

## Development proof-of-concept results

Corrected C1 run after C2 pre-work: teaching/verification examples are disjoint after overlap filtering; conflicting admissible periods abstain on ambiguous examples; executable rule semantics are serialized/restored. Suites after excluding 8 prompts overlapping the neural student's earlier training and skipping ambiguous solvable tasks: teaching 6 (3 discovery / 3 verification), standard 10, unfamiliar symbols 12, variable lengths 19, competing periods 4, adversarial 18, no-solution 12, ambiguous 2. All tasks independently solver-verified.

- **C automatically discovered rule passed thresholds:** solvable accuracy `1.000`, no-solution abstention `1.000`, ambiguous abstention `1.000`, `46` discovery candidates, `1,388` rule bytes, `0.00087 s` execution wall.
- **B teacher-supplied rule:** solvable `1.000`, abstention `1.000`, storage `710` bytes.
- **A preserved weights-only student:** solvable `0.5079`; no-solution and ambiguous abstention `0.000`; checkpoint storage `778,773` bytes, `0.76 s` evaluation.
- **D hybrid:** solvable `1.000`, but no-solution abstention `0.417` due to neural fallback; not safe without calibrated confidence.
- **Deterministic shortcut baselines:** copy-first `0.143`, copy-last `0.000`, majority `0.143`.
- **Source-review correction:** C1 selects from predefined rule families and is not evidence of synthesizing new executable knowledge; C2 investigates primitive-based synthesis.

## Evidence

- `docs/evidence/c1-cognitive-pattern/c1_poc_results.json`
- `docs/evidence/c1-cognitive-pattern/{discovered_rule.json,teacher_rule.json,suites.json}`
- `docs/evidence/c1-cognitive-pattern/findings.md`

## Limitations

- This is a single-seed, synthetic pattern-abstraction development PoC, not a broad cognitive architecture or independent confirmation.
- The periodic rule family is small and directly aligned with the initial domain; results show what explicit structure can do under a bounded search space, not open-ended concept discovery.
- No retention or full A/B/C teacher-effectiveness claim; D was tested only as a minimal fallback and was worse on no-solution abstention.
- Next action: independent review before extending to other domains or enabling hybrid learning.
