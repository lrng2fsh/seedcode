# Adaptive neural graph — progress and handoff

Status: specification committed; implementation not started. Baseline: 275e4493890bdb2e67925706432063ebe1471e11 (merged PR #9). V4 push CI passed; GPU validation pending. No adaptive graph experimental results exist.

Read [implementation specification](adaptive-neural-graph-spec.md) in full.

## Milestones
- [ ] M1 equivalent graph model and parity tests
- [ ] M2 function-preserving growth
- [ ] M3 persistence and training intervals
- [ ] M4 matched-budget benchmark
- [ ] M5 bounded graph evolution
- [ ] M6 continual learning and curiosity

## Coding agent starting instruction
Implement M1 only on research/adaptive-neural-graph. Inspect existing source and tests, follow the specification, preserve TinyCodeModel and default behavior, add parity and validation tests, run the full suite and available CUDA smoke, record evidence here, and commit the changes. Stop before M2 for review. Do not merge main, change GPU drivers, replace PyTorch, fabricate evidence, or tune against audit tasks.

## Evidence log
For each milestone record commit, environment, commands, test counts, parity tolerances/results, skipped tests, known limitations and next action. No tests were executed for this documentation-only change.
