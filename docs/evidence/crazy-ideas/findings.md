# Three speculative learning ideas — minimal pilots

Date: 2026-12-30
Protocol frozen before runs: `docs/evidence/crazy-ideas/protocol.json`.

## 1. Self-invented operator accepted only for future-learning savings

- Tested 43 candidate operators derived from generic DSL primitives.
- Target: synthesize a quadratic sequence program within a 15,000-candidate budget using each candidate as a reusable callable.
- Baseline without helper: `search_budget_exhausted` at 15,000 candidates.
- Result: **no candidate operator produced a verified quadratic program** within budget; none could be accepted under the future-cost criterion.
- Wall: 11.1 s.
- Result: negative.

## 2. Dreamer/Skeptic self-generated curriculum

- Small fixed TinyCodeModel; 400 updates per arm, 4 rounds; fixed curriculum vs selecting high-loss tasks generated from the task world.
- Development accuracy: fixed `0.0495`, dreamer `0.0495`; gain `0.000`.
- Wall: 15.4 s.
- Result: negative; the generated curriculum did not improve held-out accuracy over the fixed stream.

## 3. Evolution of a local plasticity rule

- Population 12, 10 generations; local reward/error Hebbian-style update with evolved output/hidden learning rates and decay; compared with backprop on fresh linear-function episodes.
- Evolution-task MSE: `0.0005`; backprop on same evolution tasks `0.208` (the local rule was unstable/misconfigured under the fixed episode setup).
- Held-out local-rule MSE: `6.84e15`; held-out backprop MSE: `0.199`; the evolved local rule diverged on unseen episodes.
- Wall: 6.9 s.
- Result: negative.

## Summary

None of the three speculative mechanisms met its predeclared promising threshold under the minimal pilots. No budget expansion or follow-up tuning was performed. The artifacts are retained as negative evidence.
