# C2 — Compositional Knowledge Discovery specification

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Status: minimal CPU development pilot completed, **failed predeclared thresholds and stopped early**. C1 corrections completed. All historical evidence preserved. No neural training, graph growth, large-scale experiment or `main` merge.

## Objective

Test whether SeedCode can construct reusable executable procedures from generic primitives and reuse discovered procedures to acquire more complex knowledge. C1 predefined rule selection is not evidence of synthesis and is treated as baseline A only.

## C1 corrections

- Disjoint discovery/verification teaching split enforced after overlap filtering.
- Conflicting admissible periodic predictions and ambiguous tasks explicitly abstain.
- Rule serialization includes executable semantics/constraints, and restored rules are executed and checked.
- Evaluator remains source of independent task labels/solvers.

## C2 minimal DSL and synthesis

- Typed expression evaluator supports integer leaves (`last`, `prev`, `third`, constants), indexing-derived access, arithmetic (`add`, `sub`, `mul`), comparison (`lt`), conditional (`if`) and bounded window iteration (`window_sum`).
- No complete periodic/linear/quadratic solver is available in the DSL or discovery module; task solvers are only in `c2_evaluator.py`.
- Synthesis is bottom-up enumerative search over candidate expressions with observational-equivalence deduplication and a strict candidate/time/size budget. Successful programs are verified on disjoint teaching/verification examples and serialized as JSON ASTs.
- Reuse mode passes previously discovered programs/subexpressions as callable library primitives.

## Comparison

- **A:** C1 predefined periodic rule selection.
- **B:** primitive-based program synthesis without reuse.
- **C:** primitive-based synthesis with reuse of previously discovered procedures.
- Fresh CPU benchmark: pattern, linear, quadratic, composition tasks plus ambiguous/insufficient inputs and unsupported inconsistent teaching set.

## Predeclared thresholds / stop rule

- Max AST size: `9`.
- Max candidate programs per synthesis: `50,000`.
- Time budget per family synthesis: `20 s`.
- Held-out solvable accuracy required: `>= 0.90`.
- Ambiguous/unsupported correct abstention required: `>= 0.95`.
- Reuse benefit required: C succeeds where B fails or uses strictly fewer candidate evaluations.
- Stop if primitive synthesis fails basic linear discovery; do not expand search indefinitely.
