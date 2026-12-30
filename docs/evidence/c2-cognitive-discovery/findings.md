# C2 compositional knowledge discovery — findings

Date: 2026-12-30

## Result

The minimal primitive-based synthesizer learned executable linear and composition programs from generic DSL primitives, but failed the predeclared pilot thresholds: held-out solvable accuracy was `0.500` (required `>= 0.90`), and reuse of discovered procedures did not produce a demonstrated search benefit. The pilot therefore stopped rather than extending search budgets.

- **A C1 predefined selection:** solvable accuracy `0.250`, ambiguous abstention `0.000`; C1 selects a predefined periodic schema and is not synthesis.
- **B primitive synthesis:** linear verified (`200` evaluated candidates, AST size 3), composition verified (`5,352` candidates, AST size 5); pattern and quadratic exhausted the `50,000` candidate budget. Held-out solvable accuracy `0.500`; ambiguous abstention `1.000`.
- **C synthesis with reuse:** linear verified with `200` candidates, composition with `6,766`; pattern and quadratic still exhausted `50,000`. Held-out accuracy `0.500`; ambiguous abstention `1.000`. Reuse benefit not demonstrated (more, not fewer, candidates for composition; quadratic unsolved).
- Unsupported/inconsistent teaching examples returned no verified program, but only because search budget exhausted (`50,000` candidates), not via an early inconsistency proof.

## Integrity corrections carried into C2

- C1 teaching/verification split is disjoint after filtering.
- Conflicting admissible periodic predictions now produce explicit ambiguity abstention.
- Rule JSON serialization includes executable semantics/constraints and restored rules are executed faithfully.
- C2 DSL contains no task-specific periodic/linear/quadratic solvers; independent task solvers live only in `c2_evaluator.py`.

## Interpretation

Generic enumeration over a small expression grammar is feasible on CPU, but the current AST size and search space do not reach higher-order relationships such as quadratic second differences or numeric pattern abstraction. Previously discovered helper expressions did not align with the subexpressions needed for the harder quadratic task. A later C3 would need richer abstraction/reuse (e.g., learned library functions with cost-aware compression or typed recursion/iteration), not just a larger brute-force budget.
