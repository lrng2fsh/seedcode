# Adaptive neural graph — M4.3 specification: representation and rule generalization

Date: 2026-12-30
Status: specification and development-pilot plan. No graph growth, U1–U4, M5, or `main` merge. Preserve all historical M4.1/M4.2 evidence and negative results.

## Objective
Distinguish memorization, copying, rule recognition, rule execution, and held-out generalization using the existing approximately 117K fixed TinyCodeModel and M4.2 training infrastructure. Reuse existing V3 action grammar and V4 plan/skill infrastructure rather than creating a new learning engine.

## Benchmark requirements
- Pattern tasks use partial periods, variable phase offsets, unseen symbols and adversarial cases where first-character, last-character and majority copying fail. Independent deterministic solvers verify every answer.
- Sequence tasks cover five evaluation regimes: interpolation, unseen operands, unseen step sizes, extrapolation, and unseen rule composition (quadratic rules absent from training). Each answer is verified by an independent solver.
- Deterministic shortcut baselines are evaluated separately: first-character copying, last-value copying, majority answer and nearest-neighbor prompt memorization.
- Four sequence representations are compared:
  - A: direct answer prediction;
  - B: supervised intermediate reasoning (rule/step field plus answer field);
  - C: structured prefix action prediction using existing V3 `Grammar`/`ActionTokenizer`;
  - D: learned postfix skill plan using existing V4 `Plan`/`HierarchyTokenizer`, with deterministic execution.
- Numeric representation ablations: character rendering, explicit digit-token rendering (`d1 d7`) and place-value rendering (`h0t1u7`).
- For C/D, neural-only exact action/plan accuracy is reported separately from tool-assisted answer accuracy after deterministic IR compilation/execution. Deterministic executor capability is never attributed to neural learning.

## Development pilots and confirmation
- Development pilots use fresh M4.3 seeds and development-only configuration selection. All views use the same fixed 117K model family, 1,000-step cap, batch size 16, context length 192 and a binding shared parameter-token cap (`350,000,000,000` maximum) to keep training budgets comparable; exact tokens/FLOPs/wall/memory are recorded.
- The confirmation protocol uses fresh independent train/development/audit/final seeds frozen before evaluation. Do not execute confirmation audit/final evaluation until independent review.
- Preserve all negative or weak results and report failure examples.

## M4.1 arithmetic defect implication
The M4.1 arithmetic generator defect (independent `randint` calls for prompt and answer in multiplication tasks) was found during M4.2 solver verification and corrected in code. Historical M4.1 evidence is preserved unchanged and remains the auditable record of that run; its arithmetic results must be interpreted with this generator-defect caveat. M4.2/M4.3 task verification uses independent solvers to prevent silent answer mismatches.

## Deliverables
- Deterministic benchmark/verifier, shortcut baselines and representation views under `seedcode/experiments/adaptive_graph/m43/`.
- Tests covering solver correctness, pattern anti-copy properties, representation reference execution, baseline evaluation, smoke training and protocol freeze.
- Development-pilot compact JSON evidence and findings under `docs/evidence/adaptive-neural-graph-m4.3/`.
- Frozen confirmation protocol JSON recorded but not executed.
- Progress report with commands, environment, stop reasons, costs, limitations and implications.
