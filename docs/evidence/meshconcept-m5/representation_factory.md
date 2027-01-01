# Representation and Concept Factory Specification

## Candidate representations

| Candidate | Construction | Parameters/storage | Selection role |
|---|---|---|---|
| `symbolic` | Executable M4 hypothesis (`symbolic_concept.py`) or typed M5 expression AST | 0 learned parameters; storage from expression spec | Preferred when accuracy within 2pp of best candidate |
| `compositional` | Compiled DAG of primitive child concepts (`compile_compositional_from_expression`) | 0 learned parameters; child specs stored | Required when M5 expression compiles; checks compositional execution |
| `neural` | Torch MLP (classification/regression), trained on public discovery rows only, early stopping, parameter cap 100,000 | Parameter count/FLOPs/steps/examples/seconds logged | Selected when symbolic inadequate/unavailable and neural best+cost eligible |
| `hybrid` | Symbolic core (discovered relation or least-squares/constant fallback) + residual MLP | Residual parameters; symbolic core metadata | Selected when symbolic+residual is accurate and preferred by MDL |

## Factory data protocol

- Inputs: `DiscoveryBundle` containing only public environment/schema, target/input
  variables, public external observations, public context descriptor and provenance.
- Split: 75% training / 25% held-out selection split (or explicit selection rows);
  final promotion validation uses a separate fresh isolated environment instance.
- Candidates are evaluated on the selection split for accuracy/RMSE/success/complexity/
  parameters/storage/training cost/latency/uncertainty/compatibility/transfer potential.
- Selection rule: eligible = within 2 percentage points of best validation accuracy;
  prefer symbolic among eligible when capability equivalent; else lowest MDL/Pareto cost.
  `pareto_front`, `mdl_scores`, `eligible_candidates`, `selection_margin` are recorded.
- Training history, example counts, model parameters, FLOPs, latency and artifact hashes
  are recorded and subject to `ResourceTracker` budgets.

## Formal Stage C results (16 scenarios across two confirmation families)

- Candidate types constructed: `symbolic`, `neural`, `hybrid` (compositional in M5
  compositional stage separately).
- Selected representation counts: `SYMBOLIC 10`, `HYBRID 4`, `NEURAL 2`.
- **Max automatic gap to best fixed representation on any scenario: 0.017466** (threshold
  0.02; Gate C passed). Mean gap tiny. Per-scenario data in
  `confirmation_results.json` → `gates.gate_c_representation_reliability.per_scenario`.
- Fixed-arm aggregate on same fresh validation rows:
  - symbolic: 10 applicable, success 1.0, mean accuracy 0.999982;
  - hybrid: 16 applicable, success 0.75, mean accuracy 0.837371;
  - neural: 16 applicable, success 0.3125, mean accuracy 0.778724;
  - automatic selection: 16 applicable, success 0.75, mean accuracy 0.871349.
- **Honest interpretation:** fixed symbolic is applicable only to the 10 in-language
  scenarios where it is near-exact; it is unavailable for noisy/outside-language cases
  where automatic selection uses hybrid/neural. Automatic selection matches the best
  applicable fixed arm within 2pp per scenario rather than beating symbolic on
  symbolic-solvable tasks. Full cost/complexity data per candidate are in
  `representation_comparison.json` and `raw_stages/*_stage_c.json`.
