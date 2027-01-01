# Neural vs Symbolic vs Hybrid Comparison

## Design

- **Symbolic** concepts are exact executable M4 hypotheses or typed M5 expressions.
  They have zero learned parameters, deterministic behavior and high transfer potential.
- **Neural** concepts are small MLPs (hidden_dim 16, 2 layers, 50 steps default in frozen
  protocol, early stopping, parameter cap 100,000) trained from public discovery rows.
  They are considered when symbolic candidates are absent/inadequate (noisy numerical
  observations, outside-symbolic-language deterministic relationships).
- **Hybrid** concepts add a neural residual to a symbolic core (or a simple least-squares/
  constant fallback core when no exact symbolic rule exists). For classification they use
  confident neural correction with symbolic fallback; for regression they add predicted
  residual to the symbolic core.

## Formal evidence

### Stage C representation comparison (16 scenarios, fresh independent validation rows)

| Arm | Applicable scenarios | Success rate | Mean accuracy | Notes |
|---|---:|---:|---:|---|
| Symbolic fixed | 10 | 1.00 | 0.999982 | in-language categorical/numerical/physics cases only |
| Neural fixed | 16 | 0.3125 | 0.778724 | includes noisy/outside-language where success threshold not met |
| Hybrid fixed | 16 | 0.75 | 0.837371 | exact symbolic core helps in-language; residual adds noise on some approximate tasks |
| Automatic selection | 16 | 0.75 | 0.871349 | selected SYMBOLIC 10 / HYBRID 4 / NEURAL 2 |

- Max gap automatic vs best fixed on any scenario = 0.017466 (<= 0.02).
- No forced neural when unsupported: selected representation always valid/constructed;
  symbolic preferred when accuracy equivalent.
- On noisy linear observations, selection picks hybrid (`linear_noisy` scenario accuracy
  ~0.98 vs neural fixed lower) and downstream reuse succeeds under noise-aware tolerance.
- On numerical outside-symbolic-language relations, neural/hybrid approximations remain
  imperfect (accuracy ~0.6 on formal outside-language scenarios; promotions safely
  rejected; no false promotions). This is reported honestly rather than claimed as
  solved symbolic discovery.
- Across formal acquisition/Stage C, symbolic remained near-exact for all in-language
  relations; neural/hybrid value is concentrated in noisy/approximate/outside-language
  cases. Automatic selection is robust across both rather than replacing symbolic where
  symbolic works.

Stage C artifact: `representation_comparison.json`; raw per-family details:
`raw_stages/confirmation_*_stage_c.json`; gate summary:
`confirmation_results.json`.
