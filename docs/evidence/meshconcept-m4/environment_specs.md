# M4 Environment Specifications

All hidden worlds live only in the isolated worker/evaluator.  The agent receives only
the public interface and external observations.  Scenario specs are deterministic
functions of `(environment, scenario_seed)`; development, audit and the two confirmation
seed families are disjoint.

## 1. Categorical structural-causal world (`categorical`)

- **Public schema:** 8 generic variables `v0..v7`, categorical values `{0,1,2,3}`; all
  manipulable and observed.  No variable is labelled as response/target or relevant.
- **Initial passive batch:** 24 observations (reset returns them; not counted as active
  experiments).
- **Active budget:** 240 experiments (default).
- **Hidden dynamics:** a set of relations chosen from atomic / conjunction-gated /
  switch templates over a declared unary primitive bank, plus special hidden variants:
  - in-language single relation (atomic, conjunction, switch);
  - composition chain (two relations, one endogenous variable feeds another);
  - multiple independent relations;
  - misleading passive correlation (two exogenous variables correlated in passive
    sampling only; interventions break the correlation);
  - outside-language expressions (ternary mod-4 / parity mix / bilinear mod-4 not
    expressible by the supplied templates);
  - unidentifiable latent-context mixture (per-query unobserved switch between two
    in-language relations on the same target);
  - changing conditions (regime switch at a hidden experiment count);
  - no relationship (all variables exogenous random).
- **Interventions:** standard do-intervention.  Intervened target is fixed (incoming
  equation cut).  Non-intervened endogenous variables are computed in relation order.
  Un-intervened exogenous variables are sampled uniformly (or correlated in misleading
  passive sampling).  Repeated identical full-control intervention therefore returns a
  deterministic value for a deterministic endogenous target, random values for an
  exogenous target, and possibly varying values for stochastic latent targets.

## 2. Continuous input/output world (`numerical`)

- **Public schema:** 6 continuous inputs `x0..x5` in `[-2,2]` (manipulable), 2 continuous
  observed outputs `y0,y1`.
- **Initial passive batch:** 28 observations.
- **Active budget:** 200 experiments.
- **Hidden in-language relationships:** linear (1–2 inputs), quadratic, threshold-ReLU
  (threshold on a hidden grid), bilinear interaction, tanh saturation, conditional
  linear (two branches split by a context threshold), plus misleading passive input
  correlation. Non-active output is a hidden constant.
- **Abstention variants:** outside-language trigonometric/rational expressions;
  latent mixture of two continuous relations (unidentifiable); regime change at a hidden
  experiment count; no relation (constant outputs).
- **Interventions:** setting any subset of inputs; outputs are recomputed deterministically
  (unless the hidden stochastic variant is selected).

## 3. Minimal 1-D physics world (`physics`)

- **Public schema:** 2 continuous generic inputs `x0,x1` (bounds `[-12,12]`, `[-6,6]`)
  and response `y0`; the mapping to applied force / initial velocity is hidden and both
  role assignments are searched by the generic continuous hypothesis language.
- **Hidden parameters:** mass `m`, friction coefficient `mu`, gravity `g`.
- **Dynamics:** Coulomb friction block:
  - moving block (`|v| > eps`): `a = (F - mu*m*g*sign(v)) / m`;
  - at rest (`|v| <= eps`): `a = 0` if `|F| <= mu*m*g`, else
    `a = (F - mu*m*g*sign(F)) / m`.
- **Initial structured support:** passive batch includes zero-velocity and near-static
  force points as well as uniform samples so static friction is identifiable.
- **Budget:** 200 experiments.
- **Identifiability:** acceleration observations identify `m` and the product `mu*g`,
  not `mu` and `g` separately; reported as an equivalence class.  Physics is reported
  separately from the categorical/numerical gates.

## 4. Stochastic/uncertain variants

The hidden generator can attach:
- passive baseline correlations (misleading observational association broken by
  intervention);
- latent relation sets (unobserved per-query mixture);
- change-point regimes (deterministic step change in the relation);
- optional observation noise helpers (`stochastic.py`) used by hidden generation for
  uncertain diagnostics.

The agent's protocol for these: repeated identical controlled actions separate
deterministic drift (CHANGING_CONDITIONS) from per-query nondeterminism (UNIDENTIFIABLE);
outside-language deterministic structure is detected after search exhaustion and never
converted into a false validated rule.

## 5. Isolation and leakage contract

- Worker command whitelist in normal mode: `init` (launch), `describe`, `reset`,
  `experiment`, `close`. Evaluator-only `ground_truth` / `true_values` require a
  separate `--evaluator` launch used only by the evaluator/oracle.
- Public describe includes only schema/variables/bounds/manipulable/budget/initial count.
  Hidden spec keys (relations, latent sets, regime, level parameters, ground truth) are
  never emitted.
- Invalid requests/budget errors return generic public errors.
- Agent modules may import only public M4 modules and `environments.isolation`.
