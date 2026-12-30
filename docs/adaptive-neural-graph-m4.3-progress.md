# Adaptive neural graph — M4.3 progress and handoff

Status: M4.3 diagnostic benchmark implemented, development pilots executed, and fresh confirmation protocol frozen but **not executed**. Historical M4.1/M4.2 evidence and negative results are preserved. No graph growth, U1–U4, M5, or `main` merge work was added.

Read [M4.3 specification](adaptive-neural-graph-m4.3-spec.md) and compact evidence in [docs/evidence/adaptive-neural-graph-m4.3/](evidence/adaptive-neural-graph-m4.3/findings.md).

## Environment and commands

- Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, NVIDIA GeForce GTX 1060 6 GB.
- Implementation: `seedcode/experiments/adaptive_graph/m43/`; tests: `tests/test_adaptive_graph_m43.py`.
- Development workspace: `outputs/m4.3-dev-pilots` (checkpoints remain local and uncommitted).
- Development pilot runner: `run_development_pilots(...)` with device `cuda`, `steps=1000`, `max_parameter_tokens=350_000_000_000`.
- Confirmation protocol frozen via `freeze_confirmation_protocol(...)`; no confirmation training or audit/final evaluation run.
- Test evidence: focused M4.3 tests passed; full regression suite: `247 passed in 105.08s`.

## Completed work

- [x] **Benchmark correction and generation:** pattern tasks use partial periods, variable offsets, unseen symbols and adversarial copying-failure constraints. Sequence tasks separate interpolation, unseen operands, unseen step sizes, extrapolation and unseen quadratic rule composition.
- [x] **Independent solver verification:** `592/592` development-workspace tasks and `832/832` fresh confirmation tasks solved correctly by deterministic solvers.
- [x] **Deterministic shortcut baselines:** first-character copy `0.0000`, last-value copy `0.0000`, majority answer `0.0625`, nearest-neighbor memorization `0.2216` overall on development.
- [x] **Four sequence representations using existing infrastructure:** A direct answer, B supervised reasoning, C V3 `Grammar`/`ActionTokenizer` structured prefix actions, D V4 `Plan`/`HierarchyTokenizer` learned plan plus deterministic execution.
- [x] **Numeric representation ablations:** character rendering, explicit digit tokens (`d1 d7`) and place-value rendering (`h0t1u7`).
- [x] **Neural-only vs tool-assisted separation:** reported independently; in pilots both matched because only exact action/plan streams succeeded.
- [x] **Matched-ish compute budget:** all views trained with the same shared binding cap of 350B parameter tokens (908–972 steps on the ~117K fixed architecture); exact cost fields recorded.
- [x] **Development-only selection:** selected pattern `pattern_direct` and sequence `C_v3_structured_actions` using development accuracy only.
- [x] **Fresh confirmation protocol frozen before evaluation:** `confirmation_protocol.json`, manifest SHA256 `7fa2592833bea4537ec77b79d2c34ecbca729cdcfa3d34b12fa1dfd5270ae97e`, seeds train/development/audit/final `20290401/20290402/20290403/20290404`.
- [ ] **Full confirmation experiment:** intentionally not executed; awaiting independent review.

## Development pilot summary

| View | Dev accuracy | Neural-only exact | Tool-assisted | Steps | Main regime pattern |
|---|---:|---:|---:|---:|---|
| pattern_direct | 0.6667 | 0.6667 | 0.6667 | 972 | seen partial/offset/adversarial 0.83–0.96; unseen symbols 0 |
| A direct answer | 0.0500 | 0.0500 | 0.0500 | 972 | interpolation 0.188, unseen generalization near 0 |
| B supervised reasoning | 0.0000 | 0.0000 | 0.0000 | 972 | all 0 |
| C V3 structured actions | 0.6000 | 0.6000 | 0.6000 | 909 | interpolation/unseen operands/unseen steps 1.0; extrapolation/quadratic 0 |
| D V4 plan skill selection | 0.4250 | 0.4250 | 0.4250 | 908 | interpolation/unseen steps 1.0; unseen operands 0.125; extrapolation/quadratic 0 |
| numeric_char | 0.0500 | 0.0500 | 0.0500 | 972 | interpolation 0.188 |
| numeric_digit | 0.0250 | 0.0250 | 0.0250 | 972 | interpolation 0.125 |
| numeric_place_value | 0.0500 | 0.0500 | 0.0500 | 972 | interpolation 0.188 |

Cost ranges: view wall `11.8–16.4 s`, parameter tokens `350.08B–350.29B`, peak CUDA `81.3–83.4 MB`, process memory ~`1,910 MB`. Full details are in each pilot JSON and `pilots_summary.json`.

## Interpretation and limitations

- The pattern shortcut weakness is addressed: first-character and last-value copying score zero, majority and nearest-neighbor are far below the learned pattern view, and adversarial cases fail copying by construction. However, unseen-symbol pattern generalization remained zero.
- Structured action/plan representations (C/D) demonstrate better rule transfer on unseen operand magnitudes and step sizes than direct/neural-reasoning/numeric views, but all views failed length extrapolation and unseen quadratic composition. Neural-only equals tool-assisted in this pilot, so executor logic did not rescue partial plans.
- Numeric representation ablations did not show an advantage for digit or place-value renderings in this small pilot.
- Pilots are single-seed, synthetic, and small; they are not confirmation evidence. The frozen confirmation protocol has not been run.

## M4.1 arithmetic-defect implications

The M4.1 arithmetic generator defect was discovered during M4.2 solver verification: multiplication prompts and answers used independent random draws, so some frozen M4.1 arithmetic targets were not consistent with their prompts. M4.1 evidence is preserved unchanged and must be interpreted with that caveat; no retrospective rewrite of M4.1 evidence was performed. M4.2/M4.3 now validate generated answers via independent solvers (M4.3: all 592 pilot tasks and 832 confirmation tasks verified).

## Next action

Review the M4.3 benchmark, pilot results, and frozen confirmation protocol. Do not run confirmation audit/final evaluation, tune on confirmation data, start graph growth/M5/U1–U4, or merge `main` without approval.
