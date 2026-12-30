# M4.3 representation and rule-generalization development pilots — findings

Date: 2026-12-30
Branch: `research/adaptive-neural-graph`
Environment: Windows 10, `.venv`, Python 3.12.0, PyTorch 2.7.1+cu118, NVIDIA GeForce GTX 1060 6 GB.
Workspace: `outputs/m4.3-dev-pilots` (checkpoints local and uncommitted; compact JSON reports in this directory).
Scope: development pilots only. Fresh confirmation protocol frozen; **confirmation audit/final evaluation not executed** pending independent review.

## Benchmark and verification

- Solver verification: independent deterministic solvers passed all `592/592` generated M4.3 tasks across train/development/audit/final splits and all pattern/sequence regimes.
- Pattern tasks use partial periods, variable phase offsets, unseen symbols (`ghijkl` absent from training patterns) and adversarial instances where first-character, last-character and majority copying fail by construction.
- Sequence regimes separate interpolation, unseen operands, unseen step sizes, length extrapolation, and unseen quadratic rule composition.
- Development shortcut baselines (176 development tasks):
  - first-character copy overall `0.0000` (pattern `0.0000`, sequence `0.0000`);
  - last-value copy overall `0.0000` (pattern `0.0000`, sequence `0.0000`);
  - majority answer overall `0.0625` (pattern `0.1042`, sequence `0.0125`);
  - nearest-neighbor prompt memorization overall `0.2216` (pattern `0.3542`, sequence `0.0625`).

## Development pilot results

All sequence views used the same ~117K fixed TinyCodeModel family (117,312–125,504 parameters due to tokenizer vocabulary), seed 52, batch 16, context length 192, and a shared binding cap of 350B parameter tokens (908–972 optimizer steps). Development-only selection used development accuracy; no audit/final tuning.

| View | Dev acc | Neural-only exact | Tool-assisted | Steps | Dev by regime |
|---|---:|---:|---:|---:|---|
| pattern_direct | 0.6667 | 0.6667 | 0.6667 | 972 | partial 0.875; offset 0.833; unseen symbol 0.000; adversarial 0.958 |
| A direct answer | 0.0500 | 0.0500 | 0.0500 | 972 | interp 0.188; unseen operands 0; unseen step 0; extrap 0; quadratic 0.062 |
| B supervised reasoning | 0.0000 | 0.0000 | 0.0000 | 972 | all regimes 0 |
| C V3 structured actions | 0.6000 | 0.6000 | 0.6000 | 909 | interp 1.0; unseen operands 1.0; unseen step 1.0; extrap 0; quadratic 0 |
| D V4 plan skill selection | 0.4250 | 0.4250 | 0.4250 | 908 | interp 1.0; unseen operands 0.125; unseen step 1.0; extrap 0; quadratic 0 |
| numeric_char | 0.0500 | 0.0500 | 0.0500 | 972 | interp 0.188; extrap 0; quadratic 0.062 |
| numeric_digit | 0.0250 | 0.0250 | 0.0250 | 972 | interp 0.125; all others 0 |
| numeric_place_value | 0.0500 | 0.0500 | 0.0500 | 972 | interp 0.188; extrap 0.062; others 0 |

- Neural-only and tool-assisted accuracy were identical in these pilots: the structured views only succeeded when they emitted the exact reference action/plan; deterministic execution did not add answers beyond neural exactness. Tool assistance is reported separately and not attributed to learning.
- C (structured V3 action grammar) was strongest on sequence generalization to unseen operand magnitudes and unseen step sizes (`1.0`), but failed length extrapolation and unseen quadratic rules. D selected a postfix V4 plan and also solved interpolation/unseen steps (`1.0`) but had lower unseen-operand execution (`0.125`).
- Direct answer, supervised reasoning and all numeric tokenization ablations were weak. Digit and place-value renderings did not improve over character rendering in this small pilot.
- Pattern learning improved over copying baselines on seen-symbol partial/offset/adversarial patterns (`0.833–0.958`) but completely failed unseen-symbol patterns (`0.000`).

## Representative failures

- Pattern direct: `PATTERN: aeadaea -> NEXT: ` expected `d`, generated `f\n`.
- C actions on extrapolation: prompt `# SEQ: 3 8 13 18 23 28 33 38 43 -> NEXT` generated the short-context action sequence `@add;@n4;@sub;@n4;@n3;`, which executes to a value inconsistent with the longer sequence.
- D plan on unseen operands: generated `@plan;@n4;@n4;@n4;@n3;@sub;@add;@add;`, mis-executing relative to the target answer.

## Compute and cost

- Every view used the binding shared parameter-token cap: `350.08B–350.29B` parameter tokens. Total view wall time was `11.8–16.4 s`, peak CUDA memory `81.3–83.4 MB`, process memory about `1,910 MB`.
- Exact tokens, attention-aware FLOP proxy, wall time and memory are retained in each pilot JSON.

## Frozen confirmation protocol and executed result

- Protocol file: `confirmation_protocol.json`, manifest SHA256 `7fa2592833bea4537ec77b79d2c34ecbca729cdcfa3d34b12fa1dfd5270ae97e`.
- Development-selected configuration: pattern `pattern_direct`; sequence `C_v3_structured_actions`; fixed 117K, 1,000-step cap, shared 350B parameter-token cap, seed 52.
- Fresh confirmation split seeds: train `20290401`, development `20290402`, audit `20290403`, final `20290404`; all `832` confirmation tasks were solver-verified during protocol construction and execution.
- The frozen protocol was executed without tuning: pattern direct scored `0.75` development, `0.75` audit, `0.75` final; C V3 structured actions scored `0.60` development, `0.60` audit, `0.60` final. Pattern regimes were partial `1.0`, variable offset `1.0`, adversarial `1.0`, unseen symbol `0.0`; sequence regimes were interpolation `1.0`, unseen operands `1.0`, unseen step sizes `1.0`, extrapolation `0.0`, unseen quadratic composition `0.0` on audit and final.
- Neural-only exact and tool-assisted accuracy were identical (`0.75` and `0.60`); deterministic execution did not recover any partial structured prediction.
- **Shortcut review:** C's linear action target is a trivial positional template. Across the 24 confirmation training sequences there was exactly one unique training target (`@add;@n4;@sub;@n4;@n3;`), and a majority-target template baseline alone scores `0.60` on development, matching the model's full confirmation accuracy. The model learned to emit a constant slot-referencing plan, not independent neural answer generation. The pattern direct targets have 6 unique values out of 64 training examples and a majority-template baseline of `0.1797`; the pattern result is therefore not explained by a constant answer template, although unseen-symbol generalization remains zero.
- Confirmation evidence is in `confirmation_result.json`; source confirmation run workspace is `outputs/m4.3-confirmation` (checkpoints not committed).

## M4.1 arithmetic-defect implication

The historical M4.1 arithmetic generator issue (separate `randint` calls for prompt and answer in multiplication generation) was found and fixed during M4.2 solver verification. The frozen M4.1 evidence is preserved unchanged; its arithmetic observations must be read with that generator-defect caveat. M4.3 uses independent deterministic solvers to verify every generated answer and rejects solver mismatches.

## Limitations

- These are small development pilots on synthetic tasks (single seed, one selected configuration per family); they are not confirmation results.
- Direct, reasoning and numeric views were far below the intended learnability ceiling, so their near-floor differences are not stable effect estimates.
- No graph growth or adaptive architecture was tested. Preserve these mixed/negative findings and do not promote claims without the frozen confirmation and independent review.
