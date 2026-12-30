# T2.1 development pilot — compact findings

Date: 2026-12-30

## Integrity checks

- Prompt overlap audit across pilot training (493 lessons), development (85 tasks), audit (72), and final (67) splits passed with zero exact and zero normalized overlaps after deterministic filtering.
- Fresh development diagnostics exclude previously submitted training examples by exact and normalized prompt digests.
- Independent evaluator isolation uses a separate process with protocol supplied on stdin and result returned on stdout; no evaluation protocol is persisted in the teacher workspace.
- Evaluator supports checkpoint-specific evaluation and retention delta against an earlier baseline checkpoint on the same task suite.
- All evaluated symbols are representable by the fixed tokenizer; the additional transfer suite uses `m–r` symbols absent from training and the standard `g–l` suite.

## Development pilot results

Branches started from identical preserved checkpoint `v000001`; every branch received exactly 1,000 optimizer updates (matched budget). Development suite size: 106 tasks. Baseline initial-checkpoint development accuracy was `0.0000`.

| Strategy | Dev exact accuracy | Pattern | Arithmetic | Sequence | Training memorization | Development gain over initial |
|---|---:|---:|---:|---:|---:|---:|
| fixed_curriculum_control | 0.0849 | 0.196 | 0.000 | 0.000 | 0.908 | 0.0849 |
| direct_examples | 0.1887 | 0.435 | 0.000 | 0.000 | 1.000 | 0.1887 |
| contrastive_examples | 0.2264 | 0.478 | 0.105 | 0.000 | 1.000 | 0.2264 |
| symbol_substitution | 0.3396 | 0.739 | 0.105 | 0.000 | 1.000 | 0.3396 |
| progressive_interleaved | 0.2736 | 0.630 | 0.000 | 0.000 | 1.000 | 0.2736 |

Deterministic shortcut baselines on the pattern/sequence development subset: first-character copy `0.000`, last-value copy `0.000`, majority `0.069`, nearest-neighbor `0.172`.

Compute-to-mastery: `null` for all families/strategies (no family reached the 0.80 threshold). All branches are retained, including unsuccessful ones; there were no rejected/discarded pilot branches.

## Transfer diagnosis

- The standard development diagnostic's unseen-symbol regime uses `g–l`, which was also the training alphabet for the symbol-substitution branch. That branch scored `1.000` on this regime, but scored `0.000` on the fresh `m–r` symbol-transfer suite. `progressive_interleaved` showed the same pattern (`1.000` on `g–l`, `0.000` on `m–r`).
- Therefore the apparent symbol-substitution advantage is **not evidence of transfer to unfamiliar symbols**. All strategies scored `0.000` on the dedicated `m–r` transfer suite; sequence interpolation on this fresh suite was also `0.000` for all branches.
- Training memorization reached 1.0 for most branches, while held-out development accuracy stayed between `0.085` and `0.340`, showing a large memorization/generalization gap.

## Frozen confirmation protocol

- Fresh confirmation protocol frozen but not executed: selected development strategy `symbol_substitution` (checkpoint `v000015`), baseline checkpoint `v000001`, fresh seeds `8301–8304` / evaluation seeds `8401–8413`.
- Confirmation audit/final evaluation is intentionally pending independent review; no confirmation data was used for selection.
- Teacher cost: `75.96 s` wall for T2.1 pilot construction/execution; exact coding-agent token/API cost unavailable in this harness. Cumulative student compute across preserved T2.0 + T2.1 workspace: 9,900 updates, 14.24T FLOP proxy, 1.79T parameter tokens, 101.0 s wall, 49.45 MB peak CUDA, 1,991 MB peak process memory.

## Limitations

- Single-seed, single-student development pilot with small heuristic lesson pools; not a controlled confirmation or A/B/C teacher-effectiveness result.
- The initial `g–l` overlap risk shows why symbol-substitution training and evaluation must use disjoint alphabets; the corrected `m–r` suite shows zero symbol transfer under this budget.
- Sequence/arithmetic transfer remains at or near zero; larger budgets or different representations may be needed, but were not pursued to avoid tuning until a favorable result appeared.
