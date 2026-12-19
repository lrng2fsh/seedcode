# V4: Hierarchical skill-plan learning

V3's CPU and GTX 1060 experiments favored fixed prefix generation on the original independent functional suite (16/48 and 14/48 respectively), but all arms solved 0/72 withheld compositions. The two configurations have different model/data budgets and audit seeds; these are exploratory independent runs, not a hardware-controlled comparison.

V4 tests a bounded learned **postorder skill plan**. For example, to add 5 and then multiply by 3, the model can output argument slot, number slot, addition, second number slot, multiplication. Each operation consumes stack operands and leaves an intermediate result usable as an operand by subsequent operations. The model predicts the mode, every operation, and every operand; the runtime only enforces stack feasibility, lexical slots and limits, then compiles the resulting expression. For scoped reductions (e.g. filtered list sum), a learned tree-mode choice retains V3's prefix representation. The runtime does not recognize instructions or choose a solution.

## Matched experiment

| Arm | Data | Representation | Scheduling |
|---|---|---|---|
| v3-fixed | Original 2,214 references | V3 prefix | Uniform |
| v3-mixed | Original + 1,200 procedural | V3 prefix | Uniform |
| plan | Same mixed corpus | Learned plan/tree mode | Uniform |
| plan-feedback | Same mixed corpus | Learned plan/tree mode | Bounded trace-informed reweighting |

All arms use shared expanded vocabulary, shape, paired initialization, optimizer, padded context, batch size, update count, and selection schedule. The V3-style arms are matched controls, not byte-identical replays of the previous protocol. The two mixed plan arms learn the same target labels. The primitive registry is fixed and persisted in skill-memory.json. It is not an automatically discovered skill library. Each seed/arm also persists its training-probe observations, tied to last.pt, in a separate skill-memory.json; this is scientific memory, not a retrieval system or a promoted policy.

At each scheduled checkpoint, all arms run the same eight training-only procedural probes (primitive/compound). The plan arms additionally score intermediate expressions against verified reference intermediate expressions on training inputs with the restricted interpreter. Missing/extra operations reduce the trace score; the final-output score is separate. Only plan-feedback uses the mean of trace correctness and final case correctness to reweight later sampling. Weights are bounded [1,2] for both procedural pools; original sampling weight remains 1. This is execution-informed supervised sampling, not RL. The model does not receive intermediate numeric values at inference: it constructs a plan, and the restricted evaluator executes the compiled expression. No audit labels or output are used for selection, feedback, or memory.

Both validation-loss and development-functional best checkpoints are retained; primary is functional-best for all arms. Selection uses the same held-in-structure development data as V3 (solved count, then partial cases, then loss). All training and selection end before a fresh audit seed is drawn. Three suites are evaluated on frozen initial, loss-best, and functional-best models:

- Original four-family independent exam (16 tasks by default).
- V3 held-out ordered operator pairs, fresh numbers/cases (24 tasks).
- New depth-three scalar composition, fresh numbers/cases and triples containing an excluded ordered pair (24 tasks).

The original and pair qualification requirements remain; depth-three also must reach 25% per qualifying seed. At least two-thirds of a minimum three seeds must qualify. No policy is promoted even if the screen passes. Audit tasks are versioned and their fingerprints stored. Shared task suites across seeds mean aggregated totals are model-task outcomes, not independent task samples. Training work is matched by parameter × padded input tokens, not exact FLOPs; generation and trace evaluation work and wall seconds can differ. No theorem of generalization or RSI follows from passing these narrow benchmarks.

## Run on Windows (GTX 1060)

Use your existing working CUDA-enabled PyTorch; do not change the driver or torch installation.

```powershell
git fetch origin
git switch seedcode/hierarchical-learning-v4
git pull
python -m pip install -e . --no-deps
python -m pytest -q
python -m seedcode.api.cli hierarchy --help
python -m seedcode.api.cli hierarchy --output outputs/v4-gpu --steps 400 --seeds 42 43 44 --hidden 128 --layers 4 --heads 4 --context 192 --batch-size 16 --log-every 100 --max-tokens 128 --device cuda
```

Use a fresh output folder; upload hierarchy.json for analysis. Per-arm task-level audit, composition, deep reports, weights and training-only skill memory remain in the output directory. `--audit-seed` is for replay, not tuning. `--require-qualified` exits 2 if no arm qualifies after writing evidence.


## Local CPU evidence (2026-12-19)

[Full aggregate report](evidence/hierarchical-v4/local-cpu.json) and [successful generations](evidence/hierarchical-v4/successes.json). Three paired seeds 42–44, CPU PyTorch 2.16.0+cpu, 123,456 parameters per model, 400 updates, hidden 64, two layers/heads, context 160, batch 8, generation cap 64. Post-freeze audit seed 1655390178. Primary functional-best results:

| Arm | Original audit | Withheld depth-two | Withheld depth-three |
|---|---:|---:|---:|
| V3 fixed-style | 6/48 | 0/72 | 0/72 |
| V3 mixed-style | 4/48 | 0/72 | 0/72 |
| Plan | 0/48 | 0/72 | 0/72 |
| Plan + trace feedback | 4/48 | 3/72 | 0/72 |

All initial models solved zero tasks on all three suites. Loss-best results on original audit: 4/48, 4/48, 1/48, 0/48 respectively; all loss-best checkpoints solved zero depth-two/depth-three tasks. All three successful held-out compositions were from seed 44's functional-best plan-feedback model (3/24), covering two reserved ordered pairs. E.g. for the product of the sum of x and 175 and 142, it predicted the action sequence argument 0, number 0, add, number 1, multiply, yielding `(x + 175) * 142` and passing 12/12 cases. The other two successes used the same multiply-add pair with new numbers and the add-negate pair with a renamed variable. This is a narrow held-out transfer signal, not robust generalization: two seeds solved none, no depth-three task was solved, and primary original-audit performance did not improve over matched V3-fixed. No candidate qualified or was promoted. The observed cross-arm difference is exploratory, not statistically established. Do not tune against these audited prompts; repeat on fresh seeds and tasks.

Local regression suite: 175 passed (one third-party pytest deprecation warning). GPU validation pending. The V4 registry and observations are fixed primitives plus scientific evidence, not an autonomous learned skill retrieval or discovery system.
