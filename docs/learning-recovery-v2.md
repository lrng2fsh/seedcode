# Learning recovery V2

**Experimental, not merged or promoted.** Builds on the calibration branch. V1 GPU evidence: six 1,000-step runs on GTX 1060 / CUDA 11.8, 822,400 parameters, 0/96 solved held-out tasks, 89 syntax errors. The selected development report had all 12 outputs hit 128 characters with 58–87 newlines each. Training loss approached zero while validation loss worsened. V1's synthetic list comprehensions were also outside the restricted interpreter's supported subset. These are reasons to isolate failure mechanisms, not evidence that RSI is impossible.

## Milestones

1. **Recovery sanity:** explicit BOS, EOS, PAD, and UNK; completion-only loss including EOS, masked padding. A four-function in-sample memorization gate verifies free-running exact generation and learned EOS. Never considered held-out capability. Bounded greedy generation does not shift past the model context; output is not repaired or grammar-filtered. Records EOS, context/token cap, unsupported prompt, invalid token.
2. **Tokenization:** reversible fixed character and code-aware lexical-piece tokenizers. Both preserve the text, individual digits and exact whitespace; fixed vocabulary includes both sets of pieces so parameters and softmax dimension match. The code-aware mode is a simple hand-built lexical baseline, not a full Python lexer or pretrained BPE. Invalid output tokens are explicit failures.
3. **Data:** deterministic original synthetic templates expanded from V1's 264 train examples to 2,094 unique prompts, 72 held-out development examples. A compact subset has 216 prompts. Every reference is parsed and evaluated against independent expected values using the existing restricted interpreter, including empty/boundary values. Loops replace unsupported comprehensions. Training/validation numeric constants and wording are disjoint; audit families are public and related, so this is deliberately narrow transfer, not broad coding ability. The synthetic corpus has paraphrase/template redundancy and is not a general code dataset.
4. **Controlled tests:** compare exactly one arm setting per experiment (see below), independent audits use the same fresh seed across all arms after all weights/decisions freeze. Existing interpreter, task generator, qualification thresholds, research judge and budgets remain unchanged. Best validation checkpoint is selected without consulting the audit; last checkpoint also retained. Optional patience stops after N validation checks without improvement. Fixed-step (patience=0) experiments match input positions, parameter count, and updates, not exact FLOPs or target-token counts. Loss is comparable within a tokenizer/objective; do not compare absolute cross-tokenizer or EOS/no-EOS losses as equivalent.

## Windows / existing GTX 1060 environment

Do not change the NVIDIA driver or reinstall PyTorch if the existing CUDA 11.8 virtual environment works. V2 uses the same PyTorch transformer and explicit CUDA device support. This milestone is tested on CPU in the development environment; physical GPU execution is still to be verified by the user.

```powershell
git fetch origin
git switch seedcode/learning-recovery-v2
git pull
python -m pip install -e .
python -m pytest -q
seedcode recover --output outputs/v2-gpu-memory --experiment memorize --steps 200 --seeds 42 43 44 --context 96 --batch-size 4 --max-tokens 64 --log-every 50 --device cuda --require-memorized
```

The memory run deliberately has no audit; it reports `memorized: true` only if all examples across all selected runs match exactly and stop at EOS. It always reports `qualified: false` because memorization is not generalization. Failure returns exit 2 with `--require-memorized`. Inspect the report before starting the next experiment.

```powershell
seedcode recover --output outputs/v2-gpu-tokenizer --experiment tokenizer --steps 1000 --seeds 42 43 44 --hidden 128 --layers 4 --heads 4 --context 192 --batch-size 16 --log-every 100 --max-tokens 128 --device cuda
```

This is a new configuration and independent audit; report results separately from the CPU screening configuration. Use a fresh output directory every time. No need to run all ablations on the GPU immediately.

## Ablations

| Experiment | Arm A | Arm B | Held fixed |
|---|---|---|---|
| memorize | char EOS | code-piece EOS | Four known examples; diagnostic only |
| termination | char without supervised EOS | char with supervised EOS | Dataset, architecture, selection |
| tokenizer | char EOS | code-piece EOS | Dataset, architecture dimensions, selection |
| data | compact 216 | expanded 2,094 | Code-piece EOS, steps, architecture |
| regularization | dropout 0 | dropout 0.1 | Expanded code-piece EOS, steps |
| selection | last checkpoint | best validation checkpoint | Expanded code-piece EOS, same training |

All comparisons except memory use the independent public functional examiner. A fresh audit seed is sampled after freezing both arms; an explicit `--audit-seed` is a reproducibility replay, not new evidence. Protocols record tokenizer, EOS supervision, context and token cap; a token cap does not imply equal decoded character budgets. Audits share a task suite within a comparison but differing decoding protocols must remain labeled. Early stopping is optional and off by default to preserve matched budgets. Use `--require-qualified` for a non-memory experiment if failure should produce exit 2; qualification is still a screen, not policy promotion. No research workflow is automatically invoked.

## Evidence

Each run writes `manifest.json`, `recovery.json`, per-arm tokenizer, initial/best/last checkpoints, training curves, development generations and (except memory) initial and selected-checkpoint audit reports. The manifest records dataset fingerprints and implementation hashes. Never tune against the independent audit cases; use the development examples and a fresh seed after changes. The current audit is public and relatively small; passing would still require a separately designed untouched benchmark and transfer to the original research pipeline before resuming RSI trials.

## Measured local results (2026-12-19)

CPU PyTorch 2.16.0+cpu, seeds 42–44, 64 hidden size, two layers/heads. All 130 regression tests passed; one dependency deprecation warning. The in-sample smoke experiment used 200 updates, batch 4, context 96, max 64 generated tokens. Both tokenizers exactly reproduced all four known functions and emitted EOS in every completion: 24/24 across six models. This is a working training/generation sanity check, **not held-out learning**.

The five ablations used 300 steps per arm/seed, batch 8, context 160, max 128 generated tokens, no early stopping. Each comparison used a fresh common suite within that comparison (different seeds across comparisons).

| Comparison | Mean audit syntax A / B | EOS stops A / B | Functional pass@1 A / B |
|---|---:|---:|---:|
| No supervised EOS / EOS | 0% / 12.5% | 0/48 / 48/48 | 0% / 0% |
| Char / code-piece | 8.3% / 41.7% | 48/48 / 48/48 | 0% / 0% |
| Compact / expanded | 22.9% / 43.8% | 48/48 / 48/48 | 0% / 0% |
| No dropout / dropout 0.1 | 50.0% / 18.8% | 48/48 / 48/48 | 0% / 0% |
| Last / best checkpoint | 50.0% / 50.0% | 48/48 / 48/48 | 0% / 0% |

EOS supervision directly resolved the run-on diagnostic in this bounded test: all 48 no-EOS completions reached context limit, while all supervised ones emitted EOS. Code-piece and expanded-data arms improved syntax in their paired comparisons, but did not establish correctness or statistical generalization. Dropout 0.1 was worse for syntax under this budget. Both checkpoint-selection arms selected step 300, so this comparison has no effective checkpoint contrast. Do not generalize any individual result across unlike suites. All selected development exact-match rates were zero on the generalization experiments. All 30 selected models failed the learning gate; 0/480 independent task outcomes across the five comparisons. No improvement in functional ability or RSI demonstrated.

Aggregate raw reports: [memory](evidence/recovery-v2/memory.json), [termination](evidence/recovery-v2/termination.json), [tokenizer](evidence/recovery-v2/tokenizer.json), [data](evidence/recovery-v2/data.json), [regularization](evidence/recovery-v2/regularization.json), [selection](evidence/recovery-v2/selection.json). These record individual audit metrics, stop counts, validation curves and selected steps, not full candidate generation. CI artifacts include the full generation reports.

Next: reproduce the memorization diagnostic on the physical GPU, then a larger independently seeded tokenizer experiment. If functional scores remain at zero, isolate number copying and instruction-to-operation transfer with development-only tests, rather than repeatedly training against the public exam families. Do not resume recursive research trials yet.
