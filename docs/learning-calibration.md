# Learning calibration (v1)

## Why
The first research round produced zero qualified discoveries and all examined models were at the functional score floor. Passing software tests is not evidence of learning or RSI. This milestone tests single-model learning before spending more compute on policy evolution. It builds on `seedcode/research-validation-v2` without changing the existing research judge, restricted interpreter, promotion, or rollback rules.

## Local execution

From an activated Python environment with SeedCode installed:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
seedcode calibrate --output outputs/calibration-cpu --device cpu --steps 180 --seeds 42 43 44 --hidden 64 --layers 2 --heads 2 --context 96 --batch-size 8 --max-tokens 64 --log-every 60
```

For CUDA, install a CUDA-enabled PyTorch wheel appropriate for the machine, verify `python -c "import torch; print(torch.cuda.is_available())"`, then use:

```powershell
seedcode calibrate --output outputs/calibration-gpu --device cuda --steps 1000 --seeds 42 43 44 --hidden 128 --layers 4 --heads 4 --context 128 --batch-size 16 --max-tokens 128
```

`--device auto` chooses CUDA if available, otherwise CPU. Explicit CUDA fails if unavailable; no silent fallback. Existing training configs also accept `training.device: cpu|cuda|auto`. A new output directory is mandatory. Existing research workspace provenance may differ with the new config field; use a new workspace rather than editing old manifests.

## Experimental design

- Same randomly initialized TinyCodeModel per seed, fixed ASCII tokenizer, AdamW, identical number of fixed-size input positions and parameter count, and equal update count for uniform and progressive arms. Progressive uses arithmetic first, then adds conditional tasks, then sequence tasks; uniform samples all levels throughout. Supervised target-token counts may differ and are reported; this is compute-proxy matching, not exact measured FLOPs.
- Original synthetic train and validation examples with disjoint instruction strings and numeric ranges. The completion objective masks prompt/padding tokens. Validation uses token-weighted completion loss; it is not the independent functional exam. The synthetic corpus is intentionally narrow and related semantic templates appear in both splits. It is not a general-code corpus.
- The existing restricted-Python exam runs on initialization and final weights, with a common fresh audit seed drawn **after** every checkpoint is frozen. No exam data enters training, validation, checkpoint selection, or the policy proposer. `--audit-seed` reproduces a prior audit; do not reuse it when tuning. Public benchmark task families are known; independent randomized cases are not a secret external benchmark and repeated tuning on these families can overfit.
- Configurable generation cap (1–512), fixed greedy examination protocol recorded with the cap. Compare only matching protocols. Development examples with generated bodies and syntax/exact-match measurements are recorded separately; use these for iteration, not audit results. Full audit prompts, generated bodies, syntax status, case scores and failure counts are recorded in separate audit reports. Never execute model output outside the restricted interpreter.
- Persist manifest (corpus hashes, model and device), per-arm training loss/validation loss curves, initial/final checkpoints, tokenizer, audit reports and aggregate `calibration.json`.

## Learning qualification gate

A seed must show at least 10% validation loss reduction, complete matched audit coverage, at least 25% final task pass@1, a positive improvement over the untrained checkpoint, and at least 25% in two skill families. An arm requires at least three seeds, with at least two-thirds passing. These are prespecified *screening* thresholds, not a statistically validated generalization claim. `--require-qualified` exits with status 2 on a failed gate, after preserving evidence. Negative results are valid experiment outputs, not crashes.

Do not start additional RSI experiments until a baseline meets the gate and a separate review confirms transfer to the research training pipeline. Calibration uses supervised completion examples, while existing research-v1 uses ordinary code windows and caps training at 100 steps. A calibration pass would not authorize that different pipeline or relax its limits. No automated policy promotion or core mutation is performed here. The existing research commands remain available for reproducing historical runs.

## Next decision
If training loss drops but audit pass@1 remains zero, inspect generated code and held-out transfer failures; consider richer paraphrase diversity and a separately reviewed fresh task suite. Do not lower the gate after seeing results. If an arm passes, replicate with new audit seeds and untouched task families, then design a separately reviewed integration into meta-evolution with matched baselines.

## Local execution evidence (2026-12-19)

The previous [second research run](https://github.com/lrng2fsh/seedcode/actions/runs/50514529964) completed successfully as a process, but all four strategies recorded zero qualified discoveries and zero efficiency; challenger rejected after 554.526 seconds of research time. The calibration experiment therefore retains the existing research guardrails.

Executed on CPU, PyTorch 2.16.0+cpu, single-thread environment, seeds 42–44; CUDA hardware was not available. All 123 regression tests passed (one dependency deprecation warning).

| Steps/arm/seed | Context / generation cap | Arm | Mean initial validation loss | Mean final validation loss | Mean audit syntax | Mean audit pass@1 |
|---|---|---|---:|---:|---:|---:|
| 180 | 96 / 64 | Uniform | 4.533 | 1.569 | 8.3% | 0% |
| 180 | 96 / 64 | Progressive | 4.533 | 1.658 | 20.8% | 0% |
| 500 | 128 / 128 | Uniform | 4.542 | 1.700 | 2.1% | 0% |
| 500 | 128 / 128 | Progressive | 4.542 | 1.687 | 12.5% | 0% |

Each arm used 112,576 parameters and 138,240 input positions per seed at 180 steps; 114,624 parameters and 512,000 positions per seed at 500 steps. Target-token counts differed because the curriculum prioritizes short examples. Both configurations ended with zero solved tasks (16 per seed/arm; 96 audited task outcomes per configuration). The 180-step configuration was replayed with the same audit seed after adding development diagnostics and provenance; it reproduced the loss and audit scores and returned exit status 2 via `--require-qualified`. It is a reproducibility check, not independent evidence. The 500-step exploratory run uses a different context, generation cap, and audit seed, so cross-configuration differences cannot be attributed solely to step count.

Raw aggregate reports (including per-seed loss curves, costs and gate reasons): [180-step initial](evidence/calibration-180-initial.json), [500-step initial](evidence/calibration-500-initial.json), [180-step replay](evidence/calibration-180-replay.json). The initial two runs preceded only the addition of development generation diagnostics and extra provenance fields; the training and audit procedures were unchanged. [Held-out development generation samples](evidence/calibration-development-samples.json) from the replay are included for diagnosis. All six replay models had zero exact body matches on the bounded validation generation samples.

**Decision: not qualified.** The loss reduction shows the supervised objective is being fitted, not robust code generation. Lower training losses did not translate into functional competence. No evidence supports curriculum superiority in functional skill, learning-policy improvement, or RSI. Do not increase research-loop compute yet.
