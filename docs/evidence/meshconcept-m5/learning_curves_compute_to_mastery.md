# Learning Curves and Compute-to-Mastery

Artifacts: `learning_curves.json`, `compute_to_mastery.json`, plots:
- `plots/representation_accuracy.svg` — fixed/automatic representation accuracy comparison
- `plots/lifelong_registry_growth.svg` — M5 registry growth vs replay training steps

## Candidate training / compute-to-mastery

- Per-candidate training histories (loss/metric curves) are recorded in trace
  `training_history` and Stage C candidate costs; `compute_to_mastery.json` lists each
  Stage C scenario/candidate with training steps, examples seen, training seconds,
  independent validation accuracy and approximate steps-to-mastery (when selection
  succeeded).
- Formal resource totals across all stages:
  - estimated training FLOPs: **38,667,445,272**
  - training steps: **14,412**
  - training examples: **4,616,706**
  - formal GPU-hours: **0.205951** (cap 8 GPU-hours; tracked separately from M2/M3/M4)
  - wall time: 741.42 s; elapsed including overhead 768.02 s
  - peak GPU memory allocated: 18.26 MB (reserved 24 MB) — small models well within
    parameter cap 100,000
- Lifelong growth history: registry 5/10/15/20/25 concepts at steps 5/10/15/20/25,
  active count equal, acquisition success 1.0 each checkpoint, replay cumulative steps
  900/3300/7200/12600/19500.
- Stage C candidate training total 3.10 s; lifelong Stage H wall 278.59 s including all
  external experiments/validation.
- CPU smoke (dedicated low seeds, reduced counts) exercised all paths in 113.65 s,
  1,732 training steps, 98,105,388 FLOPs, 0 GPU-hours; smoke decision `SMOKE_ONLY`.
