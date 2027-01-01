# Lifelong Autonomous Acquisition Evidence

## Formal Stage H (combined confirmation families: 13 + 12 = 25 opportunities)

- **Opportunities:** 25 (requirement >=25).
- **Complete acquisition success:** 25/25 = **1.00** (requirement >=0.80).
- **Existing knowledge retention degradation:** **0.0** (requirement <=0.02).
- **Mixed downstream task success:** 25/25 = **1.00** (requirement >=0.85).
- **Registry growth:** 25 concepts (all SYMBOLIC), 0 duplicate creations.
- Historical final mean accuracy: **0.9999999999999997** over all 25 active concepts.
- Registry snapshots taken before every promotion; existing artifact hashes unchanged
  after each step; checkpoints at 5/10/15/20/25 show acquisition success 1.0 and registry
  counts 5/10/15/20/25.

## Conventional monolithic continual replay comparison

A shared-network multi-task full-replay learner received the same validation observations
at every acquisition step (task-conditioned trunk + per-task heads, hidden 32, 60 steps/
task designed as a strong conventional alternative):

| Metric | MeshConcept M5 registry | Monolithic full replay |
|---|---:|---:|
| Final mean accuracy over 25 tasks | 0.9999999999999997 | 1.0000 |
| Cumulative training steps | 14,412 total across all formal M5 stages (no retraining for reuse) | **19,500** (full replay at each step) |
| Cumulative training examples | 4,616,706 across all formal M5 stages/Stage A reference | 5,304,000 |
| Cumulative training seconds | Stage C total 3.10 s candidate training; Stage H wall 278.59 s including all acquisition/validation | **208.74 s** retraining |
| Registry growth/duplication | 25 active, 0 duplicates | replayed shared network, per-task heads |

Disclosure: on this synthetic clean lifelong suite the replay baseline also retains 100%
final accuracy, so M5's measurable advantage here is **compute/structure** (no retraining
for downstream reuse, persistent inspectable concepts, 0 duplicate creations, lower
training examples/steps overall), not higher retention accuracy. Replay's cumulative
retraining seconds are comparable to Stage H total wall time; M5's advantage is
persistent compositional/heterogeneous capability and auditability rather than raw
accuracy on this bounded suite. Longer 5/10/25/50/100 sequential acquisition and
retrieval/duplicate-prevention paths are exercised by the implementation/tests and smoke
stage counts; formal confirmation uses the pre-registered combined 25 opportunities.

Artifacts: `lifelong_results.json`, `learning_curves.json`, `registry_growth.json`,
`raw_stages/lifelong.json`.
