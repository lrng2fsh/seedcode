# SeedCode research roadmap

## Phase 1 — Correctness and reproducibility
- Run the complete regression suite and smoke/evolution scripts on CPU.
- Validate inherited checkpoint lineage and compare initial/final loss on unseen data.
- Add repository-level deduplication, dataset manifests and isolated final test evaluation.
- Record seed, training tokens, wall time, parameter count and hardware for each run.

## Phase 2 — Functional coding benchmarks
- Build trusted prompt/task manifests with hidden test cases and independent expected results.
- Run candidate programs in a separate disposable sandbox with no network, no secrets or host mounts, CPU/memory/process/output limits and hard timeouts. Fail closed if unavailable.
- Measure pass@1, syntax rate, latency, memory and regression accuracy; never use final test cases for selection.

## Phase 3 — Controlled comparison
- Fixed transformer, random architecture search, configuration-only evolution, and inherited evolution.
- Match total compute and training tokens, including failed candidates; repeat across seeds.
- Compare held-out functional accuracy and capability per compute, not only composite fitness.

## Phase 4 — Continual learning
- Introduce versioned task curricula, replay buffers, regression gates and checkpoint rollback.
- Measure forward transfer and forgetting across distinct skills.
- Explore function-preserving width/depth mutations after exact-shape inheritance is validated.

## Phase 5 — Curiosity and specialization
- Generate new tasks from measured skill gaps with independent verifiers.
- Maintain skill-specialized populations and compare knowledge transfer/distillation.
- Set hard resource budgets and stop conditions. No unrestricted self-modification or unsandboxed execution.

No claim of autonomous intelligence growth is warranted until the controlled experiments show repeatable gains.
