# SeedCode — Progress Log

## Entry 1: Project Scaffolding
- Created architecture.md, tasks.md
- Created full folder structure
- Beginning Phase 1 implementation

## Entry 2: Phase 1-4 Complete
- Implemented all four phases in one pass
- Phase 1: Tiny transformer, char tokenizer, data pipeline, trainer, evaluator, fitness scoring
- Phase 2: Evolution engine with mutation, crossover, selection (tournament/topk/roulette), population management
- Phase 3: Lineage tracker with ancestry, DAG export, JSON serialization, summary stats
- Phase 4: CLI with init/train/eval/evolve/lineage/report commands
- 29 unit tests all passing
- Smoke test runs end-to-end successfully (16K param model, 0.4s training)
- Sample dataset included (fizzbuzz.py, data_structures.py)

### How to run
```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
python scripts/smoke_test.py
python scripts/run_evolution.py
```

## Entry 3: Nice-to-have Features Complete
- SQLite experiment registry (`seedcode/core/registry.py`) — insert, query, stats, search
- Lineage DAG viewer (`seedcode/lineage/dag_viewer.py`) — ASCII terminal + HTML export
- Terminal dashboard (`seedcode/ui/dashboard.py`) — interactive with summary, generation tables, fitness trend, top leaderboard
- Adapter evolution (`seedcode/models/adapter.py`) — bottleneck adapters injected into transformer blocks, base frozen, adapter params trainable; mutation of adapter_size and adapter_dropout
- Prompt evolution — prompt pool in config, task_template mutation during evolution
- Pareto frontier (`seedcode/evolution/pareto.py`) — dominance check, front computation, ASCII scatter plot; integrated into generation summaries when multi_objective enabled
- Early stopping (`seedcode/training/early_stop.py`) — loss threshold + patience-based; integrated into Trainer
- Async population evaluation (`seedcode/evolution/async_eval.py`) — ProcessPoolExecutor-based parallel eval; toggled via `evolution.async_eval` config
- Multi-objective optimization — config for objectives/directions, Pareto front computed per generation
- New CLI commands: `dashboard`, `dag`, `pareto`
- New config sections: AdapterConfig, PromptConfig, EarlyStopConfig, MultiObjectiveConfig
- 52 tests all passing (23 new tests for nice-to-have features)


## Entry 4: Advanced Features Complete (all 8)
- Species/niching (`seedcode/evolution/species.py`) — config distance metric, auto-speciation, stagnation tracking, integrated into engine
- Live evolution visualization (`seedcode/ui/live_server.py`) — stdlib HTTP server, auto-refresh HTML page with fitness trends and generation details
- Island model (`seedcode/evolution/islands.py`) — multiple populations with different selection pressures, periodic migration of top individuals
- Curriculum evolution (`seedcode/training/curriculum.py`) — easy-first/hard-first/mixed/random strategies, difficulty estimation, warmup phases, evolvable strategy
- Head-to-head tournaments (`seedcode/evaluation/tournament.py`) — model vs model on same prompts, scored on length/syntax/diversity
- Model distillation (`seedcode/training/distillation.py`) — KL-divergence soft loss + hard loss, configurable temperature/alpha, auto-runs after evolution
- Weight inheritance (`seedcode/evolution/weight_inherit.py`) — Lamarckian evolution, copies compatible layers from parent checkpoints
- Fitness landscape mapping (`seedcode/evolution/landscape.py`) — PCA projection (pure Python, no numpy), peak detection, ASCII heatmap
- New CLI commands: `landscape`, `distill`
- New config sections: SpeciesConfig, IslandConfig, CurriculumConfig, DistillationConfig, WeightInheritConfig, LandscapeConfig, LiveServerConfig
- 78 tests all passing (26 new tests for advanced features)

## Entry 5: Research integrity corrections
- Split raw documents before windowing and fit vocabulary only on training data.
- Completion scoring now uses validation snippets only; batch size configuration is honored.
- Wire compatible parent checkpoints into both sequential and async evaluation, recording inherited tensor counts and checkpoint paths.
- Use Pareto front as the parent pool when enabled; use measured parameter count and elapsed time.
- Bound loss contribution and disable redundant perplexity weight by default.
- Fix setuptools build backend. Add regression tests.
- These changes require test execution and controlled benchmarks before scientific claims. Functional correctness sandbox, continual learning, and compute-matched experiments remain research work.

- Correct island evolution: fixed capacities, independent selection/mutation, snapshot-based migration and unique child names.
- Add end-to-end inherited-training and island-capacity regression tests. Functional execution now fails closed rather than silently ignoring the flag.
