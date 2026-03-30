# SeedCode — Implementation Tasks

## Phase 1: Baseline Framework ✅
- [x] Project structure and scaffolding
- [x] Config schema (dataclasses)
- [x] Tiny transformer model (decoder-only)
- [x] Character-level tokenizer
- [x] Sample dataset + data pipeline
- [x] Training loop with checkpointing
- [x] Evaluation pipeline (loss, perplexity, syntax check)
- [x] Fitness scoring system
- [x] Smoke-test end-to-end run
- [x] Unit tests for Phase 1

## Phase 2: Evolution Engine ✅
- [x] Individual representation
- [x] Population manager
- [x] Mutation operators
- [x] Crossover operators
- [x] Selection strategies (tournament, top-k, roulette)
- [x] Generation runner
- [x] Evolution config and integration
- [x] Unit tests for Phase 2

## Phase 3: Lineage and Reporting ✅
- [x] Lineage tracker with unique IDs
- [x] Parent/child tracking
- [x] Mutation/crossover history records
- [x] JSON export
- [x] DAG data generation
- [x] Generation summary reports
- [x] Best-individual reports
- [x] Unit tests for Phase 3

## Phase 4: CLI Interface ✅
- [x] `seedcode init`
- [x] `seedcode train`
- [x] `seedcode eval`
- [x] `seedcode evolve`
- [x] `seedcode lineage`
- [x] `seedcode report`

## Nice-to-have
- [ ] SQLite experiment registry
- [ ] Lineage DAG viewer
- [ ] Simple dashboard
- [ ] Adapter evolution
- [ ] Prompt evolution
- [ ] Pareto frontier view
- [ ] Early stopping for unpromising individuals
- [ ] Async population evaluation
- [ ] Multi-objective optimization
