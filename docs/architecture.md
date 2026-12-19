# SeedCode Architecture

## Overview

SeedCode is a compact experimental platform for evolving small code models using genetic algorithms.
It is NOT a foundation model trainer — it is an evolutionary lab for tiny code models.

## System Diagram

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  Configs     │────▶│  Experiment   │────▶│  Population   │
│  (YAML)      │     │  Manager      │     │  Manager      │
└─────────────┘     └──────┬───────┘     └──────┬───────┘
                           │                     │
                    ┌──────▼───────┐      ┌──────▼───────┐
                    │  Training     │      │  Evolution    │
                    │  Pipeline     │      │  Engine       │
                    │  + Curriculum │      │  + Islands    │
                    │  + Early Stop │      │  + Species    │
                    │  + Distill   │      │  + Landscape  │
                    └──────┬───────┘      └──────┬───────┘
                           │                     │
                    ┌──────▼───────┐      ┌──────▼───────┐
                    │  Evaluation   │      │  Selection    │
                    │  + H2H Tourn. │      │  + Mutation   │
                    └──────┬───────┘      │  + Crossover  │
                           │              │  + Wt Inherit │
                    ┌──────▼───────┐      └──────┬───────┘
                    │  Fitness      │◀────────────┘
                    │  + Pareto     │
                    │  + Multi-Obj  │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
       ┌──────▼──────┐ ┌──▼───────┐ ┌──▼──────────┐
       │  Lineage     │ │ Registry │ │ Live Server  │
       │  + DAG View  │ │ (SQLite) │ │ (Web UI)     │
       └──────┬──────┘ └──────────┘ └─────────────┘
              │
       ┌──────▼───────┐
       │  Reports &    │
       │  Dashboard    │
       └──────────────┘
```

## Core Components

### 1. Model Layer (`seedcode/models/`)
- Tiny decoder-only transformer (pre-norm, weight-tied)
- Config-driven architecture (vocab, layers, heads, hidden dim, context length)
- Save/load, parameter counting, footprint reporting
- Autoregressive generation with temperature sampling
- Bottleneck adapter injection — freeze base, train only adapter params

### 2. Dataset Layer (`seedcode/datasets/`)
- Local code snippet datasets (Python, JS, C, Go, Rust, etc.)
- Character-level tokenizer fitted on training documents only
- Disjoint file splits before tokenization/windowing; contiguous smoke-test fallback for fewer than three files
- Metadata tracking, save/load tokenizer

### 3. Training Layer (`seedcode/training/`)
- Configurable optimizer (AdamW, Adam, SGD), cosine scheduler, warmup
- Checkpointing and resume
- Mixed precision support (CUDA)
- Deterministic seeding
- Metrics capture (loss curves, throughput, tokens/sec)
- Early stopping — kill unpromising individuals via loss threshold + patience
- Curriculum evolution — evolve the training data ordering (easy-first, hard-first, mixed, random)
- Knowledge distillation — compress best evolved model into a smaller student via KL-divergence soft loss

### 4. Evaluation Layer (`seedcode/evaluation/`)
- Perplexity / held-out loss
- Code completion accuracy (character-level overlap scoring)
- Syntax validity checks (Python `ast.parse`)
- Opt-in functional examinations use a bounded Python-subset interpreter; arbitrary code execution is not supported
- Multi-metric weighted fitness score
- Head-to-head tournaments — two models compete on the same prompts, scored on length/syntax/diversity

### 5. Evolution Layer (`seedcode/evolution/`)
- Population initialization from config ranges
- Mutation operators: hidden size, layers, heads, LR, dropout, batch size, optimizer, adapter size, adapter dropout, prompt template, curriculum strategy
- Crossover: config combination with compatibility fixes and inheritance tracking
- Selection: tournament, top-k elitism, roulette wheel
- Species / niching — group similar individuals by config distance, prevent premature convergence, stagnation tracking
- Island model — multiple populations with different selection pressures, periodic migration of top individuals between islands
- Weight inheritance (Lamarckian) — optional compatible parameter transfer from evaluated parent checkpoints; tokenizer mappings must match
- Fitness landscape mapping — PCA projection of search space, peak detection, ASCII heatmap rendering
- Pareto frontier — multi-objective dominance, size vs performance tradeoff visualization
- Async population evaluation — ProcessPoolExecutor-based parallel training

### 6. Lineage Tracker (`seedcode/lineage/`)
- Unique IDs per individual
- Parent tracking, generation number
- Mutation/crossover history
- Config snapshots, fitness metrics, artifact paths
- JSON export, DAG data generation
- ASCII DAG viewer (terminal) + interactive HTML export

### 7. Experiment Manager (`seedcode/core/`)
- Orchestrates train → eval → fitness pipeline from config
- Single or multi-generation runs
- Adapter injection when enabled
- Early stopping integration
- SQLite experiment registry — insert, query, stats, search across all runs
- Config snapshot saving per run

### 8. Visualization & UI (`seedcode/ui/`)
- Interactive terminal dashboard — summary, generation tables, fitness trend sparklines, top leaderboard
- Live evolution web server — stdlib HTTP server at localhost:8042, auto-refresh HTML page showing fitness trends and generation details in real-time as evolution runs

### 9. CLI (`seedcode/api/`)
- `seedcode init` — initialize experiment config
- `seedcode train` — train a single model
- `seedcode eval` — evaluate a model
- `seedcode evolve` — run evolutionary loop
- `seedcode lineage` — inspect lineage data
- `seedcode report` — generate summary report
- `seedcode dashboard` — interactive terminal dashboard
- `seedcode dag` — view/export lineage DAG (ASCII or HTML)
- `seedcode pareto` — show Pareto frontier
- `seedcode landscape` — show fitness landscape heatmap
- `seedcode distill` — distill teacher model into smaller student

## Fitness Formula

```
fitness = w1 * (1 / (1 + val_loss)) + w2 * (1 / perplexity) + w3 * syntax_rate
          + w4 * completion_score
          - w5 * size_penalty - w6 * time_penalty
```

All weights configurable. Multi-objective mode computes Pareto front across any combination of objectives (fitness, param_count, val_loss, perplexity, train_time).

## Config Schema

```
ExperimentConfig
├── ModelConfig          — architecture (vocab, layers, heads, hidden, dropout)
├── DataConfig           — dataset path, tokenizer, splits
├── TrainingConfig       — optimizer, LR, scheduler, batch, epochs, checkpointing
├── EvalConfig           — syntax check, completion samples, execution toggle
├── FitnessConfig        — metric weights, normalization references
├── EvolutionConfig      — population, generations, selection, mutation/crossover rates, async
├── AdapterConfig        — bottleneck adapter size, layers, dropout
├── PromptConfig         — task template, prompt pool for prompt evolution
├── EarlyStopConfig      — loss threshold, patience, min steps
├── MultiObjectiveConfig — objectives list, directions (max/min)
├── SpeciesConfig        — distance threshold, max stagnation
├── IslandConfig         — num islands, migration rate, migration interval
├── CurriculumConfig     — strategy, warmup fraction, strategy pool
├── DistillationConfig   — student architecture, temperature, alpha
├── WeightInheritConfig  — enable/disable Lamarckian weight transfer
├── LandscapeConfig      — render frequency
└── LiveServerConfig     — enable/disable, port
```

## Reproducibility

- All configs saved as YAML snapshots per run
- Random seeds propagated everywhere (Python, NumPy, PyTorch, CUDA)
- Checkpoints saved per individual per generation
- Lineage JSON tracks full history with timestamps
- SQLite registry provides queryable experiment history

## Key Design Decisions

- Species/niching prevents the population from collapsing into one solution
- Island model adds diversity through isolated populations with different selection pressures
- Weight inheritance (Lamarckian) gives children a head start instead of training from scratch
- Curriculum evolution lets the system discover optimal training data ordering
- Distillation automatically compresses the best model after evolution finishes
- Fitness landscape mapping reveals whether the search space has one peak or many
- Head-to-head tournaments create dynamic fitness pressure beyond static benchmarks
- Live server provides real-time visibility without blocking the evolution loop

## Scientific validation requirements

- Reported unit tests are software checks, not proof of capability growth.
- Use deduplicated repository-level held-out data and hidden functional tasks; never select on the final test set.
- Compare fixed architecture, random search, config-only evolution, and inherited evolution under matched training tokens and measured compute, across multiple seeds.
- Run generated code only in an independently isolated, resource-limited runner. Do not execute it in the training process.
- Continual learning requires replay and retention benchmarks; weight transfer alone does not establish it.
