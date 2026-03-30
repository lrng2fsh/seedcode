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
                    └──────┬───────┘      └──────┬───────┘
                           │                     │
                    ┌──────▼───────┐      ┌──────▼───────┐
                    │  Evaluation   │      │  Selection    │
                    │  Pipeline     │      │  + Mutation   │
                    └──────┬───────┘      │  + Crossover  │
                           │              └──────┬───────┘
                    ┌──────▼───────┐             │
                    │  Fitness      │◀────────────┘
                    │  Scoring      │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Lineage      │
                    │  Tracker      │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Reports &    │
                    │  Outputs      │
                    └──────────────┘
```

## Core Components

### 1. Model Layer (`seedcode/models/`)
- Tiny decoder-only transformer
- Config-driven architecture (vocab, layers, heads, hidden dim, context length)
- Save/load, parameter counting

### 2. Dataset Layer (`seedcode/datasets/`)
- Local code snippet datasets
- Tokenization pipeline (character-level or BPE)
- Train/val/test splits
- Metadata tracking

### 3. Training Layer (`seedcode/training/`)
- Configurable optimizer, scheduler, batch size, epochs
- Checkpointing and resume
- Mixed precision when available
- Deterministic seeding
- Metrics capture (loss, throughput, tokens/sec)

### 4. Evaluation Layer (`seedcode/evaluation/`)
- Perplexity / held-out loss
- Code completion accuracy
- Syntax validity checks
- Sandboxed execution hooks (disabled by default)
- Multi-metric weighted fitness score

### 5. Evolution Layer (`seedcode/evolution/`)
- Population initialization from config ranges
- Mutation operators (hidden size, layers, LR, dropout, optimizer, etc.)
- Crossover (config combination with inheritance tracking)
- Selection (tournament, top-k elitism, roulette)
- Generation runner

### 6. Lineage Tracker (`seedcode/lineage/`)
- Unique IDs per individual
- Parent tracking, generation number
- Mutation/crossover history
- Config snapshots, fitness metrics, artifact paths
- JSON export, DAG data generation

### 7. Experiment Manager (`seedcode/core/`)
- Orchestrates population runs from config
- Single or multi-generation runs
- Resume support
- Best model tracking
- Summary reports

### 8. CLI (`seedcode/api/`)
- `seedcode init` — initialize experiment
- `seedcode train` — train a single model
- `seedcode eval` — evaluate a model
- `seedcode evolve` — run evolutionary loop
- `seedcode lineage` — inspect lineage
- `seedcode report` — generate reports

## Fitness Formula

```
fitness = w1 * (1 / val_loss) + w2 * (1 / perplexity) + w3 * syntax_rate
          - w4 * size_penalty - w5 * time_penalty
```

All weights configurable in experiment config.

## Reproducibility

- All configs saved as YAML snapshots per run
- Random seeds propagated everywhere
- Checkpoints saved per individual per generation
- Lineage JSON tracks full history

## Extension Points

- Swap model architecture
- Add new mutation operators
- Add new evaluation metrics
- Plug in new datasets
- Add adapter evolution later
- Add prompt evolution later
