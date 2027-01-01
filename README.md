# SeedCode

An evolutionary lab for tiny code models. SeedCode uses genetic algorithms to evolve small transformer-based code models over generations, tracking lineage, fitness, and architectural traits.

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Smoke test (single train+eval)
python scripts/smoke_test.py

# Run evolution
python scripts/run_evolution.py

# Or use the CLI
seedcode init --name my_experiment
seedcode train --config configs/default.yaml
seedcode evolve --config configs/default.yaml --generations 3
seedcode lineage --path outputs/evolution/lineage.json
seedcode report --path outputs/evolution/lineage.json
```

## Architecture

```
seedcode/
├── core/          Config, experiment manager
├── models/        Tiny decoder-only transformer
├── datasets/      Tokenizer, data pipeline
├── training/      Training loop, checkpointing
├── evaluation/    Loss, perplexity, syntax, fitness
├── evolution/     Mutation, crossover, selection, engine
├── lineage/       Genealogy tracking, DAG export
├── api/           CLI interface
└── utils/         Logging, helpers
```

## How It Works

1. A population of tiny code models is initialized with random config variations
2. Each individual is trained and evaluated on code tasks
3. Fitness is computed from multiple metrics (loss, perplexity, syntax validity, etc.)
4. Top individuals are selected as parents
5. Crossover and mutation create the next generation
6. Repeat, tracking full lineage

## Fitness Formula

```
fitness = w1*(1/(1+loss)) + w2*(1/ppl) + w3*syntax_rate + w4*completion
          - w5*size_penalty - w6*time_penalty
```

All weights configurable in YAML.

## Key Questions SeedCode Answers

- Which generation improved and why?
- What traits were inherited vs mutated?
- What mutations helped or hurt?
- What is the smallest model that performs best?

## Config

See `configs/default.yaml` for the full config schema. Everything is config-driven: model architecture, training recipe, evaluation metrics, fitness weights, and evolution parameters.

## Docs

- `docs/architecture.md` — system design
- `docs/tasks.md` — implementation tracker
- `docs/progress.md` — progress log

## Research integrity

The default YAML enables compatible parent-weight inheritance. Children inherit the final checkpoint of their selected weight parent; tokenizer mappings must match. This is a warm start, not evidence of continual learning. The data pipeline partitions raw files before creating windows (contiguous disjoint ranges for the two-file smoke corpus), and fits the tokenizer on training data only. Use a separate deduplicated repository-level test corpus for meaningful research. Validation fitness is used for selection; do not use it as an independent final benchmark. Perplexity is reported but its fitness weight defaults to zero because it is derived from loss.

Island mode now evolves separate fixed-size populations with their own selection/mutation pressure; migration replaces members rather than growing the population. Functional examinations use a bounded Python-subset interpreter; arbitrary code execution is not supported. See [research roadmap](docs/research-roadmap.md).

## Functional model examinations

See [Model examination](docs/model-examination.md) for opt-in functional exams, checkpoint-only audit commands, qualification reports and the model leaderboard.

## Meta-evolution

See [Meta-evolution](docs/meta-evolution.md) for the opt-in outer loop that proposes, tests, versions and rolls back learning policies using independent functional progress measurements.

## Recursive research (experimental)

See [Recursive Research Engine](docs/recursive-research.md) for bounded source experiments, scientific memory, matched-query baselines and evidence-gated research strategy evolution. RSI has not been demonstrated.

### Learning calibration

Before running expensive recursive research trials, compare single-model uniform and progressive training on the new calibration harness. See [learning calibration](docs/learning-calibration.md) for commands, independent audit protocol, diagnostics, and the learning qualification gate. This is not a demonstration of recursive self-improvement.

### Learning recovery V2

Experimental learning recovery adds explicit sequence boundaries, a memorization sanity check, a reversible code-piece tokenizer, a verified synthetic curriculum, validation-based checkpoint selection and controlled ablations. See [V2 recovery](docs/learning-recovery-v2.md). No recursive self-improvement claim.

### Structured learning V2.5

A separate matched experiment compares direct Python generation, a bounded compositional IR, and IR with model-selected lexical copy slots. See [structured learning](docs/structured-learning-v25.md) for commands, diagnostic splits, and evidence. The compiler never infers a solution from the instruction.

### V3 compositional learning (experimental)
Matched V2.5-style, prefix, procedural, and execution-informed curriculum arms with withheld operator-pair audits and functional checkpoint selection. See [protocol and GPU commands](docs/compositional-learning-v3.md). This experiment does not promote policies or demonstrate RSI.

### V4 hierarchical skill-plan learning (experimental)
Learned mode and postfix operation selection, persistent training-only skill evidence, trace-informed supervision and paired V3 controls with fresh two- and three-operation audits. See [V4 protocol and GPU commands](docs/hierarchical-learning-v4.md). No automatic promotion or RSI claim.

### MeshConcept — distributed micro-model intelligence (Phase 1, experimental)
Independent 552-parameter micro-models that own their weights, communicate through an explicit vector contract and execute inside deterministic DAGs. Phase 1 covers M0 (independent primitives), M1 (model communication), M2 (compositional generalization), a five-old/five-new retention test and mandatory baselines (monolithic, symbolic, conventional modular). Learned routing, dynamic allocation, NCM, full continual learning and large-scale sparse activation are deferred. See [protocol](docs/meshconcept/protocol.md), [repository audit](docs/meshconcept/repo-audit.md) and [progress/handoff](docs/meshconcept/progress.md). Commands: `seedcode mesh init|train|evaluate|benchmark|inspect|report`. No automatic promotion or RSI claim.

### MeshConcept M2.1 — reliability and composition diagnostics (experimental)
Follow-up to the negative Phase 1 result: primitive failure diagnostics, representations C0–C4, capacity/layer/activation/loss sweeps, intermediate-domain conditions E0–E2, error-propagation controls F0–F5 and a synthetic discrete concept-transition task G1–G4 with retention. Frozen protocol: [m21_protocol.md](docs/meshconcept/m21_protocol.md); results, qualification and handoff: [m21_progress.md](docs/meshconcept/m21_progress.md); compact evidence: `docs/evidence/meshconcept-m21/`. Commands: `seedcode mesh diagnose | representation-sweep | capacity-sweep | propagation-test | concept-test | confirm | research-m21`. M3 learned routing is not implemented; no automatic promotion or RSI claim.
