# MeshConcept — Phase 1 implementation and reproduction guide

MeshConcept investigates whether independently trained miniature neural networks that own their
weights and communicate through standardized numerical interfaces can provide measurable
advantages over a monolithic network. This repository contains **Phase 1 only**: M0 (independent
micro-models), M1 (model communication), M2 (compositional generalization), the five-old/five-new
retention experiment and mandatory baselines A–D. M3–M7 are intentionally not implemented.

- Pre-registered protocol: [protocol.md](protocol.md), machine-readable
  `configs/meshconcept/protocol_v1.json`
- Repository audit: [repo-audit.md](repo-audit.md)
- Progress, formal results and recommendation: [progress.md](progress.md)
- Compact formal evidence: `docs/evidence/meshconcept-v01/` (full run workspace in
  `outputs/meshconcept/v01/`, which is gitignored)

## Package layout

```
seedcode/meshconcept/
  config.py         MicroArchitectureConfig, MeshTrainingConfig, MeshConceptConfig
  contracts.py      explicit vector interface, capability specs, ModelRecord metadata
  model.py          configurable MicroModel (reference 8-16-16-8 = 552 params), independent weights
  message.py        ConceptMessage envelope, schema registry, validation, message->input conversion
  registry.py       ModelRegistry + InMemory/Json RegistryStore, discovery, load/unload, parameter counts
  persistence.py    atomic safetensors/torch checkpoint format with SHA-256 manifest verification
  router.py         OracleRouter (deterministic oracle-routing control; learned routing deferred)
  mesh.py           DAG graph structures, validation, cycle detection, execution limits
  executor.py       deterministic dependency-order execution, lazy activation, traces, messages
  trainer.py        independent MicroModelTrainer (validation-based checkpoint selection)
  evaluator.py      rounding rule, metrics, primitive/suite evaluation, latency measurement
  datasets/         deterministic primitive datasets and programmatically generated expression suites
  baselines/        MonolithicNet (A), ModularMoENet (D), SymbolicBaseline (C), dense training/eval
  experiments/      protocol, benchmark orchestration, retention experiment, aggregation/report/decision
  cli.py            `seedcode mesh init|train|evaluate|benchmark|inspect|report`
tests/meshconcept/  automated tests (independent weights, persistence, registry, messages, graphs,
                    cycles, limits, datasets, protocol, benchmark smoke, CPU + conditional CUDA)
configs/meshconcept/protocol_v1.json, smoke.json
```

MeshConcept does not import SeedCode's transformer model, evolutionary engine, recursive
self-improvement engine, research engine or adaptive graph package. It reuses only the neutral
`seedcode.core.runtime` helpers (`get_device`, `set_seed`) and the existing CLI registration.

## Standard numerical interface

- Schema id `mesh.vector8.scalar.v1`: an 8-dimensional float vector, no normalization (identity).
- Input: binary micro-models read slots `(0, 1)`; unary micro-models declare an arity-1 input
  contract reading slot `(0,)` and ignore the rest. Remaining input slots are zero.
- Output: slot `0` is the canonical scalar; slots `1..7` are trained toward zero and
  diagnostics report their residual magnitude.
- `ConceptMessage(message_id, source_model_id, payload, schema_id, confidence, trace_id)`:
  payload is a validated rank-1 tensor, `confidence` is optional (left `None`, uncalibrated),
  trace ids propagate through executed M1 graphs. `receive_as_input` checks schema compatibility
  before assembling a consumer input vector.

## Execution and activation

Graphs are DAGs of `GraphNode`s referencing external inputs or earlier node ids. Validation
rejects cycles, unknown/duplicate references, unused (irrelevant) nodes, arity/schema/capability
mismatches, retired models and limit violations (`ExecutionLimits`: max nodes, inputs, depth,
activated models, outputs). Execution is deterministic dependency order; the executor lazily
loads only models referenced by the graph, records intermediate scalar outputs per node,
activated model ids and counts, per-node/per-model latency, parameter work and (for single-sample
traces with `record_messages=True`) ConceptMessage payloads.

## Baselines (mandatory)

| Baseline | Implementation | Parameters | Notes |
|---|---|---|---|
| A — Monolithic | `MonolithicNet`, op one-hot + vector -> 62 -> 62 -> 8 | 5,588 total and active per call | trained on primitives + four composition templates |
| B — MeshConcept | 10 independent `MicroModel`s, oracle routed | 5,520 total, 552 active per call | primitives only, no composition training |
| C — Symbolic | exact deterministic arithmetic | 0 | correctness reference, not learned |
| D — Conventional modular | `ModularMoENet`: shared trunk 8->16->16 + 10 heads 16->20->8, oracle head | 5,496 total, 924 active per call | jointly trained, same data as A |

`*_no_composition` arms are snapshots before dense composition fine-tuning.
`*_matched_examples` arms train dense baselines 10x steps (primitive and composition) so each
operation sees the same example count as a mesh micro-model, at higher compute. These are
separate labelled conditions and are not treated as equivalent.

## Reproduction commands

Run from the repository root with the project virtual environment (Windows `.venv` shown):

```powershell
# MeshConcept tests only
.venv\Scripts\python.exe -m pytest tests/meshconcept -q

# Full regression suite (existing SeedCode + MeshConcept)
.venv\Scripts\python.exe -m pytest tests -q

# CPU smoke benchmark (not a formal protocol run)
.venv\Scripts\seedcode.exe mesh benchmark --config configs/meshconcept/smoke.json --device cpu --output outputs/meshconcept/smoke --overwrite

# Formal protocol-compliant benchmark on CUDA (errors clearly if CUDA unavailable)
.venv\Scripts\seedcode.exe mesh benchmark --device cuda --seeds 42 43 44 45 46 --steps 1000 --output outputs/meshconcept/v01 --overwrite

# Rebuild the report from recorded metrics without retraining
.venv\Scripts\seedcode.exe mesh report --workspace outputs/meshconcept/v01

# Inspect registry metadata / checkpoint verification for one seed
.venv\Scripts\seedcode.exe mesh inspect --workspace outputs/meshconcept/v01 --seed 42
```

Other CLI commands: `seedcode mesh init --output <workspace>`, `seedcode mesh train --output
<workspace> --device cpu --seeds 42 --steps 1000`, `seedcode mesh evaluate --workspace
<workspace> --seed 42 --device cpu`.

The formal benchmark uses the protocol defaults when seeds/steps are not overridden. Any
setting differing from `configs/meshconcept/protocol_v1.json` (including the smoke config) is
recorded as `formal_protocol_run: false` and never yields a promotion decision. Requesting
`--device cuda` on a machine without CUDA exits with code 2 and a clear error; there is no
silent CPU fallback.

## Benchmark artifacts

`outputs/meshconcept/<run-id>/` contains:

- `config.json` — effective run configuration, resolved device, protocol compliance/mismatches
- `environment.json` — Python/PyTorch/CUDA/OS/package versions, git commit/branch/dirty state,
  peak CPU RSS and (CUDA only) peak GPU allocated/reserved memory, wall time
- `dataset_manifest.json` — primitive split fingerprints and sizes, suite manifests and
  fingerprints, symbolic target verification fractions, trace file list
- `protocol.json` — frozen protocol copy including content hash and fingerprints
- `metrics.json` — aggregate means/std, per-seed raw results, pre-registered criteria,
  primary-advantage comparisons, decision/recommendation, symbolic reference
- `results.csv` — flat per-seed, aggregate-mean/std and reference rows
- `models/` — per-seed micro-model checkpoints with manifests and dense baseline checkpoints
- `execution_traces/` — single-sample M1 traces (intermediate values, ConceptMessages, latency)
- `report.md` — hypothesis, methodology, baselines, results, variability, failures, limitations,
  reproduction instructions, evidence-supported conclusions and recommendation

Each micro-model checkpoint directory has `manifest.json` (self-hashing) and
`weights.safetensors` (or `weights.pt` fallback if safetensors is unavailable). Loading verifies
manifest, weights-file and tensor-state SHA-256 hashes and compares them to registry metadata.

## Phase 1 exclusions (not implemented)

Learned routing (M3), dynamic model allocation (M4), Next Concept Modeling (M5), full continual
learning (M6), large-scale sparse activation (M7), recursive self-improvement, autonomous
research agents, external LLM APIs, NLP, RL, JEPA, distributed clusters, web dashboards and
unrestricted architecture evolution. No automatically triggered promotion to later milestones.
