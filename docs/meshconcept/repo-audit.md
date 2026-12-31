# MeshConcept — SeedCode repository audit

Date: 2026-12-31
Branch: `research/meshconcept` (created from the checked-out research state of SeedCode)
Scope: Phase 1, M0–M2 only.

## Repository state

- Python package: `seedcode/` (flat package layout), installed editable in `.venv`.
- Existing research packages: transformer evolution, `neural_graph` / adaptive graph experiments,
  teacher–student experiments, recursive research, meta-evolution, cognitive studies.
- Existing configuration: `configs/*.yaml`, parsed by `seedcode/core/config.py` into dataclasses
  specific to the transformer/evolution pipeline.
- Existing tests: 268 tests collected under `tests/` (pytest, `testpaths = ["tests"]`).
- Runtime available for this work: Python 3.12.0, PyTorch 2.7.1+cu118, CUDA available
  (NVIDIA GeForce GTX 1060, 6 GB), NumPy, safetensors, psutil.
- `outputs/` is gitignored. Previous research commits compact evidence under
  `docs/evidence/<experiment>/` and leave large run workspaces in `outputs/`.

## Reusable infrastructure assessment

| Concern | Existing component | Compatible? | Decision |
|---|---|---|---|
| Device management | `seedcode.training.trainer.get_device` (moved to neutral `seedcode.core.runtime` with a re-export) | Yes. `auto`/`cpu`/`cuda`, raises `RuntimeError` when CUDA is requested but unavailable. | Reuse via `seedcode.core.runtime` so MeshConcept does not import the transformer-coupled trainer module. |
| Random seeds | `seedcode.training.trainer.set_seed` (moved to neutral `seedcode.core.runtime` with a re-export) | Yes. Seeds `random`, NumPy and PyTorch CPU/CUDA. | Reuse via `seedcode.core.runtime`. |
| Training loop | `seedcode.training.trainer.Trainer` | No. Hard-wired to `TinyCodeModel` token sequences and language-model loss. | Build an independent small regression trainer; reuse logging/metric conventions. |
| Configuration | `seedcode.core.config.ExperimentConfig` | No. Schema is transformer/evolution-specific. | Use MeshConcept dataclasses serialized to JSON; keep JSON/YAML config conventions. |
| Experiment tracking | `seedcode.core.registry.ExperimentRegistry` | No. SQLite table schema is for evolved individuals, not independently versioned micro-models. | Implement `ModelRegistry` with an explicit storage interface; ship an in-memory index and atomic JSON persistence. |
| Checkpoint persistence | `seedcode.neural_graph.persistence` | Partially. Good patterns (atomic writes, SHA-256 manifests, safetensors, RNG preservation) but tied to `GraphCodeModel` and graph schemas. | Reimplement a small self-contained checkpoint format in `meshconcept.persistence` using the same integrity patterns; do not import the transformer/graph modules. |
| Evaluation | `seedcode.evaluation.evaluator` | No. Language-model perplexity/examination specific. | Implement numerical evaluation (MSE/MAE/RMSE/exact-match after defined rounding). |
| Reporting | No generic report generator; experiments write JSON artifacts. | Patterns only. | Implement `experiments/report.py` producing `metrics.json`, `results.csv`, `report.md`. |
| CLI registration | `seedcode.api.cli.main` argparse with command dispatch dict. | Yes. | Register a `mesh` subcommand (`seedcode mesh init/train/evaluate/benchmark/inspect/report`) and delegate to `seedcode.meshconcept.cli`. Preserve all existing commands. |
| Automated tests | `pytest`, `tests/` package. | Yes. | Add `tests/meshconcept/`; keep existing tests untouched and run the full suite for regression. |
| Logging | `seedcode.utils.logging.setup_logging` | Yes. | Reuse. |

## Explicit non-dependencies

Per the Phase 1 specification, `seedcode.meshconcept` does **not** import or depend on:

- `seedcode.models.transformer` / the transformer evolution engine,
- the recursive self-improvement engine (`seedcode.rsi`, `seedcode.research`),
- the evolutionary research engine (`seedcode.evolution`),
- `seedcode.neural_graph` / adaptive graph experiments.

MeshConcept only reuses generic infrastructure: `set_seed` and `get_device` from
`seedcode.core.runtime` (extracted verbatim from `seedcode.training.trainer`, which
re-exports them so existing callers are unchanged) and logging conventions from the CLI.
Automated tests enforce that importing `seedcode.meshconcept` does not load transformer,
evolution, RSI, research or neural-graph modules.

## Existing functionality preservation

- No existing files are modified except: the CLI registration points needed to expose
  `seedcode mesh`; a minimal move of `get_device`/`set_seed` into `seedcode/core/runtime.py`
  with unchanged semantics and a re-export from `seedcode/training/trainer.py`; and the project
  documentation index (README). Existing evolution, transformer, RSI and research code is
  untouched.
- Existing default CLI behavior is preserved; the `mesh` subcommand is additive.
- The full pre-existing pytest suite is run after implementation and the result is recorded in
  `docs/meshconcept/progress.md`.
