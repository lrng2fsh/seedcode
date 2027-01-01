"""Configuration dataclasses for MeshConcept Phase 1.

MeshConcept deliberately does not reuse SeedCode's transformer ``ExperimentConfig``:
the schema here describes miniature MLP micro-models, numerical contracts and
Phase 1 benchmark/training settings.  Configuration is plain dataclasses with
deterministic JSON serialization.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class MicroArchitectureConfig:
    """Architecture contract for a single micro-model.

    The reference architecture (8 -> 16 -> 16 -> 8, ReLU) has 552 trainable
    parameters.  Input/output dimensions, hidden width and hidden layer count
    are configurable.
    """

    input_dim: int = 8
    hidden_dim: int = 16
    output_dim: int = 8
    num_hidden_layers: int = 2
    activation: str = "relu"

    def __post_init__(self) -> None:
        for name in ("input_dim", "hidden_dim", "output_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.num_hidden_layers, bool)
                or not isinstance(self.num_hidden_layers, int)
                or self.num_hidden_layers < 1):
            raise ValueError("num_hidden_layers must be a positive integer")
        if self.activation not in ("relu", "tanh", "gelu", "silu"):
            raise ValueError("activation must be one of relu, tanh, gelu, silu")

    @property
    def hidden_dims(self) -> tuple[int, ...]:
        return (self.hidden_dim,) * self.num_hidden_layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MicroArchitectureConfig":
        return cls(**dict(data))


@dataclass(frozen=True)
class MeshTrainingConfig:
    """Optimization hyperparameters shared by micro-models and dense baselines."""

    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    steps: int = 1000
    composition_steps: int = 250
    scheduler: str = "cosine"
    eval_every: int = 100
    log_every: int = 100

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "adam", "sgd"):
            raise ValueError("optimizer must be one of adamw, adam, sgd")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("scheduler must be cosine or constant")
        for name in ("batch_size", "steps", "eval_every", "log_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.composition_steps, bool)
                or not isinstance(self.composition_steps, int)
                or self.composition_steps < 0):
            raise ValueError("composition_steps must be a non-negative integer")
        for name in ("learning_rate", "weight_decay"):
            value = float(getattr(self, name))
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"{name} must be finite")
            if name == "learning_rate" and value <= 0:
                raise ValueError("learning_rate must be positive")
            if name == "weight_decay" and value < 0:
                raise ValueError("weight_decay must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MeshTrainingConfig":
        return cls(**dict(data))


@dataclass(frozen=True)
class MeshConceptConfig:
    """Effective runtime configuration for a MeshConcept benchmark/run.

    Dataset ranges, suite sizes, baseline definitions and promotion thresholds
    are frozen in the pre-registered protocol file; this object records the
    run-level settings that the CLI can override for exploratory smoke tests.
    """

    name: str = "meshconcept-v01"
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    device: str = "cpu"
    steps: int = 1000
    composition_steps: int = 250
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    eval_every: int = 100
    dataset_seed: int = 20261231
    suite_seed: int = 20261232
    architecture: MicroArchitectureConfig = field(default_factory=MicroArchitectureConfig)
    matched_examples_multiplier: int = 10
    retention_old_ops: tuple[str, ...] = ("add", "sub", "mul", "abs", "neg")
    retention_new_ops: tuple[str, ...] = ("div", "min", "max", "gt", "lt")
    protocol_id: str = "meshconcept-phase1-v1"

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if not seeds:
            raise ValueError("seeds must be non-empty")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("seeds must be non-negative integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "retention_old_ops", tuple(self.retention_old_ops))
        object.__setattr__(self, "retention_new_ops", tuple(self.retention_new_ops))
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        if isinstance(self.matched_examples_multiplier, bool) or not isinstance(
                self.matched_examples_multiplier, int) or self.matched_examples_multiplier < 1:
            raise ValueError("matched_examples_multiplier must be a positive integer")
        # Reuse validation from the training config.
        self.training_config()

    def training_config(self) -> MeshTrainingConfig:
        return MeshTrainingConfig(
            optimizer=self.optimizer,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            steps=self.steps,
            composition_steps=self.composition_steps,
            scheduler=self.scheduler,
            eval_every=self.eval_every,
            log_every=max(self.eval_every, 1),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["retention_old_ops"] = list(self.retention_old_ops)
        data["retention_new_ops"] = list(self.retention_new_ops)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MeshConceptConfig":
        payload = dict(data)
        if "architecture" in payload and isinstance(payload["architecture"], Mapping):
            payload["architecture"] = MicroArchitectureConfig.from_dict(payload["architecture"])
        return cls(**payload)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "MeshConceptConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
