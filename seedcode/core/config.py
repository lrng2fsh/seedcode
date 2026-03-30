"""Configuration dataclasses for SeedCode."""
from __future__ import annotations

import json
import yaml
import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


@dataclass
class ModelConfig:
    """Tiny transformer architecture config."""
    vocab_size: int = 256  # character-level by default
    context_length: int = 128
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = 0.1
    activation: str = "gelu"


@dataclass
class DataConfig:
    """Dataset and tokenization config."""
    dataset_path: str = "data/sample"
    tokenizer_type: str = "char"  # "char" or "bpe"
    max_seq_length: int = 128
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1


@dataclass
class TrainingConfig:
    """Training pipeline config."""
    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 16
    epochs: int = 5
    max_steps: Optional[int] = None
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 100
    scheduler: str = "cosine"
    mixed_precision: bool = False
    seed: int = 42
    checkpoint_every: int = 500
    log_every: int = 50


@dataclass
class EvalConfig:
    """Evaluation pipeline config."""
    eval_batch_size: int = 32
    syntax_check_enabled: bool = True
    execution_enabled: bool = False  # sandboxed exec, off by default
    completion_samples: int = 50
    max_generation_length: int = 64


@dataclass
class FitnessConfig:
    """Fitness scoring weights."""
    val_loss_weight: float = 0.3
    perplexity_weight: float = 0.2
    syntax_rate_weight: float = 0.2
    completion_weight: float = 0.1
    size_penalty_weight: float = 0.1
    time_penalty_weight: float = 0.1
    # Normalization references
    max_params: int = 5_000_000  # params above this get max penalty
    max_train_seconds: float = 3600.0


@dataclass
class EvolutionConfig:
    """Genetic evolution config."""
    population_size: int = 8
    num_generations: int = 5
    elitism_count: int = 2
    selection_method: str = "tournament"  # tournament, topk, roulette
    tournament_size: int = 3
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    # Mutation bounds
    hidden_size_range: tuple[int, int] = (32, 256)
    num_layers_range: tuple[int, int] = (1, 6)
    num_heads_options: list[int] = field(default_factory=lambda: [1, 2, 4])
    learning_rate_range: tuple[float, float] = (1e-5, 1e-2)
    dropout_range: tuple[float, float] = (0.0, 0.5)
    batch_size_options: list[int] = field(default_factory=lambda: [8, 16, 32])


@dataclass
class ExperimentConfig:
    """Top-level experiment config."""
    name: str = "default"
    output_dir: str = "outputs"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        # Convert tuples to lists for YAML compatibility
        self._convert_tuples(data)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _convert_tuples(obj: Any) -> Any:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, tuple):
                    obj[k] = list(v)
                elif isinstance(v, dict):
                    ExperimentConfig._convert_tuples(v)
        return obj

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            name=data.get("name", "default"),
            output_dir=data.get("output_dir", "outputs"),
            model=ModelConfig(**data.get("model", {})),
            data=DataConfig(**data.get("data", {})),
            training=TrainingConfig(**data.get("training", {})),
            evaluation=EvalConfig(**data.get("evaluation", {})),
            fitness=FitnessConfig(**data.get("fitness", {})),
            evolution=EvolutionConfig(**{
                k: tuple(v) if k.endswith("_range") and isinstance(v, list) else v
                for k, v in data.get("evolution", {}).items()
            }),
        )

    def clone(self) -> "ExperimentConfig":
        return copy.deepcopy(self)
