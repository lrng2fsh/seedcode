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
    tokenizer_type: str = "char"  # train-only char vocabulary, or fixed "ascii"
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
    device: str = "auto"  # auto, cpu, cuda
    seed: int = 42
    checkpoint_every: int = 500
    log_every: int = 50


@dataclass
class EvalConfig:
    """Evaluation pipeline config."""
    eval_batch_size: int = 32
    syntax_check_enabled: bool = True
    execution_enabled: bool = False  # sandboxed exec, off by default
    exam_seed: int = 1001
    exam_variants: int = 4
    exam_max_tokens: int = 128
    exam_threshold: float = 0.75
    exam_max_regression: float = 0.1
    completion_samples: int = 50
    max_generation_length: int = 64


@dataclass
class FitnessConfig:
    """Fitness scoring weights."""
    val_loss_weight: float = 0.5
    perplexity_weight: float = 0.0  # derived from loss; avoid double-counting
    syntax_rate_weight: float = 0.2
    completion_weight: float = 0.1
    functional_weight: float = 0.0  # development exam only; opt in
    score_powers: dict[str, float] = field(default_factory=dict)  # nonlinear reward/penalty shaping
    size_penalty_weight: float = 0.1
    time_penalty_weight: float = 0.1
    # Normalization references
    max_params: int = 5_000_000  # params above this get max penalty
    max_train_seconds: float = 3600.0


@dataclass
class AdapterConfig:
    """Lightweight adapter config for adapter evolution."""
    enabled: bool = False
    adapter_size: int = 16  # bottleneck dimension
    adapter_layers: list[int] = field(default_factory=list)  # which layers get adapters; empty = all
    adapter_dropout: float = 0.05


@dataclass
class PromptConfig:
    """Prompt evolution config."""
    enabled: bool = False
    system_prompt: str = ""
    task_template: str = "Complete the following code:\n{prefix}"
    prompt_pool: list[str] = field(default_factory=lambda: [
        "Complete the following code:\n{prefix}",
        "Write the next lines of this program:\n{prefix}",
        "Continue this Python function:\n{prefix}",
        "Finish implementing:\n{prefix}",
        "Fill in the rest:\n{prefix}",
    ])


@dataclass
class EarlyStopConfig:
    """Early stopping config for unpromising individuals."""
    enabled: bool = False
    min_steps_before_check: int = 20
    loss_threshold: float = 8.0  # kill if loss above this after min_steps
    patience: int = 3  # kill if no improvement for this many checks


@dataclass
class MultiObjectiveConfig:
    """Multi-objective optimization config."""
    enabled: bool = False
    objectives: list[str] = field(default_factory=lambda: ["fitness", "param_count"])
    # "fitness" is maximized, "param_count" is minimized
    directions: list[str] = field(default_factory=lambda: ["max", "min"])


@dataclass
class SpeciesConfig:
    """Species / niching config."""
    enabled: bool = False
    distance_threshold: float = 0.3
    max_stagnation: int = 5  # remove species stagnant for this many gens


@dataclass
class IslandConfig:
    """Island model config."""
    enabled: bool = False
    num_islands: int = 3
    migration_rate: float = 0.1
    migration_interval: int = 2


@dataclass
class CurriculumConfig:
    """Curriculum evolution config."""
    enabled: bool = False
    strategy: str = "easy_first"
    difficulty_metric: str = "length"
    warmup_fraction: float = 0.3
    strategy_pool: list[str] = field(default_factory=lambda: [
        "easy_first", "hard_first", "random", "mixed",
    ])


@dataclass
class DistillationConfig:
    """Knowledge distillation config."""
    enabled: bool = False
    student_hidden_size: int = 32
    student_num_layers: int = 1
    student_num_heads: int = 2
    temperature: float = 3.0
    alpha: float = 0.5  # weight for soft loss vs hard loss


@dataclass
class WeightInheritConfig:
    """Genetic memory / weight inheritance config."""
    enabled: bool = False


@dataclass
class LandscapeConfig:
    """Fitness landscape mapping config."""
    enabled: bool = False
    render_every: int = 1  # render landscape every N generations


@dataclass
class LiveServerConfig:
    """Live visualization server config."""
    enabled: bool = False
    port: int = 8042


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
    crossover_bias: float = 0.5  # probability of taking a trait from parent B
    mutation_multipliers: dict[str, float] = field(default_factory=dict)
    async_eval: bool = False  # enable async population evaluation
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
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    multi_objective: MultiObjectiveConfig = field(default_factory=MultiObjectiveConfig)
    species: SpeciesConfig = field(default_factory=SpeciesConfig)
    island: IslandConfig = field(default_factory=IslandConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    weight_inherit: WeightInheritConfig = field(default_factory=WeightInheritConfig)
    landscape: LandscapeConfig = field(default_factory=LandscapeConfig)
    live_server: LiveServerConfig = field(default_factory=LiveServerConfig)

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
            adapter=AdapterConfig(**data.get("adapter", {})),
            prompt=PromptConfig(**data.get("prompt", {})),
            early_stop=EarlyStopConfig(**data.get("early_stop", {})),
            multi_objective=MultiObjectiveConfig(**data.get("multi_objective", {})),
            species=SpeciesConfig(**data.get("species", {})),
            island=IslandConfig(**data.get("island", {})),
            curriculum=CurriculumConfig(**data.get("curriculum", {})),
            distillation=DistillationConfig(**data.get("distillation", {})),
            weight_inherit=WeightInheritConfig(**data.get("weight_inherit", {})),
            landscape=LandscapeConfig(**data.get("landscape", {})),
            live_server=LiveServerConfig(**data.get("live_server", {})),
        )

    def clone(self) -> "ExperimentConfig":
        return copy.deepcopy(self)
