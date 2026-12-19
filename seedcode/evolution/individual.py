"""Individual representation for the evolutionary population."""
from __future__ import annotations

import uuid
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from seedcode.core.config import ExperimentConfig


@dataclass
class Individual:
    """A single member of the evolutionary population."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    config: Optional[ExperimentConfig] = None
    fitness_score: float = 0.0
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    mutation_history: list[str] = field(default_factory=list)
    crossover_history: list[str] = field(default_factory=list)
    artifact_path: Optional[str] = None
    parent_checkpoint: Optional[str] = None
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
            "fitness_score": self.fitness_score,
            "eval_metrics": self.eval_metrics,
            "mutation_history": self.mutation_history,
            "crossover_history": self.crossover_history,
            "artifact_path": self.artifact_path,
            "parent_checkpoint": self.parent_checkpoint,
            "created_at": self.created_at,
        }
        if self.config:
            d["config"] = self.config.to_dict()
        return d
