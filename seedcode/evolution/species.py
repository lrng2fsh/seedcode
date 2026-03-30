"""Species / niching system for maintaining population diversity.

Individuals are grouped into species based on config similarity.
Each species evolves semi-independently, preventing premature convergence.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from seedcode.evolution.individual import Individual
from seedcode.core.config import ExperimentConfig

logger = logging.getLogger(__name__)


@dataclass
class Species:
    """A group of similar individuals."""
    id: int
    representative: Individual
    members: list[Individual] = field(default_factory=list)
    best_fitness: float = 0.0
    stagnation_count: int = 0

    @property
    def avg_fitness(self) -> float:
        if not self.members:
            return 0.0
        return sum(m.fitness_score for m in self.members) / len(self.members)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "size": len(self.members),
            "best_fitness": self.best_fitness,
            "avg_fitness": self.avg_fitness,
            "stagnation": self.stagnation_count,
            "representative_id": self.representative.id,
            "member_ids": [m.id for m in self.members],
        }


def config_distance(a: ExperimentConfig, b: ExperimentConfig) -> float:
    """Compute normalized distance between two configs.

    Measures how different two individuals are based on their architecture
    and training hyperparameters.
    """
    if a is None or b is None:
        return float("inf")

    diffs: list[float] = []

    # Architecture traits (normalized)
    diffs.append(abs(a.model.hidden_size - b.model.hidden_size) / 256.0)
    diffs.append(abs(a.model.num_layers - b.model.num_layers) / 6.0)
    diffs.append(abs(a.model.num_heads - b.model.num_heads) / 4.0)
    diffs.append(abs(a.model.dropout - b.model.dropout))

    # Training traits (normalized on log scale for LR)
    lr_a = math.log10(max(a.training.learning_rate, 1e-8))
    lr_b = math.log10(max(b.training.learning_rate, 1e-8))
    diffs.append(abs(lr_a - lr_b) / 4.0)  # range ~1e-5 to 1e-1 = 4 orders

    diffs.append(1.0 if a.training.optimizer != b.training.optimizer else 0.0)
    diffs.append(abs(a.training.batch_size - b.training.batch_size) / 32.0)

    return sum(diffs) / len(diffs)


def assign_species(
    population: list[Individual],
    existing_species: list[Species],
    threshold: float = 0.3,
) -> list[Species]:
    """Assign individuals to species based on config distance.

    If an individual is within `threshold` distance of a species representative,
    it joins that species. Otherwise, a new species is created.
    """
    # Clear old members
    for sp in existing_species:
        sp.members = []

    next_species_id = max((sp.id for sp in existing_species), default=-1) + 1

    for ind in population:
        placed = False
        for sp in existing_species:
            dist = config_distance(ind.config, sp.representative.config)
            if dist < threshold:
                sp.members.append(ind)
                placed = True
                break
        if not placed:
            new_sp = Species(id=next_species_id, representative=ind, members=[ind])
            existing_species.append(new_sp)
            next_species_id += 1

    # Remove empty species
    existing_species = [sp for sp in existing_species if sp.members]

    # Update representatives to best member
    for sp in existing_species:
        best = max(sp.members, key=lambda m: m.fitness_score)
        sp.representative = best
        new_best = best.fitness_score
        if new_best > sp.best_fitness:
            sp.best_fitness = new_best
            sp.stagnation_count = 0
        else:
            sp.stagnation_count += 1

    logger.info(f"Species: {len(existing_species)} active, "
                f"sizes={[len(sp.members) for sp in existing_species]}")
    return existing_species
