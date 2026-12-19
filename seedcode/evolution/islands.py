"""Island model: multiple populations evolving in parallel with migration."""
from __future__ import annotations

import random
import logging
from dataclasses import dataclass, field
from typing import Any

from seedcode.evolution.individual import Individual
from seedcode.evolution.selection import topk_select

logger = logging.getLogger(__name__)


@dataclass
class Island:
    """A semi-isolated population with its own selection pressure."""
    id: int
    population: list[Individual] = field(default_factory=list)
    mutation_rate_modifier: float = 1.0  # multiplier on base mutation rate
    selection_method: str = "tournament"
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def best(self) -> Individual | None:
        if not self.population:
            return None
        return max(self.population, key=lambda i: i.fitness_score)

    @property
    def avg_fitness(self) -> float:
        if not self.population:
            return 0.0
        return sum(i.fitness_score for i in self.population) / len(self.population)

    def to_dict(self) -> dict[str, Any]:
        best = self.best
        return {
            "id": self.id,
            "size": len(self.population),
            "mutation_rate_mod": self.mutation_rate_modifier,
            "selection_method": self.selection_method,
            "best_fitness": best.fitness_score if best else 0,
            "avg_fitness": self.avg_fitness,
        }


class IslandManager:
    """Manages multiple islands with periodic migration."""

    def __init__(
        self,
        num_islands: int = 3,
        migration_rate: float = 0.1,
        migration_interval: int = 2,
    ):
        if num_islands < 1 or migration_interval < 1 or not 0 <= migration_rate <= 1:
            raise ValueError("Invalid island configuration")
        self.num_islands = num_islands
        self.migration_rate = migration_rate
        self.migration_interval = migration_interval
        self.islands: list[Island] = []

        # Create islands with different selection pressures
        methods = ["tournament", "roulette", "topk"]
        mutation_mods = [0.8, 1.0, 1.5]
        for i in range(num_islands):
            self.islands.append(Island(
                id=i,
                selection_method=methods[i % len(methods)],
                mutation_rate_modifier=mutation_mods[i % len(mutation_mods)],
            ))
        logger.info(f"Island model: {num_islands} islands, "
                     f"migration every {migration_interval} gens")

    def distribute(self, population: list[Individual]) -> None:
        """Distribute a population across islands evenly."""
        for island in self.islands:
            island.population.clear()
        shuffled = list(population)
        random.shuffle(shuffled)
        for i, ind in enumerate(shuffled):
            self.islands[i % self.num_islands].population.append(ind)
        for island in self.islands:
            logger.info(f"Island {island.id}: {len(island.population)} individuals")

    def gather(self) -> list[Individual]:
        """Collect all individuals from all islands."""
        all_inds: list[Individual] = []
        for island in self.islands:
            all_inds.extend(island.population)
        return all_inds

    def migrate(self, generation: int) -> int:
        """Migrate top individuals between islands.

        Returns number of migrations performed.
        """
        if generation % self.migration_interval != 0 or generation == 0:
            return 0

        if self.num_islands < 2 or self.migration_rate == 0:
            return 0
        # Snapshot sources so migrants cannot cascade through multiple islands
        # in one migration round. Replace the worst, never grow capacity.
        snapshots = [list(island.population) for island in self.islands]
        migrations = 0
        for i, source in enumerate(snapshots):
            target = self.islands[(i + 1) % self.num_islands]
            if not source or not target.population:
                continue
            n_migrate = min(len(target.population), max(1, int(len(source) * self.migration_rate)))
            candidates = [ind for ind in source if "error" not in ind.eval_metrics]
            target_ids = {ind.id for ind in target.population}
            migrants = [ind for ind in topk_select(candidates, len(candidates))
                        if ind.id not in target_ids][:n_migrate]
            worst = sorted(range(len(target.population)),
                           key=lambda j: target.population[j].fitness_score)
            for j, migrant in zip(worst, migrants):
                # Keep the evaluated individual and its checkpoint/lineage identity.
                target.population[j] = migrant
                migrations += 1

        logger.info(f"Migration at gen {generation}: {migrations} individuals moved")
        return migrations

    def summary(self) -> list[dict[str, Any]]:
        return [island.to_dict() for island in self.islands]
