"""Evolution engine — the heart of SeedCode."""
from __future__ import annotations

import json
import random
import logging
from pathlib import Path
from dataclasses import asdict

from seedcode.core.config import ExperimentConfig, EvolutionConfig
from seedcode.core.experiment import ExperimentManager
from seedcode.evolution.individual import Individual
from seedcode.evolution.mutation import mutate
from seedcode.evolution.crossover import crossover
from seedcode.evolution.selection import select_parent, topk_select

logger = logging.getLogger(__name__)


class EvolutionEngine:
    """Genetic evolution engine for tiny code models."""

    def __init__(self, base_config: ExperimentConfig, output_dir: str | Path = "outputs"):
        self.base_config = base_config
        self.evo_cfg = base_config.evolution
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.all_individuals: list[Individual] = []

    def initialize_population(self) -> list[Individual]:
        """Create initial population with random variations."""
        population: list[Individual] = []
        for i in range(self.evo_cfg.population_size):
            cfg = self.base_config.clone()
            # Apply random mutations to create diversity
            cfg, mutations = mutate(cfg, self.evo_cfg)
            cfg.name = f"gen0_ind{i}"

            ind = Individual(
                generation=0,
                config=cfg,
                mutation_history=mutations,
            )
            population.append(ind)
        logger.info(f"Initialized population of {len(population)}")
        return population

    def evaluate_individual(self, ind: Individual) -> Individual:
        """Train and evaluate a single individual."""
        assert ind.config is not None
        ind.config.output_dir = str(self.output_dir)
        manager = ExperimentManager(ind.config)
        try:
            results = manager.run()
            ind.fitness_score = results["fitness"]["total_score"]
            ind.eval_metrics = results["eval"]
            ind.artifact_path = str(manager.run_dir)
            logger.info(f"Individual {ind.id}: fitness={ind.fitness_score:.4f}")
        except Exception as e:
            logger.error(f"Individual {ind.id} failed: {e}")
            ind.fitness_score = -1.0
            ind.eval_metrics = {"error": str(e)}
        return ind

    def evaluate_population(self, population: list[Individual]) -> list[Individual]:
        """Evaluate all individuals in a population."""
        for ind in population:
            self.evaluate_individual(ind)
        self.all_individuals.extend(population)
        return population

    def create_next_generation(
        self, population: list[Individual], gen_num: int
    ) -> list[Individual]:
        """Create next generation via selection, crossover, mutation."""
        next_gen: list[Individual] = []

        # Elitism: carry over top individuals
        elites = topk_select(population, self.evo_cfg.elitism_count)
        for elite in elites:
            child = Individual(
                generation=gen_num,
                parent_ids=[elite.id],
                config=elite.config.clone() if elite.config else None,
                mutation_history=["elite_copy"],
            )
            if child.config:
                child.config.name = f"gen{gen_num}_ind{len(next_gen)}"
            next_gen.append(child)

        # Fill remaining slots
        while len(next_gen) < self.evo_cfg.population_size:
            parent_a = select_parent(
                population, self.evo_cfg.selection_method, self.evo_cfg.tournament_size
            )

            if random.random() < self.evo_cfg.crossover_rate:
                parent_b = select_parent(
                    population, self.evo_cfg.selection_method, self.evo_cfg.tournament_size
                )
                child_cfg, cross_hist = crossover(parent_a.config, parent_b.config)
                parent_ids = [parent_a.id, parent_b.id]
            else:
                child_cfg = parent_a.config.clone()
                cross_hist = []
                parent_ids = [parent_a.id]

            # Mutate
            child_cfg, mut_hist = mutate(child_cfg, self.evo_cfg)
            child_cfg.name = f"gen{gen_num}_ind{len(next_gen)}"

            child = Individual(
                generation=gen_num,
                parent_ids=parent_ids,
                config=child_cfg,
                mutation_history=mut_hist,
                crossover_history=cross_hist,
            )
            next_gen.append(child)

        logger.info(f"Generation {gen_num}: {len(next_gen)} individuals created")
        return next_gen

    def run(self, num_generations: int | None = None) -> list[Individual]:
        """Run the full evolutionary loop."""
        num_gens = num_generations or self.evo_cfg.num_generations
        logger.info(f"=== Evolution: {num_gens} generations, pop={self.evo_cfg.population_size} ===")

        # Gen 0
        population = self.initialize_population()
        population = self.evaluate_population(population)
        self._save_generation_summary(population, 0)

        for gen in range(1, num_gens):
            population = self.create_next_generation(population, gen)
            population = self.evaluate_population(population)
            self._save_generation_summary(population, gen)

            best = max(population, key=lambda i: i.fitness_score)
            logger.info(f"Gen {gen} best: {best.id} fitness={best.fitness_score:.4f}")

        # Save all lineage
        self._save_lineage()
        return self.all_individuals

    def _save_generation_summary(self, population: list[Individual], gen: int) -> None:
        """Save generation summary to JSON."""
        summary = {
            "generation": gen,
            "population_size": len(population),
            "fitness_scores": [ind.fitness_score for ind in population],
            "best_fitness": max(ind.fitness_score for ind in population),
            "avg_fitness": sum(ind.fitness_score for ind in population) / len(population),
            "individuals": [ind.to_dict() for ind in population],
        }
        path = self.output_dir / f"generation_{gen}_summary.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Generation {gen} summary saved to {path}")

    def _save_lineage(self) -> None:
        """Save complete lineage to JSON."""
        lineage = [ind.to_dict() for ind in self.all_individuals]
        path = self.output_dir / "lineage.json"
        with open(path, "w") as f:
            json.dump(lineage, f, indent=2)
        logger.info(f"Lineage saved to {path} ({len(lineage)} individuals)")
