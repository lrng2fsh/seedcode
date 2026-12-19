"""Evolution engine — the heart of SeedCode."""
from __future__ import annotations

import json
import random
import logging
from pathlib import Path
from dataclasses import asdict, replace

from seedcode.core.config import ExperimentConfig, EvolutionConfig
from seedcode.core.experiment import ExperimentManager
from seedcode.evolution.individual import Individual
from seedcode.evolution.mutation import mutate
from seedcode.evolution.crossover import crossover
from seedcode.evolution.selection import select_parent, topk_select
from seedcode.evolution.async_eval import evaluate_population_async
from seedcode.evolution.pareto import compute_pareto_front, render_pareto_ascii
from seedcode.evolution.species import Species, assign_species
from seedcode.evolution.islands import IslandManager
from seedcode.evolution.landscape import map_landscape, render_landscape_ascii

logger = logging.getLogger(__name__)


class EvolutionEngine:
    """Genetic evolution engine for tiny code models."""

    def __init__(self, base_config: ExperimentConfig, output_dir: str | Path = "outputs"):
        self.base_config = base_config
        self.evo_cfg = base_config.evolution
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.all_individuals: list[Individual] = []
        self.species_list: list[Species] = []
        self.island_mgr: IslandManager | None = None
        self.live_server = None

        # Initialize island model if enabled
        if base_config.island.enabled:
            if not 1 <= base_config.island.num_islands <= self.evo_cfg.population_size:
                raise ValueError("Island count must be between 1 and population size")
            self.island_mgr = IslandManager(
                num_islands=base_config.island.num_islands,
                migration_rate=base_config.island.migration_rate,
                migration_interval=base_config.island.migration_interval,
            )

        # Start live server if enabled
        if base_config.live_server.enabled:
            from seedcode.ui.live_server import start_live_server
            self.live_server = start_live_server(base_config.live_server.port)

    def initialize_population(self) -> list[Individual]:
        """Create initial population with random variations."""
        population: list[Individual] = []
        for i in range(self.evo_cfg.population_size):
            cfg = self.base_config.clone()
            cfg, mutations = mutate(cfg, self.evo_cfg)
            cfg.name = f"gen0_ind{i}"
            ind = Individual(generation=0, config=cfg, mutation_history=mutations)
            population.append(ind)
        logger.info(f"Initialized population of {len(population)}")
        return population

    def evaluate_individual(self, ind: Individual) -> Individual:
        """Train and evaluate a single individual."""
        assert ind.config is not None
        ind.config.output_dir = str(self.output_dir)
        manager = ExperimentManager(ind.config, parent_checkpoint=ind.parent_checkpoint)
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
        if self.evo_cfg.async_eval:
            population = evaluate_population_async(population, str(self.output_dir))
        else:
            for ind in population:
                rng_state = random.getstate()
                try:
                    self.evaluate_individual(ind)
                finally:
                    random.setstate(rng_state)
        self.all_individuals.extend(population)
        return population

    def create_next_generation(
        self, population: list[Individual], gen_num: int,
        size: int | None = None, selection_method: str | None = None,
        mutation_modifier: float = 1.0, offset: int = 0,
    ) -> list[Individual]:
        """Create next generation via selection, crossover, mutation."""
        population = [ind for ind in population if "error" not in ind.eval_metrics]
        if not population:
            raise RuntimeError("All individuals failed; cannot select parents")
        mo = self.base_config.multi_objective
        if mo.enabled:
            population = compute_pareto_front(population, mo.objectives, mo.directions)
        size = self.evo_cfg.population_size if size is None else size
        evo = replace(self.evo_cfg, selection_method=selection_method or self.evo_cfg.selection_method,
                      mutation_rate=min(1.0, self.evo_cfg.mutation_rate * mutation_modifier))
        next_gen: list[Individual] = []

        # Elitism
        elites = topk_select(population, min(size, evo.elitism_count))
        for elite in elites:
            child = Individual(
                generation=gen_num,
                parent_ids=[elite.id],
                config=elite.config.clone() if elite.config else None,
                mutation_history=["elite_copy"],
                parent_checkpoint=self._parent_checkpoint(elite),
            )
            if child.config:
                child.config.name = f"gen{gen_num}_ind{offset + len(next_gen)}"
            next_gen.append(child)

        # Fill remaining slots
        while len(next_gen) < size:
            parent_a = select_parent(
                population, evo.selection_method, evo.tournament_size
            )
            if random.random() < evo.crossover_rate:
                parent_b = select_parent(
                    population, evo.selection_method, evo.tournament_size
                )
                child_cfg, cross_hist = crossover(parent_a.config, parent_b.config, bias=evo.crossover_bias)
                parent_ids = [parent_a.id, parent_b.id]
                weight_parent = max((parent_a, parent_b), key=lambda ind: ind.fitness_score)
            else:
                child_cfg = parent_a.config.clone()
                cross_hist = []
                parent_ids = [parent_a.id]
                weight_parent = parent_a

            child_cfg, mut_hist = mutate(child_cfg, evo)
            child_cfg.name = f"gen{gen_num}_ind{offset + len(next_gen)}"

            child = Individual(
                generation=gen_num,
                parent_ids=parent_ids,
                config=child_cfg,
                mutation_history=mut_hist,
                crossover_history=cross_hist,
                parent_checkpoint=self._parent_checkpoint(weight_parent),
            )
            next_gen.append(child)

        logger.info(f"Generation {gen_num}: {len(next_gen)} individuals created")
        return next_gen

    @staticmethod
    def _parent_checkpoint(parent: Individual) -> str | None:
        if parent.config is None or not parent.config.weight_inherit.enabled or not parent.artifact_path:
            return None
        # Fitness is evaluated on the final model, so inherit that exact checkpoint.
        path = Path(parent.artifact_path) / "checkpoints" / "final_model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluated parent checkpoint: {path}")
        return str(path)

    def run(self, num_generations: int | None = None) -> list[Individual]:
        """Run the full evolutionary loop."""
        num_gens = num_generations or self.evo_cfg.num_generations
        logger.info(f"=== Evolution: {num_gens} generations, pop={self.evo_cfg.population_size} ===")

        random.seed(self.base_config.training.seed)
        # Gen 0
        population = self.initialize_population()
        population = self.evaluate_population(population)
        if self.island_mgr:
            self.island_mgr.distribute(population)
        self._post_generation(population, 0)

        for gen in range(1, num_gens):
            if self.island_mgr:
                self.island_mgr.migrate(gen)
                children = []
                sizes = []
                for island in self.island_mgr.islands:
                    size = len(island.population)
                    sizes.append(size)
                    children.extend(self.create_next_generation(
                        island.population, gen, size=size,
                        selection_method=island.selection_method,
                        mutation_modifier=island.mutation_rate_modifier,
                        offset=len(children),
                    ))
                population = self.evaluate_population(children)
                offset = 0
                for island, size in zip(self.island_mgr.islands, sizes):
                    island.population = population[offset:offset + size]
                    offset += size
            else:
                population = self.create_next_generation(population, gen)
                population = self.evaluate_population(population)

            # Species assignment
            if self.base_config.species.enabled:
                self.species_list = assign_species(
                    population, self.species_list,
                    self.base_config.species.distance_threshold,
                )
                # Remove stagnant species
                self.species_list = [
                    sp for sp in self.species_list
                    if sp.stagnation_count < self.base_config.species.max_stagnation
                ]

            self._post_generation(population, gen)
            best = max(population, key=lambda i: i.fitness_score)
            logger.info(f"Gen {gen} best: {best.id} fitness={best.fitness_score:.4f}")

        self._save_lineage()

        # Distillation of best model if enabled
        if self.base_config.distillation.enabled:
            self._run_distillation()

        return self.all_individuals

    def _post_generation(self, population: list[Individual], gen: int) -> None:
        """Post-generation hooks: save summary, update live server, landscape, etc."""
        self._save_generation_summary(population, gen)

        # Live server update
        if self.live_server:
            from seedcode.ui.live_server import update_live_state
            best_fit = max(ind.fitness_score for ind in population)
            status = "running" if gen < (self.evo_cfg.num_generations - 1) else "complete"
            update_live_state(gen, [ind.to_dict() for ind in population], best_fit, status)

        # Landscape mapping
        if self.base_config.landscape.enabled and gen % self.base_config.landscape.render_every == 0:
            landscape = map_landscape(self.all_individuals)
            ascii_map = render_landscape_ascii(landscape)
            logger.info(f"Landscape (gen {gen}):\n{ascii_map}")
            path = self.output_dir / f"landscape_gen{gen}.json"
            with open(path, "w") as f:
                json.dump(landscape, f, indent=2)

    def _save_generation_summary(self, population: list[Individual], gen: int) -> None:
        """Save generation summary to JSON."""
        summary: dict = {
            "generation": gen,
            "population_size": len(population),
            "fitness_scores": [ind.fitness_score for ind in population],
            "best_fitness": max(ind.fitness_score for ind in population),
            "avg_fitness": sum(ind.fitness_score for ind in population) / len(population),
            "individuals": [ind.to_dict() for ind in population],
        }

        # Multi-objective Pareto front
        mo_cfg = self.base_config.multi_objective
        if mo_cfg.enabled:
            front = compute_pareto_front(population, mo_cfg.objectives, mo_cfg.directions)
            summary["pareto_front_ids"] = [ind.id for ind in front]
            summary["pareto_front_size"] = len(front)

        # Species info
        if self.species_list:
            summary["species"] = [sp.to_dict() for sp in self.species_list]

        # Island info
        if self.island_mgr:
            summary["islands"] = self.island_mgr.summary()

        path = self.output_dir / f"generation_{gen}_summary.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)

    def _save_lineage(self) -> None:
        lineage = [ind.to_dict() for ind in self.all_individuals]
        path = self.output_dir / "lineage.json"
        with open(path, "w") as f:
            json.dump(lineage, f, indent=2)
        logger.info(f"Lineage saved to {path} ({len(lineage)} individuals)")

    def _run_distillation(self) -> None:
        """Distill the best evolved model into a smaller student."""
        from seedcode.training.distillation import DistillationTrainer
        from seedcode.models.transformer import TinyCodeModel
        from seedcode.datasets.code_dataset import build_dataloaders
        from seedcode.training.trainer import get_device

        best = max(self.all_individuals, key=lambda i: i.fitness_score)
        if not best.artifact_path:
            logger.warning("No artifact path for best individual, skipping distillation")
            return

        teacher_path = Path(best.artifact_path) / "checkpoints" / "final_model.pt"
        if not teacher_path.exists():
            logger.warning(f"No teacher checkpoint found at {teacher_path}")
            return

        logger.info(f"Distilling best model {best.id} (fitness={best.fitness_score:.4f})")
        teacher = TinyCodeModel.load(teacher_path)

        dcfg = self.base_config.distillation
        student_cfg = self.base_config.clone().model
        student_cfg.hidden_size = dcfg.student_hidden_size
        student_cfg.num_layers = dcfg.student_num_layers
        student_cfg.num_heads = dcfg.student_num_heads
        student_cfg.vocab_size = teacher.config.vocab_size
        student_cfg.context_length = teacher.config.context_length
        student = TinyCodeModel(student_cfg)

        train_loader, val_loader, _, _ = build_dataloaders(self.base_config.data)

        trainer = DistillationTrainer(
            teacher=teacher,
            student=student,
            train_loader=train_loader,
            val_loader=val_loader,
            train_config=self.base_config.training,
            temperature=dcfg.temperature,
            alpha=dcfg.alpha,
            output_dir=self.output_dir / "distilled",
        )
        result = trainer.distill()
        with open(self.output_dir / "distillation_result.json", "w") as f:
            json.dump(result, f, indent=2)
        logger.info(f"Distillation complete: {result['compression_ratio']:.1f}x compression")
