"""Asynchronous population evaluation using concurrent.futures."""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

from seedcode.evolution.individual import Individual
from seedcode.core.config import ExperimentConfig
from seedcode.core.experiment import ExperimentManager

logger = logging.getLogger(__name__)


def _evaluate_one(ind_dict: dict, output_dir: str) -> dict:
    """Evaluate a single individual in a separate process.

    Takes/returns dicts to avoid pickling issues with complex objects.
    """
    from seedcode.core.config import ExperimentConfig
    from seedcode.core.experiment import ExperimentManager

    config = ExperimentConfig._from_dict(ind_dict["config"])
    config.output_dir = output_dir
    manager = ExperimentManager(config, parent_checkpoint=ind_dict.get("parent_checkpoint"))
    try:
        results = manager.run()
        return {
            "id": ind_dict["id"],
            "fitness_score": results["fitness"]["total_score"],
            "eval_metrics": results["eval"],
            "artifact_path": str(manager.run_dir),
            "error": None,
        }
    except Exception as e:
        return {
            "id": ind_dict["id"],
            "fitness_score": -1.0,
            "eval_metrics": {"error": str(e)},
            "artifact_path": None,
            "error": str(e),
        }


def evaluate_population_async(
    population: list[Individual],
    output_dir: str,
    max_workers: Optional[int] = None,
) -> list[Individual]:
    """Evaluate population concurrently using process pool.

    Args:
        population: individuals to evaluate
        output_dir: base output directory
        max_workers: max parallel workers (None = cpu_count)
    """
    # Prepare serializable dicts
    tasks = []
    for ind in population:
        assert ind.config is not None
        ind_dict = ind.to_dict()
        tasks.append(ind_dict)

    id_to_ind = {ind.id: ind for ind in population}
    workers = max_workers or min(len(population), 4)

    logger.info(f"Async eval: {len(population)} individuals, {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_evaluate_one, task, output_dir): task["id"]
            for task in tasks
        }
        for future in as_completed(futures):
            ind_id = futures[future]
            try:
                result = future.result()
                ind = id_to_ind[result["id"]]
                ind.fitness_score = result["fitness_score"]
                ind.eval_metrics = result["eval_metrics"]
                ind.artifact_path = result["artifact_path"]
                if result["error"]:
                    logger.error(f"Individual {ind_id} failed: {result['error']}")
                else:
                    logger.info(f"Individual {ind_id}: fitness={ind.fitness_score:.4f}")
            except Exception as e:
                logger.error(f"Individual {ind_id} process error: {e}")
                ind = id_to_ind[ind_id]
                ind.fitness_score = -1.0
                ind.eval_metrics = {"error": str(e)}

    return population
