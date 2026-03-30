"""Selection strategies for choosing parents."""
from __future__ import annotations

import random
import logging
from seedcode.evolution.individual import Individual

logger = logging.getLogger(__name__)


def tournament_select(
    population: list[Individual], tournament_size: int = 3
) -> Individual:
    """Tournament selection: pick best from random subset."""
    contestants = random.sample(population, min(tournament_size, len(population)))
    return max(contestants, key=lambda ind: ind.fitness_score)


def topk_select(population: list[Individual], k: int = 2) -> list[Individual]:
    """Return top-k individuals by fitness."""
    return sorted(population, key=lambda ind: ind.fitness_score, reverse=True)[:k]


def roulette_select(population: list[Individual]) -> Individual:
    """Fitness-proportionate (roulette wheel) selection."""
    # Shift scores to be non-negative
    min_score = min(ind.fitness_score for ind in population)
    shifted = [ind.fitness_score - min_score + 1e-6 for ind in population]
    total = sum(shifted)
    pick = random.uniform(0, total)
    current = 0.0
    for ind, score in zip(population, shifted):
        current += score
        if current >= pick:
            return ind
    return population[-1]


def select_parent(
    population: list[Individual],
    method: str = "tournament",
    tournament_size: int = 3,
) -> Individual:
    """Unified parent selection interface."""
    if method == "tournament":
        return tournament_select(population, tournament_size)
    elif method == "roulette":
        return roulette_select(population)
    elif method == "topk":
        # For single parent selection, pick randomly from top half
        top = topk_select(population, max(len(population) // 2, 2))
        return random.choice(top)
    else:
        raise ValueError(f"Unknown selection method: {method}")
