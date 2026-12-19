"""Pareto frontier computation for multi-objective optimization."""
from __future__ import annotations

import logging
from typing import Any

from seedcode.evolution.individual import Individual

logger = logging.getLogger(__name__)


def dominates(a: list[float], b: list[float], directions: list[str]) -> bool:
    """Check if solution `a` dominates `b`.

    For 'max' objectives, higher is better. For 'min', lower is better.
    `a` dominates `b` if a is at least as good in all objectives and strictly better in at least one.
    """
    at_least_as_good = True
    strictly_better = False
    for va, vb, d in zip(a, b, directions):
        if d == "max":
            if va < vb:
                at_least_as_good = False
            if va > vb:
                strictly_better = True
        else:  # min
            if va > vb:
                at_least_as_good = False
            if va < vb:
                strictly_better = True
    return at_least_as_good and strictly_better


def compute_pareto_front(
    individuals: list[Individual],
    objectives: list[str],
    directions: list[str],
) -> list[Individual]:
    """Compute the Pareto-optimal front from a population.

    Args:
        individuals: list of individuals
        objectives: list of objective names (keys in eval_metrics or special names)
        directions: list of 'max' or 'min' per objective
    """
    def get_values(ind: Individual) -> list[float]:
        vals: list[float] = []
        for obj in objectives:
            if obj == "fitness":
                vals.append(ind.fitness_score)
            elif obj == "param_count":
                if "param_count" in ind.eval_metrics:
                    vals.append(float(ind.eval_metrics["param_count"]))
                    continue
                config = ind.config
                if config:
                    # Estimate from config
                    h = config.model.hidden_size
                    L = config.model.num_layers
                    V = config.model.vocab_size
                    vals.append(float(V * h + L * (12 * h * h + 8 * h) + V * h))
                else:
                    vals.append(float("inf"))
            elif obj == "val_loss":
                vals.append(ind.eval_metrics.get("val_loss", float("inf")))
            elif obj == "perplexity":
                vals.append(ind.eval_metrics.get("perplexity", float("inf")))
            elif obj == "train_time":
                vals.append(ind.eval_metrics.get("elapsed_seconds", float("inf")))
            else:
                vals.append(ind.eval_metrics.get(obj, 0.0))
        return vals

    front: list[Individual] = []
    for candidate in individuals:
        c_vals = get_values(candidate)
        is_dominated = False
        for other in individuals:
            if other.id == candidate.id:
                continue
            o_vals = get_values(other)
            if dominates(o_vals, c_vals, directions):
                is_dominated = True
                break
        if not is_dominated:
            front.append(candidate)

    logger.info(f"Pareto front: {len(front)}/{len(individuals)} individuals")
    return front


def render_pareto_ascii(
    individuals: list[Individual],
    front: list[Individual],
    obj_x: str = "param_count",
    obj_y: str = "fitness",
    width: int = 60,
    height: int = 20,
) -> str:
    """Render a simple ASCII scatter plot of the Pareto front."""
    front_ids = {ind.id for ind in front}

    def get_val(ind: Individual, obj: str) -> float:
        if obj == "fitness":
            return ind.fitness_score
        if obj == "param_count" and ind.config:
            h = ind.config.model.hidden_size
            L = ind.config.model.num_layers
            V = ind.config.model.vocab_size
            return float(V * h + L * (12 * h * h + 8 * h) + V * h)
        return ind.eval_metrics.get(obj, 0.0)

    points = [(get_val(ind, obj_x), get_val(ind, obj_y), ind.id in front_ids) for ind in individuals]
    if not points:
        return "No data"

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_range = max(x_max - x_min, 1e-6)
    y_range = max(y_max - y_min, 1e-6)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for px, py, is_front in points:
        col = int((px - x_min) / x_range * (width - 1))
        row = height - 1 - int((py - y_min) / y_range * (height - 1))
        col = max(0, min(width - 1, col))
        row = max(0, min(height - 1, row))
        grid[row][col] = "★" if is_front else "·"

    lines = [f"  {obj_y} ▲"]
    for row in grid:
        lines.append(f"  │{''.join(row)}│")
    lines.append(f"  └{'─' * width}→ {obj_x}")
    lines.append(f"  ★ = Pareto front  · = dominated")
    return "\n".join(lines)
