"""Crossover operators for combining parent configs."""
from __future__ import annotations

import random
import logging
from seedcode.core.config import ExperimentConfig

logger = logging.getLogger(__name__)


def crossover(
    parent_a: ExperimentConfig,
    parent_b: ExperimentConfig,
    bias: float = 0.5,
) -> tuple[ExperimentConfig, list[str]]:
    """Combine two parent configs into a child. Returns child config and inheritance log."""
    child = parent_a.clone()
    history: list[str] = []

    # Model traits: randomly pick from each parent
    if random.random() < bias:
        child.model.hidden_size = parent_b.model.hidden_size
        history.append(f"hidden_size from parent_b: {parent_b.model.hidden_size}")
    if random.random() < bias:
        child.model.num_layers = parent_b.model.num_layers
        history.append(f"num_layers from parent_b: {parent_b.model.num_layers}")
    if random.random() < bias:
        child.model.num_heads = parent_b.model.num_heads
        history.append(f"num_heads from parent_b: {parent_b.model.num_heads}")
    if random.random() < bias:
        child.model.dropout = parent_b.model.dropout
        history.append(f"dropout from parent_b: {parent_b.model.dropout}")

    # Training traits
    if random.random() < bias:
        child.training.learning_rate = parent_b.training.learning_rate
        history.append(f"lr from parent_b: {parent_b.training.learning_rate}")
    if random.random() < bias:
        child.training.optimizer = parent_b.training.optimizer
        history.append(f"optimizer from parent_b: {parent_b.training.optimizer}")
    if random.random() < bias:
        child.training.batch_size = parent_b.training.batch_size
        history.append(f"batch_size from parent_b: {parent_b.training.batch_size}")

    # Fix compatibility: hidden_size must be divisible by num_heads
    if child.model.hidden_size % child.model.num_heads != 0:
        child.model.hidden_size = (
            (child.model.hidden_size // child.model.num_heads) * child.model.num_heads
        )
        child.model.hidden_size = max(child.model.num_heads, child.model.hidden_size)
        history.append(f"hidden_size adjusted to {child.model.hidden_size} for head compatibility")

    logger.info(f"Crossover: {len(history)} traits inherited")
    return child, history
