"""Mutation operators for evolutionary search."""
from __future__ import annotations

import random
import logging
from seedcode.core.config import ExperimentConfig, EvolutionConfig

logger = logging.getLogger(__name__)


def mutate(config: ExperimentConfig, evo_cfg: EvolutionConfig) -> tuple[ExperimentConfig, list[str]]:
    """Apply random mutations to a config. Returns mutated config and list of mutations applied."""
    cfg = config.clone()
    mutations: list[str] = []

    def chance(trait: str, default: float = 1.0) -> bool:
        return random.random() < min(1.0, max(0.0, evo_cfg.mutation_rate *
            evo_cfg.mutation_multipliers.get(trait, default)))

    # Hidden size mutation
    if chance("hidden_size"):
        lo, hi = evo_cfg.hidden_size_range
        # Step by multiples of num_heads for divisibility
        step = max(cfg.model.num_heads, 1)
        old = cfg.model.hidden_size
        delta = random.choice([-step, step])
        cfg.model.hidden_size = max(lo, min(hi, old + delta))
        # Ensure divisible by num_heads
        cfg.model.hidden_size = (cfg.model.hidden_size // step) * step
        cfg.model.hidden_size = max(step, cfg.model.hidden_size)
        if cfg.model.hidden_size != old:
            mutations.append(f"hidden_size: {old} -> {cfg.model.hidden_size}")

    # Layer count mutation
    if chance("num_layers"):
        lo, hi = evo_cfg.num_layers_range
        old = cfg.model.num_layers
        cfg.model.num_layers = max(lo, min(hi, old + random.choice([-1, 1])))
        if cfg.model.num_layers != old:
            mutations.append(f"num_layers: {old} -> {cfg.model.num_layers}")

    # Num heads mutation
    if chance("num_heads"):
        old = cfg.model.num_heads
        cfg.model.num_heads = random.choice(evo_cfg.num_heads_options)
        # Re-check hidden_size divisibility
        if cfg.model.hidden_size % cfg.model.num_heads != 0:
            cfg.model.hidden_size = (
                (cfg.model.hidden_size // cfg.model.num_heads) * cfg.model.num_heads
            )
            cfg.model.hidden_size = max(cfg.model.num_heads, cfg.model.hidden_size)
        if cfg.model.num_heads != old:
            mutations.append(f"num_heads: {old} -> {cfg.model.num_heads}")

    # Learning rate mutation
    if chance("learning_rate"):
        lo, hi = evo_cfg.learning_rate_range
        old = cfg.training.learning_rate
        factor = random.uniform(0.5, 2.0)
        cfg.training.learning_rate = max(lo, min(hi, old * factor))
        mutations.append(f"lr: {old:.2e} -> {cfg.training.learning_rate:.2e}")

    # Dropout mutation
    if chance("dropout"):
        lo, hi = evo_cfg.dropout_range
        old = cfg.model.dropout
        cfg.model.dropout = max(lo, min(hi, old + random.uniform(-0.05, 0.05)))
        mutations.append(f"dropout: {old:.3f} -> {cfg.model.dropout:.3f}")

    # Batch size mutation
    if chance("batch_size"):
        old = cfg.training.batch_size
        cfg.training.batch_size = random.choice(evo_cfg.batch_size_options)
        if cfg.training.batch_size != old:
            mutations.append(f"batch_size: {old} -> {cfg.training.batch_size}")

    # Optimizer mutation
    if chance("optimizer", 0.5):  # less frequent
        old = cfg.training.optimizer
        cfg.training.optimizer = random.choice(["adamw", "adam", "sgd"])
        if cfg.training.optimizer != old:
            mutations.append(f"optimizer: {old} -> {cfg.training.optimizer}")

    # Adapter mutations (if adapter evolution enabled)
    if cfg.adapter.enabled and chance("adapter_size"):
        old = cfg.adapter.adapter_size
        cfg.adapter.adapter_size = random.choice([8, 16, 32, 64])
        if cfg.adapter.adapter_size != old:
            mutations.append(f"adapter_size: {old} -> {cfg.adapter.adapter_size}")

    if cfg.adapter.enabled and chance("adapter_dropout"):
        old = cfg.adapter.adapter_dropout
        cfg.adapter.adapter_dropout = max(0.0, min(0.3, old + random.uniform(-0.02, 0.02)))
        mutations.append(f"adapter_dropout: {old:.3f} -> {cfg.adapter.adapter_dropout:.3f}")

    # Prompt mutations (if prompt evolution enabled)
    if cfg.prompt.enabled and chance("prompt"):
        if cfg.prompt.prompt_pool:
            old = cfg.prompt.task_template
            cfg.prompt.task_template = random.choice(cfg.prompt.prompt_pool)
            if cfg.prompt.task_template != old:
                mutations.append(f"prompt_template mutated")

    logger.info(f"Mutations applied: {mutations or ['none']}")
    return cfg, mutations
