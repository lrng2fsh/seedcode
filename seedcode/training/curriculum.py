"""Curriculum evolution: evolve the training data ordering strategy."""
from __future__ import annotations

import random
import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

logger = logging.getLogger(__name__)


@dataclass
class CurriculumConfig:
    """Config for curriculum-based training."""
    enabled: bool = False
    strategy: str = "easy_first"  # easy_first, hard_first, random, mixed
    difficulty_metric: str = "length"  # length, entropy
    warmup_fraction: float = 0.3  # fraction of training on easy examples
    strategy_pool: list[str] = field(default_factory=lambda: [
        "easy_first", "hard_first", "random", "mixed",
    ])


def estimate_difficulty(tokens: torch.Tensor) -> float:
    """Estimate difficulty of a sequence.

    Simple heuristic: longer sequences with more unique tokens are harder.
    """
    length = tokens.numel()
    unique = len(tokens.unique())
    return (length * 0.5 + unique * 0.5) / max(length, 1)


def sort_by_difficulty(
    dataset: Any,
    ascending: bool = True,
) -> list[int]:
    """Sort dataset indices by estimated difficulty."""
    difficulties: list[tuple[float, int]] = []
    for i in range(len(dataset)):
        x, _ = dataset[i]
        diff = estimate_difficulty(x)
        difficulties.append((diff, i))
    difficulties.sort(key=lambda t: t[0], reverse=not ascending)
    return [idx for _, idx in difficulties]


def build_curriculum_loader(
    dataset: Any,
    config: CurriculumConfig,
    batch_size: int = 16,
    phase: str = "warmup",
) -> DataLoader:
    """Build a DataLoader with curriculum ordering.

    Args:
        dataset: the full training dataset
        config: curriculum config
        batch_size: batch size
        phase: "warmup" (use curriculum) or "main" (use all data)
    """
    n = len(dataset)
    if not config.enabled or phase == "main":
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    if config.strategy == "easy_first":
        indices = sort_by_difficulty(dataset, ascending=True)
        cutoff = int(n * config.warmup_fraction)
        subset = Subset(dataset, indices[:cutoff])
    elif config.strategy == "hard_first":
        indices = sort_by_difficulty(dataset, ascending=False)
        cutoff = int(n * config.warmup_fraction)
        subset = Subset(dataset, indices[:cutoff])
    elif config.strategy == "mixed":
        # Interleave easy and hard
        easy = sort_by_difficulty(dataset, ascending=True)
        hard = sort_by_difficulty(dataset, ascending=False)
        mixed_indices: list[int] = []
        for e, h in zip(easy, hard):
            mixed_indices.extend([e, h])
        cutoff = int(n * config.warmup_fraction)
        subset = Subset(dataset, mixed_indices[:cutoff])
    else:  # random
        indices = list(range(n))
        random.shuffle(indices)
        cutoff = int(n * config.warmup_fraction)
        subset = Subset(dataset, indices[:cutoff])

    logger.info(f"Curriculum [{config.strategy}]: {len(subset)}/{n} samples for {phase}")
    return DataLoader(subset, batch_size=batch_size, shuffle=False, drop_last=True)


def mutate_curriculum(config: CurriculumConfig) -> tuple[CurriculumConfig, str]:
    """Mutate curriculum strategy during evolution."""
    import copy
    new_cfg = copy.deepcopy(config)
    old = new_cfg.strategy
    new_cfg.strategy = random.choice(new_cfg.strategy_pool)
    mutation = ""
    if new_cfg.strategy != old:
        mutation = f"curriculum: {old} -> {new_cfg.strategy}"

    # Also mutate warmup fraction
    if random.random() < 0.5:
        old_frac = new_cfg.warmup_fraction
        new_cfg.warmup_fraction = max(0.1, min(0.8, old_frac + random.uniform(-0.1, 0.1)))
        if mutation:
            mutation += f", warmup: {old_frac:.2f} -> {new_cfg.warmup_fraction:.2f}"
        else:
            mutation = f"warmup: {old_frac:.2f} -> {new_cfg.warmup_fraction:.2f}"

    return new_cfg, mutation
