"""Fitness scoring system for evolutionary selection."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from seedcode.core.config import FitnessConfig
from seedcode.evaluation.evaluator import EvalMetrics

logger = logging.getLogger(__name__)


@dataclass
class FitnessResult:
    """Combined fitness score with breakdown."""
    total_score: float
    val_loss_score: float
    perplexity_score: float
    syntax_score: float
    completion_score: float
    size_penalty: float
    time_penalty: float
    functional_score: float | None = None


def compute_fitness(
    eval_metrics: EvalMetrics,
    config: FitnessConfig,
    param_count: int = 0,
    train_seconds: float = 0.0,
) -> FitnessResult:
    """Compute weighted fitness score from evaluation metrics.

    Higher is better. Penalties are subtracted.
    """
    # Invert loss/perplexity so lower loss = higher score
    val_loss_score = 1.0 / (1.0 + max(eval_metrics.val_loss, 0.0))
    perplexity_score = 1.0 / max(eval_metrics.perplexity, 1.0)

    # Direct scores (already 0-1 range)
    syntax_score = eval_metrics.syntax_valid_rate
    completion_score = eval_metrics.completion_score

    # Penalties (0-1 range)
    size_penalty = min(param_count / max(config.max_params, 1), 1.0)
    time_penalty = min(train_seconds / max(config.max_train_seconds, 1), 1.0)

    if config.functional_weight and eval_metrics.functional_score is None:
        raise ValueError("Functional fitness requires execution_enabled")
    total = (
        config.functional_weight * (eval_metrics.functional_score or 0.0)
        + config.val_loss_weight * val_loss_score
        + config.perplexity_weight * perplexity_score
        + config.syntax_rate_weight * syntax_score
        + config.completion_weight * completion_score
        - config.size_penalty_weight * size_penalty
        - config.time_penalty_weight * time_penalty
    )

    result = FitnessResult(
        total_score=total,
        val_loss_score=val_loss_score,
        perplexity_score=perplexity_score,
        syntax_score=syntax_score,
        completion_score=completion_score,
        size_penalty=size_penalty,
        time_penalty=time_penalty,
        functional_score=eval_metrics.functional_score,
    )
    logger.info(f"Fitness: {total:.4f} (loss={val_loss_score:.3f} ppl={perplexity_score:.3f} "
                f"syntax={syntax_score:.3f} size_pen={size_penalty:.3f})")
    return result
