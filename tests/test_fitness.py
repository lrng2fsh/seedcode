"""Tests for fitness scoring."""
from seedcode.core.config import FitnessConfig
from seedcode.evaluation.evaluator import EvalMetrics
from seedcode.evaluation.fitness import compute_fitness


def test_fitness_basic():
    metrics = EvalMetrics(
        val_loss=2.0,
        perplexity=7.0,
        syntax_valid_rate=0.5,
        completion_score=0.3,
    )
    config = FitnessConfig()
    result = compute_fitness(metrics, config, param_count=10000, train_seconds=60)
    assert result.total_score > 0
    assert result.val_loss_score > 0
    assert result.size_penalty >= 0


def test_fitness_lower_loss_is_better():
    config = FitnessConfig()
    good = EvalMetrics(val_loss=1.0, perplexity=3.0, syntax_valid_rate=0.8)
    bad = EvalMetrics(val_loss=5.0, perplexity=100.0, syntax_valid_rate=0.1)
    f_good = compute_fitness(good, config)
    f_bad = compute_fitness(bad, config)
    assert f_good.total_score > f_bad.total_score
