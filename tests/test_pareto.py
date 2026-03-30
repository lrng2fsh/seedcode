"""Tests for Pareto frontier computation."""
from seedcode.evolution.individual import Individual
from seedcode.evolution.pareto import dominates, compute_pareto_front, render_pareto_ascii
from seedcode.core.config import ExperimentConfig


def test_dominates_max():
    assert dominates([3.0, 2.0], [2.0, 1.0], ["max", "max"]) is True
    assert dominates([2.0, 1.0], [3.0, 2.0], ["max", "max"]) is False


def test_dominates_mixed():
    # a: fitness=3 (max better), params=100 (min better)
    # b: fitness=2, params=200
    assert dominates([3.0, 100.0], [2.0, 200.0], ["max", "min"]) is True


def test_dominates_equal():
    assert dominates([1.0, 1.0], [1.0, 1.0], ["max", "max"]) is False


def test_pareto_front():
    inds = []
    configs = []
    for i, (fit, hs) in enumerate([(3.0, 32), (2.0, 64), (1.0, 128), (2.5, 32)]):
        cfg = ExperimentConfig()
        cfg.model.hidden_size = hs
        cfg.model.num_layers = 1
        cfg.model.vocab_size = 100
        ind = Individual(id=f"ind{i}", fitness_score=fit, config=cfg)
        inds.append(ind)

    front = compute_pareto_front(inds, ["fitness", "param_count"], ["max", "min"])
    front_ids = {ind.id for ind in front}
    # ind0 (fit=3, small) and ind3 (fit=2.5, small) should be on front
    assert "ind0" in front_ids
    assert len(front) >= 1


def test_render_pareto_ascii():
    cfg = ExperimentConfig()
    cfg.model.hidden_size = 32
    cfg.model.num_layers = 1
    cfg.model.vocab_size = 100
    inds = [Individual(id="a", fitness_score=1.0, config=cfg)]
    front = inds[:]
    output = render_pareto_ascii(inds, front)
    assert "★" in output or "Pareto" in output.lower() or "front" in output.lower()
