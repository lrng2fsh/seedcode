"""Tests for fitness landscape mapping."""
from seedcode.evolution.individual import Individual
from seedcode.evolution.landscape import (
    extract_features, pca_2d, map_landscape, render_landscape_ascii,
)
from seedcode.core.config import ExperimentConfig


def _make_population(n=10):
    inds = []
    for i in range(n):
        cfg = ExperimentConfig()
        cfg.model.hidden_size = 32 + i * 16
        cfg.model.num_layers = 1 + (i % 4)
        cfg.training.learning_rate = 1e-4 * (i + 1)
        inds.append(Individual(id=f"ind{i}", config=cfg, fitness_score=float(i) * 0.1))
    return inds


def test_extract_features():
    cfg = ExperimentConfig()
    ind = Individual(config=cfg)
    features = extract_features(ind)
    assert len(features) == 5
    assert all(isinstance(f, float) for f in features)


def test_pca_2d():
    features = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    projected = pca_2d(features)
    assert len(projected) == 3
    assert all(len(p) == 2 for p in projected)


def test_map_landscape():
    pop = _make_population(10)
    landscape = map_landscape(pop)
    assert len(landscape["points"]) == 10
    assert landscape["stats"]["num_points"] == 10
    assert landscape["stats"]["num_peaks"] >= 1


def test_render_landscape_ascii():
    pop = _make_population(10)
    landscape = map_landscape(pop)
    output = render_landscape_ascii(landscape)
    assert "Landscape" in output or "PC1" in output
