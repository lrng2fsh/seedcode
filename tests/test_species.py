"""Tests for species / niching system."""
from seedcode.evolution.individual import Individual
from seedcode.evolution.species import Species, config_distance, assign_species
from seedcode.core.config import ExperimentConfig


def test_config_distance_identical():
    a = ExperimentConfig()
    b = ExperimentConfig()
    assert config_distance(a, b) == 0.0


def test_config_distance_different():
    a = ExperimentConfig()
    b = ExperimentConfig()
    b.model.hidden_size = 256
    b.model.num_layers = 6
    dist = config_distance(a, b)
    assert dist > 0.0


def test_assign_species_single():
    cfg = ExperimentConfig()
    inds = [Individual(id=f"i{i}", config=cfg.clone(), fitness_score=float(i)) for i in range(5)]
    species = assign_species(inds, [], threshold=0.3)
    # All identical configs should be one species
    assert len(species) == 1
    assert len(species[0].members) == 5


def test_assign_species_multiple():
    inds = []
    for i in range(3):
        cfg = ExperimentConfig()
        cfg.model.hidden_size = 32
        cfg.model.num_layers = 1
        inds.append(Individual(id=f"small{i}", config=cfg, fitness_score=0.5))
    for i in range(3):
        cfg = ExperimentConfig()
        cfg.model.hidden_size = 256
        cfg.model.num_layers = 6
        inds.append(Individual(id=f"big{i}", config=cfg, fitness_score=0.8))
    species = assign_species(inds, [], threshold=0.2)
    assert len(species) >= 2


def test_species_stagnation():
    cfg = ExperimentConfig()
    ind = Individual(config=cfg, fitness_score=1.0)
    sp = Species(id=0, representative=ind, members=[ind], best_fitness=2.0)
    # Fitness didn't improve
    assign_species([ind], [sp], threshold=0.5)
    assert sp.stagnation_count == 1
