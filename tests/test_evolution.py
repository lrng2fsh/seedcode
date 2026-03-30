"""Tests for evolution components."""
import random
from seedcode.core.config import ExperimentConfig, EvolutionConfig
from seedcode.evolution.individual import Individual
from seedcode.evolution.mutation import mutate
from seedcode.evolution.crossover import crossover
from seedcode.evolution.selection import tournament_select, topk_select, roulette_select


def test_individual_creation():
    ind = Individual(generation=0)
    assert len(ind.id) == 12
    assert ind.generation == 0
    assert ind.fitness_score == 0.0


def test_individual_to_dict():
    ind = Individual(generation=1, fitness_score=0.5)
    d = ind.to_dict()
    assert d["generation"] == 1
    assert d["fitness_score"] == 0.5


def test_mutation():
    random.seed(42)
    cfg = ExperimentConfig()
    evo_cfg = EvolutionConfig(mutation_rate=1.0)  # force all mutations
    mutated, history = mutate(cfg, evo_cfg)
    # At least some mutations should have been applied
    assert len(history) > 0
    # hidden_size must be divisible by num_heads
    assert mutated.model.hidden_size % mutated.model.num_heads == 0


def test_crossover():
    random.seed(42)
    a = ExperimentConfig()
    a.model.hidden_size = 64
    b = ExperimentConfig()
    b.model.hidden_size = 128
    b.model.num_layers = 4
    child, history = crossover(a, b)
    assert child.model.hidden_size % child.model.num_heads == 0
    assert len(history) > 0


def test_tournament_selection():
    pop = [Individual(fitness_score=i) for i in range(10)]
    random.seed(42)
    selected = tournament_select(pop, tournament_size=3)
    assert selected.fitness_score >= 0


def test_topk_selection():
    pop = [Individual(fitness_score=float(i)) for i in range(10)]
    top = topk_select(pop, k=3)
    assert len(top) == 3
    assert top[0].fitness_score == 9.0


def test_roulette_selection():
    pop = [Individual(fitness_score=float(i)) for i in range(1, 11)]
    random.seed(42)
    selected = roulette_select(pop)
    assert selected.fitness_score > 0
