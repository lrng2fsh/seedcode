"""Tests for island model."""
from seedcode.evolution.individual import Individual
from seedcode.evolution.islands import Island, IslandManager
from seedcode.core.config import ExperimentConfig


def test_island_manager_distribute():
    mgr = IslandManager(num_islands=3)
    cfg = ExperimentConfig()
    pop = [Individual(id=f"i{i}", config=cfg.clone(), fitness_score=float(i)) for i in range(9)]
    mgr.distribute(pop)
    total = sum(len(isl.population) for isl in mgr.islands)
    assert total == 9
    for isl in mgr.islands:
        assert len(isl.population) == 3


def test_island_migration():
    mgr = IslandManager(num_islands=2, migration_rate=0.5, migration_interval=1)
    cfg = ExperimentConfig()
    pop = [Individual(id=f"i{i}", config=cfg.clone(), fitness_score=float(i)) for i in range(6)]
    mgr.distribute(pop)
    before = sum(len(isl.population) for isl in mgr.islands)
    migrations = mgr.migrate(generation=1)
    after = sum(len(isl.population) for isl in mgr.islands)
    assert migrations > 0
    assert after == before  # fixed population capacity


def test_island_gather():
    mgr = IslandManager(num_islands=2)
    cfg = ExperimentConfig()
    pop = [Individual(id=f"i{i}", config=cfg.clone()) for i in range(4)]
    mgr.distribute(pop)
    gathered = mgr.gather()
    assert len(gathered) == 4


def test_island_summary():
    mgr = IslandManager(num_islands=2)
    summary = mgr.summary()
    assert len(summary) == 2
    assert "id" in summary[0]


def test_redistribution_does_not_accumulate():
    mgr = IslandManager(num_islands=2)
    pop = [Individual(id=str(i)) for i in range(6)]
    mgr.distribute(pop)
    mgr.distribute(pop)
    assert len(mgr.gather()) == 6


def test_zero_migration_rate():
    mgr = IslandManager(num_islands=2, migration_rate=0, migration_interval=1)
    mgr.distribute([Individual() for _ in range(4)])
    assert mgr.migrate(1) == 0
