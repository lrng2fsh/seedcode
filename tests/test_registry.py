"""Tests for SQLite experiment registry."""
import tempfile
from pathlib import Path
from seedcode.core.registry import ExperimentRegistry


def _sample_record(ind_id: str = "abc123", gen: int = 0, fitness: float = 1.0) -> dict:
    return {
        "id": ind_id,
        "generation": gen,
        "parent_ids": [],
        "config": {"name": f"test_{ind_id}"},
        "fitness_score": fitness,
        "eval_metrics": {"val_loss": 2.0},
        "mutation_history": ["lr mutated"],
        "crossover_history": [],
        "artifact_path": None,
        "created_at": "2026-01-01T00:00:00",
    }


def test_registry_insert_and_get():
    with tempfile.TemporaryDirectory() as tmp:
        with ExperimentRegistry(Path(tmp) / "test.db") as reg:
            reg.insert(_sample_record("id1", fitness=0.5))
            result = reg.get("id1")
            assert result is not None
            assert result["fitness_score"] == 0.5


def test_registry_get_best():
    with tempfile.TemporaryDirectory() as tmp:
        with ExperimentRegistry(Path(tmp) / "test.db") as reg:
            for i in range(5):
                reg.insert(_sample_record(f"id{i}", fitness=float(i)))
            best = reg.get_best(2)
            assert len(best) == 2
            assert best[0]["fitness_score"] == 4.0


def test_registry_stats():
    with tempfile.TemporaryDirectory() as tmp:
        with ExperimentRegistry(Path(tmp) / "test.db") as reg:
            reg.insert(_sample_record("a", gen=0, fitness=1.0))
            reg.insert(_sample_record("b", gen=1, fitness=2.0))
            stats = reg.stats()
            assert stats["total"] == 2
            assert stats["num_generations"] == 2
            assert stats["best_fitness"] == 2.0
