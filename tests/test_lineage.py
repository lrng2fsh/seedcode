"""Tests for lineage tracking."""
import tempfile
from pathlib import Path
from seedcode.evolution.individual import Individual
from seedcode.lineage.tracker import LineageTracker


def test_lineage_add_and_get():
    tracker = LineageTracker()
    ind = Individual(generation=0, fitness_score=1.0)
    tracker.add(ind)
    record = tracker.get(ind.id)
    assert record is not None
    assert record["fitness_score"] == 1.0


def test_lineage_ancestors():
    tracker = LineageTracker()
    parent = Individual(generation=0, fitness_score=0.5)
    child = Individual(generation=1, parent_ids=[parent.id], fitness_score=0.8)
    tracker.add(parent)
    tracker.add(child)
    ancestors = tracker.get_ancestors(child.id)
    assert len(ancestors) == 1
    assert ancestors[0]["id"] == parent.id


def test_lineage_best():
    tracker = LineageTracker()
    for i in range(5):
        tracker.add(Individual(fitness_score=float(i)))
    best = tracker.get_best(2)
    assert len(best) == 2
    assert best[0]["fitness_score"] == 4.0


def test_lineage_dag():
    tracker = LineageTracker()
    p = Individual(generation=0)
    c1 = Individual(generation=1, parent_ids=[p.id])
    c2 = Individual(generation=1, parent_ids=[p.id])
    tracker.add_all([p, c1, c2])
    dag = tracker.build_dag()
    assert p.id in dag
    assert len(dag[p.id]) == 2


def test_lineage_export_load():
    tracker = LineageTracker()
    tracker.add(Individual(generation=0, fitness_score=1.0))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lineage.json"
        tracker.export_json(path)
        loaded = LineageTracker.load_json(path)
    assert loaded.summary()["total_individuals"] == 1
