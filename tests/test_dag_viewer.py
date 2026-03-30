"""Tests for DAG viewer."""
import tempfile
from pathlib import Path
from seedcode.evolution.individual import Individual
from seedcode.lineage.tracker import LineageTracker
from seedcode.lineage.dag_viewer import render_ascii_dag, export_html_dag


def _make_tracker() -> LineageTracker:
    tracker = LineageTracker()
    p1 = Individual(id="parent1", generation=0, fitness_score=0.5)
    p2 = Individual(id="parent2", generation=0, fitness_score=0.8)
    c1 = Individual(id="child1", generation=1, parent_ids=["parent1", "parent2"],
                    fitness_score=0.9, mutation_history=["lr mutated"])
    tracker.add_all([p1, p2, c1])
    return tracker


def test_ascii_dag():
    tracker = _make_tracker()
    output = render_ascii_dag(tracker)
    assert "Generation 0" in output
    assert "Generation 1" in output
    assert "parent1" in output or "parent1"[:8] in output


def test_html_export():
    tracker = _make_tracker()
    with tempfile.TemporaryDirectory() as tmp:
        path = export_html_dag(tracker, Path(tmp) / "dag.html")
        assert Path(path).exists()
        content = Path(path).read_text()
        assert "SeedCode Lineage DAG" in content
        assert "parent1" in content
