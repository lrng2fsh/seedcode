"""Tests for dashboard rendering (non-interactive parts)."""
from seedcode.evolution.individual import Individual
from seedcode.lineage.tracker import LineageTracker
from seedcode.ui.dashboard import (
    render_header, render_summary, render_generation_table,
    render_top_individuals, render_fitness_trend, bar_chart,
)


def _make_tracker() -> LineageTracker:
    tracker = LineageTracker()
    for i in range(5):
        tracker.add(Individual(id=f"ind{i}", generation=0, fitness_score=float(i) * 0.2))
    for i in range(5):
        tracker.add(Individual(
            id=f"ind1{i}", generation=1, fitness_score=float(i) * 0.3,
            parent_ids=[f"ind{i}"], mutation_history=["lr mutated"],
        ))
    return tracker


def test_render_header():
    assert "SeedCode" in render_header()


def test_render_summary():
    tracker = _make_tracker()
    output = render_summary(tracker)
    assert "Total individuals" in output


def test_render_generation_table():
    tracker = _make_tracker()
    output = render_generation_table(tracker, 0)
    assert "Generation 0" in output


def test_render_top_individuals():
    tracker = _make_tracker()
    output = render_top_individuals(tracker, 3)
    assert "#1" in output or "Top" in output


def test_render_fitness_trend():
    tracker = _make_tracker()
    output = render_fitness_trend(tracker)
    assert "Gen" in output


def test_bar_chart():
    bar = bar_chart(0.5, 1.0, width=20)
    assert len(bar) > 0
