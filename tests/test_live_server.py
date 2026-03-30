"""Tests for live server state management (non-network)."""
from seedcode.ui.live_server import update_live_state, _live_state, _state_lock


def test_update_live_state():
    # Reset state
    with _state_lock:
        _live_state["generations"] = []
        _live_state["best_fitness_history"] = []

    update_live_state(
        generation=0,
        population_data=[{"id": "a", "fitness_score": 0.5}],
        best_fitness=0.5,
        status="running",
    )

    with _state_lock:
        assert _live_state["current_generation"] == 0
        assert _live_state["status"] == "running"
        assert len(_live_state["best_fitness_history"]) == 1
        assert _live_state["best_fitness_history"][0]["best_fitness"] == 0.5
