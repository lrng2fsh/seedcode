"""Bounded budget and stage cost estimation for progressive acquisition."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass
class AcquisitionBudget:
    max_observations: int = 512
    max_search_candidates: int = 3000
    max_neural_updates: int = 400
    max_wall_seconds: float = 30.0
    max_storage_bytes: int = 50_000_000
    observations_used: int = 0
    search_candidates_used: int = 0
    neural_updates_used: int = 0
    failed_candidate_seconds: float = 0.0
    started: float = field(default_factory=time.perf_counter)
    stage_costs: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed)

    @property
    def remaining_updates(self) -> int:
        return max(0, self.max_neural_updates - self.neural_updates_used)

    @property
    def remaining_candidates(self) -> int:
        return max(0, self.max_search_candidates - self.search_candidates_used)

    def consume(self, *, observations: int = 0, candidates: int = 0,
                updates: int = 0) -> None:
        self.observations_used += int(observations)
        self.search_candidates_used += int(candidates)
        self.neural_updates_used += int(updates)

    def remaining_cost_fraction(self) -> float:
        if self.max_wall_seconds <= 0:
            return 0.0
        return self.remaining_seconds / self.max_wall_seconds


def estimate_stage_cost(stage: str, public: Mapping[str, Any], *,
                        device: str = "cpu", hidden_dim: int = 32,
                        steps: int = 220) -> dict[str, float]:
    n_rows = len(public.get("train_rows") or [])
    n_features = max(1, len(public.get("input_names") or []))
    is_cat = public.get("kind") == "categorical"
    if stage == "REUSE":
        return {"estimated_seconds": 0.003, "estimated_updates": 0,
                "estimated_candidates": 0, "estimated_observations": 0}
    if stage == "ADAPT":
        return {"estimated_seconds": 0.05, "estimated_updates": 0,
                "estimated_candidates": 120, "estimated_observations": 0}
    if stage == "COMPOSE":
        return {"estimated_seconds": 0.03, "estimated_updates": 0,
                "estimated_candidates": 36, "estimated_observations": 0}
    if stage == "LOW_SYMBOLIC":
        return {"estimated_seconds": 0.04 if is_cat else 0.08,
                "estimated_updates": 0, "estimated_candidates": 300,
                "estimated_observations": 0}
    if stage == "THRESHOLD":
        return {"estimated_seconds": 0.06 if not is_cat else 0.02,
                "estimated_updates": 0, "estimated_candidates": 800,
                "estimated_observations": 0}
    if stage == "SMALL_NEURAL":
        est = 0.05 + 0.00035 * int(hidden_dim) * int(steps) * (1.0 if is_cat else 1.3)
        if str(device).startswith("cuda"):
            est *= 1.35  # tiny models often pay CUDA synchronization/launch overhead
        return {"estimated_seconds": est, "estimated_updates": int(steps),
                "estimated_candidates": 1, "estimated_observations": 0}
    if stage == "LARGE_NEURAL":
        est = 0.12 + 0.0012 * int(hidden_dim) * int(steps) * (1.0 if is_cat else 1.4)
        if str(device).startswith("cuda"):
            est *= 1.15
        return {"estimated_seconds": est, "estimated_updates": int(steps),
                "estimated_candidates": 1, "estimated_observations": 0}
    if stage == "HYBRID_RESIDUAL":
        est = 0.10 + 0.0010 * int(hidden_dim) * int(steps)
        return {"estimated_seconds": est, "estimated_updates": int(steps),
                "estimated_candidates": 1, "estimated_observations": 0}
    return {"estimated_seconds": 0.05, "estimated_updates": 0,
            "estimated_candidates": 10, "estimated_observations": 0}


def expected_information_gain(stage: str, public: Mapping[str, Any], *,
                              current_validation: float = 0.0,
                              target: float = 0.90) -> float:
    kind = str(public.get("kind"))
    gap = max(0.0, float(target) - float(current_validation))
    if stage in ("REUSE", "ADAPT", "COMPOSE"):
        return min(1.0, gap + 0.05)
    if stage in ("LOW_SYMBOLIC", "THRESHOLD"):
        return min(1.0, gap * 0.9 + (0.12 if kind == "categorical" else 0.08))
    if stage == "SMALL_NEURAL":
        return min(1.0, gap * 0.7 + 0.05)
    if stage in ("LARGE_NEURAL", "HYBRID_RESIDUAL"):
        return min(1.0, gap * 0.85 + 0.05)
    return min(1.0, gap)


def should_escalate(stage: str, public: Mapping[str, Any], *,
                    current_validation: float, target: float,
                    budget: AcquisitionBudget, device: str = "cpu",
                    hidden_dim: int = 32, steps: int = 220,
                    min_candidate_budget_fraction: float = 0.15) -> dict[str, Any]:
    estimate = estimate_stage_cost(stage, public, device=device, hidden_dim=hidden_dim,
                                   steps=steps)
    gain = expected_information_gain(stage, public, current_validation=current_validation,
                                     target=target)
    allowed = (budget.remaining_seconds > estimate["estimated_seconds"] and
               budget.remaining_cost_fraction() > min_candidate_budget_fraction and
               budget.remaining_updates >= estimate["estimated_updates"] and
               budget.remaining_candidates >= min(estimate["estimated_candidates"], 0))
    justified = gain > 0.005 and float(current_validation) < float(target)
    return {"stage": stage, "estimate": estimate,
            "expected_information_gain": float(gain),
            "budget_allows": bool(allowed), "justified": bool(justified),
            "escalate": bool(allowed and justified),
            "remaining_budget_seconds": float(budget.remaining_seconds)}
