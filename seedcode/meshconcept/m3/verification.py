"""Independent verification utilities for M3.

Symbolic verifiers use exact world transition rules and concept specs only for benchmark
ground truth/label construction (never as learned inference answers). Prediction verifiers
compare internal predicted states against external goals/observations; a world model never
validates its own predictions as ground truth.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m22.world import ConceptSpec, N_VARIABLES, apply_concept


@dataclass
class VerificationResult:
    verified: bool
    mismatch_count: int
    mismatched_variables: list[int]
    compared_variables: list[int]
    observed: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"verified": bool(self.verified), "mismatch_count": int(self.mismatch_count),
                "mismatched_variables": list(self.mismatched_variables),
                "compared_variables": list(self.compared_variables),
                "observed": dict(self.observed)}


def verify_goal(predicted_state: np.ndarray, goal_state: np.ndarray,
                *, observable_mask: Sequence[bool] | None = None,
                source: str = "desired_goal") -> VerificationResult:
    pred = np.asarray(predicted_state, dtype=np.int64)
    goal = np.asarray(goal_state, dtype=np.int64)
    mask = list(observable_mask) if observable_mask is not None else [True] * N_VARIABLES
    compared = [i for i in range(N_VARIABLES) if bool(mask[i])]
    mismatches = [i for i in compared if int(pred[i]) != int(goal[i])]
    return VerificationResult(
        verified=len(mismatches) == 0, mismatch_count=len(mismatches),
        mismatched_variables=mismatches, compared_variables=compared,
        observed={"source": source, "predicted_state": pred.tolist(),
                  "goal_state": goal.tolist(), "observable_mask": mask})


def verify_against_observation(prediction: np.ndarray, observation: np.ndarray,
                               *, observable_mask: Sequence[bool] | None = None
                               ) -> VerificationResult:
    return verify_goal(prediction, observation, observable_mask=observable_mask,
                       source="external_observation")


def independent_exists_within_horizon(
    concept_specs: Sequence[ConceptSpec], initial_state: np.ndarray, goal_state: np.ndarray,
    *, max_depth: int = 1, max_states: int = 5000,
) -> dict[str, Any]:
    """Independent symbolic bounded BFS using exact world transition rules and the
    permitted concept vocabulary. Used only for benchmark ground truth/audit labels."""
    initial = tuple(int(v) for v in np.asarray(initial_state).tolist())
    goal = tuple(int(v) for v in np.asarray(goal_state).tolist())
    if initial == goal:
        return {"exists": True, "min_depth": 0, "expansions": 0, "exhausted": False,
                "complete": True, "max_depth": int(max_depth)}
    queue = deque([(initial, 0)])
    visited = {initial}
    expansions = 0
    exhausted = False
    while queue:
        state, depth = queue.popleft()
        if depth >= int(max_depth):
            continue
        if expansions >= int(max_states):
            exhausted = True
            break
        state_arr = np.asarray([state], dtype=np.int64)
        for spec in concept_specs:
            expansions += 1
            nxt = state_arr.copy()
            nxt[0, int(spec.target_var)] = int(apply_concept(spec, state_arr)[0])
            key = tuple(int(v) for v in nxt[0].tolist())
            if key == goal:
                return {"exists": True, "min_depth": depth + 1, "expansions": expansions,
                        "exhausted": False, "complete": True, "max_depth": int(max_depth)}
            if key not in visited:
                visited.add(key)
                queue.append((key, depth + 1))
            if expansions >= int(max_states):
                exhausted = True
                break
        if exhausted:
            break
    return {"exists": False, "min_depth": None, "expansions": expansions,
            "exhausted": exhausted, "complete": not exhausted,
            "max_depth": int(max_depth)}


def independent_plan_exists_within_horizon(
    concept_specs: Sequence[ConceptSpec], initial_state: np.ndarray, goal_state: np.ndarray,
    *, max_depth: int = 1, max_states: int = 5000,
) -> dict[str, Any]:
    return independent_exists_within_horizon(
        concept_specs, initial_state, goal_state, max_depth=max_depth,
        max_states=max_states)


__all__ = ["VerificationResult", "verify_goal", "verify_against_observation",
           "independent_exists_within_horizon", "independent_plan_exists_within_horizon"]
