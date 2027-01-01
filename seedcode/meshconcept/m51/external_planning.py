"""Committed environmental interventions and outcome-only plan verification.

Concept application is inference. Only an explicit intervention is executable.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence


def _seal(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def commit_intervention_plan(world, *, initial: Mapping[str, Any],
                             initial_observation_id: str,
                             goal: Mapping[str, Any], controllable: str,
                             values: Sequence[Any], fixed_inputs: Sequence[str],
                             concept_ids: Sequence[str],
                             endogenous_targets: Sequence[str]) -> dict[str, Any]:
    """Search permissible interventions using internal predictions only."""
    if not goal or controllable not in fixed_inputs or controllable in endogenous_targets:
        raise ValueError("invalid planning contract")
    if set(goal) & set(fixed_inputs):
        raise ValueError("goal must concern an environmental outcome")
    if any(name not in initial for name in fixed_inputs):
        raise ValueError("missing pre-event input")
    if not values:
        raise ValueError("no allowed environmental actions")
    candidates = []
    for value in values:
        intervention = {name: initial[name] for name in fixed_inputs}
        intervention[controllable] = value
        state = dict(initial); state.update(intervention)
        for cid in concept_ids:
            result = world.apply_concept(state, cid)
            if result.transition_status not in ("PREDICTED", "HYPOTHETICAL"):
                break
            state = result.values
        else:
            candidates.append({"action": intervention,
                               "predicted_terminal_state": state})
    matches = [row for row in candidates if all(
        row["predicted_terminal_state"].get(name) == expected
        for name, expected in goal.items())]
    chosen = matches[0] if matches else None
    record = {"plan_id": f"plan-{len(world.prediction_commitments)+1}",
              "initial_observation_id": initial_observation_id,
              "initial_state": {name: initial[name] for name in fixed_inputs},
              "goal": dict(goal), "kind": "environmental_intervention",
              "action": chosen["action"] if chosen else None,
              "predicted_terminal_state": (chosen["predicted_terminal_state"]
                                           if chosen else None),
              "candidate_actions_evaluated": len(values),
              "status": "COMMITTED" if chosen else "NO_PLAN"}
    record["commitment_sha256"] = _seal(record)
    return record


def execute_and_verify_plan(record: Mapping[str, Any], client,
                            *, permitted_actions: Sequence[str]) -> dict[str, Any]:
    """Execute a committed action once; never invoke the world model here."""
    seal = record.get("commitment_sha256")
    body = {k: v for k, v in record.items() if k != "commitment_sha256"}
    if _seal(body) != seal:
        raise ValueError("plan commitment changed")
    if record.get("status") != "COMMITTED" or not record.get("action"):
        return {"status": "NO_PLAN", "verified": False, "executed": False,
                "plan_id": record.get("plan_id")}
    action = record["action"]
    if set(action) - set(permitted_actions):
        return {"status": "INVALID_ACTION", "verified": False, "executed": False,
                "plan_id": record["plan_id"], "invalid_fields": sorted(
                    set(action) - set(permitted_actions))}
    try:
        observation = client.experiment(action)
    except Exception as exc:
        return {"status": "ACTION_FAILED", "verified": False, "executed": False,
                "plan_id": record["plan_id"], "error": str(exc)}
    if observation.source != "external":
        return {"status": "INVALID_OUTCOME_SOURCE", "verified": False,
                "executed": True, "plan_id": record["plan_id"]}
    actual = {name: observation.variables.get(name) for name in record["goal"]}
    correct = all(actual[name] == expected for name, expected in record["goal"].items())
    return {"status": "VERIFIED" if correct else "GOAL_MISMATCH",
            "verified": bool(correct), "executed": True,
            "plan_id": record["plan_id"], "commitment_sha256": seal,
            "observation_id": observation.observation_id,
            "actual_goal_fields": actual, "goal": dict(record["goal"]),
            "action": dict(action)}
