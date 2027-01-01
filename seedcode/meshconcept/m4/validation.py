"""Independent external validation of discovered hypotheses.

Validation always collects new external observations (never internal simulations), uses
unseen interventions and a fresh environment process instance with the same public
scenario structure but an independent sampling seed, and compares predictions against
observed outcomes with explicit tolerances.
"""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.observation import EnvironmentDescription, Observation

VALIDATION_TOLERANCE_DEFAULT = 0.03


def action_key(action: Mapping[str, Any]) -> str:
    return json.dumps({str(k): action[k] for k in sorted(action)},
                      separators=(",", ":"), sort_keys=True)


def _sample_value(spec: dict[str, Any], rng: np.random.Generator) -> Any:
    if spec.get("kind") == "categorical":
        values = list(spec["values"])
        return int(values[int(rng.integers(0, len(values)))])
    lower = spec.get("lower")
    upper = spec.get("upper")
    if lower is None or upper is None:
        return float(rng.uniform(-2.0, 2.0))
    return float(rng.uniform(float(lower), float(upper)))


def generate_validation_actions(
    description: EnvironmentDescription, hypothesis: Hypothesis, *,
    n_random: int = 6, rng: np.random.Generator | None = None,
    exclude_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    rng = rng or np.random.default_rng(0)
    excluded = set(exclude_keys or ())
    actions: list[dict[str, Any]] = []
    seen: set[str] = set()
    if description.schema == "categorical":
        target = hypothesis.output
        names = [v for v in description.variable_names() if v != target]
        specs = {v["name"]: v for v in description.variables}
        # Boundary/corner assignments plus random full assignments.
        for value in (0, 3):
            action = {name: int(value) for name in names}
            key = action_key(action)
            if key not in seen and key not in excluded:
                seen.add(key); actions.append(action)
        pattern_a = {name: int(i % 4) for i, name in enumerate(names)}
        pattern_b = {name: int(3 - (i % 4)) for i, name in enumerate(names)}
        for action in (pattern_a, pattern_b):
            key = action_key(action)
            if key not in seen and key not in excluded:
                seen.add(key); actions.append(action)
        attempts = 0
        while len(actions) < n_random + 4 and attempts < n_random * 40 + 100:
            attempts += 1
            action = {name: _sample_value(specs[name], rng) for name in names}
            key = action_key(action)
            if key in seen or key in excluded:
                continue
            seen.add(key); actions.append(action)
        return actions
    # Continuous input/output schema.
    input_names = list(description.inputs)
    specs = {v["name"]: v for v in description.variables}
    # Corners and edges in input bounds.
    bounds = []
    for name in input_names:
        lo, hi = specs[name].get("lower"), specs[name].get("upper")
        if lo is None or hi is None:
            lo, hi = -2.0, 2.0
        bounds.append((float(lo), float(hi)))
    if input_names:
        for corner in (0, 1):
            action = {name: (bounds[i][0] if corner == 0 else bounds[i][1])
                      for i, name in enumerate(input_names)}
            key = action_key(action)
            if key not in seen and key not in excluded:
                seen.add(key); actions.append(action)
        midpoint = {name: float(np.clip(0.0, bounds[i][0], bounds[i][1]))
                    for i, name in enumerate(input_names)}
        key = action_key(midpoint)
        if key not in seen and key not in excluded:
            seen.add(key); actions.append(midpoint)
        # Hypothesis threshold focus points.
        params = hypothesis.spec.get("params", {}) or {}
        if "t" in params:
            t = float(params["t"])
            action = {name: float(np.clip(t + (0.01 if corner == 0 else -0.01),
                                          bounds[i][0], bounds[i][1]))
                      for i, name in enumerate(input_names)}
            action[input_names[0]] = float(np.clip(t + 0.05, *bounds[0]))
            key = action_key(action)
            if key not in seen and key not in excluded:
                seen.add(key); actions.append(action)
    attempts = 0
    while len(actions) < n_random + 3 and attempts < n_random * 40 + 100:
        attempts += 1
        action = {name: _sample_value(specs[name], rng) for name in input_names}
        key = action_key(action)
        if key in seen or key in excluded:
            continue
        seen.add(key); actions.append(action)
    return actions


def compare_predictions(hypothesis: Hypothesis, actions: Sequence[Mapping[str, Any]],
                        observations: Sequence[Observation], *,
                        tolerance: float | None = None) -> dict[str, Any]:
    tol = float(VALIDATION_TOLERANCE_DEFAULT if tolerance is None else tolerance)
    rows = []
    mismatches = 0
    max_abs = 0.0
    sq_errors: list[float] = []
    for action, obs in zip(actions, observations):
        predicted = hypothesis.predict_mapping(obs.variables)
        observed = obs.variables.get(hypothesis.output)
        if hypothesis.kind == "categorical":
            correct = predicted == observed
            abs_err = 0.0 if correct else 1.0
        else:
            abs_err = abs(float(predicted) - float(observed))
            correct = bool(np.isfinite(abs_err) and abs_err <= tol)
            sq_errors.append(float((float(predicted) - float(observed)) ** 2))
        if not correct:
            mismatches += 1
        max_abs = max(max_abs, float(abs_err))
        rows.append({"action": dict(action), "predicted": predicted,
                     "observed": observed, "correct": bool(correct),
                     "abs_error": float(abs_err),
                     "observation_id": obs.observation_id})
    n = max(1, len(rows))
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "output": hypothesis.output,
        "kind": hypothesis.kind,
        "tolerance": tol if hypothesis.kind != "categorical" else 0.0,
        "n_actions": len(rows),
        "n_mismatches": int(mismatches),
        "accuracy": float(1.0 - mismatches / n),
        "max_abs_error": float(max_abs),
        "rmse": float(math.sqrt(float(np.mean(sq_errors))) if sq_errors else 0.0),
        "passed": bool(len(rows) > 0 and mismatches == 0),
        "rows": rows,
    }


def validate_hypothesis_external(
    *, environment: str, scenario_seed: int, sampling_seed: int | None,
    description: EnvironmentDescription, hypothesis: Hypothesis,
    actions: Sequence[Mapping[str, Any]] | None = None, n_experiments: int = 6,
    rng: np.random.Generator | None = None, tolerance: float | None = None,
    exclude_keys: set[str] | None = None, max_experiments: int | None = None,
) -> tuple[dict[str, Any], list[Observation]]:
    """Run validation on a fresh isolated environment instance with unseen actions."""
    rng = rng or np.random.default_rng([int(scenario_seed), 9001])
    chosen_actions = list(actions or generate_validation_actions(
        description, hypothesis, n_random=int(n_experiments), rng=rng,
        exclude_keys=exclude_keys))
    if max_experiments is not None:
        chosen_actions = chosen_actions[:max(0, int(max_experiments))]
    if not chosen_actions:
        return ({"hypothesis_id": hypothesis.hypothesis_id, "passed": False,
                 "reason": "no_validation_budget", "n_actions": 0,
                 "accuracy": 0.0, "n_mismatches": 0, "rows": [],
                 "independent_environment_instance": True}, [])
    sampling = int(sampling_seed if sampling_seed is not None else
                   ((int(scenario_seed) * 1009 + 7919 + 17) % (2**31 - 1)))
    budget = max(len(chosen_actions), int(max_experiments or len(chosen_actions)))
    if str(environment).startswith("m51_adv_"):
        from seedcode.meshconcept.m51.adversarial_client import make_adversarial_client
        client = make_adversarial_client(
            environment, scenario_seed=int(scenario_seed),
            sampling_seed=sampling, max_experiments=budget)
    else:
        client = IsolatedEnvironmentClient(
            environment=environment, scenario_seed=int(scenario_seed),
            sampling_seed=sampling, max_experiments=budget)
    observations: list[Observation] = []
    try:
        client.describe()
        client.reset()
        for action in chosen_actions:
            observations.append(client.experiment(action))
    finally:
        client.close()
    report = compare_predictions(hypothesis, chosen_actions, observations,
                                 tolerance=tolerance)
    report.update({
        "independent_environment_instance": True,
        "validation_sampling_seed": sampling,
        "validation_scenario_seed": int(scenario_seed),
        "action_keys": [action_key(a) for a in chosen_actions],
        "evidence_ids": [o.observation_id for o in observations],
    })
    return report, observations
