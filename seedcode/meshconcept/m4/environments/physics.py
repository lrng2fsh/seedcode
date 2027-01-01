"""Hidden minimal 1-D friction physics environment (evaluator/worker side only).

Public interface uses generic continuous variable names ``x0`` (applied force) and ``x1``
(initial velocity), plus response ``y0`` (acceleration); the mapping from generic names to
physical roles, and hidden mass/friction/gravity, are never exposed to the agent.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

import numpy as np

try:
    from .numerical import physics_acceleration
except ImportError:  # standalone worker import path
    from numerical import physics_acceleration  # type: ignore

INPUT_NAMES = ("x0", "x1")
OUTPUT_NAMES = ("y0",)
BOUNDS = {0: (-12.0, 12.0), 1: (-6.0, 6.0)}


class PhysicsWorld:
    def __init__(self, spec: Mapping[str, Any], *, sampling_seed: int,
                 max_experiments: int):
        self.spec = copy.deepcopy(dict(spec))
        self.sampling_seed = int(sampling_seed)
        self.max_experiments = int(max_experiments)
        self.rng = np.random.default_rng([self.sampling_seed, 4403])
        self.experiment_count = 0
        self.initial_count = int(self.spec.get("initial_observations", 24))
        self._obs_counter = 0
        self.mass = float(self.spec["mass"])
        self.mu = float(self.spec["friction_coefficient"])
        self.gravity = float(self.spec["gravity"])
        self.friction_force = self.mu * self.mass * self.gravity

    def describe(self) -> dict[str, Any]:
        variables = [
            {"name": name, "kind": "continuous", "lower": BOUNDS[i][0],
             "upper": BOUNDS[i][1], "manipulable": True}
            for i, name in enumerate(INPUT_NAMES)
        ] + [{"name": "y0", "kind": "continuous", "lower": None, "upper": None,
              "manipulable": False}]
        return {
            "environment": "physics",
            "schema": "continuous",
            "variables": variables,
            "inputs": list(INPUT_NAMES),
            "outputs": list(OUTPUT_NAMES),
            "manipulable": list(INPUT_NAMES),
            "max_experiments": self.max_experiments,
            "initial_observations": self.initial_count,
            "extra": {"input_bounds": {"x0": list(BOUNDS[0]), "x1": list(BOUNDS[1])}},
        }

    def reset(self) -> list[dict[str, Any]]:
        self.rng = np.random.default_rng([self.sampling_seed, 4403])
        self.experiment_count = 0
        self._obs_counter = 0
        rows = []
        # A small structured support (including zero initial velocity and near-static
        # force points) is part of the initial public observation batch so that static
        # friction can be identified as well as the moving-block slope.
        structured = [(0.0, 0.0), (-8.0, 0.0), (8.0, 0.0), (-3.0, 0.0),
                      (3.0, 0.0), (0.0, 2.0), (0.0, -2.0), (5.0, -1.0)]
        for idx in range(self.initial_count):
            if idx < len(structured):
                inputs = np.asarray(structured[idx], dtype=np.float64)
            else:
                inputs = self._sample_inputs()
            rows.append(self._observation(inputs, self._compute(inputs), {}))
        return rows

    def _sample_inputs(self) -> np.ndarray:
        return np.asarray([self.rng.uniform(*BOUNDS[0]), self.rng.uniform(*BOUNDS[1])],
                          dtype=np.float64)

    def _compute(self, inputs: np.ndarray) -> np.ndarray:
        acceleration = physics_acceleration(
            np.asarray([inputs[0]]), np.asarray([inputs[1]]),
            mass=self.mass, friction_force=self.friction_force)
        noise = float(self.spec.get("observation_noise_std", 0.0))
        value = float(acceleration[0])
        if noise > 0.0:
            value += float(self.rng.normal(0.0, noise))
        return np.asarray([value], dtype=np.float64)

    def _observation(self, inputs: np.ndarray, outputs: np.ndarray,
                     intervention: Mapping[str, float]) -> dict[str, Any]:
        self._obs_counter += 1
        return {
            "observation_id": f"phy_{self.sampling_seed}_{self._obs_counter}",
            "variables": {"x0": float(inputs[0]), "x1": float(inputs[1]),
                          "y0": float(outputs[0])},
            "intervention": {str(k): float(v) for k, v in intervention.items()},
            "source": "external",
            "step": int(self.experiment_count),
            "metadata": {},
        }

    def experiment(self, intervention: Mapping[str, Any]) -> dict[str, Any]:
        if self.experiment_count >= self.max_experiments:
            raise RuntimeError("budget_exhausted")
        clean: dict[str, float] = {}
        for key, value in dict(intervention or {}).items():
            if key not in INPUT_NAMES:
                raise ValueError("invalid variable")
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise ValueError("invalid continuous value")
            val = float(value)
            idx = INPUT_NAMES.index(key)
            lo, hi = BOUNDS[idx]
            if not np.isfinite(val) or val < lo - 1e-9 or val > hi + 1e-9:
                raise ValueError("value out of bounds")
            clean[str(key)] = float(np.clip(val, lo, hi))
        self.experiment_count += 1
        inputs = self._sample_inputs()
        for key, value in clean.items():
            inputs[INPUT_NAMES.index(key)] = value
        return self._observation(inputs, self._compute(inputs), clean)

    def ground_truth(self) -> dict[str, Any]:
        relation = {
            "kind": "numeric", "template": "physics_friction", "output": "y0",
            "input_vars": ["x0", "x1"], "force_var": "x0", "velocity_var": "x1",
            "params": {"m": self.mass, "f": self.friction_force,
                       "eps": 1e-9},
        }
        return {
            "environment": "physics",
            "spec": copy.deepcopy(self.spec),
            "relations": [relation],
            "regime_relations": [],
            "variant": "physics",
            "identifiable": True,
            "profile": "physics",
            "outputs": ["y0"],
            "relevant_variables": ["x0", "x1"],
            "hidden_parameters": {
                "mass": self.mass, "friction_coefficient": self.mu,
                "gravity": self.gravity, "friction_force_product": self.friction_force,
                "equivalence_class_note": "Acceleration observations identify mass and the "
                                          "product mu*g separately, but not mu and g "
                                          "individually; (mu, g) is an equivalence class "
                                          "with fixed product mu*g.",
            },
            "hidden_fields": ["mass", "friction_coefficient", "gravity"],
        }

    def true_values(self, target: str, inputs: list[dict[str, float]]) -> list[float]:
        out = []
        for row in inputs:
            arr = np.asarray([float(row.get("x0", 0.0))], dtype=np.float64)
            vel = np.asarray([float(row.get("x1", 0.0))], dtype=np.float64)
            acc = physics_acceleration(arr, vel, mass=self.mass,
                                       friction_force=self.friction_force)
            out.append(float(acc[0]))
        return out
