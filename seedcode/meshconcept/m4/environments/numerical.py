"""Hidden continuous input/output environment (evaluator/worker side only)."""
from __future__ import annotations

import copy
from typing import Any, Mapping

import numpy as np

INPUT_NAMES = tuple(f"x{i}" for i in range(6))
OUTPUT_NAMES = ("y0", "y1")
BOUNDS = (-2.0, 2.0)


def _eval_numeric_relation(relation: Mapping[str, Any], values: Mapping[str, np.ndarray]
                           ) -> np.ndarray:
    kind = str(relation.get("kind", "numeric"))
    if kind == "outside_numeric":
        expr = str(relation.get("expression_id", "mixed_trig"))
        iv = list(relation["input_vars"])
        xs = [np.asarray(values[v], dtype=np.float64) for v in iv]
        if expr == "mixed_trig":
            return 0.8 * np.sin(2.5 * xs[0]) + 0.7 * np.cos(3.0 * xs[1]) + 0.2 * xs[0] * xs[1]
        if expr == "absolute_wave":
            return 0.9 * np.abs(np.sin(2.2 * xs[0] + 0.5)) + 0.5 * np.cos(4.0 * xs[1])
        if expr == "rational_mix":
            return (1.5 * xs[0] * xs[1] + 0.8) / (1.0 + np.exp(-2.5 * xs[2]))
        raise ValueError(f"unknown outside numeric expression {expr}")
    template = str(relation["template"])
    iv = [str(v) for v in relation.get("input_vars", [])]
    params = relation.get("params", {}) or {}

    def col(name: str) -> np.ndarray:
        return np.asarray(values[name], dtype=np.float64)

    if template == "constant":
        return np.full_like(col(iv[0]), float(params.get("a", 0.0))) if iv else \
            np.asarray([float(params.get("a", 0.0))])
    if template == "linear":
        out = np.full_like(col(iv[0]), float(params.get("a", 0.0)))
        for v in iv:
            out = out + float((params.get("b") or {}).get(v, 0.0)) * col(v)
        return out
    if template == "quadratic":
        x = col(iv[0])
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * x
                + float(params.get("c", 0.0)) * x * x)
    if template == "threshold_relu":
        x = col(iv[0])
        t = float(params.get("t", 0.0))
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * x
                + float(params.get("c", 0.0)) * np.maximum(0.0, x - t))
    if template == "interaction":
        xi, xj = col(iv[0]), col(iv[1])
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * xi
                + float(params.get("c", 0.0)) * xj
                + float(params.get("d", 0.0)) * xi * xj)
    if template == "saturation":
        x = col(iv[0])
        return float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * np.tanh(x)
    if template == "conditional_linear":
        fvar = str(relation.get("function_var", iv[0]))
        cvar = str(relation.get("context_var", iv[1]))
        xf, xc = col(fvar), col(cvar)
        high = xc >= float(params.get("t", 0.0))
        h = float(params.get("a1", 0.0)) + float(params.get("b1", 0.0)) * xf
        lo = float(params.get("a2", 0.0)) + float(params.get("b2", 0.0)) * xf
        return np.where(high, h, lo)
    if template == "physics_friction":
        force_var = str(relation.get("force_var", iv[0]))
        velocity_var = str(relation.get("velocity_var", iv[1]))
        return physics_acceleration(
            col(force_var), col(velocity_var),
            mass=float(params.get("m", 1.0)),
            friction_force=float(params.get("f", 0.0)),
            gravity=float(params.get("g", 9.81)) if "g" in params else 1.0,
            eps=float(params.get("eps", 1e-9)))
    raise ValueError(f"unknown numeric template in hidden environment: {template}")


def physics_acceleration(force: np.ndarray, velocity: np.ndarray, *, mass: float,
                         friction_force: float, gravity: float = 1.0,
                         eps: float = 1e-9) -> np.ndarray:
    """1-D block acceleration with Coulomb friction.

    ``friction_force`` is the product ``mu * m * g``; the hidden physics world stores
    ``mass``, ``mu`` and ``gravity`` separately.  For a block already moving, friction
    opposes the velocity direction.  From rest the block moves only if |F| exceeds the
    static friction threshold.
    """
    F = np.asarray(force, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    moving = np.abs(v) > eps
    direction = np.where(moving, np.sign(v), np.sign(F))
    active = moving | (np.abs(F) > friction_force)
    return np.where(active, (F - friction_force * direction) / max(mass, eps), 0.0)


class NumericalWorld:
    def __init__(self, spec: Mapping[str, Any], *, sampling_seed: int,
                 max_experiments: int):
        self.spec = copy.deepcopy(dict(spec))
        self.sampling_seed = int(sampling_seed)
        self.max_experiments = int(max_experiments)
        self.rng = np.random.default_rng([self.sampling_seed, 4402])
        self.experiment_count = 0
        self.initial_count = int(self.spec.get("initial_observations", 24))
        self._obs_counter = 0

    def describe(self) -> dict[str, Any]:
        variables = [
            {"name": name, "kind": "continuous", "lower": BOUNDS[0], "upper": BOUNDS[1],
             "manipulable": True}
            for name in INPUT_NAMES
        ] + [
            {"name": name, "kind": "continuous", "lower": None, "upper": None,
             "manipulable": False}
            for name in OUTPUT_NAMES
        ]
        return {
            "environment": "numerical",
            "schema": "continuous",
            "variables": variables,
            "inputs": list(INPUT_NAMES),
            "outputs": list(OUTPUT_NAMES),
            "manipulable": list(INPUT_NAMES),
            "max_experiments": self.max_experiments,
            "initial_observations": self.initial_count,
            "extra": {"input_bounds": list(BOUNDS)},
        }

    def reset(self) -> list[dict[str, Any]]:
        self.rng = np.random.default_rng([self.sampling_seed, 4402])
        self.experiment_count = 0
        self._obs_counter = 0
        observations = []
        for _ in range(self.initial_count):
            inputs = self._sample_inputs(self.rng)
            outputs = self._compute(inputs)
            observations.append(self._observation(inputs, outputs, intervention={}))
        return observations

    def _sample_inputs(self, rng: np.random.Generator) -> np.ndarray:
        lo, hi = BOUNDS
        arr = rng.uniform(lo, hi, size=(len(INPUT_NAMES),)).astype(np.float64)
        for item in self.spec.get("baseline_correlations", []) or []:
            a, b = int(item[0]), int(item[1])
            probability = float(item[2]) if len(item) > 2 else 1.0
            strength = float(item[3]) if len(item) > 3 else 1.0
            if rng.random() < probability:
                # Correlated passive baseline only; interventions overwrite clean values.
                arr[b] = float(np.clip(strength * arr[a] +
                                       (1.0 - strength) * rng.uniform(lo, hi), lo, hi))
        return arr

    def _regime_relations(self) -> list[dict[str, Any]]:
        after = self.spec.get("regime_after")
        if after is not None and self.experiment_count > int(after):
            return list(self.spec.get("regime_relations") or self.spec.get("relations", []))
        return list(self.spec.get("relations", []))

    def _compute(self, inputs: np.ndarray) -> np.ndarray:
        values = {name: np.asarray([inputs[i]], dtype=np.float64)
                  for i, name in enumerate(INPUT_NAMES)}
        relations = self._regime_relations()
        latent_sets = self.spec.get("latent_relation_sets")
        if latent_sets:
            relations = list(latent_sets[int(self.rng.integers(0, len(latent_sets)))])
        constants = self.spec.get("output_constants", {})
        output = np.asarray([float(constants.get(name, 0.0)) for name in OUTPUT_NAMES],
                            dtype=np.float64)
        for relation in relations:
            target = str(relation["output"])
            if target not in OUTPUT_NAMES:
                continue
            pred = _eval_numeric_relation(relation, values)
            output[OUTPUT_NAMES.index(target)] = float(pred[0])
        noise_std = float(self.spec.get("observation_noise_std", 0.0))
        if noise_std > 0.0:
            active_outputs = {str(rel["output"]) for rel in relations}
            for idx, name in enumerate(OUTPUT_NAMES):
                if name in active_outputs:
                    output[idx] += float(self.rng.normal(0.0, noise_std))
        return output

    def _observation(self, inputs: np.ndarray, outputs: np.ndarray,
                     intervention: Mapping[str, float]) -> dict[str, Any]:
        self._obs_counter += 1
        vars_map = {name: float(inputs[i]) for i, name in enumerate(INPUT_NAMES)}
        vars_map.update({name: float(outputs[i]) for i, name in enumerate(OUTPUT_NAMES)})
        return {
            "observation_id": f"num_{self.sampling_seed}_{self._obs_counter}",
            "variables": vars_map,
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
            if not np.isfinite(val) or val < BOUNDS[0] - 1e-9 or val > BOUNDS[1] + 1e-9:
                raise ValueError("value out of bounds")
            clean[str(key)] = float(np.clip(val, BOUNDS[0], BOUNDS[1]))
        self.experiment_count += 1
        inputs = self._sample_inputs(self.rng)
        for key, value in clean.items():
            inputs[INPUT_NAMES.index(key)] = value
        outputs = self._compute(inputs)
        return self._observation(inputs, outputs, clean)

    def ground_truth(self) -> dict[str, Any]:
        return {
            "environment": "numerical",
            "spec": copy.deepcopy(self.spec),
            "relations": copy.deepcopy(self.spec.get("relations", [])),
            "regime_relations": copy.deepcopy(self.spec.get("regime_relations", [])),
            "regime_after": self.spec.get("regime_after"),
            "latent_relation_sets": copy.deepcopy(self.spec.get("latent_relation_sets")),
            "variant": self.spec.get("variant", "in_language"),
            "identifiable": bool(self.spec.get("identifiable", True)),
            "profile": self.spec.get("profile", "in_language"),
            "relevant_variables": sorted({
                str(v) for rel in self.spec.get("relations", [])
                for v in _relation_input_vars(rel)}),
            "outputs": sorted({str(rel["output"]) for rel in self.spec.get("relations", [])}),
            "hidden_fields": ["relations", "regime_relations", "latent_relation_sets",
                              "baseline_correlations", "observation_noise_std"],
        }

    def true_values(self, target: str, inputs: list[dict[str, float]]) -> list[float]:
        """Ground-truth output values (first regime) for evaluator-selected inputs."""
        relations = list(self.spec.get("relations", []))
        constants = self.spec.get("output_constants", {})
        out: list[float] = []
        for row in inputs:
            values = {name: np.asarray([float(row.get(name, 0.0))], dtype=np.float64)
                      for name in INPUT_NAMES}
            result = float(constants.get(target, 0.0))
            for relation in relations:
                if str(relation["output"]) != target:
                    continue
                result = float(_eval_numeric_relation(relation, values)[0])
            out.append(result)
        return out


def _relation_input_vars(relation: Mapping[str, Any]) -> list[str]:
    names = [str(v) for v in relation.get("input_vars", [])]
    if relation.get("function_var") is not None:
        names.append(str(relation["function_var"]))
    if relation.get("context_var") is not None:
        names.append(str(relation["context_var"]))
    if relation.get("force_var") is not None:
        names.append(str(relation["force_var"]))
    if relation.get("velocity_var") is not None:
        names.append(str(relation["velocity_var"]))
    return list(dict.fromkeys(names))
