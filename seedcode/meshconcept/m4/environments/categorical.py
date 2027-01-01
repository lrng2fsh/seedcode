"""Hidden categorical structural-causal environment (evaluator/worker side only).

This module MUST NOT be imported by agent-facing code.  It lives in the isolated worker
process and owns the hidden relation specs, exogenous distribution and RNG state.  The
public interface exposes only generic variables v0..v7, each categorical in {0,1,2,3} and
intervenable; which variables are endogenous and how they depend on others is hidden.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

import numpy as np

VARIABLE_NAMES = tuple(f"v{i}" for i in range(8))
DOMAIN = (0, 1, 2, 3)


def _primitive_apply(name: str, params: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    if name == "const":
        return np.full_like(x, int(params["c"]))
    if name == "add":
        return (x + int(params["k"])) % 4
    if name == "neg":
        return 3 - x
    if name == "gate_inc":
        return np.where(x >= int(params["t"]), (x + 1) % 4, x)
    if name == "gate_dec":
        return np.where(x >= int(params["t"]), (x - 1) % 4, x)
    if name == "gate_set":
        return np.where(x >= int(params["t"]), int(params["v"]), x)
    raise ValueError(f"unknown primitive in hidden environment: {name}")


def _eval_relation(relation: Mapping[str, Any], values: Mapping[str, np.ndarray]
                   ) -> np.ndarray:
    kind = str(relation.get("kind", "categorical"))
    if kind == "outside_categorical":
        expr = str(relation.get("expression_id", "ternary_mod4"))
        iv = list(relation["input_vars"])
        xs = [np.asarray(values[v], dtype=np.int64) for v in iv]
        if expr == "ternary_mod4":
            return (xs[0] + 2 * xs[1] + 3 * xs[2]) % 4
        if expr == "bilinear_mod4":
            return (xs[0] * xs[1] + xs[0] + 2 * xs[1]) % 4
        if expr == "parity_mix":
            return ((xs[0] + xs[1]) % 2 + 2 * (xs[1] * xs[2] % 2)) % 4
        raise ValueError(f"unknown outside expression {expr}")
    template = str(relation["template"])
    if template == "atomic":
        ix = str(relation["input_vars"][0])
        prim = relation["primitive"]
        return _primitive_apply(str(prim["name"]), prim, values[ix])
    if template == "conjunction_gated":
        ivars = [str(v) for v in relation["input_vars"]]
        i, j = ivars[0], ivars[1]
        xi, xj = values[i], values[j]
        gates = relation.get("gate_thresholds", {})
        ti = int(gates.get(i, relation.get("threshold_i", 1)))
        tj = int(gates.get(j, relation.get("threshold_j", 1)))
        cond = (xi >= ti) & (xj >= tj)
        prim = relation["primitive"]
        primed = _primitive_apply(str(prim["name"]), prim, xi)
        return np.where(cond, primed, xi)
    if template == "switch":
        ivars = [str(v) for v in relation["input_vars"]]
        fvar = str(relation.get("function_var", ivars[0]))
        cvar = str(relation.get("context_var", ivars[1]))
        xf, xc = values[fvar], values[cvar]
        t = int(relation["threshold"])
        p_if = _primitive_apply(str(relation["if_primitive"]["name"]),
                                relation["if_primitive"], xf)
        p_else = _primitive_apply(str(relation["else_primitive"]["name"]),
                                  relation["else_primitive"], xf)
        return np.where(xc >= t, p_if, p_else)
    raise ValueError(f"unknown categorical template in hidden environment: {template}")


class CategoricalWorld:
    def __init__(self, spec: Mapping[str, Any], *, sampling_seed: int,
                 max_experiments: int):
        self.spec = copy.deepcopy(dict(spec))
        self.sampling_seed = int(sampling_seed)
        self.max_experiments = int(max_experiments)
        self.rng = np.random.default_rng([self.sampling_seed, 4401])
        self.experiment_count = 0
        self.initial_count = int(self.spec.get("initial_observations", 24))
        self._obs_counter = 0

    # ---- public schema -------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "environment": "categorical",
            "schema": "categorical",
            "variables": [
                {"name": name, "kind": "categorical", "values": list(DOMAIN),
                 "manipulable": True}
                for name in VARIABLE_NAMES
            ],
            "inputs": [],
            "outputs": [],
            "manipulable": list(VARIABLE_NAMES),
            "max_experiments": self.max_experiments,
            "initial_observations": self.initial_count,
            "extra": {"all_variables_manipulable": True},
        }

    def reset(self) -> list[dict[str, Any]]:
        self.rng = np.random.default_rng([self.sampling_seed, 4401])
        self.experiment_count = 0
        self._obs_counter = 0
        observations = []
        for _ in range(self.initial_count):
            values = self._baseline_vector(self.rng)
            computed = self._compute(values, {})
            observations.append(self._observation(computed, intervention={}))
        return observations

    # ---- hidden dynamics ----------------------------------------------
    def _correlated_baseline(self, arr: np.ndarray) -> np.ndarray:
        correlations = self.spec.get("baseline_correlations", []) or []
        for item in correlations:
            a, b = int(item[0]), int(item[1])
            probability = float(item[2]) if len(item) > 2 else 1.0
            offset = int(item[3]) if len(item) > 3 else 0
            # Correlation only in passive baseline sampling; interventions cut it.
            if self.rng.random() < probability:
                arr[b] = (int(arr[a]) + offset) % 4
        return arr

    def _baseline_vector(self, rng: np.random.Generator) -> np.ndarray:
        return self._correlated_baseline(rng.integers(0, 4, size=8, dtype=np.int64))

    def _regime_relations(self) -> list[dict[str, Any]]:
        after = self.spec.get("regime_after")
        if after is not None and self.experiment_count > int(after):
            return list(self.spec.get("regime_relations") or self.spec.get("relations", []))
        return list(self.spec.get("relations", []))

    def _latent_relations(self) -> list[dict[str, Any]]:
        latent_sets = self.spec.get("latent_relation_sets")
        if latent_sets:
            set_index = int(self.rng.integers(0, len(latent_sets)))
            return list(latent_sets[set_index])
        return None  # type: ignore[return-value]

    def _compute(self, values: np.ndarray, intervention: Mapping[str, int]) -> np.ndarray:
        current = {name: np.asarray([int(values[i])], dtype=np.int64)
                   for i, name in enumerate(VARIABLE_NAMES)}
        latent = self._latent_relations()
        relations = latent if latent is not None else self._regime_relations()
        for relation in relations:
            target = str(relation["output"])
            if target in intervention:
                continue
            current[target] = _eval_relation(relation, current).astype(np.int64)
        noise_prob = float(self.spec.get("observation_noise_prob", 0.0))
        if noise_prob > 0.0:
            for relation in relations:
                target = str(relation["output"])
                if target in intervention:
                    continue
                if self.rng.random() < noise_prob:
                    current[target] = np.asarray([
                        (int(current[target][0]) + int(self.rng.integers(1, 4))) % 4],
                        dtype=np.int64)
        out = np.asarray([int(current[name][0]) for name in VARIABLE_NAMES], dtype=np.int64)
        return out

    def _observation(self, values: np.ndarray | Mapping[str, int],
                     intervention: Mapping[str, int]) -> dict[str, Any]:
        self._obs_counter += 1
        if isinstance(values, Mapping):
            arr = np.asarray([int(values[name]) for name in VARIABLE_NAMES], dtype=np.int64)
        else:
            arr = np.asarray(values, dtype=np.int64)
        return {
            "observation_id": f"cat_{self.sampling_seed}_{self._obs_counter}",
            "variables": {name: int(arr[i]) for i, name in enumerate(VARIABLE_NAMES)},
            "intervention": {str(k): int(v) for k, v in intervention.items()},
            "source": "external",
            "step": int(self.experiment_count),
            "metadata": {},
        }

    # ---- public commands ----------------------------------------------
    def experiment(self, intervention: Mapping[str, Any]) -> dict[str, Any]:
        if self.experiment_count >= self.max_experiments:
            raise RuntimeError("budget_exhausted")
        clean: dict[str, int] = {}
        for key, value in dict(intervention or {}).items():
            if key not in VARIABLE_NAMES:
                raise ValueError("invalid variable")
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                # Accept integral floats only if exact.
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
                else:
                    raise ValueError("invalid categorical value")
            value = int(value)
            if value not in DOMAIN:
                raise ValueError("invalid categorical value")
            clean[str(key)] = value
        self.experiment_count += 1
        baseline = self._baseline_vector(self.rng)
        for key, value in clean.items():
            baseline[VARIABLE_NAMES.index(key)] = value
        computed = self._compute(baseline, clean)
        return self._observation(computed, clean)

    # ---- evaluator-only ground truth ----------------------------------
    def ground_truth(self) -> dict[str, Any]:
        return {
            "environment": "categorical",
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
                for v in rel.get("input_vars", [])}),
            "outputs": sorted({str(rel["output"]) for rel in self.spec.get("relations", [])}),
            "hidden_fields": ["relations", "regime_relations", "latent_relation_sets",
                              "baseline_correlations", "observation_noise_prob"],
        }

    def true_values(self, target: str, assignments: list[dict[str, int]]) -> list[int]:
        """Deterministic ground-truth target values for evaluator-selected assignments.

        ``assignments`` maps all *other* variables; the target is left un-intervened and
        evaluated under the first specified regime.  Used only by evaluator scoring.
        """
        relations = list(self.spec.get("relations", []))
        out: list[int] = []
        for assignment in assignments:
            values = np.asarray([int(assignment.get(name, 0)) for name in VARIABLE_NAMES],
                                dtype=np.int64)
            current = {name: np.asarray([int(values[i])], dtype=np.int64)
                       for i, name in enumerate(VARIABLE_NAMES)}
            for relation in relations:
                tgt = str(relation["output"])
                if tgt in assignment:
                    continue
                current[tgt] = _eval_relation(relation, current).astype(np.int64)
            out.append(int(current[target][0]))
        return out
