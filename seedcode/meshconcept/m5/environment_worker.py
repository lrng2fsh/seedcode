"""Hidden M5 compositional environment worker (evaluator/worker side only).

Process-isolated categorical environment whose hidden relationship is a nested
composition of primitive operations not expressible by M4's templates.  Agent code must
never import this module.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from typing import Any, Mapping

import numpy as np

VARS = tuple(f"v{i}" for i in range(6))
DOMAIN = (0, 1, 2, 3)


def _addc(x, k):
    return (x + int(k)) % 4


def _mulc(x, k):
    return (x * int(k)) % 4


def _neg(x):
    return (-x) % 4


def _add(a, b):
    return (a + b) % 4


def _sub(a, b):
    return (a - b) % 4


def _mul(a, b):
    return (a * b) % 4


def _eval(expr: Mapping[str, Any], env: Mapping[str, np.ndarray]) -> np.ndarray:
    op = str(expr["op"])
    if op == "var":
        return np.asarray(env[expr["name"]], dtype=np.int64)
    if op == "const":
        ref = expr.get("value", 0)
        base = next(iter(env.values())) if env else np.zeros(1, dtype=np.int64)
        return np.full_like(base, int(ref), dtype=np.int64)
    if op == "addc":
        return _addc(_eval(expr["arg"], env), expr["k"])
    if op == "mulc":
        return _mulc(_eval(expr["arg"], env), expr["k"])
    if op == "neg":
        return _neg(_eval(expr["arg"], env))
    if op == "add":
        return _add(_eval(expr["a"], env), _eval(expr["b"], env))
    if op == "sub":
        return _sub(_eval(expr["a"], env), _eval(expr["b"], env))
    if op == "mul":
        return _mul(_eval(expr["a"], env), _eval(expr["b"], env))
    if op == "gate":
        cond = np.asarray(env[expr["var"]], dtype=np.int64) >= int(expr["threshold"])
        return np.where(cond, _eval(expr["then"], env), _eval(expr["else"], env))
    raise ValueError(f"unknown hidden expression op: {op}")


def _n_var(name): return {"op": "var", "name": name}
def _n_const(v): return {"op": "const", "value": int(v)}
def _n_addc(a, k): return {"op": "addc", "arg": a, "k": int(k)}
def _n_mulc(a, k): return {"op": "mulc", "arg": a, "k": int(k)}
def _n_neg(a): return {"op": "neg", "arg": a}
def _n_add(a, b): return {"op": "add", "a": a, "b": b}
def _n_sub(a, b): return {"op": "sub", "a": a, "b": b}
def _n_mul(a, b): return {"op": "mul", "a": a, "b": b}
def _n_gate(v, t, a, b): return {"op": "gate", "var": v, "threshold": int(t),
                                 "then": a, "else": b}


def expression_catalog(p0: str, p1: str, p2: str):
    return [
        ("nested_affine", _n_add(_n_mulc(_n_addc(_n_var(p0), 1), 2), _n_var(p1))),
        ("nested_product", _n_mul(_n_addc(_n_var(p0), 1), _n_addc(_n_var(p1), 2))),
        ("bilinear_shift", _n_add(_n_mul(_n_var(p0), _n_var(p1)),
                                  _n_addc(_n_var(p1), 1))),
        ("conditional_product", _n_gate(p2, 2, _n_mulc(_n_addc(_n_var(p0), 1), 2),
                                        _n_add(_n_var(p0), _n_var(p2)))),
        ("conditional_plus_repeat", _n_add(_n_gate(p0, 2, _n_var(p1), _n_var(p2)),
                                           _n_mulc(_n_var(p1), 2))),
        ("nested_conditional", _n_gate(
            p1, 1, _n_mul(_n_addc(_n_var(p0), 1), _n_addc(_n_var(p2), 1)),
            _n_addc(_n_add(_n_var(p0), _n_var(p1)), 2))),
        ("repeated_transform", _n_sub(_n_mulc(_n_var(p0), 2),
                                      _n_neg(_n_addc(_n_var(p1), 2)))),
        ("deep_gate", _n_gate(p0, 2, _n_gate(p1, 1, _n_addc(_n_var(p0), 2),
                                             _n_var(p1)),
                              _n_mul(_n_var(p0), _n_var(p1)))),
        ("ternary_mix", _n_add(_n_addc(_n_mul(_n_var(p0), _n_var(p1)), 2),
                               _n_mulc(_n_var(p2), 3))),
        ("conditional_bilinear", _n_gate(p2, 2, _n_addc(_n_mul(_n_var(p0), _n_var(p1)), 1),
                                         _n_sub(_n_var(p0), _n_var(p1)))),
    ]


def make_hidden_spec(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 5505])
    inputs = rng.choice(list(VARS), size=3, replace=False).tolist()
    others = [v for v in VARS if v not in inputs]
    target = str(others[int(rng.integers(0, len(others)))])
    catalog = expression_catalog(inputs[0], inputs[1], inputs[2])
    profile, expr = catalog[int(rng.integers(0, len(catalog)))]
    return {
        "environment": "m5_compositional", "seed": int(seed), "profile": profile,
        "output": target, "input_vars": inputs, "expression": expr,
        "initial_observations": 24, "max_experiments": 240,
        "variant": "novel_composition", "identifiable": True,
    }


class CompositionalWorld:
    def __init__(self, spec: Mapping[str, Any], *, sampling_seed: int,
                 max_experiments: int):
        self.spec = copy.deepcopy(dict(spec))
        self.sampling_seed = int(sampling_seed)
        self.max_experiments = int(max_experiments)
        self.rng = np.random.default_rng([self.sampling_seed, 5506])
        self.experiment_count = 0
        self.initial_count = int(self.spec.get("initial_observations", 24))
        self._counter = 0

    def describe(self) -> dict[str, Any]:
        return {
            "environment": "m5_compositional", "schema": "categorical",
            "variables": [{"name": v, "kind": "categorical", "values": list(DOMAIN),
                           "manipulable": True} for v in VARS],
            "inputs": [], "outputs": [], "manipulable": list(VARS),
            "max_experiments": self.max_experiments,
            "initial_observations": self.initial_count,
            "extra": {"all_variables_manipulable": True},
        }

    def _baseline(self) -> np.ndarray:
        return self.rng.integers(0, 4, size=len(VARS), dtype=np.int64)

    def _compute(self, values: np.ndarray, intervention: Mapping[str, int]) -> np.ndarray:
        env = {name: np.asarray([int(values[i])], dtype=np.int64)
               for i, name in enumerate(VARS)}
        current = values.copy()
        target = str(self.spec["output"])
        if target not in intervention:
            out = int(_eval(self.spec["expression"], env)[0])
            current[VARS.index(target)] = out
        return current

    def _obs(self, values: np.ndarray, intervention: Mapping[str, int]) -> dict[str, Any]:
        self._counter += 1
        return {
            "observation_id": f"m5c_{self.sampling_seed}_{self._counter}",
            "variables": {name: int(values[i]) for i, name in enumerate(VARS)},
            "intervention": {str(k): int(v) for k, v in intervention.items()},
            "source": "external", "step": int(self.experiment_count), "metadata": {},
        }

    def reset(self) -> list[dict[str, Any]]:
        self.rng = np.random.default_rng([self.sampling_seed, 5506])
        self.experiment_count = 0; self._counter = 0
        rows = []
        for _ in range(self.initial_count):
            base = self._baseline()
            rows.append(self._obs(self._compute(base, {}), {}))
        return rows

    def experiment(self, intervention: Mapping[str, Any]) -> dict[str, Any]:
        if self.experiment_count >= self.max_experiments:
            raise RuntimeError("budget_exhausted")
        clean: dict[str, int] = {}
        for key, value in dict(intervention or {}).items():
            if key not in VARS:
                raise ValueError("invalid variable")
            if isinstance(value, bool):
                raise ValueError("invalid categorical value")
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, (int, np.integer)) or int(value) not in DOMAIN:
                raise ValueError("invalid categorical value")
            clean[str(key)] = int(value)
        self.experiment_count += 1
        base = self._baseline()
        for key, value in clean.items():
            base[VARS.index(key)] = value
        return self._obs(self._compute(base, clean), clean)

    def ground_truth(self) -> dict[str, Any]:
        return {
            "environment": "m5_compositional", "spec": copy.deepcopy(self.spec),
            "profile": self.spec.get("profile"), "output": self.spec.get("output"),
            "input_vars": list(self.spec.get("input_vars", [])),
            "expression": copy.deepcopy(self.spec.get("expression")),
            "identifiable": True, "variant": "novel_composition",
            "relevant_variables": [self.spec.get("output")] +
                                  list(self.spec.get("input_vars", [])),
        }

    def true_values(self, target: str, rows: list[dict[str, int]]) -> list[int]:
        out = []
        for row in rows:
            env = {name: np.asarray([int(row.get(name, 0))], dtype=np.int64)
                   for name in VARS}
            if str(target) == str(self.spec["output"]):
                out.append(int(_eval(self.spec["expression"], env)[0]))
            else:
                out.append(int(row.get(str(target), 0)))
        return out


def _build_world(environment: str, scenario_seed: int, sampling_seed: int,
                 max_experiments: int):
    if environment != "m5_compositional":
        raise ValueError("unknown environment")
    return CompositionalWorld(make_hidden_spec(scenario_seed), sampling_seed=sampling_seed,
                              max_experiments=max_experiments)


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--evaluator", action="store_true")
    args, _ = parser.parse_known_args(argv)
    world = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            cmd = str(request.get("command", "")); payload = request.get("payload") or {}
            if cmd == "init":
                world = _build_world(str(payload["environment"]),
                                     int(payload["scenario_seed"]),
                                     int(payload.get("sampling_seed",
                                                     payload["scenario_seed"])),
                                     int(payload["max_experiments"]))
                _write({"ok": True, "result": {"initialized": True}})
            elif cmd == "close":
                _write({"ok": True, "result": {"closed": True}}); return 0
            elif world is None:
                _write({"ok": False, "error": "not_initialized"})
            elif cmd == "describe":
                _write({"ok": True, "result": world.describe()})
            elif cmd == "reset":
                _write({"ok": True, "result": {"observations": world.reset()}})
            elif cmd == "experiment":
                _write({"ok": True, "result": world.experiment(
                    payload.get("intervention") or {})})
            elif args.evaluator and cmd == "ground_truth":
                _write({"ok": True, "result": world.ground_truth()})
            elif args.evaluator and cmd == "true_values":
                _write({"ok": True, "result": world.true_values(
                    str(payload["target"]), list(payload.get("rows", [])))})
            else:
                _write({"ok": False, "error": "unknown_command"})
        except RuntimeError as exc:
            _write({"ok": False, "error": "budget_exhausted"
                    if str(exc) == "budget_exhausted" else "environment_error"})
        except (ValueError, KeyError):
            _write({"ok": False, "error": "invalid_request"})
        except Exception:
            _write({"ok": False, "error": "environment_error"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
