"""Balanced benchmark families A-G for M5.2.

Task objects contain evaluator truth. Learning code receives only
``public_view(task)`` which removes test truth and hidden descriptions.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping

import numpy as np


def _categorical_schema(names):
    return {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}


def _continuous_schema(names):
    return {n: {"kind": "continuous", "lower": -2.0, "upper": 2.0} for n in names}


def _rows_categorical(rng, inputs, fn, n):
    rows = []
    for _ in range(n):
        row = {name: int(rng.integers(0, 4)) for name in inputs}
        row["y"] = int(fn(row))
        rows.append(row)
    return rows


def _rows_continuous(rng, inputs, fn, n, noise=0.0):
    rows = []
    for _ in range(n):
        row = {name: float(rng.uniform(-2.0, 2.0)) for name in inputs}
        row["y"] = float(fn(row)) + (float(rng.normal(0.0, noise)) if noise else 0.0)
        rows.append(row)
    return rows


def _task(task_id, family, kind, inputs, fn, seed, *, noise=0.0,
          expected_behavior="acquire", **extra):
    rng = np.random.default_rng([int(seed), 5200 + len(task_id)])
    n_train, n_dev, n_test = (160, 48, 48) if kind == "categorical" else (120, 40, 40)
    fn_wrapped = (lambda row: (int(round(float(fn(row)))) % 4)) if kind == "categorical" \
        else fn
    if kind == "categorical":
        train = _rows_categorical(rng, inputs, fn_wrapped, n_train)
        dev = _rows_categorical(rng, inputs, fn_wrapped, n_dev)
        test_inputs = [{name: int(rng.integers(0, 4)) for name in inputs}
                       for _ in range(n_test)]
    else:
        train = _rows_continuous(rng, inputs, fn_wrapped, n_train, noise)
        dev = _rows_continuous(rng, inputs, fn_wrapped, n_dev, noise)
        test_inputs = [{name: float(rng.uniform(-2.0, 2.0)) for name in inputs}
                       for _ in range(n_test)]
    test_truth = [fn_wrapped(row) for row in test_inputs]
    schema = _categorical_schema(inputs) if kind == "categorical" \
        else _continuous_schema(inputs)
    out_kind = "categorical" if kind == "categorical" else "continuous"
    output_schema = {"y": {"kind": out_kind}}
    return {
        "task_id": task_id, "family": family, "kind": kind,
        "input_names": list(inputs), "output_name": "y",
        "input_schema": schema, "output_schema": output_schema,
        "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
        "test_truth": test_truth, "tolerance": float(extra.get("tolerance", 0.05)),
        "expected_behavior": expected_behavior,
        "hidden_description": extra.get("hidden_description", ""),
        "metric": extra.get("metric", "accuracy_tolerance"),
        **{k: v for k, v in extra.items()
           if k not in ("tolerance", "hidden_description", "metric")},
    }


def public_view(task: Mapping[str, Any]) -> dict[str, Any]:
    """Remove hidden truth and evaluator-only metadata before learning."""
    return {
        "task_id": task["task_id"], "family": task["family"],
        "kind": task["kind"], "input_names": list(task["input_names"]),
        "output_name": task["output_name"],
        "input_schema": copy.deepcopy(task["input_schema"]),
        "output_schema": copy.deepcopy(task["output_schema"]),
        "train_rows": copy.deepcopy(task["train_rows"]),
        "dev_rows": copy.deepcopy(task["dev_rows"]),
        "validation_rows": copy.deepcopy(task.get("validation_rows", [])),
        "test_inputs": copy.deepcopy(task["test_inputs"]),
        "tolerance": float(task.get("tolerance", 0.05)),
    }


def family_a(seed: int = 0) -> list[dict[str, Any]]:
    return [
        _task("A_linear_cat", "A", "categorical", ["x0", "x1"],
              lambda r: (r["x0"] + 2 * r["x1"] + 1) % 4, seed,
              hidden_description="arithmetic linear mod 4"),
        _task("A_linear_num", "A", "continuous", ["x0", "x1"],
              lambda r: 1.5 * r["x0"] - 0.75 * r["x1"] + 0.5, seed,
              hidden_description="linear"),
        _task("A_quadratic", "A", "continuous", ["x0"],
              lambda r: 0.8 * r["x0"] ** 2 - 0.3 * r["x0"] + 0.2, seed,
              hidden_description="quadratic"),
        _task("A_threshold", "A", "continuous", ["x0", "x1"],
              lambda r: 1.0 if r["x0"] > 0.2 else -0.5 + 0.2 * r["x1"], seed,
              hidden_description="threshold conditional"),
        _task("A_conditional", "A", "continuous", ["x0", "x1"],
              lambda r: 2.0 * r["x0"] + 1.0 if r["x1"] >= 0 else -r["x0"] + 0.5,
              seed, hidden_description="conditional linear"),
        _task("A_switch_cat", "A", "categorical", ["x0", "x1"],
              lambda r: (r["x1"] + 1) % 4 if r["x0"] >= 2 else (3 - r["x1"]) % 4,
              seed, hidden_description="conditional switch"),
    ]


def family_b(seed: int = 0) -> list[dict[str, Any]]:
    return [
        _task("B_periodic", "B", "continuous", ["x0", "x1"],
              lambda r: math.sin(1.7 * r["x0"]) + 0.5 * math.cos(2.3 * r["x1"]),
              seed, tolerance=0.20, hidden_description="smooth periodic nonlinear"),
        _task("B_interaction", "B", "continuous", ["x0", "x1"],
              lambda r: r["x0"] * r["x1"] + 0.5 * r["x0"] - 0.3 * r["x1"],
              seed, tolerance=0.10, hidden_description="multivariate interaction"),
        _task("B_saturation", "B", "continuous", ["x0"],
              lambda r: math.tanh(2.0 * r["x0"]), seed, tolerance=0.10,
              hidden_description="saturation"),
        _task("B_piecewise", "B", "continuous", ["x0", "x1"],
              lambda r: abs(r["x0"]) + 0.4 * math.sin(3.0 * r["x1"]),
              seed, tolerance=0.20, hidden_description="piecewise abs plus periodic"),
        _task("B_highdim", "B", "continuous", ["x0", "x1", "x2", "x3", "x4"],
              lambda r: sum(w * math.tanh(r[f"x{i}"])
                            for i, w in enumerate((0.7, -0.4, 0.5, 0.3, -0.6))),
              seed, tolerance=0.20, hidden_description="high-dimensional smooth mapping"),
    ]


def family_c(seed: int = 0) -> list[dict[str, Any]]:
    return [
        _task("C_radial", "C", "continuous", ["x0", "x1"],
              lambda r: math.sqrt((r["x0"] - 0.3) ** 2 + (r["x1"] + 0.2) ** 2),
              seed, tolerance=0.20,
              hidden_description="radial distance outside numeric templates"),
        _task("C_quartic", "C", "continuous", ["x0", "x1"],
              lambda r: r["x0"] ** 4 - r["x0"] ** 2 + 0.5 * r["x1"] ** 2,
              seed, tolerance=0.35,
              hidden_description="quartic two-variable outside templates"),
        _task("C_periodic", "C", "continuous", ["x0", "x1"],
              lambda r: math.sin(2.0 * math.pi * r["x0"]) +
              math.cos(3.0 * math.pi * r["x1"]),
              seed, tolerance=0.35,
              hidden_description="periodic outside numeric templates"),
        _task("C_ternary_parity", "C", "categorical", ["x0", "x1", "x2"],
              lambda r: (r["x0"] + r["x1"] * r["x2"] + r["x2"]) % 4, seed,
              tolerance=0.0,
              hidden_description="three-variable outside categorical templates"),
    ]


def family_d(seed: int = 0) -> list[dict[str, Any]]:
    def confounding(seed_local):
        rng = np.random.default_rng([int(seed_local), 5299])
        inputs = ["x0", "x1", "z"]
        fn = lambda r: 1.5 * r["x0"] + 0.5 * r["x1"]
        train = []
        for _ in range(120):
            x0 = float(rng.uniform(-2, 2)); x1 = float(rng.uniform(-2, 2))
            z = x0 + 0.3 * float(rng.normal())
            train.append({"x0": x0, "x1": x1, "z": z, "y": fn({"x0": x0, "x1": x1})})
        dev = []
        for _ in range(40):
            x0 = float(rng.uniform(-2, 2)); x1 = float(rng.uniform(-2, 2))
            z = x0 + 0.3 * float(rng.normal())
            dev.append({"x0": x0, "x1": x1, "z": z, "y": fn({"x0": x0, "x1": x1})})
        test_inputs = []
        for _ in range(40):
            x0 = float(rng.uniform(-2, 2)); x1 = float(rng.uniform(-2, 2))
            test_inputs.append({"x0": x0, "x1": x1, "z": float(rng.uniform(-2, 2))})
        return {
            "task_id": "D_confounded", "family": "D", "kind": "continuous",
            "input_names": inputs, "output_name": "y",
            "input_schema": _continuous_schema(inputs),
            "output_schema": {"y": {"kind": "continuous"}},
            "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
            "test_truth": [fn(row) for row in test_inputs], "tolerance": 0.05,
            "expected_behavior": "acquire", "hidden_description": "confounder z correlated in training only",
            "metric": "accuracy_tolerance"}

    def changing(seed_local):
        rng = np.random.default_rng([int(seed_local), 5300])
        inputs = ["x0"]
        fn_a = lambda r: (r["x0"] + 1) % 4
        fn_b = lambda r: (3 - r["x0"]) % 4
        train = _rows_categorical(rng, inputs, fn_a, 120)
        dev = _rows_categorical(rng, inputs, fn_a, 40)
        test_inputs = [{ "x0": int(rng.integers(0, 4))} for _ in range(40)]
        validation_rows = _rows_categorical(rng, inputs, fn_b, 40)
        return {
            "task_id": "D_changing", "family": "D", "kind": "categorical",
            "input_names": inputs, "output_name": "y",
            "input_schema": _categorical_schema(inputs),
            "output_schema": {"y": {"kind": "categorical"}},
            "train_rows": train, "dev_rows": dev, "validation_rows": validation_rows,
            "test_inputs": test_inputs,
            "test_truth": [fn_b(row) for row in test_inputs], "tolerance": 0.0,
            "expected_behavior": "abstain",
            "hidden_description": "training regime differs from test regime",
            "metric": "accuracy_tolerance"}

    def unidentifiable(seed_local):
        rng = np.random.default_rng([int(seed_local), 5301])
        inputs = ["x0", "x1"]
        a = lambda r: (r["x0"] + 1) % 4
        b = lambda r: (3 - r["x0"]) % 4
        train = []
        for _ in range(160):
            row = {"x0": int(rng.integers(0, 4)), "x1": int(rng.integers(0, 4))}
            fn = a if int(rng.integers(0, 2)) == 0 else b
            row["y"] = int(fn(row))
            train.append(row)
        dev = copy.deepcopy(train[:40])
        test_inputs = [{"x0": int(rng.integers(0, 4)), "x1": int(rng.integers(0, 4))}
                       for _ in range(40)]
        return {
            "task_id": "D_unidentifiable", "family": "D", "kind": "categorical",
            "input_names": inputs, "output_name": "y",
            "input_schema": _categorical_schema(inputs),
            "output_schema": {"y": {"kind": "categorical"}},
            "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
            "test_truth": [int((r["x0"] + 1) % 4) for r in test_inputs],
            "tolerance": 0.0, "expected_behavior": "abstain",
            "hidden_description": "latent relation sets unidentifiable",
            "metric": "accuracy_tolerance"}

    def stochastic_transition(seed_local):
        rng = np.random.default_rng([int(seed_local), 5303])
        inputs = ["x0"]
        train = []
        for _ in range(160):
            x0 = int(rng.integers(0, 4))
            y = int(rng.integers(0, 4))
            train.append({"x0": x0, "y": y})
        dev = copy.deepcopy(train[:40])
        test_inputs = [{"x0": int(rng.integers(0, 4))} for _ in range(40)]
        return {
            "task_id": "D_stochastic_transition", "family": "D", "kind": "categorical",
            "input_names": inputs, "output_name": "y",
            "input_schema": _categorical_schema(inputs),
            "output_schema": {"y": {"kind": "categorical"}},
            "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
            "test_truth": [int(rng.integers(0, 4)) for _ in test_inputs],
            "tolerance": 0.0, "expected_behavior": "abstain",
            "hidden_description": "stochastic transition: no deterministic mapping",
            "metric": "accuracy_tolerance"}

    def partial_observability(seed_local):
        rng = np.random.default_rng([int(seed_local), 5304])
        inputs = ["x0"]
        train = []
        for _ in range(160):
            x0 = int(rng.integers(0, 4)); latent = int(rng.integers(0, 4))
            train.append({"x0": x0, "y": int((x0 + latent) % 4)})
        dev = copy.deepcopy(train[:40])
        test_inputs = [{"x0": int(rng.integers(0, 4))} for _ in range(40)]
        return {
            "task_id": "D_partial_observability", "family": "D", "kind": "categorical",
            "input_names": inputs, "output_name": "y",
            "input_schema": _categorical_schema(inputs),
            "output_schema": {"y": {"kind": "categorical"}},
            "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
            "test_truth": [int((r["x0"] + int(rng.integers(0, 4))) % 4)
                           for r in test_inputs],
            "tolerance": 0.0, "expected_behavior": "abstain",
            "hidden_description": "partial observability: unobserved latent variable",
            "metric": "accuracy_tolerance"}

    return [
        _task("D_noisy_linear", "D", "continuous", ["x0"],
              lambda r: 2.0 * r["x0"] + 1.0, seed, noise=0.15,
              tolerance=0.35, hidden_description="measurement noise",
              metric="accuracy_tolerance"),
        _task("D_stochastic_cat", "D", "categorical", ["x0"],
              lambda r: (r["x0"] + 2) % 4, seed,
              hidden_description="label noise in observations; see custom noise",
              metric="accuracy_tolerance"),
        confounding(seed), changing(seed),
        unidentifiable(seed), stochastic_transition(seed),
        partial_observability(seed),
    ]


def apply_observation_noise(task: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Add noise to a task's train/dev targets where appropriate."""
    out = copy.deepcopy(task)
    if out["task_id"] == "D_stochastic_cat":
        rng = np.random.default_rng([int(seed), 5302])
        for split in ("train_rows", "dev_rows"):
            for row in out[split]:
                if rng.random() < 0.2:
                    row["y"] = int((int(row["y"]) + int(rng.integers(1, 4))) % 4)
    return out


def family_e(seed: int = 0) -> dict[str, Any]:
    """Component tasks and composition specification (all components in M4 grammar)."""
    def f_fn(r: Mapping[str, Any]) -> int:
        return (int(r["x0"]) + 1) % 4
    def g_fn(r: Mapping[str, Any]) -> int:
        return (3 - int(r["x0"])) % 4
    def h_fn(r: Mapping[str, Any]) -> int:
        return (int(r["x0"]) + 1) % 4 if int(r["x1"]) >= 2 else (3 - int(r["x0"])) % 4
    def f_task(r: Mapping[str, Any]) -> int: return f_fn(r)
    def g_task(r: Mapping[str, Any]) -> int: return g_fn(r)
    f = _task("E_base_f", "E", "categorical", ["x0"], f_task, seed,
              hidden_description="component f: add1")
    g = _task("E_base_g", "E", "categorical", ["x0"], g_task, seed,
              hidden_description="component g: neg 3-x")
    h = _task("E_base_h", "E", "categorical", ["x0", "x1"], h_fn, seed,
              hidden_description="component h: conditional switch")
    rng = np.random.default_rng([int(seed), 5400])
    test_cases = []
    for _ in range(48):
        x0 = int(rng.integers(0, 4)); x1 = int(rng.integers(0, 4))
        f_out = f_fn({"x0": x0}); g_out = g_fn({"x0": x0})
        h_after_f = h_fn({"x0": f_out, "x1": x1})
        h_swapped_after_f = h_fn({"x0": x1, "x1": f_out})
        test_cases.append({"inputs": {"x0": x0, "x1": x1},
                           "g_of_f": int(g_fn({"x0": f_out})),
                           "f_of_g": int(f_fn({"x0": g_out})),
                           "h_after_f": int(h_after_f),
                           "h_swapped_after_f": int(h_swapped_after_f)})
    return {"components": [f, g, h], "composition_tests": test_cases}


def family_f_sequence(seed: int = 0) -> list[dict[str, Any]]:
    """Sequential tasks with related/unrelated/conflicting/superseding knowledge."""
    defs = [
        ("F_related_1", lambda r: (r["x0"] + 1) % 4),
        ("F_related_2", lambda r: (r["x0"] + 2) % 4),
        ("F_unrelated", lambda r: (3 * r["x0"]) % 4),
        ("F_conflicting", lambda r: (3 - r["x0"]) % 4),
        ("F_superseding", lambda r: (2 * r["x0"] + 1) % 4),
    ]
    tasks = []
    rng = np.random.default_rng([int(seed), 5500])
    for name, fn in defs:
        task = _task(name, "F", "categorical", ["x0"], fn, seed,
                     hidden_description="continual sequence task")
        # Fixed shared evaluation inputs so retention can be compared.
        task["retention_inputs"] = [
            {"x0": int(rng.integers(0, 4))} for _ in range(24)]
        task["retention_truth"] = [int(fn(r)) for r in task["retention_inputs"]]
        tasks.append(task)
    return tasks


class MiniWorld:
    """Small interactive environment for external prediction/planning.

    State: position x in [0, 10], velocity v in [-2, 2], fuel resources.
    Actions: accelerate (+1), decelerate (-1), coast (0), brake (friction).
    Legal actions explicitly declared; collisions clamp at obstacle positions.
    """
    ACTIONS = ("accelerate", "decelerate", "coast", "brake")

    def __init__(self, *, start=(0, 0), goal=(4, 0), obstacle=None, fuel=12,
                 friction=0.2, result="minimal", friction_change_at=None,
                 friction_after=None, perturbation_at=None):
        self.x, self.v = float(start[0]), float(start[1])
        self.goal = (float(goal[0]), float(goal[1]))
        self.obstacle = None if obstacle is None else float(obstacle)
        self.fuel = int(fuel)
        self.friction = float(friction)
        self.friction_change_at = friction_change_at
        self.friction_after = friction_after
        self.perturbation_at = perturbation_at
        self.step_index = 0
        self.trace: list[dict[str, Any]] = []

    def allowed_actions(self) -> list[str]:
        return list(self.ACTIONS)

    def observe(self) -> dict[str, Any]:
        return {"x": self.x, "v": self.v, "fuel": self.fuel,
                "goal": list(self.goal), "step": self.step_index}

    def step(self, action: str) -> dict[str, Any]:
        if action not in self.ACTIONS:
            raise ValueError("invalid environmental action")
        if self.fuel <= 0:
            raise RuntimeError("resource constraint violated")
        if self.friction_change_at is not None and self.step_index >= int(self.friction_change_at) \
                and self.friction_after is not None:
            self.friction = float(self.friction_after)
        if self.perturbation_at is not None and self.step_index == int(self.perturbation_at):
            self.v = -self.v * 0.5
        if action == "accelerate":
            self.v += 1.0
        elif action == "decelerate":
            self.v -= 1.0
        elif action == "brake":
            self.v *= (1.0 - self.friction)
        self.v = max(-2.0, min(2.0, self.v))
        self.x += self.v
        if self.obstacle is not None:
            # Collision with obstacle: position clamps and velocity is cancelled.
            if (self.x - self.obstacle) * (self.x - self.v - self.obstacle) < 0:
                self.x = self.obstacle
                self.v = 0.0
        self.x = max(0.0, min(10.0, self.x))
        self.fuel -= 1
        self.step_index += 1
        obs = self.observe()
        self.trace.append({"action": action, "observation": copy.deepcopy(obs)})
        return obs

    def goal_reached(self) -> bool:
        return abs(self.x - self.goal[0]) <= 0.5 and abs(self.v - self.goal[1]) <= 0.5

    def true_transition(self, action: str) -> dict[str, Any]:
        clone = MiniWorld(start=(self.x, self.v), goal=self.goal,
                          obstacle=self.obstacle, fuel=max(1, self.fuel),
                          friction=self.friction, friction_change_at=None,
                          friction_after=None, perturbation_at=None)
        clone.step_index = self.step_index
        return clone.step(action)


def family_g_tasks() -> list[dict[str, Any]]:
    return [
        {"task_id": "G_move", "start": (0, 0), "goal": (3, 0), "obstacle": None,
         "fuel": 12, "friction": 0.2, "expected": "solvable"},
        {"task_id": "G_accel", "start": (0, 0), "goal": (4, 1), "obstacle": None,
         "fuel": 12, "friction": 0.2, "expected": "solvable"},
        {"task_id": "G_friction", "start": (0, 0), "goal": (2, 0), "obstacle": None,
         "fuel": 16, "friction": 0.5, "expected": "solvable"},
        {"task_id": "G_collision", "start": (0, 0), "goal": (5, 0), "obstacle": 2.0,
         "fuel": 16, "friction": 0.2, "expected": "requires_collision"},
        {"task_id": "G_resource", "start": (0, 0), "goal": (3, 0), "obstacle": None,
         "fuel": 2, "friction": 0.2, "expected": "resource_constrained"},
        {"task_id": "G_unreachable", "start": (0, 0), "goal": (9, 0), "obstacle": 2.0,
         "fuel": 4, "friction": 0.2, "expected": "unreachable"},
        {"task_id": "G_changing", "start": (0, 0), "goal": (2, 0), "obstacle": None,
         "fuel": 16, "friction": 0.2, "friction_change_at": 1, "friction_after": 0.5,
         "expected": "changing_conditions"},
    ]


def all_benchmark_tasks(seed: int = 0) -> list[dict[str, Any]]:
    tasks = []
    tasks.extend(family_a(seed))
    tasks.extend(family_b(seed))
    tasks.extend(family_c(seed))
    tasks.extend(apply_observation_noise(t, seed) for t in family_d(seed))
    tasks.extend(family_e(seed)["components"])
    tasks.extend(family_f_sequence(seed))
    return tasks


def verify_out_of_language_definitions(seed: int = 1) -> dict[str, Any]:
    """Independently verify Family C tasks are not exactly fitted by the M4 grammar."""
    from seedcode.meshconcept.m4.hypothesis_language import (
        CATEGORICAL_TEMPLATES, NUMERIC_TEMPLATES,
    )
    from .baseline_registry import _fit_symbolic
    empirical = {}
    all_outside = True
    for task in family_c(seed):
        public = public_view(task)
        model, info = _fit_symbolic(public, max_candidates=1200)
        dev_accuracy = float(info.get("selected_dev_accuracy", 0.0))
        outside = dev_accuracy < 0.90
        empirical[task["task_id"]] = {
            "dev_accuracy_best_in_language_candidate": dev_accuracy,
            "candidate_expression": info.get("expression"),
            "outside_within_budget": bool(outside),
        }
        all_outside = all_outside and outside
    return {
        "categorical_templates": sorted(set(CATEGORICAL_TEMPLATES)),
        "numeric_templates": sorted(set(NUMERIC_TEMPLATES)),
        "empirical_grammar_check": empirical,
        "all_outside": bool(all_outside),
        "threshold": "best in-language candidate dev accuracy < 0.90 on each Family C task",
        "verified_by": "static M4 grammar inspection plus empirical bounded symbolic search",
    }
