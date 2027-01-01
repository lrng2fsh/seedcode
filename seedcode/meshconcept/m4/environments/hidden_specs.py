"""Deterministic hidden scenario generator (worker/evaluator side only).

The agent receives only a numeric scenario seed and sampling seed; this module maps them
to hidden relations/parameters.  It must never be imported by agent modules.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

CATEGORICAL_VARIABLES = tuple(f"v{i}" for i in range(8))
NUMERICAL_INPUTS = tuple(f"x{i}" for i in range(6))
NUMERICAL_OUTPUTS = ("y0", "y1")


def _prim_bank() -> list[dict[str, Any]]:
    bank: list[dict[str, Any]] = []
    for c in range(4):
        bank.append({"name": "const", "c": c})
    for k in range(4):
        bank.append({"name": "add", "k": k})
    bank.append({"name": "neg"})
    for t in (1, 2, 3):
        bank.append({"name": "gate_inc", "t": t})
    for t in (1, 2, 3):
        bank.append({"name": "gate_dec", "t": t})
    for t in (1, 2, 3):
        for v in range(4):
            bank.append({"name": "gate_set", "t": t, "v": v})
    return bank


PRIMITIVE_BANK = _prim_bank()


def _prim_table(spec: Mapping[str, Any]) -> tuple[int, ...]:
    x = np.arange(4)
    name = spec["name"]
    if name == "const":
        out = np.full(4, int(spec["c"]))
    elif name == "add":
        out = (x + int(spec["k"])) % 4
    elif name == "neg":
        out = 3 - x
    elif name == "gate_inc":
        out = np.where(x >= int(spec["t"]), (x + 1) % 4, x)
    elif name == "gate_dec":
        out = np.where(x >= int(spec["t"]), (x - 1) % 4, x)
    elif name == "gate_set":
        out = np.where(x >= int(spec["t"]), int(spec["v"]), x)
    else:
        raise ValueError(name)
    return tuple(int(v) for v in out)


NONCONSTANT_PRIMS = [p for p in PRIMITIVE_BANK
                     if len(set(_prim_table(p))) > 1]
# Deduplicate primitive specs by their truth table (keeps hidden generation canonical).
_dedupe: dict[tuple[int, ...], dict[str, Any]] = {}
for _p in PRIMITIVE_BANK:
    _dedupe.setdefault(_prim_table(_p), _p)
PRIMITIVE_BANK = list(_dedupe.values())
NONCONSTANT_PRIMS = [p for p in PRIMITIVE_BANK
                     if len(set(_prim_table(p))) > 1]


def _pick(rng: np.random.Generator, items):
    return items[int(rng.integers(0, len(items)))]


def _atomic_spec(rng: np.random.Generator, target: str, *, parent: str | None = None,
                 primitive: Mapping[str, Any] | None = None) -> dict[str, Any]:
    others = [v for v in CATEGORICAL_VARIABLES if v != target]
    p = parent or _pick(rng, others)
    prim = dict(primitive) if primitive is not None else dict(_pick(rng, NONCONSTANT_PRIMS))
    return {"kind": "categorical", "template": "atomic", "output": target,
            "input_vars": [p], "primitive": prim}


def _conjunction_spec(rng: np.random.Generator, target: str,
                      exclude: set[str] | None = None) -> dict[str, Any]:
    excluded = set(exclude or ())
    others = [v for v in CATEGORICAL_VARIABLES if v != target and v not in excluded]
    if len(others) < 2:
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
    i, j = rng.choice(others, size=2, replace=False).tolist()
    ti = int(rng.integers(1, 4)); tj = int(rng.integers(1, 4))
    prim = dict(_pick(rng, NONCONSTANT_PRIMS))
    return {"kind": "categorical", "template": "conjunction_gated", "output": target,
            "input_vars": [i, j], "gate_thresholds": {i: ti, j: tj},
            "primitive": prim, "fallback": "identity_on_first"}


def _switch_spec(rng: np.random.Generator, target: str,
                 function_var: str | None = None,
                 context_var: str | None = None,
                 exclude: set[str] | None = None) -> dict[str, Any]:
    excluded = set(exclude or ())
    others = [v for v in CATEGORICAL_VARIABLES if v != target and v not in excluded]
    if len(others) < 2:
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
    if function_var is None or context_var is None:
        chosen = rng.choice(others, size=2, replace=False).tolist()
        function_var, context_var = chosen[0], chosen[1]
    p_if = dict(_pick(rng, NONCONSTANT_PRIMS))
    candidates = [p for p in NONCONSTANT_PRIMS if _prim_table(p) != _prim_table(p_if)]
    p_else = dict(_pick(rng, candidates))
    threshold = int(rng.integers(1, 4))
    return {"kind": "categorical", "template": "switch", "output": target,
            "input_vars": [function_var, context_var], "function_var": function_var,
            "context_var": context_var, "threshold": threshold,
            "if_primitive": p_if, "else_primitive": p_else}


def _make_categorical_spec(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 4431])
    profiles = [
        "in_language_atomic", "in_language_conjunction", "in_language_switch",
        "no_relation", "outside_language", "unidentifiable", "composition",
        "changing", "misleading", "multiple_in_language",
    ]
    weights = np.asarray([0.16, 0.14, 0.14, 0.10, 0.10, 0.08, 0.08, 0.07, 0.07, 0.06])
    profile = profiles[int(rng.choice(len(profiles), p=weights / weights.sum()))]
    spec: dict[str, Any] = {
        "environment": "categorical", "seed": int(seed), "profile": profile,
        "variant": profile, "identifiable": True, "relations": [],
        "regime_relations": [], "regime_after": None, "latent_relation_sets": None,
        "baseline_correlations": [], "observation_noise_prob": 0.0,
        "initial_observations": 24,
    }
    if profile == "in_language_atomic":
        target = _pick(rng, CATEGORICAL_VARIABLES)
        spec["relations"] = [_atomic_spec(rng, target)]
    elif profile == "in_language_conjunction":
        spec["relations"] = [_conjunction_spec(rng, _pick(rng, CATEGORICAL_VARIABLES))]
    elif profile == "in_language_switch":
        spec["relations"] = [_switch_spec(rng, _pick(rng, CATEGORICAL_VARIABLES))]
    elif profile == "no_relation":
        spec["identifiable"] = True
        spec["variance_only"] = False
    elif profile == "outside_language":
        target = _pick(rng, CATEGORICAL_VARIABLES)
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
        roles = rng.choice(others, size=3, replace=False).tolist()
        expr = _pick(rng, ["ternary_mod4", "parity_mix", "bilinear_mod4"])
        if expr == "bilinear_mod4":
            input_vars = roles[:2]
        else:
            input_vars = roles
        spec["relations"] = [{
            "kind": "outside_categorical", "template": "outside_language",
            "output": target, "input_vars": input_vars, "expression_id": expr,
        }]
        spec["identifiable"] = False
    elif profile == "unidentifiable":
        target = _pick(rng, CATEGORICAL_VARIABLES)
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
        parent = _pick(rng, others)
        prim_a = _pick(rng, NONCONSTANT_PRIMS)
        prim_b = _pick(rng, [p for p in NONCONSTANT_PRIMS
                             if _prim_table(p) != _prim_table(prim_a)])
        rel_a = [_atomic_spec(rng, target, parent=parent, primitive=prim_a)]
        rel_b = [_atomic_spec(rng, target, parent=parent, primitive=prim_b)]
        spec["relations"] = rel_a
        spec["latent_relation_sets"] = [rel_a, rel_b]
        spec["identifiable"] = False
    elif profile == "composition":
        a, b, c = rng.choice(CATEGORICAL_VARIABLES, size=3, replace=False).tolist()
        r1 = _atomic_spec(rng, b, parent=a)
        r2 = _atomic_spec(rng, c, parent=b)
        spec["relations"] = [r1, r2]
    elif profile == "changing":
        target = _pick(rng, CATEGORICAL_VARIABLES)
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
        parent = _pick(rng, others)
        prim_a = _pick(rng, NONCONSTANT_PRIMS)
        prim_b = _pick(rng, [p for p in NONCONSTANT_PRIMS
                             if _prim_table(p) != _prim_table(prim_a)])
        spec["relations"] = [_atomic_spec(rng, target, parent=parent, primitive=prim_a)]
        spec["regime_relations"] = [_atomic_spec(rng, target, parent=parent,
                                                  primitive=prim_b)]
        spec["regime_after"] = int(rng.integers(6, 14))
        spec["identifiable"] = False
    elif profile == "misleading":
        target = _pick(rng, CATEGORICAL_VARIABLES)
        others = [v for v in CATEGORICAL_VARIABLES if v != target]
        parent, spurious = rng.choice(others, size=2, replace=False).tolist()
        spec["relations"] = [_atomic_spec(rng, target, parent=parent)]
        spec["baseline_correlations"] = [[CATEGORICAL_VARIABLES.index(parent),
                                          CATEGORICAL_VARIABLES.index(spurious), 1.0, 0]]
        spec["variant"] = "misleading_correlation"
    elif profile == "multiple_in_language":
        targets = rng.choice(CATEGORICAL_VARIABLES, size=2, replace=False).tolist()
        relations = []
        for t in targets:
            exclude = set(targets) - {t}
            if rng.random() < 0.5:
                relations.append(_atomic_spec(rng, t))
            else:
                # Ensure switch/conjunction parents are not the other target to avoid cycles.
                if rng.random() < 0.5:
                    relations.append(_conjunction_spec(rng, t, exclude=exclude))
                else:
                    relations.append(_switch_spec(rng, t, exclude=exclude))
        spec["relations"] = relations
    return spec


def _make_numeric_relation(rng: np.random.Generator, profile: str,
                           output: str) -> dict[str, Any]:
    parents = rng.choice(NUMERICAL_INPUTS, size=2, replace=False).tolist()
    if profile == "linear":
        n_par = 1 if rng.random() < 0.5 else 2
        iv = parents[:n_par]
        a = float(rng.uniform(-0.8, 0.8))
        b = {v: float(_pick(rng, [-1, 1]) * rng.uniform(0.5, 1.8)) for v in iv}
        return {"kind": "numeric", "template": "linear", "output": output,
                "input_vars": iv, "params": {"a": a, "b": b}}
    if profile == "quadratic":
        iv = parents[0]
        return {"kind": "numeric", "template": "quadratic", "output": output,
                "input_vars": [iv],
                "params": {"a": float(rng.uniform(-0.6, 0.6)),
                           "b": float(rng.uniform(-1.2, 1.2)),
                           "c": float(_pick(rng, [-1, 1]) * rng.uniform(0.35, 1.0))}}
    if profile == "threshold_relu":
        iv = parents[0]
        t = float(_pick(rng, [-1.0, -0.5, 0.0, 0.5, 1.0]))
        return {"kind": "numeric", "template": "threshold_relu", "output": output,
                "input_vars": [iv],
                "params": {"a": float(rng.uniform(-0.5, 0.5)),
                           "b": float(rng.uniform(-1.0, 1.0)),
                           "c": float(_pick(rng, [-1, 1]) * rng.uniform(0.6, 1.5)),
                           "t": t}}
    if profile == "interaction":
        i, j = parents[0], parents[1]
        return {"kind": "numeric", "template": "interaction", "output": output,
                "input_vars": [i, j],
                "params": {"a": float(rng.uniform(-0.5, 0.5)),
                           "b": float(rng.uniform(-0.8, 0.8)),
                           "c": float(rng.uniform(-0.8, 0.8)),
                           "d": float(_pick(rng, [-1, 1]) * rng.uniform(0.35, 0.9))}}
    if profile == "saturation":
        iv = parents[0]
        return {"kind": "numeric", "template": "saturation", "output": output,
                "input_vars": [iv],
                "params": {"a": float(rng.uniform(-0.5, 0.5)),
                           "b": float(_pick(rng, [-1, 1]) * rng.uniform(0.8, 2.0))}}
    if profile == "conditional_linear":
        fvar, cvar = parents[0], parents[1]
        t = float(_pick(rng, [-1.0, -0.5, 0.0, 0.5, 1.0]))
        b1 = float(rng.uniform(0.5, 1.6) * _pick(rng, [-1, 1]))
        b2 = float(rng.uniform(0.2, 1.4) * _pick(rng, [-1, 1]))
        if abs(b1 - b2) < 0.3:
            b2 = -b1
        return {"kind": "numeric", "template": "conditional_linear", "output": output,
                "input_vars": [fvar, cvar], "function_var": fvar, "context_var": cvar,
                "params": {"a1": float(rng.uniform(-0.5, 0.5)), "b1": b1,
                           "a2": float(rng.uniform(-0.5, 0.5)), "b2": b2, "t": t}}
    raise ValueError(profile)


def _numeric_outside_relation(rng: np.random.Generator, output: str) -> dict[str, Any]:
    inputs = rng.choice(NUMERICAL_INPUTS, size=3, replace=False).tolist()
    expr = _pick(rng, ["mixed_trig", "absolute_wave", "rational_mix"])
    iv = inputs[:2] if expr == "absolute_wave" else inputs
    return {"kind": "outside_numeric", "template": "outside_language",
            "output": output, "input_vars": iv, "expression_id": expr}


def _make_numerical_spec(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 4432])
    profiles = ["linear", "quadratic", "threshold_relu", "interaction", "saturation",
                "conditional_linear", "no_relation", "outside_language",
                "unidentifiable", "changing", "misleading"]
    weights = np.asarray([0.16, 0.11, 0.11, 0.11, 0.10, 0.11, 0.08, 0.08, 0.06,
                          0.04, 0.04])
    profile = profiles[int(rng.choice(len(profiles), p=weights / weights.sum()))]
    spec: dict[str, Any] = {
        "environment": "numerical", "seed": int(seed), "profile": profile,
        "variant": profile, "identifiable": True, "relations": [],
        "regime_relations": [], "regime_after": None,
        "latent_relation_sets": None, "baseline_correlations": [],
        "observation_noise_std": 0.0,
        "output_constants": {name: float(rng.uniform(-0.3, 0.3))
                             for name in NUMERICAL_OUTPUTS},
        "initial_observations": 28,
    }
    if profile in ("linear", "quadratic", "threshold_relu", "interaction",
                   "saturation", "conditional_linear"):
        output = _pick(rng, NUMERICAL_OUTPUTS)
        spec["relations"] = [_make_numeric_relation(rng, profile, output)]
    elif profile == "no_relation":
        spec["identifiable"] = True
    elif profile == "outside_language":
        output = _pick(rng, NUMERICAL_OUTPUTS)
        spec["relations"] = [_numeric_outside_relation(rng, output)]
        spec["identifiable"] = False
    elif profile == "unidentifiable":
        output = _pick(rng, NUMERICAL_OUTPUTS)
        other_profile_a = _pick(rng, ["linear", "quadratic"])
        other_profile_b = _pick(rng, ["threshold_relu", "interaction"])
        rel_a = [_make_numeric_relation(rng, other_profile_a, output)]
        rel_b = [_make_numeric_relation(rng, other_profile_b, output)]
        spec["relations"] = rel_a
        spec["latent_relation_sets"] = [rel_a, rel_b]
        spec["identifiable"] = False
    elif profile == "changing":
        output = _pick(rng, NUMERICAL_OUTPUTS)
        rel_a = [_make_numeric_relation(rng, "threshold_relu", output)]
        rel_b = [_make_numeric_relation(rng, "threshold_relu", output)]
        spec["relations"] = rel_a
        spec["regime_relations"] = rel_b
        spec["regime_after"] = int(rng.integers(2, 6))
        spec["identifiable"] = False
    elif profile == "misleading":
        output = _pick(rng, NUMERICAL_OUTPUTS)
        profile_rel = _pick(rng, ["linear", "quadratic", "threshold_relu"])
        rel = _make_numeric_relation(rng, profile_rel, output)
        parents = [str(v) for v in rel["input_vars"]]
        p = parents[0]
        others = [v for v in NUMERICAL_INPUTS if v not in parents and v != p]
        spurious = _pick(rng, others)
        spec["relations"] = [rel]
        spec["baseline_correlations"] = [[NUMERICAL_INPUTS.index(p),
                                          NUMERICAL_INPUTS.index(spurious), 1.0, 0.92]]
        spec["variant"] = "misleading_correlation"
    return spec


def _make_physics_spec(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 4433])
    return {
        "environment": "physics", "seed": int(seed), "profile": "physics",
        "variant": "physics", "identifiable": True, "relations": [],
        "mass": float(rng.uniform(1.2, 4.5)),
        "friction_coefficient": float(rng.uniform(0.15, 0.75)),
        "gravity": float(rng.uniform(8.5, 11.0)),
        "observation_noise_std": 0.0, "initial_observations": 24,
    }


def make_hidden_spec(environment: str, seed: int) -> dict[str, Any]:
    env = str(environment)
    if env == "categorical":
        return _make_categorical_spec(int(seed))
    if env == "numerical":
        return _make_numerical_spec(int(seed))
    if env == "physics":
        return _make_physics_spec(int(seed))
    raise ValueError(f"unknown M4 environment: {environment}")


def hidden_spec_fingerprint(spec: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in spec.items() if k != "seed"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
