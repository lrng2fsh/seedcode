"""Public, documented hypothesis language for MeshConcept M4.

This module contains only the *supplied* representation language: categorical local
primitives, three categorical relation templates, continuous equation templates and a
minimal 1-D friction-dynamics template.  It contains no environment instances, hidden
equations, scenario metadata or labels.  The same grammar is implemented independently
inside the isolated benchmark worker so that the worker never imports agent code.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

LANGUAGE_VERSION = "meshconcept-m4-hypothesis-language-v1"
CATEGORICAL_TEMPLATES = ("atomic", "conjunction_gated", "switch")
NUMERIC_TEMPLATES = (
    "constant", "linear", "quadratic", "threshold_relu", "interaction",
    "saturation", "conditional_linear", "physics_friction",
)


def primitive_table(spec: Mapping[str, Any]) -> np.ndarray:
    """Return the 4-entry table of a categorical primitive on x in {0,1,2,3}."""
    x = np.arange(4, dtype=np.int64)
    name = str(spec["name"])
    if name == "const":
        return np.full(4, int(spec["c"]), dtype=np.int64)
    if name == "add":
        return (x + int(spec["k"])) % 4
    if name == "neg":
        return (3 - x).astype(np.int64)
    if name == "gate_inc":
        t = int(spec["t"])
        return np.where(x >= t, (x + 1) % 4, x).astype(np.int64)
    if name == "gate_dec":
        t = int(spec["t"])
        return np.where(x >= t, (x - 1) % 4, x).astype(np.int64)
    if name == "gate_set":
        t = int(spec["t"])
        return np.where(x >= t, int(spec["v"]), x).astype(np.int64)
    raise ValueError(f"unknown categorical primitive: {name}")


def _build_primitive_bank() -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    for c in range(4):
        raw.append({"name": "const", "c": c})
    for k in range(4):
        raw.append({"name": "add", "k": k})
    raw.append({"name": "neg"})
    for t in (1, 2, 3):
        raw.append({"name": "gate_inc", "t": t})
    for t in (1, 2, 3):
        raw.append({"name": "gate_dec", "t": t})
    for t in (1, 2, 3):
        for v in range(4):
            raw.append({"name": "gate_set", "t": t, "v": v})
    seen: set[tuple[int, ...]] = set()
    bank: list[dict[str, Any]] = []
    for spec in raw:
        table = tuple(int(v) for v in primitive_table(spec))
        if table in seen:
            continue
        seen.add(table)
        bank.append(spec)
    return bank


CATEGORICAL_PRIMITIVES: list[dict[str, Any]] = _build_primitive_bank()
CATEGORICAL_PRIMITIVE_TABLES: np.ndarray = np.asarray(
    [primitive_table(spec) for spec in CATEGORICAL_PRIMITIVES], dtype=np.int64)


def apply_primitive(spec: Mapping[str, Any], values: Any) -> np.ndarray:
    table = primitive_table(spec)
    arr = np.asarray(values, dtype=np.int64)
    return table[np.clip(arr, 0, 3)]


def primitive_key(spec: Mapping[str, Any]) -> str:
    name = str(spec["name"])
    if name == "const":
        return f"const({int(spec['c'])})"
    if name == "add":
        return f"add({int(spec['k'])})"
    if name == "neg":
        return "neg()"
    if name in ("gate_inc", "gate_dec"):
        return f"{name}({int(spec['t'])})"
    if name == "gate_set":
        return f"gate_set({int(spec['t'])},{int(spec['v'])})"
    return name


def categorical_relation_predict(spec: Mapping[str, Any], inputs: Mapping[str, Any] | np.ndarray,
                                 variable_names: Sequence[str] | None = None) -> np.ndarray:
    """Evaluate a categorical relation specification on a mapping or row array."""
    if isinstance(inputs, Mapping):
        def col(name: str) -> np.ndarray:
            value = inputs[name]
            return np.atleast_1d(np.asarray(value, dtype=np.int64))
        n = len(next(iter(inputs.values()))) if inputs else 1
    else:
        arr = np.asarray(inputs, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if variable_names is None:
            raise ValueError("variable_names required for array inputs")
        n = arr.shape[0]
        def col(name: str) -> np.ndarray:
            return arr[:, list(variable_names).index(name)]
    template = str(spec["template"])
    if template == "atomic":
        ix = list(spec["input_vars"])[0]
        x = col(ix) if isinstance(inputs, Mapping) else col(ix)
        return apply_primitive(spec["primitive"], x).reshape(n)
    if template == "conjunction_gated":
        ivars = list(spec["input_vars"])
        i, j = ivars[0], ivars[1]
        xi = col(i) if isinstance(inputs, Mapping) else col(i)
        xj = col(j) if isinstance(inputs, Mapping) else col(j)
        gates = spec.get("gate_thresholds", {})
        ti = int(gates.get(i, spec.get("threshold_i", 1)))
        tj = int(gates.get(j, spec.get("threshold_j", 1)))
        cond = (xi >= ti) & (xj >= tj)
        prim = apply_primitive(spec["primitive"], xi)
        out = np.where(cond, prim, xi)
        return out.astype(np.int64).reshape(n)
    if template == "switch":
        ivars = list(spec["input_vars"])
        fvar = str(spec.get("function_var", ivars[0]))
        cvar = str(spec.get("context_var", ivars[1]))
        xf = col(fvar) if isinstance(inputs, Mapping) else col(fvar)
        xc = col(cvar) if isinstance(inputs, Mapping) else col(cvar)
        t = int(spec["threshold"])
        if_prim = apply_primitive(spec["if_primitive"], xf)
        else_prim = apply_primitive(spec["else_primitive"], xf)
        out = np.where(xc >= t, if_prim, else_prim)
        return out.astype(np.int64).reshape(n)
    raise ValueError(f"unknown categorical template: {template}")


def numerical_relation_predict(spec: Mapping[str, Any], inputs: Mapping[str, Any] | np.ndarray,
                               variable_names: Sequence[str] | None = None) -> np.ndarray:
    """Evaluate a continuous relation specification on mapping/row inputs."""
    if isinstance(inputs, Mapping):
        def col(name: str) -> np.ndarray:
            return np.atleast_1d(np.asarray(inputs[name], dtype=np.float64))
        n = len(next(iter(inputs.values()))) if inputs else 1
    else:
        arr = np.asarray(inputs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if variable_names is None:
            raise ValueError("variable_names required for array inputs")
        n = arr.shape[0]
        names = list(variable_names)
        def col(name: str) -> np.ndarray:
            return arr[:, names.index(name)]
    template = str(spec["template"])
    ivars = [str(v) for v in spec.get("input_vars", [])]
    params = spec.get("params", {}) or {}
    if template == "constant":
        return np.full(n, float(params.get("a", 0.0)), dtype=np.float64)
    if template == "linear":
        out = np.full(n, float(params.get("a", 0.0)), dtype=np.float64)
        coeffs = params.get("b", {}) or {}
        for v in ivars:
            out = out + float(coeffs.get(v, 0.0)) * col(v)
        return out
    if template == "quadratic":
        v = ivars[0]
        x = col(v)
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * x
                + float(params.get("c", 0.0)) * x * x).reshape(n)
    if template == "threshold_relu":
        v = ivars[0]
        x = col(v)
        t = float(params.get("t", 0.0))
        hinge = np.maximum(0.0, x - t)
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * x
                + float(params.get("c", 0.0)) * hinge).reshape(n)
    if template == "interaction":
        vi, vj = ivars[0], ivars[1]
        xi, xj = col(vi), col(vj)
        return (float(params.get("a", 0.0)) + float(params.get("b", 0.0)) * xi
                + float(params.get("c", 0.0)) * xj
                + float(params.get("d", 0.0)) * xi * xj).reshape(n)
    if template == "saturation":
        v = ivars[0]
        x = col(v)
        return (float(params.get("a", 0.0))
                + float(params.get("b", 0.0)) * np.tanh(x)).reshape(n)
    if template == "conditional_linear":
        fvar = str(spec.get("function_var", ivars[0]))
        cvar = str(spec.get("context_var", ivars[1] if len(ivars) > 1 else ivars[0]))
        xf, xc = col(fvar), col(cvar)
        t = float(params.get("t", 0.0))
        high = xc >= t
        high_val = float(params.get("a1", 0.0)) + float(params.get("b1", 0.0)) * xf
        low_val = float(params.get("a2", 0.0)) + float(params.get("b2", 0.0)) * xf
        return np.where(high, high_val, low_val).astype(np.float64).reshape(n)
    if template == "physics_friction":
        force_var = str(spec.get("force_var", ivars[0]))
        velocity_var = str(spec.get("velocity_var", ivars[1]))
        F, v = col(force_var), col(velocity_var)
        m = max(float(params.get("m", 1.0)), 1e-9)
        f = max(float(params.get("f", 0.0)), 0.0)
        eps = float(params.get("eps", 1e-9))
        moving = np.abs(v) > eps
        direction = np.where(moving, np.sign(v), np.sign(F))
        # A block at rest remains at rest while |F| <= f.
        moving_case = moving | (np.abs(F) > f)
        accel = np.where(moving_case, (F - f * direction) / m, 0.0)
        return accel.astype(np.float64).reshape(n)
    raise ValueError(f"unknown numerical template: {template}")


def categorical_relation_complexity(spec: Mapping[str, Any]) -> int:
    template = str(spec.get("template"))
    return {"atomic": 1, "conjunction_gated": 2, "switch": 3}.get(template, 10)


def numerical_relation_complexity(spec: Mapping[str, Any]) -> int:
    template = str(spec.get("template"))
    return {
        "constant": 1, "linear": 2, "quadratic": 3, "saturation": 3,
        "threshold_relu": 4, "interaction": 4, "conditional_linear": 5,
        "physics_friction": 6,
    }.get(template, 10)


def numeric_expression_text(spec: Mapping[str, Any]) -> str:
    template = str(spec.get("template"))
    p = spec.get("params", {}) or {}
    iv = list(spec.get("input_vars", []))
    if template == "constant":
        return f"{float(p.get('a', 0.0)):.6g}"
    if template == "linear":
        parts = [f"{float(p.get('a', 0.0)):.6g}"]
        for v in iv:
            parts.append(f"{float((p.get('b') or {}).get(v, 0.0)):.6g}*{v}")
        return " + ".join(parts)
    if template == "quadratic":
        return (f"{float(p.get('a', 0.0)):.6g} + {float(p.get('b', 0.0)):.6g}*{iv[0]}"
                f" + {float(p.get('c', 0.0)):.6g}*{iv[0]}^2")
    if template == "threshold_relu":
        return (f"{float(p.get('a', 0.0)):.6g} + {float(p.get('b', 0.0)):.6g}*{iv[0]}"
                f" + {float(p.get('c', 0.0)):.6g}*max(0,{iv[0]}-{float(p.get('t', 0.0)):.6g})")
    if template == "interaction":
        return (f"{float(p.get('a', 0.0)):.6g} + {float(p.get('b', 0.0)):.6g}*{iv[0]}"
                f" + {float(p.get('c', 0.0)):.6g}*{iv[1]} + {float(p.get('d', 0.0)):.6g}*{iv[0]}*{iv[1]}")
    if template == "saturation":
        return f"{float(p.get('a', 0.0)):.6g} + {float(p.get('b', 0.0)):.6g}*tanh({iv[0]})"
    if template == "conditional_linear":
        fvar = spec.get("function_var", iv[0]); cvar = spec.get("context_var", iv[1])
        return (f"if {cvar}>={float(p.get('t', 0.0)):.6g} then "
                f"{float(p.get('a1', 0.0)):.6g}+{float(p.get('b1', 0.0)):.6g}*{fvar} else "
                f"{float(p.get('a2', 0.0)):.6g}+{float(p.get('b2', 0.0)):.6g}*{fvar}")
    if template == "physics_friction":
        fvar = spec.get("force_var", iv[0]); vvar = spec.get("velocity_var", iv[1])
        return (f"a=0 if |{vvar}|~0 and |{fvar}|<={float(p.get('f', 0.0)):.6g} else "
                f"({fvar}-{float(p.get('f', 0.0)):.6g}*sign(v_or_F))/{float(p.get('m', 1.0)):.6g}")
    return str(spec)


def categorical_expression_text(spec: Mapping[str, Any]) -> str:
    template = str(spec.get("template"))
    iv = list(spec.get("input_vars", []))
    if template == "atomic":
        return f"{spec.get('output')} = {primitive_key(spec['primitive'])}({iv[0]})"
    if template == "conjunction_gated":
        gates = spec.get("gate_thresholds", {})
        return (f"{spec.get('output')} = {primitive_key(spec['primitive'])}({iv[0]}) if "
                f"{iv[0]}>={gates.get(iv[0])} and {iv[1]}>={gates.get(iv[1])} else {iv[0]}")
    if template == "switch":
        fvar = spec.get("function_var", iv[0]); cvar = spec.get("context_var", iv[1])
        return (f"{spec.get('output')} = {primitive_key(spec['if_primitive'])}({fvar}) if "
                f"{cvar}>={spec.get('threshold')} else {primitive_key(spec['else_primitive'])}({fvar})")
    return str(spec)
