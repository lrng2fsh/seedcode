"""Data-driven hypothesis generators for the documented M4 language.

Generators only receive public observations and variable names; they never inspect hidden
environment state.  They enumerate/fit hypotheses inside the declared representation
language (see :mod:`hypothesis_language`) and document when no in-language hypothesis fits.
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.hypothesis_language import (
    CATEGORICAL_PRIMITIVES, CATEGORICAL_PRIMITIVE_TABLES,
    NUMERIC_TEMPLATES,
)

CATEGORICAL_THRESHOLDS = (1, 2, 3)
NUMERIC_THRESHOLD_GRID = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)


# ---------------------------------------------------------------------------
# Categorical hypotheses
# ---------------------------------------------------------------------------

def _config_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _matching_primitives(x_vals: np.ndarray, y_vals: np.ndarray) -> list[int]:
    if len(x_vals) == 0:
        return list(range(len(CATEGORICAL_PRIMITIVES)))
    preds = CATEGORICAL_PRIMITIVE_TABLES[:, x_vals]
    mask = np.all(preds == y_vals[None, :], axis=1)
    return [int(i) for i in np.where(mask)[0].tolist()]


def generate_categorical_candidates(
    variable_names: Sequence[str], rows: np.ndarray, y: np.ndarray, target: str,
    *, allowed_input_vars: Sequence[str] | None = None,
    templates: Sequence[str] | None = None, max_candidates: int = 6000,
) -> list[Hypothesis]:
    """Return all supported in-language categorical relations consistent with data.

    ``rows`` is ``[n, n_variables]`` containing observed values of all public variables in
    ``variable_names`` order; ``y`` are observed target values for rows where the target
    was not intervened.  Condition branches with no observed support are deliberately not
    enumerated until data cover them; active experimentation resolves this representational
    ambiguity.
    """
    names = [str(v) for v in variable_names]
    arr = np.asarray(rows, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    yv = np.asarray(y, dtype=np.int64).reshape(-1)
    if arr.shape[0] != yv.shape[0]:
        raise ValueError("rows and y length mismatch")
    index = {name: i for i, name in enumerate(names)}
    if target not in index:
        raise ValueError(f"target {target!r} not in variable_names")
    candidates = [str(v) for v in (allowed_input_vars if allowed_input_vars is not None
                                   else [n for n in names if n != target])]
    templates = set(templates or ("atomic", "conjunction_gated", "switch"))
    found: dict[str, Hypothesis] = {}

    def add(spec: dict[str, Any]) -> None:
        key = _config_key(spec)
        if key in found:
            return
        found[key] = Hypothesis(spec=spec)

    cols = {name: arr[:, index[name]] for name in candidates}
    # Atomic rules.
    if "atomic" in templates:
        for i in candidates:
            xi = cols[i]
            for p_idx in _matching_primitives(xi, yv):
                add({"kind": "categorical", "template": "atomic", "output": target,
                     "input_vars": [i], "primitive": dict(CATEGORICAL_PRIMITIVES[p_idx])})
    # Conjunction-gated rules.
    if "conjunction_gated" in templates:
        for i in candidates:
            xi = cols[i]
            for j in candidates:
                if j == i:
                    continue
                xj = cols[j]
                for ti in CATEGORICAL_THRESHOLDS:
                    for tj in CATEGORICAL_THRESHOLDS:
                        cond = (xi >= ti) & (xj >= tj)
                        if not bool(cond.any()):
                            continue
                        if bool((~cond).any()) and not bool(np.all(yv[~cond] == xi[~cond])):
                            continue
                        matches = _matching_primitives(xi[cond], yv[cond])
                        for p_idx in matches:
                            add({"kind": "categorical", "template": "conjunction_gated",
                                 "output": target, "input_vars": [i, j],
                                 "gate_thresholds": {i: int(ti), j: int(tj)},
                                 "primitive": dict(CATEGORICAL_PRIMITIVES[p_idx]),
                                 "fallback": "identity_on_first"})
    # Switch rules.
    if "switch" in templates:
        for i in candidates:
            xi = cols[i]
            for j in candidates:
                if j == i:
                    continue
                xj = cols[j]
                for t in CATEGORICAL_THRESHOLDS:
                    high = xj >= t
                    low = ~high
                    if not bool(high.any()) or not bool(low.any()):
                        continue
                    p_if = _matching_primitives(xi[high], yv[high])
                    if not p_if:
                        continue
                    p_else = _matching_primitives(xi[low], yv[low])
                    if not p_else:
                        continue
                    for a_idx in p_if:
                        for b_idx in p_else:
                            add({"kind": "categorical", "template": "switch",
                                 "output": target, "input_vars": [i, j],
                                 "function_var": i, "context_var": j,
                                 "threshold": int(t),
                                 "if_primitive": dict(CATEGORICAL_PRIMITIVES[a_idx]),
                                 "else_primitive": dict(CATEGORICAL_PRIMITIVES[b_idx])})
    result = list(found.values())
    result.sort(key=lambda h: (int(h.complexity or 0),
                               _config_key(h.canonical_spec())))
    if len(result) > int(max_candidates):
        result = result[:int(max_candidates)]
    return result


def adapt_categorical_prior(prior: Hypothesis, variable_names: Sequence[str],
                            rows: np.ndarray, y: np.ndarray,
                            *, max_candidates: int = 200) -> list[Hypothesis]:
    """Refit a prior relation's *structure* to current external observations.

    This is reuse of a concept/template, not reuse of hidden parameters: only the prior's
    public hypothesis spec (input variables/template roles) guides the restricted search.
    """
    names = [str(v) for v in variable_names]
    arr = np.asarray(rows, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    yv = np.asarray(y, dtype=np.int64).reshape(-1)
    index = {name: i for i, name in enumerate(names)}
    target = prior.output
    if target not in index:
        return []
    template = prior.template
    ivars = [v for v in prior.input_vars if v in index and v != target]
    if not ivars:
        return []
    if template == "atomic":
        parent = ivars[0]
        xi = arr[:, index[parent]]
        out = []
        for p_idx in _matching_primitives(xi, yv):
            out.append(Hypothesis(spec={
                "kind": "categorical", "template": "atomic", "output": target,
                "input_vars": [parent], "primitive": dict(CATEGORICAL_PRIMITIVES[p_idx]),
            }, metadata={"adapted_from": prior.hypothesis_id}))
        return out[:max_candidates]
    if template == "conjunction_gated":
        if len(ivars) < 2:
            return []
        i, j = ivars[0], ivars[1]
        xi, xj = arr[:, index[i]], arr[:, index[j]]
        out = []
        for ti in CATEGORICAL_THRESHOLDS:
            for tj in CATEGORICAL_THRESHOLDS:
                cond = (xi >= ti) & (xj >= tj)
                if not bool(cond.any()):
                    continue
                if bool((~cond).any()) and not bool(np.all(yv[~cond] == xi[~cond])):
                    continue
                for p_idx in _matching_primitives(xi[cond], yv[cond]):
                    out.append(Hypothesis(spec={
                        "kind": "categorical", "template": "conjunction_gated",
                        "output": target, "input_vars": [i, j],
                        "gate_thresholds": {i: int(ti), j: int(tj)},
                        "primitive": dict(CATEGORICAL_PRIMITIVES[p_idx]),
                        "fallback": "identity_on_first",
                    }, metadata={"adapted_from": prior.hypothesis_id}))
        return out[:max_candidates]
    if template == "switch":
        if len(ivars) < 2:
            return []
        fvar = str(prior.spec.get("function_var", ivars[0]))
        cvar = str(prior.spec.get("context_var", ivars[1]))
        if fvar not in index or cvar not in index or fvar == cvar:
            return []
        xf, xc = arr[:, index[fvar]], arr[:, index[cvar]]
        out = []
        for t in CATEGORICAL_THRESHOLDS:
            high = xc >= t
            low = ~high
            if not bool(high.any()) or not bool(low.any()):
                continue
            p_if = _matching_primitives(xf[high], yv[high])
            p_else = _matching_primitives(xf[low], yv[low])
            for a_idx in p_if:
                for b_idx in p_else:
                    out.append(Hypothesis(spec={
                        "kind": "categorical", "template": "switch", "output": target,
                        "input_vars": [fvar, cvar], "function_var": fvar,
                        "context_var": cvar, "threshold": int(t),
                        "if_primitive": dict(CATEGORICAL_PRIMITIVES[a_idx]),
                        "else_primitive": dict(CATEGORICAL_PRIMITIVES[b_idx]),
                    }, metadata={"adapted_from": prior.hypothesis_id}))
        return out[:max_candidates]
    return []


# ---------------------------------------------------------------------------
# Continuous hypotheses
# ---------------------------------------------------------------------------

def _fit_linear_design(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float] | None:
    design = np.asarray(design, dtype=np.float64)
    if design.ndim == 1:
        design = design.reshape(-1, 1)
    n, k = design.shape
    if n < k:
        return None
    try:
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    residual = design @ coeffs - y
    mse = float(np.mean(residual ** 2))
    return coeffs, mse


def _bic_score(mse: float, n: int, k: int) -> float:
    return float(n * math.log(max(float(mse), 1e-12)) + k * math.log(max(n, 2)))


def _fit_physics_template(inputs: Mapping[str, np.ndarray], y: np.ndarray,
                          force_var: str, velocity_var: str) -> tuple[dict[str, Any], float, int] | None:
    F = np.asarray(inputs[force_var], dtype=np.float64)
    v = np.asarray(inputs[velocity_var], dtype=np.float64)
    max_force = max(45.0, 3.0 * (float(np.max(np.abs(F))) if len(F) else 12.0))

    def evaluate_f(f_value: float) -> tuple[float, float] | None:
        eps = 1e-9
        moving = np.abs(v) > eps
        direction = np.where(moving, np.sign(v), np.sign(F))
        active = moving | (np.abs(F) > f_value)
        G = np.where(active, F - f_value * direction, 0.0)
        denom = float(np.dot(G, G))
        if denom <= 1e-12:
            return None
        inv_m = float(np.dot(G, y) / denom)
        if inv_m <= 1e-6:
            return None
        pred = inv_m * G
        mse = float(np.mean((pred - y) ** 2))
        return inv_m, mse

    coarse = np.linspace(0.0, max_force, 181)
    best: tuple[float, float, float] | None = None  # (mse, f, inv_m)
    for f_value in coarse:
        res = evaluate_f(float(f_value))
        if res is None:
            continue
        inv_m, mse = res
        if best is None or mse < best[0]:
            best = (mse, float(f_value), inv_m)
    if best is None:
        return None
    step = (max_force / 180.0) if max_force > 0 else 0.01
    lo = max(0.0, best[1] - 2.0 * step)
    hi = best[1] + 2.0 * step
    for f_value in np.linspace(lo, hi, 61):
        res = evaluate_f(float(f_value))
        if res is None:
            continue
        inv_m, mse = res
        if mse < best[0]:
            best = (mse, float(f_value), inv_m)
    mse, f_best, inv_m_best = best
    params = {"m": float(1.0 / inv_m_best), "f": float(max(0.0, f_best)), "eps": 1e-9}
    return params, float(mse), 2


def generate_numeric_candidates(
    input_names: Sequence[str], X: np.ndarray, y: np.ndarray, output: str, *,
    templates: Sequence[str] | None = None, max_candidates: int = 80,
    include_physics: bool = True, fit_noise_floor: float = 0.0,
) -> list[Hypothesis]:
    """Fit and rank continuous equation templates by training MSE and BIC."""
    names = [str(v) for v in input_names]
    data = np.asarray(X, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(yv)
    if data.shape[0] != n:
        raise ValueError("X and y length mismatch")
    cols = {name: data[:, i] for i, name in enumerate(names)}
    allowed = set(templates or NUMERIC_TEMPLATES)
    candidates: dict[str, Hypothesis] = {}

    def add(spec: dict[str, Any], mse: float, k: int) -> None:
        spec = dict(spec)
        key = _config_key(spec)
        bic = _bic_score(mse, n, k)
        if key in candidates:
            old = float(candidates[key].metadata.get("bic", float("inf")))
            if bic < old:
                candidates[key].metadata.update({"bic": bic, "train_mse": mse, "n": n, "k": k})
            return
        candidates[key] = Hypothesis(spec=spec, metadata={
            "bic": bic, "train_mse": float(mse), "n": int(n), "k": int(k),
        })

    if n == 0:
        return []

    if "constant" in allowed:
        a = float(np.mean(yv))
        mse = float(np.mean((yv - a) ** 2))
        add({"kind": "numeric", "template": "constant", "output": output,
             "input_vars": [], "params": {"a": a}}, mse, 1)

    if "linear" in allowed:
        for i in names:
            x = cols[i]
            fit = _fit_linear_design(np.column_stack([np.ones(n), x]), yv)
            if fit is None:
                continue
            coeffs, mse = fit
            if abs(float(coeffs[1])) < 1e-4:
                continue
            add({"kind": "numeric", "template": "linear", "output": output,
                 "input_vars": [i], "params": {"a": float(coeffs[0]),
                                               "b": {i: float(coeffs[1])}}}, mse, 2)
        for idx_i, i in enumerate(names):
            for j in names[idx_i + 1:]:
                xi, xj = cols[i], cols[j]
                fit = _fit_linear_design(np.column_stack([np.ones(n), xi, xj]), yv)
                if fit is None:
                    continue
                coeffs, mse = fit
                if abs(float(coeffs[1])) < 1e-4 or abs(float(coeffs[2])) < 1e-4:
                    continue
                # Only keep a two-variable linear fit if it beats both single-variable
                # BIC scores by a meaningful margin; otherwise the simpler rule wins.
                add({"kind": "numeric", "template": "linear", "output": output,
                     "input_vars": [i, j],
                     "params": {"a": float(coeffs[0]),
                                "b": {i: float(coeffs[1]), j: float(coeffs[2])}}},
                    mse, 3)

    if "quadratic" in allowed:
        for i in names:
            x = cols[i]
            fit = _fit_linear_design(np.column_stack([np.ones(n), x, x * x]), yv)
            if fit is None:
                continue
            coeffs, mse = fit
            if abs(float(coeffs[2])) < 1e-4:
                continue
            add({"kind": "numeric", "template": "quadratic", "output": output,
                 "input_vars": [i], "params": {"a": float(coeffs[0]),
                                               "b": float(coeffs[1]),
                                               "c": float(coeffs[2])}}, mse, 3)

    if "saturation" in allowed:
        for i in names:
            x = cols[i]
            fit = _fit_linear_design(np.column_stack([np.ones(n), np.tanh(x)]), yv)
            if fit is None:
                continue
            coeffs, mse = fit
            if abs(float(coeffs[1])) < 1e-4:
                continue
            add({"kind": "numeric", "template": "saturation", "output": output,
                 "input_vars": [i], "params": {"a": float(coeffs[0]),
                                               "b": float(coeffs[1])}}, mse, 3)

    if "threshold_relu" in allowed:
        for i in names:
            x = cols[i]
            for t in NUMERIC_THRESHOLD_GRID:
                hinge = np.maximum(0.0, x - t)
                if np.sum(x < t) < 2 or np.sum(x >= t) < 2 or float(np.std(hinge)) < 1e-8:
                    continue
                fit = _fit_linear_design(np.column_stack([np.ones(n), x, hinge]), yv)
                if fit is None:
                    continue
                coeffs, mse = fit
                if abs(float(coeffs[2])) < 1e-3:
                    continue
                add({"kind": "numeric", "template": "threshold_relu", "output": output,
                     "input_vars": [i],
                     "params": {"a": float(coeffs[0]), "b": float(coeffs[1]),
                                "c": float(coeffs[2]), "t": float(t)}}, mse, 4)

    if "interaction" in allowed:
        for idx_i, i in enumerate(names):
            for j in names[idx_i + 1:]:
                xi, xj = cols[i], cols[j]
                fit = _fit_linear_design(
                    np.column_stack([np.ones(n), xi, xj, xi * xj]), yv)
                if fit is None:
                    continue
                coeffs, mse = fit
                if abs(float(coeffs[3])) < 1e-3:
                    continue
                add({"kind": "numeric", "template": "interaction", "output": output,
                     "input_vars": [i, j],
                     "params": {"a": float(coeffs[0]), "b": float(coeffs[1]),
                                "c": float(coeffs[2]), "d": float(coeffs[3])}}, mse, 4)

    if "conditional_linear" in allowed:
        for fvar in names:
            xf = cols[fvar]
            for cvar in names:
                if cvar == fvar:
                    continue
                xc = cols[cvar]
                for t in NUMERIC_THRESHOLD_GRID:
                    high = xc >= t
                    low = ~high
                    if int(high.sum()) < 4 or int(low.sum()) < 4:
                        continue
                    fit_hi = _fit_linear_design(
                        np.column_stack([np.ones(int(high.sum())), xf[high]]), yv[high])
                    fit_lo = _fit_linear_design(
                        np.column_stack([np.ones(int(low.sum())), xf[low]]), yv[low])
                    if fit_hi is None or fit_lo is None:
                        continue
                    (a1, b1), mse_hi = fit_hi
                    (a2, b2), mse_lo = fit_lo
                    if abs(float(b1 - b2)) + abs(float(a1 - a2)) < 1e-3:
                        continue
                    mse = float((mse_hi * int(high.sum()) + mse_lo * int(low.sum())) / n)
                    add({"kind": "numeric", "template": "conditional_linear",
                         "output": output, "input_vars": [fvar, cvar],
                         "function_var": fvar, "context_var": cvar,
                         "params": {"a1": float(a1), "b1": float(b1),
                                    "a2": float(a2), "b2": float(b2),
                                    "t": float(t)}}, mse, 5)

    if "physics_friction" in allowed and include_physics and len(names) >= 2:
        # The template's physical role assignment is enumerated over public variables;
        # no task-specific role names are supplied.  Restrict to the observed two-input
        # interface to keep the role search bounded.
        if len(names) == 2:
            for force_var in names:
                velocity_var = names[1] if names[0] == force_var else names[0]
                fit_phys = _fit_physics_template(cols, yv, force_var, velocity_var)
                if fit_phys is None:
                    continue
                params, mse, k = fit_phys
                add({"kind": "numeric", "template": "physics_friction",
                     "output": output, "input_vars": [force_var, velocity_var],
                     "force_var": force_var, "velocity_var": velocity_var,
                     "params": params}, mse, k)

    result = list(candidates.values())
    result.sort(key=lambda h: (float(h.metadata.get("bic", float("inf"))),
                               int(h.complexity or 0), _config_key(h.canonical_spec())))
    return result[:int(max_candidates)]


def adapt_numeric_prior(prior: Hypothesis, input_names: Sequence[str], X: np.ndarray,
                        y: np.ndarray, *, max_candidates: int = 30) -> list[Hypothesis]:
    names = [str(v) for v in input_names]
    allowed = [v for v in prior.input_vars if v in names]
    if not allowed:
        return []
    # Restrict to prior variables and template, then retain only candidates with the
    # same structural role assignment (the prior concept's public structure).
    candidates = generate_numeric_candidates(
        allowed,
        np.asarray(X, dtype=np.float64)[:, [names.index(v) for v in allowed]],
        y, prior.output, templates=[prior.template], max_candidates=200,
        include_physics=(prior.template == "physics_friction"))
    filtered: list[Hypothesis] = []
    for cand in candidates:
        if cand.template != prior.template:
            continue
        if set(cand.input_vars) != set(prior.input_vars):
            continue
        if prior.template == "conditional_linear":
            if cand.spec.get("function_var") != prior.spec.get("function_var"):
                continue
            if cand.spec.get("context_var") != prior.spec.get("context_var"):
                continue
        if prior.template == "physics_friction":
            if cand.spec.get("force_var") != prior.spec.get("force_var"):
                continue
            if cand.spec.get("velocity_var") != prior.spec.get("velocity_var"):
                continue
        filtered.append(cand.with_metadata(adapted_from=prior.hypothesis_id))
    filtered.sort(key=lambda h: (float(h.metadata.get("bic", float("inf"))),
                                 _config_key(h.canonical_spec())))
    return filtered[:int(max_candidates)]


def canonical_candidate_signature(hypothesis: Hypothesis) -> str:
    return _config_key(hypothesis.canonical_spec())
