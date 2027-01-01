"""Typed expression construction and compositional program search beyond M4 templates.

The public expression grammar is a small primitive vocabulary (mod-4 constants,
variables, unary shifts/negation, binary arithmetic and a conditional gate).  Programs
are executable JSON ASTs; search is budgeted and guided only by external observations.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

MAX_COMPOSITION_DEPTH = 3


def evaluate_expression(expr: Mapping[str, Any], env: Mapping[str, Any]) -> int:
    op = str(expr["op"])
    if op == "var":
        return int(env[expr["name"]]) % 4
    if op == "const":
        return int(expr.get("value", 0)) % 4
    if op == "addc":
        return (evaluate_expression(expr["arg"], env) + int(expr["k"])) % 4
    if op == "mulc":
        return (evaluate_expression(expr["arg"], env) * int(expr["k"])) % 4
    if op == "neg":
        return (-evaluate_expression(expr["arg"], env)) % 4
    if op == "add":
        return (evaluate_expression(expr["a"], env) +
                evaluate_expression(expr["b"], env)) % 4
    if op == "sub":
        return (evaluate_expression(expr["a"], env) -
                evaluate_expression(expr["b"], env)) % 4
    if op == "mul":
        return (evaluate_expression(expr["a"], env) *
                evaluate_expression(expr["b"], env)) % 4
    if op == "gate":
        if int(env[expr["var"]]) >= int(expr["threshold"]):
            return evaluate_expression(expr["then"], env)
        return evaluate_expression(expr["else"], env)
    raise ValueError(f"unknown expression op: {op}")


def evaluate_expression_batch(expr: Mapping[str, Any], columns: Mapping[str, np.ndarray],
                              n: int) -> np.ndarray:
    op = str(expr["op"])
    if op == "var":
        return np.asarray(columns[expr["name"]], dtype=np.int64) % 4
    if op == "const":
        return np.full(n, int(expr.get("value", 0)) % 4, dtype=np.int64)
    if op == "addc":
        return (evaluate_expression_batch(expr["arg"], columns, n) + int(expr["k"])) % 4
    if op == "mulc":
        return (evaluate_expression_batch(expr["arg"], columns, n) * int(expr["k"])) % 4
    if op == "neg":
        return (-evaluate_expression_batch(expr["arg"], columns, n)) % 4
    if op == "add":
        return (evaluate_expression_batch(expr["a"], columns, n) +
                evaluate_expression_batch(expr["b"], columns, n)) % 4
    if op == "sub":
        return (evaluate_expression_batch(expr["a"], columns, n) -
                evaluate_expression_batch(expr["b"], columns, n)) % 4
    if op == "mul":
        return (evaluate_expression_batch(expr["a"], columns, n) *
                evaluate_expression_batch(expr["b"], columns, n)) % 4
    if op == "gate":
        cond = np.asarray(columns[expr["var"]], dtype=np.int64) >= int(expr["threshold"])
        return np.where(cond, evaluate_expression_batch(expr["then"], columns, n),
                        evaluate_expression_batch(expr["else"], columns, n))
    raise ValueError(f"unknown expression op: {op}")


def expression_text(expr: Mapping[str, Any]) -> str:
    op = str(expr["op"])
    if op == "var": return str(expr["name"])
    if op == "const": return str(int(expr["value"]))
    if op == "addc": return f"({expression_text(expr['arg'])}+{int(expr['k'])})%4"
    if op == "mulc": return f"({expression_text(expr['arg'])}*{int(expr['k'])})%4"
    if op == "neg": return f"(-{expression_text(expr['arg'])})%4"
    if op == "add": return f"({expression_text(expr['a'])}+{expression_text(expr['b'])})%4"
    if op == "sub": return f"({expression_text(expr['a'])}-{expression_text(expr['b'])})%4"
    if op == "mul": return f"({expression_text(expr['a'])}*{expression_text(expr['b'])})%4"
    if op == "gate":
        return (f"(if {expr['var']}>={int(expr['threshold'])} then "
                f"{expression_text(expr['then'])} else {expression_text(expr['else'])})")
    return str(op)


def expression_size(expr: Mapping[str, Any]) -> int:
    op = str(expr["op"])
    if op in ("var", "const"): return 1
    if op in ("addc", "mulc", "neg"): return 1 + expression_size(expr["arg"])
    if op in ("add", "sub", "mul"):
        return 1 + expression_size(expr["a"]) + expression_size(expr["b"])
    if op == "gate":
        return 1 + expression_size(expr["then"]) + expression_size(expr["else"])
    return 1


def expression_variables(expr: Mapping[str, Any]) -> list[str]:
    out: set[str] = set()
    def walk(node):
        op = node["op"]
        if op == "var": out.add(str(node["name"]))
        elif op in ("addc", "mulc", "neg"): walk(node["arg"])
        elif op in ("add", "sub", "mul"): walk(node["a"]); walk(node["b"])
        elif op == "gate":
            out.add(str(node["var"])); walk(node["then"]); walk(node["else"])
    walk(expr)
    return sorted(out)


def validate_expression_schema(expr: Mapping[str, Any], allowed_vars: Sequence[str],
                               depth: int = 0) -> bool:
    if depth > MAX_COMPOSITION_DEPTH + 4:
        return False
    op = str(expr.get("op"))
    if op == "var":
        return str(expr.get("name")) in set(allowed_vars)
    if op == "const":
        return isinstance(expr.get("value"), (int, np.integer))
    if op in ("addc", "mulc", "neg"):
        return validate_expression_schema(expr["arg"], allowed_vars, depth + 1)
    if op in ("add", "sub", "mul"):
        return validate_expression_schema(expr["a"], allowed_vars, depth + 1) and \
               validate_expression_schema(expr["b"], allowed_vars, depth + 1)
    if op == "gate":
        return str(expr.get("var")) in set(allowed_vars) and \
            validate_expression_schema(expr["then"], allowed_vars, depth + 1) and \
            validate_expression_schema(expr["else"], allowed_vars, depth + 1)
    return False


def _random_expr(rng: np.random.Generator, variables: Sequence[str], depth: int = 2
                 ) -> dict[str, Any]:
    variables = list(variables)
    if depth <= 0 or rng.random() < 0.30:
        if variables and rng.random() < 0.72:
            return {"op": "var", "name": str(variables[int(rng.integers(0, len(variables)))])}
        return {"op": "const", "value": int(rng.integers(0, 4))}
    kind = int(rng.integers(0, 10))
    if kind < 2:
        op = str(rng.choice(["addc", "mulc", "neg"]))
        child = _random_expr(rng, variables, depth - 1)
        if op == "addc":
            return {"op": "addc", "arg": child, "k": int(rng.integers(1, 4))}
        if op == "mulc":
            return {"op": "mulc", "arg": child, "k": int(rng.integers(2, 4))}
        return {"op": "neg", "arg": child}
    if kind < 7:
        op = str(rng.choice(["add", "sub", "mul"]))
        return {"op": op, "a": _random_expr(rng, variables, depth - 1),
                "b": _random_expr(rng, variables, depth - 1)}
    if not variables:
        return {"op": "const", "value": int(rng.integers(0, 4))}
    return {"op": "gate", "var": str(variables[int(rng.integers(0, len(variables)))]),
            "threshold": int(rng.integers(1, 4)),
            "then": _random_expr(rng, variables, depth - 1),
            "else": _random_expr(rng, variables, depth - 1)}


def _all_subtrees(expr: dict[str, Any]):
    yield expr
    op = expr["op"]
    if op in ("addc", "mulc", "neg"):
        yield from _all_subtrees(expr["arg"])
    elif op in ("add", "sub", "mul"):
        yield from _all_subtrees(expr["a"]); yield from _all_subtrees(expr["b"])
    elif op == "gate":
        yield from _all_subtrees(expr["then"]); yield from _all_subtrees(expr["else"])


def _mutate(rng: np.random.Generator, expr: dict[str, Any], variables: Sequence[str]
            ) -> dict[str, Any]:
    if rng.random() < 0.25:
        return _random_expr(rng, variables, depth=2)
    new = copy.deepcopy(expr)
    if rng.random() < 0.55:
        subs = list(_all_subtrees(new))
        target = subs[int(rng.integers(0, len(subs)))]
        replacement = _random_expr(rng, variables, depth=1)
        # replace target contents in-place by mutating dict keys
        target.clear(); target.update(replacement)
        return new
    op = new["op"]
    if op == "addc": new["k"] = int(rng.integers(1, 4))
    elif op == "mulc": new["k"] = int(rng.integers(2, 4))
    elif op == "gate":
        if rng.random() < 0.5:
            new["threshold"] = int(rng.integers(1, 4))
        if variables and rng.random() < 0.5:
            new["var"] = str(variables[int(rng.integers(0, len(variables)))])
    elif op in ("add", "sub", "mul"):
        new["op"] = str(rng.choice(["add", "sub", "mul"]))
    return new


def _crossover(rng: np.random.Generator, a: dict[str, Any], b: dict[str, Any]
               ) -> dict[str, Any]:
    new = copy.deepcopy(a)
    subs_a = list(_all_subtrees(new))
    subs_b = list(_all_subtrees(copy.deepcopy(b)))
    target = subs_a[int(rng.integers(0, len(subs_a)))]
    donor = copy.deepcopy(subs_b[int(rng.integers(0, len(subs_b)))])
    target.clear(); target.update(donor)
    return new


def _evaluate_ast(expr: Mapping[str, Any], columns: Mapping[str, np.ndarray],
                  n: int) -> np.ndarray:
    return evaluate_expression_batch(expr, columns, n)


def _precompute_program_library(variables: Sequence[str], columns: Mapping[str, np.ndarray],
                                n: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Expressions up to two operation layers, deduplicated by observed behavior."""
    leaves = [{"op": "var", "name": v} for v in variables] + [
        {"op": "const", "value": k} for k in range(4)]
    exprs: list[dict[str, Any]] = list(leaves)
    unary_leaves = []
    for e in leaves:
        for k in (1, 2, 3):
            unary_leaves.append({"op": "addc", "arg": copy.deepcopy(e), "k": k})
        for k in (2, 3):
            unary_leaves.append({"op": "mulc", "arg": copy.deepcopy(e), "k": k})
        unary_leaves.append({"op": "neg", "arg": copy.deepcopy(e)})
    exprs.extend(unary_leaves)
    binary_leaf = []
    for a in leaves:
        for b in leaves:
            for op in ("add", "sub", "mul"):
                binary_leaf.append({"op": op, "a": copy.deepcopy(a),
                                    "b": copy.deepcopy(b)})
    exprs.extend(binary_leaf)
    level1_with_unary = unary_leaves + binary_leaf
    # Unary of one-operation expressions and binary of unary leaves add expressive
    # combinations while keeping the verified pool bounded.
    extra_unary = []
    for e in list(binary_leaf) + list(unary_leaves):
        for k in (1, 2, 3):
            extra_unary.append({"op": "addc", "arg": copy.deepcopy(e), "k": k})
        for k in (2, 3):
            extra_unary.append({"op": "mulc", "arg": copy.deepcopy(e), "k": k})
        extra_unary.append({"op": "neg", "arg": copy.deepcopy(e)})
    exprs.extend(extra_unary)
    for a in unary_leaves:
        for b in unary_leaves:
            for op in ("add", "sub", "mul"):
                exprs.append({"op": op, "a": copy.deepcopy(a), "b": copy.deepcopy(b)})
    # Deduplicate by observed behavior.
    seen: dict[bytes, tuple[dict[str, Any], np.ndarray]] = {}
    for expr in exprs:
        try:
            beh = evaluate_expression_batch(expr, columns, n).astype(np.int64)
        except Exception:
            continue
        key = beh.tobytes()
        size = expression_size(expr)
        if key not in seen or size < expression_size(seen[key][0]):
            seen[key] = (expr, beh)
    items = list(seen.values())
    items.sort(key=lambda item: expression_size(item[0]))
    if len(items) > 16000:
        items = items[:16000]
    return [item[0] for item in items], np.vstack([item[1] for item in items])


def _lookup_expr_for_behavior(exprs: Sequence[dict[str, Any]], matrix: np.ndarray,
                              mask: Sequence[int], target: np.ndarray
                              ) -> dict[str, Any] | None:
    y = target[np.asarray(mask, dtype=np.int64)]
    sub = matrix[:, np.asarray(mask, dtype=np.int64)]
    matches = np.where(np.all(sub == y[None, :], axis=1))[0]
    if len(matches) == 0:
        return None
    return copy.deepcopy(exprs[int(matches[0])])


def _synthesize_from_library(variables: Sequence[str], columns: Mapping[str, np.ndarray],
                             y: np.ndarray, *, max_recursion: int = 2
                             ) -> tuple[dict[str, Any] | None, int]:
    n = len(y)
    exprs, matrix = _precompute_program_library(variables, columns, n)
    lookup_cache: dict[tuple[int, ...], dict[bytes, int]] = {}

    def behavior_index(mask: tuple[int, ...]) -> dict[bytes, int]:
        cached = lookup_cache.get(mask)
        if cached is not None:
            return cached
        idx_mask = np.asarray(mask, dtype=np.int64)
        index: dict[bytes, int] = {}
        sub = matrix[:, idx_mask]
        for i in range(len(exprs)):
            key = sub[i].tobytes()
            if key not in index:
                index[key] = i
        lookup_cache[mask] = index
        return index

    def solve(mask_tuple: tuple[int, ...], depth: int) -> dict[str, Any] | None:
        if not mask_tuple:
            return None
        idx_mask = np.asarray(mask_tuple, dtype=np.int64)
        y_sub = y[idx_mask]
        direct = _lookup_expr_for_behavior(exprs, matrix, mask_tuple, y)
        if direct is not None:
            return direct
        index = behavior_index(mask_tuple)
        # Unary inverse from library behaviors.
        for op in ("addc", "mulc", "neg"):
            if op == "addc":
                for k in (1, 2, 3):
                    need = ((y_sub - k) % 4)
                    hit = index.get(need.astype(np.int64).tobytes())
                    if hit is not None:
                        return {"op": "addc", "arg": copy.deepcopy(exprs[hit]), "k": k}
            elif op == "mulc":
                # Multiplication by 3 is invertible mod 4; mulc(k=2) solutions are
                # covered by the explicit library rather than ambiguous inversion.
                need = ((3 * y_sub) % 4)
                hit = index.get(need.astype(np.int64).tobytes())
                if hit is not None:
                    return {"op": "mulc", "arg": copy.deepcopy(exprs[hit]), "k": 3}
            else:
                need = ((-y_sub) % 4)
                hit = index.get(need.astype(np.int64).tobytes())
                if hit is not None:
                    return {"op": "neg", "arg": copy.deepcopy(exprs[hit])}
        # Binary add/sub with both operands in the library, found via inverse behavior.
        sub_matrix = matrix[:, idx_mask]
        y_key_target = y_sub
        for i in range(len(exprs)):
            a_vec = sub_matrix[i]
            need_b = (y_key_target - a_vec) % 4
            hit = index.get(need_b.astype(np.int64).tobytes())
            if hit is not None:
                return {"op": "add", "a": copy.deepcopy(exprs[i]),
                        "b": copy.deepcopy(exprs[hit])}
            need_b_sub = (a_vec - y_key_target) % 4
            hit = index.get(need_b_sub.astype(np.int64).tobytes())
            if hit is not None:
                return {"op": "sub", "a": copy.deepcopy(exprs[i]),
                        "b": copy.deepcopy(exprs[hit])}
            need_a_sub = (y_key_target + a_vec) % 4
            hit = index.get(need_a_sub.astype(np.int64).tobytes())
            if hit is not None:
                return {"op": "sub", "a": copy.deepcopy(exprs[hit]),
                        "b": copy.deepcopy(exprs[i])}
        # Conditional composition: solve each branch on its own row subset.
        if depth < max_recursion:
            for var in variables:
                col = columns[var][idx_mask]
                for threshold in (1, 2, 3):
                    true_positions = np.where(col >= threshold)[0]
                    false_positions = np.where(col < threshold)[0]
                    if len(true_positions) == 0 or len(false_positions) == 0:
                        continue
                    mask_true = tuple(int(mask_tuple[int(i)]) for i in true_positions)
                    mask_false = tuple(int(mask_tuple[int(i)]) for i in false_positions)
                    then_expr = solve(mask_true, depth + 1)
                    if then_expr is None:
                        continue
                    else_expr = solve(mask_false, depth + 1)
                    if else_expr is None:
                        continue
                    return {"op": "gate", "var": var, "threshold": threshold,
                            "then": then_expr, "else": else_expr}
        return None

    full_mask = tuple(range(n))
    result = solve(full_mask, 0)
    return result, len(exprs)


@dataclass
class SynthesisResult:
    expression: dict[str, Any] | None
    output: str
    input_vars: list[str]
    fitness: float
    exact_on_training: bool
    evaluations: int
    wall_seconds: float
    history: list[dict[str, Any]] = field(default_factory=list)
    success: bool = False
    method: str = "compositional_program_search"


def synthesize_compositional_expression(
    variable_names: Sequence[str], rows: Sequence[Mapping[str, Any]], target: str,
    *, budget: int = 25000, population: int = 260, generations: int = 60,
    seed: int = 42, max_depth: int = 3, time_budget_seconds: float = 30.0,
    require_all: bool = True,
) -> SynthesisResult:
    """Search typed expression ASTs consistent with external observations."""
    started = time.perf_counter()
    names = [str(v) for v in variable_names]
    input_vars = [v for v in names if v != str(target)]
    n = len(rows)
    if n == 0:
        return SynthesisResult(None, str(target), input_vars, 0.0, False, 0,
                               time.perf_counter() - started)
    columns = {name: np.asarray([int(row.get(name, 0)) for row in rows], dtype=np.int64)
               for name in input_vars}
    y = np.asarray([int(row.get(str(target), 0)) for row in rows], dtype=np.int64)
    # Deterministic library-first synthesis: exact matches from bounded typed
    # expression libraries; genetic search is retained as a fallback for deeper trees.
    library_expr, library_size = _synthesize_from_library(input_vars, columns, y)
    if library_expr is not None:
        try:
            pred = evaluate_expression_batch(library_expr, columns, n)
            matches = int(np.sum(pred == y))
        except Exception:
            matches = -1
        if matches >= (n if require_all else max(1, int(math.ceil(0.98 * n)))) and \
                validate_expression_schema(library_expr, input_vars):
            return SynthesisResult(copy.deepcopy(library_expr), str(target), input_vars,
                                   matches / max(1, n), True, library_size,
                                   time.perf_counter() - started,
                                   [{"method": "expression_library",
                                     "library_size": library_size,
                                     "matches": matches}], True,
                                   "typed_library_composition")
    rng = np.random.default_rng([int(seed), 5511])

    def fit(expr):
        try:
            pred = evaluate_expression_batch(expr, columns, n)
            matches = int(np.sum(pred == y))
            return matches, expression_size(expr)
        except Exception:
            return -1, 999

    population_list = [_random_expr(rng, input_vars, depth=max_depth)
                       for _ in range(int(population))]
    evaluations = 0
    best_expr = None; best_matches = -1; best_size = 999
    history = []
    exact_threshold = n if require_all else max(1, int(math.ceil(0.98 * n)))
    for gen in range(int(generations)):
        scored = []
        for expr in population_list:
            m, sz = fit(expr); evaluations += 1
            scored.append((m, -sz, expr))
            if m > best_matches or (m == best_matches and sz < best_size):
                best_matches = m; best_size = sz; best_expr = copy.deepcopy(expr)
            if m >= exact_threshold and validate_expression_schema(expr, input_vars):
                history.append({"generation": gen, "best_matches": m,
                                "best_size": sz, "evaluations": evaluations})
                return SynthesisResult(copy.deepcopy(expr), str(target), input_vars,
                                       m / max(1, n), True, evaluations,
                                       time.perf_counter() - started, history,
                                       True, "compositional_program_search")
            if evaluations >= int(budget) or time.perf_counter() - started > time_budget_seconds:
                break
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        history.append({"generation": gen, "best_matches": best_matches,
                        "best_size": best_size, "evaluations": evaluations})
        if evaluations >= int(budget) or time.perf_counter() - started > time_budget_seconds:
            break
        elite = [item[2] for item in scored[:max(8, population // 6)]]
        new_pop = [copy.deepcopy(e) for e in elite[:max(4, population // 10)]]
        while len(new_pop) < int(population):
            r = rng.random()
            if r < 0.25 and len(elite) > 1:
                parent = elite[int(rng.integers(0, len(elite)))]
                new_pop.append(_mutate(rng, parent, input_vars))
            elif r < 0.50:
                a = elite[int(rng.integers(0, len(elite)))]
                b = elite[int(rng.integers(0, len(elite)))]
                new_pop.append(_crossover(rng, a, b) if rng.random() < 0.7
                               else _mutate(rng, b, input_vars))
            else:
                new_pop.append(_random_expr(rng, input_vars, depth=int(rng.integers(1, max_depth + 1))))
        population_list = new_pop
        if evaluations >= int(budget) or time.perf_counter() - started > time_budget_seconds:
            break
    success = best_expr is not None and best_matches >= exact_threshold and \
        validate_expression_schema(best_expr, input_vars)
    return SynthesisResult(best_expr if success else None, str(target), input_vars,
                           best_matches / max(1, n), success, evaluations,
                           time.perf_counter() - started, history, success,
                           "compositional_program_search")


# ---------------------------------------------------------------------------
# Typed expression DAG helpers for reusable subexpressions / abstraction
# ---------------------------------------------------------------------------

def expression_fingerprint(expr: Mapping[str, Any]) -> str:
    return hashlib.sha256(str(_canonical(expr)).encode("utf-8")).hexdigest()[:16]


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def subexpressions(expr: Mapping[str, Any], min_size: int = 3) -> list[dict[str, Any]]:
    out = {}
    for node in _all_subtrees(copy.deepcopy(dict(expr))):
        if expression_size(node) >= min_size:
            out[expression_fingerprint(node)] = copy.deepcopy(node)
    return list(out.values())
