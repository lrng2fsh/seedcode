"""Programmatically generated arithmetic expression suites (M1/M2).

Expressions are immutable trees of variables and primitive operations.  Every
test suite is generated deterministically from a fixed suite seed and hashed.
Composition training for dense baselines uses only ``COMPOSITION_TRAIN_TEMPLATES``
and fresh operands; MeshConcept micro-models are trained on primitives only.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence, Union

import numpy as np

from seedcode.meshconcept.datasets.arithmetic import OP_SPECS, op_spec
from seedcode.meshconcept.mesh import ExecutionGraph, GraphNode

MIN_ABS_DENOMINATOR = 0.5


@dataclass(frozen=True)
class Variable:
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("variable name must be a non-empty string")


@dataclass(frozen=True)
class Call:
    op: str
    args: tuple["Expr", ...]

    def __post_init__(self) -> None:
        if self.op not in OP_SPECS:
            raise ValueError(f"unknown operation in expression: {self.op!r}")
        spec = op_spec(self.op)
        args = tuple(self.args)
        if len(args) != spec.arity:
            raise ValueError(
                f"operation {self.op!r} expects {spec.arity} argument(s), got {len(args)}")
        for arg in args:
            if not isinstance(arg, (Variable, Call)):
                raise TypeError("expression arguments must be Variable or Call nodes")
        object.__setattr__(self, "args", args)


Expr = Union[Variable, Call]


def var(name: str) -> Variable:
    return Variable(name)


def call(op: str, *args: Expr) -> Call:
    return Call(op, tuple(args))


def expression_variables(expr: Expr) -> tuple[str, ...]:
    found: list[str] = []

    def walk(node: Expr) -> None:
        if isinstance(node, Variable):
            if node.name not in found:
                found.append(node.name)
            return
        for arg in node.args:
            walk(arg)

    walk(expr)
    return tuple(found)


def expression_depth(expr: Expr) -> int:
    """Maximum number of model nodes on any path from an input to the root."""
    if isinstance(expr, Variable):
        return 0
    return 1 + max(expression_depth(arg) for arg in expr.args)


def expression_node_count(expr: Expr) -> int:
    if isinstance(expr, Variable):
        return 0
    return 1 + sum(expression_node_count(arg) for arg in expr.args)


def expression_ops(expr: Expr) -> tuple[str, ...]:
    ops: list[str] = []

    def walk(node: Expr) -> None:
        if isinstance(node, Variable):
            return
        walk(node.args[0])
        if len(node.args) > 1:
            walk(node.args[1])
        ops.append(node.op)

    walk(expr)
    return tuple(ops)


def expression_to_string(expr: Expr) -> str:
    if isinstance(expr, Variable):
        return expr.name
    spec = op_spec(expr.op)
    if spec.arity == 1:
        return f"{expr.op}({expression_to_string(expr.args[0])})"
    return f"{expr.op}({expression_to_string(expr.args[0])},{expression_to_string(expr.args[1])})"


_TOKEN_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[(),])")


def parse_expression(text: str) -> Expr:
    """Parse functional notation such as ``mul(add(a,b),sub(c,d))``."""
    tokens: list[str] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if not match:
            if text[position:].strip() == "":
                break
            raise ValueError(f"unexpected character at {position} in expression {text!r}")
        tokens.append(match.group(1))
        position = match.end()
    index = 0

    def parse_node() -> Expr:
        nonlocal index
        if index >= len(tokens):
            raise ValueError("unexpected end of expression")
        name = tokens[index]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"expected identifier, got {name!r}")
        index += 1
        if index < len(tokens) and tokens[index] == "(":
            if name not in OP_SPECS:
                raise ValueError(f"unknown operation {name!r}")
            index += 1
            args: list[Expr] = []
            if index < len(tokens) and tokens[index] == ")":
                raise ValueError(f"operation {name!r} requires arguments")
            while True:
                args.append(parse_node())
                if index >= len(tokens):
                    raise ValueError("unterminated argument list")
                if tokens[index] == ",":
                    index += 1
                    continue
                if tokens[index] == ")":
                    index += 1
                    break
                raise ValueError(f"expected ',' or ')', got {tokens[index]!r}")
            return Call(name, tuple(args))
        return Variable(name)

    parsed = parse_node()
    if index != len(tokens):
        raise ValueError(f"trailing tokens in expression: {tokens[index:]}")
    return parsed


def evaluate_expression(expr: Expr, env: Mapping[str, np.ndarray], *,
                        min_abs_denominator: float = MIN_ABS_DENOMINATOR
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized symbolic evaluation.

    Returns ``(values, valid_mask)`` where mask is False where an input was
    missing/non-finite or a division denominator had magnitude below the guard.
    """
    def evaluate(node: Expr) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(node, Variable):
            if node.name not in env:
                raise KeyError(f"missing variable {node.name!r} in environment")
            array = np.asarray(env[node.name], dtype=np.float64)
            if array.ndim == 0:
                array = array.reshape(1)
            mask = np.isfinite(array)
            return array, mask
        args = [evaluate(arg) for arg in node.args]
        if len(args) == 1:
            values, mask = args[0]
            out = np.asarray(op_spec(node.op).fn(values, np.zeros_like(values)), dtype=np.float64)
            return out, mask & np.isfinite(out)
        (left, left_mask), (right, right_mask) = args
        mask = left_mask & right_mask
        if node.op == "div":
            safe = np.abs(right) >= min_abs_denominator
            out = np.full(np.broadcast(left, right).shape, np.nan, dtype=np.float64)
            np.divide(left, right, out=out, where=safe & np.isfinite(right))
            return out, mask & safe & np.isfinite(out)
        out = np.asarray(op_spec(node.op).fn(left, right), dtype=np.float64)
        if out.shape != np.broadcast(left, right).shape:
            out = np.broadcast_to(out, np.broadcast(left, right).shape).astype(np.float64)
        return out, mask & np.isfinite(out)

    return evaluate(expr)


def symbolic_value(expr: Expr, assignment: Mapping[str, float], *,
                   min_abs_denominator: float = MIN_ABS_DENOMINATOR) -> float:
    env = {name: np.asarray([value], dtype=np.float64) for name, value in assignment.items()}
    values, valid = evaluate_expression(expr, env, min_abs_denominator=min_abs_denominator)
    if not bool(valid[0]):
        raise ValueError(f"expression {expression_to_string(expr)} is invalid for {assignment}")
    return float(values[0])


def compile_expression_to_graph(
    expr: Expr,
    *,
    model_ids: Mapping[str, str],
    graph_id: str,
    input_names: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ExecutionGraph:
    """Compile an expression tree into an ExecutionGraph using oracle model ids."""
    names = tuple(input_names) if input_names is not None else expression_variables(expr)
    for name in names:
        if name not in expression_variables(expr):
            raise ValueError(f"input {name!r} is not used by expression")
    for op in expression_ops(expr):
        if op not in model_ids:
            raise KeyError(f"no model id supplied for operation {op!r}")
    nodes: list[GraphNode] = []

    def build(node: Expr) -> str:
        if isinstance(node, Variable):
            if node.name not in names:
                raise ValueError(f"variable {node.name!r} missing from input_names")
            return node.name
        refs = tuple(build(arg) for arg in node.args)
        node_id = f"n{len(nodes)}_{node.op}"
        nodes.append(GraphNode(node_id=node_id, model_id=model_ids[node.op],
                               inputs=refs, capability=node.op))
        return node_id

    output_ref = build(expr)
    result_metadata = {"expression": expression_to_string(expr)}
    if metadata:
        result_metadata.update(dict(metadata))
    return ExecutionGraph(
        graph_id=graph_id,
        input_names=names,
        nodes=tuple(nodes),
        outputs={"result": output_ref},
        metadata=result_metadata,
    )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

a, b, c, d = var("a"), var("b"), var("c"), var("d")

T1 = call("mul", call("add", a, b), call("sub", c, d))                       # (a+b)*(c-d)
T2 = call("min", call("add", a, b), call("mul", c, d))                       # min(a+b, c*d)
T3 = call("sub", call("abs", a), call("neg", b))                             # |a| - (-b)
T4 = call("add", call("div", a, b), call("max", c, d))                       # a/b + max(c,d)

COMPOSITION_TRAIN_TEMPLATES: tuple[tuple[str, Expr], ...] = (
    ("T1_mul_add_sub", T1),
    ("T2_min_add_mul", T2),
    ("T3_sub_abs_neg", T3),
    ("T4_add_div_max", T4),
)

U1 = call("gt", call("add", a, b), call("sub", c, d))
U2 = call("mul", call("min", a, b), call("max", c, d))
U3 = call("lt", call("abs", a), call("neg", b))
U4 = call("sub", call("div", a, b), call("abs", c))
U5 = call("max", call("add", a, b), call("neg", c))
U6 = call("min", call("mul", a, b), call("sub", c, d))
UNSEEN_COMBINATION_TEMPLATES: tuple[tuple[str, Expr], ...] = (
    ("U1_gt_add_sub", U1),
    ("U2_mul_min_max", U2),
    ("U3_lt_abs_neg", U3),
    ("U4_sub_div_abs", U4),
    ("U5_max_add_neg", U5),
    ("U6_min_mul_sub", U6),
)

S1 = call("add", call("mul", call("sub", a, b), c), d)
S2 = call("abs", call("sub", call("mul", a, b), c))
S3 = call("neg", call("add", call("mul", a, b), call("sub", c, d)))
S4 = call("lt", call("mul", call("add", a, b), c), d)
UNSEEN_STRUCTURE_TEMPLATES: tuple[tuple[str, Expr], ...] = (
    ("S1_chain_depth3", S1),
    ("S2_chain_depth3", S2),
    ("S3_unary_over_merge", S3),
    ("S4_chain_depth3", S4),
)

_D2 = (
    ("D2a_add_mul", call("add", call("mul", a, b), c)),
    ("D2b_sub_add", call("sub", call("add", a, b), c)),
    ("D2c_abs_sub", call("abs", call("sub", a, b))),
    ("D2d_max_mul", call("max", call("mul", a, b), c)),
)
_D3 = (
    ("D3a_chain", S1),
    ("D3b_abs_chain", S2),
    ("D3c_lt_chain", S4),
    ("D3d_div_abs_chain", call("div", call("abs", call("sub", a, b)), c)),
)
_D4 = (
    ("D4a_chain", call("sub", call("add", call("mul", call("sub", a, b), c), d), a)),
    ("D4b_abs_chain", call("abs", call("add", call("mul", call("sub", a, b), c), d))),
    ("D4c_neg_chain", call("neg", call("mul", call("add", call("sub", a, b), c), d))),
    ("D4d_lt_chain", call("lt", call("add", call("mul", call("sub", a, b), c), d), a)),
)
DEPTH_TEMPLATES: dict[int, tuple[tuple[str, Expr], ...]] = {2: _D2, 3: _D3, 4: _D4}

EXTRAPOLATION_TEMPLATES: tuple[tuple[str, Expr], ...] = (
    ("E1_observed_combo", T1),
    ("E2_observed_combo", T2),
    ("E3_unseen_combo", U2),
    ("E4_unseen_structure", S1),
)

R1 = call("mul", call("add", a, b), call("max", c, d))
R2 = call("add", call("abs", call("sub", a, b)), call("min", c, d))
R3 = call("gt", call("neg", a), call("min", b, c))
R4 = call("div", call("mul", a, b), call("max", c, call("abs", d)))
RETENTION_TEMPLATES: tuple[tuple[str, Expr], ...] = (
    ("R1_mul_add_max", R1),
    ("R2_add_abs_sub_min", R2),
    ("R3_gt_neg_min", R3),
    ("R4_div_mul_max_abs", R4),
)

M1_SUITES: dict[str, Expr] = {
    "m1_add_mul": call("mul", call("add", a, b), c),
    "m1_sub_abs": call("abs", call("sub", a, b)),
    "m1_mul_gt": call("gt", call("mul", a, b), c),
    "m1_full_diamond": T1,
}


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------

def _stable_seed(suite_seed: int, name: str) -> list[int]:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return [int(suite_seed), int.from_bytes(digest[:4], "big"), int.from_bytes(digest[4:8], "big")]


def _arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(f"{contiguous.dtype}|{contiguous.shape}|".encode("utf-8"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


@dataclass
class ExpressionCase:
    expression: Expr
    input_names: tuple[str, ...]
    values: dict[str, np.ndarray]   # float32 arrays of length n
    targets: np.ndarray             # float64 exact symbolic targets
    depth: int
    node_count: int
    ops: tuple[str, ...]

    @property
    def count(self) -> int:
        return int(self.targets.shape[0])

    @property
    def unique_models(self) -> int:
        return len(set(self.ops))

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps({
                "expression": expression_to_string(self.expression),
                "input_names": list(self.input_names),
                "depth": self.depth,
                "node_count": self.node_count,
                "ops": list(self.ops),
                "values_sha256": _arrays_sha256(*(self.values[name] for name in self.input_names)),
                "targets_sha256": _arrays_sha256(self.targets),
            }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass
class ExpressionSuite:
    name: str
    category: str
    description: str
    cases: list[ExpressionCase]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return sum(case.count for case in self.cases)

    @property
    def depths(self) -> list[int]:
        return sorted({case.depth for case in self.cases})

    @property
    def unique_model_counts(self) -> list[int]:
        return sorted({case.unique_models for case in self.cases})

    @property
    def activated_model_range(self) -> list[int]:
        return [min(case.unique_models for case in self.cases),
                max(case.unique_models for case in self.cases)]

    def fingerprint(self) -> str:
        payload = {
            "name": self.name,
            "category": self.category,
            "cases": [case.fingerprint() for case in self.cases],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()

    def to_manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "count": self.count,
            "depths": self.depths,
            "activated_model_range": self.activated_model_range,
            "templates": [
                {
                    "expression": expression_to_string(case.expression),
                    "count": case.count,
                    "depth": case.depth,
                    "node_count": case.node_count,
                    "unique_models": case.unique_models,
                    "ops": sorted(set(case.ops)),
                }
                for case in self.cases
            ],
            "fingerprint": self.fingerprint(),
            **dict(self.metadata),
        }


def _sample_values_for_expression(
    expr: Expr,
    *,
    n: int,
    rng: np.random.Generator,
    low: int,
    high: int,
    min_abs_denominator: float,
    train_low: int,
    train_high: int,
    require_outside_train: bool,
) -> dict[str, np.ndarray]:
    names = expression_variables(expr)
    collected: list[np.ndarray] = []
    count = 0
    attempts = 0
    while count < n:
        attempts += 1
        if attempts > 20000:
            raise RuntimeError(
                f"could not sample {n} valid assignments for {expression_to_string(expr)}")
        batch = max(32, (n - count) * 2)
        raw = rng.integers(low, high + 1, size=(batch, len(names)), dtype=np.int64)
        env = {name: raw[:, i].astype(np.float64) for i, name in enumerate(names)}
        values, valid = evaluate_expression(expr, env,
                                            min_abs_denominator=min_abs_denominator)
        if require_outside_train:
            outside = np.zeros(batch, dtype=bool)
            for name in names:
                outside |= (env[name] < train_low) | (env[name] > train_high)
            valid = valid & outside
        accepted = raw[valid]
        if len(accepted):
            collected.append(accepted)
            count += len(accepted)
    all_rows = np.concatenate(collected, axis=0)[:n]
    return {name: all_rows[:, i].astype(np.float32) for i, name in enumerate(names)}


def sample_expression_assignment(
    expr: Expr,
    *,
    n: int,
    rng: np.random.Generator,
    low: int,
    high: int,
    min_abs_denominator: float = MIN_ABS_DENOMINATOR,
    train_low: int = -10,
    train_high: int = 10,
) -> dict[str, np.ndarray]:
    """Sample ``n`` valid operand assignments for an expression template."""
    return _sample_values_for_expression(
        expr, n=n, rng=rng, low=low, high=high,
        min_abs_denominator=min_abs_denominator,
        train_low=train_low, train_high=train_high, require_outside_train=False)


def _build_cases(
    templates: Sequence[tuple[str, Expr]],
    *,
    count: int,
    rng: np.random.Generator,
    low: int,
    high: int,
    min_abs_denominator: float,
    train_low: int,
    train_high: int,
    require_outside_train: bool = False,
) -> list[ExpressionCase]:
    if count % len(templates) != 0:
        raise ValueError(f"suite count {count} must be divisible by {len(templates)} templates")
    per_template = count // len(templates)
    cases: list[ExpressionCase] = []
    for _name, expr in templates:
        values = _sample_values_for_expression(
            expr, n=per_template, rng=rng, low=low, high=high,
            min_abs_denominator=min_abs_denominator, train_low=train_low,
            train_high=train_high, require_outside_train=require_outside_train)
        names = expression_variables(expr)
        env = {name: values[name].astype(np.float64) for name in names}
        targets, valid = evaluate_expression(expr, env,
                                             min_abs_denominator=min_abs_denominator)
        if not bool(valid.all()):
            raise RuntimeError("generated an invalid expression assignment")
        if not bool(np.isfinite(targets).all()):
            raise RuntimeError("generated a non-finite expression target")
        cases.append(ExpressionCase(
            expression=expr,
            input_names=names,
            values=values,
            targets=targets,
            depth=expression_depth(expr),
            node_count=expression_node_count(expr),
            ops=expression_ops(expr),
        ))
    return cases


def generate_standard_suites(
    *,
    suite_seed: int = 20261232,
    comp_suite_count: int = 300,
    depth_suite_count: int = 300,
    retention_suite_count: int = 300,
    m1_suite_count: int = 200,
    m1_diamond_count: int = 300,
    train_min: int = -10,
    train_max: int = 10,
    extrapolation_min: int = -20,
    extrapolation_max: int = 20,
    min_abs_denominator: float = MIN_ABS_DENOMINATOR,
) -> dict[str, ExpressionSuite]:
    """Generate all frozen evaluation suites for M1/M2/retention."""
    common = dict(min_abs_denominator=min_abs_denominator,
                  train_low=train_min, train_high=train_max)
    suites: dict[str, ExpressionSuite] = {}

    def add(name: str, category: str, description: str, templates, count: int,
            *, low: int = train_min, high: int = train_max,
            require_outside: bool = False) -> None:
        rng = np.random.default_rng(_stable_seed(suite_seed, name))
        cases = _build_cases(templates, count=count, rng=rng, low=low, high=high,
                             require_outside_train=require_outside, **common)
        range_label = "extrapolation" if require_outside else "in_domain"
        suites[name] = ExpressionSuite(
            name=name, category=category, description=description, cases=cases,
            metadata={
                "range": range_label,
                "range_bounds": [low, high],
                "train_range": [train_min, train_max],
                "min_abs_denominator": min_abs_denominator,
                "suite_seed": suite_seed,
            },
        )

    add("comp_observed_combos", "observed_combos",
        "Depth-2 merge expressions using the four op combinations and structures "
        "used for dense-baseline composition training, with fresh held-out operands. "
        "MeshConcept primitives never receive composition training.",
        COMPOSITION_TRAIN_TEMPLATES, comp_suite_count)
    add("comp_unseen_combos", "unseen_combos",
        "Depth-2 merge expressions using op combinations absent from composition training.",
        UNSEEN_COMBINATION_TEMPLATES, comp_suite_count)
    add("comp_unseen_structures", "unseen_structures",
        "Depth-3 chain/unary-over-merge expression structures absent from composition training.",
        UNSEEN_STRUCTURE_TEMPLATES, comp_suite_count)
    add("comp_extrapolation", "extrapolation",
        "Compositions evaluated with leaf operands in a wider numerical range; at "
        "least one leaf operand lies outside the training range.",
        EXTRAPOLATION_TEMPLATES, comp_suite_count,
        low=extrapolation_min, high=extrapolation_max, require_outside=True)
    for depth in (2, 3, 4):
        add(f"depth_{depth}", "depth",
            f"Composition suite at expression depth {depth} with in-domain operands.",
            DEPTH_TEMPLATES[depth], depth_suite_count)
    add("retention_combined", "retention",
        "Expressions that each require at least one original (old) and at least one "
        "newly introduced (new) capability.",
        RETENTION_TEMPLATES, retention_suite_count)

    rng = np.random.default_rng(_stable_seed(suite_seed, "m1_add_mul"))
    suites["m1_add_mul"] = ExpressionSuite(
        name="m1_add_mul", category="m1",
        description="M1 communication graph: Addition -> Multiplication.",
        cases=_build_cases([("m1_add_mul", M1_SUITES["m1_add_mul"])],
                           count=m1_suite_count, rng=rng, low=train_min, high=train_max,
                           **common),
        metadata={"range": "in_domain", "range_bounds": [train_min, train_max],
                  "train_range": [train_min, train_max],
                  "min_abs_denominator": min_abs_denominator, "suite_seed": suite_seed,
                  "graph": "mul(add(a,b),c)"},
    )
    rng = np.random.default_rng(_stable_seed(suite_seed, "m1_sub_abs"))
    suites["m1_sub_abs"] = ExpressionSuite(
        name="m1_sub_abs", category="m1",
        description="M1 communication graph: Subtract -> Absolute.",
        cases=_build_cases([("m1_sub_abs", M1_SUITES["m1_sub_abs"])],
                           count=m1_suite_count, rng=rng, low=train_min, high=train_max,
                           **common),
        metadata={"range": "in_domain", "range_bounds": [train_min, train_max],
                  "train_range": [train_min, train_max],
                  "min_abs_denominator": min_abs_denominator, "suite_seed": suite_seed,
                  "graph": "abs(sub(a,b))"},
    )
    rng = np.random.default_rng(_stable_seed(suite_seed, "m1_mul_gt"))
    suites["m1_mul_gt"] = ExpressionSuite(
        name="m1_mul_gt", category="m1",
        description="M1 communication graph: Multiply -> Greater-than compare.",
        cases=_build_cases([("m1_mul_gt", M1_SUITES["m1_mul_gt"])],
                           count=m1_suite_count, rng=rng, low=train_min, high=train_max,
                           **common),
        metadata={"range": "in_domain", "range_bounds": [train_min, train_max],
                  "train_range": [train_min, train_max],
                  "min_abs_denominator": min_abs_denominator, "suite_seed": suite_seed,
                  "graph": "gt(mul(a,b),c)"},
    )
    rng = np.random.default_rng(_stable_seed(suite_seed, "m1_full_diamond"))
    suites["m1_full_diamond"] = ExpressionSuite(
        name="m1_full_diamond", category="m1",
        description="M1 full diamond: (Add(a,b), Sub(c,d)) -> Multiply.",
        cases=_build_cases([("m1_full_diamond", M1_SUITES["m1_full_diamond"])],
                           count=m1_diamond_count, rng=rng, low=train_min, high=train_max,
                           **common),
        metadata={"range": "in_domain", "range_bounds": [train_min, train_max],
                  "train_range": [train_min, train_max],
                  "min_abs_denominator": min_abs_denominator, "suite_seed": suite_seed,
                  "graph": "mul(add(a,b),sub(c,d))"},
    )
    return suites


def suite_fingerprints(suites: Mapping[str, ExpressionSuite]) -> dict[str, str]:
    return {name: suite.fingerprint() for name, suite in suites.items()}


def suites_manifest(suites: Mapping[str, ExpressionSuite]) -> dict[str, Any]:
    return {name: suite.to_manifest() for name, suite in suites.items()}
