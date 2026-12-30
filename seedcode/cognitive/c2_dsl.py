"""Minimal typed bounded DSL and enumerative program synthesis for C2.

The DSL exposes generic primitives only (indexing, arithmetic, comparison,
conditionals and bounded window iteration). Task solvers live in the separate
evaluator module and are never imported here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

Expr = tuple


@dataclass
class SynthesisResult:
    program: Expr | None
    candidates_evaluated: int
    unique_expressions: int
    max_size: int
    ambiguous: bool
    status: str
    wall_seconds: float


def evaluate_expr(expr: Expr, sequence: Sequence[int]) -> int | None:
    """Evaluate a typed integer expression; None means the precondition failed."""
    op = expr[0]
    if op == "last":
        return sequence[-1] if len(sequence) >= 1 else None
    if op == "prev":
        return sequence[-2] if len(sequence) >= 2 else None
    if op == "third":
        return sequence[-3] if len(sequence) >= 3 else None
    if op == "const":
        return int(expr[1])
    if op == "window_sum":
        k = int(expr[1])
        if k < 1 or len(sequence) < k:
            return None
        total = 0
        for index in range(len(sequence) - k, len(sequence)):
            total += sequence[index]
        return total
    if op == "call":
        definition = expr[2]
        return evaluate_expr(definition, sequence)
    if op in ("add", "sub", "mul"):
        left = evaluate_expr(expr[1], sequence)
        right = evaluate_expr(expr[2], sequence)
        if left is None or right is None:
            return None
        if op == "add":
            return left + right
        if op == "sub":
            return left - right
        return left * right
    if op == "lt":
        left = evaluate_expr(expr[1], sequence)
        right = evaluate_expr(expr[2], sequence)
        if left is None or right is None:
            return None
        return int(left < right)
    if op == "if":
        condition = evaluate_expr(expr[1], sequence)
        then_value = evaluate_expr(expr[2], sequence)
        else_value = evaluate_expr(expr[3], sequence)
        if condition is None or then_value is None or else_value is None:
            return None
        return then_value if condition else else_value
    raise ValueError(f"Unknown DSL opcode: {op}")


def expr_size(expr: Expr) -> int:
    op = expr[0]
    if op in ("last", "prev", "third", "const", "window_sum"):
        return 1
    if op == "call":
        return 1  # library reuse is charged as a primitive leaf, not re-expanded
    if op in ("add", "sub", "mul", "lt"):
        return 1 + expr_size(expr[1]) + expr_size(expr[2])
    if op == "if":
        return 1 + expr_size(expr[1]) + expr_size(expr[2]) + expr_size(expr[3])
    raise ValueError(f"Unknown DSL opcode: {op}")


def expr_to_json(expr: Expr) -> Any:
    op = expr[0]
    if op in ("last", "prev", "third"):
        return {"op": op}
    if op == "const":
        return {"op": "const", "value": int(expr[1])}
    if op == "window_sum":
        return {"op": "window_sum", "k": int(expr[1])}
    if op == "call":
        return {"op": "call", "name": expr[1], "definition": expr_to_json(expr[2])}
    if op in ("add", "sub", "mul", "lt"):
        return {"op": op, "left": expr_to_json(expr[1]),
                "right": expr_to_json(expr[2])}
    if op == "if":
        return {"op": "if", "condition": expr_to_json(expr[1]),
                "then": expr_to_json(expr[2]), "else": expr_to_json(expr[3])}
    raise ValueError(f"Unknown DSL opcode: {op}")


def expr_from_json(value: Any) -> Expr:
    op = value["op"]
    if op in ("last", "prev", "third"):
        return (op,)
    if op == "const":
        return ("const", int(value["value"]))
    if op == "window_sum":
        return ("window_sum", int(value["k"]))
    if op == "call":
        return ("call", value["name"], expr_from_json(value["definition"]))
    if op in ("add", "sub", "mul", "lt"):
        return (op, expr_from_json(value["left"]), expr_from_json(value["right"]))
    if op == "if":
        return ("if", expr_from_json(value["condition"]),
                expr_from_json(value["then"]), expr_from_json(value["else"]))
    raise ValueError(f"Unknown DSL opcode: {op}")


def _base_expressions(library: dict[str, Expr] | None, include_constants: bool = True) -> list[Expr]:
    bases: list[Expr] = [("last",), ("prev",), ("third",),
                         ("window_sum", 2), ("window_sum", 3)]
    if include_constants:
        bases += [("const", 0), ("const", 1), ("const", 2)]
    if library:
        for name, definition in sorted(library.items()):
            bases.append(("call", name, definition))
    return bases


def _signature(expr: Expr, sequences: Sequence[Sequence[int]]) -> tuple:
    return tuple(evaluate_expr(expr, sequence) for sequence in sequences)


def synthesize_program(examples: list[tuple[list[int], int]], *,
                       library: dict[str, Expr] | None = None,
                       max_size: int = 9,
                       max_candidates: int = 100_000,
                       probe_sequences: list[list[int]] | None = None) -> SynthesisResult:
    """Enumerate typed generic DSL expressions and select a verified program."""
    import time
    start = time.perf_counter()
    if not examples:
        raise ValueError("Synthesis requires examples")
    inputs = [list(sequence) for sequence, _ in examples]
    targets = tuple(int(target) for _, target in examples)
    probes = probe_sequences or inputs
    # Bottom-up dynamic programming by odd node sizes (binary nodes add 2 nodes).
    by_size: dict[int, list[Expr]] = {}
    seen_signatures: dict[tuple, Expr] = {}
    candidates_evaluated = 0
    unique_expressions = 0
    exact_by_size: dict[int, list[Expr]] = {}

    def consider(expr: Expr, size: int):
        nonlocal candidates_evaluated, unique_expressions
        if candidates_evaluated >= max_candidates:
            return False
        candidates_evaluated += 1
        signature = _signature(expr, inputs)
        if any(value is None for value in signature):
            return True
        if signature in seen_signatures:
            return True
        seen_signatures[signature] = expr
        unique_expressions += 1
        by_size.setdefault(size, []).append(expr)
        if signature == targets:
            exact_by_size.setdefault(size, []).append(expr)
        return True

    for base in _base_expressions(library):
        if not consider(base, 1):
            break
    sizes = [s for s in range(3, max_size + 1, 2)]
    for size in sizes:
        if exact_by_size:
            break
        if candidates_evaluated >= max_candidates:
            break
        left_sizes = [s for s in range(1, size - 1, 2)]
        produced: list[Expr] = []
        for left_size in left_sizes:
            right_size = size - 1 - left_size
            if right_size < 1 or right_size % 2 == 0:
                continue
            lefts = list(by_size.get(left_size, []))
            rights = list(by_size.get(right_size, []))
            for left in lefts:
                for right in rights:
                    for op in ("add", "sub", "mul"):
                        expr = (op, left, right)
                        if not consider(expr, size):
                            break
                    if candidates_evaluated >= max_candidates:
                        break
                if candidates_evaluated >= max_candidates:
                    break
            if candidates_evaluated >= max_candidates:
                break
        # Comparison/conditional expressions are part of the DSL even though
        # arithmetic tasks normally select arithmetic programs first.
        if size <= 5 and not exact_by_size and candidates_evaluated < max_candidates:
            int_exprs = [expr for s in range(1, size - 1, 2)
                         for expr in by_size.get(s, [])]
            cond_exprs = [("lt", a, b) for a in int_exprs[:8] for b in int_exprs[:8]]
            for cond in cond_exprs:
                for a in by_size.get(1, [])[:5]:
                    for b in by_size.get(1, [])[:5]:
                        expr = ("if", cond, a, b)
                        if not consider(expr, size + 1):
                            break
                    if candidates_evaluated >= max_candidates:
                        break
                if candidates_evaluated >= max_candidates:
                    break

    if not exact_by_size:
        if candidates_evaluated >= max_candidates:
            status = "search_budget_exhausted"
        else:
            status = "no_verified_program"
        return SynthesisResult(None, candidates_evaluated, unique_expressions,
                               max_size, False, status,
                               time.perf_counter() - start)
    best_size = min(exact_by_size)
    candidates = exact_by_size[best_size]
    # Detect conflicting predictions among equally minimal verified programs.
    probe_vectors = {}
    for program in candidates:
        vector = tuple(evaluate_expr(program, seq) for seq in probes)
        probe_vectors.setdefault(vector, program)
    if len(probe_vectors) > 1:
        return SynthesisResult(None, candidates_evaluated, unique_expressions,
                               best_size, True, "ambiguous_conflicting_programs",
                               time.perf_counter() - start)
    program = next(iter(probe_vectors.values()))
    return SynthesisResult(program, candidates_evaluated, unique_expressions,
                           best_size, False, "verified_program",
                           time.perf_counter() - start)


def reusable_subexpressions(program: Expr, *, minimum_size: int = 3,
                            maximum_helpers: int = 4) -> dict[str, Expr]:
    """Collect reusable internal subexpressions from a discovered procedure."""
    found: list[tuple[int, Expr]] = []
    seen = set()

    def walk(expr: Expr):
        if expr in seen:
            return
        seen.add(expr)
        op = expr[0]
        if op in ("add", "sub", "mul", "lt"):
            walk(expr[1])
            walk(expr[2])
        elif op == "if":
            walk(expr[1]); walk(expr[2]); walk(expr[3])
        elif op == "call":
            walk(expr[2])
        size = expr_size(expr)
        if size >= minimum_size and expr != program:
            found.append((size, expr))

    walk(program)
    found.sort(key=lambda item: (item[0], repr(item[1])))
    library = {}
    for index, (_, expr) in enumerate(found[:maximum_helpers]):
        library[f"helper_{index + 1}"] = expr
    return library
