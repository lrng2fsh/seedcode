"""Idea 1: invent an operator and keep it only if it lowers future synthesis cost."""
from __future__ import annotations

import time
from pathlib import Path

from seedcode.cognitive.c2_dsl import (
    evaluate_expr, expr_size, expr_to_json, synthesize_program,
)
from seedcode.cognitive.c2_evaluator import build_c2_benchmark
from seedcode.neural_graph.persistence import _atomic_write_json


def _candidate_helpers(probe_sequences):
    bases = [("last",), ("prev",), ("third",), ("const", 1), ("const", 2)]
    exprs = set(bases)
    for op in ("add", "sub", "mul"):
        for a in bases:
            for b in bases:
                exprs.add((op, a, b))
    seen = {}
    for expr in sorted(exprs, key=repr):
        sig = tuple(evaluate_expr(expr, seq) for seq in probe_sequences)
        if any(v is None for v in sig):
            continue
        seen.setdefault(sig, expr)
    return [expr for expr in seen.values() if expr_size(expr) >= 3]


def run_operator_invention(workspace: str | Path, *, seed: int = 9701) -> dict:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    suppress = synthesize_program(
        build_c2_benchmark(seed)["training"]["quadratic"],
        library=None, max_size=9, max_candidates=15000)
    probe = [[1, 2, 3, 4, 5], [2, 5, 8, 11, 14], [1, 3, 6, 10, 15],
             [5, 7, 9, 11, 13]]
    candidates = _candidate_helpers(probe)
    best = None
    tested = []
    start = time.perf_counter()
    for index, helper in enumerate(candidates[:60]):
        library = {f"candidate_{index}": helper}
        result = synthesize_program(
            build_c2_benchmark(seed + 7)["training"]["quadratic"],
            library=library, max_size=9, max_candidates=15000)
        row = {
            "helper": expr_to_json(helper), "helper_size": expr_size(helper),
            "status": result.status, "candidates_evaluated": result.candidates_evaluated,
            "program": expr_to_json(result.program) if result.program else None,
            "wall_seconds": result.wall_seconds,
        }
        tested.append(row)
        if result.program is not None:
            if best is None or result.candidates_evaluated < best["candidates_evaluated"]:
                best = row
    output = {
        "schema_version": "crazy-operator-invention-v1",
        "seed": seed,
        "status": "operator_found" if best else "no_operator_found",
        "without_helper": {"status": suppress.status,
                           "candidates_evaluated": suppress.candidates_evaluated},
        "candidate_helpers_tested": len(tested),
        "best_operator": best,
        "accepted_only_if_future_cost_reduced": (
            best is not None and (suppress.status != "verified_program"
                                  or best["candidates_evaluated"]
                                  < suppress.candidates_evaluated)),
        "total_wall_seconds": time.perf_counter() - start,
        "tested_sample": tested[:5],
    }
    _atomic_write_json(workspace / "operator_invention.json", output)
    return output
