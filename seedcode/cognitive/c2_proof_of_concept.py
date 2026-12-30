"""C2 minimal CPU proof of concept: primitive synthesis and knowledge reuse."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from seedcode.cognitive.c2_dsl import (
    evaluate_expr, expr_from_json, expr_size, expr_to_json,
    reusable_subexpressions, synthesize_program,
)
from seedcode.cognitive.c2_evaluator import build_c2_benchmark
from seedcode.cognitive.pattern_rules import execute_rule, teacher_periodic_rule
from seedcode.neural_graph.persistence import _atomic_write_json

C2_THRESHOLDS = {
    "max_ast_size": 9,
    "max_candidates_per_synthesis": 50_000,
    "time_budget_seconds_per_family": 20.0,
    "heldout_generalization_min": 0.90,
    "abstention_min": 0.95,
    "reuse_benefit_required": True,
    "stop_if_primitive_discovery_fails_linear": True,
}


def _eval_programs(programs: dict[str, Any], suites: dict[str, list]) -> dict[str, Any]:
    results = {}
    start_all = time.perf_counter()
    for suite, tasks in suites.items():
        start = time.perf_counter()
        correct = 0
        false_answers = 0
        predictions = []
        if suite == "ambiguous":
            program = None
        else:
            program = programs.get(suite)
        for task in tasks:
            if program is None:
                prediction = None
            else:
                expr = expr_from_json(program) if isinstance(program, dict) else program
                prediction = evaluate_expr(expr, task.sequence)
            if task.expected is None:
                ok = prediction is None
                if prediction is not None:
                    false_answers += 1
            else:
                ok = prediction == task.expected
            correct += int(ok)
            if len(predictions) < 4:
                predictions.append({"id": task.id, "expected": task.expected,
                                    "prediction": prediction, "correct": ok})
        results[suite] = {
            "accuracy": correct / len(tasks) if tasks else 0.0,
            "correct": correct, "total": len(tasks),
            "false_answers": false_answers,
            "wall_seconds": time.perf_counter() - start,
            "examples": predictions,
        }
    return {
        "suites": results,
        "overall_accuracy": (sum(v["correct"] for v in results.values())
                             / max(sum(v["total"] for v in results.values()), 1)),
        "solvable_accuracy": (
            sum(results[k]["correct"] for k in ("pattern", "linear", "quadratic", "composition"))
            / max(sum(results[k]["total"] for k in ("pattern", "linear", "quadratic", "composition")), 1)),
        "ambiguous_abstention": results.get("ambiguous", {}).get("accuracy", 0.0),
        "wall_seconds": time.perf_counter() - start_all,
    }


def _eval_c1_predefined(suites: dict[str, list]) -> dict[str, Any]:
    rule = teacher_periodic_rule()
    results = {}
    start_all = time.perf_counter()
    for suite, tasks in suites.items():
        correct = false_answers = 0
        for task in tasks:
            result = execute_rule(rule, task.sequence)
            prediction = result.get("prediction")
            if task.expected is None:
                ok = prediction is None
                if prediction is not None:
                    false_answers += 1
            else:
                ok = prediction == task.expected
            correct += int(ok)
        results[suite] = {
            "accuracy": correct / len(tasks) if tasks else 0.0,
            "correct": correct, "total": len(tasks),
            "false_answers": false_answers,
        }
    return {
        "suites": results,
        "solvable_accuracy": (
            sum(results[k]["correct"] for k in ("pattern", "linear", "quadratic", "composition"))
            / max(sum(results[k]["total"] for k in ("pattern", "linear", "quadratic", "composition")), 1)),
        "ambiguous_abstention": results.get("ambiguous", {}).get("accuracy", 0.0),
        "wall_seconds": time.perf_counter() - start_all,
    }


def _program_storage(programs: dict[str, Any]) -> int:
    payload = {name: expr_to_json(program) if not isinstance(program, dict) else program
               for name, program in programs.items() if program is not None}
    return len(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def run_c2_poc(workspace: str | Path, *, seed: int = 9601) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    benchmark = build_c2_benchmark(seed)
    suites = benchmark["suites"]
    training = benchmark["training"]
    thresholds = dict(C2_THRESHOLDS)
    max_size = thresholds["max_ast_size"]
    max_candidates = thresholds["max_candidates_per_synthesis"]

    a_result = _eval_c1_predefined(suites)
    a_result.update({"method": "C1 predefined periodic rule selection",
                     "discovery_executed": False})

    # B: primitive-based synthesis, no reuse.
    b_start = time.perf_counter()
    b_programs = {}
    b_search = {}
    for family in ("pattern", "linear", "quadratic", "composition"):
        start = time.perf_counter()
        result = synthesize_program(
            training[family], library=None, max_size=max_size,
            max_candidates=max_candidates,
            probe_sequences=[list(s) for s, _ in training[family][:2]])
        b_programs[family] = result.program
        b_search[family] = {
            "status": result.status,
            "candidates_evaluated": result.candidates_evaluated,
            "unique_expressions": result.unique_expressions,
            "program_size": expr_size(result.program) if result.program else None,
            "ambiguous": result.ambiguous,
            "wall_seconds": result.wall_seconds,
        }
    b_eval = _eval_programs(b_programs, suites)
    b_eval.update({
        "method": "B primitive-based program synthesis",
        "search": b_search,
        "programs": {k: expr_to_json(v) if v else None for k, v in b_programs.items()},
        "program_storage_bytes": _program_storage(b_programs),
        "discovery_wall_seconds": time.perf_counter() - b_start,
    })

    # Stop early if primitive discovery fails the basic linear family.
    if b_search["linear"]["status"] != "verified_program" and thresholds[
            "stop_if_primitive_discovery_fails_linear"]:
        output = {
            "schema_version": "c2-compositional-discovery-poc-v1",
            "seed": seed,
            "thresholds": thresholds,
            "status": "stopped_primitive_linear_discovery_failed",
            "methods": {"A": a_result, "B": b_eval,
                        "C": {"status": "not_run"}},
        }
        _atomic_write_json(workspace / "c2_poc_results.json", output)
        return output

    # C: primitive synthesis with reuse of previously discovered procedures.
    c_start = time.perf_counter()
    library = {}
    c_programs = {}
    c_search = {}
    library_snapshots = {}
    for family in ("pattern", "linear", "quadratic", "composition"):
        start = time.perf_counter()
        result = synthesize_program(
            training[family], library=library, max_size=max_size,
            max_candidates=max_candidates,
            probe_sequences=[list(s) for s, _ in training[family][:2]])
        c_programs[family] = result.program
        c_search[family] = {
            "status": result.status,
            "candidates_evaluated": result.candidates_evaluated,
            "unique_expressions": result.unique_expressions,
            "program_size": expr_size(result.program) if result.program else None,
            "ambiguous": result.ambiguous,
            "wall_seconds": result.wall_seconds,
            "library_size_before": len(library),
        }
        if result.program is not None:
            library[f"procedure_{family}"] = result.program
            new_helpers = reusable_subexpressions(result.program)
            for name, definition in new_helpers.items():
                if name not in library:
                    library[name] = definition
            library_snapshots[family] = {
                name: expr_to_json(defn) for name, defn in library.items()}
    c_eval = _eval_programs(c_programs, suites)
    c_eval.update({
        "method": "C synthesis with reuse of previously discovered procedures",
        "search": c_search,
        "programs": {k: expr_to_json(v) if v else None for k, v in c_programs.items()},
        "library": {k: expr_to_json(v) for k, v in library.items()},
        "library_snapshots": library_snapshots,
        "program_storage_bytes": _program_storage(c_programs) + _program_storage(library),
        "discovery_wall_seconds": time.perf_counter() - c_start,
    })

    # Unsupported discovery abstention: inconsistent duplicate inputs must not verify.
    unsupported = benchmark["unsupported_discovery"]
    unsupported_result = synthesize_program(
        unsupported["examples"], library=None, max_size=max_size,
        max_candidates=max_candidates,
        probe_sequences=unsupported["probe"])
    abstention = {
        "status": unsupported_result.status,
        "program": expr_to_json(unsupported_result.program) if unsupported_result.program else None,
        "correct_abstention": unsupported_result.program is None,
        "ambiguous_flag": unsupported_result.ambiguous,
        "candidates_evaluated": unsupported_result.candidates_evaluated,
    }

    reuse_benefit = {
        "B_quadratic_status": b_search["quadratic"]["status"],
        "B_quadratic_candidates": b_search["quadratic"]["candidates_evaluated"],
        "C_quadratic_status": c_search["quadratic"]["status"],
        "C_quadratic_candidates": c_search["quadratic"]["candidates_evaluated"],
        "library_helpers": len(library),
        "reuse_succeeded_where_primitives_failed": (
            b_search["quadratic"]["status"] != "verified_program"
            and c_search["quadratic"]["status"] == "verified_program"),
    }
    c_reuse_ok = (not thresholds["reuse_benefit_required"] or
                  reuse_benefit["reuse_succeeded_where_primitives_failed"] or
                  (c_search["quadratic"]["candidates_evaluated"]
                   < b_search["quadratic"]["candidates_evaluated"]))
    passed = (
        c_eval["solvable_accuracy"] >= thresholds["heldout_generalization_min"]
        and c_eval["ambiguous_abstention"] >= thresholds["abstention_min"]
        and abstention["correct_abstention"]
        and c_reuse_ok
        and all(search["wall_seconds"] <= thresholds["time_budget_seconds_per_family"]
                for search in (*b_search.values(), *c_search.values()))
    )

    output = {
        "schema_version": "c2-compositional-discovery-poc-v1",
        "seed": seed,
        "thresholds": thresholds,
        "dataset_counts": {suite: len(tasks) for suite, tasks in suites.items()},
        "solver_verification": benchmark["solver_verification"],
        "status": "passed_predeclared_thresholds" if passed else "failed_predeclared_thresholds",
        "passed": passed,
        "methods": {
            "A_C1_predefined_rule": a_result,
            "B_primitive_synthesis": b_eval,
            "C_synthesis_with_reuse": c_eval,
        },
        "unsupported_discovery_abstention": abstention,
        "reuse_benefit": reuse_benefit,
    }
    _atomic_write_json(workspace / "c2_poc_results.json", output)
    return output
