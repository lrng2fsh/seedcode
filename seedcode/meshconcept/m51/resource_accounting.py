"""Comparable resource validation; absent measurements cannot establish advantage."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

BASELINES = frozenset({
    "symbolic_cached", "symbolic_abstractions", "monolithic_neural",
    "monolithic_replay", "modular_neural", "independent_neural",
    "hybrid_symbolic_neural", "mesh_full", "mesh_no_memory",
    "mesh_no_transfer", "mesh_no_composition",
})
COUNT_FIELDS = ("external_queries", "training_examples", "optimizer_updates",
                "candidate_models_trained", "search_candidates_evaluated",
                "failed_candidate_count", "rejected_hypothesis_count",
                "active_parameters", "total_parameters", "storage_bytes")
TIME_FIELDS = ("training_seconds", "inference_seconds", "routing_seconds",
               "registration_indexing_seconds", "validation_seconds",
               "model_loading_seconds", "failed_candidate_seconds",
               "rejected_hypothesis_seconds", "acquisition_seconds",
               "reuse_seconds", "wall_seconds")
MEMORY_FIELDS = ("peak_cpu_bytes", "peak_gpu_bytes")
REQUIRED = COUNT_FIELDS + TIME_FIELDS + MEMORY_FIELDS + (
    "estimated_flops", "accuracy", "cold_start", "information_access_hash",
    "budget_id", "acquisition_included")


def _finite_nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and \
        math.isfinite(float(value)) and float(value) >= 0


def audit_matrix(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not isinstance(rows, (list, tuple)) or any(not isinstance(r, Mapping)
                                                 for r in rows):
        return {"valid": False, "advantage": None,
                "issues": ["baseline matrix is not a list of measured records"],
                "break_even_reuse_count": None}
    issues = []
    observed = {(r.get("baseline"), r.get("cold_start")) for r in rows}
    expected = {(name, cold) for name in BASELINES for cold in (True, False)}
    if observed != expected or len(rows) != len(expected):
        issues.append("eleven baselines need exactly one cold and warm record each")
    for index, row in enumerate(rows):
        missing = [name for name in REQUIRED if row.get(name) is None]
        if missing:
            issues.append(f"row {index} missing: {', '.join(missing)}")
        for name in COUNT_FIELDS + TIME_FIELDS + MEMORY_FIELDS + (
                "estimated_flops", "accuracy"):
            if name in row and row[name] is not None and not _finite_nonnegative(row[name]):
                issues.append(f"row {index} has invalid {name}")
        if row.get("acquisition_included") is not True:
            issues.append(f"row {index} omits acquisition cost")
        if _finite_nonnegative(row.get("wall_seconds")) and \
                _finite_nonnegative(row.get("acquisition_seconds")) and \
                row["acquisition_seconds"] > row["wall_seconds"]:
            issues.append(f"row {index} has acquisition time above total wall time")
    access = {r.get("information_access_hash") for r in rows}
    budgets = {r.get("budget_id") for r in rows}
    if len(access) != 1 or None in access or len(budgets) != 1 or None in budgets:
        issues.append("information access and resource budgets differ or are absent")
    if issues:
        return {"valid": False, "advantage": None, "issues": issues,
                "break_even_reuse_count": None}
    warm = {r["baseline"]: r for r in rows if r["cold_start"] is False}
    mesh = warm["mesh_full"]
    competitors = [r for name, r in warm.items() if name != "mesh_full"]
    best = min(competitors, key=lambda r: r["wall_seconds"])
    comparable = mesh["accuracy"] >= best["accuracy"] - 0.02
    faster = mesh["wall_seconds"] < best["wall_seconds"]
    denominator = best["reuse_seconds"] - mesh["reuse_seconds"]
    numerator = mesh["acquisition_seconds"] - best["acquisition_seconds"]
    break_even = None
    if denominator > 0:
        break_even = max(1, math.floor(numerator / denominator) + 1)
    return {"valid": True, "advantage": bool(comparable and faster),
            "mesh_accuracy": mesh["accuracy"], "best_competitor": best["baseline"],
            "best_competitor_accuracy": best["accuracy"],
            "mesh_wall_seconds": mesh["wall_seconds"],
            "best_competitor_wall_seconds": best["wall_seconds"],
            "break_even_reuse_count": break_even, "issues": []}
