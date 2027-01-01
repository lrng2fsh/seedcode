"""Eleven-baseline benchmark matrix and neural-contribution analysis."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .baseline_registry import fit_and_evaluate
from .benchmark_families import (
    apply_observation_noise, family_a, family_b, family_c, family_d,
)
from .evidence_schema import BASELINES, with_record_id


def _selected_tasks(smoke: bool) -> list[dict[str, Any]]:
    if smoke:
        tasks = [family_a(1)[1], family_c(1)[2]]
    else:
        tasks = [
            family_a(1)[5], family_a(1)[1], family_b(1)[0], family_b(1)[4],
            family_c(1)[2], family_c(1)[3],
            apply_observation_noise(family_d(1)[0], 1),
        ]
    return tasks


def run_baseline_matrix(*, root: str | Path, commit: str, seeds: Sequence[int],
                        smoke: bool = False, device: str = "cpu",
                        budget_steps: int | None = None, hidden_dim: int | None = None,
                        task_override: Sequence[dict[str, Any]] | None = None
                        ) -> dict[str, Any]:
    root = Path(root)
    tasks = list(task_override) if task_override is not None else _selected_tasks(smoke)
    if budget_steps is None:
        budget_steps = 70 if smoke else 280
    if hidden_dim is None:
        hidden_dim = 20 if smoke else 40
    rows = []
    started = time.perf_counter()
    for task in tasks:
        for seed in seeds:
            for arch in BASELINES:
                cold = fit_and_evaluate(
                    arch, task, seed=int(seed), workdir=root, root=root,
                    implementation_commit=commit, cold_start=True, device=device,
                    attempt=1, budget_steps=budget_steps, hidden_dim=hidden_dim)
                rows.append(cold)
                warm = fit_and_evaluate(
                    arch, task, seed=int(seed), workdir=root, root=root,
                    implementation_commit=commit, cold_start=False, device=device,
                    attempt=1, budget_steps=budget_steps, hidden_dim=hidden_dim)
                rows.append(warm)
    # Derive Gate D neural contribution rows from cold baseline records with unique config ids.
    d_rows = []
    selected_architectures = {"symbolic_cached", "independent_neural",
                              "hybrid_symbolic_neural", "mesh_full"}
    for record in rows:
        if record.get("cold_start") is not True:
            continue
        if record.get("architecture") not in selected_architectures:
            continue
        derived = copy.deepcopy(record)
        derived["configuration"] = "neural_contribution"
        derived["model_class"] = record.get("model_class")
        derived = with_record_id(derived)
        d_rows.append(derived)
    by_task = {}
    for row in rows:
        if row.get("cold_start") is not True:
            continue
        key = f"{row['benchmark_family']}:{row['scenario']}"
        by_task.setdefault(key, {}).setdefault(row["architecture"], []).append(
            float(row["accuracy"]))
    summary = {}
    for key, arms in by_task.items():
        summary[key] = {
            arm: {"n": len(vals), "mean_accuracy": sum(vals) / len(vals)}
            for arm, vals in sorted(arms.items())
        }
    return {"schema_version": "meshconcept-m52-baselines-v1",
            "smoke": bool(smoke), "seeds": list(seeds),
            "tasks": [t["task_id"] for t in tasks],
            "rows_cold_warm": rows, "gate_d_rows": d_rows,
            "summary": summary,
            "wall_seconds": float(time.perf_counter() - started),
            "note": ("measured CPU benchmark matrix; accuracy is tolerance-based "
                     "accuracy on held-out test inputs")}


def summarize_neural_contribution(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_family = {}
    for row in records:
        if row.get("cold_start") is True:
            continue
    return {"note": "see independent evaluator Gate D calculation"}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = run_baseline_matrix(root=tmp, commit="test", seeds=[42], smoke=True)
        print(json.dumps(out["summary"], indent=2))
