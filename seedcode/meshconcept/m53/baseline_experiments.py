"""Ten-architecture matched baseline matrix for M5.3 (Gates D/E)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_experiments import _zero_justifications
from .benchmark_families import acquisition_suite
from .baseline_registry import BASELINES_M53, _train_warmup, fit_and_evaluate_m53
from .concept_reuse import ConceptRegistry
from seedcode.meshconcept.m52.resource_accounting import summarize_resource_matrix
from seedcode.meshconcept.m52.experiment_utils import write_artifact


def baseline_tasks(seed: int, split: str = "development") -> list[dict[str, Any]]:
    suite = acquisition_suite(int(seed), split)
    thresholds = suite["threshold"]
    chosen = [thresholds[i] for i in (0, 2, 8, 9) if i < len(thresholds)]
    wanted_reg = ["A_switch_cat", "A_linear_num", "B_periodic", "B_highdim",
                  "C_ternary_parity", "D_noisy_linear"]
    for task in suite["identifiable"]:
        if task.get("is_threshold"):
            continue
        if any(token in task["task_id"] for token in wanted_reg):
            chosen.append(task)
    return chosen


def run_baseline_experiments(*, root: str | Path, commit: str,
                             seeds: Sequence[int], split: str = "development",
                             smoke: bool = False, device: str = "cpu"
                             ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    budget_steps = 70 if smoke else 260
    hidden_dim = 20 if smoke else 40
    started = time.perf_counter()
    rows = []
    summaries = []
    work_root = root / f"baseline_work_{split}"
    for seed in seeds:
        tasks = baseline_tasks(int(seed), split)
        for task in tasks:
            for arch in BASELINES_M53:
                registry = ConceptRegistry(
                    work_root / f"seed_{seed}_{task['task_id']}_{arch}" / "registry",
                    enabled=True)
                cold = fit_and_evaluate_m53(
                    arch, task, seed=int(seed), workdir=work_root, root=root,
                    implementation_commit=commit, cold_start=True, device=device,
                    config_id=f"m53_{split}_v1", budget_steps=budget_steps,
                    hidden_dim=hidden_dim, registry=registry)
                warm = fit_and_evaluate_m53(
                    arch, task, seed=int(seed), workdir=work_root, root=root,
                    implementation_commit=commit, cold_start=False, device=device,
                    config_id=f"m53_{split}_v1", budget_steps=budget_steps,
                    hidden_dim=hidden_dim, registry=registry)
                rows.extend([cold, warm])
                summaries.append({
                    "seed": int(seed), "task_id": task["task_id"],
                    "family": task.get("family"),
                    "architecture": arch,
                    "cold_accuracy": cold.get("accuracy"),
                    "warm_accuracy": warm.get("accuracy"),
                    "cold_acquisition_seconds": cold.get("acquisition_seconds"),
                    "warm_reuse_seconds": warm.get("reuse_seconds"),
                    "cold_optimizer_updates": cold.get("optimizer_updates"),
                    "cold_training_examples": cold.get("training_examples"),
                    "cold_candidate_models_trained": cold.get("candidate_models_trained"),
                    "cold_failed_candidate_seconds": cold.get("failed_candidate_seconds"),
                    "cold_peak_cpu_bytes": cold.get("peak_cpu_bytes"),
                    "cold_storage_bytes": cold.get("storage_bytes"),
                    "controller_decision": cold.get("controller_decision"),
                    "model_class": cold.get("model_class"),
                })
    # Architecture summaries (cold cumulative + warm reuse; accuracy).
    arch_summary = {}
    for arch in BASELINES_M53:
        cold = [r for r in rows if r.get("architecture") == arch and
                r.get("cold_start") is True]
        warm = [r for r in rows if r.get("architecture") == arch and
                r.get("cold_start") is False]
        arch_summary[arch] = {
            "cold_n": len(cold), "warm_n": len(warm),
            "total_cold_acquisition_seconds": float(sum(
                float(r.get("acquisition_seconds", 0.0)) for r in cold)),
            "median_cold_acquisition_seconds": float(np.median([
                float(r.get("acquisition_seconds", 0.0)) for r in cold]))
            if cold else None,
            "total_warm_reuse_seconds": float(sum(
                float(r.get("reuse_seconds", 0.0)) for r in warm)),
            "median_warm_reuse_seconds": float(np.median([
                float(r.get("reuse_seconds", 0.0)) for r in warm])) if warm else None,
            "mean_warm_accuracy": float(np.mean([
                float(r.get("accuracy")) for r in warm])) if warm else None,
            "mean_cold_accuracy": float(np.mean([
                float(r.get("accuracy")) for r in cold])) if cold else None,
            "total_optimizer_updates": int(sum(int(r.get("optimizer_updates", 0))
                                               for r in cold)),
            "total_training_examples": int(sum(int(r.get("training_examples", 0))
                                               for r in cold)),
            "total_candidate_models": int(sum(int(r.get("candidate_models_trained", 0))
                                              for r in cold)),
            "total_failed_candidate_seconds": float(sum(
                float(r.get("failed_candidate_seconds", 0.0)) for r in cold)),
            "median_storage_bytes": (float(np.median([
                float(r.get("storage_bytes", 0)) for r in warm])) if warm else None),
            "median_peak_cpu_bytes": float(np.median([
                float(r.get("peak_cpu_bytes", 0)) for r in warm])) if warm else None,
        }
    wall = time.perf_counter() - started
    resource_summary = summarize_resource_matrix(rows)
    result = {
        "schema_version": "meshconcept-m53-baseline-matrix-v1",
        "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
        "budget_steps": budget_steps, "hidden_dim": hidden_dim,
        "rows": rows, "summaries": summaries,
        "architecture_summary": arch_summary,
        "resource_summary": resource_summary,
        "wall_seconds": float(wall),
        "note": ("all ten architectures receive identical public view and matched budget; "
                 "cold acquisition and warm reuse measured separately with actual updates "
                 "and measured CPU memory/storage"),
    }
    write_artifact(root, f"baseline_experiments_{split}.json", result)
    write_artifact(root, f"resource_matrix_{split}.json", {
        "schema_version": "meshconcept-m53-resource-matrix-v1",
        "split": split, "seeds": [int(s) for s in seeds],
        "architecture_summary": arch_summary,
        "resource_summary": resource_summary,
        "rows": rows,
    })
    return result
