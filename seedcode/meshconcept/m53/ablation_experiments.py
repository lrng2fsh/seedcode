"""Required capability ablations for M5.3 adaptive MeshConcept (Gate G)."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_controller import acquire, save_acquired_artifacts, validation_target
from .acquisition_experiments import _artifact_main_rel, acquisition_resource_metrics
from .benchmark_families import _task, acquisition_suite, public_view
from .baseline_registry import _train_warmup
from .concept_reuse import ConceptRegistry
from seedcode.meshconcept.m52.evidence_schema import RESOURCE_UNITS
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, raw_record, write_artifact

ABLATIONS = (
    None, "no_memory", "no_retrieval", "no_adaptation", "no_composition",
    "no_symbolic", "no_neural", "no_abstention", "no_progressive",
)
ABLATION_LABELS = {
    None: "full_adaptive_m53",
    "no_memory": "no_persistent_memory",
    "no_retrieval": "no_concept_retrieval",
    "no_adaptation": "no_related_adaptation",
    "no_composition": "no_compositional_reuse",
    "no_symbolic": "no_symbolic_discovery",
    "no_neural": "no_neural_fallback",
    "no_abstention": "no_uncertainty_abstention",
    "no_progressive": "no_progressive_budget_allocation",
}


def ablation_task_suite(seed: int, split: str = "development") -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def add(task, role):
        task["ablation_role"] = role
        task["split"] = split
        tasks.append(task)
        return task

    # Base concepts (persisted in memory before derived tasks).
    add(_task("abl_base_offset1", "base", "categorical", ["x0"],
              lambda r: (int(r["x0"]) + 1) % 4, seed + 1), "base")
    add(_task("abl_base_neg", "base", "categorical", ["x0"],
              lambda r: (3 - int(r["x0"])) % 4, seed + 2), "base")
    add(_task("abl_base_linear", "base", "continuous", ["x0", "x1"],
              lambda r: 2.0 * float(r["x0"]) - 0.5 * float(r["x1"]) + 1.0,
              seed + 3, tolerance=0.08), "base")
    t_thr = 0.4
    add(_task("abl_base_threshold", "base", "continuous", ["x0", "x1"],
              lambda r: (1.2 * r["x0"] + 0.4 * r["x1"] + 0.8) if r["x0"] > t_thr
              else (-0.6 * r["x0"] + 0.8 * r["x1"] - 0.5),
              seed + 4, tolerance=0.10), "base")
    add(_task("abl_base_context", "base", "categorical", ["x0", "x1"],
              lambda r: ((int(r["x0"]) + 1) % 4) if int(r["x1"]) >= 2
              else ((3 - int(r["x0"])) % 4), seed + 5), "base")
    # Related/derived tasks benefiting from adapt/reuse/composition.
    add(_task("abl_related_offset2", "related", "categorical", ["x0"],
              lambda r: (int(r["x0"]) + 2) % 4, seed + 6), "related")
    add(_task("abl_related_offset3", "related", "categorical", ["x0"],
              lambda r: (int(r["x0"]) + 3) % 4, seed + 7), "related")
    add(_task("abl_related_linear_shift", "related_continuous", "continuous", ["x0", "x1"],
              lambda r: 2.5 * float(r["x0"]) - 0.5 * float(r["x1"]) - 1.0,
              seed + 8, tolerance=0.10), "related")
    t2 = 0.9
    add(_task("abl_related_threshold_shift", "related_threshold", "continuous",
              ["x0", "x1"],
              lambda r: (1.1 * r["x0"] + 0.5 * r["x1"] + 1.2) if r["x0"] > t2
              else (-0.7 * r["x0"] + 0.6 * r["x1"] - 0.8),
              seed + 9, tolerance=0.12), "related")
    # Compositions of stored concepts: neg(add1(x)) = (2 - x) mod 4,
    # add1(neg(x)) = (4 - x) mod 4 = (-x) mod 4.
    add(_task("abl_compose_neg_after_add1", "composition", "categorical", ["x0"],
              lambda r: (2 - int(r["x0"])) % 4, seed + 10), "composition")
    add(_task("abl_compose_add1_after_neg", "composition", "categorical", ["x0"],
              lambda r: (-int(r["x0"])) % 4, seed + 11), "composition")
    add(_task("abl_context_related", "context", "categorical", ["x0", "x1"],
              lambda r: ((int(r["x0"]) + 2) % 4) if int(r["x1"]) >= 2
              else ((3 - int(r["x0"])) % 4), seed + 12), "context")
    add(_task("abl_novel_unrelated", "novel", "categorical", ["x0", "x1"],
              lambda r: (3 * int(r["x0"]) + int(r["x1"]) + 2) % 4, seed + 13),
        "novel")
    # Neural-needed task preserved from M5.2 B family.
    suite = acquisition_suite(int(seed), split)
    periodic = next(t for t in suite["all"] if "B_periodic" in t["task_id"])
    periodic = __import__("copy").deepcopy(periodic)
    periodic["task_id"] = f"abl_neural_periodic_{split}"
    add(periodic, "neural")
    control_unid = next(t for t in suite["controls"] if "unidentifiable" in t["task_id"])
    control_unid = __import__("copy").deepcopy(control_unid)
    control_unid["task_id"] = f"abl_control_unidentifiable_{split}"
    add(control_unid, "control_abstain")
    control_ood = next(t for t in suite["controls"] if "ood" in t["task_id"])
    control_ood = __import__("copy").deepcopy(control_ood)
    control_ood["task_id"] = f"abl_control_ood_{split}"
    add(control_ood, "control_abstain")
    return tasks


def run_ablation_experiments(*, root: str | Path, commit: str,
                             seeds: Sequence[int], split: str = "development",
                             smoke: bool = False, device: str = "cpu"
                             ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    started = time.perf_counter()
    budget_steps = 50 if smoke else 260
    hidden_dim = 12 if smoke else 40
    rows = []
    summaries = []
    per_ablation: dict[str, list[dict[str, Any]]] = {}
    work_root = root / f"ablation_work_{split}"
    for seed in seeds:
        tasks = ablation_task_suite(int(seed), split)
        full_by_task: dict[str, dict[str, Any]] = {}
        for ablation in ABLATIONS:
            label = ABLATION_LABELS[ablation]
            registry = ConceptRegistry(work_root / f"seed_{seed}_{label}" / "registry",
                                       enabled=(ablation != "no_memory"))
            ablation_records = []
            for index, task in enumerate(tasks):
                public = public_view(task)
                work = work_root / f"seed_{seed}_{label}" / f"task_{index:03d}"
                if work.exists():
                    shutil.rmtree(work, ignore_errors=True)
                bounded_seed = (int(seed) % 4_000_000) * 1000 + index
                res = acquire(public, registry=registry, policy="adaptive",
                              ablation=ablation, device=device,
                              seed=bounded_seed,
                              budget_steps=budget_steps, hidden_dim=hidden_dim)
                artifact_dir = work / "artifact"
                save_acquired_artifacts(res, artifact_dir)
                preds = list(res.predictions)
                obs = list(task["test_truth"])
                tol = float(task.get("tolerance", 0.05))
                acc = float(accuracy_from(preds, obs, task["kind"], tol))
                metrics = acquisition_resource_metrics(res, artifact_dir, public)
                role = str(task.get("ablation_role", "unknown"))
                decisions = [tr["decision"] for tr in res.traces]
                artifact_rel = _artifact_main_rel(root, artifact_dir) if (
                    res.accepted and res.model is not None) else None
                summary = {
                    "seed": int(seed), "ablation": label, "task_id": task["task_id"],
                    "role": role, "kind": task["kind"], "decision": res.decision,
                    "accepted": bool(res.accepted), "accuracy": acc,
                    "validation_accuracy": float(res.validation_accuracy),
                    "acquisition_seconds": float(res.acquisition_seconds),
                    "models_trained": int(res.models_trained),
                    "model_family": res.model_family,
                    "stages": list(res.stages_executed), "decisions": decisions,
                }
                ablation_records.append(summary)
                if ablation is None and role not in ("base",):
                    full_by_task[task["task_id"]] = summary
                # Emit raw gate G evidence for all target (non-base) tasks and controls.
                if role != "base":
                    trace_rel = None
                    trace_path = artifact_dir / "decision_trace.json"
                    if trace_path.exists():
                        trace_rel = str(trace_path.resolve().relative_to(
                            root.resolve())).replace("\\", "/")
                    extra = {
                        "accuracy": acc,
                        "ablation": label,
                        "ablation_name": label,
                        "ablation_role": role,
                        "identifiable": role != "control_abstain",
                        "decision": res.decision, "accepted": bool(res.accepted),
                        "model_family": res.model_family,
                        "validation_accuracy": float(res.validation_accuracy),
                        "stages_executed": list(res.stages_executed),
                        "decisions": decisions,
                        "decision_trace_artifact": trace_rel,
                        "accepted_model_artifact": artifact_rel,
                        "models_trained": int(res.models_trained),
                        "cold_start": True,
                        "resource_units": dict(RESOURCE_UNITS),
                        **metrics,
                    }
                    artifact_paths = [p for p in artifact_dir.rglob("*") if p.is_file()]
                    record = raw_record(
                        root, gate="G", family=label,
                        scenario=str(task["task_id"]), seed=int(seed),
                        architecture=label, kind=task["kind"],
                        predicted=preds, observed=obs,
                        input_names=list(task["input_names"]), tolerance=tol,
                        extra=extra,
                        artifact_rel=f"artifacts/ablation/raw/{split}/{label}/{task['task_id']}_seed_{seed}.json",
                        commit=commit, config_id=f"m53_ablation_{split}_v1",
                        artifact_paths=artifact_paths)
                    rows.append(record)
            per_ablation.setdefault(label, []).extend(ablation_records)
            target_records = [r for r in ablation_records if r["role"] != "base"]
            summaries.append({
                "seed": int(seed), "ablation": label,
                "total_acquisition_seconds": float(sum(r["acquisition_seconds"]
                                                       for r in ablation_records)),
                "mean_acquisition_seconds": float(np.mean(
                    [r["acquisition_seconds"] for r in ablation_records])),
                "target_acquisition_seconds": float(sum(r["acquisition_seconds"]
                                                         for r in target_records)),
                "mean_accuracy": float(np.mean([r["accuracy"] for r in ablation_records])),
                "target_mean_accuracy": float(np.mean([r["accuracy"] for r in target_records])),
                "accepted_targets": int(sum(1 for r in target_records if r["accepted"])),
                "neural_models_trained": int(sum(r["models_trained"]
                                                 for r in ablation_records)),
                "controls_accepted": int(sum(1 for r in target_records
                                             if r["role"] == "control_abstain"
                                             and r["accepted"])),
            })
    # Compare ablations to full on per-scenario/seed basis (actual behavior + cost).
    full_map = {(r["seed"], r["task_id"]): r for r in per_ablation.get(
        ABLATION_LABELS[None], [])}
    behavior_differences = {}
    reuse_cost_ratios = {}
    for label in ABLATION_LABELS.values():
        if label == ABLATION_LABELS[None]:
            continue
        diff_count = 0
        full_cost = 0.0
        ablate_cost = 0.0
        full_acc = []
        ablate_acc = []
        related_roles = {"related", "composition", "context"}
        for r in per_ablation.get(label, []):
            key = (r["seed"], r["task_id"])
            full = full_map.get(key)
            if full is None:
                continue
            if (r["decision"], r["model_family"], tuple(r["stages"])) != (
                    full["decision"], full["model_family"], tuple(full["stages"])):
                diff_count += 1
            if r["role"] in related_roles:
                full_cost += float(full["acquisition_seconds"])
                ablate_cost += float(r["acquisition_seconds"])
                full_acc.append(float(full["accuracy"]))
                ablate_acc.append(float(r["accuracy"]))
        behavior_differences[label] = int(diff_count)
        reuse_cost_ratios[label] = {
            "full_related_seconds": float(full_cost),
            "ablation_related_seconds": float(ablate_cost),
            "cost_ratio_ablation_to_full": float(ablate_cost / max(1e-9, full_cost)),
            "full_related_accuracy": float(np.mean(full_acc)) if full_acc else None,
            "ablation_related_accuracy": float(np.mean(ablate_acc)) if ablate_acc else None,
            "cost_reduction_fraction": float(1.0 - full_cost / max(1e-9, ablate_cost)),
        }
    wall = time.perf_counter() - started
    write_artifact(root, f"artifacts/ablation/{split}_summary.json", {
        "schema_version": "meshconcept-m53-ablation-v1",
        "summaries": summaries, "behavior_differences": behavior_differences,
        "reuse_cost_ratios": reuse_cost_ratios,
        "note": ("each ablation removes actual behavior in controller; behavior differences "
                 "are checked per scenario/seed and reuse benefit compares related-task cost"),
    })
    return {"schema_version": "meshconcept-m53-ablation-v1",
            "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
            "ablations": list(ABLATION_LABELS.values()),
            "rows": rows, "summaries": summaries,
            "behavior_differences": behavior_differences,
            "reuse_cost_ratios": reuse_cost_ratios,
            "wall_seconds": float(wall)}
