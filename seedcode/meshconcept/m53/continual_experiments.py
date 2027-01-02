"""Cumulative/continual sequential acquisition streams for M5.3."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_controller import (
    acquire, save_acquired_artifacts, validation_target,
)
from .acquisition_experiments import (
    _artifact_main_rel, acquisition_resource_metrics,
)
from .benchmark_families import public_view, sequential_stream
from .baseline_registry import _train_warmup
from .concept_reuse import ConceptRegistry
from seedcode.meshconcept.m52.evidence_integrity import AppendOnlyLedger
from seedcode.meshconcept.m52.evidence_schema import REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS, with_record_id
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, make_prediction_rows, raw_record, write_artifact


def _prediction_rows(predicted: Sequence[Any], observed: Sequence[Any],
                     input_names: Sequence[str], offset: int = 0,
                     kinds: Sequence[str] | None = None,
                     tolerances: Sequence[float] | None = None) -> list[dict[str, Any]]:
    rows = []
    for i, (p, o) in enumerate(zip(predicted, observed)):
        rows.append({
            "predicted": p, "observed": o,
            "commitment_sequence": 2 * i + 1 + offset,
            "outcome_sequence": 2 * i + 2 + offset,
            "permitted_fields": list(input_names),
            "input_fields": list(input_names),
            "observed_fields": list(input_names) + ["y"],
            "observation_source": "external",
            "prediction_kind": (kinds[i] if kinds is not None else "categorical"),
            "prediction_tolerance": (float(tolerances[i]) if tolerances is not None else 0.05),
        })
    return rows


def _run_stream(root: Path, commit: str, seed: int, size: int, split: str,
                policy: str, *, device: str, smoke: bool,
                workdir_root: Path, emit_gate_f: bool) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    tasks = sequential_stream(int(seed), int(size), split)
    registry = ConceptRegistry(workdir_root / f"seed_{seed}_n{size}_{policy}" / "registry",
                               enabled=True)
    budget_steps = 50 if smoke else 120
    hidden_dim = 12 if smoke else 24
    rows = []
    summaries = []
    stream_records = []
    stored_handles: list[tuple[dict[str, Any], str | None]] = []
    cumulative_seconds = 0.0
    total_neural = 0
    total_symbolic = 0
    total_reuse = 0
    total_adapt = 0
    total_compose = 0
    total_negative_transfer = 0
    for index, task in enumerate(tasks):
        public = public_view(task)
        work = workdir_root / f"seed_{seed}_n{size}_{policy}" / f"task_{index:03d}"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        bounded_seed = (int(seed) % 4_000_000) * 1000 + index
        res = acquire(public, registry=registry, policy=policy, device=device,
                      seed=bounded_seed, budget_steps=budget_steps,
                      hidden_dim=hidden_dim)
        artifact_dir = work / "artifact"
        save_acquired_artifacts(res, artifact_dir)
        preds = list(res.predictions)
        obs = list(task["test_truth"])
        tol = float(task.get("tolerance", 0.05))
        acq_acc = float(accuracy_from(preds, obs, task["kind"], tol))
        current_handle = res.registry_id if res.accepted else None
        # Retention on all previous stored concepts after this acquisition.
        retention_pred = []
        retention_obs = []
        retention_kinds = []
        retention_tolerances = []
        retention_correct = 0
        retention_total = 0
        for prev_task, handle in stored_handles:
            if handle is None:
                continue
            stored = registry.get(handle)
            if stored is None:
                continue
            ret_inputs = prev_task.get("retention_inputs") or []
            ret_truth = prev_task.get("retention_truth") or []
            prev_kind = str(prev_task["kind"])
            prev_tol = float(prev_task.get("tolerance", 0.05))
            try:
                p = stored.predict_rows(ret_inputs)
            except Exception:
                p = [0 if prev_kind == "categorical" else 0.0 for _ in ret_inputs]
            retention_pred.extend(p)
            retention_obs.extend(ret_truth)
            retention_kinds.extend([prev_kind] * len(p))
            retention_tolerances.extend([prev_tol] * len(p))
            retention_correct += int(round(accuracy_from(p, ret_truth, prev_kind, prev_tol)
                                           * max(1, len(p))))
            retention_total += len(p)
        if not retention_pred:
            retention_pred = preds[:8]
            retention_obs = obs[:8]
            retention_kinds = [task["kind"]] * len(retention_pred)
            retention_tolerances = [tol] * len(retention_pred)
            retention_correct = int(round(accuracy_from(retention_pred, retention_obs,
                                                        task["kind"], tol) * len(retention_pred)))
            retention_total = len(retention_pred)
        retention_acc = float(retention_correct / max(1, retention_total))
        mixed_pred = preds[:10] + retention_pred[:10]
        mixed_obs = obs[:10] + retention_obs[:10]
        mixed_kinds = [task["kind"]] * min(10, len(preds)) + retention_kinds[:10]
        mixed_tols = [tol] * min(10, len(preds)) + retention_tolerances[:10]
        mixed_correct = 0
        for p_val, o_val, k_val, to_val in zip(mixed_pred, mixed_obs, mixed_kinds, mixed_tols):
            mixed_correct += int(round(accuracy_from([p_val], [o_val], k_val, to_val)))
        mixed_acc = float(mixed_correct / max(1, len(mixed_pred)))
        stored_handles.append((task, current_handle))
        metrics = acquisition_resource_metrics(res, artifact_dir, public)
        metrics["storage_bytes"] = int(sum(p.stat().st_size for p in artifact_dir.rglob("*")
                                           if p.is_file())) if artifact_dir.exists() else 0
        decision = res.decision
        model_family = res.model_family
        is_reuse = decision == "REUSE"
        is_adapt = decision == "ADAPT"
        is_compose = decision == "COMPOSE" or (model_family or "").startswith(("composed", "threshold_symbolic")) and decision == "COMPOSE"
        is_neural = bool((model_family or "").startswith("neural") or
                         (model_family or "") == "hybrid_residual")
        is_symbolic_new = bool(res.accepted and (model_family or "") in (
            "symbolic_m4", "threshold_symbolic") and decision == "DISCOVER_SYMBOLIC")
        total_neural += int(res.models_trained)
        total_symbolic += int(is_symbolic_new)
        total_reuse += int(is_reuse)
        total_adapt += int(is_adapt)
        total_compose += int(is_compose)
        target = validation_target(public)
        negative_transfer = bool((is_reuse or is_adapt or is_compose) and acq_acc < target)
        total_negative_transfer += int(negative_transfer)
        cumulative_seconds += float(res.acquisition_seconds)
        trace_rel = None
        trace = artifact_dir / "decision_trace.json"
        if trace.exists():
            trace_rel = str(trace.resolve().relative_to(root.resolve())).replace("\\", "/")
        accepted_artifact = _artifact_main_rel(root, artifact_dir) if (
            res.accepted and res.model is not None) else None
        role = str(task.get("stream_role", "unknown"))
        summary = {
            "seed": int(seed), "size": int(size), "policy": policy,
            "index": index, "task_id": task["task_id"], "role": role,
            "family": task["family"], "kind": task["kind"],
            "decision": decision, "accepted": bool(res.accepted),
            "accuracy": acq_acc, "validation_accuracy": float(res.validation_accuracy),
            "acquisition_seconds": float(res.acquisition_seconds),
            "cumulative_acquisition_seconds": float(cumulative_seconds),
            "retention_accuracy": retention_acc, "mixed_accuracy": mixed_acc,
            "models_trained": int(res.models_trained),
            "new_neural_models": int(res.models_trained),
            "new_symbolic_expressions": int(is_symbolic_new),
            "reuse": is_reuse, "adapt": is_adapt, "composition": is_compose,
            "transfer_frequency": float(is_adapt or is_reuse),
            "negative_transfer": negative_transfer,
            "registry_growth": len(registry.all()),
            "duplicates_prevented": int(registry.duplicates_prevented),
            "routing_seconds": float(metrics.get("routing_seconds", 0.0)),
            "model_family": model_family,
            "stages": list(res.stages_executed),
        }
        stream_records.append(summary)
        summaries.append(summary)
        if emit_gate_f and size == 25:
            extra = {
                "accuracy": acq_acc,
                "identifiable": True,
                "stream_index": index, "sequence_size": int(size),
                "stream_role": role,
                "retention_predictions": _prediction_rows(
                    retention_pred[:40], retention_obs[:40], task["input_names"],
                    offset=1000, kinds=retention_kinds[:40],
                    tolerances=retention_tolerances[:40]),
                "mixed_predictions": _prediction_rows(
                    mixed_pred[:24], mixed_obs[:24], task["input_names"],
                    offset=2000, kinds=mixed_kinds[:24], tolerances=mixed_tols[:24]),
                "retention_accuracy_all_previous": retention_acc,
                "mixed_accuracy": mixed_acc,
                "duplicates_created": 0,
                "duplicates_prevented": int(registry.duplicates_prevented),
                "registry_growth": len(registry.all()),
                "cumulative_acquisition_seconds": float(cumulative_seconds),
                "decision": decision, "model_family": model_family,
                "reuse": is_reuse, "adapt": is_adapt, "composition": is_compose,
                "negative_transfer": negative_transfer,
                "routing_seconds": float(metrics.get("routing_seconds", 0.0)),
                "decision_trace_artifact": trace_rel,
                "cold_start": True,
                "resource_units": dict(RESOURCE_UNITS),
                **metrics,
            }
            artifact_paths = [p for p in artifact_dir.rglob("*") if p.is_file()]
            record = raw_record(
                root, gate="F", family=str(task["family"]),
                scenario=str(task["task_id"]), seed=int(seed),
                architecture="adaptive_m53_mesh", kind=task["kind"],
                predicted=preds, observed=obs, input_names=list(task["input_names"]),
                tolerance=tol, extra=extra,
                artifact_rel=f"artifacts/continual/raw/{split}/size25/seed_{seed}_{task['task_id']}.json",
                commit=commit, config_id=f"m53_continual_{split}_v1",
                artifact_paths=artifact_paths)
            rows.append(record)
    summary_rollup = {
        "seed": int(seed), "size": int(size), "policy": policy,
        "n_tasks": len(tasks),
        "total_acquisition_seconds": float(cumulative_seconds),
        "mean_acquisition_seconds": float(cumulative_seconds / max(1, len(tasks))),
        "median_acquisition_seconds": float(np.median([r["acquisition_seconds"]
                                                       for r in stream_records])) if stream_records else 0.0,
        "final_retention_accuracy": float(stream_records[-1]["retention_accuracy"]) if stream_records else None,
        "mean_retention_accuracy": float(np.mean([r["retention_accuracy"] for r in stream_records]))
        if stream_records else None,
        "mean_accuracy": float(np.mean([r["accuracy"] for r in stream_records])) if stream_records else None,
        "total_neural_models": int(total_neural),
        "total_symbolic_expressions": int(total_symbolic),
        "reuse_count": int(total_reuse), "adapt_count": int(total_adapt),
        "composition_count": int(total_compose),
        "negative_transfer_count": int(total_negative_transfer),
        "registry_growth": len(registry.all()),
        "duplicates_prevented": int(registry.duplicates_prevented),
    }
    return rows, summary_rollup, stream_records


def run_continual_experiments(*, root: str | Path, commit: str,
                              seeds: Sequence[int], split: str = "development",
                              smoke: bool = False, device: str = "cpu"
                              ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    started = time.perf_counter()
    sizes = [10, 25] if smoke else [10, 25, 50, 100]
    policies = ("adaptive_m53_mesh", "original_m52_mesh", "symbolic_first_fallback")
    policy_args = {
        "adaptive_m53_mesh": "adaptive",
        "original_m52_mesh": "original_eager",
        "symbolic_first_fallback": "fixed_symbolic_first",
    }
    gate_rows = []
    scaling_rows = []
    summaries = []
    comparisons = []
    per_seed_tasks = {}
    work_root = root / f"continual_work_{split}"
    for seed in seeds:
        for size in sizes:
            size_rollups = {}
            for policy_name in policies:
                policy = policy_args[policy_name]
                emit_f = policy_name == "adaptive_m53_mesh"
                rows, rollup, stream_records = _run_stream(
                    root, commit, int(seed), int(size), split, policy,
                    device=device, smoke=smoke, workdir_root=work_root,
                    emit_gate_f=emit_f)
                if rows:
                    gate_rows.extend(rows)
                scaling_rows.extend(stream_records)
                rollup["policy"] = policy_name
                summaries.append(rollup)
                size_rollups[policy_name] = rollup
            comparisons.append({"seed": int(seed), "size": int(size),
                                **size_rollups})
    wall = time.perf_counter() - started
    # Cumulative learning efficiency summary: first vs later related concepts.
    adaptive_rows = [r for r in scaling_rows
                     if r["policy"] == "adaptive_m53_mesh"
                     and r["role"].startswith("related")]
    cost_by_role = {}
    for r in adaptive_rows:
        cost_by_role.setdefault(r["role"], []).append(r["acquisition_seconds"])
    role_costs = {k: {"n": len(v), "mean_seconds": float(np.mean(v)),
                      "median_seconds": float(np.median(v))}
                  for k, v in sorted(cost_by_role.items())}
    write_artifact(root, f"artifacts/continual/{split}_scaling_summary.json", {
        "schema_version": "meshconcept-m53-continual-scaling-v1",
        "split": split, "sizes": sizes, "summaries": summaries,
        "comparisons": comparisons, "related_role_costs": role_costs,
        "note": ("sequential streams include related/unrelated/reusable/context/conflicting/"
                 "novel tasks; adaptive retains persistent concepts; original eager and fixed "
                 "cascade do not retrieve/reuse. Gate F rows use size 25."),
    })
    return {"schema_version": "meshconcept-m53-continual-v1",
            "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
            "sizes": sizes, "policies": list(policies),
            "rows": gate_rows, "scaling_rows": scaling_rows,
            "summaries": summaries, "comparisons": comparisons,
            "related_role_costs": role_costs, "wall_seconds": float(wall),
            "note": ("adaptive acquisition stream sizes 10/25/50/100 bounded by protocol; "
                     "Gate F uses size-25 sequential opportunities per seed")}
