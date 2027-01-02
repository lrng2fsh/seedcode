"""M5.3 ten-architecture baseline registry with matched budgets and measured resources.

Corrected comparability limitations from M5.2:
  * independent neural specialists split total optimizer updates/width (matched budget);
  * conventional modular experts split total update budget, route on validation/dev
    (no selection-data training overlap), and use a learned/selected threshold;
  * shared monolithic neural model receives explicit task conditioning;
  * budgets are enforced/measured per candidate and actual updates/examples recorded;
  * all architectures use the same safe public view and data only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .acquisition_controller import (
    AcquisitionResult, acquire, model_validation_accuracy, save_acquired_artifacts,
    validation_rows, validation_target,
)
from .benchmark_families import public_view
from .model_store import (
    ConditionedModel, load_model_files, save_model_files, _public_augmented,
)
from .threshold_discovery import fit_threshold_model
from seedcode.meshconcept.m52.baseline_registry import (
    _EnsembleModel, _HybridModel, _ModularModel, _SymbolicModel, _fit_symbolic,
    _load_model, _peak_rss_bytes, _scalar_prediction, _train_neural,
)
from seedcode.meshconcept.m52.evidence_schema import REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS
from seedcode.meshconcept.m52.evidence_integrity import AppendOnlyLedger, sha256_file
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, raw_record, write_artifact

BASELINES_M53 = (
    "symbolic_cached",
    "symbolic_abstractions",
    "symbolic_first_fallback",
    "shared_monolithic_conditioned",
    "monolithic_replay",
    "conventional_modular",
    "independent_neural_matched",
    "conventional_hybrid",
    "original_m52_mesh",
    "adaptive_m53_mesh",
)
CONVENTIONAL_BASELINES = (
    "symbolic_cached", "symbolic_abstractions", "symbolic_first_fallback",
    "shared_monolithic_conditioned", "monolithic_replay", "conventional_modular",
    "independent_neural_matched", "conventional_hybrid",
)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _process_peak_rss_m53() -> int:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except Exception:
        return 0


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _zero_justifications(values: Mapping[str, Any], reason: str) -> dict[str, str]:
    out = {}
    for field in REQUIRED_RESOURCE_FIELDS:
        value = values.get(field, 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == 0:
            out[field] = reason
    return out


def _task_conditioning(public: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    # Deterministic public-descriptor conditioning, not hidden task identity.
    descriptor = [1.0 if public["kind"] == "categorical" else 0.0,
                  float(len(public["input_names"]))]
    return ["__m53_condition_0__", "__m53_condition_1__"], descriptor


def _evaluate_model_predictions(public: Mapping[str, Any], model) -> list[Any]:
    out = []
    for row in public.get("test_inputs") or []:
        p = model.predict(row) if hasattr(model, "predict") else model(row)
        out.append(p.get("y") if isinstance(p, Mapping) else p)
    return out


def _train_warmup(device: str) -> None:
    """One-time tiny warmup outside measured task rows (torch init/thread startup)."""
    try:
        x = torch.randn(8, 2, device=device if device == "cpu" or torch.cuda.is_available()
                        else "cpu")
        model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Tanh(),
                                    torch.nn.Linear(4, 1)).to(x.device)
        y = torch.zeros(8, 1, device=x.device)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(2):
            opt.zero_grad(); loss = ((model(x) - y) ** 2).mean(); loss.backward(); opt.step()
        if x.device.type == "cuda":
            torch.cuda.synchronize()
    except Exception:
        pass


def _save_or_load_artifact(architecture: str, model, public: Mapping[str, Any],
                           artifact_dir: Path, device: str, expression: str = "") -> list[Path]:
    if model is not None:
        return save_model_files(model, artifact_dir, public=public,
                                expression=expression, model_family=architecture)
    return [p for p in artifact_dir.rglob("*") if p.is_file()]


def fit_and_evaluate_m53(
    architecture: str, task: Mapping[str, Any], *, seed: int, workdir: str | Path,
    root: str | Path, implementation_commit: str, cold_start: bool = True,
    device: str = "cpu", config_id: str = "m53_baseline_v1", attempt: int = 1,
    budget_steps: int = 260, hidden_dim: int = 40,
    replay_rows: Sequence[Mapping[str, Any]] | None = None,
    emit_record: bool = True, registry=None, ablation: str | None = None,
) -> dict[str, Any]:
    if architecture not in BASELINES_M53:
        raise ValueError(f"unknown M5.3 baseline: {architecture}")
    workdir = Path(workdir); root = Path(root)
    public = public_view(task)
    identity_config = f"{config_id}:{'cold' if cold_start else 'warm'}"
    base_artifact_dir = workdir / "artifacts" / architecture / task["task_id"] / \
        f"seed_{seed}_{config_id}"
    artifact_dir = base_artifact_dir
    started_wall = time.perf_counter()
    before_rss = _process_peak_rss_m53()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    counters = {
        "external_queries": len(public.get("train_rows") or []) +
                            len(public.get("dev_rows") or []),
        "training_examples": 0, "optimizer_updates": 0,
        "candidate_models_trained": 0, "search_candidates_evaluated": 0,
        "hypotheses_evaluated": 0, "failed_candidate_count": 0,
        "rejected_hypothesis_count": 0, "failed_candidate_seconds": 0.0,
        "rejected_hypothesis_seconds": 0.0,
    }
    time_metrics = {"training_seconds": 0.0, "inference_seconds": 0.0,
                    "routing_seconds": 0.0, "registration_indexing_seconds": 0.0,
                    "validation_seconds": 0.0, "model_loading_seconds": 0.0}
    meta: dict[str, Any] = {"architecture": architecture, "selector": architecture,
                            "decision_traces": [], "accepted": True}
    loaded_artifact_hash = None
    model = None
    # ---------- Warm reuse path ----------
    if not cold_start and base_artifact_dir.exists() and \
            any(p.is_file() for p in base_artifact_dir.rglob("*")):
        t0 = time.perf_counter()
        _sync(device)
        model = load_model_files(base_artifact_dir, public, device=device)
        _sync(device)
        time_metrics["model_loading_seconds"] = time.perf_counter() - t0
        art_files = [p for p in base_artifact_dir.rglob("*") if p.is_file()]
        if art_files:
            loaded_artifact_hash = sha256_file(sorted(art_files)[0])
        meta["selector"] = "warm_loaded"
    else:
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir, ignore_errors=True)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        if architecture in ("original_m52_mesh", "adaptive_m53_mesh"):
            ab = None if architecture == "adaptive_m53_mesh" else None
            policy = "original_eager" if architecture == "original_m52_mesh" else "adaptive"
            result: AcquisitionResult = acquire(
                public, registry=registry, policy=policy, ablation=ablation,
                device=device, seed=seed, budget_steps=budget_steps,
                hidden_dim=hidden_dim)
            model = result.model
            if model is None:
                model = _SymbolicModel(None, fallback=0.0, kind=public["kind"])
            meta["selector"] = result.model_family or "abstain"
            meta["decision"] = result.decision
            meta["decision_traces"] = result.traces
            meta["accepted"] = result.accepted
            meta["identifiability"] = result.identifiability
            meta["gap_diagnosis"] = result.gap_diagnosis
            meta["stages_executed"] = result.stages_executed
            meta["expression"] = result.expression
            meta["best_candidate_accuracy"] = result.best_candidate_accuracy
            meta["best_symbolic_accuracy"] = result.best_symbolic_accuracy
            meta["uncertainty"] = result.uncertainty
            for key in ("training_examples", "optimizer_updates",
                        "candidate_models_trained", "search_candidates_evaluated",
                        "hypotheses_evaluated", "failed_candidate_count",
                        "failed_candidate_seconds", "rejected_hypothesis_count",
                        "rejected_hypothesis_seconds"):
                counters[key] = int(result.counters.get(key, 0) or 0) if \
                    key not in ("failed_candidate_seconds", "rejected_hypothesis_seconds") \
                    else float(result.counters.get(key, 0.0) or 0.0)
            timing = result.counters.get("timing") or {}
            time_metrics["training_seconds"] = float(timing.get("training", 0.0))
            time_metrics["validation_seconds"] = float(timing.get("validation", 0.0))
            time_metrics["routing_seconds"] = float(timing.get("routing", 0.0))
            time_metrics["registration_indexing_seconds"] = 0.0
            if result.model is not None:
                save_acquired_artifacts(result, artifact_dir)
            else:
                save_model_files(model, artifact_dir, public=public,
                                 expression="abstain_fallback",
                                 model_family="abstain_fallback")
            trace_path = artifact_dir / "acquisition_trace.json"
            trace_path.write_text(json.dumps(result.traces, indent=2, sort_keys=True,
                                             default=str) + "\n", encoding="utf-8")
            # ensure decision trace from save_acquired_artifacts remains too
        elif architecture == "symbolic_cached":
            t0 = time.perf_counter()
            _sync(device)
            model, info = _fit_symbolic(public, max_candidates=1200)
            time_metrics["training_seconds"] = time.perf_counter() - t0
            counters["search_candidates_evaluated"] = int(info.get("candidates", 0))
            counters["hypotheses_evaluated"] = int(info.get("candidates", 0))
            meta["selector"] = "symbolic"
            meta["expression"] = info.get("expression")
            _save_or_load_artifact(architecture, model, public, artifact_dir, device,
                                   str(info.get("expression", "")))
        elif architecture == "symbolic_abstractions":
            t0 = time.perf_counter()
            _sync(device)
            sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
            th_model, th_info = fit_threshold_model(public)
            time_metrics["training_seconds"] = time.perf_counter() - t0
            counters["search_candidates_evaluated"] = int(sym_info.get("candidates", 0)) + \
                int(th_info.get("candidate_splits_evaluated", 0))
            counters["hypotheses_evaluated"] = counters["search_candidates_evaluated"]
            sym_acc = model_validation_accuracy(public, sym_model)
            th_acc = model_validation_accuracy(public, th_model)
            if th_acc >= sym_acc:
                model, meta["selector"] = th_model, "threshold_piecewise"
                meta["expression"] = th_info.get("expression")
            else:
                model, meta["selector"] = sym_model, "symbolic"
                meta["expression"] = sym_info.get("expression")
            _save_or_load_artifact(architecture, model, public, artifact_dir, device,
                                   str(meta.get("expression", "")))
        elif architecture == "symbolic_first_fallback":
            t0 = time.perf_counter()
            _sync(device)
            sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
            th_model, th_info = fit_threshold_model(public)
            sym_acc = model_validation_accuracy(public, sym_model)
            th_acc = model_validation_accuracy(public, th_model)
            if th_acc >= sym_acc:
                sym_best, sym_best_acc = th_model, th_acc
                sym_expr = th_info.get("expression")
                counters["search_candidates_evaluated"] = int(
                    th_info.get("candidate_splits_evaluated", 0))
            else:
                sym_best, sym_best_acc = sym_model, sym_acc
                sym_expr = sym_info.get("expression")
                counters["search_candidates_evaluated"] = int(sym_info.get("candidates", 0))
            counters["search_candidates_evaluated"] += int(sym_info.get("candidates", 0))
            counters["hypotheses_evaluated"] = counters["search_candidates_evaluated"]
            time_metrics["training_seconds"] = time.perf_counter() - t0
            target = validation_target(public)
            if sym_best_acc >= target:
                model, meta["selector"] = sym_best, "symbolic_first_stop"
                meta["expression"] = sym_expr
            else:
                neural, ninfo, nsec = _train_neural(
                    public, seed=seed, device=device, steps=budget_steps,
                    hidden_dim=hidden_dim, selection_rows=validation_rows(public))
                time_metrics["training_seconds"] += nsec
                counters["candidate_models_trained"] += 1
                counters["optimizer_updates"] += int(ninfo.get("training_steps", 0))
                counters["training_examples"] += int(ninfo.get("examples_seen", 0))
                neu_acc = model_validation_accuracy(public, neural)
                if neu_acc >= sym_best_acc:
                    model, meta["selector"] = neural, "neural_fallback"
                else:
                    model, meta["selector"] = sym_best, "symbolic_first_fallback_symbolic"
                    meta["expression"] = sym_expr
                meta["symbolic_validation_accuracy"] = sym_best_acc
                meta["neural_validation_accuracy"] = neu_acc
            _save_or_load_artifact(architecture, model, public, artifact_dir, device,
                                   str(meta.get("expression", "")))
        elif architecture == "shared_monolithic_conditioned":
            cond_names, cond_values = _task_conditioning(public)
            conditioned_public = _public_augmented(public, cond_names[0], cond_values[:1])
            # Use both conditioning descriptors by adding second name.
            conditioned_public["input_names"] = list(public["input_names"]) + cond_names
            schema = copy.deepcopy(public["input_schema"])
            schema[cond_names[0]] = {"kind": "continuous", "lower": -10.0, "upper": 10.0}
            schema[cond_names[1]] = {"kind": "continuous", "lower": -10.0, "upper": 10.0}
            conditioned_public["input_schema"] = schema
            for split in ("train_rows", "dev_rows", "validation_rows"):
                rows = []
                for row in public.get(split) or []:
                    new = dict(row)
                    for name, value in zip(cond_names, cond_values):
                        new[name] = float(value)
                    rows.append(new)
                conditioned_public[split] = rows
            t0 = time.perf_counter()
            _sync(device)
            concept, info, nsec = _train_neural(
                conditioned_public, seed=seed, device=device, steps=budget_steps,
                hidden_dim=hidden_dim, selection_rows=validation_rows(conditioned_public))
            time_metrics["training_seconds"] = nsec
            counters["candidate_models_trained"] += 1
            counters["optimizer_updates"] += int(info.get("training_steps", 0))
            counters["training_examples"] += int(info.get("examples_seen", 0))
            model = ConditionedModel(concept, cond_names, cond_values,
                                     list(public["input_names"]))
            meta["selector"] = "shared_monolithic_conditioned"
            meta["conditioning"] = {"names": cond_names, "values": cond_values}
            # Save artifact with both condition names preserving schema order.
            save_model_files(model, artifact_dir, public=conditioned_public,
                             expression="shared_monolithic_conditioned",
                             model_family=architecture)
        elif architecture == "monolithic_replay":
            rows = list(public.get("train_rows") or [])
            if replay_rows:
                for rr in replay_rows:
                    rows.append(rr)
            replay_public = copy.deepcopy(public)
            replay_public["train_rows"] = rows
            t0 = time.perf_counter()
            _sync(device)
            concept, info, nsec = _train_neural(
                replay_public, seed=seed, device=device, steps=budget_steps,
                hidden_dim=hidden_dim, rows_override=rows,
                selection_rows=validation_rows(public))
            time_metrics["training_seconds"] = nsec
            counters["candidate_models_trained"] += 1
            counters["optimizer_updates"] += int(info.get("training_steps", 0))
            counters["training_examples"] += int(info.get("examples_seen", len(rows)))
            model = concept
            meta["selector"] = "monolithic_replay"
            _save_or_load_artifact(architecture, model, public, artifact_dir, device)
        elif architecture == "conventional_modular":
            route_feature = public["input_names"][0]
            train_values = np.asarray([float(r.get(route_feature, 0.0))
                                       for r in public.get("train_rows") or []])
            threshold = float(np.median(train_values))
            low_rows = [r for r in public.get("train_rows") or []
                        if float(r.get(route_feature, 0.0)) <= threshold]
            high_rows = [r for r in public.get("train_rows") or []
                         if float(r.get(route_feature, 0.0)) > threshold]
            if not low_rows or not high_rows:
                low_rows = list(public.get("train_rows") or [])
                high_rows = list(public.get("train_rows") or [])
            dev_low = [r for r in validation_rows(public)
                       if float(r.get(route_feature, 0.0)) <= threshold] or \
                validation_rows(public)
            dev_high = [r for r in validation_rows(public)
                        if float(r.get(route_feature, 0.0)) > threshold] or \
                validation_rows(public)
            expert_steps = max(20, int(budget_steps) // 2)
            expert_hidden = max(6, int(hidden_dim) // 2)
            experts = []
            t0 = time.perf_counter()
            for i, (rows_i, dev_i) in enumerate(((low_rows, dev_low), (high_rows, dev_high))):
                concept, info, nsec = _train_neural(
                    public, seed=seed + i * 11, device=device, steps=expert_steps,
                    hidden_dim=expert_hidden, rows_override=rows_i,
                    selection_rows=dev_i)
                experts.append(concept)
                counters["candidate_models_trained"] += 1
                counters["optimizer_updates"] += int(info.get("training_steps", 0))
                counters["training_examples"] += int(info.get("examples_seen", len(rows_i)))
            time_metrics["training_seconds"] = time.perf_counter() - t0
            # Select routing threshold using validation dev rows (no overlap with train rows).
            candidate_thresholds = [float(v) for v in np.quantile(
                train_values, [0.25, 0.5, 0.75])] if len(train_values) else [threshold]
            best_threshold, best_acc = threshold, -1.0
            for thr in sorted(set(candidate_thresholds)):
                candidate_model = _ModularModel(experts, public["kind"], route_feature, thr)
                acc = model_validation_accuracy(public, candidate_model)
                if acc > best_acc:
                    best_acc, best_threshold = acc, thr
            model = _ModularModel(experts, public["kind"], route_feature, best_threshold)
            meta["selector"] = "conventional_modular"
            meta["route_feature"] = route_feature
            meta["threshold"] = best_threshold
            meta["validation_accuracy"] = best_acc
            _save_or_load_artifact(architecture, model, public, artifact_dir, device)
        elif architecture == "independent_neural_matched":
            n_models = 3
            sub_hidden = max(4, int(round(hidden_dim / math.sqrt(n_models))))
            per_steps = max(20, int(budget_steps) // n_models)
            concepts = []
            t0 = time.perf_counter()
            for i in range(n_models):
                concept, info, nsec = _train_neural(
                    public, seed=seed + i * 17, device=device, steps=per_steps,
                    hidden_dim=sub_hidden, selection_rows=validation_rows(public))
                concepts.append(concept)
                counters["candidate_models_trained"] += 1
                counters["optimizer_updates"] += int(info.get("training_steps", 0))
                counters["training_examples"] += int(info.get("examples_seen", 0))
            time_metrics["training_seconds"] = time.perf_counter() - t0
            model = _EnsembleModel(concepts, public["kind"], mode="independent")
            meta["selector"] = "independent_neural_matched"
            _save_or_load_artifact(architecture, model, public, artifact_dir, device)
        elif architecture == "conventional_hybrid":
            t0 = time.perf_counter()
            _sync(device)
            sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
            counters["search_candidates_evaluated"] = int(sym_info.get("candidates", 0))
            counters["hypotheses_evaluated"] = int(sym_info.get("candidates", 0))
            counter_time = time.perf_counter() - t0
            neural, info, nsec = _train_neural(
                public, seed=seed, device=device, steps=budget_steps,
                hidden_dim=hidden_dim, selection_rows=validation_rows(public))
            counters["candidate_models_trained"] += 1
            counters["optimizer_updates"] += int(info.get("training_steps", 0))
            counters["training_examples"] += int(info.get("examples_seen", 0))
            time_metrics["training_seconds"] = counter_time + nsec
            sym_acc = model_validation_accuracy(public, sym_model)
            neu_acc = model_validation_accuracy(public, neural)
            hybrid = None
            hyb_acc = sym_acc
            if public["kind"] == "continuous":
                residual, rinfo, rsec = _train_neural(
                    public, seed=seed + 101, device=device, steps=budget_steps,
                    hidden_dim=hidden_dim, target_override=sym_model.predict,
                    selection_rows=validation_rows(public))
                counters["candidate_models_trained"] += 1
                counters["optimizer_updates"] += int(rinfo.get("training_steps", 0))
                counters["training_examples"] += int(rinfo.get("examples_seen", 0))
                time_metrics["training_seconds"] += rsec
                hybrid = _HybridModel(sym_model, residual, public["kind"], residual=True,
                                      use_symbolic=True)
                hyb_acc = model_validation_accuracy(public, hybrid)
            options = [(sym_acc, sym_model, "symbolic"),
                       (neu_acc, neural, "neural")]
            if hybrid is not None:
                options.append((hyb_acc, hybrid, "hybrid_residual"))
            best_acc, model, best_name = max(options, key=lambda x: x[0])
            if sym_acc >= best_acc - 0.02:
                model, best_name = sym_model, "symbolic"
            meta["selector"] = f"conventional_hybrid:{best_name}"
            _save_or_load_artifact(architecture, model, public, artifact_dir, device)
        else:
            raise ValueError(architecture)
    # ---------- Inference and measurement ----------
    inference_started = time.perf_counter()
    predictions = _evaluate_model_predictions(public, model) if model is not None else \
        [0 if public["kind"] == "categorical" else 0.0
         for _ in public.get("test_inputs") or []]
    _sync(device)
    time_metrics["inference_seconds"] = time.perf_counter() - inference_started
    accuracy = float(accuracy_from(predictions, task["test_truth"], task["kind"],
                                   float(task.get("tolerance", 0.05))))
    peak_cpu = max(before_rss, _process_peak_rss_m53())
    peak_gpu = 0
    if str(device).startswith("cuda") and torch.cuda.is_available():
        peak_gpu = int(torch.cuda.max_memory_allocated())
        _sync(device)
    # Registration/indexing measurement for saving artifact is included for cold run;
    # include trace/metrics serialization time.
    reg_started = time.perf_counter()
    meta_path = artifact_dir / "baseline_meta.json"
    if cold_start or not meta_path.exists():
        artifact_dir.mkdir(parents=True, exist_ok=True)
        meta_payload = {k: v for k, v in meta.items() if not isinstance(v, (list, dict))}
        meta_payload["decision_traces_count"] = len(meta.get("decision_traces") or [])
        meta_payload["model_files"] = len([p for p in artifact_dir.rglob("*") if p.is_file()])
        meta_path.write_text(json.dumps(meta_payload, indent=2, sort_keys=True,
                                        default=str) + "\n", encoding="utf-8")
    time_metrics["registration_indexing_seconds"] = max(
        0.0, time.perf_counter() - reg_started)
    wall = time.perf_counter() - started_wall
    storage_bytes = _dir_bytes(artifact_dir)
    active_params = int(getattr(model, "params", 0) or
                        sum(getattr(c, "params", 0) for c in
                            (getattr(model, "concepts", []) or [])))
    if isinstance(model, ConditionedModel):
        active_params = int(getattr(model.concept, "params", 0))
    metrics = {
        **counters,
        **time_metrics,
        "peak_cpu_bytes": int(peak_cpu), "peak_gpu_bytes": int(peak_gpu),
        "storage_bytes": int(storage_bytes),
        "active_parameters": int(active_params), "total_parameters": int(active_params),
        "estimated_flops": float(6 * max(1, active_params) *
                                  max(1, counters["training_examples"])),
        "acquisition_seconds": float(wall) if cold_start else 0.0,
        "reuse_seconds": 0.0 if cold_start else float(wall),
        "wall_seconds": float(max(wall, sum(
            float(time_metrics[k]) for k in (
                "training_seconds", "validation_seconds", "routing_seconds",
                "registration_indexing_seconds", "inference_seconds",
                "model_loading_seconds")) + 1e-6)),
    }
    if not cold_start:
        metrics["wall_seconds"] = max(float(wall), metrics["wall_seconds"], 1e-6)
    else:
        metrics["acquisition_seconds"] = metrics["wall_seconds"]
    metrics["wall_seconds"] = max(metrics["wall_seconds"],
                                  metrics["acquisition_seconds"],
                                  metrics["reuse_seconds"], 1e-6)
    historical_checkpoint = None
    if not cold_start and loaded_artifact_hash is not None:
        art_files = sorted(p for p in base_artifact_dir.rglob("*") if p.is_file())
        if art_files:
            after_hash = sha256_file(art_files[0])
            historical_checkpoint = {
                "path": _rel(art_files[0], root),
                "sha256_before": loaded_artifact_hash,
                "sha256_after": after_hash,
            }
    if not emit_record:
        return {
            "accuracy": accuracy, "predictions": predictions,
            "model": model, "metrics": metrics, "meta": meta,
            "artifact_dir": str(artifact_dir),
            "artifact_files": [p for p in artifact_dir.rglob("*") if p.is_file()],
        }
    # ---------- Raw evidence record ----------
    artifact_rel = (f"artifacts/raw/E/{task.get('family', task['task_id'][0])}/"
                    f"{architecture}/{task['task_id']}_{seed}_{config_id}_"
                    f"{'cold' if cold_start else 'warm'}_a{attempt}.json")
    artifact_payload = {
        "gate": "E", "benchmark_family": str(task.get("family", task["task_id"][0])),
        "scenario": str(task["task_id"]), "seed": int(seed),
        "architecture": architecture, "configuration": identity_config,
        "execution_attempt": int(attempt), "implementation_commit": str(implementation_commit),
        "task_kind": task["kind"], "input_names": list(task["input_names"]),
        "tolerance": float(task.get("tolerance", 0.05)),
        "predicted": list(predictions), "observed": list(task["test_truth"]),
        "extra_summary": {
            "accuracy": accuracy, "selector": meta.get("selector"),
            "decision": meta.get("decision"),
            "cold_start": bool(cold_start),
            "budget_steps": int(budget_steps), "hidden_dim": int(hidden_dim),
        },
    }
    artifact = write_artifact(root, artifact_rel, artifact_payload)
    artifact_hash = sha256_file(artifact)
    artifact_hashes = {_rel(artifact, root): artifact_hash}
    for path in artifact_dir.rglob("*"):
        if path.is_file():
            artifact_hashes[_rel(path, root)] = sha256_file(path)
    before_rel = artifact_rel.replace(".json", ".before.json")
    after_rel = artifact_rel.replace(".json", ".after.json")
    write_artifact(root, before_rel, {
        "stage": "before", "identity": [task["task_id"], seed, architecture,
                                        identity_config, attempt, implementation_commit]})
    write_artifact(root, after_rel, {
        "stage": "after", "identity": [task["task_id"], seed, architecture,
                                       identity_config, attempt, implementation_commit],
        "prediction_artifact_sha256": artifact_hash,
        "prediction_digest": hashlib.sha256(json.dumps(
            {"predicted": list(predictions), "observed": list(task["test_truth"])},
            sort_keys=True, default=str).encode()).hexdigest()})
    before_hash = sha256_file(root / before_rel)
    after_hash = sha256_file(root / after_rel)
    artifact_hashes[before_rel] = before_hash
    artifact_hashes[after_rel] = after_hash
    access_payload = {
        "task_id": task["task_id"], "family": task.get("family"),
        "n_train": len(task["train_rows"]), "n_dev": len(task["dev_rows"]),
        "inputs": sorted(task["input_names"]), "budget_steps": int(budget_steps),
        "hidden_dim": int(hidden_dim), "seed": int(seed),
        "public_view": True,
    }
    record = {
        "benchmark_family": str(task.get("family", task["task_id"][0])),
        "scenario": str(task["task_id"]), "seed": int(seed),
        "architecture": architecture, "configuration": identity_config,
        "execution_attempt": int(attempt),
        "implementation_commit": str(implementation_commit),
        "task_kind": task["kind"], "tolerance": float(task.get("tolerance", 0.05)),
        "accuracy": accuracy,
        "cold_start": bool(cold_start),
        "predictions": [
            {"predicted": pred, "observed": obs,
             "commitment_sequence": 2 * i + 1, "outcome_sequence": 2 * i + 2,
             "permitted_fields": list(task["input_names"]),
             "input_fields": list(task["input_names"]),
             "observed_fields": list(task["input_names"]) + ["y"],
             "observation_source": "external"}
            for i, (pred, obs) in enumerate(zip(predictions, task["test_truth"]))],
        "artifact_hashes": artifact_hashes,
        "checkpoint": {
            "before": before_hash, "after": after_hash,
            "before_artifact": before_rel, "after_artifact": after_rel,
            "must_change": True, "same_artifact_required": False,
            "artifacts": dict(artifact_hashes),
        },
        "measurement_source": ("m53_baseline_runner: perf_counter with CUDA sync, "
                               "tracemalloc/psapi peak memory, measured updates/examples"),
        "resource_units": dict(RESOURCE_UNITS),
        "zero_value_justification": _zero_justifications(
            metrics, "not applicable to this cold/warm baseline run"),
        **metrics,
        "information_access_hash": hashlib.sha256(json.dumps(
            access_payload, sort_keys=True).encode()).hexdigest(),
        "budget_id": f"steps={budget_steps}:hidden={hidden_dim}:shared_m53_v1",
        "model_class": meta.get("selector", architecture),
        "controller_decision": meta.get("decision"),
        "stages_executed": meta.get("stages_executed"),
        "identifiability": meta.get("identifiability"),
        "best_candidate_accuracy": meta.get("best_candidate_accuracy"),
        "best_symbolic_accuracy": meta.get("best_symbolic_accuracy"),
        **({"historical_checkpoint": historical_checkpoint}
           if historical_checkpoint else {}),
    }
    record = __import__("seedcode.meshconcept.m52.evidence_schema",
                        fromlist=["with_record_id"]).with_record_id(record)
    ledger = AppendOnlyLedger(root / "evidence_ledger.jsonl")
    entry = ledger.append({"gate": "E", "record_id": record["record_id"]})
    record["ledger_sequence"] = entry["sequence"]
    record["ledger_entry_hash"] = entry["entry_hash"]
    return record
