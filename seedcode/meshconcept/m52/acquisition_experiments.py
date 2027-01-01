"""Independent autonomous acquisition / downstream reuse experiments (Gate C).

The learner receives only ``public_view(task)`` (train/dev rows and unlabeled test
inputs); the evaluator holds the test truth.  A fresh persistent registry/router is used
per scenario to register the selected concept and route the downstream task.
"""
from __future__ import annotations

import copy
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.routing_integration import UnifiedRouter
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from .baseline_registry import _fit_symbolic, _train_neural, _dev_accuracy
from .benchmark_families import (
    apply_observation_noise, family_a, family_b, family_c, family_d, public_view,
)
from .experiment_utils import raw_record, accuracy_from


def _prediction_values(concept, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    out = []
    for row in rows:
        pred = concept.predict(row)
        out.append(pred.get("y") if isinstance(pred, Mapping) else pred)
    return out


def _convert_symbolic(symbolic_model, public: Mapping[str, Any]):
    if symbolic_model.hypothesis is None:
        return None
    spec = copy.deepcopy(symbolic_model.hypothesis.spec)
    return SymbolicConcept(
        expression_kind="m4_hypothesis", expression_spec=spec,
        input_schema=public["input_schema"], output_schema=public["output_schema"])


def _acquire_one(public: Mapping[str, Any], *, seed: int, root: Path, workdir: Path,
                 commit: str):
    """Returns (accepted_concept, concept_id, model_family, artifact_files, artifact_rel)."""
    validation_rows = list(public.get("validation_rows") or public.get("dev_rows") or [])
    tolerance = float(public.get("tolerance", 0.05))
    categorical = public["kind"] == "categorical"
    threshold = 0.85 if categorical else 0.80
    chosen = None; model_family = None; training_info = {}
    # Candidate 1: symbolic discovery from public data.
    try:
        sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
        sym_val_acc = _dev_accuracy({"kind": public["kind"], "dev_rows": validation_rows,
                                     "tolerance": tolerance}, sym_model)
        if sym_model.hypothesis is not None and sym_val_acc >= threshold:
            converted = _convert_symbolic(sym_model, public)
            if converted is not None:
                # verify converted concept on validation rows
                preds = _prediction_values(converted, validation_rows)
                truth = [r["y"] for r in validation_rows]
                acc = accuracy_from(preds, truth, public["kind"], tolerance)
                if acc >= threshold:
                    chosen = converted; model_family = "symbolic"
                    training_info = {"candidate": "symbolic", "validation_accuracy": acc,
                                     "search_candidates": sym_info.get("candidates")}
    except Exception as exc:
        training_info["symbolic_error"] = str(exc)
    # Candidate 2: independently trained neural concept model.
    if chosen is None:
        try:
            neural, ninfo, _ = _train_neural(
                public, seed=seed, device="cpu", steps=260, hidden_dim=40,
                selection_rows=validation_rows)
            acc = _dev_accuracy({"kind": public["kind"], "dev_rows": validation_rows,
                                 "tolerance": tolerance}, neural)
            # Concatenate symbolic and neural failure evidence for transparency.
            training_info.update({"neural_validation_accuracy": acc,
                                  "neural_steps": ninfo.get("training_steps")})
            if acc >= threshold:
                chosen = neural; model_family = "neural"
                training_info["candidate"] = "neural"
                training_info["validation_accuracy"] = acc
        except Exception as exc:
            training_info["neural_error"] = str(exc)
    if chosen is None:
        return None, None, None, [], None, training_info
    # Register in a fresh persistent registry and route downstream execution.
    registry_root = workdir / "acquisition_registry"
    if registry_root.exists():
        shutil.rmtree(registry_root, ignore_errors=True)
    registry = UnifiedConceptRegistry(registry_root, device="cpu")
    record = registry.register(chosen, lifecycle_status="ACTIVE")
    router = UnifiedRouter(registry)
    router.register(record)
    # Persist registry metadata for auditability.
    registry.save()
    artifacts = [p for p in registry_root.rglob("*") if p.is_file()]
    artifact_rel = None
    for path in artifacts:
        if path.name in ("manifest.json", "model.json") and "v1" in str(path):
            artifact_rel = str(path.relative_to(root)).replace("\\", "/")
    if artifact_rel is None and artifacts:
        artifact_rel = str(sorted(artifacts)[0].relative_to(root)).replace("\\", "/")
    return chosen, record.concept_id, model_family, artifacts, artifact_rel, training_info


def _selected_tasks(seed: int, smoke: bool) -> list[dict[str, Any]]:
    fa = family_a(seed); fb = family_b(seed)
    if smoke:
        return [fa[5], fa[1]]
    cat_tasks = [fa[5], fa[0]]
    num_tasks = [fa[1], fa[2], fa[3], fb[0], fb[4]]
    return cat_tasks + num_tasks


def _control_tasks(seed: int, smoke: bool) -> list[dict[str, Any]]:
    tasks = [apply_observation_noise(t, seed) for t in family_d(seed)]
    if smoke:
        return [tasks[0], tasks[-1]]
    return tasks


def run_acquisition_experiments(*, root: str | Path, commit: str,
                                seeds: Sequence[int], smoke: bool = False,
                                device: str = "cpu") -> dict[str, Any]:
    root = Path(root)
    rows = []
    summaries = []
    workdir = root / "acquisition_work"
    for seed in seeds:
        # Re-seed task definitions so each paired seed gets distinct train/test samples.
        tasks = _selected_tasks(int(seed), smoke)
        controls = _control_tasks(int(seed), smoke)
        for task in tasks:
            public = public_view(task)
            work = workdir / f"seed_{seed}" / task["task_id"]
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
            row_started = time.perf_counter()
            concept, cid, family_model, artifacts, artifact_rel, info = _acquire_one(
                public, seed=int(seed), root=root, workdir=work, commit=commit)
            acquisition_seconds = float(time.perf_counter() - row_started)
            inference_started = time.perf_counter()
            test_inputs = task["test_inputs"]
            test_truth = task["test_truth"]
            half = max(1, len(test_inputs) // 2)
            acq_inputs = test_inputs[:half]; acq_truth = test_truth[:half]
            down_inputs = test_inputs[half:] or test_inputs[:1]
            down_truth = test_truth[half:] or test_truth[:1]
            if concept is not None:
                predicted = _prediction_values(concept, acq_inputs)
                downstream_predicted = _prediction_values(concept, down_inputs)
                # Verify routing retrieves the newly registered concept.
                router = UnifiedRouter(UnifiedConceptRegistry(work / "acquisition_registry"))
                router.rebuild_index()
                route = router.route({
                    "target_output": "y", "input_variables": list(task["input_names"]),
                    "example_observations": public["train_rows"][:3]})
                routed_correct = route.get("selected_concept_id") == cid
            else:
                # Abstained: prediction fallback is public majority/mean for scoring only.
                if task["kind"] == "categorical":
                    values = [int(r["y"]) for r in public["train_rows"]]
                    fallback = max(set(values), key=values.count) if values else 0
                else:
                    fallback = float(np.mean([float(r["y"]) for r in public["train_rows"]]))
                predicted = [fallback for _ in acq_inputs]
                downstream_predicted = [fallback for _ in down_inputs]
                routed_correct = False
            expected_abstain = task.get("expected_behavior") == "abstain"
            tol = float(task.get("tolerance", 0.05))
            inference_seconds = float(time.perf_counter() - inference_started)
            wall_seconds = max(acquisition_seconds + inference_seconds,
                               float(time.perf_counter() - row_started), 1e-6)
            record = raw_record(
                root, gate="C", family=("categorical" if task["kind"] == "categorical"
                                        else "numerical"),
                scenario=task["task_id"], seed=int(seed), architecture="mesh_full",
                kind=task["kind"], predicted=predicted, observed=acq_truth,
                input_names=task["input_names"], tolerance=tol,
                extra={
                    "accuracy": float(accuracy_from(predicted, acq_truth, task["kind"], tol)),
                    "expected_behavior": task.get("expected_behavior", "acquire"),
                    "identifiable": not expected_abstain,
                    "downstream_predictions": [
                        {"predicted": p, "observed": o,
                         "commitment_sequence": 2 * i + 1 + 1000,
                         "outcome_sequence": 2 * i + 2 + 1000,
                         "permitted_fields": list(task["input_names"]),
                         "input_fields": list(task["input_names"]),
                         "observed_fields": list(task["input_names"]) + ["y"],
                         "observation_source": "external"}
                        for i, (p, o) in enumerate(zip(downstream_predicted, down_truth))],
                    "accepted_model_artifact": artifact_rel,
                    "model_family": family_model,
                    "training_info": info,
                    "routed_correct": bool(routed_correct),
                    "acquisition_seconds": acquisition_seconds,
                    "inference_seconds": inference_seconds,
                    "wall_seconds": wall_seconds,
                },
                artifact_rel=f"artifacts/acquisition/raw/{task['task_id']}_seed_{seed}.json",
                commit=commit, config_id="acquisition_v1",
                artifact_paths=artifacts)
            rows.append(record)
            summaries.append({"seed": int(seed), "task_id": task["task_id"],
                              "kind": task["kind"], "model_family": family_model,
                              "acquired": concept is not None,
                              "accuracy": float(record["accuracy"]),
                              "routed_correct": bool(routed_correct)})
        # Negative controls: evaluator truth says abstain; learner sees only public data.
        for task in controls:
            if task.get("expected_behavior") != "abstain":
                continue
            public = public_view(task)
            work = workdir / f"seed_{seed}_controls" / task["task_id"]
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
            row_started = time.perf_counter()
            concept, cid, family_model, artifacts, artifact_rel, info = _acquire_one(
                public, seed=int(seed) + 3, root=root, workdir=work, commit=commit)
            acquisition_seconds = float(time.perf_counter() - row_started)
            inference_started = time.perf_counter()
            half = max(1, len(task["test_inputs"]) // 2)
            acq_inputs = task["test_inputs"][:half]; acq_truth = task["test_truth"][:half]
            down_inputs = task["test_inputs"][half:] or task["test_inputs"][:1]
            down_truth = task["test_truth"][half:] or task["test_truth"][:1]
            if concept is not None:
                predicted = _prediction_values(concept, acq_inputs)
                downstream_predicted = _prediction_values(concept, down_inputs)
            else:
                if task["kind"] == "categorical":
                    values = [int(r["y"]) for r in public["train_rows"]]
                    fallback = max(set(values), key=values.count) if values else 0
                else:
                    fallback = float(np.mean([float(r["y"]) for r in public["train_rows"]]))
                predicted = [fallback for _ in acq_inputs]
                downstream_predicted = [fallback for _ in down_inputs]
            tol = float(task.get("tolerance", 0.05))
            inference_seconds = float(time.perf_counter() - inference_started)
            wall_seconds = max(acquisition_seconds + inference_seconds,
                               float(time.perf_counter() - row_started), 1e-6)
            record = raw_record(
                root, gate="C", family=("categorical_negative_control"
                                        if task["kind"] == "categorical"
                                        else "numerical_negative_control"),
                scenario=task["task_id"], seed=int(seed), architecture="mesh_full",
                kind=task["kind"], predicted=predicted, observed=acq_truth,
                input_names=task["input_names"], tolerance=tol,
                extra={
                    "accuracy": float(accuracy_from(predicted, acq_truth, task["kind"], tol)),
                    "expected_behavior": "abstain",
                    "identifiable": False,
                    "downstream_predictions": [
                        {"predicted": p, "observed": o,
                         "commitment_sequence": 2 * i + 1 + 1000,
                         "outcome_sequence": 2 * i + 2 + 1000,
                         "permitted_fields": list(task["input_names"]),
                         "input_fields": list(task["input_names"]),
                         "observed_fields": list(task["input_names"]) + ["y"],
                         "observation_source": "external"}
                        for i, (p, o) in enumerate(zip(downstream_predicted, down_truth))],
                    "accepted_model_artifact": artifact_rel,
                    "model_family": family_model,
                    "training_info": info,
                    "acquisition_seconds": acquisition_seconds,
                    "inference_seconds": inference_seconds,
                    "wall_seconds": wall_seconds,
                },
                artifact_rel=f"artifacts/acquisition/raw/control_{task['task_id']}_seed_{seed}.json",
                commit=commit, config_id="acquisition_control_v1",
                artifact_paths=artifacts)
            rows.append(record)
            summaries.append({"seed": int(seed), "task_id": task["task_id"],
                              "kind": task["kind"], "model_family": family_model,
                              "acquired": concept is not None,
                              "expected_abstain": True})
    return {"schema_version": "meshconcept-m52-acquisition-v1",
            "smoke": bool(smoke), "seeds": list(seeds), "rows": rows,
            "summaries": summaries,
            "note": ("learner receives only public task view; evaluator holds test truth "
                     "and independently derives accuracy and downstream reuse")}
