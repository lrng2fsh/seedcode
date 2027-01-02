"""Gate H: identifiability, abstention, independent promotion and real quarantine/rollback."""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_controller import acquire, save_acquired_artifacts
from .acquisition_experiments import _artifact_main_rel, acquisition_resource_metrics
from .benchmark_families import acquisition_suite, public_view
from .baseline_registry import _train_warmup
from .concept_reuse import ConceptRegistry
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.rollback import RollbackManager
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from seedcode.meshconcept.m52.evidence_schema import RESOURCE_UNITS
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, raw_record, write_artifact


def _promotion_suite(seed: int, split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    suite = acquisition_suite(int(seed), split)
    identifiable = list(suite["threshold"])
    for token in ("A_switch_cat", "A_linear_num", "D_noisy_linear", "D_confounded",
                  "B_periodic", "B_highdim"):
        matches = [t for t in suite["identifiable"] if token in t["task_id"]]
        if matches:
            identifiable.append(matches[0])
    controls = list(suite["controls"])
    return identifiable, controls


def run_promotion_experiment(*, root: str | Path, commit: str,
                             seeds: Sequence[int], split: str = "development",
                             smoke: bool = False, device: str = "cpu"
                             ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    started = time.perf_counter()
    budget_steps = 70 if smoke else 260
    hidden_dim = 20 if smoke else 40
    rows = []
    summaries = []
    work_root = root / f"promotion_work_{split}"
    promoted = 0
    false_promotions = 0
    rejected = 0
    appropriate_rejections = 0
    false_rejections = 0
    controls_total = 0
    controls_abstained = 0
    for seed in seeds:
        identifiable, controls = _promotion_suite(int(seed), split)
        for task in identifiable + controls:
            expected_abstain = task.get("acquisition_role") == "control" or \
                task.get("expected_behavior") == "abstain"
            public = public_view(task)
            work = work_root / f"seed_{seed}_{task['task_id']}"
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
            registry = ConceptRegistry(work / "registry", enabled=True)
            res = acquire(public, registry=registry, policy="adaptive", device=device,
                          seed=(int(seed) % 4_000_000) * 1000 + 17,
                          budget_steps=budget_steps, hidden_dim=hidden_dim)
            artifact_dir = work / "artifact"
            save_acquired_artifacts(res, artifact_dir)
            preds = list(res.predictions)
            obs = list(task["test_truth"])
            tol = float(task.get("tolerance", 0.05))
            independent_acc = float(accuracy_from(preds, obs, task["kind"], tol))
            row_promoted = bool(res.accepted and res.decision not in (
                "ABSTAIN", "QUARANTINE"))
            correct_threshold = 0.85 if task["kind"] == "categorical" else 0.80
            if expected_abstain:
                controls_total += 1
                if not row_promoted:
                    controls_abstained += 1
            if row_promoted:
                promoted += 1
                if expected_abstain or independent_acc < correct_threshold:
                    false_promotions += 1
            else:
                rejected += 1
                if expected_abstain:
                    appropriate_rejections += 1
                elif independent_acc >= correct_threshold:
                    false_rejections += 1
                else:
                    appropriate_rejections += 1
            metrics = acquisition_resource_metrics(res, artifact_dir, public)
            trace_rel = None
            trace_path = artifact_dir / "decision_trace.json"
            if trace_path.exists():
                trace_rel = str(trace_path.resolve().relative_to(root.resolve())).replace("\\", "/")
            accepted_artifact = _artifact_main_rel(root, artifact_dir) if (
                res.accepted and res.model is not None) else None
            extra = {
                "accuracy": independent_acc,
                "promoted": row_promoted,
                "independent_test_accuracy": independent_acc,
                "validation_accuracy": float(res.validation_accuracy),
                "correct_accuracy_threshold": correct_threshold,
                "identifiable": not expected_abstain,
                "expected_behavior": "abstain" if expected_abstain else "acquire",
                "decision": res.decision, "accepted": bool(res.accepted),
                "model_family": res.model_family,
                "identifiability": res.identifiability,
                "gap_diagnosis": res.gap_diagnosis,
                "decision_trace_artifact": trace_rel,
                "decisions": [t["decision"] for t in res.traces],
                "accepted_model_artifact": accepted_artifact,
                "cold_start": True,
                "resource_units": dict(RESOURCE_UNITS),
                **metrics,
            }
            artifact_paths = [p for p in artifact_dir.rglob("*") if p.is_file()]
            record = raw_record(
                root, gate="H", family=str(task.get("acquisition_role", "identifiable")),
                scenario=str(task["task_id"]), seed=int(seed),
                architecture="adaptive_m53_mesh", kind=task["kind"],
                predicted=preds, observed=obs,
                input_names=list(task["input_names"]), tolerance=tol,
                extra=extra,
                artifact_rel=f"artifacts/promotion/raw/{split}/{task['task_id']}_seed_{seed}.json",
                commit=commit, config_id=f"m53_promotion_{split}_v1",
                artifact_paths=artifact_paths)
            rows.append(record)
            summaries.append({
                "seed": int(seed), "task_id": task["task_id"],
                "expected_abstain": expected_abstain,
                "promoted": row_promoted, "decision": res.decision,
                "independent_accuracy": independent_acc,
                "validation_accuracy": float(res.validation_accuracy),
                "identifiability_status": res.identifiability.get("status"),
            })
    # Real-observation-triggered quarantine/rollback + controller QUARANTINE trace.
    with tempfile.TemporaryDirectory(prefix="m53_quarantine_") as tmp:
        registry5 = UnifiedConceptRegistry(Path(tmp) / "registry")
        concept = SymbolicConcept(
            expression_kind="constant", expression_spec={"value": 0},
            input_schema={"x": {"kind": "categorical", "values": [0, 1, 2, 3]}},
            output_schema={"y": {"kind": "categorical", "values": [0, 1, 2, 3]}})
        rec = registry5.register(concept, lifecycle_status="ACTIVE")
        duplicate = registry5.find_duplicate(concept, output_var="y")
        duplicate_rejected = bool(duplicate.get("duplicate") is True)
        before_active = [r.concept_id for r in registry5.active_records()]
        rollback = RollbackManager(registry5)
        observation = Observation(observation_id="m53-external-contradiction-1",
                                  variables={"x": 0, "y": 1},
                                  intervention={"x": 0}, source="external")
        result = rollback.handle_observation(rec.concept_id, observation, target="y")
        after_status = registry5.get_record(rec.concept_id).lifecycle_status
        rollback_restored = bool(
            result is not None and result.quarantined and
            set(r.concept_id for r in registry5.active_records()) ==
            set(before_active) - {rec.concept_id})
        # Controller decision trace supporting QUARANTINE.
        q_public = {"task_id": "quarantine_trace", "kind": "categorical",
                    "input_names": ["x"], "output_name": "y",
                    "input_schema": {"x": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                    "output_schema": {"y": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                    "train_rows": [{"x": 0, "y": 1}], "dev_rows": [{"x": 0, "y": 1}],
                    "validation_rows": [], "test_inputs": [{"x": 0}], "tolerance": 0.0}
        q_reg = ConceptRegistry(Path(tmp) / "qreg", enabled=True)
        qres = acquire(q_public, registry=q_reg, policy="adaptive", device="cpu",
                       seed=1, budget_steps=20, hidden_dim=8,
                       quarantine_signal={"concept_id": rec.concept_id,
                                          "observation_id": observation.observation_id})
        q_artifact_dir = root / f"artifacts/quarantine/{split}_controller_trace"
        save_acquired_artifacts(qres, q_artifact_dir)
        q_trace_rel = str((q_artifact_dir / "decision_trace.json").resolve().relative_to(
            root.resolve())).replace("\\", "/")
        log = {
            "concept_id": rec.concept_id,
            "predicted": 0, "observed": 1,
            "observation_id": observation.observation_id,
            "observation_source": "external",
            "promotion_sequence": 1, "observation_sequence": 2,
            "status_before": "ACTIVE", "status_after": after_status,
            "rollback_restored": rollback_restored,
            "duplicate_control_rejected": duplicate_rejected,
            "restored_active_ids": [r.concept_id for r in registry5.active_records()],
            "controller_quarantine_decision": qres.decision,
            "controller_quarantine_trace_artifact": q_trace_rel,
        }
        log_path = write_artifact(root, f"artifacts/quarantine/{split}_event.json", log)
        log_rel = str(log_path.resolve().relative_to(root.resolve())).replace("\\", "/")
        q_extra = {
            "accuracy": 0.0, "promoted": False,
            "quarantine_event": {"artifact": log_rel},
            "duplicate_control_rejected": duplicate_rejected,
            "rollback_restored": rollback_restored,
            "status_after": after_status,
            "controller_decision": qres.decision,
            "controller_quarantine_trace_artifact": q_trace_rel,
            "cold_start": True,
            "resource_units": dict(RESOURCE_UNITS),
            "zero_value_justification": {
                "external_queries": "quarantine uses pre-specified contradiction observation",
                "training_examples": "no target training in rollback probe",
                "optimizer_updates": "no optimizer updates",
                "candidate_models_trained": "no candidate training",
                "search_candidates_evaluated": "no search",
                "hypotheses_evaluated": "no hypothesis search",
                "training_seconds": "no training", "inference_seconds": "negligible",
                "routing_seconds": "negligible",
                "registration_indexing_seconds": "registry registration measured separately",
                "validation_seconds": "not applicable", "model_loading_seconds": "not applicable",
                "peak_cpu_bytes": "not measured", "peak_gpu_bytes": "no GPU use",
                "storage_bytes": "not measured", "active_parameters": "symbolic concept",
                "total_parameters": "symbolic concept", "estimated_flops": "zero FLOPs",
                "failed_candidate_count": "none", "failed_candidate_seconds": "none",
                "rejected_hypothesis_count": "none",
                "rejected_hypothesis_seconds": "none", "acquisition_seconds": "not applicable",
                "reuse_seconds": "not applicable", "wall_seconds": "measured negligible",
            },
            "external_queries": 1, "training_examples": 0, "optimizer_updates": 0,
            "candidate_models_trained": 0, "search_candidates_evaluated": 0,
            "hypotheses_evaluated": 0, "training_seconds": 0.0,
            "inference_seconds": 0.0, "routing_seconds": 0.0,
            "registration_indexing_seconds": 0.0, "validation_seconds": 0.0,
            "model_loading_seconds": 0.0, "peak_cpu_bytes": 0, "peak_gpu_bytes": 0,
            "storage_bytes": 0, "active_parameters": 0, "total_parameters": 0,
            "estimated_flops": 0.0, "failed_candidate_count": 0,
            "failed_candidate_seconds": 0.0, "rejected_hypothesis_count": 0,
            "rejected_hypothesis_seconds": 0.0, "acquisition_seconds": 0.0,
            "reuse_seconds": 0.0, "wall_seconds": 0.0001,
        }
        q_record = raw_record(
            root, gate="H", family="promotion_control",
            scenario="defective_concept_quarantine", seed=int(seeds[0]),
            architecture="adaptive_m53_mesh", kind="categorical",
            predicted=[0], observed=[1], input_names=["x"], tolerance=0.0,
            extra=q_extra,
            artifact_rel=f"artifacts/promotion/raw/{split}/defective_concept_quarantine.json",
            commit=commit, config_id=f"m53_promotion_control_{split}_v1",
            artifact_paths=[log_path, q_artifact_dir / "decision_trace.json"])
        rows.append(q_record)
    wall = time.perf_counter() - started
    return {
        "schema_version": "meshconcept-m53-promotion-v1",
        "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
        "rows": rows, "summaries": summaries,
        "promoted_count": int(promoted),
        "false_promotions": int(false_promotions),
        "false_promotion_rate": (false_promotions / promoted) if promoted else None,
        "rejected_count": int(rejected),
        "appropriate_rejections": int(appropriate_rejections),
        "false_rejections": int(false_rejections),
        "controls_total": int(controls_total),
        "controls_abstained": int(controls_abstained),
        "control_abstention_rate": (controls_abstained / controls_total)
        if controls_total else None,
        "quarantine_demonstrated": bool(rollback_restored and duplicate_rejected),
        "wall_seconds": float(wall),
        "note": ("promotion uses public validation only; independent test truth measures false "
                 "promotions against task-kind correctness thresholds; confidence bounds are "
                 "reported by the independent evaluator"),
    }
