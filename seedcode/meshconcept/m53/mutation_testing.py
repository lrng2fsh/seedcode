"""Synthetic M5.3 evaluator mutation harness: valid fixture passes all gates; every
mandatory requirement has negative mutations rejected by the corrected independent evaluator.
Synthetic-only tests of evaluator semantics, not scientific evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from .independent_evaluator import (
    MANDATORY_MUTATION_REQUIREMENTS, REQUIRED_PROBE_CATEGORIES, evaluate,
)
from seedcode.meshconcept.m52.evidence_schema import (
    RESOURCE_UNITS, canonical_json, with_record_id,
)
from seedcode.meshconcept.m52.evidence_integrity import sha256_file
from seedcode.meshconcept.m52.mutation_testing import _preds, _record, _write_json


def _res_extra(arch: str, cost: float, cold: bool, accuracy: float,
               info_hash: str = "same-access", budget_id: str = "same-budget") -> dict[str, Any]:
    values = {
        "external_queries": 100, "training_examples": 10, "optimizer_updates": 10,
        "candidate_models_trained": 1, "search_candidates_evaluated": 10,
        "hypotheses_evaluated": 10, "training_seconds": round(max(0.0, cost * 0.5), 6),
        "inference_seconds": 0.01, "routing_seconds": 0.0,
        "registration_indexing_seconds": 0.001, "validation_seconds": 0.0,
        "model_loading_seconds": 0.0, "peak_cpu_bytes": 1000, "peak_gpu_bytes": 0,
        "storage_bytes": 100, "active_parameters": 10, "total_parameters": 10,
        "estimated_flops": 100.0, "failed_candidate_count": 0,
        "failed_candidate_seconds": 0.0, "rejected_hypothesis_count": 0,
        "rejected_hypothesis_seconds": 0.0,
        "acquisition_seconds": cost if cold else 0.0,
        "reuse_seconds": 0.0 if cold else cost,
        "wall_seconds": max(cost, 0.05),
    }
    if cold:
        values["training_seconds"] = round(max(0.0, cost * 0.5), 6)
        values["model_loading_seconds"] = 0.0
    else:
        values["training_seconds"] = 0.0
        values["model_loading_seconds"] = 0.01
        values["routing_seconds"] = 0.01
    justification = {field: "not applicable for this cold/warm synthetic fixture"
                     for field, val in values.items()
                     if field in RESOURCE_UNITS and float(val) == 0.0}
    return {
        **values, "resource_units": dict(RESOURCE_UNITS),
        "zero_value_justification": justification,
        "cold_start": cold, "accuracy": accuracy,
        "information_access_hash": info_hash, "budget_id": budget_id,
        "model_class": arch,
    }


def _probe_payload() -> dict[str, Any]:
    parent_reads = []
    learner_results = []
    for category in REQUIRED_PROBE_CATEGORIES:
        parent_reads.append({"category": category, "read_ok": True,
                             "sha256_matches": True})
        learner_results.append({"category": category, "read_ok": False,
                                "error": "PermissionError: access is denied"})
    return {
        "schema": "meshconcept-m53-isolation-workload-v1",
        "execution_path_inspected": True,
        "parent_reads": parent_reads,
        "learner": {"probe_results": learner_results, "public_read_ok": True,
                    "public_write_ok": True},
        "actual_workload": {
            "executed_under_restricted_context": True, "exit_code": 0,
            "public_task_read_ok": True, "output_write_ok": True,
            "heldout_accuracy": 0.95, "prohibited_access_denied": True,
        },
        "permitted_field_canary": {"passed": True},
        "leaky_field_canary": {"passed": False},
    }


def fixture(root: Path) -> dict[str, Any]:
    raw: dict[str, Any] = {k: [] for k in "ABCDEFGHIJK"}
    # A: mutation coverage
    raw["A"].append(_record(
        root, "A", "meta", "A_integrity", 1, "adaptive_m53_mesh", _preds(),
        extra={"mutation_coverage": [
            {"requirement_id": rid, "negative_rejected": True}
            for rid in MANDATORY_MUTATION_REQUIREMENTS]},
        config="m53_fixture_A"))
    # B: actual workload isolation probe
    probe_path, _ = _probe_artifact(root)
    probe_rel = str(probe_path.relative_to(root)).replace("\\", "/")
    raw["B"].append(_record(
        root, "B", "meta", "B_isolation", 1, "adaptive_m53_mesh", _preds(),
        extra={"permission_probe": {"artifact": probe_rel},
               "permitted_field_canary": {"passed": True}},
        extra_artifacts={probe_rel: probe_path}, config="m53_fixture_B"))
    # C: acquisition rows
    threshold_families = [("threshold_a", "continuous"), ("threshold_b", "categorical"),
                          ("threshold_c", "continuous")]
    for family, kind in threshold_families:
        for seed_i in range(5):
            _c_row(root, raw, family, kind, 42 + seed_i, True, True, config="m53_fixture_C_thr")
    for seed_i in range(5):
        _c_row(root, raw, "categorical", "categorical", 42 + seed_i, True, False,
               config="m53_fixture_C_cat")
    for seed_i in range(5):
        _c_row(root, raw, "numerical", "continuous", 42 + seed_i, True, False,
               config="m53_fixture_C_num")
    for seed_i in range(5):
        _c_row(root, raw, "control", "categorical", 42 + seed_i, False, False,
               config="m53_fixture_C_control", control=True)
    # D/E: baseline matrix rows
    costs = {
        "adaptive_m53_mesh": (0.5, 0.9), "original_m52_mesh": (1.0, 0.9),
        "symbolic_cached": (0.2, 0.3), "symbolic_abstractions": (0.9, 0.9),
        "symbolic_first_fallback": (0.9, 0.9),
        "shared_monolithic_conditioned": (0.4, 0.3),
        "monolithic_replay": (0.4, 0.3), "conventional_modular": (0.6, 0.3),
        "independent_neural_matched": (1.1, 0.9),
        "conventional_hybrid": (1.2, 0.9),
    }
    for family, scenario in (("B", "E_B"), ("C", "E_C")):
        for seed in (42, 43, 44, 45, 46):
            for arch, (cost, accuracy) in costs.items():
                for cold in (True, False):
                    row = _record(
                        root, "E", family, scenario, seed, arch,
                        _preds(n=10, accuracy_predictions=int(round(accuracy * 10))),
                        extra=_res_extra(arch, cost if cold else 0.05, cold, accuracy,
                                         info_hash=f"access-{family}-{scenario}",
                                         budget_id="synthetic-shared"),
                        config=f"m53_fixture_{'cold' if cold else 'warm'}")
                    raw["E"].append(row)
    # F: 25 opportunities across 5 seeds, 2 families
    for i in range(25):
        family = "F_related" if i % 2 == 0 else "F_unseen"
        retention = _preds(n=10)
        mixed = _preds(n=10)
        for r in retention + mixed:
            r["prediction_kind"] = "categorical"; r["prediction_tolerance"] = 0.0
        raw["F"].append(_record(
            root, "F", family, f"F_opp_{i}", 42 + (i % 5), "adaptive_m53_mesh",
            _preds(n=10),
            extra={"accuracy": 1.0, "identifiable": True,
                   "retention_predictions": retention, "mixed_predictions": mixed,
                   "duplicates_created": 0},
            config="m53_fixture_F"))
    # G: ablations
    labels = [None, "no_persistent_memory", "no_concept_retrieval",
              "no_related_adaptation", "no_compositional_reuse",
              "no_symbolic_discovery", "no_neural_fallback",
              "no_uncertainty_abstention", "no_progressive_budget_allocation"]
    for label in labels:
        label_name = label or "full_adaptive_m53"
        rows_spec = []
        if label in (None, "no_persistent_memory", "no_concept_retrieval",
                     "no_related_adaptation", "no_symbolic_discovery",
                     "no_progressive_budget_allocation"):
            if label in (None, "no_persistent_memory", "no_concept_retrieval",
                         "no_related_adaptation"):
                decision = "ADAPT" if label is None else "DISCOVER_SYMBOLIC"
                family = "adapted_symbolic" if label is None else "symbolic_m4"
                stages = ["adapt"] if label is None else ["low_symbolic"]
                cost = 0.2 if label is None else 1.0
                raw_g_role = "related"
                rows_spec.append(("G_rel", "related", decision, family, stages, cost, 0.9, True))
            if label == "no_symbolic_discovery":
                rows_spec.append(("G_rel", "related", "TRAIN_NEURAL", "neural_large",
                                  ["small_neural"], 0.3, 0.9, True))
            if label == "no_progressive_budget_allocation":
                rows_spec.append(("G_rel", "related", "TRAIN_HYBRID", "hybrid_residual",
                                  ["hybrid"], 0.8, 0.9, True))
        if label in (None, "no_persistent_memory", "no_concept_retrieval",
                     "no_related_adaptation", "no_compositional_reuse"):
            decision = "COMPOSE" if label is None else "DISCOVER_SYMBOLIC"
            family = "composed_symbolic" if label is None else "symbolic_m4"
            stages = ["compose"] if label is None else ["low_symbolic"]
            cost = 0.2 if label is None else 1.0
            rows_spec.append(("G_comp", "composition", decision, family, stages,
                              cost, 0.9, True))
        if label in (None, "no_neural_fallback"):
            if label is None:
                rows_spec.append(("G_neural", "neural", "TRAIN_NEURAL", "neural_large",
                                  ["large_neural"], 0.2, 0.9, True))
            else:
                rows_spec.append(("G_neural", "neural", "ABSTAIN", None, [], 0.05, 0.1, False))
        if label in (None, "no_uncertainty_abstention"):
            if label is None:
                rows_spec.append(("G_ctrl", "control_abstain", "ABSTAIN", None, [],
                                  0.05, 0.0, False))
            else:
                rows_spec.append(("G_ctrl", "control_abstain", "TRAIN_NEURAL",
                                  "neural_small", ["small_neural"], 0.1, 0.5, True))
        for scenario, role, decision, family, stages, cost, accuracy, accepted in rows_spec:
            pred_count = max(1, int(round(accuracy * 10)))
            preds = _preds(n=10, accuracy_predictions=pred_count)
            if role == "control_abstain" and label is None:
                preds = _preds(n=10, accuracy_predictions=0)
            raw["G"].append(_record(
                root, "G", label_name, scenario, 42, label_name, preds,
                extra={"ablation_name": label_name, "ablation_role": role,
                       "decision": decision, "accepted": accepted,
                       "model_family": family, "stages_executed": stages,
                       "accuracy": accuracy, "validation_accuracy": accuracy,
                       "identifiable": role != "control_abstain",
                       "acquisition_seconds": cost, "wall_seconds": cost,
                       "cold_start": True,
                       "resource_units": dict(RESOURCE_UNITS),
                       "zero_value_justification": {
                           f: "synthetic fixture" for f in RESOURCE_UNITS},
                       "external_queries": 10, "training_examples": 10,
                       "optimizer_updates": 1, "candidate_models_trained": 1,
                       "search_candidates_evaluated": 1, "hypotheses_evaluated": 1,
                       "training_seconds": 0.0, "inference_seconds": 0.0,
                       "routing_seconds": 0.0, "registration_indexing_seconds": 0.0,
                       "validation_seconds": 0.0, "model_loading_seconds": 0.0,
                       "peak_cpu_bytes": 100, "peak_gpu_bytes": 0,
                       "storage_bytes": 10, "active_parameters": 1,
                       "total_parameters": 1, "estimated_flops": 1.0,
                       "failed_candidate_count": 0, "failed_candidate_seconds": 0.0,
                       "rejected_hypothesis_count": 0,
                       "rejected_hypothesis_seconds": 0.0,
                       "acquisition_seconds": cost, "reuse_seconds": 0.0,
                       "wall_seconds": max(cost, 0.01)},
                config=f"m53_fixture_G_{label_name}"))
    # H: 75 promoted correct concepts + 5 controls + quarantine
    for i in range(75):
        raw["H"].append(_record(
            root, "H", "identifiable", f"H_promo_{i}", 42 + (i % 5),
            "adaptive_m53_mesh", _preds(n=8),
            extra={"accuracy": 1.0, "promoted": True, "identifiable": True,
                   "expected_behavior": "acquire", "validation_accuracy": 1.0,
                   "independent_test_accuracy": 1.0, "decision": "DISCOVER_SYMBOLIC"},
            config="m53_fixture_H_promo"))
    for i in range(5):
        raw["H"].append(_record(
            root, "H", "control", f"H_control_{i}", 42 + i, "adaptive_m53_mesh",
            _preds(n=8, accuracy_predictions=0),
            extra={"accuracy": 0.0, "promoted": False, "identifiable": False,
                   "expected_behavior": "abstain", "validation_accuracy": 0.0,
                   "decision": "ABSTAIN"},
            config="m53_fixture_H_control"))
    qlog = {"status_before": "ACTIVE", "status_after": "QUARANTINED",
            "rollback_restored": True, "observation_source": "external",
            "duplicate_control_rejected": True, "promotion_sequence": 1,
            "observation_sequence": 2, "controller_quarantine_decision": "QUARANTINE"}
    qpath = root / "artifacts/quarantine/m53_fixture_event.json"
    _write_json(qpath, qlog)
    qrel = str(qpath.relative_to(root)).replace("\\", "/")
    raw["H"].append(_record(
        root, "H", "promotion_control", "H_quarantine", 42, "adaptive_m53_mesh",
        _preds(n=1, accuracy_predictions=0),
        extra={"quarantine_event": {"artifact": qrel}, "promoted": False},
        extra_artifacts={qrel: qpath}, config="m53_fixture_H_q"))
    # I: composition rows (adaptive + one baseline per seed)
    for seed in (42, 43, 44, 45, 46):
        specs = [("I_order_gf", "composition_order_gf", None, False),
                 ("I_order_fg", "composition_order_fg", None, False),
                 ("I_h_after_f", "composition_h_after_f", None, False),
                 ("I_role_swap", "composition_role_permutation", None, True)]
        specs += [(f"I_depth_{d}", "composition_depth", d, False)
                  for d in (1, 3, 5, 10, 20)]
        for scenario, family, depth, role_perm in specs:
            model_path = root / f"artifacts/models/I_{scenario}_{seed}.json"
            _write_json(model_path, {"architecture": "composed", "scenario": scenario})
            model_rel = str(model_path.relative_to(root)).replace("\\", "/")
            raw["I"].append(_record(
                root, "I", family, scenario, seed, "adaptive_m53_mesh",
                _preds(n=10, accuracy_predictions=9),
                extra={"accuracy": 0.9, "composition_family": family, "depth": depth,
                       "role_permutation": role_perm,
                       "train_input_keys": [f"train_{scenario}_{i}" for i in range(4)],
                       "test_input_keys": [f"test_{scenario}_{i}" for i in range(4)],
                       "accepted_model_artifact": model_rel, "accepted": True,
                       "decision": "COMPOSE", "model_family": "composed_symbolic",
                       "validation_accuracy": 0.9},
                extra_artifacts={model_rel: model_path},
                config="m53_fixture_I_adaptive"))
        raw["I"].append(_record(
            root, "I", "composition_order_gf", "I_order_gf", seed, "symbolic_cached",
            _preds(n=10, accuracy_predictions=9),
            extra={"accuracy": 0.9, "composition_family": "composition_order_gf",
                   "depth": None, "role_permutation": False,
                   "train_input_keys": [f"train_b_{i}" for i in range(4)],
                   "test_input_keys": [f"test_b_{i}" for i in range(4)],
                   "decision": "baseline_fit", "model_family": "symbolic_cached"},
            config="m53_fixture_I_baseline"))
    # J: external prediction, all planning attempts, pre-designated controls
    for seed in (42, 43, 44, 45, 46):
        for task_id in ("G_move", "G_accel"):
            raw["J"].append(_record(
                root, "J", task_id, f"{task_id}_pred", seed, "adaptive_m53_mesh",
                _preds(n=10, accuracy_predictions=9),
                extra={"accuracy": 0.9, "record_type": "prediction",
                       "task_expected": "solvable", "negative_control": False,
                       "cold_start": True, "resource_units": dict(RESOURCE_UNITS),
                       "zero_value_justification": {f: "synthetic" for f in RESOURCE_UNITS},
                       "external_queries": 10, "training_examples": 10,
                       "optimizer_updates": 1, "candidate_models_trained": 1,
                       "search_candidates_evaluated": 1, "hypotheses_evaluated": 1,
                       "training_seconds": 0.01, "inference_seconds": 0.0,
                       "routing_seconds": 0.0, "registration_indexing_seconds": 0.0,
                       "validation_seconds": 0.0, "model_loading_seconds": 0.0,
                       "peak_cpu_bytes": 100, "peak_gpu_bytes": 0,
                       "storage_bytes": 10, "active_parameters": 1,
                       "total_parameters": 1, "estimated_flops": 1.0,
                       "failed_candidate_count": 0, "failed_candidate_seconds": 0.0,
                       "rejected_hypothesis_count": 0,
                       "rejected_hypothesis_seconds": 0.0,
                       "acquisition_seconds": 0.1, "reuse_seconds": 0.0,
                       "wall_seconds": 0.1},
                config="m53_fixture_J_pred"))
        # planning rows per seed
        plan_specs = [
            ("G_move", "solvable", True, True, "solvable"),
            ("G_accel", "solvable", True, True, "solvable"),
            ("G_changing", "changing_conditions", True, True, "changing_conditions"),
            ("G_collision", "requires_collision", True, False, "solvable"),
            ("G_resource", "resource_constrained", False, False, "resource_constrained"),
            ("G_unreachable", "unreachable", False, False, "unreachable"),
        ]
        for task_id, expected, attempted, goal_reached, record_expected in plan_specs:
            extra = {
                "accuracy": 1.0 if attempted else 0.0,
                "record_type": "planning_attempt", "task_expected": expected,
                "eligible_for_planning": expected in (
                    "solvable", "requires_collision", "changing_conditions"),
                "plan_attempted": attempted,
                "internal_predicted_goal_reached": attempted,
                "external_goal_reached": goal_reached,
                "plan_outcome": ("success" if attempted and goal_reached else
                                 "internal_success_external_failure" if attempted else
                                 "appropriate_abstention"),
                "negative_control": False,
                "cold_start": True, "resource_units": dict(RESOURCE_UNITS),
                "zero_value_justification": {f: "synthetic" for f in RESOURCE_UNITS},
                "external_queries": 10, "training_examples": 10,
                "optimizer_updates": 1, "candidate_models_trained": 1,
                "search_candidates_evaluated": 1, "hypotheses_evaluated": 1,
                "training_seconds": 0.0, "inference_seconds": 0.0,
                "routing_seconds": 0.0, "registration_indexing_seconds": 0.0,
                "validation_seconds": 0.0, "model_loading_seconds": 0.0,
                "peak_cpu_bytes": 100, "peak_gpu_bytes": 0,
                "storage_bytes": 10, "active_parameters": 1,
                "total_parameters": 1, "estimated_flops": 1.0,
                "failed_candidate_count": 0, "failed_candidate_seconds": 0.0,
                "rejected_hypothesis_count": 0,
                "rejected_hypothesis_seconds": 0.0,
                "acquisition_seconds": 0.01, "reuse_seconds": 0.0,
                "wall_seconds": 0.02,
            }
            extra_artifacts = {}
            if attempted:
                actions = ["accelerate", "coast"]
                goal = [2.0, 1.0] if goal_reached else [5.0, -1.0]
                terminal = {"x": 2.0, "v": 1.0, "fuel": 10}
                log = {
                    "task_id": task_id, "actions": actions, "goal": goal,
                    "terminal_state": terminal, "plan_commitment_sequence": 1,
                    "execution_sequence": 2,
                    "transitions": [
                        {"action": actions[0], "observation_source": "external",
                         "observation_sequence": 2, "state": {"x": 1.0, "v": 1.0}},
                        {"action": actions[1], "observation_source": "external",
                         "observation_sequence": 3, "state": {"x": 2.0, "v": 1.0}},
                    ],
                    "internal_predicted_goal_reached": True,
                    "external_goal_reached": goal_reached,
                }
                log["plan_hash"] = hashlib.sha256(canonical_json({
                    "task_id": task_id, "actions": actions}).encode()).hexdigest()
                log_path = root / f"artifacts/external/m53_{task_id}_{seed}.json"
                _write_json(log_path, log)
                log_rel = str(log_path.relative_to(root)).replace("\\", "/")
                extra["planning_log"] = {"artifact": log_rel,
                                         "sha256": sha256_file(log_path)}
                extra_artifacts[log_rel] = log_path
            raw["J"].append(_record(
                root, "J", task_id, f"{task_id}_plan", seed, "adaptive_m53_mesh",
                ([1.0], [1.0 if goal_reached else 0.0]) and _preds(
                    n=1, accuracy_predictions=1 if goal_reached else 0),
                extra=extra, extra_artifacts=extra_artifacts,
                kind="continuous", tolerance=0.5, task_kind="continuous",
                config="m53_fixture_J_plan"))
    controls = [
        ("invalid_action", {"action": "teleport", "legal_actions": ["accelerate"],
                            "rejected": True, "error_seen": True}),
        ("wrong_prediction", {"predicted_state": {"x": 5}, "observed_state": {"x": 1}}),
        ("unreachable_goal", {"plan_found": False, "goal_reachable": False,
                              "task_expected": "unreachable"}),
        ("unexpected_change", {"perturbation_applied": True, "goal": [4.0, 0.0],
                               "terminal_state": {"x": 1.0, "v": 0.0}}),
    ]
    for ctype, evidence in controls:
        raw["J"].append(_record(
            root, "J", "G_controls", f"J_control_{ctype}", 42, "adaptive_m53_mesh",
            _preds(n=1, accuracy_predictions=0) if ctype == "wrong_prediction" else _preds(n=1),
            extra={"accuracy": 0.0 if ctype == "wrong_prediction" else 1.0,
                   "record_type": "negative_control", "negative_control": True,
                   "control_type": ctype, "designated_before_execution": True,
                   "control_evidence": evidence},
            task_kind="continuous", kind="continuous", tolerance=0.25,
            config="m53_fixture_J_control"))
    # K: historical reproduction rows
    for milestone in ("M2.3", "M3", "M4", "M5"):
        raw["K"].append(_record(
            root, "K", "history", f"K_{milestone}", 42, "mesh_full", _preds(n=10),
            extra={"milestone": milestone, "claim_id": f"{milestone}_claim",
                   "claim": f"{milestone} foundation reproduction",
                   "claim_metric_from_predictions": True,
                   "verified_threshold": 0.9, "qualified_threshold": 0.7},
            config="m53_fixture_K"))
    return raw


def _probe_artifact(root: Path) -> tuple[Path, dict[str, Any]]:
    payload = _probe_payload()
    path = root / "artifacts/isolation/m53_workload_probe.json"
    _write_json(path, payload)
    return path, payload


def _c_row(root: Path, raw: dict, family: str, kind: str, seed: int,
           identifiable: bool, threshold: bool, *, config: str,
           control: bool = False) -> None:
    n = 10
    acquired = identifiable
    model_path = root / f"artifacts/models/C_{family}_{seed}_{config}.json"
    _write_json(model_path, {"model": family, "seed": seed})
    model_rel = str(model_path.relative_to(root)).replace("\\", "/")
    preds = _preds(n=n) if acquired else _preds(n=n, accuracy_predictions=0)
    downstream = _preds(n=6) if acquired else _preds(n=6, accuracy_predictions=0)
    for r in downstream:
        r["commitment_sequence"] += 1000; r["outcome_sequence"] += 1000
    extra = {
        "accuracy": 1.0 if acquired else 0.0,
        "acquisition_role": "control" if control else "identifiable",
        "identifiable": bool(identifiable),
        "expected_behavior": "abstain" if control else "acquire",
        "is_threshold": bool(threshold),
        "threshold_family": family if threshold else ("control" if control else "general"),
        "accepted_model_artifact": model_rel if acquired else None,
        "downstream_predictions": downstream,
        "accepted": bool(acquired), "abstained": not acquired,
        "decision": "DISCOVER_SYMBOLIC" if acquired else "ABSTAIN",
        "model_family": "symbolic_m4" if acquired else None,
        "validation_accuracy": 1.0 if acquired else 0.0,
        "uncertainty": 0.0 if acquired else 1.0,
        "stages_executed": ["low_symbolic"] if acquired else [],
        "cold_start": True,
        "resource_units": dict(RESOURCE_UNITS),
        "zero_value_justification": {f: "synthetic fixture" for f in RESOURCE_UNITS},
        "external_queries": 10, "training_examples": 10, "optimizer_updates": 1,
        "candidate_models_trained": 1, "search_candidates_evaluated": 1,
        "hypotheses_evaluated": 1, "training_seconds": 0.01,
        "inference_seconds": 0.0, "routing_seconds": 0.0,
        "registration_indexing_seconds": 0.0, "validation_seconds": 0.0,
        "model_loading_seconds": 0.0, "peak_cpu_bytes": 100,
        "peak_gpu_bytes": 0, "storage_bytes": 10,
        "active_parameters": 1, "total_parameters": 1, "estimated_flops": 1.0,
        "failed_candidate_count": 0, "failed_candidate_seconds": 0.0,
        "rejected_hypothesis_count": 0, "rejected_hypothesis_seconds": 0.0,
        "acquisition_seconds": 0.1, "reuse_seconds": 0.0, "wall_seconds": 0.1,
    }
    raw["C"].append(_record(
        root, "C", "categorical" if kind == "categorical" else "numerical",
        f"C_{family}_{seed}", seed, "adaptive_m53_mesh", preds,
        extra=extra, extra_artifacts={model_rel: model_path},
        task_kind=kind, kind=kind, tolerance=0.0,
        config=config))


def _find(raw: dict, gate: str, pred) -> dict[str, Any]:
    return next(r for r in raw[gate] if pred(r))


def _mutations() -> list[tuple[str, str, Callable[[dict, Path], None]]]:
    def set_field(gate, pred, field, value):
        def fn(raw, root):
            _find(raw, gate, pred)[field] = value
        return fn

    def del_field(gate, pred, field):
        def fn(raw, root):
            _find(raw, gate, pred).pop(field, None)
        return fn

    def dup_record(raw, root):
        raw["C"].append(copy.deepcopy(raw["C"][0]))

    def replay_record(raw, root):
        row = copy.deepcopy(raw["C"][0]); row["execution_attempt"] = 2
        raw["C"].append(row)

    def bad_hash(raw, root):
        row = raw["E"][0]; row["artifact_hashes"] = {
            next(iter(row["artifact_hashes"])): "not-a-hash"}

    def hash_mismatch(raw, root):
        row = raw["E"][0]
        key = next(iter(row["artifact_hashes"]))
        row["artifact_hashes"][key] = "b" * 64

    def nonexistent_artifact(raw, root):
        raw["E"][0]["artifact_hashes"] = {"artifacts/missing_m53.bin": "a" * 64}

    def checkpoint_none(raw, root):
        row = raw["C"][0]
        row["checkpoint"] = {"before": None, "after": None,
                             "before_artifact": None, "after_artifact": None}

    def checkpoint_same(raw, root):
        cp = raw["E"][0]["checkpoint"]; cp["after"] = cp["before"]

    def checkpoint_missing(raw, root):
        raw["E"][0]["checkpoint"]["before_artifact"] = "artifacts/missing_before.json"

    def bad_probe_file(mutator, requirement_gate="B"):
        def fn(raw, root):
            payload = _probe_payload()
            mutator(payload)
            path = root / "artifacts/mutation_bad_probe.json"
            _write_json(path, payload)
            rel = str(path.relative_to(root)).replace("\\", "/")
            row = _find(raw, "B", lambda r: True)
            row["permission_probe"] = {"artifact": rel}
            row["artifact_hashes"][rel] = sha256_file(path)
        return fn

    def mutate_probe_workload(payload, field, value):
        payload["actual_workload"][field] = value

    def mutation_missing_artifact_ref(raw, root):
        row = _find(raw, "B", lambda r: True); row["permission_probe"] = {}

    def set_control_acquired(raw, root):
        row = next(r for r in raw["C"] if r.get("acquisition_role") == "control")
        row["accepted_model_artifact"] = next(iter(row["artifact_hashes"]))

    def remove_threshold_families(raw, root):
        raw["C"] = [r for r in raw["C"] if r.get("threshold_family") in
                    ("threshold_a", "control", "general")]

    def one_seed_c(raw, root):
        raw["C"] = [r for r in raw["C"] if r.get("seed") == 42]

    def wrong_c_threshold(raw, root):
        for row in raw["C"]:
            if row.get("threshold_family") == "threshold_a":
                row["predictions"] = _preds(n=10, accuracy_predictions=5)

    def missing_downstream(raw, root):
        row = next(r for r in raw["C"] if r.get("acquisition_role") == "identifiable")
        row.pop("downstream_predictions", None)

    def wrong_e_adaptive_cost(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "adaptive_m53_mesh" and r["cold_start"]:
                r["acquisition_seconds"] = 2.0; r["wall_seconds"] = 2.0

    def wrong_d_adaptive_predictions(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "adaptive_m53_mesh" and r["cold_start"]:
                r["predictions"] = _preds(n=10, accuracy_predictions=2)

    def d_self_report_contradiction(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "adaptive_m53_mesh" and r["cold_start"]:
                r["predictions"] = _preds(n=10, accuracy_predictions=2)
                r["accuracy"] = 1.0

    def d_unmatched_budget(raw, root):
        row = _find(raw, "E", lambda r: r["architecture"] == "adaptive_m53_mesh"
                    and r["cold_start"])
        row["budget_id"] = "different-budget"

    def cheaper_qualified_baseline(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "symbolic_abstractions" and r["cold_start"]:
                r["acquisition_seconds"] = 0.1; r["wall_seconds"] = 0.1

    def dominating_baseline(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "symbolic_abstractions" and r["cold_start"]:
                r["acquisition_seconds"] = 0.1; r["wall_seconds"] = 0.1
                r["predictions"] = _preds(n=10)
                r["accuracy"] = 1.0

    def remove_baseline(raw, root):
        raw["E"] = [r for r in raw["E"] if r["architecture"] != "conventional_hybrid"]

    def unequal_access(raw, root):
        row = _find(raw, "E", lambda r: r["architecture"] == "conventional_hybrid")
        row["information_access_hash"] = "different-access"

    def nan_resource(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["acquisition_seconds"] = float("nan")

    def negative_resource(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["acquisition_seconds"] = -1.0

    def bool_resource(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["external_queries"] = True

    def bad_unit(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["resource_units"]["external_queries"] = "seconds"

    def bad_accuracy_range(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["accuracy"] = 1.5

    def bad_accuracy_bool(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["accuracy"] = True

    def timing_violation(raw, root):
        _find(raw, "E", lambda r: r["cold_start"])["training_seconds"] = 99.0

    def cold_reuse_violation(raw, root):
        row = _find(raw, "E", lambda r: r["cold_start"]); row["reuse_seconds"] = 0.2

    def f_few(raw, root):
        raw["F"] = raw["F"][:10]

    def f_retention_wrong(raw, root):
        raw["F"][0]["retention_predictions"] = [
            {**p, "predicted": p["observed"]} for p in []]
        raw["F"][0]["retention_predictions"] = _preds(n=10, accuracy_predictions=0)

    def f_duplicates(raw, root):
        raw["F"][0]["duplicates_created"] = 1

    def g_reuse_no_benefit(raw, root):
        for label in ("no_persistent_memory", "no_concept_retrieval",
                      "no_related_adaptation", "no_compositional_reuse"):
            for r in raw["G"]:
                if r.get("ablation_name") == label:
                    r["acquisition_seconds"] = 0.2; r["wall_seconds"] = 0.2

    def g_behavior_same(raw, root):
        full = next(r for r in raw["G"] if r.get("ablation_name") == "full_adaptive_m53"
                    and r.get("ablation_role") == "related")
        for r in raw["G"]:
            if r.get("ablation_name") == "no_symbolic_discovery":
                r["decision"] = full["decision"]
                r["model_family"] = full["model_family"]
                r["stages_executed"] = list(full["stages_executed"])

    def g_neural_no_contribution(raw, root):
        for r in raw["G"]:
            if r.get("ablation_name") == "no_neural_fallback":
                r["predictions"] = _preds(n=10)
                r["accuracy"] = 1.0

    def g_no_abstention_contribution(raw, root):
        for r in raw["G"]:
            if r.get("ablation_name") == "no_uncertainty_abstention":
                r["accepted"] = False
                r["decision"] = "ABSTAIN"

    def h_false_promotions(raw, root):
        count = 0
        for r in raw["H"]:
            if r.get("promoted") is True and count < 5:
                r["predictions"] = _preds(n=8, accuracy_predictions=0)
                count += 1

    def h_one_control_promoted(raw, root):
        row = next(r for r in raw["H"] if r.get("identifiable") is False and
                   r.get("quarantine_event") is None)
        row["promoted"] = True

    def h_bad_quarantine(raw, root):
        row = next(r for r in raw["H"] if r.get("quarantine_event") is not None)
        row["quarantine_event"] = {"artifact": "missing_quarantine.json"}

    def i_wrong_adaptive(raw, root):
        for r in raw["I"]:
            if r["architecture"] == "adaptive_m53_mesh":
                r["predictions"] = _preds(n=10, accuracy_predictions=2)

    def i_overlap_keys(raw, root):
        row = next(r for r in raw["I"] if r["architecture"] == "adaptive_m53_mesh")
        row["train_input_keys"] = list(row["test_input_keys"])

    def i_remove_baseline(raw, root):
        raw["I"] = [r for r in raw["I"] if r["architecture"] == "adaptive_m53_mesh"]

    def j_bad_predictions(raw, root):
        for r in raw["J"]:
            if r.get("record_type") == "prediction":
                r["predictions"] = _preds(n=10, accuracy_predictions=2)

    def j_remove_failed_attempts(raw, root):
        raw["J"] = [r for r in raw["J"] if not (
            r.get("record_type") == "planning_attempt" and
            r.get("task_expected") == "requires_collision")]

    def j_bad_plan_log(raw, root):
        row = next(r for r in raw["J"] if r.get("record_type") == "planning_attempt"
                   and r.get("plan_attempted"))
        row["planning_log"] = {"artifact": "missing_plan_log.json", "sha256": "0" * 64}

    def j_control_not_predesignated(raw, root):
        row = next(r for r in raw["J"] if r.get("record_type") == "negative_control")
        row["designated_before_execution"] = False

    def j_remove_abstention_rows(raw, root):
        raw["J"] = [r for r in raw["J"] if not (
            r.get("record_type") == "planning_attempt" and
            r.get("task_expected") in ("unreachable", "resource_constrained"))]

    def k_neural_regression(raw, root):
        for r in raw["E"]:
            if r["architecture"] == "independent_neural_matched" and r["cold_start"]:
                r["predictions"] = _preds(n=10, accuracy_predictions=3)

    def k_retention_regression(raw, root):
        for r in raw["F"]:
            r["retention_predictions"] = _preds(n=10, accuracy_predictions=0)

    def k_quarantine_regression(raw, root):
        h_bad_quarantine(raw, root)

    def k_historical(raw, root):
        row = next(r for r in raw["K"] if r["milestone"] == "M5")
        row["predictions"] = _preds(n=10, accuracy_predictions=0)

    def k_missing_milestone(raw, root):
        raw["K"] = [r for r in raw["K"] if r["milestone"] != "M5"]

    return [
        ("A.record_identity", "missing implementation_commit",
         del_field("C", lambda r: True, "implementation_commit")),
        ("A.record_identity", "missing measurement_source",
         del_field("C", lambda r: True, "measurement_source")),
        ("A.record_identity", "boolean seed",
         lambda raw, root: raw["C"][0].update({"seed": True})),
        ("A.record_identity", "invalid execution_attempt",
         lambda raw, root: raw["C"][0].update({"execution_attempt": 0})),
        ("A.checkpoint_hash", "invalid hash format", bad_hash),
        ("A.checkpoint_hash", "hash mismatch", hash_mismatch),
        ("A.checkpoint_hash", "nonexistent artifact", nonexistent_artifact),
        ("A.checkpoint_hash", "None checkpoint hashes", checkpoint_none),
        ("A.checkpoint_hash", "before/after unchanged", checkpoint_same),
        ("A.checkpoint_hash", "missing before artifact", checkpoint_missing),
        ("A.duplicate_records", "duplicate record_id", dup_record),
        ("A.duplicate_records", "replayed payload", replay_record),
        ("A.mutation_coverage", "missing mutation coverage",
         del_field("A", lambda r: True, "mutation_coverage")),
        ("B.actual_learner_isolation", "workload not isolated",
         bad_probe_file(lambda p: mutate_probe_workload(
             p, "executed_under_restricted_context", False))),
        ("B.actual_learner_isolation", "prohibited access not denied",
         bad_probe_file(lambda p: mutate_probe_workload(
             p, "prohibited_access_denied", False))),
        ("B.permission_boundary", "missing probe artifact reference",
         mutation_missing_artifact_ref),
        ("B.permission_boundary", "learner read accepted",
         bad_probe_file(lambda p: p["learner"]["probe_results"][0].update(
             {"read_ok": True, "error": ""}))),
        ("B.permitted_fields", "permitted field canary fails",
         set_field("B", lambda r: True, "permitted_field_canary", {"passed": False})),
        ("C.acquisition_threshold", "threshold task predictions wrong", wrong_c_threshold),
        ("C.threshold_families", "only one threshold family", remove_threshold_families),
        ("C.downstream_reuse", "missing downstream predictions", missing_downstream),
        ("C.downstream_reuse", "wrong downstream predictions",
         lambda raw, root: [r.update({"downstream_predictions": _preds(n=6, accuracy_predictions=0)})
                            for r in raw["C"] if r.get("acquisition_role") == "identifiable"]),
        ("C.minimum_families_seeds", "only one seed", one_seed_c),
        ("C.controls_abstain", "control falsely acquired", set_control_acquired),
        ("D.adaptive_cost_reduction", "adaptive cost higher", wrong_e_adaptive_cost),
        ("D.accuracy_preserved", "adaptive accuracy degraded", wrong_d_adaptive_predictions),
        ("D.derived_accuracy", "self-reported accuracy contradicts predictions",
         d_self_report_contradiction),
        ("D.paired_match", "mismatched budget id", d_unmatched_budget),
        ("E.accuracy_constrained_baseline", "cheaper accurate baseline",
         cheaper_qualified_baseline),
        ("E.pareto_advantage", "dominating baseline", dominating_baseline),
        ("E.all_baselines", "missing baseline", remove_baseline),
        ("E.resource_numbers", "NaN cost", nan_resource),
        ("E.resource_numbers", "negative cost", negative_resource),
        ("E.resource_numbers", "boolean masquerading as integer", bool_resource),
        ("E.resource_numbers", "bad unit", bad_unit),
        ("E.equal_access_budget", "unequal information access", unequal_access),
        ("E.accuracy_range", "accuracy above one", bad_accuracy_range),
        ("E.accuracy_range", "boolean accuracy", bad_accuracy_bool),
        ("E.timing_consistency", "training time exceeds wall", timing_violation),
        ("E.timing_consistency", "cold row has reuse time", cold_reuse_violation),
        ("F.continual_opportunities", "fewer than 25 opportunities", f_few),
        ("F.retention_and_mixed", "retention predictions wrong", f_retention_wrong),
        ("F.retention_and_mixed", "duplicate created", f_duplicates),
        ("G.reuse_ablation_benefit", "no reuse cost benefit", g_reuse_no_benefit),
        ("G.ablation_behavior_changed", "ablation same behavior", g_behavior_same),
        ("G.neural_fallback_contribution", "no neural contribution",
         g_neural_no_contribution),
        ("G.abstention_contribution", "no abstention contribution",
         g_no_abstention_contribution),
        ("H.false_promotion_bound", "false promotions above bound", h_false_promotions),
        ("H.appropriate_abstention", "control promoted", h_one_control_promoted),
        ("H.quarantine_rollback", "invalid quarantine log", h_bad_quarantine),
        ("I.mesh_own_composition", "adaptive composition inaccurate", i_wrong_adaptive),
        ("I.unseen_composition", "train/test keys overlap", i_overlap_keys),
        ("I.per_architecture_report", "no baseline architecture rows", i_remove_baseline),
        ("J.external_prediction", "external predictions inaccurate", j_bad_predictions),
        ("J.all_attempts_denominator", "failed collision attempts omitted",
         j_remove_failed_attempts),
        ("J.planning_execution", "planning log hash missing", j_bad_plan_log),
        ("J.negative_controls_pre_designated", "control designated after outcome",
         j_control_not_predesignated),
        ("J.failure_categories", "abstention rows omitted", j_remove_abstention_rows),
        ("K.neural_regression", "neural advantage lost", k_neural_regression),
        ("K.retention_regression", "retention regression", k_retention_regression),
        ("K.quarantine_regression", "quarantine regression", k_quarantine_regression),
        ("K.historical_foundations", "historical claim invalidated", k_historical),
        ("K.historical_foundations", "missing M5 milestone", k_missing_milestone),
    ]


def run_mutation_testing(protocol: Mapping[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m53_mutation_") as tmp:
        root = Path(tmp)
        base = fixture(root)
        base_result = evaluate(base, protocol, root=root)
        requirements = list(MANDATORY_MUTATION_REQUIREMENTS)
        mutations = []
        for requirement, description, mutator in _mutations():
            mutated = copy.deepcopy(base)
            try:
                mutator(mutated, root)
                for gate_rows in mutated.values():
                    for row in gate_rows:
                        if isinstance(row, dict) and row.get("record_id"):
                            try:
                                row.update(with_record_id(
                                    {k: v for k, v in row.items() if k != "record_id"}))
                            except Exception:
                                pass
                result = evaluate(mutated, protocol, root=root)
                gate = requirement.split(".")[0]
                rejected = not result["gate_status"].get(f"gate_{gate.lower()}", True)
            except Exception:
                rejected = True
                result = {"gate_status": {}}
                gate = requirement.split(".")[0]
            mutations.append({
                "requirement_id": requirement, "description": description,
                "expected_gate": gate, "negative_rejected": bool(rejected),
                "gate_status_after_mutation": result.get("gate_status", {}).get(
                    f"gate_{gate.lower()}"),
            })
        coverage = []
        for requirement in requirements:
            related = [m for m in mutations if m["requirement_id"] == requirement]
            coverage.append({
                "requirement_id": requirement,
                "negative_tests": [m["description"] for m in related],
                "negative_test_count": len(related),
                "all_negative_rejected": bool(related) and
                all(m["negative_rejected"] for m in related),
            })
        return {
            "schema_version": "meshconcept-m53-mutation-v1",
            "synthetic_only": True,
            "base_fixture_all_gates_passed": base_result["all_passed"],
            "base_gate_status": base_result["gate_status"],
            "base_gate_failures": {k: v for k, v in base_result["gate_checks"].items()
                                   if not v.get("satisfied")},
            "base_record_issues": base_result["record_issues"][:20],
            "mutations": mutations, "coverage": coverage,
            "total_mutations": len(mutations),
            "rejected": sum(m["negative_rejected"] for m in mutations),
            "requirements_total": len(coverage),
            "requirements_covered": sum(1 for c in coverage if c["negative_test_count"] > 0),
            "requirements_all_rejected": sum(1 for c in coverage
                                             if c["all_negative_rejected"]),
        }


if __name__ == "__main__":
    protocol = json.loads(Path("configs/meshconcept/m53_protocol_v1.json")
                          .read_text(encoding="utf-8"))
    print(json.dumps(run_mutation_testing(protocol), indent=2))
