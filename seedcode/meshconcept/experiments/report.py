"""Aggregation, pre-registered decision logic, CSV results and Markdown report."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.experiments.protocol import MeshProtocol

MAIN_ARMS = (
    "mesh",
    "monolithic",
    "monolithic_no_composition",
    "modular",
    "modular_no_composition",
    "monolithic_matched_examples",
    "modular_matched_examples",
)
DENSE_BASELINE_ARMS = tuple(arm for arm in MAIN_ARMS if arm != "mesh")
SEQUENTIAL_RETENTION_ARMS = (
    "monolithic_sequential",
    "monolithic_sequential_matched_examples",
)
RETENTION_ARMS = (
    "mesh",
    "monolithic_sequential",
    "monolithic_replay",
    "monolithic_sequential_matched_examples",
    "monolithic_replay_matched_examples",
)

PRIMARY_COMPOSITION_SUITES = ("comp_observed_combos", "comp_unseen_combos",
                              "comp_unseen_structures")
M1_SUITES = ("m1_add_mul", "m1_sub_abs", "m1_mul_gt", "m1_full_diamond")
DEPTH_SUITES = ("depth_2", "depth_3", "depth_4")


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None and not (
        isinstance(v, float) and math.isnan(v))]
    if not clean:
        return None, None
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean, std


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(list(values), dtype=np.float64)))


def summarize_arm(arm_result: Mapping[str, Any]) -> dict[str, Any]:
    """Derive primary and secondary metrics from one arm's raw evaluation results."""
    primitive = arm_result.get("primitive", {})
    suites = arm_result.get("suites", {})
    ops = list(primitive)
    summary: dict[str, Any] = {
        "total_parameters": int(arm_result.get("total_parameters", 0)),
        "active_parameters_per_call": int(arm_result.get("active_parameters_per_call", 0)),
        "checkpoint_size_bytes": int(arm_result.get("checkpoint_size_bytes_total", 0)),
        "checkpoint_load_ms_mean": arm_result.get("checkpoint_load_ms_mean"),
        "training_steps": int(arm_result.get("training", {}).get("total_steps", 0)),
        "training_examples_seen": int(arm_result.get("training", {}).get("examples_seen", 0)),
        "training_seconds": float(arm_result.get("training", {}).get("train_seconds", 0.0)),
        "estimated_training_flops": float(
            arm_result.get("training", {}).get("estimated_training_flops", 0.0)),
        "num_operations": len(ops),
    }
    if arm_result.get("active_parameters_per_call"):
        summary["active_parameter_fraction_of_total"] = (
            summary["active_parameters_per_call"] / max(summary["total_parameters"], 1))
    primitive_by_op: dict[str, dict[str, float]] = {}
    if ops:
        summary["primitive_test_exact_match"] = _mean(
            [primitive[op]["test"]["exact_match_accuracy"] for op in ops])
        summary["primitive_test_mae"] = _mean([primitive[op]["test"]["mae"] for op in ops])
        summary["primitive_test_rmse"] = _mean([primitive[op]["test"]["rmse"] for op in ops])
        summary["primitive_test_mse"] = _mean([primitive[op]["test"]["mse"] for op in ops])
        summary["primitive_validation_loss"] = _mean(
            [primitive[op]["validation"]["mse"] for op in ops])
        summary["primitive_train_loss"] = _mean(
            [primitive[op]["train"]["mse"] for op in ops])
        summary["primitive_extrapolation_exact_match"] = _mean(
            [primitive[op]["extrapolation"]["exact_match_accuracy"] for op in ops])
        summary["primitive_extrapolation_mae"] = _mean(
            [primitive[op]["extrapolation"]["mae"] for op in ops])
        summary["generalization_gap_primitive"] = _mean(
            [primitive[op]["generalization_gap"] for op in ops])
        for op in ("add", "sub"):
            if op in primitive:
                summary[f"{op}_test_exact_match"] = float(
                    primitive[op]["test"]["exact_match_accuracy"])
        if "add" in primitive and "sub" in primitive:
            summary["add_sub_in_domain_exact_match"] = _mean(
                [primitive["add"]["test"]["exact_match_accuracy"],
                 primitive["sub"]["test"]["exact_match_accuracy"]])
        for op in ops:
            primitive_by_op[op] = {
                "test_exact_match": float(primitive[op]["test"]["exact_match_accuracy"]),
                "test_mae": float(primitive[op]["test"]["mae"]),
                "test_rmse": float(primitive[op]["test"]["rmse"]),
                "test_mse": float(primitive[op]["test"]["mse"]),
                "validation_mse": float(primitive[op]["validation"]["mse"]),
                "train_mse": float(primitive[op]["train"]["mse"]),
                "extrapolation_exact_match": float(
                    primitive[op]["extrapolation"]["exact_match_accuracy"]),
                "extrapolation_mae": float(primitive[op]["extrapolation"]["mae"]),
                "generalization_gap": float(primitive[op]["generalization_gap"]),
            }

    suite_metrics: dict[str, dict[str, float]] = {}
    for name, result in suites.items():
        metrics = result["metrics"]
        suite_metrics[name] = {
            "exact_match_accuracy": float(metrics["exact_match_accuracy"]),
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
            "mse": float(metrics["mse"]),
            "latency_ms_per_sample": float(result.get("latency_ms_per_sample", 0.0)),
            "latency_ms_per_template_execution": float(
                result.get("latency_ms_per_template_execution", 0.0)),
            "count": int(metrics["count"]),
        }
        summary[f"{name}_exact_match"] = float(metrics["exact_match_accuracy"])
    if all(name in suite_metrics for name in PRIMARY_COMPOSITION_SUITES):
        summary["comp_observed_combos_exact_match"] = suite_metrics[
            "comp_observed_combos"]["exact_match_accuracy"]
        summary["comp_unseen_combos_exact_match"] = suite_metrics[
            "comp_unseen_combos"]["exact_match_accuracy"]
        summary["comp_unseen_structures_exact_match"] = suite_metrics[
            "comp_unseen_structures"]["exact_match_accuracy"]
        summary["heldout_composition_exact_match"] = _mean(
            [suite_metrics[name]["exact_match_accuracy"] for name in PRIMARY_COMPOSITION_SUITES])
        summary["heldout_unseen_combination_and_structure_exact_match"] = _mean(
            [suite_metrics["comp_unseen_combos"]["exact_match_accuracy"],
             suite_metrics["comp_unseen_structures"]["exact_match_accuracy"]])
        summary["generalization_gap_composition"] = (
            suite_metrics["comp_observed_combos"]["exact_match_accuracy"]
            - suite_metrics["comp_unseen_structures"]["exact_match_accuracy"])
    if "comp_extrapolation" in suite_metrics:
        summary["composition_extrapolation_exact_match"] = suite_metrics[
            "comp_extrapolation"]["exact_match_accuracy"]
    for depth, name in zip(("2", "3", "4"), DEPTH_SUITES):
        if name in suite_metrics:
            summary[f"depth_{depth}_exact_match"] = suite_metrics[name]["exact_match_accuracy"]
    if "retention_combined" in suite_metrics:
        summary["retention_combined_exact_match"] = suite_metrics[
            "retention_combined"]["exact_match_accuracy"]
    if all(name in suite_metrics for name in M1_SUITES):
        summary["m1_communication_exact_match"] = _mean(
            [suite_metrics[name]["exact_match_accuracy"] for name in M1_SUITES])
        for name in M1_SUITES:
            summary[f"{name}_exact_match"] = suite_metrics[name]["exact_match_accuracy"]

    latency = arm_result.get("latency", {})
    if latency:
        if "mean_primitive_ms_per_sample" in latency:
            summary["mean_primitive_latency_ms_per_sample"] = float(
                latency["mean_primitive_ms_per_sample"])
        if "mean_suite_ms_per_sample" in latency:
            summary["mean_suite_latency_ms_per_sample"] = float(
                latency["mean_suite_ms_per_sample"])
    # Activation counts from per-template metadata.
    unique_counts, node_counts, weights = [], [], []
    for result in suites.values():
        for item in result.get("per_template", []):
            unique_counts.append(item.get("unique_models", 0))
            node_counts.append(item.get("node_count", 0))
            weights.append(item.get("count", 1))
    if weights:
        summary["mean_unique_activated_models"] = float(
            np.average(unique_counts, weights=weights))
        summary["mean_activated_model_nodes"] = float(np.average(node_counts, weights=weights))
    summary["_primitive_by_op"] = primitive_by_op
    summary["_suite_metrics"] = suite_metrics
    return summary


def summarize_retention_arm(arm: Mapping[str, Any]) -> dict[str, Any]:
    old_before = arm.get("old_ops_before", {})
    old_after = arm.get("old_ops_after", {})
    new_ops = arm.get("new_ops", {})
    summary = {
        "old_capability_retention": arm.get("old_capability_retention"),
        "retention_combined_exact_match": arm.get("retention_combined_exact_match"),
        "retention_combined_mae": arm.get("retention_combined_mae"),
        "old_before_exact_match": _mean(
            [old_before[op]["test"]["exact_match_accuracy"] for op in old_before])
        if old_before else None,
        "old_after_exact_match": _mean(
            [old_after[op]["test"]["exact_match_accuracy"] for op in old_after])
        if old_after else None,
        "old_after_extrapolation_exact_match": _mean(
            [old_after[op]["extrapolation"]["exact_match_accuracy"] for op in old_after])
        if old_after else None,
        "new_capability_exact_match": _mean(
            [new_ops[op]["test"]["exact_match_accuracy"] for op in new_ops])
        if new_ops else None,
        "new_capability_extrapolation_exact_match": _mean(
            [new_ops[op]["extrapolation"]["exact_match_accuracy"] for op in new_ops])
        if new_ops else None,
        "frozen_checkpoints_unchanged": arm.get("frozen_checkpoints_unchanged"),
        "old_weights_modified": arm.get("old_weights_modified"),
        "isolated_performance_unchanged": arm.get("isolated_performance_unchanged"),
        "isolated_degradation_max_abs": arm.get("isolated_degradation_max_abs"),
        "routing_compatible": arm.get("routing_compatible"),
        "interface_compatible": arm.get("interface_compatible"),
        "old_models_discoverable": arm.get("old_models_discoverable"),
        "new_models_discoverable": arm.get("new_models_discoverable"),
        "total_parameters": arm.get("total_parameters"),
        "active_parameters_per_call": arm.get("active_parameters_per_call"),
        "parameter_growth": arm.get("parameters", {}).get("growth"),
        "new_stage_train_seconds": arm.get("training_cost", {}).get(
            "new_stage", {}).get("total_train_seconds"),
        "new_stage_examples_seen": arm.get("training_cost", {}).get(
            "new_stage", {}).get("total_examples_seen"),
        "new_stage_new_examples_seen": arm.get("training_cost", {}).get(
            "new_stage", {}).get("new_examples_seen"),
        "new_stage_estimated_flops": arm.get("training_cost", {}).get(
            "new_stage", {}).get("estimated_training_flops"),
        "total_train_seconds": arm.get("training_cost", {}).get(
            "total", {}).get("total_train_seconds"),
        "checkpoint_size_bytes": arm.get("checkpoint_size_bytes"),
        "checkpoint_load_ms": (
            arm.get("checkpoints", {}).get("stage2", {}).get("checkpoint_load_ms")
            if "checkpoints" in arm else arm.get("checkpoint_load_ms_mean")),
    }
    return summary


def _flatten_numeric(mapping: Mapping[str, Any]) -> dict[str, float]:
    return {key: float(value) for key, value in mapping.items()
            if not key.startswith("_") and isinstance(value, (int, float))
            and not isinstance(value, bool)}


def _aggregate_group(per_seed: Mapping[str, Mapping[str, Any]],
                     skip_keys: Sequence[str] = ()) -> dict[str, Any]:
    keys: list[str] = []
    for summary in per_seed.values():
        for key in summary:
            if not key.startswith("_") and key not in skip_keys and key not in keys:
                keys.append(key)
    mean: dict[str, Any] = {}
    std: dict[str, Any] = {}
    for key in keys:
        values = [summary.get(key) for summary in per_seed.values()]
        if values and all(isinstance(v, bool) for v in values):
            mean[key] = bool(all(values))
            std[key] = None
            continue
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not numeric or len(numeric) != len(values):
            # Undefined or unavailable for at least one seed.
            mean[key] = None
            std[key] = None
            continue
        m, s = mean_std(numeric)
        mean[key] = m
        std[key] = s
    return {"per_seed": {str(seed): dict(summary) for seed, summary in per_seed.items()},
            "mean": mean, "std": std}


def compute_aggregate(seed_results: Mapping[int, Mapping[str, Any]],
                      protocol: MeshProtocol, config: MeshConceptConfig,
                      *, formal_protocol_run: bool, mismatches: Sequence[str],
                      symbolic_summary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate per-seed results, apply pre-registered criteria and decide."""
    seeds = sorted(int(seed) for seed in seed_results)
    per_arm_seed: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in MAIN_ARMS}
    for seed in seeds:
        arms = seed_results[seed]["arms"]
        for arm in MAIN_ARMS:
            per_arm_seed[arm][seed] = summarize_arm(arms[arm])

    arms_aggregate: dict[str, Any] = {}
    for arm in MAIN_ARMS:
        group = _aggregate_group(per_arm_seed[arm], skip_keys=("_primitive_by_op", "_suite_metrics"))
        # Aggregate nested per-op and per-suite metrics.
        op_names = sorted({op for summary in per_arm_seed[arm].values()
                           for op in summary.get("_primitive_by_op", {})})
        primitive_by_op: dict[str, Any] = {}
        for op in op_names:
            items = [summary["_primitive_by_op"][op] for summary in per_arm_seed[arm].values()
                     if op in summary.get("_primitive_by_op", {})]
            keys = sorted(items[0]) if items else []
            primitive_by_op[op] = {
                key: {"mean": mean_std([item[key] for item in items])[0],
                      "std": mean_std([item[key] for item in items])[1],
                      "per_seed": {str(seed): per_arm_seed[arm][seed]["_primitive_by_op"][op][key]
                                   for seed in seeds}}
                for key in keys
            }
        suite_names = sorted({name for summary in per_arm_seed[arm].values()
                              for name in summary.get("_suite_metrics", {})})
        suite_metrics: dict[str, Any] = {}
        for suite_name in suite_names:
            items = [summary["_suite_metrics"][suite_name]
                     for summary in per_arm_seed[arm].values()
                     if suite_name in summary.get("_suite_metrics", {})]
            keys = sorted(items[0]) if items else []
            suite_metrics[suite_name] = {
                key: {"mean": mean_std([item[key] for item in items])[0],
                      "std": mean_std([item[key] for item in items])[1],
                      "per_seed": {str(seed): per_arm_seed[arm][seed]["_suite_metrics"][suite_name][key]
                                   for seed in seeds}}
                for key in keys
            }
        arms_aggregate[arm] = {**group, "primitive_by_op": primitive_by_op,
                               "suite_metrics": suite_metrics}

    # Retention aggregation.
    retention_per_arm_seed: dict[str, dict[int, dict[str, Any]]] = {
        arm: {} for arm in RETENTION_ARMS}
    for seed in seeds:
        retention = seed_results[seed].get("retention", {"arms": {}})
        for arm in RETENTION_ARMS:
            if arm in retention.get("arms", {}):
                retention_per_arm_seed[arm][seed] = summarize_retention_arm(
                    retention["arms"][arm])
    retention_aggregate: dict[str, Any] = {}
    for arm in RETENTION_ARMS:
        retention_aggregate[arm] = _aggregate_group(retention_per_arm_seed[arm])

    # Reproducibility hash check (recorded during benchmark for seed 42).
    retrain_ok = any(
        bool(seed_results[seed].get("reproducibility", {}).get(
            "mesh_add_retrain_state_hash_match", False))
        for seed in seeds)
    reproducibility = {
        "seed42_retrain_hash_match": retrain_ok,
    }

    criteria = _evaluate_criteria(
        protocol, arms_aggregate, retention_aggregate, seeds, reproducibility)
    decision = _decide(protocol, criteria, formal_protocol_run, mismatches)

    return {
        "seeds": seeds,
        "arms": arms_aggregate,
        "retention": retention_aggregate,
        "symbolic_reference": dict(symbolic_summary) if symbolic_summary else None,
        "criteria": criteria,
        "decision": decision,
    }


def _per_seed_metric(aggregate: Mapping[str, Any], arm: str, key: str,
                     group: str | None = "arms") -> dict[str, Any]:
    entry = aggregate[group][arm] if group else aggregate[arm]
    return {"mean": entry["mean"].get(key), "std": entry["std"].get(key),
            "per_seed": {seed: values.get(key) for seed, values in entry["per_seed"].items()}}


def _evaluate_criteria(protocol: MeshProtocol, arms: Mapping[str, Any],
                       retention: Mapping[str, Any], seeds: Sequence[int],
                       reproducibility: Mapping[str, Any]) -> dict[str, Any]:
    thresholds = protocol.thresholds
    add_sub_threshold = float(thresholds["add_sub_in_domain_exact_match_min"])
    comp_threshold = float(thresholds["heldout_composition_exact_match_min"])
    mesh_add_sub = _per_seed_metric(arms, "mesh", "add_sub_in_domain_exact_match", group=None)
    mesh_comp = _per_seed_metric(arms, "mesh", "heldout_composition_exact_match", group=None)
    add_sub_pass = (mesh_add_sub["mean"] is not None
                    and mesh_add_sub["mean"] >= add_sub_threshold)
    comp_pass = mesh_comp["mean"] is not None and mesh_comp["mean"] >= comp_threshold

    frozen_per_seed = {str(seed): bool(values.get("frozen_checkpoints_unchanged"))
                       for seed, values in retention["mesh"]["per_seed"].items()}
    frozen_ok = bool(frozen_per_seed) and all(frozen_per_seed.values())

    isolated_per_seed = {str(seed): values.get("isolated_degradation_max_abs")
                         for seed, values in retention["mesh"]["per_seed"].items()}
    tolerance = float(thresholds["max_isolated_frozen_degradation"])
    isolated_values = [float(v) for v in isolated_per_seed.values() if v is not None]
    isolated_ok = (len(isolated_values) == len(isolated_per_seed)
                   and all(v <= tolerance for v in isolated_values)
                   and all(bool(values.get("isolated_performance_unchanged"))
                           for values in retention["mesh"]["per_seed"].values()))

    all_seeds_meet_accuracy = bool(
        mesh_add_sub["per_seed"] and mesh_comp["per_seed"]
        and all(v is not None and v >= add_sub_threshold
                for v in mesh_add_sub["per_seed"].values())
        and all(v is not None and v >= comp_threshold
                for v in mesh_comp["per_seed"].values()))
    reproducible_ok = (
        all_seeds_meet_accuracy
        and (not thresholds["reproducibility"]["require_seed42_retrain_hash_match"]
             or bool(reproducibility["seed42_retrain_hash_match"])))

    # Primary advantage 1: held-out composition vs strongest non-mesh neural baseline (mean).
    dense_arm_means = {
        arm: arms[arm]["mean"].get("heldout_composition_exact_match")
        for arm in DENSE_BASELINE_ARMS
        if arms[arm]["mean"].get("heldout_composition_exact_match") is not None
    }
    strongest_comp_arm = max(dense_arm_means, key=dense_arm_means.get) if dense_arm_means else None
    comp_cfg = thresholds["advantage"]["composition"]
    if strongest_comp_arm is not None and mesh_comp["mean"] is not None:
        comp_baseline = _per_seed_metric(arms, strongest_comp_arm,
                                         "heldout_composition_exact_match", group=None)
        paired = {seed: mesh_comp["per_seed"][seed] - comp_baseline["per_seed"][seed]
                  for seed in comp_baseline["per_seed"]
                  if mesh_comp["per_seed"].get(seed) is not None
                  and comp_baseline["per_seed"].get(seed) is not None}
        positive_fraction = (sum(1 for value in paired.values() if value > 0)
                             / max(len(paired), 1)) if paired else 0.0
        improvement = mesh_comp["mean"] - comp_baseline["mean"]
        comp_advantage_ok = bool(
            improvement is not None
            and improvement >= float(comp_cfg["min_absolute_improvement"])
            and positive_fraction >= float(comp_cfg["min_positive_seed_fraction"]))
    else:
        comp_baseline = {"mean": None, "per_seed": {}}
        paired = {}
        positive_fraction = 0.0
        improvement = None
        comp_advantage_ok = False

    # Primary advantage 2: retention vs strongest sequential monolithic baseline (mean).
    seq_means = {
        arm: retention[arm]["mean"].get("old_capability_retention")
        for arm in SEQUENTIAL_RETENTION_ARMS
        if retention[arm]["mean"].get("old_capability_retention") is not None
    }
    strongest_ret_arm = max(seq_means, key=seq_means.get) if seq_means else None
    ret_cfg = thresholds["advantage"]["retention"]
    mesh_ret = _per_seed_metric(retention, "mesh", "old_capability_retention", group=None)
    if strongest_ret_arm is not None and mesh_ret["mean"] is not None:
        ret_baseline = _per_seed_metric(retention, strongest_ret_arm,
                                        "old_capability_retention", group=None)
        ret_paired = {
            seed: mesh_ret["per_seed"][seed] - ret_baseline["per_seed"][seed]
            for seed in ret_baseline["per_seed"]
            if mesh_ret["per_seed"].get(seed) is not None
            and ret_baseline["per_seed"].get(seed) is not None}
        ret_positive_fraction = (sum(1 for value in ret_paired.values() if value > 0)
                                 / max(len(ret_paired), 1)) if ret_paired else 0.0
        ret_improvement = mesh_ret["mean"] - ret_baseline["mean"]
        ret_advantage_ok = bool(
            ret_improvement is not None
            and ret_improvement >= float(ret_cfg["min_absolute_improvement"])
            and ret_positive_fraction >= float(ret_cfg["min_positive_seed_fraction"]))
    else:
        ret_baseline = {"mean": None, "per_seed": {}}
        ret_paired = {}
        ret_positive_fraction = 0.0
        ret_improvement = None
        ret_advantage_ok = False

    # Primary advantage 3: active parameters per call vs Baseline A (monolithic).
    active_cfg = thresholds["advantage"]["active_parameters"]
    mesh_active = arms["mesh"]["mean"].get("active_parameters_per_call")
    base_a_active = arms["monolithic"]["mean"].get("active_parameters_per_call")
    mesh_total = arms["mesh"]["mean"].get("total_parameters")
    base_a_total = arms["monolithic"]["mean"].get("total_parameters")
    active_fraction = (mesh_active / base_a_active) if mesh_active and base_a_active else None
    total_diff_fraction = (abs(mesh_total - base_a_total) / mesh_total
                           if mesh_total and base_a_total else None)
    active_advantage_ok = bool(
        active_fraction is not None and total_diff_fraction is not None
        and active_fraction <= float(active_cfg["max_fraction_of_baseline_a_active_params"])
        and total_diff_fraction <= float(
            active_cfg["max_total_parameter_budget_difference_fraction"]))

    advantage_any = bool(comp_advantage_ok or ret_advantage_ok or active_advantage_ok)
    return {
        "add_sub_in_domain_exact_match": {
            "threshold_min": add_sub_threshold, **mesh_add_sub, "satisfied": bool(add_sub_pass)},
        "heldout_composition_exact_match": {
            "threshold_min": comp_threshold, **mesh_comp, "satisfied": bool(comp_pass)},
        "frozen_checkpoints_unchanged": {
            "per_seed": frozen_per_seed, "satisfied": bool(frozen_ok)},
        "isolated_frozen_models_no_degradation": {
            "max_degradation_allowed": tolerance,
            "per_seed_max_abs_degradation": isolated_per_seed, "satisfied": bool(isolated_ok)},
        "reproducible_across_seeds": {
            "all_seeds_meet_accuracy_thresholds": bool(all_seeds_meet_accuracy),
            "seed42_retrain_hash_match": bool(reproducibility["seed42_retrain_hash_match"]),
            "satisfied": bool(reproducible_ok)},
        "primary_advantage": {
            "composition": {
                "comparator_arm": strongest_comp_arm,
                "mesh_mean": mesh_comp["mean"],
                "baseline_mean": comp_baseline["mean"],
                "absolute_improvement": improvement,
                "paired_per_seed": {str(k): v for k, v in paired.items()},
                "positive_seed_fraction": positive_fraction,
                "min_absolute_improvement": float(comp_cfg["min_absolute_improvement"]),
                "min_positive_seed_fraction": float(comp_cfg["min_positive_seed_fraction"]),
                "satisfied": bool(comp_advantage_ok)},
            "retention": {
                "comparator_arm": strongest_ret_arm,
                "mesh_mean": mesh_ret["mean"],
                "baseline_mean": ret_baseline["mean"],
                "absolute_improvement": ret_improvement,
                "paired_per_seed": {str(k): v for k, v in ret_paired.items()},
                "positive_seed_fraction": ret_positive_fraction,
                "min_absolute_improvement": float(ret_cfg["min_absolute_improvement"]),
                "min_positive_seed_fraction": float(ret_cfg["min_positive_seed_fraction"]),
                "satisfied": bool(ret_advantage_ok)},
            "active_parameters": {
                "mesh_active_parameters_per_call": mesh_active,
                "baseline_a_active_parameters_per_call": base_a_active,
                "active_parameter_fraction": active_fraction,
                "mesh_total_parameters": mesh_total,
                "baseline_a_total_parameters": base_a_total,
                "total_parameter_budget_difference_fraction": total_diff_fraction,
                "max_fraction": float(active_cfg["max_fraction_of_baseline_a_active_params"]),
                "max_total_budget_difference": float(
                    active_cfg["max_total_parameter_budget_difference_fraction"]),
                "satisfied": bool(active_advantage_ok)},
            "any_satisfied": advantage_any,
        },
        "all_criteria_satisfied": bool(
            add_sub_pass and comp_pass and frozen_ok and isolated_ok and reproducible_ok
            and advantage_any),
    }


def _decide(protocol: MeshProtocol, criteria: Mapping[str, Any],
            formal: bool, mismatches: Sequence[str]) -> dict[str, Any]:
    if not formal:
        return {
            "protocol_compliant": False,
            "mismatches": list(mismatches),
            "recommendation": "not_a_formal_run",
            "informational_criteria_only": True,
            "reasons": [
                "Runtime settings differ from the pre-registered protocol; results are "
                "exploratory and must not be used for promotion decisions.",
                "Mismatched fields: " + ", ".join(mismatches),
            ],
        }
    integrity_ok = (criteria["frozen_checkpoints_unchanged"]["satisfied"]
                    and criteria["isolated_frozen_models_no_degradation"]["satisfied"])
    accuracy_ok = (criteria["add_sub_in_domain_exact_match"]["satisfied"]
                   and criteria["heldout_composition_exact_match"]["satisfied"])
    all_ok = criteria["all_criteria_satisfied"]
    reasons: list[str] = []
    if all_ok:
        recommendation = "proceed"
        reasons.append("All pre-registered Phase 1 criteria and at least one primary "
                       "advantage metric are satisfied.")
    elif not integrity_ok:
        recommendation = "stop"
        reasons.append("A hard integrity criterion failed (frozen checkpoints or isolated "
                       "frozen-model performance). Stop and investigate before any further milestone.")
    elif not accuracy_ok:
        recommendation = "stop"
        failed = []
        if not criteria["add_sub_in_domain_exact_match"]["satisfied"]:
            failed.append("add/sub in-domain exact-match threshold")
        if not criteria["heldout_composition_exact_match"]["satisfied"]:
            failed.append("held-out composition exact-match threshold")
        reasons.append("Primary accuracy criteria failed: " + "; ".join(failed)
                       + ". Record the failure, do not proceed to M3, and investigate.")
    else:
        recommendation = "revise"
        if not criteria["reproducible_across_seeds"]["satisfied"]:
            reasons.append("Reproducibility criterion is not satisfied across all seeds.")
        if not criteria["primary_advantage"]["any_satisfied"]:
            reasons.append("No pre-registered primary advantage over the baselines was "
                           "satisfied, although accuracy and integrity criteria passed.")
        if not reasons:
            reasons.append("Some criteria remain unsatisfied; revise the research question "
                           "without changing thresholds ex post.")
    return {
        "protocol_compliant": True,
        "mismatches": [],
        "recommendation": recommendation,
        "informational_criteria_only": False,
        "reasons": reasons,
        "protocol_sha256": protocol.protocol_sha256,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        if digits == 0:
            return f"{value:,.0f}"
        if abs(value) >= 1000:
            return f"{value:,.1f}"
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_mean_std(mean: Any, std: Any, digits: int = 4) -> str:
    if mean is None:
        return "n/a"
    if std is None:
        return _fmt(mean, digits)
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_report(protocol: MeshProtocol, config: MeshConceptConfig,
                  aggregate: Mapping[str, Any], seed_results: Mapping[int, Mapping[str, Any]],
                  environment: Mapping[str, Any], dataset_manifest: Mapping[str, Any],
                  symbolic_reference: Mapping[str, Any] | None) -> str:
    """Render the required research report from measured results only."""
    arms = aggregate["arms"]
    retention = aggregate["retention"]
    criteria = aggregate["criteria"]
    decision = aggregate["decision"]
    seeds = aggregate["seeds"]
    lines: list[str] = []
    lines.append(f"# MeshConcept Phase 1 research report — {protocol.protocol_id}")
    lines.append("")
    lines.append(f"- Protocol SHA-256: `{protocol.protocol_sha256}`")
    lines.append(f"- Formal protocol-compliant run: **{_fmt(decision['protocol_compliant'])}**")
    if not decision["protocol_compliant"]:
        lines.append(f"- Protocol mismatches: {', '.join(decision.get('mismatches', [])) or 'none'}")
    lines.append(f"- Seeds: {', '.join(str(seed) for seed in seeds)}")
    lines.append(f"- Protocol settings: steps per primitive/micro-model {protocol.steps}; "
                 f"composition fine-tuning steps (dense baselines) {protocol.composition_steps}; "
                 f"batch size {protocol.batch_size}; seeds {', '.join(str(s) for s in protocol.seeds)}")
    lines.append(f"- Effective run settings: steps {config.steps}; composition steps "
                 f"{config.composition_steps}; batch size {config.batch_size}; seeds "
                 f"{', '.join(str(s) for s in config.seeds)}")
    resolved_device = environment.get("resolved_device") or config.device
    if str(resolved_device).startswith("cuda"):
        device_description = f"{resolved_device} ({environment.get('cuda_device_name') or 'CUDA'})"
    else:
        device_description = f"{resolved_device} (CPU; CUDA device present: " \
                             f"{_fmt(environment.get('cuda_available'))})"
    lines.append(f"- Device: {device_description}")
    lines.append(f"- Implementation commit: `{environment.get('git_commit', 'unknown')}`")
    lines.append(f"- Generated at: {environment.get('timestamp_utc', 'unknown')}")
    lines.append("")

    lines.append("## 1. Research hypothesis")
    lines.append("")
    lines.append("Can intelligence, learning and generalization emerge from the composition of "
                 "independently trained miniature neural networks, each owning its own weights and "
                 "communicating through standardized numerical interfaces, rather than from a single "
                 "monolithic network? Phase 1 tests whether independent micro-models provide a "
                 "measurable advantage in compositional generalization, knowledge retention, or "
                 "parameter efficiency while matching a single-network baseline on primitive accuracy. "
                 "A negative result is an acceptable outcome and is reported without post-hoc "
                 "criterion changes.")
    lines.append("")

    lines.append("## 2. Experimental methodology")
    lines.append("")
    lines.append("- **Micro-model architecture (reference):** 8 -> 16 -> 16 -> 8 MLP with ReLU, "
                 "552 trainable parameters, independent weights per model. Input vector slot 0/1 hold "
                 "operands; output vector slot 0 holds the result. No normalization (identity rule).")
    lines.append("- **Primitive capabilities (M0):** add, sub, mul, div (|b| >= 1), min, max, gt, lt, "
                 "abs, neg. Capabilities are assigned manually; no emergent specialization is claimed.")
    lines.append(f"- **Numerical domain:** integer operands in "
                 f"[{protocol.domain['train_min']}, {protocol.domain['train_max']}]; extrapolation "
                 f"operands in [{protocol.domain['extrapolation_min']}, "
                 f"{protocol.domain['extrapolation_max']}] with at least one used operand outside the "
                 f"training range. Exact-match uses round-half-away-from-zero. Expression division "
                 f"requires |denominator| >= {protocol.domain['min_abs_denominator']}.")
    lines.append("- **Splits:** deterministic complete-grid partition per primitive: 60% train, 15% "
                 "validation, 25% held-out test; extrapolation pairs are drawn disjointly from the "
                 "wider range. Validation selects the best checkpoint; held-out test data is never "
                 "used for selection or tuning.")
    lines.append("- **Seeds:** five model/order seeds (42–46) sharing the same frozen datasets and "
                 "evaluation suites; every arm is paired by seed.")
    lines.append("- **MeshConcept arm:** each of the 10 micro-models is trained independently on its "
                 "own primitive data only. Evaluation uses deterministic **oracle routing** through "
                 "explicit DAGs; this is an oracle-routing control, not learned routing or evidence of "
                 "learned reasoning. Composition examples are never shown to mesh micro-models.")
    lines.append("- **M1 communication:** deterministic graphs Add->Multiply, Subtract->Absolute, "
                 "Multiply->Greater-than and the full diamond (Add/Sub)->Multiply; intermediate "
                 "outputs, activated models, messages and latency are traced.")
    lines.append("- **M2 compositional generalization:** programmatically generated expression suites "
                 "separate previously observed op combinations (the four dense-baseline training "
                 "templates, fresh operands), unseen op combinations, unseen expression structures, "
                 "expression depth 2–4, numerical range (in-domain vs extrapolation) and number of "
                 "activated models. Test expression structures are excluded from composition training.")
    lines.append("- **Dense composition training:** Baselines A and D receive extra unrolled "
                 "oracle-routed fine-tuning on the four `COMPOSITION_TRAIN_TEMPLATES` with fresh "
                 "in-domain operands only; MeshConcept receives no composition training.")
    lines.append("- **Training budget conditions:** each mesh micro-model and each primary dense arm "
                 "receives the same number of optimizer steps per model (matched per-model steps). "
                 "Because dense baselines mix all operations, they see fewer examples per operation; "
                 "the `*_matched_examples` arms train dense baselines for "
                 f"{protocol.matched_examples_multiplier}x primitive steps and "
                 f"{protocol.matched_examples_multiplier}x composition steps to match per-operation "
                 "examples at higher compute. These are separate, explicitly labelled comparison "
                 "conditions and are not treated as equivalent.")
    lines.append("- **Retention experiment:** five old capabilities (add, sub, mul, abs, neg) are "
                 "trained first; five new capabilities (div, min, max, gt, lt) are then introduced. "
                 "MeshConcept freezes old checkpoints, trains only new micro-models and re-evaluates "
                 "old capabilities plus the `retention_combined` suite that mixes old and new "
                 "operations. Monolithic sequential fine-tuning without replay and with 50/50 replay "
                 "(same new examples plus equal replay examples per step) are compared, including "
                 "matched-example variants.")
    lines.append("")

    lines.append("## 3. Baseline configurations")
    lines.append("")
    arch = protocol.baselines
    mono = arms["monolithic"]["mean"]
    modular = arms["modular"]["mean"]
    tparams = arms["mesh"]["mean"]
    rows = [
        ["A — Monolithic MLP (`monolithic`)",
         f"18->{arch['monolithic']['hidden_dim']}->{arch['monolithic']['hidden_dim']}->8, ReLU, "
         "op one-hot input, oracle op id",
         _fmt(mono.get("total_parameters"), 0), _fmt(mono.get("active_parameters_per_call"), 0),
         "primitives + composition fine-tune"],
        ["D — Shared trunk + expert heads (`modular`)",
         f"8->{arch['modular']['trunk_hidden']}->{arch['modular']['trunk_hidden']} shared trunk + "
         f"10 heads {arch['modular']['trunk_hidden']}->{arch['modular']['head_hidden']}->8, oracle head",
         _fmt(modular.get("total_parameters"), 0),
         _fmt(modular.get("active_parameters_per_call"), 0),
         "primitives + composition fine-tune"],
        ["B — MeshConcept (`mesh`)",
         "10 independent 8->16->16->8 MLPs (552 params each), oracle routing",
         _fmt(tparams.get("total_parameters"), 0),
         _fmt(tparams.get("active_parameters_per_call"), 0),
         "primitives only (no composition training)"],
        ["C — Symbolic execution (`symbolic`)",
         "Exact deterministic arithmetic (correctness reference, not learned)",
         "0", "0", "none (not a learned system)"],
    ]
    lines.append(_markdown_table(
        ["System", "Architecture", "Total params", "Active params/call", "Training data"], rows))
    lines.append("")
    lines.append("Additional controls: `monolithic_no_composition` / `modular_no_composition` are "
                 "snapshots before composition fine-tuning; `monolithic_matched_examples` / "
                 "`modular_matched_examples` use the matched-examples budget. The monolithic network "
                 "is the mandatory Baseline A; the shared-trunk MoE is the mandatory conventional "
                 "modular Baseline D; symbolic execution is Baseline C and is never presented as "
                 "learned intelligence.")
    lines.append("")
    if symbolic_reference:
        lines.append(f"Symbolic correctness reference: held-out primitive exact-match "
                     f"{_fmt(symbolic_reference.get('primitive_test_exact_match'))}, mean held-out "
                     f"composition exact-match {_fmt(symbolic_reference.get('heldout_composition_exact_match'))}; "
                     f"dataset target verification fraction "
                     f"{_fmt(dataset_manifest.get('symbolic_verification', {}).get('min_suite_match_fraction'))}.")
        lines.append("")

    lines.append("## 4. Results")
    lines.append("")
    lines.append("All values are mean ± sample standard deviation across the five seeds unless noted. "
                 "`n/a` means the metric is unavailable or undefined; no values are fabricated.")
    lines.append("")
    lines.append("### 4.1 M0 — Independent primitive micro-models / dense baselines")
    lines.append("")
    rows = []
    for arm in MAIN_ARMS:
        m = arms[arm]["mean"]
        s = arms[arm]["std"]
        rows.append([
            arm,
            _fmt_mean_std(m.get("add_sub_in_domain_exact_match"),
                          s.get("add_sub_in_domain_exact_match")),
            _fmt_mean_std(m.get("primitive_test_exact_match"), s.get("primitive_test_exact_match")),
            _fmt_mean_std(m.get("primitive_test_mae"), s.get("primitive_test_mae")),
            _fmt_mean_std(m.get("primitive_test_mse"), s.get("primitive_test_mse")),
            _fmt_mean_std(m.get("primitive_extrapolation_exact_match"),
                          s.get("primitive_extrapolation_exact_match")),
            _fmt_mean_std(m.get("generalization_gap_primitive"),
                          s.get("generalization_gap_primitive")),
        ])
    lines.append(_markdown_table(
        ["Arm", "Add/Sub in-domain exact", "All primitives exact", "Primitive MAE",
         "Primitive test loss (MSE)", "Extrapolation exact", "Generalization gap"], rows))
    lines.append("")
    lines.append("Per-operation in-domain held-out exact-match (mesh vs mandatory baselines):")
    lines.append("")
    op_names = sorted(arms["mesh"]["primitive_by_op"])
    rows = []
    for op in op_names:
        row = [op]
        for arm in ("mesh", "monolithic", "monolithic_matched_examples", "modular",
                    "modular_matched_examples"):
            entry = arms[arm]["primitive_by_op"].get(op, {}).get("test_exact_match", {})
            row.append(_fmt_mean_std(entry.get("mean"), entry.get("std")))
        lines_row = row
        rows.append(lines_row)
    lines.append(_markdown_table(
        ["Op", "Mesh", "Monolithic", "Monolithic (matched examples)", "Modular",
         "Modular (matched examples)"], rows))
    lines.append("")
    lines.append("Per-operation extrapolation exact-match:")
    lines.append("")
    rows = []
    for op in op_names:
        row = [op]
        for arm in ("mesh", "monolithic", "modular"):
            entry = arms[arm]["primitive_by_op"].get(op, {}).get(
                "extrapolation_exact_match", {})
            row.append(_fmt_mean_std(entry.get("mean"), entry.get("std")))
        rows.append(row)
    lines.append(_markdown_table(["Op", "Mesh", "Monolithic", "Modular"], rows))
    lines.append("")

    lines.append("### 4.2 M1 — Model communication through deterministic graphs")
    lines.append("")
    rows = []
    for arm in MAIN_ARMS:
        m = arms[arm]["mean"]
        rows.append([
            arm,
            _fmt_mean_std(m.get("m1_add_mul_exact_match"), arms[arm]["std"].get("m1_add_mul_exact_match")),
            _fmt_mean_std(m.get("m1_sub_abs_exact_match"), arms[arm]["std"].get("m1_sub_abs_exact_match")),
            _fmt_mean_std(m.get("m1_mul_gt_exact_match"), arms[arm]["std"].get("m1_mul_gt_exact_match")),
            _fmt_mean_std(m.get("m1_full_diamond_exact_match"), arms[arm]["std"].get("m1_full_diamond_exact_match")),
            _fmt_mean_std(m.get("mean_primitive_latency_ms_per_sample"),
                          arms[arm]["std"].get("mean_primitive_latency_ms_per_sample"), 5),
        ])
    lines.append(_markdown_table(
        ["Arm", "Add->Mul", "Sub->Abs", "Mul->Gt", "Full diamond",
         "Primitive latency (ms/sample)"], rows))
    lines.append("")
    trace_info = dataset_manifest.get("trace_files", [])
    lines.append(f"Execution traces (intermediate outputs, ConceptMessage payloads, activated model "
                 f"ids, per-node latency) are stored under `execution_traces/`: "
                 f"{', '.join(f'`{name}`' for name in trace_info) if trace_info else 'none recorded'}. "
                 "Trace payloads use the explicit `mesh.vector8.scalar.v1` schema and optional "
                 "confidence remains unset (uncalibrated).")
    lines.append("")

    lines.append("### 4.3 M2 — Compositional generalization")
    lines.append("")
    rows = []
    for arm in MAIN_ARMS:
        m = arms[arm]["mean"]
        s = arms[arm]["std"]
        rows.append([
            arm,
            _fmt_mean_std(m.get("comp_observed_combos_exact_match"), s.get("comp_observed_combos_exact_match")),
            _fmt_mean_std(m.get("comp_unseen_combos_exact_match"), s.get("comp_unseen_combos_exact_match")),
            _fmt_mean_std(m.get("comp_unseen_structures_exact_match"), s.get("comp_unseen_structures_exact_match")),
            _fmt_mean_std(m.get("heldout_composition_exact_match"), s.get("heldout_composition_exact_match")),
            _fmt_mean_std(m.get("composition_extrapolation_exact_match"), s.get("composition_extrapolation_exact_match")),
            _fmt_mean_std(m.get("generalization_gap_composition"), s.get("generalization_gap_composition")),
        ])
    lines.append(_markdown_table(
        ["Arm", "Observed combos", "Unseen combos", "Unseen structures",
         "Held-out composition mean", "Composition extrapolation",
         "Gen. gap (observed - unseen structure)"], rows))
    lines.append("")
    lines.append("Expression-depth curve (in-domain, mean exact-match across seeds):")
    lines.append("")
    rows = []
    for arm in MAIN_ARMS:
        m = arms[arm]["mean"]
        s = arms[arm]["std"]
        rows.append([
            arm,
            _fmt_mean_std(m.get("depth_2_exact_match"), s.get("depth_2_exact_match")),
            _fmt_mean_std(m.get("depth_3_exact_match"), s.get("depth_3_exact_match")),
            _fmt_mean_std(m.get("depth_4_exact_match"), s.get("depth_4_exact_match")),
            _fmt_mean_std(m.get("mean_unique_activated_models"),
                          s.get("mean_unique_activated_models"), 2),
            _fmt_mean_std(m.get("mean_activated_model_nodes"),
                          s.get("mean_activated_model_nodes"), 2),
        ])
    lines.append(_markdown_table(
        ["Arm", "Depth 2", "Depth 3", "Depth 4", "Mean unique activated models",
         "Mean activated model nodes"], rows))
    lines.append("")
    lines.append("Observed combo count per suite and per-template activation counts are recorded in "
                 "`metrics.json` (`suite_metrics[*].activated_model_range` / per-template info). "
                 "All composition suites are unseen by MeshConcept during training by construction.")
    lines.append("")

    lines.append("### 4.4 Continual learning — basic retention experiment")
    lines.append("")
    rows = []
    for arm in RETENTION_ARMS:
        if arm not in retention:
            continue
        m = retention[arm]["mean"]
        s = retention[arm]["std"]
        rows.append([
            arm,
            _fmt_mean_std(m.get("old_before_exact_match"), s.get("old_before_exact_match")),
            _fmt_mean_std(m.get("old_after_exact_match"), s.get("old_after_exact_match")),
            _fmt_mean_std(m.get("old_capability_retention"), s.get("old_capability_retention")),
            _fmt_mean_std(m.get("new_capability_exact_match"), s.get("new_capability_exact_match")),
            _fmt_mean_std(m.get("retention_combined_exact_match"), s.get("retention_combined_exact_match")),
            _fmt(m.get("frozen_checkpoints_unchanged")),
            _fmt(m.get("isolated_performance_unchanged")),
            _fmt_mean_std(m.get("new_stage_train_seconds"), s.get("new_stage_train_seconds"), 2),
            _fmt(m.get("total_parameters"), 0),
        ])
    lines.append(_markdown_table(
        ["Arm", "Old before", "Old after", "Old retention", "New acquisition",
         "Combined suite", "Frozen ckpts unchanged", "Isolated unchanged",
         "New-stage train s", "Total params"], rows))
    lines.append("")
    mesh_ret = retention["mesh"]["mean"]
    lines.append(f"Mesh checkpoint hashes were verified before and after new-capability training: "
                 f"frozen checkpoints unchanged = {_fmt(mesh_ret.get('frozen_checkpoints_unchanged'))}; "
                 f"isolated frozen-model performance unchanged = "
                 f"{_fmt(mesh_ret.get('isolated_performance_unchanged'))}; routing/interface "
                 f"compatibility = {_fmt(mesh_ret.get('routing_compatible'))}/"
                 f"{_fmt(mesh_ret.get('interface_compatible'))}. Combined suite accuracy after adding "
                 f"the new micro-models is reported above, so retention is not inferred from frozen "
                 f"weights alone.")
    lines.append("")

    lines.append("### 4.5 Per-seed individual results")
    lines.append("")
    rows = []
    for seed in seeds:
        arm_summaries = {arm: summarize_arm(seed_results[seed]["arms"][arm]) for arm in MAIN_ARMS}
        ret_mesh = retention["mesh"]["per_seed"].get(str(seed), {})
        rows.append([
            str(seed),
            _fmt(arm_summaries["mesh"].get("add_sub_in_domain_exact_match")),
            _fmt(arm_summaries["mesh"].get("heldout_composition_exact_match")),
            _fmt(arm_summaries["monolithic"].get("heldout_composition_exact_match")),
            _fmt(arm_summaries["modular"].get("heldout_composition_exact_match")),
            _fmt(arm_summaries["mesh"].get("primitive_extrapolation_exact_match")),
            _fmt(ret_mesh.get("old_capability_retention")),
            _fmt(ret_mesh.get("retention_combined_exact_match")),
            _fmt(ret_mesh.get("new_capability_exact_match")),
        ])
    lines.append(_markdown_table(
        ["Seed", "Mesh add/sub", "Mesh held-out comp", "Monolithic comp", "Modular comp",
         "Mesh primitive extrap.", "Mesh old retention", "Mesh combined suite",
         "Mesh new acquisition"], rows))
    lines.append("")
    lines.append("Per-seed values for every reported metric are in `metrics.json` (`arms[*].per_seed`, "
                 "`retention[*].per_seed`) and in `results.csv`.")
    lines.append("")

    lines.append("## 5. Statistical variability and pre-registered criteria")
    lines.append("")
    lines.append("Five seeds are a small sample; sample standard deviations and paired per-seed "
                 "differences are reported descriptively, not as high-powered significance tests.")
    lines.append("")
    rows = []
    for key in ("add_sub_in_domain_exact_match", "heldout_composition_exact_match"):
        c = criteria[key]
        rows.append([key, _fmt(c["threshold_min"]), _fmt_mean_std(c["mean"], c["std"]),
                     _fmt(c["satisfied"])])
    c = criteria["frozen_checkpoints_unchanged"]
    rows.append(["frozen_checkpoints_unchanged", "true", _fmt(c["satisfied"]),
                 _fmt(c["satisfied"])])
    c = criteria["isolated_frozen_models_no_degradation"]
    rows.append(["isolated_frozen_models_no_degradation",
                 f"max <= {_fmt(c['max_degradation_allowed'])}",
                 _fmt(c["per_seed_max_abs_degradation"]), _fmt(c["satisfied"])])
    c = criteria["reproducible_across_seeds"]
    rows.append(["reproducible_across_seeds", "all seeds + seed42 retrain hash",
                 f"all_seeds={_fmt(c['all_seeds_meet_accuracy_thresholds'])}, "
                 f"retrain={_fmt(c['seed42_retrain_hash_match'])}", _fmt(c["satisfied"])])
    lines.append(_markdown_table(["Criterion", "Pre-registered threshold", "Observed", "Satisfied"], rows))
    lines.append("")
    adv = criteria["primary_advantage"]
    rows = []
    for name in ("composition", "retention", "active_parameters"):
        a = adv[name]
        if name == "composition":
            observed = (f"mesh {_fmt(a['mesh_mean'])} vs {_fmt(a['baseline_mean'])} "
                        f"({a['comparator_arm']}); improvement {_fmt(a['absolute_improvement'])}, "
                        f"positive seeds {_fmt(a['positive_seed_fraction'], 2)}")
            threshold = (f"improvement >= {_fmt(a['min_absolute_improvement'])}, positive seeds >= "
                         f"{_fmt(a['min_positive_seed_fraction'], 2)}")
        elif name == "retention":
            observed = (f"mesh {_fmt(a['mesh_mean'])} vs {_fmt(a['baseline_mean'])} "
                        f"({a['comparator_arm']}); improvement {_fmt(a['absolute_improvement'])}, "
                        f"positive seeds {_fmt(a['positive_seed_fraction'], 2)}")
            threshold = (f"improvement >= {_fmt(a['min_absolute_improvement'])}, positive seeds >= "
                         f"{_fmt(a['min_positive_seed_fraction'], 2)}")
        else:
            observed = (f"active fraction {_fmt(a['active_parameter_fraction'])}, total budget "
                        f"diff {_fmt(a['total_parameter_budget_difference_fraction'])}")
            threshold = (f"active fraction <= {_fmt(a['max_fraction'])}, total diff <= "
                         f"{_fmt(a['max_total_budget_difference'])}")
        rows.append([name, threshold, observed, _fmt(a["satisfied"])])
    lines.append(_markdown_table(
        ["Primary advantage metric", "Pre-registered threshold", "Observed", "Satisfied"], rows))
    lines.append("")
    lines.append(f"At least one primary advantage satisfied: **{_fmt(adv['any_satisfied'])}**. "
                 f"All pre-registered criteria satisfied: "
                 f"**{_fmt(criteria['all_criteria_satisfied'])}**.")
    lines.append("")

    lines.append("## 6. Observed failures")
    lines.append("")
    failures: list[str] = []
    if not criteria["add_sub_in_domain_exact_match"]["satisfied"]:
        failures.append(
            f"Mesh add/sub in-domain exact-match mean {_fmt(criteria['add_sub_in_domain_exact_match']['mean'])} "
            f"is below the pre-registered threshold "
            f"{_fmt(criteria['add_sub_in_domain_exact_match']['threshold_min'])}.")
    if not criteria["heldout_composition_exact_match"]["satisfied"]:
        failures.append(
            f"Mesh held-out composition exact-match mean {_fmt(criteria['heldout_composition_exact_match']['mean'])} "
            f"is below the pre-registered threshold "
            f"{_fmt(criteria['heldout_composition_exact_match']['threshold_min'])}.")
    mesh_ops = arms["mesh"]["primitive_by_op"]
    for op in op_names:
        exact = mesh_ops[op]["test_exact_match"]["mean"]
        if exact is not None and exact < 0.99:
            failures.append(f"Mesh primitive `{op}` in-domain exact-match {_fmt(exact)} < 0.99.")
    extrap = arms["mesh"]["mean"].get("primitive_extrapolation_exact_match")
    if extrap is not None and extrap < arms["mesh"]["mean"].get("primitive_test_exact_match", 1.0):
        failures.append(
            f"Numerical extrapolation degraded primitive exact-match from "
            f"{_fmt(arms['mesh']['mean'].get('primitive_test_exact_match'))} to {_fmt(extrap)}.")
    comp_suites = arms["mesh"]["suite_metrics"]
    for suite_name in sorted(comp_suites):
        if suite_name.startswith("comp_") or suite_name.startswith("depth_"):
            value = comp_suites[suite_name]["exact_match_accuracy"]["mean"]
            if value is not None and value < 0.95:
                failures.append(f"Mesh suite `{suite_name}` exact-match {_fmt(value)} < 0.95.")
    if not criteria["frozen_checkpoints_unchanged"]["satisfied"]:
        failures.append("Frozen micro-model checkpoint hashes changed during the retention experiment.")
    if not criteria["isolated_frozen_models_no_degradation"]["satisfied"]:
        failures.append("Isolated frozen micro-model performance degraded after adding new models.")
    if not criteria["reproducible_across_seeds"]["satisfied"]:
        failures.append("Reproducibility criterion (all seeds meet thresholds and seed-42 retrain "
                        "hash match) was not satisfied.")
    if not adv["any_satisfied"]:
        failures.append("No pre-registered primary advantage metric was satisfied.")
    for arm in ("monolithic_sequential", "monolithic_replay",
                "monolithic_sequential_matched_examples", "monolithic_replay_matched_examples"):
        if arm in retention:
            c = retention[arm]["mean"].get("old_capability_retention")
            if c is not None and c < 1.0:
                failures.append(f"Baseline `{arm}` forgot old capabilities: mean retention "
                                f"{_fmt(c)} (new acquisition "
                                f"{_fmt(retention[arm]['mean'].get('new_capability_exact_match'))}).")
    if failures:
        lines.extend(f"- {item}" for item in failures)
    else:
        lines.append("- No pre-registered criterion failed in this run; this does not establish "
                     "general intelligence or any deferred milestone.")
    lines.append("")

    lines.append("## 7. Limitations")
    lines.append("")
    lines.append("- The tasks are tiny synthetic numerical operations with an 8-dimensional explicit "
                 "vector interface; results do not establish natural-language, open-ended or "
                 "large-scale intelligence.")
    lines.append("- Capabilities are assigned manually by the experimenter; oracle routing is a "
                 "deterministic control (no learned router, M3 deferred). MeshConcept receives no "
                 "composition training, whereas dense baselines receive four-template composition "
                 "fine-tuning, so training-data exposure differs and is documented rather than "
                 "hidden.")
    lines.append("- Matched per-model steps, matched active parameters and matched examples cannot "
                 "all hold simultaneously across architectures; both the primary per-model-step "
                 "condition and dense matched-examples arms are reported separately.")
    lines.append("- Five seeds are a small sample; descriptive standard deviations are not a "
                 "substitute for larger confirmatory studies.")
    lines.append("- Retention is a single-step five-old/five-new test with frozen micro-models; full "
                 "continual learning (M6), dynamic allocation (M4), learned routing (M3), NCM (M5) "
                 "and large-scale sparse activation (M7) are deferred and not implemented.")
    lines.append("- Raw inference latency is batched template execution latency; per-sample numbers "
                 "are estimates. Peak memory is process/device-level, not per-arm.")
    lines.append("- Dense baselines use conventional MLPs and a shared-trunk MoE; no transformer, "
                 "evolutionary or RSI component is used, so results do not speak to those systems.")
    lines.append("")

    lines.append("## 8. Reproduction instructions")
    lines.append("")
    lines.append("```bash")
    lines.append("# from repository root with the project virtual environment")
    lines.append("python -m pytest tests/meshconcept -q")
    lines.append("python -m pytest tests -q")
    lines.append("# formal benchmark (protocol defaults: seeds 42-46, 1000 steps, CUDA)")
    lines.append("seedcode mesh benchmark --device cuda --seeds 42 43 44 45 46 --steps 1000 "
                 "--output outputs/meshconcept/v01")
    lines.append("# CPU smoke test with the small smoke configuration")
    lines.append("seedcode mesh benchmark --config configs/meshconcept/smoke.json --device cpu "
                 "--output outputs/meshconcept/smoke")
    lines.append("```")
    lines.append("")
    lines.append("The protocol file (`protocol.json` in the output directory) is byte-for-byte "
                 "derived from `configs/meshconcept/protocol_v1.json`; its SHA-256 and dataset/suite "
                 "fingerprints are verified at benchmark start. Smoke runs are labelled "
                 "`formal_protocol_run: false` and never emit promotion decisions.")
    lines.append("")

    lines.append("## 9. Conclusions supported by evidence")
    lines.append("")
    seed_label = "seed" if len(seeds) == 1 else "seeds"
    lines.append(f"- MeshConcept achieved mean add/sub in-domain exact-match "
                 f"{_fmt(criteria['add_sub_in_domain_exact_match']['mean'])} and mean held-out "
                 f"composition exact-match {_fmt(criteria['heldout_composition_exact_match']['mean'])} "
                 f"across {len(seeds)} {seed_label}.")
    lines.append(f"- Strongest non-mesh neural baseline on held-out composition: "
                 f"`{adv['composition']['comparator_arm']}` at "
                 f"{_fmt(adv['composition']['baseline_mean'])}; mesh difference "
                 f"{_fmt(adv['composition']['absolute_improvement'])}.")
    lines.append(f"- Strongest sequential monolithic retention baseline: "
                 f"`{adv['retention']['comparator_arm']}` at "
                 f"{_fmt(adv['retention']['baseline_mean'])}; mesh retention "
                 f"{_fmt(adv['retention']['mesh_mean'])}.")
    lines.append(f"- Parameter accounting: mesh total "
                 f"{_fmt(arms['mesh']['mean'].get('total_parameters'), 0)} params, "
                 f"{_fmt(arms['mesh']['mean'].get('active_parameters_per_call'), 0)} active per call "
                 f"vs monolithic {_fmt(arms['monolithic']['mean'].get('total_parameters'), 0)} total / "
                 f"{_fmt(arms['monolithic']['mean'].get('active_parameters_per_call'), 0)} active per "
                 f"call (active fraction {_fmt(adv['active_parameters']['active_parameter_fraction'])}).")
    lines.append(f"- Frozen checkpoint integrity: {_fmt(criteria['frozen_checkpoints_unchanged']['satisfied'])}; "
                 f"isolated frozen performance preserved: "
                 f"{_fmt(criteria['isolated_frozen_models_no_degradation']['satisfied'])}.")
    lines.append("")
    lines.append("These conclusions are limited to the measured Phase 1 conditions. No claim is made "
                 "that MeshConcept demonstrates emergent intelligence, learned reasoning, recursive "
                 "self-improvement or any deferred milestone.")
    lines.append("")

    lines.append("## 10. Recommendation")
    lines.append("")
    lines.append(f"**Recommendation: `{decision['recommendation']}`**")
    lines.append("")
    for reason in decision.get("reasons", []):
        lines.append(f"- {reason}")
    if decision["recommendation"] in ("stop", "revise"):
        lines.append("- Do not automatically proceed to M3–M7. Preserve this evidence and obtain "
                     "review before changing the protocol or architecture.")
    elif decision["recommendation"] == "proceed":
        lines.append("- This recommendation only signals that the pre-registered Phase 1 criteria "
                     "were met; M3+ still require explicit review and must not be started "
                     "automatically.")
    else:
        lines.append("- This was not a formal protocol run; use it only as an engineering smoke test.")
    lines.append("")
    return "\n".join(lines)


def write_results_csv(path: str | Path, aggregate: Mapping[str, Any],
                      seed_results: Mapping[int, Mapping[str, Any]]) -> None:
    """Flatten per-seed arm metrics, retention metrics and aggregate means to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def add_row(seed: Any, arm: str, group: str, metric: str, value: Any) -> None:
        if isinstance(value, bool) or value is not None:
            rows.append({"seed": seed, "arm": arm, "group": group, "metric": metric,
                         "value": value})

    for seed in sorted(int(s) for s in seed_results):
        seed_result = seed_results[seed]
        for arm, arm_result in seed_result.get("arms", {}).items():
            summary = summarize_arm(arm_result)
            for key, value in _flatten_numeric(summary).items():
                add_row(seed, arm, "arm", key, value)
            for op, op_metrics in summary.get("_primitive_by_op", {}).items():
                for key, value in op_metrics.items():
                    add_row(seed, arm, f"primitive.{op}", key, value)
            for suite_name, suite_values in summary.get("_suite_metrics", {}).items():
                for key, value in suite_values.items():
                    add_row(seed, arm, f"suite.{suite_name}", key, value)
        retention = seed_result.get("retention", {}).get("arms", {})
        for arm, arm_result in retention.items():
            summary = summarize_retention_arm(arm_result)
            for key, value in summary.items():
                add_row(seed, arm, "retention", key, value)

    # Aggregate mean/std rows (seed = "aggregate").
    for arm, group in aggregate.get("arms", {}).items():
        for key, value in group["mean"].items():
            add_row("aggregate", arm, "arm_mean", key, value)
        for key, value in group["std"].items():
            add_row("aggregate", arm, "arm_std", key, value)
    for arm, group in aggregate.get("retention", {}).items():
        for key, value in group["mean"].items():
            add_row("aggregate", arm, "retention_mean", key, value)
        for key, value in group["std"].items():
            add_row("aggregate", arm, "retention_std", key, value)
    symbolic = aggregate.get("symbolic_reference")
    if symbolic:
        for key, value in _flatten_numeric(symbolic).items():
            add_row("reference", "symbolic", "arm", key, value)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "arm", "group", "metric", "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
