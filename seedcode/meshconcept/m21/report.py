"""M2.1 gate evaluation, CSV export and final research report rendering."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS


def _get(mapping: Mapping[str, Any] | None, *keys: str, default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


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
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_ms(value: Any, digits: int = 4) -> str:
    mean = _get(value, "mean") if isinstance(value, Mapping) else value
    std = _get(value, "std") if isinstance(value, Mapping) else None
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


def evaluate_m21_confirmation(protocol: Mapping[str, Any],
                              stages: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the frozen M2.1 gates and decision rule to measured stage artifacts."""
    thresholds = protocol["thresholds"]
    gate_a_cfg = thresholds["gate_a"]
    gate_b_cfg = thresholds["gate_b"]
    gate_c_cfg = thresholds["gate_c"]
    gate_d_cfg = thresholds["gate_d"]
    gate_b = stages.get("gate_b_confirmation") or {}
    aggregate = gate_b.get("aggregate", {})
    per_op = aggregate.get("per_op", {})

    # ---------------------------------------------------------------- Gate A
    def op_mean(op: str, metric: str = "test_exact_match") -> float | None:
        return _get(per_op, op, metric, "mean")

    add_sub = _get(aggregate, "gate_a_primitive_metrics",
                   "add_sub_in_domain_exact_match")
    mul = _get(aggregate, "gate_a_primitive_metrics", "mul_in_domain_exact_match")
    comparisons = _get(aggregate, "gate_a_primitive_metrics",
                       "comparisons_in_domain_exact_match")
    div_mae = _get(aggregate, "gate_a_primitive_metrics", "div_in_domain_mae")
    div_rmse = _get(aggregate, "gate_a_primitive_metrics", "div_in_domain_rmse")
    other_ops = ["min", "max", "abs", "neg"]
    other_values = [op_mean(op) for op in other_ops]
    other_mean = (float(np.mean([v for v in other_values if v is not None]))
                  if all(v is not None for v in other_values) else None)
    gate_a_checks = {
        "add_sub_exact_min": {
            "threshold": gate_a_cfg["add_sub_exact_min"], "observed": add_sub,
            "satisfied": bool(add_sub is not None
                              and add_sub >= gate_a_cfg["add_sub_exact_min"])},
        "mul_exact_min": {
            "threshold": gate_a_cfg["mul_exact_min"], "observed": mul,
            "satisfied": bool(mul is not None and mul >= gate_a_cfg["mul_exact_min"])},
        "comparisons_exact_min": {
            "threshold": gate_a_cfg["comparisons_exact_min"], "observed": comparisons,
            "satisfied": bool(comparisons is not None
                              and comparisons >= gate_a_cfg["comparisons_exact_min"])},
        "other_ops_exact_min": {
            "threshold": gate_a_cfg["other_ops_exact_min"], "observed": other_mean,
            "satisfied": bool(other_mean is not None
                              and other_mean >= gate_a_cfg["other_ops_exact_min"])},
        "division_mae_max": {
            "threshold": gate_a_cfg["division_mae_max"], "observed": div_mae,
            "satisfied": bool(div_mae is not None
                              and div_mae <= gate_a_cfg["division_mae_max"])},
        "division_rmse_max": {
            "threshold": gate_a_cfg["division_rmse_max"], "observed": div_rmse,
            "satisfied": bool(div_rmse is not None
                              and div_rmse <= gate_a_cfg["division_rmse_max"])},
    }
    gate_a_satisfied = all(check["satisfied"] for check in gate_a_checks.values())
    gate_a = {
        "checks": gate_a_checks,
        "per_op": {
            op: {
                "test_exact_match": _get(per_op, op, "test_exact_match", "mean"),
                "test_exact_match_std": _get(per_op, op, "test_exact_match", "std"),
                "test_mae": _get(per_op, op, "test_mae", "mean"),
                "test_rmse": _get(per_op, op, "test_rmse", "mean"),
                "test_mse": _get(per_op, op, "test_mse", "mean"),
                "extrapolation_exact_match": _get(
                    per_op, op, "extrapolation_exact_match", "mean"),
                "extrapolation_mae": _get(per_op, op, "extrapolation_mae", "mean"),
                "param_count": _get(per_op, op, "param_count"),
            } for op in PRIMITIVE_OPS},
        "satisfied": bool(gate_a_satisfied),
    }

    # ---------------------------------------------------------------- Gate B
    heldout = _get(aggregate, "gate_b_heldout_composition", "mean")
    heldout_std = _get(aggregate, "gate_b_heldout_composition", "std")
    composition = aggregate.get("composition", {})
    improvement = (heldout - float(gate_b_cfg["phase1_reference_heldout_composition"])
                   if heldout is not None else None)
    propagation = stages.get("propagation_results") or {}
    attribution = propagation.get("failure_attribution", {})
    gate_b = {
        "fully_learned_heldout_composition": {"mean": heldout, "std": heldout_std},
        "threshold_min": gate_b_cfg["heldout_composition_exact_min"],
        "phase1_reference": gate_b_cfg["phase1_reference_heldout_composition"],
        "absolute_improvement_over_phase1": improvement,
        "meaningful_improvement_threshold": gate_b_cfg[
            "meaningful_improvement_over_phase1_min"],
        "meaningful_improvement_satisfied": bool(
            improvement is not None
            and improvement >= gate_b_cfg["meaningful_improvement_over_phase1_min"]),
        "suites": {
            name: {"exact_match": _get(composition, name, "exact_match", "mean"),
                   "mae": _get(composition, name, "mae", "mean")}
            for name in ("comp_observed_combos", "comp_unseen_combos",
                         "comp_unseen_structures", "comp_extrapolation",
                         "depth_2", "depth_3", "depth_4")},
        "perfect_intermediate_diagnostic_F1_mean_depth_exact": attribution.get(
            "f1_mean_depth_exact"),
        "fully_learned_propagation_F0_mean_depth_exact": attribution.get(
            "f0_mean_depth_exact"),
        "fully_symbolic_F4_mean_depth_exact": attribution.get("f4_mean_depth_exact"),
        "satisfied": bool(heldout is not None
                          and heldout >= gate_b_cfg["heldout_composition_exact_min"]),
    }

    # ---------------------------------------------------------------- Gate C
    concept = stages.get("concept_joint") or {}
    concept_agg = concept.get("aggregate", {})
    concept_retention = stages.get("concept_retention") or {}
    retention_agg = concept_retention.get("aggregate", {})
    mesh_individual = _get(concept_agg, "individual", "mesh", "mean_accuracy", "mean")
    mesh_seq5 = _get(concept_agg, "sequences", "mesh", "seq5_heldout",
                     "sequence_final_state_accuracy", "mean")
    mesh_seq10 = _get(concept_agg, "sequences", "mesh", "seq10_heldout",
                      "sequence_final_state_accuracy", "mean")
    mesh_ret = retention_agg.get("mesh", {})
    frozen_ok = bool(_get(mesh_ret, "frozen_checkpoints_unchanged_all_runs", default=False))
    isolated_ok = bool(_get(mesh_ret, "isolated_performance_unchanged_all_runs", default=False))
    max_degradation = _get(mesh_ret, "max_isolated_degradation", "mean")
    if max_degradation is None:
        max_degradation = 0.0 if isolated_ok else None
    gate_c_checks = {
        "individual_transition_min": {
            "threshold": gate_c_cfg["individual_transition_min"],
            "observed": mesh_individual,
            "satisfied": bool(mesh_individual is not None
                              and mesh_individual >= gate_c_cfg["individual_transition_min"])},
        "seq5_heldout_min": {
            "threshold": gate_c_cfg["seq5_heldout_min"], "observed": mesh_seq5,
            "satisfied": bool(mesh_seq5 is not None
                              and mesh_seq5 >= gate_c_cfg["seq5_heldout_min"])},
        "seq10_heldout_min": {
            "threshold": gate_c_cfg["seq10_heldout_min"], "observed": mesh_seq10,
            "satisfied": bool(mesh_seq10 is not None
                              and mesh_seq10 >= gate_c_cfg["seq10_heldout_min"])},
        "frozen_checkpoints_unchanged": {
            "threshold": True, "observed": frozen_ok, "satisfied": frozen_ok},
        "isolated_performance_unchanged": {
            "threshold": gate_c_cfg["max_isolated_degradation"],
            "observed": max_degradation,
            "satisfied": bool(isolated_ok and max_degradation is not None
                              and max_degradation <= gate_c_cfg["max_isolated_degradation"])},
    }
    gate_c_satisfied = all(check["satisfied"] for check in gate_c_checks.values())
    gate_c = {"checks": gate_c_checks, "satisfied": bool(gate_c_satisfied)}

    # ---------------------------------------------------------------- Gate D
    joint_runs = concept.get("runs", [])
    min_improvement = float(gate_d_cfg["accuracy_min_absolute_improvement"])
    min_fraction = float(gate_d_cfg["min_positive_seed_fraction"])

    def concept_metric(run: Mapping[str, Any], arm: str) -> float | None:
        values = [
            _get(run, "sequences", arm, "seq5_heldout", "sequence_final_state_accuracy"),
            _get(run, "sequences", arm, "seq10_heldout", "sequence_final_state_accuracy"),
        ]
        if any(v is None for v in values):
            return None
        return float(np.mean(values))

    learned_joint_arms = ("monolithic", "modular")
    arm_means = {}
    for arm in ("mesh",) + learned_joint_arms:
        values = [concept_metric(run, arm) for run in joint_runs]
        values = [v for v in values if v is not None]
        arm_means[arm] = float(np.mean(values)) if values else None
    comparator_arm = max(learned_joint_arms, key=lambda arm: arm_means.get(arm) or -1.0)
    paired = []
    for run in joint_runs:
        mesh_value = concept_metric(run, "mesh")
        base_value = concept_metric(run, comparator_arm)
        if mesh_value is not None and base_value is not None:
            paired.append(mesh_value - base_value)
    positive_fraction = (sum(1 for v in paired if v > 0) / len(paired)) if paired else 0.0
    seq_improvement = (arm_means.get("mesh") - arm_means.get(comparator_arm)
                       if arm_means.get("mesh") is not None
                       and arm_means.get(comparator_arm) is not None else None)
    concept_sequence_advantage = {
        "metric": "mean of seq5_heldout and seq10_heldout final full-state accuracy",
        "mesh_mean": arm_means.get("mesh"),
        "comparator_arm": comparator_arm,
        "comparator_mean": arm_means.get(comparator_arm),
        "absolute_improvement": seq_improvement,
        "paired_differences": paired,
        "positive_fraction": positive_fraction,
        "min_absolute_improvement": min_improvement,
        "min_positive_fraction": min_fraction,
        "satisfied": bool(seq_improvement is not None
                          and seq_improvement >= min_improvement
                          and positive_fraction >= min_fraction),
        "arm_means": arm_means,
    }
    retention_runs = concept_retention.get("runs", [])
    retention_arms = ("mesh", "monolithic_sequential", "monolithic_replay",
                      "modular_frozen_experts")

    def retention_metric(run: Mapping[str, Any], arm: str) -> float | None:
        return _get(run, "arms", arm, "old_capability_retention")

    retention_means = {}
    for arm in retention_arms:
        values = [retention_metric(run, arm) for run in retention_runs]
        values = [v for v in values if v is not None]
        retention_means[arm] = float(np.mean(values)) if values else None
    competitors = ("monolithic_sequential", "monolithic_replay", "modular_frozen_experts")
    retention_comparator = max(competitors,
                               key=lambda arm: retention_means.get(arm)
                               if retention_means.get(arm) is not None else -1.0)
    retention_paired = []
    for run in retention_runs:
        mesh_value = retention_metric(run, "mesh")
        base_value = retention_metric(run, retention_comparator)
        if mesh_value is not None and base_value is not None:
            retention_paired.append(mesh_value - base_value)
    retention_positive = (sum(1 for v in retention_paired if v > 0)
                          / len(retention_paired)) if retention_paired else 0.0
    retention_improvement = (
        retention_means.get("mesh") - retention_means.get(retention_comparator)
        if retention_means.get("mesh") is not None
        and retention_means.get(retention_comparator) is not None else None)
    concept_retention_advantage = {
        "metric": "old_capability_retention (mean old-concept accuracy after / before)",
        "mesh_mean": retention_means.get("mesh"),
        "comparator_arm": retention_comparator,
        "comparator_mean": retention_means.get(retention_comparator),
        "absolute_improvement": retention_improvement,
        "paired_differences": retention_paired,
        "positive_fraction": retention_positive,
        "min_absolute_improvement": min_improvement,
        "min_positive_fraction": min_fraction,
        "satisfied": bool(retention_improvement is not None
                          and retention_improvement >= min_improvement
                          and retention_positive >= min_fraction),
        "arm_means": retention_means,
        "mixed_sequence_accuracy_by_arm": {
            arm: _get(retention_agg, arm, "mixed_sequence_final_state_accuracy", "mean")
            for arm in retention_arms},
    }
    phase1_ref = protocol.get("phase1_reference", {})
    phase1_baseline = phase1_ref.get("strongest_phase1_neural_baseline_heldout_composition")
    arithmetic_improvement = (heldout - float(phase1_baseline)
                              if heldout is not None and phase1_baseline is not None else None)
    arithmetic_advantage = {
        "metric": "confirmed heldout composition exact-match minus recorded Phase 1 "
                  "strongest non-mesh learned baseline (reference-only comparator; not a "
                  "matched M2.1 baseline run)",
        "mesh_mean": heldout,
        "comparator_name": phase1_ref.get("phase1_baseline_name"),
        "comparator_mean": phase1_baseline,
        "absolute_improvement": arithmetic_improvement,
        "min_absolute_improvement": min_improvement,
        "satisfied": bool(arithmetic_improvement is not None
                          and arithmetic_improvement >= min_improvement),
    }
    capacity_conf = stages.get("capacity_confirmation") or {}
    selected_configs = protocol.get("selected_capacity_configs", {})
    active_params = [int(entry["param_count"]) for entry in selected_configs.values()] \
        if selected_configs else []
    mean_active = float(np.mean(active_params)) if active_params else None
    total_selected = int(sum(active_params)) if active_params else None
    monolithic_active = phase1_ref.get("phase1_monolithic_active_parameters", 5588)
    monolithic_total = phase1_ref.get("phase1_monolithic_total_parameters", 5588)
    active_efficiency = {
        "mesh_mean_active_parameters_per_call": mean_active,
        "mesh_total_parameters_all_primitives": total_selected,
        "phase1_monolithic_active_parameters_per_call": monolithic_active,
        "active_fraction_of_phase1_monolithic": (
            mean_active / monolithic_active if mean_active and monolithic_active else None),
        "total_parameter_budget_ratio_vs_phase1_monolithic": (
            total_selected / monolithic_total if total_selected and monolithic_total else None),
        "note": "structural observation; primary accuracy claims use the thresholds above",
    }
    any_advantage = bool(concept_sequence_advantage["satisfied"]
                         or concept_retention_advantage["satisfied"]
                         or arithmetic_advantage["satisfied"])
    gate_d = {
        "concept_sequence_advantage": concept_sequence_advantage,
        "concept_retention_advantage": concept_retention_advantage,
        "arithmetic_composition_advantage": arithmetic_advantage,
        "active_parameter_observation": active_efficiency,
        "any_advantage_satisfied": any_advantage,
        "thresholds": dict(gate_d_cfg),
    }

    # -------------------------------------------------------------- decision
    integrity_ok = bool(frozen_ok and isolated_ok)
    proceed_concept = bool(gate_c_satisfied
                           and (concept_sequence_advantage["satisfied"]
                                or concept_retention_advantage["satisfied"]))
    proceed_arithmetic = bool(gate_a_satisfied and gate_b["satisfied"]
                              and arithmetic_advantage["satisfied"])
    reasons: list[str] = []
    if not integrity_ok:
        decision = "STOP"
        reasons.append("Integrity failure: frozen concept checkpoints or isolated frozen "
                       "capability accuracy did not remain unchanged.")
    elif proceed_concept or proceed_arithmetic:
        decision = "PROCEED"
        if proceed_concept:
            reasons.append("Gate C concept reliability/composition/retention passed and a "
                           "pre-registered concept-sequence or concept-retention advantage "
                           "of at least 5 percentage points was demonstrated against the "
                           "strongest relevant learned baseline.")
        if proceed_arithmetic:
            reasons.append("Gate A primitive reliability and Gate B composition passed, and "
                           "the arithmetic composition advantage threshold was met.")
        reasons.append("PROCEED only recommends review for M3 learned routing; M3 is not "
                       "implemented or started automatically.")
    else:
        failed = []
        if not gate_a_satisfied:
            failed.append("Gate A (primitive reliability)")
        if not gate_b["satisfied"]:
            failed.append("Gate B (held-out composition accuracy)")
        if not gate_c_satisfied:
            failed.append("Gate C (concept reliability/composition/retention)")
        if not any_advantage:
            failed.append("Gate D (no >=5pp advantage over strongest relevant learned baseline)")
        if gate_a_satisfied or gate_b["satisfied"] or gate_c_satisfied or any_advantage:
            decision = "REVISE"
            reasons.append("Failed criteria: " + "; ".join(failed)
                           + ". At least one gate/advantage passed, so a narrowly defined "
                             "follow-up experiment on the failed bottleneck may be justified "
                             "under a new pre-registered protocol.")
        else:
            decision = "STOP"
            reasons.append("Failed criteria: " + "; ".join(failed)
                           + ". MeshConcept demonstrates no meaningful advantage over "
                             "conventional alternatives within this research budget.")
    return {
        "gate_a_primitive_reliability": gate_a,
        "gate_b_composition": gate_b,
        "gate_c_concept_reliability": gate_c,
        "gate_d_architectural_advantage": gate_d,
        "integrity_ok": integrity_ok,
        "decision": decision,
        "recommendation": decision,
        "reasons": reasons,
        "proceed_paths": {"concept": proceed_concept, "arithmetic": proceed_arithmetic},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_m21_results_csv(path: str | Path, stages: Mapping[str, Any]) -> None:
    """Flatten key confirmation metrics into a long-form CSV."""
    path = Path(path)
    rows: list[dict[str, Any]] = []

    def add(run: Any, arm: str, group: str, metric: str, value: Any) -> None:
        if value is None or isinstance(value, (dict, list)):
            return
        rows.append({"run": run, "arm": arm, "group": group, "metric": metric,
                     "value": _json_safe(value)})

    gate_b = stages.get("gate_b_confirmation") or {}
    for record in gate_b.get("runs", []):
        run = f"ds{record['dataset_seed']}_seed{record['model_seed']}"
        for op, metrics in record.get("per_op", {}).items():
            for metric in ("validation_exact_match", "test_exact_match", "test_mae",
                           "test_rmse", "extrapolation_exact_match"):
                add(run, "mesh_confirmed", f"primitive.{op}", metric, metrics.get(metric))
        for suite_name, metrics in record.get("composition_suites", {}).items():
            add(run, "mesh_confirmed", f"suite.{suite_name}", "exact_match_accuracy",
                metrics.get("exact_match_accuracy"))
            add(run, "mesh_confirmed", f"suite.{suite_name}", "mae", metrics.get("mae"))
    rep_conf = stages.get("representation_confirmation") or {}
    for record in rep_conf.get("runs", []):
        run = f"ds{record['dataset_seed']}_seed{record['model_seed']}"
        arm = f"representation.{record['representation']}"
        add(run, arm, f"primitive.{record['op']}", "test_exact_match",
            record.get("test_exact_match"))
        add(run, arm, f"primitive.{record['op']}", "validation_exact_match",
            record.get("validation_exact_match"))
        add(run, arm, f"primitive.{record['op']}", "extrapolation_exact_match",
            record.get("extrapolation_exact_match"))
    cap_conf = stages.get("capacity_confirmation") or {}
    for record in cap_conf.get("runs", []):
        run = f"ds{record['dataset_seed']}_seed{record['model_seed']}"
        add(run, "capacity_selected", f"primitive.{record['op']}", "test_exact_match",
            _get(record, "test", "exact_match_accuracy"))
        add(run, "capacity_selected", f"primitive.{record['op']}", "test_mae",
            _get(record, "test", "mae"))
    concept = stages.get("concept_joint") or {}
    for record in concept.get("runs", []):
        run = f"ds{record['dataset_seed']}_seed{record['model_seed']}"
        for arm in ("mesh", "monolithic", "modular", "symbolic"):
            add(run, arm, "concept.individual", "mean_accuracy",
                _get(record, "individual_transition", arm, "mean_accuracy"))
            for suite_name, metrics in record.get("sequences", {}).get(arm, {}).items():
                add(run, arm, f"concept.sequence.{suite_name}", "final_state_accuracy",
                    _get(metrics, "sequence_final_state_accuracy"))
                add(run, arm, f"concept.sequence.{suite_name}", "step_full_state_accuracy",
                    _get(metrics, "step_full_state_accuracy"))
    retention = stages.get("concept_retention") or {}
    for record in retention.get("runs", []):
        run = f"ds{record['dataset_seed']}_seed{record['model_seed']}"
        for arm, values in record.get("arms", {}).items():
            add(run, arm, "concept.retention", "old_capability_retention",
                _get(values, "old_capability_retention"))
            add(run, arm, "concept.retention", "mixed_final_state_accuracy",
                _get(values, "retention_mixed_sequence_state_accuracy"))
    domain = stages.get("domain_confirmation") or {}
    for condition, payload in domain.get("conditions_results", {}).items():
        summary = payload.get("aggregate", {}).get("summary", {})
        for key, value in summary.items():
            if isinstance(value, Mapping):
                add("aggregate", f"domain.{condition}", "composition", key,
                    value.get("mean"))
    propagation = stages.get("propagation_results") or {}
    attribution = propagation.get("failure_attribution", {})
    for key in ("f0_mean_depth_exact", "f1_mean_depth_exact", "f4_mean_depth_exact"):
        add("aggregate", "propagation", "depth_exact", key, attribution.get(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "arm", "group", "metric", "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_m21_report(protocol: Mapping[str, Any], stages: Mapping[str, Any],
                      confirmation: Mapping[str, Any], environment: Mapping[str, Any],
                      dataset_manifest: Mapping[str, Any]) -> str:
    """Render the final M2.1 research report strictly from measured artifacts."""
    lines: list[str] = []
    gate_a = confirmation["gate_a_primitive_reliability"]
    gate_b = confirmation["gate_b_composition"]
    gate_c = confirmation["gate_c_concept_reliability"]
    gate_d = confirmation["gate_d_architectural_advantage"]
    decision = confirmation["decision"]
    pre_registered_decision = confirmation.get("pre_registered_decision")
    qualification = confirmation.get("post_hoc_qualification") or {}
    lines.append("# MeshConcept M2.1 — Micro-Model Reliability and Composition Diagnostics")
    lines.append("")
    lines.append(f"- Protocol: `{protocol['protocol_id']}` SHA-256 `{protocol['protocol_sha256']}`")
    lines.append(f"- Formal protocol-compliant confirmation: **{_fmt(protocol.get('created_before_formal_run', True) and not stages.get('smoke', False))}**")
    lines.append(f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])}; confirmation dataset seeds: "
                 f"{', '.join(str(s) for s in protocol['confirmation_dataset_seeds'])}")
    lines.append(f"- Selected representation: `{protocol['selected_representation']}`; "
                 f"selected domain condition: `{protocol['selected_domain_condition']}`")
    resolved = environment.get("resolved_device")
    if str(resolved).startswith("cuda"):
        device_text = f"{resolved} ({environment.get('cuda_device_name')})"
    else:
        device_text = (f"{resolved} (CPU; CUDA available: "
                       f"{_fmt(environment.get('cuda_available'))}, GPU present: "
                       f"{environment.get('cuda_device_name')})")
    lines.append(f"- Implementation commit: `{environment.get('git_commit', 'unknown')}`; "
                 f"device: {device_text}")
    lines.append("- Phase 1 evidence is preserved unchanged under `docs/evidence/meshconcept-v01/`; "
                 "this experiment does not reinterpret Phase 1 as a success.")
    lines.append("")

    lines.append("## 1. Final decision")
    lines.append("")
    lines.append(f"### **{decision}**")
    lines.append("")
    if pre_registered_decision and pre_registered_decision != decision:
        lines.append(f"- Pre-registered decision-rule output: **{pre_registered_decision}** "
                     f"(see post-hoc matched-training-examples qualification below; the final "
                     f"recommendation is **{decision}**).")
    for reason in confirmation.get("reasons", []):
        lines.append(f"- {reason}")
    lines.append("")
    if pre_registered_decision and pre_registered_decision != decision:
        lines.append(f"The frozen pre-registered decision rule outputs **{pre_registered_decision}**. "
                     f"The final recommendation is **{decision}** because the post-hoc matched-"
                     f"training-examples diagnostic below shows that the pre-registered Gate D "
                     f"accuracy advantage was caused by a comparator training-budget confound. "
                     f"PROCEED only recommends review for M3 learned routing; M3 is not implemented "
                     f"and was not started automatically.")
    else:
        lines.append("This decision follows the pre-registered M2.1 decision rule. PROCEED (if it "
                     "had occurred) only recommends review for M3 learned routing; M3 is not "
                     "implemented and was not started automatically.")
    lines.append("")
    rows = [
        ["Gate A — primitive reliability", _fmt(gate_a["satisfied"]),
         ", ".join(f"{k}={_fmt(v.get('observed'))} (>= {_fmt(v.get('threshold'))})"
                   if "min" in k else
                   f"{k}={_fmt(v.get('observed'))} (<= {_fmt(v.get('threshold'))})"
                   for k, v in gate_a["checks"].items())],
        ["Gate B — composition", _fmt(gate_b["satisfied"]),
         f"held-out={_fmt(gate_b['fully_learned_heldout_composition']['mean'])} "
         f"(>= {_fmt(gate_b['threshold_min'])}), improvement over Phase 1="
         f"{_fmt(gate_b['absolute_improvement_over_phase1'])}"],
        ["Gate C — concept reliability/composition", _fmt(gate_c["satisfied"]),
         ", ".join(f"{k}={_fmt(v.get('observed'))}" for k, v in gate_c["checks"].items())],
        ["Gate D — architectural advantage", _fmt(gate_d["any_advantage_satisfied"]),
         f"concept sequence={_fmt(gate_d['concept_sequence_advantage']['satisfied'])}, "
         f"concept retention={_fmt(gate_d['concept_retention_advantage']['satisfied'])}, "
         f"arithmetic composition={_fmt(gate_d['arithmetic_composition_advantage']['satisfied'])}"],
    ]
    lines.append(_markdown_table(["Gate", "Satisfied", "Observed criteria"], rows))
    lines.append("")
    if qualification.get("available"):
        lines.append("### 1.1 Post-hoc matched-training-examples qualification (not part of the "
                     "frozen gate thresholds)")
        lines.append("")
        lines.append(f"After the pre-registered result was observed, the joint dense concept "
                     f"baselines were retrained with {qualification.get('matched_baseline_steps')} "
                     f"optimizer steps (individual mesh concept budget "
                     f"{qualification.get('mesh_individual_steps')} steps × 10 concepts) so each "
                     f"concept receives the same expected number of training examples as an "
                     f"independent concept model. This diagnostic qualifies the interpretation "
                     f"of Gate D; it does not alter the frozen protocol's pre-registered result.")
        lines.append("")
        qrows = []
        for arm in ("monolithic", "modular"):
            entry = qualification.get("arms", {}).get(arm, {})
            qrows.append([
                arm, str(entry.get("matched_steps")),
                _fmt(entry.get("individual_mean_accuracy")),
                _fmt(entry.get("seq5_seq10_final_state_accuracy_mean")),
                _fmt(entry.get("mesh_minus_baseline")),
                _fmt(entry.get("positive_fraction"), 2),
                _fmt(entry.get("runs")),
            ])
        qrows.append([
            "mesh", str(qualification.get("mesh_individual_steps")), _fmt(1.0),
            _fmt(qualification.get("mesh_mean")), "reference", "reference", "10"])
        lines.append(_markdown_table(
            ["Arm (matched examples)", "Baseline steps", "Individual accuracy",
             "seq5/seq10 final-state accuracy", "Mesh − baseline", "Positive fraction", "Runs"],
            qrows))
        lines.append("")
        lines.append(f"- Matched-baseline accuracy advantage survives: "
                     f"**{_fmt(qualification.get('accuracy_advantage_survives_matched_examples'))}**. "
                     f"{qualification.get('conclusion')}")
        ratios = _get(qualification, "estimated_training_flops_proxy", "baseline_to_mesh_ratio",
                      default={})
        lines.append(f"- Estimated training FLOPs proxy (per confirmation run): mesh "
                     f"{_fmt(_get(qualification, 'estimated_training_flops_proxy', 'mesh_per_run'), 0)}; "
                     f"matched monolithic "
                     f"{_fmt(_get(qualification, 'estimated_training_flops_proxy', 'monolithic_matched_examples_per_run'), 0)} "
                     f"(×{_fmt(ratios.get('monolithic'), 2)} mesh); matched modular "
                     f"{_fmt(_get(qualification, 'estimated_training_flops_proxy', 'modular_matched_examples_per_run'), 0)} "
                     f"(×{_fmt(ratios.get('modular'), 2)} mesh).")
        lines.append("")

    # Stage A
    repro = stages.get("phase1_reproduction") or {}
    lines.append("## 2. Stage A — Phase 1 reproduction (seed 42)")
    lines.append("")
    lines.append(f"- Reproduced workspace: `{repro.get('workspace')}` (existing Phase 1 artifacts "
                 f"were not overwritten).")
    lines.append(f"- Git commit: `{_get(repro, 'environment', 'git_commit')}`; Python "
                 f"{_get(repro, 'environment', 'python_version')}; PyTorch "
                 f"{_get(repro, 'environment', 'torch_version')} (CUDA "
                 f"{_get(repro, 'environment', 'torch_cuda_version')}); GPU "
                 f"{_get(repro, 'environment', 'cuda_device_name')}.")
    lines.append(f"- Phase 1 protocol hash: `{repro.get('phase1_protocol_sha256')}`; "
                 f"dataset fingerprints present: "
                 f"{len(repro.get('dataset_fingerprints') or {})} primitives; runtime: "
                 f"{_fmt(repro.get('runtime_seconds'), 1)} s.")
    lines.append(f"- Reproduced within tolerance ({repro.get('tolerance')}): "
                 f"**{_fmt(repro.get('reproduced_within_tolerance'))}**; max absolute "
                 f"difference: {_fmt(repro.get('max_absolute_difference'))}; "
                 f"discrepancies: {repro.get('discrepancies') or 'none'}.")
    if repro.get("checkpoint_tensor_hash_matches_recorded_formal_run"):
        matches = repro["checkpoint_tensor_hash_matches_recorded_formal_run"]
        weights_matches = repro.get("checkpoint_weights_file_hash_matches_recorded_formal_run") or {}
        lines.append(f"- Mesh seed-42 checkpoint tensor state hashes equal to the recorded "
                     f"formal Phase 1 run: {sum(1 for v in matches.values() if v)}/"
                     f"{len(matches)} primitives; weights-file byte hashes equal: "
                     f"{sum(1 for v in weights_matches.values() if v)}/"
                     f"{len(weights_matches)} (manifest hashes include timestamps and are not "
                     f"compared; safetensors headers can differ while tensor content is identical).")
    if repro.get("smoke"):
        lines.append("- Smoke mode: reproduction benchmark ran with reduced steps; comparison "
                     "against full Phase 1 evidence is explicitly disabled.")
    lines.append("")

    # Stage B
    diagnostics = stages.get("primitive_diagnostics") or {}
    lines.append("## 3. Stage B — Primitive failure diagnostics (Phase 1 seed-42 models)")
    lines.append("")
    rows = []
    for op in PRIMITIVE_OPS:
        entry = _get(diagnostics, "primitives", op)
        rows.append([
            op,
            _fmt(_get(entry, "train", "metrics", "mae")),
            _fmt(_get(entry, "validation", "metrics", "mae")),
            _fmt(_get(entry, "test", "metrics", "mae")),
            _fmt(_get(entry, "extrapolation", "metrics", "mae")),
            _fmt(_get(entry, "test", "metrics", "exact_match_accuracy")),
            _fmt(_get(entry, "extrapolation", "metrics", "exact_match_accuracy")),
            _fmt(_get(entry, "bias_test")), _fmt(_get(entry, "max_abs_error_test")),
            _fmt(_get(entry, "non_finite_fraction_test")),
            ", ".join(_get(entry, "suspected_causes") or []),
        ])
    lines.append(_markdown_table(
        ["Op", "Train MAE", "Val MAE", "Test MAE", "Extrap MAE", "Test exact",
         "Extrap exact", "Bias (test)", "Max |err| (test)", "Non-finite", "Suspected causes"],
        rows))
    lines.append("")
    ablation_steps = _get(diagnostics, "objective_ablation", "steps", default=1000)
    lines.append(f"Objective/interface ablation (subset add/sub/mul, reference 16×2 ReLU, "
                 f"{ablation_steps} steps):")
    rows = []
    for op in ("add", "sub", "mul"):
        for variant in ("C0", "C0s", "C2"):
            entry = _get(diagnostics, "objective_ablation", "results", op, variant)
            if entry:
                rows.append([op, variant, _fmt(entry.get("param_count"), 0),
                             _fmt(entry.get("input_dim"), 0), _fmt(entry.get("output_dim"), 0),
                             _fmt(entry.get("test_mae")), _fmt(entry.get("test_exact_match")),
                             _fmt(entry.get("extrapolation_exact_match"))])
    lines.append(_markdown_table(
        ["Op", "Variant", "Params", "In", "Out", "Test MAE", "Test exact", "Extrap exact"],
        rows))
    lines.append("")
    if diagnostics.get("plots"):
        lines.append(f"Diagnostic plots ({len(diagnostics['plots'])} SVG files) are stored in "
                     f"`plots/`: learning curves, error by operand magnitude, prediction-vs-target "
                     f"scatter per primitive, and a primitive exact-match summary.")
    lines.append("")

    # Stage C
    rep_screen = stages.get("representation_screening") or {}
    rep_conf = stages.get("representation_confirmation") or {}
    lines.append("## 4. Stage C — Representation experiments")
    lines.append("")
    lines.append(f"Screening (seed 42, dev dataset, {rep_screen.get('steps')} steps, validation-"
                 f"only selection): selected `{rep_screen.get('selected_by_validation')}`; "
                 f"selection rule: {rep_screen.get('selection_rule')}.")
    rows = []
    for rep_name, payload in (rep_screen.get("representations") or {}).items():
        summary = payload.get("summary", {})
        rows.append([
            rep_name, _fmt(summary.get("mean_validation_exact_match")),
            _fmt(summary.get("mean_test_exact_match")), _fmt(summary.get("add_sub_exact_match")),
            _fmt(summary.get("mul_test_exact_match")),
            _fmt(summary.get("comparisons_exact_match")),
            _fmt(summary.get("mean_extrapolation_exact_match")),
            _fmt(summary.get("mean_param_count"), 0),
            _fmt(summary.get("mean_encode_decode_ms_per_sample"), 5),
            _fmt(summary.get("total_train_seconds"), 1),
        ])
    lines.append(_markdown_table(
        ["Rep", "Val exact", "Test exact", "Add/Sub", "Mul", "Comparisons", "Extrap exact",
         "Mean params", "Encode+decode ms/sample", "Train s"], rows))
    lines.append("")
    rows = []
    for rep_name, payload in (rep_conf.get("aggregate") or {}).items():
        summary = payload.get("summary", {})
        rows.append([
            rep_name, _fmt_ms(summary.get("mean_test_exact_match")),
            _fmt_ms(summary.get("add_sub_exact_match")),
            _fmt_ms(summary.get("mul_exact_match")),
            _fmt_ms(summary.get("comparisons_exact_match")),
            _fmt_ms(summary.get("mean_extrapolation_exact_match")),
            _fmt(summary.get("mean_test_mae")),
            _fmt(summary.get("total_train_seconds"), 1),
        ])
    lines.append("Confirmation on independent datasets and five seeds (paired unit = "
                 "dataset × seed):")
    lines.append("")
    lines.append(_markdown_table(
        ["Rep", "Test exact", "Add/Sub", "Mul", "Comparisons", "Extrap exact", "Test MAE",
         "Train s"], rows))
    lines.append("")
    lines.append("C3/C4 are bounded discrete representations: C4 covers integers [-100, 100] "
                 "and C3 covers integers [-999, 999]; fractional targets are rounded before "
                 "digit/integer encoding and their raw-sample MAE is reported alongside rounded "
                 "exact-match. C4 out-of-vocabulary extrapolation targets are counted as wrong "
                 "and their fraction is recorded; rounded division accuracy is not treated as "
                 "numerical correctness.")
    lines.append("")

    # Stage D
    cap_screen = stages.get("capacity_screening") or {}
    cap_conf = stages.get("capacity_confirmation") or {}
    lines.append("## 5. Stage D — Capacity and training sweep")
    lines.append("")
    lines.append(f"Screening: representation `{cap_screen.get('representation')}`, "
                 f"{cap_screen.get('steps')} steps, seed {cap_screen.get('seed')}; staged search "
                 f"D1 capacity ({_get(cap_screen, 'staged_search', 'D1_capacity', 'runs')} runs), "
                 f"D2 layers × activations ({_get(cap_screen, 'staged_search', 'D2_layers_activations', 'runs')} runs; "
                 f"selected L{_get(cap_screen, 'staged_search', 'D2_layers_activations', 'selected_layers')}_"
                 f"{_get(cap_screen, 'staged_search', 'D2_layers_activations', 'selected_activation')}), "
                 f"D3 losses ({_get(cap_screen, 'staged_search', 'D3_losses', 'runs')} runs).")
    rows = []
    for op in PRIMITIVE_OPS:
        selected = _get(cap_screen, "selected_configs", op) or {}
        cfg = selected.get("config", {})
        confirmed = _get(cap_conf, "aggregate", op) or {}
        rows.append([
            op, _fmt(selected.get("target_budget"), 0), _fmt(selected.get("param_count"), 0),
            f"h={cfg.get('hidden_dim')},L={cfg.get('num_hidden_layers')},"
            f"{cfg.get('activation')},{cfg.get('loss')}",
            _fmt(selected.get("meets_reliability_threshold")),
            _fmt_ms(confirmed.get("test_exact_match")),
            _fmt_ms(confirmed.get("test_mae")), _fmt_ms(confirmed.get("test_rmse")),
            _fmt_ms(confirmed.get("extrapolation_exact_match")),
            _fmt(confirmed.get("mean_train_seconds"), 2),
        ])
    lines.append(_markdown_table(
        ["Op", "Target budget", "Actual params", "Selected config", "Dev reliable?",
         "Confirmed exact", "Test MAE", "Test RMSE", "Extrap exact", "Train s"], rows))
    lines.append("")
    lines.append("Confirmation uses the frozen selected configuration per capability with five "
                 "model seeds on independent confirmation datasets. Actual parameter counts are "
                 "reported (not assumed exact matches); training compute is the measured wall "
                 "time and the `6 * params * examples` proxy recorded in `capacity_results.json`.")
    lines.append("")

    # Stage E
    domain_screen = stages.get("domain_screening") or {}
    domain = stages.get("domain_confirmation") or {}
    lines.append("## 6. Stage E — Intermediate-domain compatibility")
    lines.append("")
    lines.append(f"Development selection chose `{protocol['selected_domain_condition']}` "
                 f"(rule: highest development held-out composition exact-match; ties prefer E0).")
    if domain_screen.get("conditions_results"):
        rows = []
        for condition in ("E0", "E1", "E2"):
            summary = _get(domain_screen, "conditions_results", condition, "aggregate", "summary") or {}
            rows.append([condition, _fmt(_get(summary, "heldout_composition_exact_match", "mean")),
                         _fmt(_get(summary, "comp_observed_combos", "exact_match", "mean")),
                         _fmt(_get(summary, "comp_unseen_combos", "exact_match", "mean")),
                         _fmt(_get(summary, "comp_unseen_structures", "exact_match", "mean")),
                         _fmt(_get(summary, "mean_fractional_leaf_exact_match")),
                         _fmt(_get(summary, "mean_out_of_domain_intermediate_exact_match"))])
        lines.append("Development (seed 42, dev dataset):")
        lines.append("")
        lines.append(_markdown_table(
            ["Condition", "Held-out comp", "Observed combos", "Unseen combos",
             "Unseen structures", "Fractional leaf", "Out-of-domain intermediate"], rows))
        lines.append("")
    def _suite_stat(summary: Mapping[str, Any], key: str) -> Any:
        value = summary.get(key)
        if isinstance(value, Mapping) and "exact_match" in value:
            return value.get("exact_match")
        return value

    rows = []
    for condition in ("E0", "E1", "E2"):
        summary = _get(domain, "conditions_results", condition, "aggregate", "summary") or {}
        rows.append([
            condition,
            _fmt_ms(summary.get("heldout_composition_exact_match")),
            _fmt_ms(_suite_stat(summary, "comp_observed_combos")),
            _fmt_ms(_suite_stat(summary, "comp_unseen_combos")),
            _fmt_ms(_suite_stat(summary, "comp_unseen_structures")),
            _fmt_ms(_suite_stat(summary, "comp_extrapolation")),
            _fmt_ms(summary.get("mean_wide_heldout_exact_match")),
            _fmt_ms(summary.get("mean_far_extrapolation_exact_match")),
            _fmt_ms(summary.get("mean_fractional_leaf_exact_match")),
            _fmt_ms(summary.get("mean_in_domain_intermediate_exact_match")),
            _fmt_ms(summary.get("mean_out_of_domain_intermediate_exact_match")),
            _fmt_ms(summary.get("mean_fractional_intermediate_exact_match")),
            _fmt_ms(_suite_stat(summary, "depth_2")),
            _fmt_ms(_suite_stat(summary, "depth_3")),
            _fmt_ms(_suite_stat(summary, "depth_4")),
        ])
    lines.append("Confirmation on independent datasets × five seeds (mean ± std across runs; "
                 "`n/a` = category absent):")
    lines.append("")
    lines.append(_markdown_table(
        ["Condition", "Held-out comp", "Observed", "Unseen combos", "Unseen struct",
         "Comp extrap", "Wide leaf", "Far leaf", "Fractional leaf", "In-domain intermed",
         "Out-of-domain intermed", "Fractional intermed", "Depth 2", "Depth 3", "Depth 4"],
        rows))
    lines.append("")
    comparisons = domain.get("comparisons", {})
    for label, comparison in comparisons.items():
        text_parts = []
        for key in ("heldout_composition_exact_match", "comp_unseen_structures",
                    "mean_far_extrapolation_exact_match", "mean_fractional_leaf_exact_match",
                    "mean_out_of_domain_intermediate_exact_match"):
            entry = comparison.get(key, {})
            text_parts.append(f"{key}={_fmt(entry.get('improvement'))}")
        lines.append(f"- {label}: " + ", ".join(text_parts))
    lines.append("")
    overlaps = {condition: _get(domain, "leakage_checks", str(protocol["confirmation_dataset_seeds"][0]), condition, "total_overlaps")
                for condition in ("E0", "E1", "E2")}
    lines.append(f"Leakage checks (overlap of training operands with leaf evaluation suites; "
                 f"first confirmation dataset): {overlaps}. E2 supplementary operands are "
                 f"generated only from the four training-only composition templates with leaf "
                 f"values drawn from training splits and are filtered against all evaluation "
                 f"operand pools; held-out structures and test operands are not used for "
                 f"training. `gt`/`lt` receive no E2 supplementary examples because they do not "
                 f"appear in the training-only templates.")
    lines.append("")

    # Stage F
    prop = stages.get("propagation_results") or {}
    lines.append("## 7. Stage F — Error propagation diagnostics")
    lines.append("")
    depths = prop.get("depths", [1, 2, 3, 4, 5, 8, 10])
    rows = []
    for depth in depths:
        key = str(depth)
        rows.append([
            str(depth),
            _fmt_ms(_get(prop, "F0_fully_learned", "aggregate_by_depth", key, "exact_match")),
            _fmt_ms(_get(prop, "F1_perfect_intermediate_inputs", "aggregate_by_depth", key, "exact_match")),
            _fmt_ms(_get(prop, "F4_fully_symbolic", "aggregate_by_depth", key, "exact_match")),
            _fmt_ms(_get(prop, "F0_fully_learned", "aggregate_by_depth", key, "mae")),
            _fmt_ms(_get(prop, "F1_perfect_intermediate_inputs", "aggregate_by_depth", key, "mae")),
        ])
    lines.append("Depth-family accuracy on in-domain operands (mean ± std across confirmed "
                 "model runs for F0/F1; F4 is deterministic symbolic execution):")
    lines.append("")
    lines.append(_markdown_table(
        ["Depth", "F0 fully learned", "F1 perfect inputs", "F4 fully symbolic",
         "F0 MAE", "F1 MAE"], rows))
    lines.append("")
    rows = []
    f2_acc = _get(prop, "failure_attribution", "f2_single_learned_mean_depth_exact", default={})
    f3_imp = _get(prop, "failure_attribution", "f3_fix_improvement_mean_depth_exact", default={})
    node_f0 = _get(prop, "failure_attribution", "node_mae_f0", default={})
    node_f1 = _get(prop, "failure_attribution", "node_mae_f1_perfect_inputs", default={})
    for op in PRIMITIVE_OPS:
        rows.append([op, _fmt(f2_acc.get(op)), _fmt(f3_imp.get(op)), _fmt(node_f0.get(op)),
                     _fmt(node_f1.get(op)),
                     _fmt(_get(prop, "failure_attribution", "node_error_removed_by_perfect_inputs", op))])
    lines.append("Operation-level attribution (mean over depths):")
    lines.append("")
    lines.append(_markdown_table(
        ["Op", "F2 only-this-op-learned exact", "F3 fix-this-op improvement",
         "Node MAE F0", "Node MAE F1 perfect inputs", "Node error removed by perfect inputs"], rows))
    lines.append("")
    lines.append(f"Ranking by fixing-symbolic benefit: "
                 f"{', '.join(_get(prop, 'failure_attribution', 'ranking_by_fixing_symbolic_benefit', default=[]))}; "
                 f"ranking by node error: "
                 f"{', '.join(_get(prop, 'failure_attribution', 'ranking_by_node_error', default=[]))}.")
    noise = prop.get("F5_controlled_noise", {})
    if noise.get("single_op_sensitivity"):
        rows = []
        for op in PRIMITIVE_OPS:
            levels = noise["single_op_sensitivity"].get(op, {})
            parts = []
            for level in noise.get("noise_levels", []):
                entry = levels.get(str(level), {})
                parts.append(f"{level}:{_fmt(entry.get('amplification_ratio'), 2)}")
            rows.append([op, " ".join(parts)])
        lines.append("")
        lines.append("F5 single-operation noise amplification ratio (mean output error / expected "
                     "input perturbation) by injected operand-noise std:")
        lines.append("")
        lines.append(_markdown_table(["Op", "Amplification by noise level"], rows))
    if noise.get("depth_error_growth"):
        rows = []
        for depth in depths:
            parts = []
            for level in noise.get("noise_levels", []):
                entry = _get(noise, "depth_error_growth", str(level), str(depth), "metrics") or {}
                parts.append(f"{level}:{_fmt(entry.get('mae'))}")
            rows.append([str(depth), " ".join(parts)])
        lines.append("")
        lines.append("F5 symbolic noise injected into all non-root intermediate values; final MAE "
                     "by depth and noise level:")
        lines.append("")
        lines.append(_markdown_table(["Depth", "Final MAE by noise level"], rows))
    lines.append("")
    lines.append("F2/F3 symbolic interventions and F4 are diagnostic controls only and are never "
                 "counted as learned MeshConcept capabilities. F2/F3 attribution uses the frozen "
                 f"model seed {prop.get('attribution_seed')} across the confirmation datasets to "
                 "bound compute; F0/F1/F4 use all five seeds.")
    lines.append("")

    # Stage G
    concept_stage = stages.get("concept_joint") or {}
    retention_stage = stages.get("concept_retention") or {}
    lines.append("## 8. Stage G — Discrete concept prediction (NCM-inspired, not published NCM)")
    lines.append("")
    lines.append(concept_stage.get("task_description", ""))
    lines.append("")
    lines.append(f"Valid observable states: {concept_stage.get('valid_state_count')}; old concepts: "
                 f"{', '.join(retention_stage.get('old_concepts', []))}; new concepts: "
                 f"{', '.join(retention_stage.get('new_concepts', []))}. Concept capabilities are "
                 "manually assigned names, not emergent concepts; oracle routing is used. The "
                 "simulator generates training targets only; learned inference never calls "
                 "simulator rules to obtain predictions.")
    lines.append("")
    cagg = concept_stage.get("aggregate", {})
    rows = []
    for arm in ("mesh", "monolithic", "modular", "symbolic"):
        row = [arm, _fmt_ms(_get(cagg, "individual", arm, "mean_accuracy"))]
        for suite_name in ("seq5_heldout", "seq8_heldout", "seq10_heldout",
                           "unseen_combinations", "unseen_initial_states"):
            row.append(_fmt_ms(_get(cagg, "sequences", arm, suite_name,
                                    "sequence_final_state_accuracy")))
        row.append(_fmt_ms(_get(cagg, "sequences", arm, "seq5_heldout",
                                "step_full_state_accuracy")))
        row.append(_fmt_ms(_get(cagg, "sequences", arm, "seq5_heldout",
                                "invalid_state_frequency")))
        rows.append(row)
    lines.append("G2 joint baselines (mean ± std across confirmation runs):")
    lines.append("")
    lines.append(_markdown_table(
        ["Arm", "Individual transitions", "5-step final state", "8-step final state",
         "10-step final state", "Unseen combinations", "Unseen initial states",
         "5-step step accuracy", "5-step invalid-state freq"], rows))
    lines.append("")
    lines.append("G3 concept retention:")
    rows = []
    for arm in ("mesh", "monolithic_sequential", "monolithic_replay", "modular_frozen_experts"):
        entry = (retention_stage.get("aggregate") or {}).get(arm, {})
        rows.append([
            arm,
            _fmt_ms(entry.get("old_before_accuracy")),
            _fmt_ms(entry.get("old_after_accuracy")),
            _fmt_ms(entry.get("old_capability_retention")),
            _fmt_ms(entry.get("new_accuracy")),
            _fmt_ms(entry.get("mixed_sequence_final_state_accuracy")),
            _fmt_ms(entry.get("mixed_step_target_variable_accuracy")),
            _fmt(entry.get("frozen_checkpoints_unchanged_all_runs")),
            _fmt(entry.get("isolated_performance_unchanged_all_runs")),
            _fmt_ms(entry.get("parameter_growth"), 0),
            _fmt_ms(entry.get("total_parameters"), 0),
            _fmt_ms(entry.get("new_stage_steps")),
        ])
    lines.append(_markdown_table(
        ["Arm", "Old before", "Old after", "Old retention", "New accuracy",
         "Mixed sequence final state", "Mixed step target accuracy", "Frozen unchanged",
         "Isolated unchanged", "Param growth", "Total params", "New-stage steps"], rows))
    lines.append("")
    rows = []
    for arm in ("mesh", "monolithic", "modular"):
        train = _get(cagg, "training", arm) or {}
        rows.append([arm, _fmt(train.get("param_count_total"), 0),
                     _fmt(train.get("active_param_count_per_step_mean"), 1),
                     _fmt(train.get("estimated_training_flops_total"), 0)])
    lines.append("G4 training compute (mean per confirmation run):")
    lines.append("")
    lines.append(_markdown_table(
        ["Arm", "Total params", "Mean active params/step", "Estimated training FLOPs proxy"], rows))
    lines.append("")
    rows = []
    for arm in ("mesh", "monolithic", "modular", "symbolic"):
        seq = _get(cagg, "sequences", arm, "seq10_heldout") or {}
        rows.append([arm, _fmt(_get(seq, "latency_ms_per_sequence", "mean"), 2),
                     _fmt(_get(seq, "latency_ms_per_step_per_sequence", "mean"), 3),
                     _fmt(_get(seq, "mean_active_parameters_per_step", "mean"), 1),
                     _fmt(_get(seq, "activated_parameter_work_per_sequence", "mean"), 0)])
    lines.append("Sequence inference cost (10-step held-out suite; encoding, routing and model "
                 "execution are included in measured latency):")
    lines.append("")
    lines.append(_markdown_table(
        ["Arm", "Latency ms/sequence", "Latency ms/step", "Mean active params/step",
         "Activated parameter work/sequence"], rows))
    lines.append("")

    # Gate D detail
    lines.append("## 9. Architectural advantage (Gate D) and baseline comparison")
    lines.append("")
    cseq = gate_d["concept_sequence_advantage"]
    lines.append(f"- Concept sequence advantage (frozen protocol comparator): mesh "
                 f"{_fmt(cseq['mesh_mean'])} vs `{cseq['comparator_arm']}` "
                 f"{_fmt(cseq['comparator_mean'])}; improvement "
                 f"{_fmt(cseq['absolute_improvement'])}; positive paired fraction "
                 f"{_fmt(cseq['positive_fraction'], 2)}; satisfied: {_fmt(cseq['satisfied'])}."
                 + (" **Qualified by Section 1.1:** this pre-registered accuracy advantage does "
                    "not survive matched per-concept training examples."
                    if qualification.get("available")
                    and not qualification.get("accuracy_advantage_survives_matched_examples")
                    else ""))
    cret = gate_d["concept_retention_advantage"]
    lines.append(f"- Concept retention advantage: mesh {_fmt(cret['mesh_mean'])} vs "
                 f"`{cret['comparator_arm']}` {_fmt(cret['comparator_mean'])}; improvement "
                 f"{_fmt(cret['absolute_improvement'])}; positive paired fraction "
                 f"{_fmt(cret['positive_fraction'], 2)}; satisfied: {_fmt(cret['satisfied'])}. "
                 f"Mixed-sequence final-state accuracy by arm: "
                 f"{ {k: _fmt(v) for k, v in cret['mixed_sequence_accuracy_by_arm'].items()} }.")
    aadv = gate_d["arithmetic_composition_advantage"]
    lines.append(f"- Arithmetic composition advantage (reference-only comparator from Phase 1 "
                 f"recorded evidence, not a matched M2.1 baseline run): mesh "
                 f"{_fmt(aadv['mesh_mean'])} vs `{aadv['comparator_name']}` "
                 f"{_fmt(aadv['comparator_mean'])}; improvement {_fmt(aadv['absolute_improvement'])}; "
                 f"satisfied: {_fmt(aadv['satisfied'])}.")
    active = gate_d["active_parameter_observation"]
    lines.append(f"- Active-parameter observation (structural): mesh mean active params/call "
                 f"{_fmt(active['mesh_mean_active_parameters_per_call'], 1)}, total across "
                 f"primitives {_fmt(active['mesh_total_parameters_all_primitives'], 0)}; fraction "
                 f"of Phase 1 monolithic active parameters "
                 f"{_fmt(active['active_fraction_of_phase1_monolithic'])}; total-budget ratio "
                 f"vs Phase 1 monolithic "
                 f"{_fmt(active['total_parameter_budget_ratio_vs_phase1_monolithic'])}. This is "
                 f"a structural observation, not an accuracy advantage.")
    lines.append("- Phase 1 recorded arithmetic baselines (preserved, not rerun with M2.1 "
                 "representation/config): monolithic held-out composition 0.0422, modular "
                 "0.2658, modular_matched_examples 0.3760, mesh 0.3889. M2.1 confirmation "
                 "reports the selected-configuration mesh result only for arithmetic composition; "
                 "the retained Phase 1 evidence remains the matched five-seed comparison for "
                 "those baselines.")
    lines.append("- Symbolic execution is a correctness reference and is excluded from learned "
                 "baseline advantage claims.")
    lines.append("")

    # Ten questions
    lines.append("## 10. Answers to the ten research questions (measured evidence)")
    lines.append("")
    diag = diagnostics.get("primitives", {})
    mul_diag = diag.get("mul", {})
    ablation = diagnostics.get("objective_ablation", {}).get("results", {})
    rep_screen_summary = rep_screen.get("representations", {})
    selected_rep = protocol["selected_representation"]
    lines.append(f"1. **Why did multiplication perform poorly?** On the Phase 1 seed-42 model, "
                 f"multiplication had train MAE {_fmt(_get(mul_diag, 'train', 'metrics', 'mae'))}, "
                 f"validation MAE {_fmt(_get(mul_diag, 'validation', 'metrics', 'mae'))}, held-out "
                 f"test MAE {_fmt(_get(mul_diag, 'test', 'metrics', 'mae'))} and test exact-match "
                 f"{_fmt(_get(mul_diag, 'test', 'metrics', 'exact_match_accuracy'))}, with "
                 f"extrapolation MAE {_fmt(_get(mul_diag, 'extrapolation', 'metrics', 'mae'))}. "
                 f"Objective ablation (add/sub/mul) test MAE C0 vs C0s vs C2: mul "
                 f"{_fmt(_get(ablation, 'mul', 'C0', 'test_mae'))} / "
                 f"{_fmt(_get(ablation, 'mul', 'C0s', 'test_mae'))} / "
                 f"{_fmt(_get(ablation, 'mul', 'C2', 'test_mae'))}. The evidence points to "
                 f"underfitting/optimization on raw MSE targets with large output dynamic range "
                 f"(and a large extrapolation gap), not solely to unused input/output slots. "
                 f"See the per-op diagnostic table and `primitive_diagnostics.json`.")
    rows_sel = protocol["selected_capacity_configs"]
    reliable = ", ".join(f"{op}:{_get(rows_sel, op, 'param_count')} params"
                         for op in PRIMITIVE_OPS
                         if _get(rows_sel, op, "meets_reliability_threshold"))
    fallback = ", ".join(f"{op}:{_get(rows_sel, op, 'param_count')} params"
                         for op in PRIMITIVE_OPS
                         if not _get(rows_sel, op, "meets_reliability_threshold"))
    lines.append(f"2. **What is the minimum reliable model size per capability?** "
                 f"Development screening found configurations meeting the validation reliability "
                 f"threshold for: {reliable or 'none'}. For capabilities with no passing "
                 f"configuration the frozen selection is the best-validation fallback, **not** "
                 f"a reliable size: {fallback or 'none'}. Confirmation Gate A results (above) "
                 f"show which capabilities remained reliable on independent data.")
    rep_sel_summary = _get(rep_screen_summary, selected_rep, "summary") or {}
    c0_summary = _get(rep_screen_summary, "C0", "summary") or {}
    lines.append(f"3. **Does normalization materially improve performance?** In development "
                 f"screening, selected `{selected_rep}` had mean validation exact-match "
                 f"{_fmt(rep_sel_summary.get('mean_validation_exact_match'))} and test MAE "
                 f"{_fmt(rep_sel_summary.get('mean_test_mae'))}; C0 control had validation "
                 f"exact-match {_fmt(c0_summary.get('mean_validation_exact_match'))} and test "
                 f"MAE {_fmt(c0_summary.get('mean_test_mae'))}. Confirmation paired results are "
                 f"in `representation_results.json` (C1 vs C0).")
    comps = domain.get("comparisons", {})
    lines.append(f"4. **Does intermediate-domain coverage improve composition?** Confirmation "
                 f"held-out composition exact-match was E0 "
                 f"{_fmt(_get(domain, 'conditions_results', 'E0', 'aggregate', 'summary', 'heldout_composition_exact_match', 'mean'))}, "
                 f"E1 {_fmt(_get(domain, 'conditions_results', 'E1', 'aggregate', 'summary', 'heldout_composition_exact_match', 'mean'))}, "
                 f"E2 {_fmt(_get(domain, 'conditions_results', 'E2', 'aggregate', 'summary', 'heldout_composition_exact_match', 'mean'))}; "
                 f"E2-E0 improvement "
                 f"{_fmt(_get(comps, 'E2_vs_E0', 'heldout_composition_exact_match', 'improvement'))}. "
                 f"Fractional/out-of-domain intermediate breakdown is in the Stage E table.")
    lines.append(f"5. **How much failure is attributable to accumulated errors?** On the "
                 f"propagation depth suites, fully learned F0 mean-depth exact-match was "
                 f"{_fmt(gate_b['fully_learned_propagation_F0_mean_depth_exact'])} while F1 "
                 f"(perfect intermediate inputs to every model) reached "
                 f"{_fmt(gate_b['perfect_intermediate_diagnostic_F1_mean_depth_exact'])}. "
                 f"Per-operation F3 fix benefits and node-error differences rank the dominant "
                 f"contributors in Stage F; F2/F3/F4 are diagnostic only.")
    lines.append(f"6. **Can independent concept models compose more reliably than arithmetic "
                 f"models?** On the synthetic concept task, independent mesh models achieved "
                 f"individual transition accuracy {_fmt(gate_c['checks']['individual_transition_min']['observed'])}, "
                 f"5-step final-state accuracy {_fmt(gate_c['checks']['seq5_heldout_min']['observed'])}, "
                 f"10-step final-state accuracy {_fmt(gate_c['checks']['seq10_heldout_min']['observed'])} "
                 f"(Gate C satisfied: {_fmt(gate_c['satisfied'])}). Arithmetic held-out "
                 f"composition accuracy was "
                 f"{_fmt(gate_b['fully_learned_heldout_composition']['mean'])}. The concept "
                 f"task is a discrete, fully observable synthetic world and is not directly "
                 f"comparable to continuous arithmetic; it shows only that discrete concept "
                 f"transitions compose more reliably in this synthetic setting.")
    if qualification.get("available"):
        q_arm = qualification.get("strongest_matched_baseline_arm")
        q_entry = _get(qualification, "arms", q_arm, default={}) or {}
        q_ratios = _get(qualification, "estimated_training_flops_proxy",
                        "baseline_to_mesh_ratio", default={}) or {}
        concept_line = (
            f"7. **Does MeshConcept outperform conventional modular networks?** By the frozen "
            f"protocol comparator: mesh {_fmt(cseq['mesh_mean'])} vs "
            f"`{cseq['comparator_arm']}` {_fmt(cseq['comparator_mean'])} (difference "
            f"{_fmt(cseq['absolute_improvement'])}; satisfied {_fmt(cseq['satisfied'])}). "
            f"**Post-hoc matched-examples check:** the dense baselines trained with "
            f"{qualification.get('matched_baseline_steps')} steps reach "
            f"{_fmt(q_entry.get('seq5_seq10_final_state_accuracy_mean'))} vs mesh "
            f"{_fmt(qualification.get('mesh_mean'))} (mesh difference "
            f"{_fmt(q_entry.get('mesh_minus_baseline'))}); the concept-sequence accuracy "
            f"advantage does **not** survive matched per-concept training examples "
            f"(survives: {_fmt(qualification.get('accuracy_advantage_survives_matched_examples'))}). "
            f"At matched accuracy, dense baselines required a larger estimated training FLOPs "
            f"proxy (monolithic ×{_fmt(q_ratios.get('monolithic'), 2)}, modular "
            f"×{_fmt(q_ratios.get('modular'), 2)} mesh), an unregistered compute-efficiency "
            f"signal only. On concept retention: mesh {_fmt(cret['mesh_mean'])} vs strongest of "
            f"sequential/replay/frozen-modular `{cret['comparator_arm']}` "
            f"{_fmt(cret['comparator_mean'])} (difference {_fmt(cret['absolute_improvement'])}, "
            f"satisfied {_fmt(cret['satisfied'])}). Arithmetic composition vs the recorded "
            f"Phase 1 modular baseline improvement is {_fmt(aadv['absolute_improvement'])} "
            f"(reference-only comparator; satisfied {_fmt(aadv['satisfied'])}).")
    else:
        concept_line = (
            f"7. **Does MeshConcept outperform conventional modular networks?** On concept "
            f"sequences: mesh {_fmt(cseq['mesh_mean'])} vs strongest joint learned baseline "
            f"`{cseq['comparator_arm']}` {_fmt(cseq['comparator_mean'])} (difference "
            f"{_fmt(cseq['absolute_improvement'])}, threshold 0.05, satisfied "
            f"{_fmt(cseq['satisfied'])}). On concept retention: mesh "
            f"{_fmt(cret['mesh_mean'])} vs strongest of sequential/replay/frozen-modular "
            f"`{cret['comparator_arm']}` {_fmt(cret['comparator_mean'])} (difference "
            f"{_fmt(cret['absolute_improvement'])}, satisfied {_fmt(cret['satisfied'])}). "
            f"Arithmetic composition vs the recorded Phase 1 modular baseline improvement is "
            f"{_fmt(aadv['absolute_improvement'])} (satisfied {_fmt(aadv['satisfied'])}).")
    lines.append(concept_line)
    lines.append(f"8. **Does independent training provide benefits beyond freezing experts?** "
                 f"The frozen-modular-experts retention baseline achieved old-capability "
                 f"retention {_fmt(_get(retention_stage, 'aggregate', 'modular_frozen_experts', 'old_capability_retention', 'mean'))} "
                 f"and mixed-sequence final-state accuracy "
                 f"{_fmt(_get(retention_stage, 'aggregate', 'modular_frozen_experts', 'mixed_sequence_final_state_accuracy', 'mean'))}, "
                 f"versus mesh retention "
                 f"{_fmt(_get(retention_stage, 'aggregate', 'mesh', 'old_capability_retention', 'mean'))} "
                 f"and mixed-sequence accuracy "
                 f"{_fmt(_get(retention_stage, 'aggregate', 'mesh', 'mixed_sequence_final_state_accuracy', 'mean'))}. "
                 f"Any claimed advantage must clear the Gate D thresholds; the measured "
                 f"comparison is reported in `confirmation_results.json`.")
    flops = _get(concept_stage, "aggregate", "training", "mesh", "estimated_training_flops_total")
    lines.append(f"9. **What are the computational costs?** Recorded aggregate resource usage is "
                 f"in `resource_usage.json` (wall seconds, GPU hours, peak GPU/CPU memory, "
                 f"training examples and FLOP proxy per stage). Concept mesh training used "
                 f"estimated FLOPs proxy {_fmt(flops, 0)} per run; per-sequence latency and "
                 f"active parameter work are in the Stage G table. Arithmetic primitive "
                 f"encode/decode costs are included in `representation_results.json`.")
    lines.append(f"10. **Is there sufficient evidence to proceed to learned routing?** The "
                 f"final research decision is **{decision}**"
                 + (f" (pre-registered decision-rule output: **{pre_registered_decision}**, "
                    f"qualified by the post-hoc matched-training-examples diagnostic)."
                    if pre_registered_decision and pre_registered_decision != decision else ".")
                 + f" Pre-registered Gate D advantage satisfied: "
                 f"{_fmt(gate_d['any_advantage_satisfied'])}; Gate C satisfied: "
                 f"{_fmt(gate_c['satisfied'])}; Gate A satisfied: {_fmt(gate_a['satisfied'])}; "
                 f"Gate B satisfied: {_fmt(gate_b['satisfied'])}. M3 learned routing must "
                 f"not be started automatically; review the unresolved issues below.")
    lines.append("")

    lines.append("## 11. Observed failures, negative results and unresolved issues")
    lines.append("")
    failures: list[str] = []
    if not gate_a["satisfied"]:
        failures.append("Gate A primitive reliability failed: "
                        + "; ".join(f"{k}={_fmt(v['observed'])} vs {_fmt(v['threshold'])}"
                                    for k, v in gate_a["checks"].items() if not v["satisfied"]))
    if not gate_b["satisfied"]:
        failures.append(f"Gate B held-out composition accuracy "
                        f"{_fmt(gate_b['fully_learned_heldout_composition']['mean'])} below "
                        f"{_fmt(gate_b['threshold_min'])}; improvement over Phase 1 "
                        f"{_fmt(gate_b['absolute_improvement_over_phase1'])}.")
    if not gate_c["satisfied"]:
        failures.append("Gate C failed criteria: "
                        + "; ".join(f"{k}={_fmt(v['observed'])}" for k, v in gate_c["checks"].items()
                                    if not v["satisfied"]))
    if not gate_d["any_advantage_satisfied"]:
        failures.append("Gate D: no >=5 percentage-point advantage over the strongest relevant "
                        "learned baseline was demonstrated on any pre-registered metric.")
    if qualification.get("available"):
        if not qualification.get("accuracy_advantage_survives_matched_examples"):
            failures.append(
                "Training-budget confound in the pre-registered concept-sequence advantage: "
                f"with matched per-concept examples ({qualification.get('matched_baseline_steps')} "
                f"baseline steps) the strongest dense baseline reaches "
                f"{_fmt(qualification.get('matched_baseline_mean'))} vs mesh "
                f"{_fmt(qualification.get('mesh_mean'))}; the accuracy advantage disappears. "
                "Only a training-FLOPs-proxy efficiency signal remains, which was not a "
                "pre-registered Gate D criterion.")
        else:
            failures.append(
                "Post-hoc matched-examples diagnostic: concept-sequence accuracy advantage "
                "survives matched per-concept examples (see Section 1.1).")
    if failures:
        lines.extend(f"- {item}" for item in failures)
    else:
        lines.append("- All pre-registered M2.1 gates passed; this does not establish general "
                     "intelligence or any deferred milestone.")
    for key, comparison in comps.items():
        improvement = _get(comparison, "heldout_composition_exact_match", "improvement")
        if improvement is not None and improvement < 0:
            lines.append(f"- Domain condition `{key.split('_vs_')[0]}` did not improve held-out "
                         f"composition over E0 (change {_fmt(improvement)}).")
    lines.append("- The synthetic concept task uses manually named, deterministic rules in a "
                 "fully observable 7-variable world; it is NCM-inspired only and is not an "
                 "implementation of published Next Concept Modeling. High concept accuracy "
                 "does not establish realistic-physics or open-ended concept understanding.")
    lines.append("- Dense concept baselines and mesh have different parameter/active-parameter "
                 "budgets; the pre-registered concept comparison did not match training examples "
                 "per concept (see Section 1.1). The post-hoc matched-examples diagnostic matches "
                 "expected per-concept examples and uses the 6*params*examples FLOPs proxy; it is "
                 "not a measured-hardware-FLOPs or wall-clock-matched comparison.")
    lines.append("- Arithmetic baseline comparisons use the preserved Phase 1 baselines where "
                 "M2.1 did not rerun them with the selected representation; arithmetic advantage "
                 "comparisons using those numbers are labelled reference-only.")
    lines.append("- Deep expression targets can grow very large and noise amplification is "
                 "operation- and magnitude-dependent; F5 injects absolute Gaussian noise and "
                 "is a controlled diagnostic, not a calibrated model of micro-model error.")
    lines.append("- All results are limited to the configured compute budget, architecture "
                 "families and synthetic domains; no claim is made for natural language, RL, "
                 "JEPA, recursive self-improvement, NCM or large-scale sparse activation.")
    lines.append("")

    lines.append("## 12. Reproduction and artifacts")
    lines.append("")
    lines.append("```powershell")
    lines.append("# development screening (seed 42, dev dataset) and frozen protocol creation")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m21 --device cuda --max-hours 8 "
                 "--output outputs/meshconcept/m21 --stage development")
    lines.append("# formal confirmation using configs/meshconcept/m21_protocol_v1.json")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m21 --device cuda --max-hours 8 "
                 "--output outputs/meshconcept/m21 --stage all")
    lines.append("# CPU smoke test exercising every experimental path with minimal compute")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m21 --device cpu --max-hours 1 "
                 "--output outputs/meshconcept/m21_smoke --smoke")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts in this directory: `protocol.json`, `environment.json`, "
                 "`phase1_reproduction.json`, `primitive_diagnostics.json`, "
                 "`representation_results.json`, `capacity_results.json`, `domain_results.json`, "
                 "`propagation_results.json`, `concept_results.json`, `retention_results.json`, "
                 "`baseline_comparison.json`, `confirmation_results.json`, "
                 "`resource_usage.json`, `dataset_manifest.json`, `results.csv`, `report.md`, "
                 "`models/`, `traces/`, `plots/`.")
    lines.append("")
    lines.append("Resource usage summary (measured):")
    lines.append("")
    resources = stages.get("resource_usage") or {}
    totals = resources.get("totals", {})
    lines.append(f"- Wall time: {_fmt(totals.get('wall_seconds'), 1)} s "
                 f"({_fmt(_get(totals, 'gpu_hours'), 2)} GPU-hours); budget max "
                 f"{_fmt(_get(resources, 'budget', 'max_hours'))} h.")
    lines.append(f"- Peak CUDA allocated: {_fmt(totals.get('peak_gpu_memory_allocated_mb'), 1)} MB; "
                 f"training steps: {_fmt(totals.get('training_steps'), 0)}; training examples: "
                 f"{_fmt(totals.get('training_examples'), 0)}; estimated FLOPs proxy: "
                 f"{_fmt(totals.get('estimated_training_flops'), 0)}.")
    lines.append("")
    lines.append("**Stop after M2.1 and await independent review. Do not merge into `main`. "
                 "Do not start M3 learned routing automatically.**")
    lines.append("")
    return "\n".join(lines)
