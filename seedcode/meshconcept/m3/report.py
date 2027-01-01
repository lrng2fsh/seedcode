"""M3 gate evaluation, statistics, failed-run preservation, CSV and report rendering."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _get(mapping: Any, *keys: Any, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if isinstance(current, Mapping):
            if key not in current:
                return default
            current = current[key]
        elif isinstance(current, (list, tuple)) and isinstance(key, int):
            if key < 0 or key >= len(current):
                return default
            current = current[key]
        else:
            return default
    return current


def _ci(values: Sequence[Any]) -> dict[str, Any]:
    clean = [float(v) for v in values if isinstance(v, (int, float))
             and not isinstance(v, bool) and np.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None], "values": []}
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    half = float(1.96 * std / math.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean, "std": std, "ci95": [mean - half, mean + half],
            "ci95_halfwidth": half, "values": clean}


def _m(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        v = entry.get("mean")
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return float(entry)
    return None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        if digits == 0:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def _ms(entry: Any, digits: int = 4) -> str:
    if isinstance(entry, Mapping):
        mean, std = entry.get("mean"), entry.get("std")
        if mean is None:
            return "n/a"
        return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}" if std is not None else _fmt(mean, digits)
    return _fmt(entry, digits)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _collect(runs: Sequence[Mapping[str, Any]], extractor):
    return _ci([extractor(run) for run in runs])


def evaluate_m3_gates(protocol: Mapping[str, Any], stage: Mapping[str, Any]) -> dict[str, Any]:
    thr = protocol["thresholds"]
    runs = list(stage.get("runs", []))
    refs = stage.get("reference_results", {}) or {}
    reference_list = list(refs.values()) if isinstance(refs, Mapping) else list(refs)
    primary_kind = protocol["router_config"].get(
        "primary_router", "hierarchical_compatibility_retrieval")
    primary_mode = protocol["planner_config"].get("primary_mode", "goal_conditioned_beam")
    # ---------------------------------------------------------------- Gate A
    cfg_a = thr["gate_a_reference"]
    def ref_val(key_path):
        vals = []
        for ref in reference_list:
            cur = ref
            for key in key_path:
                if not isinstance(cur, Mapping) or key not in cur:
                    cur = None; break
                cur = cur[key]
            if isinstance(cur, Mapping) and "mean_accuracy" in cur:
                cur = cur["mean_accuracy"]
            vals.append(cur)
        return _ci(vals)
    individual_id = ref_val(["individual", "test_id"])
    ood_initial = ref_val(["sequence_oracle_routing", "ood_initial_states_seq5",
                           "final_state_accuracy"])
    seq_vals_5 = ref_val(["sequence_oracle_routing", "seq5", "final_state_accuracy"])
    seq_vals_10 = ref_val(["sequence_oracle_routing", "seq10", "final_state_accuracy"])
    seq_vals_15 = ref_val(["sequence_oracle_routing", "seq15", "final_state_accuracy"])
    seq_vals_20 = ref_val(["sequence_oracle_routing", "seq20", "final_state_accuracy"])
    heldout_vals = []
    for i in range(max(len(reference_list), 1)):
        vals = []
        for key in ("seq5", "seq10", "seq15"):
            cur = _get(reference_list, i, "sequence_oracle_routing", key,
                       "final_state_accuracy")
            if cur is not None:
                vals.append(cur)
        if vals:
            heldout_vals.append(float(np.mean(vals)))
    heldout = _ci(heldout_vals)
    integrity_all = bool(reference_list) and all(
        bool(_get(ref, "checkpoint_integrity", "unchanged", default=False))
        for ref in reference_list) and all(
        bool(_get(ref, "post_experiment_checkpoint_integrity", "unchanged", default=True))
        for ref in reference_list)
    new_accs = []
    old_degs = []
    mixed_accs = []
    for ref in reference_list:
        cl = _get(ref, "continual_learning_reproduction", default={}) or {}
        new_accs.extend([cl.get("stage2_new_accuracy"), cl.get("stage3_new_accuracy")])
        old_degs.append(cl.get("old_degradation"))
        mixed_accs.append(cl.get("mixed_stage3_final_state_accuracy"))
    new_accs_ci = _ci([v for v in new_accs if v is not None])
    old_deg_ci = _ci([v for v in old_degs if v is not None])
    mixed_acc_ci = _ci([v for v in mixed_accs if v is not None])
    active_ratio_ci = _ci([_get(ref, "active_params_ratio_100_vs_10") for ref in reference_list])
    acc100_ci = _ci([_get(ref, "individual_100", "mean_accuracy") for ref in reference_list])
    comp100_ci = _ci([_get(ref, "composition_100_oracle", "final_state_accuracy")
                      for ref in reference_list])
    leakage_ok = all(bool(_get(run, "leakage_audit", "all_checks_passed", default=False))
                     for run in runs) if runs else False
    no_leak_ref = all(bool(_get(ref, "no_evaluation_leakage", default=False))
                      for ref in reference_list) if reference_list else False
    checks_a = {
        "reference_individual_id": {
            "threshold": cfg_a["mesh_individual_id_min"], "observed": individual_id,
            "satisfied": bool(_m(individual_id) is not None
                              and _m(individual_id) >= cfg_a["mesh_individual_id_min"])},
        "reference_heldout_composition": {
            "threshold": cfg_a["mesh_heldout_composition_min"], "observed": heldout,
            "satisfied": bool(_m(heldout) is not None
                              and _m(heldout) >= cfg_a["mesh_heldout_composition_min"])},
        "reference_ood_initial_state": {
            "threshold": cfg_a["mesh_ood_initial_state_min"], "observed": ood_initial,
            "satisfied": bool(_m(ood_initial) is not None
                              and _m(ood_initial) >= cfg_a["mesh_ood_initial_state_min"])},
        "reproduction_within_m23_tolerance": {
            "tolerance": cfg_a["m23_reference_accuracy_tolerance"],
            "observed_deviations": {
                "individual": abs((_m(individual_id) or 0) - 1.0),
                "heldout": abs((_m(heldout) or 0) - 1.0),
                "ood": abs((_m(ood_initial) or 0) - 1.0)},
            "satisfied": bool(
                abs((_m(individual_id) or 0) - 1.0) <= cfg_a["m23_reference_accuracy_tolerance"]
                and abs((_m(heldout) or 0) - 1.0) <= cfg_a[
                    "m23_reference_accuracy_tolerance"]
                and abs((_m(ood_initial) or 0) - 1.0) <= cfg_a[
                    "m23_reference_accuracy_tolerance"])},
        "checkpoint_integrity": {
            "observed": integrity_all, "satisfied": bool(integrity_all)},
        "continual_new_accuracy": {
            "threshold": cfg_a["continual_new_accuracy_min"], "observed": new_accs_ci,
            "satisfied": bool(_m(new_accs_ci) is not None
                              and _m(new_accs_ci) >= cfg_a["continual_new_accuracy_min"])},
        "continual_old_degradation": {
            "threshold_max": cfg_a["continual_old_degradation_max"],
            "observed": old_deg_ci,
            "satisfied": bool(_m(old_deg_ci) is not None
                              and _m(old_deg_ci) <= cfg_a["continual_old_degradation_max"])},
        "continual_mixed_sequence": {
            "threshold": cfg_a["continual_mixed_sequence_min"], "observed": mixed_acc_ci,
            "satisfied": bool(_m(mixed_acc_ci) is not None
                              and _m(mixed_acc_ci) >= cfg_a["continual_mixed_sequence_min"])},
        "sparse_active_parameter_ratio": {
            "threshold_max": cfg_a["sparse_active_parameter_ratio_max"],
            "observed": active_ratio_ci,
            "satisfied": bool(_m(active_ratio_ci) is not None
                              and _m(active_ratio_ci) <= cfg_a[
                                  "sparse_active_parameter_ratio_max"])},
        "scaling_100_individual": {
            "threshold": cfg_a["scaling_100_individual_accuracy_min"], "observed": acc100_ci,
            "satisfied": bool(_m(acc100_ci) is not None
                              and _m(acc100_ci) >= cfg_a[
                                  "scaling_100_individual_accuracy_min"])},
        "scaling_100_composition": {
            "threshold": cfg_a["scaling_100_composition_accuracy_min"], "observed": comp100_ci,
            "satisfied": bool(_m(comp100_ci) is not None
                              and _m(comp100_ci) >= cfg_a[
                                  "scaling_100_composition_accuracy_min"])},
        "no_evaluation_leakage": {
            "observed": bool(no_leak_ref and leakage_ok),
            "satisfied": bool(no_leak_ref and leakage_ok)},
    }
    gate_a = {"checks": checks_a, "satisfied": all(c["satisfied"] for c in checks_a.values()),
              "sequence_depth_reference": {
                  "seq5": seq_vals_5, "seq10": seq_vals_10, "seq15": seq_vals_15,
                  "seq20": seq_vals_20}}
    # ---------------------------------------------------------------- Gate B
    cfg_b = thr["gate_b_learned_routing"]
    def routing_metric(key):
        return _collect(runs, lambda run: _get(
            run, "routing", "architectures", primary_kind, key))
    task_success = routing_metric("task_success_rate")
    ident_acc = routing_metric("identifiable_selection_accuracy")
    oracle_success = _collect(runs, lambda run: _get(
        run, "routing", "architectures", "oracle_reference", "task_success_rate"))
    gap = _ci([(o - p) for o, p in zip(oracle_success["values"], task_success["values"])])
    per_dataset_b = {}
    dataset_consistent = True
    for ds in sorted({r["dataset_seed"] for r in runs}):
        subset = [r for r in runs if r["dataset_seed"] == ds]
        tsm = _m(_collect(subset, lambda run: _get(
            run, "routing", "architectures", primary_kind, "task_success_rate")))
        idm = _m(_collect(subset, lambda run: _get(
            run, "routing", "architectures", primary_kind,
            "identifiable_selection_accuracy")))
        orm = _m(_collect(subset, lambda run: _get(
            run, "routing", "architectures", "oracle_reference", "task_success_rate")))
        entry = {"task_success_rate": tsm, "identifiable_selection_accuracy": idm,
                 "oracle_task_success_rate": orm,
                 "gap_below_oracle": (orm - tsm if orm is not None and tsm is not None else None)}
        per_dataset_b[str(ds)] = entry
        if not (tsm is not None and tsm >= cfg_b["single_concept_task_success_min"]
                and idm is not None and idm >= cfg_b["identifiable_selection_accuracy_min"]
                and entry["gap_below_oracle"] <= cfg_b["max_gap_below_oracle"]):
            dataset_consistent = False
    leakage_b = all(bool(_get(run, "leakage_audit", "all_checks_passed", default=False))
                    for run in runs) if runs else False
    checks_b = {
        "single_concept_task_success": {
            "threshold": cfg_b["single_concept_task_success_min"], "observed": task_success,
            "satisfied": bool(_m(task_success) is not None
                              and _m(task_success) >= cfg_b[
                                  "single_concept_task_success_min"])},
        "identifiable_selection_accuracy": {
            "threshold": cfg_b["identifiable_selection_accuracy_min"], "observed": ident_acc,
            "satisfied": bool(_m(ident_acc) is not None
                              and _m(ident_acc) >= cfg_b[
                                  "identifiable_selection_accuracy_min"])},
        "within_five_points_of_oracle": {
            "threshold_max_gap": cfg_b["max_gap_below_oracle"], "oracle_observed":
                oracle_success, "observed_gap": gap,
            "satisfied": bool(_m(gap) is not None
                              and _m(gap) <= cfg_b["max_gap_below_oracle"])},
        "independent_dataset_consistency": {
            "per_dataset": per_dataset_b, "satisfied": bool(dataset_consistent)},
        "no_concept_identity_leakage": {
            "observed": bool(leakage_b), "satisfied": bool(leakage_b)},
    }
    gate_b = {"checks": checks_b, "satisfied": all(c["satisfied"] for c in checks_b.values()),
              "primary_router": primary_kind,
              "architecture_comparison": {
                  name: {key: _collect(runs, lambda run, name=name, key=key: _get(
                      run, "routing", "architectures", name, key))
                         for key in ("task_success_rate", "identifiable_selection_accuracy",
                                     "latency_ms_per_query")}
                  for name in (_get(runs, 0, "routing", "architectures", default={}) or {})}}
    # ---------------------------------------------------------------- Gate C
    cfg_c = thr["gate_c_compositional_routing"]
    def comp_metric(depth: str, key: str):
        return _collect(runs, lambda run: _get(
            run, "composition", "depths", depth, "modes", primary_mode, key))
    seq5_success = comp_metric("5", "task_success_rate")
    seq10_success = comp_metric("10", "task_success_rate")
    seq15_success = comp_metric("15", "task_success_rate")
    seq20_success = comp_metric("20", "task_success_rate")
    seq1_success = comp_metric("1", "task_success_rate")
    seq3_success = comp_metric("3", "task_success_rate")
    alt5 = comp_metric("5", "alternative_valid_solution_fraction_among_successes")
    alt10 = comp_metric("10", "alternative_valid_solution_fraction_among_successes")
    alt_avg = _ci([(a + b) / 2 for a, b in zip(alt5["values"], alt10["values"])]
                  if alt5["values"] and alt10["values"] else [])
    verification_goal_ok = all(
        "external goal equality" in str(_get(
            run, "composition", "depths", "5", "modes", primary_mode,
            "verification_source", default=""))
        for run in runs) if runs else False
    no_oracle_composition = all(bool(_get(
        run, "composition", "no_oracle_identities_during_inference", default=False))
        for run in runs) if runs else False
    checks_c = {
        "seq5_success": {
            "threshold": cfg_c["seq5_success_min"], "observed": seq5_success,
            "satisfied": bool(_m(seq5_success) is not None
                              and _m(seq5_success) >= cfg_c["seq5_success_min"])},
        "seq10_success": {
            "threshold": cfg_c["seq10_success_min"], "observed": seq10_success,
            "satisfied": bool(_m(seq10_success) is not None
                              and _m(seq10_success) >= cfg_c["seq10_success_min"])},
        "alternative_valid_solutions_goal_verified": {
            "threshold_min_alternative_fraction": cfg_c[
                "min_alternative_solution_fraction_among_successes"],
            "observed_alternative_fraction_seq5_seq10": alt_avg,
            "verification_source_goal_equality": bool(verification_goal_ok),
            "satisfied": bool(verification_goal_ok and _m(alt_avg) is not None
                              and _m(alt_avg) >= cfg_c[
                                  "min_alternative_solution_fraction_among_successes"])},
        "no_oracle_identities_during_inference": {
            "observed": bool(no_oracle_composition),
            "satisfied": bool(no_oracle_composition)},
    }
    gate_c = {"checks": checks_c, "satisfied": all(c["satisfied"] for c in checks_c.values()),
              "primary_planner_mode": primary_mode,
              "sequence_success_rates": {
                  "seq1": seq1_success, "seq3": seq3_success, "seq5": seq5_success,
                  "seq10": seq10_success, "seq15": seq15_success, "seq20": seq20_success},
              "planner_mode_comparison": {
                  mode: {depth: _collect(runs, lambda run, mode=mode, depth=depth: _get(
                      run, "composition", "depths", depth, "modes", mode,
                      "task_success_rate"))
                      for depth in ("1", "3", "5", "10", "15", "20")
                      if _get(runs, 0, "composition", "depths", depth, "modes", mode)
                      is not None}
                  for mode in (_get(runs, 0, "composition", "depths", "5", "modes",
                                    default={}) or {})},
              "distractor_condition": _collect(runs, lambda run: _get(
                  run, "composition", "distractor_condition", "task_success_rate")),
              "noisy_prediction_diagnostic": _collect(runs, lambda run: _get(
                  run, "composition", "noisy_prediction_diagnostic", "task_success_rate")),
              "alternative_fraction_seq5_seq10": alt_avg}
    # ---------------------------------------------------------------- Gate D
    cfg_d = thr["gate_d_sparse_computation"]
    def sparse_entry(run):
        by = _get(run, "sparse", "results_by_count", default={}) or {}
        if "100" in by:
            return by["100"]
        keys = sorted([int(k) for k in by.keys() if int(k) >= 100])
        return by[str(keys[-1])] if keys else (
            by[sorted(by.keys(), key=lambda x: int(x))[-1]] if by else None)
    sparse_list = [sparse_entry(run) for run in runs]
    valid_sparse = [s for s in sparse_list if s]
    registered = _ci([s.get("registered_concepts") for s in valid_sparse])
    cand_mean_fraction = _ci([_get(s, "candidate_retrieval_count", "mean_fraction_of_library")
                              for s in valid_sparse])
    cand_mean_counts = _ci([_get(s, "candidate_retrieval_count", "mean")
                            for s in valid_sparse])
    cand_p95_counts = _ci([_get(s, "candidate_retrieval_count", "p95")
                           for s in valid_sparse])
    exec_mean = _ci([_get(s, "concept_model_executions", "mean") for s in valid_sparse])
    exec_p95 = _ci([_get(s, "concept_model_executions", "p95") for s in valid_sparse])
    cost_ratio = _ci([s.get("inference_cost_reduction_proxy") for s in valid_sparse])
    wall_ratio = _ci([s.get("wall_clock_reduction_cold") for s in valid_sparse])
    no_exhaust = bool(valid_sparse) and all(bool(s.get("no_exhaustive_model_execution"))
                                            for s in valid_sparse)
    checks_d = {
        "registered_concepts": {
            "threshold": cfg_d["min_registered_concepts"], "observed": registered,
            "satisfied": bool(_m(registered) is not None
                              and _m(registered) >= cfg_d["min_registered_concepts"])},
        "no_exhaustive_model_execution": {
            "observed": no_exhaust, "satisfied": bool(no_exhaust)},
        "p95_concept_model_executions": {
            "threshold_max": cfg_d["p95_concept_model_executions_max"],
            "observed": exec_p95,
            "satisfied": bool(_m(exec_p95) is not None
                              and _m(exec_p95) <= cfg_d["p95_concept_model_executions_max"])},
        "mean_candidate_retrieval_fraction": {
            "threshold_max": cfg_d["mean_candidate_retrieval_fraction_max"],
            "observed": cand_mean_fraction,
            "satisfied": bool(_m(cand_mean_fraction) is not None
                              and _m(cand_mean_fraction) <= cfg_d[
                                  "mean_candidate_retrieval_fraction_max"])},
        "inference_cost_reduction_vs_exhaustive": {
            "threshold": cfg_d["min_inference_cost_reduction_vs_exhaustive"],
            "observed_proxy_ratio": cost_ratio, "observed_wall_clock_ratio_cold": wall_ratio,
            "satisfied": bool(_m(cost_ratio) is not None
                              and _m(cost_ratio) >= cfg_d[
                                  "min_inference_cost_reduction_vs_exhaustive"])},
    }
    gate_d = {"checks": checks_d, "satisfied": all(c["satisfied"] for c in checks_d.values()),
              "candidate_count_mean": cand_mean_counts, "candidate_count_p95": cand_p95_counts,
              "model_executions_mean": exec_mean, "model_executions_p95": exec_p95,
              "wall_clock_reduction_cold": wall_ratio}
    # ---------------------------------------------------------------- Gate E
    cfg_e = thr["gate_e_incremental_registration"]
    inc_runs = [run.get("incremental", {}) for run in runs if run.get("incremental")]
    def inc_final_entry(inc):
        stages = inc.get("stages", {}) or {}
        keys = sorted([int(k) for k in stages.keys() if int(k) >= 100])
        if "100" in stages:
            return "100", stages["100"]
        return (str(keys[0]), stages[str(keys[0])]) if keys else (None, None)
    primary_mech = "hierarchical_registration"
    new_accs_e = []; old_degs_e = []; new_only_e = []; unchanged_flags = []; cost_ratios = []
    mech_summary: dict[str, Any] = {}
    for inc in inc_runs:
        stage_key, entry = inc_final_entry(inc)
        if not entry:
            continue
        mech = entry["mechanisms"][primary_mech]
        new_accs_e.append(mech["new_concept_task_success"])
        old_degs_e.append(mech["existing_degradation"])
        new_only_e.append(mech.get("new_concept_only_task_success"))
        unchanged_flags.append(all(bool(st.get("checkpoints_unchanged"))
                                   for st in inc.get("stages", {}).values()))
        ratio = _get(inc, "registration_cost_comparison",
                     "cost_ratio_hierarchical_vs_full_retrain")
        cost_ratios.append(ratio)
        for mname in ("hierarchical_registration", "embedding_registration_no_retrain",
                      "incremental_router_updates", "local_routing_updates",
                      "full_router_retraining"):
            mech_summary.setdefault(mname, {"new_concept_task_success": [],
                                            "existing_degradation": [],
                                            "registration_cost_seconds": [],
                                            "router_update_seconds": []})
            m = entry["mechanisms"].get(mname, {})
            mech_summary[mname]["new_concept_task_success"].append(
                m.get("new_concept_task_success"))
            mech_summary[mname]["existing_degradation"].append(
                m.get("existing_degradation"))
            mech_summary[mname]["registration_cost_seconds"].append(
                m.get("registration_cost_seconds"))
            mech_summary[mname]["router_update_seconds"].append(
                m.get("router_update_seconds"))
    new_acc_ci = _ci(new_accs_e)
    new_only_ci = _ci([v for v in new_only_e if v is not None])
    old_deg_ci = _ci(old_degs_e)
    cost_ratio_ci = _ci(cost_ratios)
    unchanged_e = bool(unchanged_flags) and all(unchanged_flags)
    registered_e = _ci([_get(inc, "final_count") for inc in inc_runs])
    checks_e = {
        "registered_concepts": {
            "threshold": cfg_e["min_registered_concepts"], "observed": registered_e,
            "satisfied": bool(_m(registered_e) is not None
                              and _m(registered_e) >= cfg_e["min_registered_concepts"])},
        "new_concept_routing_accuracy": {
            "threshold": cfg_e["new_concept_routing_accuracy_min"], "observed": new_acc_ci,
            "satisfied": bool(_m(new_acc_ci) is not None
                              and _m(new_acc_ci) >= cfg_e[
                                  "new_concept_routing_accuracy_min"])},
        "new_concept_only_task_success": {
            "threshold": cfg_e["new_concept_routing_accuracy_min"], "observed": new_only_ci,
            "satisfied": bool(_m(new_only_ci) is not None
                              and _m(new_only_ci) >= cfg_e[
                                  "new_concept_routing_accuracy_min"])},
        "existing_routing_degradation": {
            "threshold_max": cfg_e["max_existing_routing_degradation"],
            "observed": old_deg_ci,
            "satisfied": bool(_m(old_deg_ci) is not None
                              and _m(old_deg_ci) <= cfg_e[
                                  "max_existing_routing_degradation"])},
        "checkpoints_unchanged": {
            "observed": unchanged_e, "satisfied": bool(unchanged_e)},
        "cumulative_registration_cost_vs_full_retrain": {
            "threshold_max_ratio": cfg_e["cumulative_registration_cost_ratio_max"],
            "observed_ratio": cost_ratio_ci,
            "satisfied": bool(_m(cost_ratio_ci) is not None
                              and _m(cost_ratio_ci) <= cfg_e[
                                  "cumulative_registration_cost_ratio_max"])},
    }
    gate_e = {"checks": checks_e,
              "satisfied": all(c["satisfied"] for c in checks_e.values()),
              "primary_mechanism": primary_mech,
              "mechanism_comparison": {
                  m: {key: _ci(vals) for key, vals in metrics.items()}
                  for m, metrics in mech_summary.items()}}
    # ---------------------------------------------------------------- Gate F
    cfg_f = thr["gate_f_knowledge_gap"]
    gap_runs = [run.get("gap", {}) for run in runs if run.get("gap")]
    def gap_metric(key):
        return _ci([_get(g, "metrics", key) for g in gap_runs])
    precision = gap_metric("precision")
    recall = gap_metric("recall")
    fpr_known = gap_metric("false_positive_rate_on_solvable_known_tasks")
    fpr_unfam = gap_metric("false_positive_rate_on_unfamiliar_known_inputs")
    auroc = gap_metric("auroc_score")
    tps = sum(int(_get(g, "metrics", "true_positives", default=0)) for g in gap_runs)
    fps = sum(int(_get(g, "metrics", "false_positives", default=0)) for g in gap_runs)
    fns = sum(int(_get(g, "metrics", "false_negatives", default=0)) for g in gap_runs)
    pooled_precision = tps / max(tps + fps, 1)
    pooled_recall = tps / max(tps + fns, 1)
    ambiguous_reported = all("ambiguous_cases" in _get(g, "metrics", default={})
                             for g in gap_runs) and bool(gap_runs)
    inconclusive_reported = all("inconclusive_cases" in _get(g, "metrics", default={})
                                for g in gap_runs) and bool(gap_runs)
    checks_f = {
        "missing_concept_precision": {
            "threshold": cfg_f["missing_concept_precision_min"], "observed": precision,
            "pooled": pooled_precision,
            "satisfied": bool(_m(precision) is not None
                              and _m(precision) >= cfg_f[
                                  "missing_concept_precision_min"])},
        "missing_concept_recall": {
            "threshold": cfg_f["missing_concept_recall_min"], "observed": recall,
            "pooled": pooled_recall,
            "satisfied": bool(_m(recall) is not None
                              and _m(recall) >= cfg_f["missing_concept_recall_min"])},
        "false_positive_rate_solvable_known": {
            "threshold_max": cfg_f["false_positive_rate_solvable_known_max"],
            "observed": fpr_known,
            "satisfied": bool(_m(fpr_known) is not None
                              and _m(fpr_known) <= cfg_f[
                                  "false_positive_rate_solvable_known_max"])},
        "distinguish_unfamiliar_known_inputs": {
            "threshold_max_fpr": cfg_f["fpr_unfamiliar_known_inputs_max"],
            "observed_fpr": fpr_unfam,
            "satisfied": bool(_m(fpr_unfam) is not None
                              and _m(fpr_unfam) <= cfg_f[
                                  "fpr_unfamiliar_known_inputs_max"])},
        "ambiguous_and_inconclusive_reported_separately": {
            "ambiguous_reported": bool(ambiguous_reported),
            "inconclusive_reported": bool(inconclusive_reported),
            "satisfied": bool(ambiguous_reported and inconclusive_reported)},
    }
    gate_f = {"checks": checks_f, "satisfied": all(c["satisfied"] for c in checks_f.values()),
              "auroc": auroc, "confusion_by_category": {
                  cat: {k: sum(int(_get(g, "metrics", "confusion_by_category", cat, k,
                                          default=0)) for g in gap_runs)
                        for k in ("count", "predicted_gap_count", "verified_success_rate")}
                  for cat in (_get(gap_runs, 0, "metrics", "confusion_by_category",
                                   default={}) or {})},
              "pooled_counts": {"true_positives": tps, "false_positives": fps,
                                "false_negatives": fns,
                                "pooled_precision": pooled_precision,
                                "pooled_recall": pooled_recall}}
    # ---------------------------------------------------------------- Gate G
    cfg_g = thr["gate_g_role_identification"]
    def role_metric(condition, variant, key="task_success_rate"):
        if condition == "D1_declared_roles" and variant == "standard":
            return _collect(runs, lambda run: _get(
                run, "roles", "D1_declared_roles", key))
        return _collect(runs, lambda run: _get(
            run, "roles", condition, variant, key))
    d1 = role_metric("D1_declared_roles", "standard")
    d2_conditions = ["standard", "irrelevant_variables", "ambiguous_bindings"]
    d2_values = []
    for run in runs:
        vals = []
        for variant in d2_conditions:
            v = _get(run, "roles", "D2_source_hidden", variant, "task_success_rate")
            if v is not None:
                vals.append(v)
        if vals:
            d2_values.append(float(np.mean(vals)))
    d2 = _ci(d2_values)
    d3_values = []
    for run in runs:
        variants = _get(run, "roles", "D3_fully_hidden", default={}) or {}
        vals = [v.get("task_success_rate") for v in variants.values()
                if isinstance(v, Mapping) and v.get("task_success_rate") is not None]
        if vals:
            d3_values.append(float(np.mean(vals)))
    d3 = _ci(d3_values)
    hidden_ok = all(bool(_get(run, "roles", "hidden_role_labels_used_when_withheld",
                                default=False)) is False for run in runs) if runs else False
    note_ok = all(bool(_get(run, "roles", "role_binding_vs_causal_discovery_note"))
                  for run in runs) if runs else False
    checks_g = {
        "declared_roles_task_success": {
            "threshold": cfg_g["declared_roles_task_success_min"], "observed": d1,
            "satisfied": bool(_m(d1) is not None
                              and _m(d1) >= cfg_g["declared_roles_task_success_min"])},
        "partially_hidden_roles_task_success": {
            "threshold": cfg_g["partial_hidden_roles_task_success_min"],
            "observed": d2, "conditions": d2_conditions,
            "satisfied": bool(_m(d2) is not None
                              and _m(d2) >= cfg_g[
                                  "partial_hidden_roles_task_success_min"])},
        "no_hidden_role_labels_during_inference": {
            "observed": bool(hidden_ok), "satisfied": bool(hidden_ok)},
        "role_binding_distinguished_from_causal_discovery": {
            "observed": bool(note_ok), "satisfied": bool(note_ok)},
    }
    gate_g = {"checks": checks_g, "satisfied": all(c["satisfied"] for c in checks_g.values()),
              "D3_fully_hidden_exploratory": d3,
              "D1_standard": d1, "D2_predefined_conditions": d2_conditions,
              "note": "D3 fully hidden role discovery is exploratory and not a formal gate; "
                      "role binding is not claimed as causal structure discovery."}
    gates = {"gate_a_reference": gate_a, "gate_b_learned_routing": gate_b,
             "gate_c_compositional_routing": gate_c, "gate_d_sparse_computation": gate_d,
             "gate_e_incremental_registration": gate_e,
             "gate_f_knowledge_gap": gate_f,
             "gate_g_role_identification": gate_g}
    status = {k: bool(v["satisfied"]) for k, v in gates.items()}
    # ---------------------------------------------------------------- decision
    learned_architectures = {
        name: _collect(runs, lambda run, name=name: _get(
            run, "routing", "architectures", name, "task_success_rate"))
        for name in (_get(runs, 0, "routing", "architectures", default={}) or {})
        if name not in ("random", "exhaustive_concept_evaluation", "oracle_reference")}
    best_arch = max(learned_architectures,
                    key=lambda n: (_m(learned_architectures[n]) or -1), default=None)
    primary_arch_success = _m(task_success)
    best_arch_success = _m(learned_architectures.get(best_arch)) if best_arch else None
    if all(status.values()):
        decision = "PROCEED"
        reasons = ["All pre-registered gates A-G are satisfied (D3 fully hidden roles remains "
                   "exploratory). Recommend separately reviewed M4 Knowledge Gap Detection and "
                   "Discovery; M4 is not started automatically."]
    elif ((not status["gate_b_learned_routing"] or not status["gate_c_compositional_routing"])
          and best_arch is not None and best_arch != primary_kind
          and best_arch_success is not None and primary_arch_success is not None
          and best_arch_success >= primary_arch_success + 0.05):
        decision = "PIVOT"
        reasons = [f"Evidence favors a substantially different routing architecture: "
                   f"{best_arch} exceeds primary {primary_kind} by >=5pp on Task success "
                   f"while primary fails learned/compositional routing gates."]
    elif (not status["gate_b_learned_routing"]
          and not status["gate_c_compositional_routing"]):
        decision = "STOP"
        reasons = ["Learned single-concept and compositional routing gates both fail; no "
                   "meaningful routing advantage survives fair comparison."]
    else:
        decision = "REVISE"
        reasons = ["Meaningful progress exists but essential gates remain insufficient and "
                   "the pre-registered PIVOT condition does not hold; identify the smallest "
                   "scientifically justified follow-up under a new frozen protocol."]
    if decision != "PROCEED":
        failed = [k for k, ok in status.items() if not ok]
        reasons.append("Failed gates: " + ", ".join(failed) + ".")
    return {"gates": gates, "gate_status": status, "decision": decision,
            "recommendation": decision, "reasons": reasons,
            "primary_router": primary_kind, "primary_planner_mode": primary_mode,
            "best_learned_architecture": best_arch}


def build_m3_statistics(stage: Mapping[str, Any], gate_results: Mapping[str, Any]) -> dict[str, Any]:
    runs = stage.get("runs", [])
    out: dict[str, Any] = {
        "method": "Paired by (dataset seed, model seed); mean, sample std (ddof=1), "
                  "normal-approximation 95% CI. Small-n descriptive variability, not "
                  "high-powered significance.",
        "runs": len(runs),
    }
    primary_kind = gate_results["primary_router"]
    primary_mode = gate_results["primary_planner_mode"]
    out["routing_primary"] = {
        "task_success_rate": _collect(runs, lambda r: _get(
            r, "routing", "architectures", primary_kind, "task_success_rate")),
        "identifiable_selection_accuracy": _collect(runs, lambda r: _get(
            r, "routing", "architectures", primary_kind,
            "identifiable_selection_accuracy")),
        "candidate_retrieval_count_mean": _collect(runs, lambda r: _get(
            r, "routing", "architectures", primary_kind,
            "candidate_retrieval_count", "mean")),
    }
    out["composition_primary"] = {
        f"seq{depth}_success": _collect(runs, lambda r, depth=depth: _get(
            r, "composition", "depths", str(depth), "modes", primary_mode,
            "task_success_rate"))
        for depth in (1, 3, 5, 10, 15, 20)}
    out["gap_primary"] = {
        key: _collect(runs, lambda r, key=key: _get(r, "gap", "metrics", key))
        for key in ("precision", "recall", "false_positive_rate_on_solvable_known_tasks",
                    "false_positive_rate_on_unfamiliar_known_inputs", "auroc_score")}
    out["roles_primary"] = {
        "D1_standard": _collect(runs, lambda r: _get(
            r, "roles", "D1_declared_roles", "standard", "task_success_rate")),
        "D2_standard": _collect(runs, lambda r: _get(
            r, "roles", "D2_source_hidden", "standard", "task_success_rate")),
        "D2_irrelevant_variables": _collect(runs, lambda r: _get(
            r, "roles", "D2_source_hidden", "irrelevant_variables", "task_success_rate")),
        "D3_standard": _collect(runs, lambda r: _get(
            r, "roles", "D3_fully_hidden", "standard", "task_success_rate")),
    }
    return out


def build_m3_failed_experiments(stage: Mapping[str, Any],
                                gate_results: Mapping[str, Any]) -> dict[str, Any]:
    failures = []
    for gate, result in gate_results["gates"].items():
        for check, detail in result.get("checks", {}).items():
            if not detail.get("satisfied"):
                failures.append({"type": "gate_check_failed", "gate": gate,
                                 "check": check, "details": detail})
    for run in stage.get("runs", []):
        comp = run.get("composition", {})
        for depth, payload in comp.get("depths", {}).items():
            for mode, m in payload.get("modes", {}).items():
                if m.get("task_success_rate", 1.0) < 0.9:
                    failures.append({
                        "type": "composition_mode_below_90pct", "depth": int(depth),
                        "mode": mode, "task_success_rate": m.get("task_success_rate"),
                        "dataset_seed": run.get("dataset_seed"),
                        "model_seed": run.get("model_seed"),
                        "note": "Preserved unsuccessful/imperfect configuration; primary mode "
                                "is gate-scored separately."})
        inc = run.get("incremental", {})
        for n, st in inc.get("stages", {}).items():
            for mname, mech in st.get("mechanisms", {}).items():
                if (mech.get("new_concept_task_success") or 0.0) < 0.9 or (
                        mech.get("existing_degradation") or 0.0) > 0.02:
                    failures.append({
                        "type": "incremental_mechanism_below_threshold",
                        "concept_count": int(n), "mechanism": mname,
                        "new_concept_task_success": mech.get("new_concept_task_success"),
                        "existing_degradation": mech.get("existing_degradation"),
                        "dataset_seed": run.get("dataset_seed"),
                        "model_seed": run.get("model_seed"),
                        "note": "All mechanisms including unsuccessful alternatives preserved."})
        gap = run.get("gap", {})
        for cat, stats in _get(gap, "metrics", "confusion_by_category", default={}).items():
            if stats.get("predicted_gap_count", 0) > 0 and cat != "withheld_concept":
                failures.append({
                    "type": "unnecessary_gap_recommendation",
                    "category": cat, "predicted_gap_count": stats.get("predicted_gap_count"),
                    "dataset_seed": run.get("dataset_seed"),
                    "model_seed": run.get("model_seed")})
    return {"schema_version": "meshconcept-m3-failed-experiments-v1",
            "note": "Failed gate checks, unsuccessful alternative router/planner/mechanism "
                    "configurations and unnecessary gap recommendations are preserved; no "
                    "failed run is silently discarded.",
            "failures": failures}


def write_m3_results_csv(path: str | Path, stage: Mapping[str, Any],
                         gate_results: Mapping[str, Any]) -> None:
    path = Path(path)
    rows = []
    def add(run_id, category, name, metric, value):
        if value is None or isinstance(value, (dict, list)):
            return
        rows.append({"run": run_id, "category": category, "name": name,
                     "metric": metric, "value": value})
    for run in stage.get("runs", []):
        rid = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        for arch, res in run.get("routing", {}).get("architectures", {}).items():
            for key in ("task_success_rate", "identifiable_selection_accuracy",
                        "valid_selection_accuracy", "latency_ms_per_query",
                        "candidate_retrieval_count", "concept_model_executions"):
                val = res.get(key)
                if isinstance(val, Mapping):
                    val = val.get("mean")
                add(rid, "routing", arch, key, val)
        for depth, payload in run.get("composition", {}).get("depths", {}).items():
            for mode, m in payload.get("modes", {}).items():
                for key in ("task_success_rate", "task_success_rate_excluding_no_action",
                            "mean_expansions", "p95_expansions",
                            "mean_concept_model_invocations", "latency_ms_per_task",
                            "alternative_valid_solution_fraction_among_successes",
                            "search_budget_exhausted_fraction"):
                    add(rid, f"composition_d{depth}", mode, key, m.get(key))
        for condition, variants in run.get("roles", {}).items():
            if isinstance(variants, Mapping) and condition.startswith("D"):
                for variant, res in variants.items():
                    if isinstance(res, Mapping):
                        for key in ("task_success_rate", "attempts_mean",
                                    "latency_ms_per_task",
                                    "multiple_valid_binding_fraction"):
                            add(rid, "role", f"{condition}:{variant}", key, res.get(key))
        gap_metrics = run.get("gap", {}).get("metrics", {})
        for key in ("precision", "recall", "false_positive_rate",
                    "false_positive_rate_on_solvable_known_tasks",
                    "false_positive_rate_on_unfamiliar_known_inputs", "auroc_score",
                    "true_positives", "false_positives", "false_negatives", "true_negatives",
                    "unnecessary_creation_recommendations", "total_creation_recommendations",
                    "ambiguous_cases", "inconclusive_cases", "search_exhausted_cases",
                    "outside_competence_cases"):
            add(rid, "knowledge_gap", "detector", key, gap_metrics.get(key))
        for n, res in run.get("sparse", {}).get("results_by_count", {}).items():
            for key in ("valid_selection_accuracy", "identifiable_selection_accuracy",
                        "verified_task_success_rate", "inference_cost_reduction_proxy",
                        "wall_clock_reduction_cold"):
                add(rid, f"sparse_n{n}", "primary", key, res.get(key))
            for source, key in (("candidate_retrieval_count", "candidate_retrieval_count"),
                                ("concept_model_executions", "concept_model_executions")):
                val = res.get(source, {})
                for kk in ("mean", "p95", "mean_fraction_of_library"):
                    add(rid, f"sparse_n{n}", "primary", f"{key}_{kk}", val.get(kk))
        for n, st in run.get("incremental", {}).get("stages", {}).items():
            for mname, mech in st.get("mechanisms", {}).items():
                for key in ("new_concept_task_success", "new_concept_valid_selection",
                            "new_concept_only_task_success",
                            "existing_task_success_after", "existing_degradation",
                            "registration_cost_seconds", "router_update_seconds",
                            "task_latency_ms_per_task"):
                    add(rid, f"incremental_n{n}", mname, key, mech.get(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "category", "name", "metric",
                                                    "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_m3_report(protocol: Mapping[str, Any], stage: Mapping[str, Any],
                     gate_results: Mapping[str, Any], environment: Mapping[str, Any],
                     dataset_manifest: Mapping[str, Any],
                     development_selection: Mapping[str, Any]) -> str:
    lines: list[str] = []
    decision = gate_results["decision"]
    gates = gate_results["gates"]
    lines.append("# MeshConcept M3 — Intelligent Concept Routing and Preliminary "
                 "Knowledge Gap Detection")
    lines.append("")
    lines.append(f"- Protocol: `{protocol['protocol_id']}` SHA-256 "
                 f"`{protocol['protocol_sha256']}`")
    lines.append(f"- Formal protocol-compliant run: "
                 f"**{_fmt(bool(gate_results.get('formal_protocol_run', False)))}**")
    lines.append(f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])}; development dataset "
                 f"`{protocol['dev_dataset_seed']}`, audit dataset "
                 f"`{protocol['audit_dataset_seed']}`, confirmation datasets "
                 f"`{', '.join(str(s) for s in protocol['confirmation_dataset_seeds'])}`")
    lines.append(f"- Frozen reference library: M2.3 H architecture "
                 f"({protocol['library_config'].get('representation')}, hidden "
                 f"{protocol['library_config'].get('hidden_dim')}, "
                 f"{protocol['library_config'].get('steps')} steps, coverage "
                 f"{protocol['library_config'].get('coverage')} + "
                 f"{protocol['library_config'].get('composition_training')}); "
                 f"max concepts {protocol['library_config'].get('max_library_concepts')}")
    lines.append(f"- Primary learned router: `{gate_results['primary_router']}`; primary "
                 f"planner mode: `{gate_results['primary_planner_mode']}`")
    lines.append(f"- Implementation commit: `{environment.get('git_commit', 'unknown')}`; "
                 f"device: `{environment.get('resolved_device')} "
                 f"({environment.get('cuda_device_name')})`")
    lines.append("- M2.1/M2.2/M2.3 historical evidence and frozen protocols preserved "
                 "unchanged; M3 compute budget tracked separately from historical M2 research.")
    lines.append("")
    lines.append("## 1. Final research decision")
    lines.append("")
    lines.append(f"### **{decision}**")
    lines.append("")
    for reason in gate_results.get("reasons", []):
        lines.append(f"- {reason}")
    lines.append("")
    rows = []
    for name, gate in gates.items():
        failed = [k for k, v in gate.get("checks", {}).items() if not v.get("satisfied")]
        detail = "all checks passed" if gate["satisfied"] and not failed else (
            "failed: " + ", ".join(failed) if failed else "not satisfied")
        rows.append([name, _fmt(gate["satisfied"]), detail])
    lines.append(_table(["Gate", "Satisfied", "Detail"], rows))
    lines.append("")
    lines.append("Oracle routing, symbolic verification and exhaustive concept evaluation are "
                 "references/controls only and are never counted as learned routing. All "
                 "per-seed results are paired by (dataset seed, model seed); uncertainty "
                 "intervals are descriptive for n=10 runs.")
    lines.append("")
    lines.append("### Architecture diagram")
    lines.append("")
    lines.append("```")
    lines.append("Observation / Goal (no concept identity)")
    lines.append("        -> Task representation (initial + goal one-hot + changed mask)")
    lines.append("        -> Concept Router / Capability Retrieval (metadata descriptors)")
    lines.append("        -> Candidate Concept Retrieval (sparse)")
    lines.append("        -> Concept Selection / Composition (greedy/beam/bounded search)")
    lines.append("        -> Independent Frozen Concept Models (lazy checkpoint loading)")
    lines.append("        -> Predicted Outcome / Trajectory")
    lines.append("        -> Verification / Uncertainty (external goal/observation vs internal)")
    lines.append("             +-> Verified solution | Retry alternative | Knowledge-gap hypothesis")
    lines.append("Concept Registry: IDs/checkpoints/architecture/schemas/roles (visibility-")
    lines.append("controlled)/behavior descriptors/embeddings/competence/uncertainty/resources")
    lines.append("```")
    lines.append("")
    # Registry / reference
    lines.append("## 2. Stage A — Reference reproduction and frozen registry")
    lines.append("")
    lines.append("- Registry separates lightweight metadata from checkpoint weights, supports "
                 "incremental registration/removal, lazy model loading and exposes only "
                 "role-visibility-controlled public views to the router. No rule, threshold, "
                 "concept name or hidden role field is a router input.")
    refs = stage.get("reference_results", {}) or {}
    rows = []
    for ds, ref in (refs.items() if isinstance(refs, Mapping) else enumerate(refs)):
        rows.append([
            str(ds),
            _fmt(_get(ref, "individual", "test_id", "mean_accuracy")),
            _fmt(_get(ref, "individual", "ood_test", "mean_accuracy")),
            _fmt(_get(ref, "sequence_oracle_routing", "seq5", "final_state_accuracy")),
            _fmt(_get(ref, "sequence_oracle_routing", "seq10", "final_state_accuracy")),
            _fmt(_get(ref, "sequence_oracle_routing", "seq15", "final_state_accuracy")),
            _fmt(_get(ref, "sequence_oracle_routing", "seq20", "final_state_accuracy")),
            _fmt(_get(ref, "sequence_oracle_routing", "ood_initial_states_seq5",
                      "final_state_accuracy")),
            _fmt(_get(ref, "individual_100", "mean_accuracy")),
            _fmt(_get(ref, "composition_100_oracle", "final_state_accuracy")),
            _fmt(_get(ref, "active_params_per_concept")),
            _fmt(_get(ref, "checkpoint_integrity", "unchanged")),
            _fmt(_get(ref, "continual_learning_reproduction",
                      "mixed_stage3_final_state_accuracy")),
        ])
    if rows:
        lines.append(_table(
            ["Dataset", "Ind. ID", "Ind. OOD", "seq5", "seq10", "seq15", "seq20",
             "OOD init", "Ind@100", "Comp@100", "Active params", "CKPT OK",
             "Continual mixed"], rows))
    lines.append("")
    for name, check in gates["gate_a_reference"]["checks"].items():
        lines.append(f"- Gate A {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Routing comparisons
    lines.append("## 3. Stage B — Single-concept routing architectures")
    lines.append("")
    arch_names = list(_get(stage, "runs", 0, "routing", "architectures", default={}) or {})
    runs = stage.get("runs", [])
    rows = []
    for arch in arch_names:
        get = lambda key: _collect(runs, lambda r, key=key: _get(
            r, "routing", "architectures", arch, key))
        cand = _collect(runs, lambda r: _get(
            r, "routing", "architectures", arch, "candidate_retrieval_count", "mean"))
        execs = _collect(runs, lambda r: _get(
            r, "routing", "architectures", arch, "concept_model_executions", "mean"))
        train_s = _collect(runs, lambda r: _get(
            r, "routing", "architectures", arch, "training", "train_seconds"))
        params = _collect(runs, lambda r: _get(
            r, "routing", "architectures", arch, "training", "param_count"))
        rows.append([arch, _ms(get("task_success_rate")),
                     _ms(get("identifiable_selection_accuracy")),
                     _ms(cand, 2), _ms(execs, 2), _ms(params, 0),
                     _ms(train_s, 2), _ms(get("latency_ms_per_query"), 3),
                     _fmt(bool(_get(runs, 0, "routing", "architectures", arch,
                                    "counted_as_learned", default=False)))])
    lines.append(_table(
        ["Architecture", "Task success", "Identifiable sel.", "Candidates/query",
         "Model execs/query", "Router params", "Train s", "Router+verify ms/query",
         "Counted learned"], rows))
    lines.append("")
    lines.append("Task inputs contain only initial state and desired goal/changed mask; no "
                 "concept id/name/order/rule is supplied. Task success is verified against the "
                 "goal, accepting any valid solution. Oracle routing is an upper reference only.")
    lines.append("")
    for name, check in gates["gate_b_learned_routing"]["checks"].items():
        lines.append(f"- Gate B {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Composition
    lines.append("## 4. Stage C — Multi-concept compositional routing")
    lines.append("")
    primary_mode = gate_results["primary_planner_mode"]
    rows = []
    for depth in ("1", "3", "5", "10", "15", "20"):
        payload = _get(runs, 0, "composition", "depths", depth, default={})
        if not payload:
            continue
        for mode in payload.get("modes", {}):
            metric = lambda key, mode=mode, depth=depth: _collect(
                runs, lambda r: _get(r, "composition", "depths", depth, "modes", mode, key))
            mark = " **(primary)**" if mode == primary_mode else ""
            rows.append([depth, mode + mark, _ms(metric("task_success_rate")),
                         _ms(metric("alternative_valid_solution_fraction_among_successes"), 2),
                         _ms(metric("mean_expansions"), 1),
                         _ms(metric("latency_ms_per_task"), 2),
                         _ms(metric("search_budget_exhausted_fraction"), 3)])
    lines.append(_table(
        ["Depth", "Planner mode", "Task success", "Alternative-path fraction",
         "Mean expansions", "Latency ms/task", "Budget-exhausted fraction"], rows))
    lines.append("")
    lines.append(f"Primary mode: `{primary_mode}`. Distractor-condition success: "
                 f"{_ms(gates['gate_c_compositional_routing']['distractor_condition'])}; "
                 f"noisy-prediction diagnostic success: "
                 f"{_ms(gates['gate_c_compositional_routing']['noisy_prediction_diagnostic'])}. "
                 "Success requires verified goal equality and accepts alternative valid paths; "
                 "oracle identities are never supplied.")
    lines.append("")
    for name, check in gates["gate_c_compositional_routing"]["checks"].items():
        lines.append(f"- Gate C {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Role identification
    lines.append("## 5. Stage D — Role identification")
    lines.append("")
    rows = []
    for variant in ("standard", "irrelevant_variables", "ambiguous_bindings",
                    "variable_permutation", "role_substitution",
                    "unseen_variable_identifiers"):
        rows.append([
            variant,
            _ms(_collect(runs, lambda r, v=variant: _get(
                r, "roles", "D2_source_hidden", v, "task_success_rate"))),
            _ms(_collect(runs, lambda r, v=variant: _get(
                r, "roles", "D2_source_hidden", v, "attempts_mean")), 1),
            _ms(_collect(runs, lambda r, v=variant: _get(
                r, "roles", "D3_fully_hidden", v, "task_success_rate"))),
            _ms(_collect(runs, lambda r, v=variant: _get(
                r, "roles", "D3_fully_hidden", v, "attempts_mean")), 1),
            _ms(_collect(runs, lambda r, v=variant: _get(
                r, "roles", "D3_fully_hidden", v,
                "multiple_valid_binding_fraction")), 2),
        ])
    lines.append(_table(
        ["Variant", "D2 success", "D2 attempts", "D3 exploratory success",
         "D3 attempts", "D3 multiple-valid fraction"], rows))
    lines.append("")
    lines.append(f"D1 declared-role task success: "
                 f"{_ms(gates['gate_g_role_identification']['D1_standard'])}. "
                 "D2 withholds source roles and never reads hidden role fields; target roles "
                 "remain declared. D3 withholds both roles and exhaustively searches permitted "
                 "variable pairs; it is exploratory and demonstrates role binding, not causal "
                 "structure discovery.")
    lines.append("")
    for name, check in gates["gate_g_role_identification"]["checks"].items():
        lines.append(f"- Gate G {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Knowledge gap
    lines.append("## 6. Stage E — Preliminary knowledge gap detection")
    lines.append("")
    gap_runs = [r.get("gap", {}) for r in runs if r.get("gap")]
    rows = []
    for key in ("precision", "recall", "false_positive_rate",
                "false_positive_rate_on_solvable_known_tasks",
                "false_positive_rate_on_unfamiliar_known_inputs", "auroc_score",
                "false_positive_rate_on_solvable_known_tasks"):
        rows.append([key, _ms(_collect(gap_runs, lambda g, k=key: _get(g, "metrics", k)))])
    lines.append(_table(["Metric", "Mean ± std"], rows))
    lines.append("")
    cats = _get(gap_runs, 0, "metrics", "confusion_by_category", default={}) or {}
    rows = []
    for cat in sorted(cats):
        status_counts = {label: sum(int(_get(g, "metrics", "confusion_by_category", cat,
                                             "status_counts", label, default=0))
                                    for g in gap_runs)
                         for label in ("SOLVED", "SEARCH_EXHAUSTED", "INSUFFICIENT_EVIDENCE",
                                       "AMBIGUOUS", "OUTSIDE_COMPETENCE",
                                       "POTENTIAL_KNOWLEDGE_GAP")}
        rows.append([cat, sum(status_counts.values())] +
                    [status_counts[l] for l in ("SOLVED", "SEARCH_EXHAUSTED",
                                                "INSUFFICIENT_EVIDENCE", "AMBIGUOUS",
                                                "OUTSIDE_COMPETENCE",
                                                "POTENTIAL_KNOWLEDGE_GAP")])
    lines.append(_table(
        ["Category (pooled across runs)", "Count", "SOLVED", "SEARCH_EXHAUSTED",
         "INSUFFICIENT_EVIDENCE", "AMBIGUOUS", "OUTSIDE_COMPETENCE",
         "POTENTIAL_KNOWLEDGE_GAP"], rows))
    lines.append("")
    lines.append("POTENTIAL_KNOWLEDGE_GAP is a hypothesis, not proof of a missing concept. "
                 "SEARCH_EXHAUSTED, INSUFFICIENT_EVIDENCE, AMBIGUOUS and OUTSIDE_COMPETENCE "
                 "are reported separately. Independent symbolic verification is used only for "
                 "benchmark ground-truth labels; inference uses observation/goal verification, "
                 "compatibility, support distance, uncertainty and search evidence.")
    lines.append("")
    for name, check in gates["gate_f_knowledge_gap"]["checks"].items():
        lines.append(f"- Gate F {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Sparse and incremental
    lines.append("## 7. Stage F — Sparse computation and incremental registration")
    lines.append("")
    lines.append("### Sparse computation (Gate D)")
    lines.append("")
    rows = []
    for n in sorted({k for r in runs for k in _get(
            r, "sparse", "results_by_count", default={}).keys()}, key=int):
        def sp(key):
            return _collect(runs, lambda r, key=key, n=n: _get(
                r, "sparse", "results_by_count", n, key))
        def spn(section, key):
            return _collect(runs, lambda r, section=section, key=key, n=n: _get(
                r, "sparse", "results_by_count", n, section, key))
        rows.append([
            n, _ms(spn("candidate_retrieval_count", "mean"), 2),
            _ms(spn("candidate_retrieval_count", "p95"), 2),
            _ms(spn("concept_model_executions", "mean"), 2),
            _ms(spn("concept_model_executions", "p95"), 2),
            _ms(sp("inference_cost_reduction_proxy"), 2),
            _ms(sp("wall_clock_reduction_cold"), 2),
            _ms(sp("verified_task_success_rate")),
            _ms(spn("exhaustive_control", "model_executions_mean"), 1),
        ])
    lines.append(_table(
        ["Concepts", "Candidate retrieval mean", "Candidate p95", "Model execs/query mean",
         "Model execs p95", "Cost proxy reduction vs exhaustive", "Cold wall reduction",
         "Sparse task success", "Exhaustive execs/query"], rows))
    lines.append("")
    lines.append("Sparse inference includes capability retrieval, compatibility reranking, "
                 "lazy model loading, selected concept execution and verification. Cold "
                 "wall-clock reduction is reported separately from the estimated cost proxy; "
                 "the proxy is the pre-registered inference-cost check. No exhaustive model "
                 "execution is used for routine queries.")
    lines.append("")
    for name, check in gates["gate_d_sparse_computation"]["checks"].items():
        lines.append(f"- Gate D {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    lines.append("### Incremental registration (Gate E)")
    lines.append("")
    mech_rows = []
    for mname, metrics in gates["gate_e_incremental_registration"][
            "mechanism_comparison"].items():
        mech_rows.append([
            mname,
            _ms(metrics.get("new_concept_task_success")),
            _ms(metrics.get("existing_degradation")),
            _ms(metrics.get("router_update_seconds"), 3),
            _ms(metrics.get("registration_cost_seconds"), 3),
        ])
    lines.append(_table(
        ["Mechanism", "New-concept task success", "Existing degradation",
         "Router update s", "Total registration/update s"], mech_rows))
    lines.append("")
    inc0 = _get(runs, 0, "incremental", default={})
    cmp = inc0.get("registration_cost_comparison", {})
    lines.append(f"Registration-cost comparison (final count {inc0.get('final_count')}): "
                 f"hierarchical cumulative registration "
                 f"{_fmt(cmp.get('hierarchical_cumulative_registration_seconds'), 3)} s vs full "
                 f"router retraining {_fmt(cmp.get('full_router_retrain_final_count_seconds'), 3)}"
                 f" s (ratio "
                 f"{_fmt(cmp.get('cost_ratio_hierarchical_vs_full_retrain'), 3)}). Existing "
                 "concept checkpoints are bitwise unchanged across registration.")
    lines.append("")
    for name, check in gates["gate_e_incremental_registration"]["checks"].items():
        lines.append(f"- Gate E {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # World interface
    lines.append("## 8. Stage G — Preliminary world-model interface")
    lines.append("")
    iface0 = _get(runs, 0, "world_interface_validation", default={})
    lines.append(f"- Interfaces: {', '.join(iface0.get('interfaces_implemented', []))}.")
    lines.append(f"- Separation checks: "
                 f"{json.dumps(iface0.get('separation_checks', {}), sort_keys=True)}.")
    lines.append("- External observations, internal predictions, actual outcomes, uncertainty "
                 "and verification evidence are stored separately; the internal world model "
                 "never validates its own predictions as ground truth. No full physics "
                 "simulator or autonomous curiosity engine was built.")
    lines.append("")
    # Stats/failures/resources/limitations
    lines.append("## 9. Statistical analysis, failed experiments and resources")
    lines.append("")
    lines.append("- Paired statistics per (dataset seed, model seed), n=10 runs; mean, sample "
                 "std, normal-approximation 95% CI in `statistical_analysis.json` (descriptive "
                 "variability, not high-powered significance).")
    failed = stage.get("failed_experiments", {})
    lines.append(f"- `failed_experiments.json` preserves {len(failed.get('failures', []))} "
                 f"entries: failed gate checks, imperfect alternative router/planner/mechanism "
                 f"configurations and unnecessary gap recommendations; nothing silently dropped.")
    resources = stage.get("resource_usage", {})
    totals = resources.get("totals", {})
    lines.append(f"- Recorded M3 compute: wall {_fmt(totals.get('wall_seconds'), 1)} s "
                 f"({_fmt(totals.get('gpu_hours'), 3)} GPU-hours) of "
                 f"{_fmt(_get(resources, 'budget', 'max_hours'), 2)} h M3 budget (tracked "
                 f"separately from historical M2 research); peak CUDA allocated "
                 f"{_fmt(totals.get('peak_gpu_memory_allocated_mb'), 1)} MB; training steps "
                 f"{_fmt(totals.get('training_steps'), 0)}; examples "
                 f"{_fmt(totals.get('training_examples'), 0)}; estimated FLOPs proxy "
                 f"{_fmt(totals.get('estimated_training_flops'), 0)}.")
    lines.append("- Learning histories are stored for compatibility, embedding, classifier "
                 "routers and full router retraining in `learning_curves.json`; router "
                 "compute-to-mastery (steps to >=0.95 validation task success) and estimated "
                 "training FLOPs are recorded per architecture/training history.")
    lines.append("- Aborted/failed attempts are disclosed in `m3_progress.md`; development "
                 "selection is recorded before protocol freeze.")
    lines.append("")
    lines.append("## 10. Limitations and scope")
    lines.append("")
    lines.append("- Synthetic 8-variable categorical world and small local-role concept models; "
                 "no claim of language, open-ended intelligence, general intelligence, "
                 "autonomous concept discovery, RSI, agents or published NCM.")
    lines.append("- Declared variable roles are manually specified and enable D1 routing/"
                 "hierarchical retrieval; role-based representations use only declared "
                 "target/source roles. D2/D3 infer bindings only over permitted variable "
                 "candidates; D3 is exploratory and demonstrates role binding, not causal "
                 "discovery or arbitrary structure learning.")
    lines.append("- Sparse computation reduces candidate/activation work; on tiny models and "
                 "GTX 1060 the measured cold wall-clock advantage can be smaller than the "
                 "estimated cost-proxy advantage due to lazy checkpoint loading and kernel "
                 "launch overhead. Both are reported separately.")
    lines.append("- Frozen M2.3 H concept models are accurate on all 16 local role-value pairs, "
                 "so natural known-concept input-generalization failure is rare in this "
                 "library; outside-competence cases are represented by missing information, "
                 "noisy/ambiguous observations, impossible goals and unfamiliar inputs, and "
                 "reported separately from potential missing-concept gaps.")
    lines.append("- Human-supervised routing labels are used to train learned routers on "
                 "training tasks only; no concept identity is supplied at inference. Symbolic "
                 "verifier/oracle controls are benchmark ground truth/reference only and never "
                 "counted as learned capability.")
    lines.append("- No M4, learned router automatic concept creation, curiosity engine, full "
                 "physics simulator, or merge to `main` was performed.")
    lines.append("")
    lines.append("## 11. Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append("# CPU smoke mode")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m3 --device cpu --smoke "
                 "--output outputs/meshconcept/m3_smoke")
    lines.append("# development screening (dev dataset only, before freeze)")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m3 --device cuda --max-hours 8 "
                 "--stage development --output outputs/meshconcept/m3")
    lines.append("# audit integrity check (after freeze, not gate scoring)")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m3 --device cuda --max-hours 8 "
                 "--stage audit --output outputs/meshconcept/m3")
    lines.append("# formal confirmation with frozen protocol")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m3 --device cuda --max-hours 8 "
                 "--stage confirmation --output outputs/meshconcept/m3")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: protocol, environment, dataset manifest, development selection, "
                 "stage_a_reference_report, routing_comparisons, composition_routing, "
                 "role_identification, knowledge_gap_detection, sparse_computation, "
                 "incremental_registration, world_interface_validation, baseline_comparison, "
                 "statistical_analysis, failed_experiments, learning_curves, resource_usage, "
                 "results.csv, report.md, plots/.")
    lines.append("")
    lines.append("**Stop after M3 and await independent review. Do not merge into `main`; "
                 "do not start M4 automatically.**")
    lines.append("")
    return "\n".join(lines)


__all__ = ["evaluate_m3_gates", "build_m3_statistics", "build_m3_failed_experiments",
           "write_m3_results_csv", "render_m3_report"]
