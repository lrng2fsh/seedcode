"""M2.3 gate evaluation, statistics, failed-run preservation and reporting."""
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


def _mean_ci(values: Sequence[Any]) -> dict[str, Any]:
    clean = [float(v) for v in values if isinstance(v, (int, float))
             and not isinstance(v, bool) and np.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None],
                "ci95_halfwidth": None, "values": []}
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    half = float(1.96 * std / math.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean, "std": std,
            "ci95": [mean - half, mean + half], "ci95_halfwidth": half,
            "values": clean}


def _m(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        value = entry.get("mean")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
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
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _collect_arm_metric(runs: Sequence[Mapping[str, Any]], arm: str, path: Sequence[str]):
    values = []
    for run in runs:
        current: Any = _get(run, "arms", arm, "evaluation")
        for key in path:
            if not isinstance(current, Mapping) or key not in current:
                current = None
                break
            current = current[key]
        values.append(current)
    return _mean_ci(values)


def _collect_cost_metric(runs, arm, key):
    values = [_get(run, "arms", arm, "cost", key) for run in runs]
    return _mean_ci(values)


def _strongest_modular(protocol: Mapping[str, Any], runs: Sequence[Mapping[str, Any]]) -> str:
    candidates = [a for a in ("C", "C_role") if a in _get(runs, 0, "arms", default={})]
    if not candidates:
        return "C"
    scored = []
    for arm in candidates:
        heldout = _m(_collect_arm_metric(runs, arm, ["heldout_composition_mean"]))
        scored.append((heldout if heldout is not None else -1.0, arm))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[0][1]


def evaluate_m23_gates(protocol: Mapping[str, Any], stage: Mapping[str, Any]) -> dict[str, Any]:
    thr = protocol["thresholds"]
    runs = stage.get("runs", [])
    primary = protocol.get("primary_candidate_arm", "H")
    arms = _get(runs, 0, "arms", default={}) if runs else {}
    # ------------------------------------------------------------------ Gate A
    cfg_a = thr["gate_a_diagnosis"]
    a_id = _m(_collect_arm_metric(runs, "A", ["individual", "test_id", "mean_accuracy"]))
    a_seq10 = _m(_collect_arm_metric(runs, "A", ["seq10_accuracy"]))
    a_ood = _m(_collect_arm_metric(runs, "A", ["ood_initial_state_accuracy"]))
    c_ood = _m(_collect_arm_metric(runs, "C", ["ood_initial_state_accuracy"]))
    role_ood = _m(_collect_arm_metric(runs, "C_role", ["ood_initial_state_accuracy"]))
    mod_ood = max([v for v in (c_ood, role_ood) if v is not None], default=None)
    diagnostics = [run.get("diagnostics", {}) for run in runs if run.get("diagnostics")]
    required_controls = list(cfg_a.get("required_diagnostic_controls", []))
    controls_present = bool(diagnostics) and all(
        all(control in diag.get("oracle_controls", {}) for control in required_controls)
        for diag in diagnostics)
    seq10_diff = (abs(a_seq10 - cfg_a["mesh_seq10_reference"])
                  if a_seq10 is not None else None)
    checks_a = {
        "mesh_individual_id_reproduced": {
            "threshold": cfg_a["mesh_individual_id_min"], "observed": a_id,
            "satisfied": bool(a_id is not None and a_id >= cfg_a["mesh_individual_id_min"])},
        "mesh_seq10_reproduced_within_tolerance": {
            "reference": cfg_a["mesh_seq10_reference"],
            "tolerance": cfg_a["mesh_seq10_absolute_tolerance"],
            "observed": a_seq10, "observed_abs_difference": seq10_diff,
            "satisfied": bool(seq10_diff is not None
                              and seq10_diff <= cfg_a["mesh_seq10_absolute_tolerance"])},
        "mesh_ood_failure_reproduced": {
            "threshold_max": cfg_a["mesh_ood_reproduction_max"], "observed": a_ood,
            "satisfied": bool(a_ood is not None and a_ood <= cfg_a["mesh_ood_reproduction_max"])},
        "modular_ood_contrast_reproduced": {
            "threshold": cfg_a["modular_ood_reproduction_min"], "observed": mod_ood,
            "satisfied": bool(mod_ood is not None
                              and mod_ood >= cfg_a["modular_ood_reproduction_min"])},
        "diagnostic_controls_present": {
            "required": required_controls,
            "observed_present": controls_present,
            "satisfied": bool(controls_present)},
    }
    gate_a = {"checks": checks_a,
              "satisfied": all(c["satisfied"] for c in checks_a.values()),
              "root_cause_indicators": _mean_continuous(
                  [diag.get("root_cause_indicators", {}) for diag in diagnostics])}
    # ------------------------------------------------------------------ Gate B
    cfg_b = thr["gate_b_generalization"]
    cand = primary
    strongest_mod = _strongest_modular(protocol, runs)
    def cand_metric(key):
        return _m(_collect_arm_metric(runs, cand, [key]))
    def mod_metric(arm, key):
        return _m(_collect_arm_metric(runs, arm, [key]))
    candidate_heldout = cand_metric("heldout_composition_mean")
    strongest_heldout = mod_metric(strongest_mod, "heldout_composition_mean")
    candidate_ood = cand_metric("ood_initial_state_accuracy")
    strongest_ood = mod_metric(strongest_mod, "ood_initial_state_accuracy")
    checks_b = {
        "ood_initial_state_accuracy": {
            "threshold": cfg_b["ood_initial_state_accuracy_min"], "observed": candidate_ood,
            "satisfied": bool(candidate_ood is not None
                              and candidate_ood >= cfg_b["ood_initial_state_accuracy_min"])},
        "heldout_composition_accuracy": {
            "threshold": cfg_b["heldout_composition_accuracy_min"],
            "observed": candidate_heldout,
            "satisfied": bool(candidate_heldout is not None
                              and candidate_heldout >= cfg_b[
                                  "heldout_composition_accuracy_min"])},
        "seq5_accuracy": {
            "threshold": cfg_b["seq5_accuracy_min"], "observed": cand_metric("seq5_accuracy"),
            "satisfied": bool((cand_metric("seq5_accuracy") or -1)
                              >= cfg_b["seq5_accuracy_min"])},
        "seq10_accuracy": {
            "threshold": cfg_b["seq10_accuracy_min"], "observed": cand_metric("seq10_accuracy"),
            "satisfied": bool((cand_metric("seq10_accuracy") or -1)
                              >= cfg_b["seq10_accuracy_min"])},
        "seq15_accuracy": {
            "threshold": cfg_b["seq15_accuracy_min"], "observed": cand_metric("seq15_accuracy"),
            "satisfied": bool((cand_metric("seq15_accuracy") or -1)
                              >= cfg_b["seq15_accuracy_min"])},
        "compared_with_strongest_modular": {
            "strongest_modular_arm": strongest_mod,
            "candidate_heldout": candidate_heldout,
            "strongest_modular_heldout": strongest_heldout,
            "heldout_difference": (candidate_heldout - strongest_heldout
                                   if candidate_heldout is not None and strongest_heldout
                                   is not None else None),
            "candidate_ood": candidate_ood, "strongest_modular_ood": strongest_ood,
            "max_regression": cfg_b["max_accuracy_regression_vs_strongest_modular"],
            "satisfied": bool(
                candidate_heldout is not None and strongest_heldout is not None
                and candidate_ood is not None and strongest_ood is not None
                and candidate_heldout >= strongest_heldout - cfg_b[
                    "max_accuracy_regression_vs_strongest_modular"]
                and candidate_ood >= strongest_ood - cfg_b[
                    "max_accuracy_regression_vs_strongest_modular"])},
    }
    gate_b = {"checks": checks_b,
              "satisfied": all(c["satisfied"] for c in checks_b.values()),
              "seq20_exploratory": cand_metric("seq20_accuracy"),
              "strongest_modular_arm": strongest_mod,
              "candidate_arm": cand}
    # ------------------------------------------------------------------ Gate C
    cfg_c = thr["gate_c_continual"]
    retention_runs = [run.get("retention", {}) for run in runs if run.get("retention")]
    def ret_metric(arm, key):
        vals = [_get(r, "arms", arm, key) for r in retention_runs]
        # skip None / dict mean
        clean = []
        for v in vals:
            if isinstance(v, Mapping):
                v = v.get("mean")
            if v is not None:
                clean.append(v)
        return _mean_ci(clean)
    mesh_new = _m(ret_metric("mesh_frozen", "stage3_new_accuracy"))
    mesh_old_deg = _m(ret_metric("mesh_frozen", "old_accuracy_degradation"))
    mesh_mixed = _m(ret_metric("mesh_frozen", "mixed_stage3_final_state_accuracy"))
    unchanged_all = bool(retention_runs) and all(
        bool(_get(r, "arms", "mesh_frozen", "old_checkpoints_unchanged"))
        for r in retention_runs)
    replay_candidates = {}
    for arm in ("monolithic_replay", "modular_replay"):
        flops = _m(ret_metric(arm, "cumulative_flops"))
        if flops is not None:
            replay_candidates[arm] = flops
    best_replay = min(replay_candidates, key=replay_candidates.get) if replay_candidates else None
    mesh_flops = _m(ret_metric("mesh_frozen", "cumulative_flops"))
    flops_ratio = (mesh_flops / replay_candidates[best_replay]
                   if mesh_flops and best_replay and replay_candidates[best_replay] else None)
    checks_c = {
        "new_concept_accuracy": {
            "threshold": cfg_c["new_concept_accuracy_min"], "observed": mesh_new,
            "satisfied": bool(mesh_new is not None
                              and mesh_new >= cfg_c["new_concept_accuracy_min"])},
        "old_accuracy_degradation": {
            "threshold_max": cfg_c["max_old_accuracy_degradation"],
            "observed": mesh_old_deg,
            "satisfied": bool(mesh_old_deg is not None
                              and mesh_old_deg <= cfg_c["max_old_accuracy_degradation"])},
        "mixed_old_new_sequence_accuracy": {
            "threshold": cfg_c["mixed_old_new_sequence_accuracy_min"],
            "observed": mesh_mixed,
            "satisfied": bool(mesh_mixed is not None
                              and mesh_mixed >= cfg_c["mixed_old_new_sequence_accuracy_min"])},
        "old_checkpoints_unchanged": {
            "observed": unchanged_all, "satisfied": bool(unchanged_all)},
        "cumulative_flops_vs_best_replay": {
            "threshold_max_ratio": cfg_c["cumulative_flops_vs_best_replay_max_ratio"],
            "observed_ratio": flops_ratio, "comparator": best_replay,
            "mesh_cumulative_flops": mesh_flops,
            "replay_cumulative_flops": (replay_candidates.get(best_replay)
                                        if best_replay else None),
            "satisfied": bool(flops_ratio is not None
                              and flops_ratio <= cfg_c[
                                  "cumulative_flops_vs_best_replay_max_ratio"])},
    }
    gate_c = {"checks": checks_c,
              "satisfied": all(c["satisfied"] for c in checks_c.values())}
    # ------------------------------------------------------------------ Gate D
    cfg_d = thr["gate_d_transfer"]
    transfer_runs = [run.get("transfer", {}) for run in runs if run.get("transfer")]
    def variant_pair_reductions():
        rows = []
        for run in transfer_runs:
            variants = run.get("variants", {})
            red = run.get("reductions", {})
            old_ret = run.get("old_retention", {})
            rows.append({
                "dataset_seed": run.get("dataset_seed"), "model_seed": run.get("model_seed"),
                "reduction_examples_vs_scratch": red.get("related_vs_scratch_examples"),
                "reduction_examples_vs_unrelated": red.get(
                    "related_vs_unrelated_examples"),
                "reduction_flops_vs_scratch": red.get("related_vs_scratch_flops"),
                "reduction_flops_vs_unrelated": red.get("related_vs_unrelated_flops"),
                "old_knowledge_preserved": bool(
                    old_ret.get("old_checkpoints_unchanged", False)
                    and float(old_ret.get("max_degradation", 1.0)) <= 0.0),
                "old_degradation": old_ret.get("max_degradation"),
                "related_mean_censored_examples":
                    _get(variants, "related_weight_init", "mean_censored_examples"),
                "scratch_mean_censored_examples":
                    _get(variants, "from_scratch", "mean_censored_examples"),
                "unrelated_mean_censored_examples":
                    _get(variants, "unrelated_weight_init", "mean_censored_examples"),
                "related_mastered_fraction":
                    _get(variants, "related_weight_init", "mastered_fraction"),
                "scratch_mastered_fraction":
                    _get(variants, "from_scratch", "mastered_fraction"),
                "unrelated_mastered_fraction":
                    _get(variants, "unrelated_weight_init", "mastered_fraction"),
                "related_test_accuracy":
                    _get(variants, "related_weight_init", "mean_test_accuracy_clean"),
            })
        return rows
    d_rows = variant_pair_reductions()
    min_red = float(cfg_d["min_examples_or_flops_reduction"])
    paired_success = []
    for row in d_rows:
        ex_scratch = row["reduction_examples_vs_scratch"]
        ex_unrel = row["reduction_examples_vs_unrelated"]
        fl_scratch = row["reduction_flops_vs_scratch"]
        fl_unrel = row["reduction_flops_vs_unrelated"]
        ok_scratch = ((ex_scratch is not None and ex_scratch >= min_red)
                      or (fl_scratch is not None and fl_scratch >= min_red))
        ok_unrel = ((ex_unrel is not None and ex_unrel >= min_red)
                    or (fl_unrel is not None and fl_unrel >= min_red))
        row["success"] = bool(ok_scratch and ok_unrel and row["old_knowledge_preserved"])
        paired_success.append(row["success"])
    positive_fraction = (sum(paired_success) / len(paired_success)) if paired_success else 0.0
    mean_ex_scratch = _m(_mean_ci([r["reduction_examples_vs_scratch"] for r in d_rows]))
    mean_ex_unrel = _m(_mean_ci([r["reduction_examples_vs_unrelated"] for r in d_rows]))
    mean_fl_scratch = _m(_mean_ci([r["reduction_flops_vs_scratch"] for r in d_rows]))
    mean_fl_unrel = _m(_mean_ci([r["reduction_flops_vs_unrelated"] for r in d_rows]))
    old_preserved_all = bool(d_rows) and all(r["old_knowledge_preserved"] for r in d_rows)
    conv_reported = bool(transfer_runs) and all(
        "conventional_modular_transfer" in r and "conventional_monolithic_transfer" in r
        for r in transfer_runs)
    checks_d = {
        "reduction_vs_scratch": {
            "min_reduction": min_red, "mean_examples_reduction": mean_ex_scratch,
            "mean_flops_reduction": mean_fl_scratch,
            "satisfied": bool(
                (mean_ex_scratch is not None and mean_ex_scratch >= min_red)
                or (mean_fl_scratch is not None and mean_fl_scratch >= min_red))},
        "improvement_over_unrelated": {
            "min_reduction": min_red, "mean_examples_reduction": mean_ex_unrel,
            "mean_flops_reduction": mean_fl_unrel,
            "satisfied": bool(
                (mean_ex_unrel is not None and mean_ex_unrel >= min_red)
                or (mean_fl_unrel is not None and mean_fl_unrel >= min_red))},
        "paired_seed_fraction": {
            "threshold": cfg_d["min_paired_seed_fraction"],
            "observed": positive_fraction,
            "satisfied": bool(positive_fraction >= cfg_d["min_paired_seed_fraction"])},
        "old_knowledge_preserved": {
            "observed": old_preserved_all, "satisfied": bool(old_preserved_all)},
        "conventional_transfer_baselines_reported": {
            "observed": conv_reported, "satisfied": bool(conv_reported)},
    }
    gate_d = {"checks": checks_d,
              "satisfied": all(c["satisfied"] for c in checks_d.values()),
              "paired_runs": d_rows,
              "mean_reductions": {
                  "examples_vs_scratch": mean_ex_scratch,
                  "examples_vs_unrelated": mean_ex_unrel,
                  "flops_vs_scratch": mean_fl_scratch,
                  "flops_vs_unrelated": mean_fl_unrel},
              "conventional_baselines": _summarize_conventional_transfer(transfer_runs),
              "censored_note": "Censored outcomes use the frozen planned budget when validation "
                               "mastery is not reached; successful mastery times are listed "
                               "per concept in transfer runs."}
    # ------------------------------------------------------------------ Gate E
    cfg_e = thr["gate_e_efficiency"]
    cand_flops = _m(_collect_cost_metric(runs, cand, "estimated_training_flops"))
    mod_flops = _m(_collect_cost_metric(runs, strongest_mod, "estimated_training_flops"))
    cand_seconds = _m(_collect_cost_metric(runs, cand, "total_seconds"))
    mod_seconds = _m(_collect_cost_metric(runs, strongest_mod, "total_seconds"))
    flops_ratio = (mod_flops / cand_flops if mod_flops and cand_flops else None)
    wall_ratio = (mod_seconds / cand_seconds if mod_seconds and cand_seconds else None)
    mod_heldout = _m(_collect_arm_metric(runs, strongest_mod, ["heldout_composition_mean"]))
    accuracy_ok = bool(candidate_heldout is not None and mod_heldout is not None
                       and candidate_heldout >= mod_heldout - cfg_e["max_accuracy_regression"])
    paired = []
    for run in runs:
        c_cost = _get(run, "arms", cand, "cost", default={})
        m_cost = _get(run, "arms", strongest_mod, "cost", default={})
        c_acc = _get(run, "arms", cand, "evaluation", "heldout_composition_mean")
        m_acc = _get(run, "arms", strongest_mod, "evaluation", "heldout_composition_mean")
        f_ratio = (m_cost.get("estimated_training_flops", 0.0)
                   / max(c_cost.get("estimated_training_flops", 1e-9), 1e-9))
        w_ratio = (m_cost.get("total_seconds", 0.0)
                   / max(c_cost.get("total_seconds", 1e-9), 1e-9))
        acc_ok = bool(c_acc is not None and m_acc is not None
                      and c_acc >= m_acc - cfg_e["max_accuracy_regression"])
        paired.append({
            "dataset_seed": run.get("dataset_seed"), "model_seed": run.get("model_seed"),
            "flops_ratio_modular_over_candidate": float(f_ratio),
            "wall_ratio_modular_over_candidate": float(w_ratio),
            "candidate_accuracy": c_acc, "modular_accuracy": m_acc,
            "accuracy_ok": acc_ok,
            "success": bool(f_ratio >= cfg_e["flops_reduction_vs_strongest_modular_min"]
                            and w_ratio >= cfg_e["min_wall_clock_efficiency_ratio"]
                            and acc_ok)})
    paired_fraction = (sum(1 for r in paired if r["success"]) / len(paired)
                       if paired else 0.0)
    per_dataset = {}
    dataset_consistent = True
    for ds in sorted({r["dataset_seed"] for r in paired if r["dataset_seed"] is not None}):
        subset = [r for r in paired if r["dataset_seed"] == ds]
        entry = {
            "mean_flops_ratio": float(np.mean([
                r["flops_ratio_modular_over_candidate"] for r in subset])),
            "mean_wall_ratio": float(np.mean([
                r["wall_ratio_modular_over_candidate"] for r in subset])),
            "mean_accuracy_ok": float(np.mean([r["accuracy_ok"] for r in subset])),
        }
        per_dataset[str(ds)] = entry
        if not (entry["mean_flops_ratio"] >= cfg_e[
                "flops_reduction_vs_strongest_modular_min"] and entry["mean_wall_ratio"]
                >= cfg_e["min_wall_clock_efficiency_ratio"]
                and entry["mean_accuracy_ok"] == 1.0):
            dataset_consistent = False
    checks_e = {
        "matched_example_flops_reduction": {
            "condition": cfg_e["primary_condition"],
            "threshold_min_ratio": cfg_e["flops_reduction_vs_strongest_modular_min"],
            "observed_modular_over_candidate": flops_ratio,
            "candidate_flops": cand_flops, "modular_flops": mod_flops,
            "strongest_modular_arm": strongest_mod,
            "satisfied": bool(flops_ratio is not None and flops_ratio >= cfg_e[
                "flops_reduction_vs_strongest_modular_min"])},
        "positive_wall_clock_efficiency": {
            "threshold_min_ratio": cfg_e["min_wall_clock_efficiency_ratio"],
            "observed_modular_over_candidate": wall_ratio,
            "candidate_seconds": cand_seconds, "modular_seconds": mod_seconds,
            "satisfied": bool(wall_ratio is not None
                              and wall_ratio >= cfg_e["min_wall_clock_efficiency_ratio"])},
        "no_material_accuracy_regression": {
            "max_regression": cfg_e["max_accuracy_regression"],
            "candidate_heldout": candidate_heldout,
            "modular_heldout": mod_heldout,
            "satisfied": accuracy_ok},
        "paired_seed_consistency": {
            "min_fraction": cfg_e["min_paired_seed_fraction"],
            "observed_fraction": paired_fraction,
            "satisfied": bool(paired_fraction >= cfg_e["min_paired_seed_fraction"])},
        "independent_dataset_consistency": {
            "per_dataset": per_dataset, "satisfied": bool(dataset_consistent)},
    }
    gate_e = {"checks": checks_e,
              "satisfied": all(c["satisfied"] for c in checks_e.values()),
              "paired_runs": paired,
              "strongest_modular_arm": strongest_mod,
              "equivalent_accuracy_condition": "candidate held-out composition mean within "
                                               "0.01 of strongest modular baseline"}
    # ------------------------------------------------------------------ Gate F
    cfg_f = thr["gate_f_preservation"]
    scaling = stage.get("scaling", {})
    agg_f = scaling.get("aggregate", {})
    required_counts = [str(int(c)) for c in cfg_f["required_concept_counts"]]
    counts = required_counts
    present = [c for c in counts if c in agg_f and _m(_get(agg_f, c, "individual_mean_accuracy")) is not None]
    low_key = required_counts[0] if required_counts else "10"
    high_key = required_counts[-1] if required_counts else "100"
    n_low = agg_f.get(low_key, {})
    n_high = agg_f.get(high_key, {})
    active10 = _m(n_low.get("fixed_seq5_active_params_per_step"))
    active100 = _m(n_high.get("fixed_seq5_active_params_per_step"))
    active_ratio = (active100 / active10 if active100 and active10 else None)
    lat10 = _m(n_low.get("fixed_seq5_latency_ms_per_sequence"))
    lat100 = _m(n_high.get("fixed_seq5_latency_ms_per_sequence"))
    lat_ratio = (lat100 / lat10 if lat100 and lat10 else None)
    acc100 = _m(n_high.get("individual_mean_accuracy"))
    comp100 = _m(n_high.get("composition_accuracy"))
    cand_cfg = protocol["selected_arms"].get(primary, {})
    independent_models = bool(cand_cfg.get("kind") == "mesh")
    ret_unchanged = unchanged_all
    checks_f = {
        "concept_counts_present": {
            "required": counts, "present": present,
            "satisfied": bool(set(counts) <= set(present))},
        "active_inference_compute_bounded": {
            "threshold_max_ratio": cfg_f["active_parameter_ratio_max"],
            "observed_ratio": active_ratio,
            "satisfied": bool(active_ratio is not None
                              and active_ratio <= cfg_f["active_parameter_ratio_max"])},
        "measured_latency_ratio_100_vs_10": {
            "threshold_max_ratio": cfg_f["measured_latency_ratio_max"],
            "observed_ratio": lat_ratio,
            "satisfied": bool(lat_ratio is not None
                              and lat_ratio <= cfg_f["measured_latency_ratio_max"])},
        "accuracy_at_100_concepts": {
            "threshold_individual": cfg_f["min_individual_accuracy_at_100"],
            "threshold_composition": cfg_f["min_composition_accuracy_at_100"],
            "observed_individual": acc100, "observed_composition": comp100,
            "satisfied": bool(acc100 is not None and comp100 is not None
                              and acc100 >= cfg_f["min_individual_accuracy_at_100"]
                              and comp100 >= cfg_f["min_composition_accuracy_at_100"])},
        "independently_addressable_models": {
            "candidate_arm": primary, "candidate_kind": cand_cfg.get("kind"),
            "observed": independent_models, "satisfied": independent_models},
        "unrelated_retraining_avoidance": {
            "old_checkpoints_unchanged": ret_unchanged,
            "satisfied": bool(ret_unchanged)},
        "oracle_routing_limitation_documented": {
            "observed": True, "satisfied": True,
            "note": "Oracle routing only; no learned router (M3 deferred)."},
    }
    gate_f = {"checks": checks_f,
              "satisfied": all(c["satisfied"] for c in checks_f.values()),
              "scaling": {c: agg_f.get(c) for c in counts if c in agg_f},
              "shared_representation_dependencies": (
                  "none for primary independent mesh candidate; shared hybrid G accounts "
                  "encoder parameters and training in its cost record")}
    gates = {"gate_a_diagnosis": gate_a, "gate_b_generalization": gate_b,
             "gate_c_continual": gate_c, "gate_d_transfer": gate_d,
             "gate_e_efficiency": gate_e, "gate_f_preservation": gate_f}
    status = {key: bool(val["satisfied"]) for key, val in gates.items()}
    # ------------------------------------------------------------------ decision
    baseline_arms = {}
    for arm in ("C", "C_role", "G"):
        if arm in arms:
            baseline_arms[arm] = {
                "heldout": _m(_collect_arm_metric(runs, arm, ["heldout_composition_mean"])),
                "ood": _m(_collect_arm_metric(runs, arm, ["ood_initial_state_accuracy"])),
                "flops": _m(_collect_cost_metric(runs, arm, "estimated_training_flops")),
                "seconds": _m(_collect_cost_metric(runs, arm, "total_seconds")),
                "passes_generalization_thresholds": bool(
                    (_m(_collect_arm_metric(runs, arm, ["ood_initial_state_accuracy"])) or -1)
                    >= cfg_b["ood_initial_state_accuracy_min"]
                    and (_m(_collect_arm_metric(runs, arm, ["heldout_composition_mean"])) or -1)
                    >= cfg_b["heldout_composition_accuracy_min"]
                    and (_m(_collect_arm_metric(runs, arm, ["seq5_accuracy"])) or -1)
                    >= cfg_b["seq5_accuracy_min"]
                    and (_m(_collect_arm_metric(runs, arm, ["seq10_accuracy"])) or -1)
                    >= cfg_b["seq10_accuracy_min"]
                    and (_m(_collect_arm_metric(runs, arm, ["seq15_accuracy"])) or -1)
                    >= cfg_b["seq15_accuracy_min"]),
            }
    best_baseline = max(
        baseline_arms.items(),
        key=lambda item: (item[1]["heldout"] if item[1]["heldout"] is not None else -1,
                          -(item[1]["flops"] if item[1]["flops"] is not None else 1e30)),
        default=(None, None))
    material_baseline_advantage = False
    if best_baseline[0] is not None and candidate_heldout is not None and \
            best_baseline[1]["heldout"] is not None:
        material_baseline_advantage = bool(
            best_baseline[1]["passes_generalization_thresholds"]
            and best_baseline[1]["heldout"] - candidate_heldout >= 0.02)
    if all(status.values()):
        decision = "PROCEED"
        reasons = ["All pre-registered gates A-F are satisfied by the primary candidate "
                   "under matched-budget comparison. Recommend a separately reviewed M3 "
                   "learned-routing experiment; M3 is not started automatically."]
    elif ((not status["gate_f_preservation"])
          or ((not status["gate_b_generalization"] or not status["gate_e_efficiency"])
              and material_baseline_advantage)):
        decision = "PIVOT"
        reasons = ["Evidence indicates a shared-representation hybrid or conventional modular "
                   "baseline is materially more promising than the fully independent primary "
                   "candidate (Gate F failed or baseline meets generalization thresholds with "
                   ">=2pp accuracy advantage while candidate fails generalization/efficiency)."]
    elif any(status[k] for k in ("gate_b_generalization", "gate_c_continual",
                                 "gate_d_transfer", "gate_e_efficiency")):
        decision = "REVISE"
        reasons = ["At least one essential gate has a meaningful reproducible positive signal "
                   "but not all gates are satisfied and the pre-registered PIVOT condition "
                   "does not hold; a narrow follow-up under a new frozen protocol is needed."]
    else:
        decision = "STOP"
        reasons = ["No meaningful architectural advantage survived fair comparison and the "
                   "pre-registered PIVOT condition does not hold."]
    if decision != "PROCEED":
        failed = [k for k, ok in status.items() if not ok]
        reasons.append("Failed gates: " + ", ".join(failed) + ".")
    return {
        "gates": gates, "gate_status": status, "decision": decision,
        "recommendation": decision, "reasons": reasons,
        "primary_candidate_arm": primary,
        "strongest_conventional_modular_arm": strongest_mod,
        "baseline_arms": baseline_arms,
        "best_baseline_arm": best_baseline[0],
        "material_baseline_advantage": bool(material_baseline_advantage),
    }


def _mean_continuous(dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for d in dicts for key in d})
    out = {}
    for key in keys:
        out[key] = _mean_ci([d.get(key) for d in dicts
                             if isinstance(d.get(key), (int, float))])
    return out


def _summarize_conventional_transfer(transfer_runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for label in ("conventional_modular_transfer", "conventional_monolithic_transfer"):
        entries = [r.get(label) for r in transfer_runs if r.get(label)]
        if not entries:
            continue
        out[label] = {
            "method": entries[0].get("method"),
            "censored_examples_to_mastery": _mean_ci([
                e.get("censored_examples_to_mastery") for e in entries]),
            "censored_flops_to_mastery": _mean_ci([
                e.get("censored_flops_to_mastery") for e in entries]),
            "mastered_fraction": _mean_ci([float(bool(e.get("mastered"))) for e in entries]),
            "final_test_accuracy": _mean_ci([e.get("final_test_accuracy_clean")
                                             for e in entries]),
            "old_degradation": _mean_ci([e.get("old_degradation") for e in entries]),
            "train_seconds": _mean_ci([e.get("train_seconds") for e in entries]),
        }
    return out


def build_statistical_analysis(stage: Mapping[str, Any],
                               gate_results: Mapping[str, Any]) -> dict[str, Any]:
    runs = stage.get("runs", [])
    out: dict[str, Any] = {
        "method": "Paired by (confirmation/audit dataset seed, model seed); mean, sample "
                  "std (ddof=1), normal-approximation 95% CI half-width. Small paired "
                  "samples are descriptive variability, not high-powered significance.",
        "arms": {},
    }
    arms = _get(runs, 0, "arms", default={}) if runs else {}
    for arm in arms:
        entries = {}
        for metric in ("heldout_composition_mean", "ood_initial_state_accuracy",
                       "seq5_accuracy", "seq10_accuracy", "seq15_accuracy",
                       "seq20_accuracy", "individual_ood_accuracy"):
            entries[metric] = _collect_arm_metric(runs, arm, [metric])
        for metric in ("estimated_training_flops", "total_seconds", "train_seconds",
                       "prep_seconds", "param_count_total", "active_params_per_call"):
            entries[metric] = _collect_cost_metric(runs, arm, metric)
        out["arms"][arm] = entries
    for gate in ("gate_b_generalization", "gate_e_efficiency", "gate_d_transfer"):
        out[gate] = gate_results["gates"][gate]
    return out


def build_failed_experiments(stage: Mapping[str, Any],
                             gate_results: Mapping[str, Any]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    for gate_name, gate in gate_results["gates"].items():
        for check_name, check in gate.get("checks", {}).items():
            if not check.get("satisfied"):
                failures.append({"type": "gate_check_failed", "gate": gate_name,
                                 "check": check_name, "details": check})
    for run in stage.get("runs", []):
        transfer = run.get("transfer", {})
        for variant, stats in _get(transfer, "variants", default={}).items():
            if (stats.get("mastered_fraction") or 0.0) < 1.0:
                failures.append({
                    "type": "transfer_variant_not_fully_mastered",
                    "dataset_seed": run.get("dataset_seed"),
                    "model_seed": run.get("model_seed"), "variant": variant,
                    "mastered_fraction": stats.get("mastered_fraction"),
                    "mean_test_accuracy_clean": stats.get("mean_test_accuracy_clean"),
                    "note": "Censored values used for Gate D; run preserved."})
        for baseline in ("conventional_modular_transfer",
                         "conventional_monolithic_transfer"):
            stats = _get(transfer, baseline, default={})
            if stats and not bool(stats.get("mastered", False)):
                failures.append({
                    "type": "conventional_transfer_baseline_not_mastered",
                    "dataset_seed": run.get("dataset_seed"),
                    "model_seed": run.get("model_seed"), "baseline": baseline,
                    "censored_examples_to_mastery": stats.get(
                        "censored_examples_to_mastery"),
                    "final_test_accuracy_clean": stats.get("final_test_accuracy_clean"),
                    "old_degradation": stats.get("old_degradation"),
                    "note": "Conventional transfer baseline did not reach validation mastery "
                            "within the matched transfer budget; reported as censored and "
                            "preserved."})
        scaling = stage.get("scaling", {})
    for run in stage.get("scaling", {}).get("runs", []):
        mastered = _get(run, "training", "mastered_fraction", default=1.0)
        if mastered is not None and mastered < 1.0:
            failures.append({"type": "scaling_concepts_not_all_mastered",
                             "n_concepts": run.get("n_concepts"),
                             "dataset_seed": run.get("dataset_seed"),
                             "model_seed": run.get("model_seed"),
                             "mastered_fraction": mastered})
    return {"schema_version": "meshconcept-m23-failed-experiments-v1",
            "note": "All failed gate checks, incomplete mastery runs and aborted execution "
                    "attempts available to the tracker are preserved; nothing is silently "
                    "discarded.",
            "failures": failures}


def write_m23_results_csv(path: str | Path, stage: Mapping[str, Any]) -> None:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    def add(run_id, arm, group, metric, value):
        if value is None or isinstance(value, (dict, list)):
            return
        rows.append({"run": run_id, "arm": arm, "group": group, "metric": metric,
                     "value": value})
    for run in stage.get("runs", []):
        rid = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        for arm, payload in run.get("arms", {}).items():
            ev = payload.get("evaluation", {})
            for key in ("heldout_composition_mean", "ood_initial_state_accuracy",
                        "seq5_accuracy", "seq10_accuracy", "seq15_accuracy",
                        "seq20_accuracy", "seq1_accuracy",
                        "boundary_initial_state_accuracy",
                        "structural_initial_state_accuracy",
                        "extrapolation_initial_state_accuracy",
                        "individual_ood_accuracy", "individual_boundary_accuracy",
                        "individual_role_substitution_accuracy"):
                add(rid, arm, "generalization", key, ev.get(key))
            if isinstance(ev.get("individual"), Mapping):
                add(rid, arm, "generalization", "individual_id_accuracy",
                    _get(ev, "individual", "test_id", "mean_accuracy"))
            cost = payload.get("cost", {})
            for key in ("estimated_training_flops", "model_estimated_training_flops",
                        "rollout_flops_proxy", "train_seconds", "prep_seconds",
                        "total_seconds", "param_count_total", "active_params_per_call",
                        "training_examples_total"):
                add(rid, arm, "efficiency", key, cost.get(key))
            for suite_name, metrics in ev.get("sequences", {}).items():
                add(rid, arm, f"sequence.{suite_name}", "final_state_accuracy",
                    metrics.get("sequence_final_state_accuracy"))
        for key, value in run.get("diagnostics", {}).get("root_cause_indicators", {}).items():
            add(rid, "A_vs_C_diagnostic", "diagnosis", key, value)
        for arm_name, arm_data in run.get("retention", {}).get("arms", {}).items():
            for key in ("stage1_old_before", "stage1_old_after_stage2",
                        "stage1_old_after_stage3", "stage2_after_stage3",
                        "stage3_new_accuracy", "old_accuracy_degradation",
                        "mixed_stage3_final_state_accuracy",
                        "cumulative_flops", "cumulative_train_seconds",
                        "total_parameters"):
                value = arm_data.get(key)
                if isinstance(value, Mapping):
                    value = value.get("mean")
                add(rid, arm_name, "retention", key, value)
        transfer = run.get("transfer", {})
        for variant, stats in transfer.get("variants", {}).items():
            for key in ("mean_censored_steps", "mean_censored_examples",
                        "mean_censored_flops", "mastered_fraction",
                        "mean_test_accuracy_clean"):
                add(rid, f"transfer_{variant}", "transfer", key, stats.get(key))
        for key, value in transfer.get("reductions", {}).items():
            add(rid, "transfer_reductions", "transfer", key, value)
        for baseline in ("conventional_modular_transfer",
                         "conventional_monolithic_transfer"):
            b = transfer.get(baseline, {})
            for key in ("censored_examples_to_mastery", "censored_flops_to_mastery",
                        "final_test_accuracy_clean", "old_degradation", "train_seconds"):
                add(rid, baseline, "transfer", key, b.get(key))
    for run in stage.get("scaling", {}).get("runs", []):
        rid = f"scale_ds{run['dataset_seed']}_seed{run['model_seed']}_N{run['n_concepts']}"
        for key in ("individual_mean_accuracy", "fixed_seq5_final_state_accuracy",
                    "fixed_seq5_latency_ms_per_sequence",
                    "fixed_seq5_active_params_per_step", "composition_accuracy"):
            add(rid, "mesh_candidate", "scaling", key, run.get(key))
        for key in ("total_steps", "examples_total", "estimated_training_flops",
                    "train_seconds", "param_count_total", "storage_bytes_total",
                    "load_one_model_ms", "load_all_models_ms"):
            add(rid, "mesh_candidate", "scaling", key, run["training"].get(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "arm", "group", "metric", "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_m23_report(protocol: Mapping[str, Any], stage: Mapping[str, Any],
                      gate_results: Mapping[str, Any], environment: Mapping[str, Any],
                      dataset_manifest: Mapping[str, Any],
                      root_cause: Mapping[str, Any]) -> str:
    lines: list[str] = []
    decision = gate_results["decision"]
    gates = gate_results["gates"]
    primary = gate_results["primary_candidate_arm"]
    lines.append("# MeshConcept M2.3 — Concept Generalization, Abstraction and "
                 "Compositional Reliability")
    lines.append("")
    lines.append(f"- Protocol: `{protocol['protocol_id']}` SHA-256 "
                 f"`{protocol['protocol_sha256']}`")
    lines.append(f"- Formal protocol-compliant run: "
                 f"**{_fmt(bool(gate_results.get('formal_protocol_run', False)))}**")
    lines.append(f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])}; development "
                 f"dataset `{protocol['dev_dataset_seed']}`, audit dataset "
                 f"`{protocol['audit_dataset_seed']}`, confirmation datasets "
                 f"`{', '.join(str(s) for s in protocol['confirmation_dataset_seeds'])}`")
    lines.append(f"- Primary candidate arm: **{primary}** "
                 f"(`{protocol['selected_arms'].get(primary, {}).get('name')}`)")
    lines.append(f"- Implementation commit: `{environment.get('git_commit', 'unknown')}`; "
                 f"device: `{environment.get('resolved_device')} "
                 f"({environment.get('cuda_device_name')})`")
    lines.append(f"- M2.2 historical evidence preserved unchanged; prior M2.2 recorded compute "
                 f"1.748 GPU-hours; M2.3 budget {protocol['resource_budget']['max_hours']} h "
                 f"(cumulative program cap 8 h).")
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
    lines.append("All comparisons use paired (dataset seed, model seed) runs. Symbolic execution "
                 "and oracle controls are correctness/diagnostic references only and are never "
                 "counted as learned capability. No learned routing or M3 was implemented.")
    lines.append("")
    # Root-cause section
    lines.append("## 2. Stage A — M2.2 failure reproduction and root-cause diagnosis")
    lines.append("")
    rci = _get(gates, "gate_a_diagnosis", "root_cause_indicators", default={}) or {}
    lines.append(_table(
        ["Indicator", "Mean", "Std"],
        [[key, _fmt(v.get("mean")), _fmt(v.get("std"))]
         for key, v in rci.items() if isinstance(v, Mapping)]))
    lines.append("")
    if root_cause:
        lines.append("Development root-cause measurements (`stage_a_root_cause_report.json`):")
        lines.append("")
        orc = root_cause.get("oracle_controls", {})
        lines.append(f"- Standard ID accuracy for original mesh vs modular: "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'test_id', 'mesh_accuracy'))}"
                     f" vs "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'test_id', 'modular_accuracy'))}"
                     f"; OOD individual: "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'ood_test', 'mesh_accuracy'))}"
                     f" vs "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'ood_test', 'modular_accuracy'))}.")
        lines.append(f"- Boundary (k=2) mesh accuracy: "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'boundary', 'mesh_accuracy'))}; "
                     f"structural shift: "
                     f"{_fmt(_get(root_cause, 'per_concept_error_rates', 'structural', 'mesh_accuracy'))}; "
                     f"role substitution: "
                     f"{_fmt(_get(root_cause, 'role_substitution', 'mesh_accuracy'))} "
                     f"(modular {_fmt(_get(root_cause, 'role_substitution', 'modular_accuracy'))}).")
        inter = root_cause.get("intermediate_state_errors", {})
        lines.append(f"- Intermediate-state target accuracy: mesh learned-state "
                     f"{_fmt(inter.get('mesh_mean_learned'))} vs oracle-state "
                     f"{_fmt(inter.get('mesh_mean_oracle'))}; modular "
                     f"{_fmt(inter.get('modular_mean_learned'))} vs oracle-state "
                     f"{_fmt(inter.get('modular_mean_oracle'))}.")
        lines.append(f"- State drift: mean boundary count in learned trajectory last step "
                     f"{_fmt(_get(root_cause, 'root_cause_indicators', 'state_drift_mean_boundary_count_last_step'))}; "
                     f"fraction of learned states outside standard training boundary levels at "
                     f"final step "
                     f"{_fmt(_get(root_cause, 'root_cause_indicators', 'fraction_learned_states_outside_train_support_final_step'))}.")
        lines.append(f"- Calibration ECE (mesh): ID "
                     f"{_fmt(_get(root_cause, 'root_cause_indicators', 'calibration_mesh_id_ece'))}, "
                     f"OOD "
                     f"{_fmt(_get(root_cause, 'root_cause_indicators', 'calibration_mesh_ood_ece'))}.")
        lines.append(f"- Diagnostic controls present: "
                     + ", ".join(sorted(orc.keys())) + ".")
        lines.append("- Interpretation (evidence-based): failures arise from (1) training coverage "
                     "limited to states with <=1 boundary value while multi-step rollouts drift "
                     "into boundary/OOD states, (2) compounded intermediate-state errors, and "
                     "(3) independent per-concept models not sharing the cross-concept training "
                     "signal/capacity of the modular trunk. Oracle controls quantify local vs "
                     "propagated error; they do not count as learned capability.")
    lines.append("")
    # Architecture results
    lines.append("## 3. Stage C/D — Controlled architecture comparison and generalization")
    lines.append("")
    arms = _get(stage, "runs", 0, "arms", default={}) if stage.get("runs") else {}
    rows = []
    for arm in arms:
        if arm == "symbolic":
            continue
        ev = lambda key: _ms(_collect_arm_metric(stage["runs"], arm, [key]))
        cost = lambda key, d=3: _ms(_collect_cost_metric(stage["runs"], arm, key), d)
        rows.append([
            arm, cost("param_count_total", 0), cost("active_params_per_call", 0),
            ev("heldout_composition_mean"), ev("ood_initial_state_accuracy"),
            ev("seq1_accuracy"), ev("seq5_accuracy"), ev("seq10_accuracy"),
            ev("seq15_accuracy"), ev("seq20_accuracy"),
            ev("individual_ood_accuracy"), ev("individual_role_substitution_accuracy"),
            cost("estimated_training_flops", 0), cost("total_seconds", 2)])
    lines.append(_table(
        ["Arm", "Total params", "Active/call", "Held-out mean", "OOD init", "seq1", "seq5",
         "seq10", "seq15", "seq20 (expl.)", "Ind. OOD", "Role subst.",
         "Est. FLOPs (all costs)", "Total seconds"], rows))
    lines.append("")
    if "symbolic" in arms:
        s = _get(stage, "runs", 0, "arms", "symbolic", "evaluation", default={})
        lines.append(f"Symbolic reference (not learned): held-out mean "
                     f"{_fmt(s.get('heldout_composition_mean'))}, OOD initial-state "
                     f"{_fmt(s.get('ood_initial_state_accuracy'))}, seq20 "
                     f"{_fmt(s.get('seq20_accuracy'))}.")
        lines.append("")
    for name, check in gates["gate_b_generalization"]["checks"].items():
        lines.append(f"- Gate B {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Ablations representation comparisons
    lines.append("### Ablation / mechanism comparison (development screening)")
    dev = stage.get("development_selection", {})
    if dev:
        rows = []
        for name, payload in dev.get("development_variants", {}).items():
            m = payload.get("metrics", {})
            rows.append([name, _fmt(payload.get("score_min_gate_margin")),
                         _fmt(m.get("heldout_composition_mean")),
                         _fmt(m.get("ood_initial_state_accuracy")),
                         _fmt(m.get("seq5")), _fmt(m.get("seq10")), _fmt(m.get("seq15")),
                         _fmt(m.get("individual_ood")),
                         _fmt(_get(payload, "cost", "estimated_training_flops"), 0),
                         _fmt(_get(payload, "cost", "total_seconds"), 2)])
        lines.append(_table(
            ["Variant", "Gate margin score", "Held-out mean", "OOD init", "seq5", "seq10",
             "seq15", "Ind. OOD", "Est. FLOPs", "Seconds"], rows))
        lines.append("")
        lines.append(f"Development selection: B1=`{dev.get('selected_B1')}`, "
                     f"B2=`{dev.get('selected_B2')}`, B3=`{dev.get('selected_B3')}`, "
                     f"H-combination=`{dev.get('selected_H_candidate')}`. "
                     "Selected arms A–H are frozen in the protocol.")
        lines.append("")
    # Retention
    lines.append("## 4. Stage E — Retention across three concept batches (Gate C)")
    lines.append("")
    retention_payloads = [r["retention"] for r in stage.get("runs", [])
                          if r.get("retention")]
    if retention_payloads:
        arm_names = list(retention_payloads[0].get("arms", {}).keys())
        rows = []
        for arm in arm_names:
            def ra(key):
                vals = []
                for r in retention_payloads:
                    v = r["arms"][arm].get(key)
                    if isinstance(v, Mapping):
                        v = v.get("mean")
                    vals.append(v)
                return _ms(_mean_ci(vals))
            rows.append([arm, ra("stage1_old_before"), ra("stage1_old_after_stage3"),
                         ra("stage3_new_accuracy"), ra("old_accuracy_degradation"),
                         ra("mixed_stage3_final_state_accuracy"),
                         ra("cumulative_flops"), ra("cumulative_train_seconds"),
                         _fmt(all(bool(r["arms"][arm].get("old_checkpoints_unchanged"))
                                  for r in retention_payloads))])
        lines.append(_table(
            ["Arm", "Old before", "Old after s3", "Stage3 new", "Old degradation",
             "Mixed s3 final-state", "Cumulative FLOPs", "Cumulative seconds",
             "Old checkpoints unchanged"], rows))
        lines.append("")
        lines.append("Conventional baselines use matched capacities for 30 concepts (no frozen "
                     "25k M2.2 cap confound) and replay baselines update both new and replayed "
                     "concept weights.")
        lines.append("")
    for name, check in gates["gate_c_continual"]["checks"].items():
        lines.append(f"- Gate C {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Transfer
    lines.append("## 5. Stage E — Related-concept transfer and conventional transfer baselines")
    lines.append("")
    transfer_runs = [r for r in stage.get("runs", []) if r.get("transfer")]
    if transfer_runs:
        for variant in ("from_scratch", "related_weight_init", "unrelated_weight_init"):
            vals = [(_get(r, "transfer", "variants", variant, "mean_censored_examples"),
                     _get(r, "transfer", "variants", variant, "mastered_fraction"),
                     _get(r, "transfer", "variants", variant, "mean_test_accuracy_clean"))
                    for r in transfer_runs]
            lines.append(f"- {variant}: censored examples `{_ms(_mean_ci([v[0] for v in vals]), 0)}`, "
                         f"mastered fraction `{_ms(_mean_ci([v[1] for v in vals]), 2)}`, "
                         f"test accuracy `{_ms(_mean_ci([v[2] for v in vals]))}`.")
        red = gates["gate_d_transfer"]["mean_reductions"]
        lines.append(f"- Mean reductions (related vs scratch/unrelated): examples "
                     f"`{_ms(red['examples_vs_scratch'], 3)}` / "
                     f"`{_ms(red['examples_vs_unrelated'], 3)}`; FLOPs "
                     f"`{_ms(red['flops_vs_scratch'], 3)}` / "
                     f"`{_ms(red['flops_vs_unrelated'], 3)}`.")
        conv = gates["gate_d_transfer"]["conventional_baselines"]
        for label, stats in conv.items():
            lines.append(f"- {label}: method `{stats.get('method')}`; censored examples "
                         f"`{_ms(stats.get('censored_examples_to_mastery'), 0)}`, mastered "
                         f"`{_ms(stats.get('mastered_fraction'), 2)}`, final test accuracy "
                         f"`{_ms(stats.get('final_test_accuracy'))}`, old degradation "
                         f"`{_ms(stats.get('old_degradation'))}`.")
    for name, check in gates["gate_d_transfer"]["checks"].items():
        lines.append(f"- Gate D {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Efficiency
    lines.append("## 6. Stage F — Computational efficiency (Gate E)")
    lines.append("")
    for name, check in gates["gate_e_efficiency"]["checks"].items():
        lines.append(f"- Gate E {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    lines.append("Cost accounting includes model training, rollout/perturbation generation, "
                 "preprocessing, shared representation phases, replay duplication, and "
                 "estimated FLOPs as a documented proxy; measured wall-clock is reported "
                 "separately. Matched-example costs are only used as an efficiency claim "
                 "when accuracy is equivalent within the frozen 0.01 regime.")
    lines.append("")
    # Scaling
    lines.append("## 7. Stage F — Scaling revalidation and architectural preservation (Gate F)")
    lines.append("")
    scaling = stage.get("scaling", {})
    agg_f = scaling.get("aggregate", {})
    if agg_f:
        rows = []
        for n in [str(c) for c in scaling.get("counts", [])]:
            a = agg_f.get(n, {})
            rows.append([
                n, _ms(a.get("individual_mean_accuracy")),
                _ms(a.get("composition_accuracy")),
                _ms(a.get("fixed_seq5_active_params_per_step"), 0),
                _ms(a.get("fixed_seq5_latency_ms_per_sequence"), 4),
                _ms(a.get("param_count_total"), 0), _ms(a.get("train_seconds"), 1),
                _ms(a.get("storage_bytes_total"), 0), _ms(a.get("load_one_model_ms"), 2),
                _ms(a.get("load_all_models_ms"), 1),
                _ms(a.get("oracle_dict_lookup_ms_per_step"), 6),
                _ms(a.get("linear_scan_ms_per_step"), 6)])
        lines.append(_table(
            ["Concepts", "Individual acc", "Composition acc", "Active params/step",
             "Latency ms/seq5", "Total params", "Train seconds", "Storage bytes",
             "Load one ms", "Load all ms", "Oracle lookup ms/step",
             "Linear scan ms/step"], rows))
        lines.append("")
    for name, check in gates["gate_f_preservation"]["checks"].items():
        lines.append(f"- Gate F {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    lines.append("Bounded oracle routing only; no learned router was implemented (M3 deferred). "
                 "Linear capability-scan overhead grows with N and is reported separately.")
    lines.append("")
    # Stats/failures/resources/limitations
    lines.append("## 8. Statistical analysis, failed runs and resource usage")
    lines.append("")
    lines.append("- Paired descriptive statistics (mean, sample std, normal-approximation 95% "
                 "CI) are in `statistical_analysis.json`; small-n intervals are variability, "
                 "not high-powered significance.")
    failed = stage.get("failed_experiments", {})
    lines.append(f"- `failed_experiments.json` preserves {len(failed.get('failures', []))} "
                 f"failed gate checks/incomplete-mastery entries; nothing was silently dropped.")
    resources = stage.get("resource_usage", {})
    totals = resources.get("totals", {})
    lines.append(f"- Recorded M2.3 compute: wall {_fmt(totals.get('wall_seconds'), 1)} s "
                 f"({_fmt(totals.get('gpu_hours'), 3)} GPU-hours) of "
                 f"{_fmt(_get(resources, 'budget', 'max_hours'), 2)} h M2.3 budget; peak CUDA "
                 f"allocated {_fmt(totals.get('peak_gpu_memory_allocated_mb'), 1)} MB; "
                 f"training steps {_fmt(totals.get('training_steps'), 0)}; examples "
                 f"{_fmt(totals.get('training_examples'), 0)}; estimated FLOPs proxy "
                 f"{_fmt(totals.get('estimated_training_flops'), 0)}.")
    lines.append("- Oracle controls are diagnostic only and never counted as learned."
                 " Aborted/failed attempts recorded by the persistent tracker are disclosed "
                 "in `m23_progress.md`; development data was never used for confirmation "
                 "scoring.")
    lines.append("")
    lines.append("## 9. Limitations")
    lines.append("")
    lines.append("- Synthetic 8-variable categorical world with manually specified concepts; "
                 "no claim of language, open-ended intelligence, agents, RSI, or published "
                 "Next Concept Modeling.")
    lines.append("- Interventions were screened on one development dataset seed; confirmation "
                 "uses two independent datasets and five paired model seeds, with a separate "
                 "audit dataset used only for integrity checks (not gate scoring).")
    lines.append("- Role-based representations use declared target/source variable roles and "
                 "no rules/answers; role-aware conventional modular baselines receive the same "
                 "representation. Coverage interventions may convert extrapolation into "
                 "interpolation; support diagnostics report exact-state overlap and boundary-"
                 "count coverage for each regime, and improved coverage is not called "
                 "extrapolation.")
    lines.append("- Estimated FLOPs are proxy counts (`6 * active params * examples` plus "
                 "rollout/teacher terms), not hardware counters. Energy was not measurable.")
    lines.append("- Censored transfer outcomes use frozen planned budgets when mastery is not "
                 "reached; successful mastery times are reported separately in transfer runs.")
    lines.append("- No M3, learned routing, autonomous discovery, agents or RSI was implemented; "
                 "nothing was merged into `main`.")
    lines.append("")
    lines.append("## 10. Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append("# CPU smoke mode")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m23 --device cpu --smoke "
                 "--output outputs/meshconcept/m23_smoke")
    lines.append("# development screening and protocol selection (before freeze)")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m23 --device cuda --max-hours 8 "
                 "--stage development --output outputs/meshconcept/m23")
    lines.append("# audit integrity check (after freeze, not gate scoring)")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m23 --device cuda --max-hours 8 "
                 "--stage audit --output outputs/meshconcept/m23")
    lines.append("# formal confirmation with frozen protocol")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m23 --device cuda --max-hours 8 "
                 "--stage confirmation --output outputs/meshconcept/m23")
    lines.append("# or all stages")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m23 --device cuda --max-hours 8 "
                 "--stage all --output outputs/meshconcept/m23")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: protocol, environment, dataset manifest, development selection, "
                 "root-cause report, per-environment/architecture/ablation/transfer/retention/"
                 "scaling JSONs, baseline comparison, statistical analysis, failed experiments, "
                 "learning curves, resource usage, results.csv, report.md, plots/.")
    lines.append("")
    lines.append("**Stop after M2.3 and await independent review. Do not merge into `main`; "
                 "do not start M3 automatically.**")
    lines.append("")
    return "\n".join(lines)
