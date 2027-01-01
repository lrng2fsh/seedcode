"""M4 gate evaluation, statistics, CSV and markdown report rendering."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4 import benchmarks as BENCH
from seedcode.meshconcept.m4 import experiments as EXP


def _ci(values: Sequence[Any]) -> dict[str, Any]:
    clean = []
    for v in values:
        if isinstance(v, bool):
            clean.append(1.0 if v else 0.0)
        elif isinstance(v, (int, float)) and math.isfinite(float(v)):
            clean.append(float(v))
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None], "values": []}
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    half = float(1.96 * std / math.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean, "std": std,
            "ci95": [mean - half, mean + half], "ci95_halfwidth": half,
            "values": clean}


def _mean(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        value = entry.get("mean")
        return float(value) if isinstance(value, (int, float)) and not isinstance(
            value, bool) else None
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
        if abs(value) >= 1000:
            return f"{value:,.1f}"
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _check(threshold: Any, observed: Any, satisfied: bool, **extra: Any) -> dict[str, Any]:
    return {"threshold": threshold, "observed": observed,
            "satisfied": bool(satisfied), **extra}


def _cat_num_identifiable(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    profiles = set(BENCH.CATEGORICAL_IDENTIFIABLE_PROFILES) | set(
        BENCH.NUMERICAL_IDENTIFIABLE_PROFILES)
    return [r for r in records
            if r.get("profile") in profiles and r.get("environment") in (
                "categorical", "numerical")]


def evaluate_m4_gates(protocol: Mapping[str, Any], combined: Mapping[str, Any]
                      ) -> dict[str, Any]:
    thr = protocol["thresholds"]
    stage_a = combined.get("stage_a", {}) or {}
    stage_b = combined.get("stage_b", {}) or {}
    stage_c = combined.get("stage_c", {}) or {}
    stage_d = combined.get("stage_d", {}) or {}
    stage_e = combined.get("stage_e", {}) or {}
    stage_f = combined.get("stage_f", {}) or {}
    stage_g = combined.get("stage_g", {}) or {}
    stage_h = combined.get("stage_h", {}) or {}
    baseline = combined.get("baseline_comparison", {}) or {}

    # ---------------------------------------------------------------- Gate A
    cfg_a = thr["gate_a_reference_isolation"]
    m3 = stage_a.get("m3_reference", {}) or {}
    repro = float(m3.get("reproduction_accuracy", 0.0) or 0.0)
    isolation = stage_a.get("isolation_audit", {}) or {}
    checks_a = {
        "m3_reproduction_accuracy": _check(
            cfg_a["m3_reproduction_accuracy_min"], repro,
            repro >= float(cfg_a["m3_reproduction_accuracy_min"])),
        "m3_frozen_protocol_preserved": _check(
            True, bool(stage_a.get("m3_historical_protocol_preserved")),
            bool(stage_a.get("m3_historical_protocol_preserved"))),
        "checkpoint_integrity": _check(
            True, bool(m3.get("checkpoint_integrity_unchanged")),
            bool(m3.get("checkpoint_integrity_unchanged"))),
        "isolation_and_leakage_audit": _check(
            True, bool(isolation.get("all_checks_passed")),
            bool(isolation.get("all_checks_passed")) and bool(
                stage_a.get("isolation_and_leakage_pass"))),
    }
    gate_a = {"checks": checks_a,
              "satisfied": all(c["satisfied"] for c in checks_a.values()),
              "m3_reproduction_accuracy": repro,
              "m3_individual_test_id_accuracy": m3.get("individual_test_id_accuracy"),
              "m3_seq5": m3.get("seq5_final_state_accuracy"),
              "m3_seq10": m3.get("seq10_final_state_accuracy"),
              "isolation_checks": isolation.get("checks", {}),
              "inconclusive_allowed": True}

    # ---------------------------------------------------------------- Gate B
    cfg_b = thr["gate_b_unexplained_diagnosis"]
    b_cases = list(stage_b.get("cases", []) or [])
    b_metrics = BENCH.compute_diagnosis_metrics(b_cases)
    precision = float(b_metrics["genuine_precision"])
    recall = float(b_metrics["genuine_recall"])
    fdr = b_metrics.get("false_discovery_rate_on_solvable_known")
    search_acc = b_metrics.get("search_exhaustion_vs_missing_knowledge_accuracy")
    checks_b = {
        "genuine_precision": _check(cfg_b["genuine_precision_min"], precision,
                                    precision >= float(cfg_b["genuine_precision_min"])),
        "genuine_recall": _check(cfg_b["genuine_recall_min"], recall,
                                 recall >= float(cfg_b["genuine_recall_min"])),
        "false_discovery_rate_on_solvable_known": _check(
            cfg_b["false_discovery_rate_solvable_known_max"], fdr,
            fdr is not None and float(fdr) <= float(
                cfg_b["false_discovery_rate_solvable_known_max"])),
        "distinguish_search_exhaustion_vs_missing_knowledge": _check(
            "reported separately and correctly classified", search_acc,
            search_acc is not None and float(search_acc) >= 0.80),
    }
    gate_b = {"checks": checks_b,
              "satisfied": all(c["satisfied"] for c in checks_b.values()),
              "metrics": b_metrics,
              "labels_breakdown": b_metrics.get("labels_breakdown", {}),
              "n_cases": len(b_cases)}

    # ---------------------------------------------------------------- Gate C
    cfg_c = thr["gate_c_relationship_discovery"]
    c_records = list(stage_c.get("records", []) or [])
    cat_records = [r for r in c_records if r.get("environment") == "categorical"]
    num_records = [r for r in c_records if r.get("environment") == "numerical"]
    phys_records = [r for r in c_records if r.get("environment") == "physics"]
    cat_success = float(np.mean([float(r["score"]["discovery_success"])
                                 for r in cat_records])) if cat_records else 0.0
    num_success = float(np.mean([float(r["score"]["discovery_success"])
                                 for r in num_records])) if num_records else 0.0
    phys_success = float(np.mean([float(r["score"]["discovery_success"])
                                  for r in phys_records])) if phys_records else 0.0
    validated_records = [r for r in c_records if r["score"].get("status") == "VALIDATED"]
    unseen_ok = bool(validated_records) and all(
        bool(r["score"].get("validation_passed")) and
        all(bool(vr.get("independent_environment_instance", False))
            for vr in (r.get("result_compact", {}).get("validation_reports", []) or []))
        for r in validated_records)
    no_hidden_ok = bool(isolation.get("all_checks_passed")) and all(
        bool((r.get("result_compact", {}).get("run_metadata", {}) or {}).get(
            "agent_hidden_imports") is False) for r in c_records)
    physics_metrics = [r["score"].get("physics_metrics") for r in phys_records
                       if r["score"].get("physics_metrics")]
    checks_c = {
        "categorical_discovery_success": _check(
            cfg_c["categorical_discovery_success_min"], cat_success,
            cat_success >= float(cfg_c["categorical_discovery_success_min"])),
        "numerical_discovery_success": _check(
            cfg_c["numerical_discovery_success_min"], num_success,
            num_success >= float(cfg_c["numerical_discovery_success_min"])),
        "unseen_interventions_and_independent_environment_validation": _check(
            True, unseen_ok, unseen_ok),
        "physics_reported_separately": _check(
            "reported separately, not merged into numerical gate", len(phys_records),
            len(phys_records) > 0),
        "no_hidden_equation_or_label_access": _check(True, no_hidden_ok, no_hidden_ok),
    }
    gate_c = {"checks": checks_c,
              "satisfied": all(c["satisfied"] for c in checks_c.values()),
              "categorical_success_rate": cat_success, "categorical_n": len(cat_records),
              "numerical_success_rate": num_success, "numerical_n": len(num_records),
              "physics_success_rate": phys_success, "physics_n": len(phys_records),
              "physics_metrics": physics_metrics,
              "categorical_by_profile": _profile_success(cat_records),
              "numerical_by_profile": _profile_success(num_records),
              "physics_reported_separately": True}

    # ---------------------------------------------------------------- Gate D
    cfg_d = thr["gate_d_experiment_efficiency"]
    selection = stage_c.get("selection_policy_comparison", {}) or {}
    policies = selection.get("policies", {}) or {}
    reduction = selection.get("adaptive_vs_random_experiment_reduction")
    adaptive_success = _mean((policies.get("adaptive", {}) or {}).get("success_rate"))
    random_success = _mean((policies.get("random", {}) or {}).get("success_rate"))
    strong = [p for p in ("expected_information_gain", "max_disagreement", "uncertainty",
                          "counterfactual", "coverage", "novelty") if p in policies]
    strong_best_exp = min(
        [_mean((policies.get(p, {}) or {}).get("experiments")) for p in strong
         if _mean((policies.get(p, {}) or {}).get("experiments")) is not None],
        default=None)
    adaptive_exp = _mean((policies.get("adaptive", {}) or {}).get("experiments"))
    contrast = list(stage_c.get("discovery_policy_contrast", []) or [])
    contrast_success = [c for c in contrast if c.get("both_success")]
    contrast_red = float(np.mean([float(c["experiment_reduction"])
                                  for c in contrast_success])) if contrast_success else None
    contrast_adaptive_rate = float(np.mean(
        [float(c["adaptive_score"]["discovery_success"]) for c in contrast])) \
        if contrast else None
    contrast_random_rate = float(np.mean(
        [float(c["random_score"]["discovery_success"]) for c in contrast])) \
        if contrast else None
    # Prefer the full-discovery adaptive-vs-random contrast for the Gate D efficiency
    # metric; the controlled selection-policy comparison supplies the strong-baseline
    # comparison and total-compute accounting.
    reduction_metric = contrast_red if contrast_red is not None else reduction
    gate_adaptive_rate = contrast_adaptive_rate if contrast else adaptive_success
    gate_random_rate = contrast_random_rate if contrast else random_success
    equivalent_accuracy = bool(
        gate_adaptive_rate is not None and gate_random_rate is not None and
        gate_adaptive_rate >= gate_random_rate - 0.05 and
        gate_adaptive_rate >= 0.80)
    compare_strong = bool(strong) and all(
        all(key in (policies.get(p, {}) or {}) for key in
            ("experiments", "success_rate", "predictions_evaluated", "wall_seconds"))
        for p in strong)
    not_random_only = bool(
        adaptive_success is not None and adaptive_exp is not None and
        strong_best_exp is not None and adaptive_success >= 0.80 and
        adaptive_exp <= strong_best_exp * 1.25 + 0.5)
    checks_d = {
        "adaptive_experiment_reduction_vs_random": _check(
            cfg_d["adaptive_experiment_reduction_vs_random_min"], reduction_metric,
            reduction_metric is not None and float(reduction_metric) >= float(
                cfg_d["adaptive_experiment_reduction_vs_random_min"]),
            selection_policy_comparison_reduction=reduction,
            full_discovery_contrast_reduction=contrast_red),
        "equivalent_discovery_accuracy": _check(
            "adaptive_success >= random_success - 0.05 and adaptive_success >= 0.80",
            {"adaptive": gate_adaptive_rate, "random": gate_random_rate,
             "selection_comparison_adaptive": adaptive_success,
             "selection_comparison_random": random_success},
            equivalent_accuracy),
        "compare_strong_active_learning_and_information_gain_baselines": _check(
            True, strong, compare_strong),
        "include_total_compute": _check(
            True, all("predictions_evaluated" in (policies.get(p, {}) or {})
                      for p in strong), compare_strong),
        "architectural_advantage_not_from_random_only": _check(
            "adaptive competitive with strongest deterministic active baseline",
            {"adaptive_experiments": adaptive_exp,
             "strongest_active_baseline_experiments": strong_best_exp,
             "adaptive_success": adaptive_success},
            not_random_only),
    }
    gate_d = {"checks": checks_d,
              "satisfied": all(c["satisfied"] for c in checks_d.values()),
              "adaptive_vs_random_experiment_reduction": reduction_metric,
              "selection_policy_comparison_adaptive_vs_random_reduction": reduction,
              "adaptive_success": gate_adaptive_rate,
              "random_success": gate_random_rate,
              "selection_comparison_adaptive_success": adaptive_success,
              "selection_comparison_random_success": random_success,
              "policies": policies,
              "efficiency_curves": selection.get("efficiency_curves", {}),
              "full_discovery_policy_contrast": {
                  "n": len(contrast),
                  "adaptive_success_rate": contrast_adaptive_rate,
                  "random_success_rate": contrast_random_rate,
                  "mean_experiment_reduction_on_both_success": contrast_red,
                  "records": contrast,
              },
              "include_total_compute": True,
              "n_tasks": selection.get("n_tasks"),
              "budget": selection.get("budget")}

    # ---------------------------------------------------------------- Gate E
    cfg_e = thr["gate_e_dependency_roles"]
    perm_records = list(stage_d.get("permutation_records", []) or [])
    perm_success = float(np.mean([float(r["score"]["discovery_success"])
                                  for r in perm_records])) if perm_records else 0.0
    ident_records = _cat_num_identifiable(c_records) + [
        r for r in perm_records if r.get("environment") in ("categorical", "numerical")]
    f1_values = [r["score"].get("relevant_variable_f1") for r in ident_records
                 if r["score"].get("relevant_variable_f1") is not None]
    f1_mean = float(np.mean(f1_values)) if f1_values else 0.0
    unidentifiable_cases = []
    for src, key in (("stage_b", "cases"), ("stage_f", "abstention_cases"),
                     ("stage_h", "episodes")):
        for case in (combined.get(src, {}) or {}).get(key, []) or []:
            if case.get("profile") == "unidentifiable":
                unidentifiable_cases.append(case)
    unidentifiable_rate = float(np.mean(
        [float(c["score"]["abstention_correct"]) for c in unidentifiable_cases])) \
        if unidentifiable_cases else 0.0
    dep_summary = stage_c.get("dependency_summary", {}) or {}
    if not dep_summary:
        dep_summary = EXP._dependency_summary_from_records({"records": c_records})
    checks_e = {
        "relevant_variable_f1": _check(
            cfg_e["relevant_variable_f1_min"], f1_mean,
            f1_mean >= float(cfg_e["relevant_variable_f1_min"])),
        "variable_permutation_predictive_success": _check(
            cfg_e["variable_permutation_predictive_success_min"], perm_success,
            perm_success >= float(cfg_e["variable_permutation_predictive_success_min"])),
        "no_manual_task_specific_roles": _check(
            True, bool(dep_summary.get("manual_task_specific_roles_supplied") is False and
                       combined.get("no_manual_task_specific_roles", True)),
            bool(dep_summary.get("manual_task_specific_roles_supplied") is False)),
        "correct_unidentifiable_handling": _check(
            ">= 0.80 abstention accuracy on unidentifiable episodes",
            unidentifiable_rate,
            bool(unidentifiable_cases) and unidentifiable_rate >= 0.80),
    }
    gate_e = {"checks": checks_e,
              "satisfied": all(c["satisfied"] for c in checks_e.values()),
              "relevant_variable_f1": _ci(f1_values),
              "permutation_predictive_success": perm_success,
              "permutation_n": len(perm_records),
              "unidentifiable_abstention_rate": unidentifiable_rate,
              "unidentifiable_n": len(unidentifiable_cases),
              "dependency_summary": dep_summary}

    # ---------------------------------------------------------------- Gate F
    cfg_f = thr["gate_f_validation_and_memory"]
    fv_cases = []
    for stage_name, keys in (("stage_b", ("cases",)),
                             ("stage_f", ("abstention_cases",)),
                             ("stage_h", ("episodes",)),
                             ("stage_d", ("permutation_records",))):
        stage_data = combined.get(stage_name, {}) or {}
        for key in keys:
            for case in stage_data.get(key, []) or []:
                score = case.get("score", {})
                if score:
                    fv_cases.append(score)
    fv_unique: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for score in fv_cases:
        key = (score.get("environment"), score.get("seed"), score.get("profile"))
        fv_unique[key] = score
    false_validations = [s for s in fv_unique.values() if s.get("false_validation")]
    false_validation_rate = float(len(false_validations) / max(1, len(fv_unique)))
    memory_life = stage_f.get("memory_lifecycle", {}) or {}
    resume = stage_f.get("resume", {}) or {}
    wrong_rej = stage_f.get("wrong_rejection", {}) or {}
    preserve = bool(memory_life.get("checks", {}).get("rejected_retained") and
                    memory_life.get("checks", {}).get("stale_overridden_by_new_evidence")
                    and resume.get("all_checks_passed"))
    abstention_rate = float(np.mean(
        [float(c["score"]["abstention_correct"])
         for c in (stage_f.get("abstention_cases", []) or [])])) \
        if stage_f.get("abstention_cases") else 0.0
    checks_f = {
        "false_validation_rate": _check(
            cfg_f["false_validation_rate_max"], false_validation_rate,
            false_validation_rate <= float(cfg_f["false_validation_rate_max"])),
        "preserve_rejected_and_contradictions": _check(
            True, preserve, preserve),
        "abstain_when_insufficient": _check(
            "high abstention correctness on outside/unidentifiable/changing",
            abstention_rate, abstention_rate >= 0.75),
        "independent_verification_rejects_wrong_predictions": _check(
            True, bool(wrong_rej.get("all_checks_passed")),
            bool(wrong_rej.get("all_checks_passed"))),
    }
    gate_f = {"checks": checks_f,
              "satisfied": all(c["satisfied"] for c in checks_f.values()),
              "false_validation_cases": len(false_validations),
              "validation_case_universe": len(fv_unique),
              "false_validation_rate": false_validation_rate,
              "memory_lifecycle": memory_life,
              "resume_benchmark": resume,
              "wrong_rejection": wrong_rej,
              "abstention_correct_rate": abstention_rate}

    # ---------------------------------------------------------------- Gate G
    cfg_g = thr["gate_g_knowledge_reuse"]
    pairs = list(stage_g.get("pair_records", []) or [])
    if pairs:
        scratch_vals = [float(p["variants"]["scratch"]["experiments_total"])
                        for p in pairs]
        related_vals = [float(p["variants"]["related_concept_init"]["experiments_total"])
                        for p in pairs]
        related_mem_vals = [float(p["variants"]["related_plus_memory"][
            "experiments_total"]) for p in pairs]
        unrelated_vals = [float(p["variants"]["unrelated_concept_init"][
            "experiments_total"]) for p in pairs]
        existing_vals = [float(p["variants"]["existing_concept_composition"][
            "experiments_total"]) for p in pairs]
        scratch_mean = float(np.mean(scratch_vals))
        related_mean = float(np.mean(related_vals))
        related_mem_mean = float(np.mean(related_mem_vals))
        related_reduction = float(1.0 - related_mean / max(1.0, scratch_mean))
        related_mem_reduction = float(1.0 - related_mem_mean / max(1.0, scratch_mean))
        unrelated_reduction = float(1.0 - float(np.mean(unrelated_vals)) /
                                    max(1.0, scratch_mean))
        existing_reduction = float(1.0 - float(np.mean(existing_vals)) /
                                   max(1.0, scratch_mean))
        prev_red = [p["variants"]["previous_experimental_memory"][
            "reduction_vs_same_relation_scratch"] for p in pairs]
        negative_counts = {arm: int(sum(bool(p["negative_transfer"].get(arm))
                                        for p in pairs))
                           for arm in ("existing_concept_composition",
                                       "related_concept_init",
                                       "unrelated_concept_init",
                                       "related_plus_memory",
                                       "previous_experimental_memory")}
        success_rates = {}
        for arm in ("scratch", "existing_concept_composition",
                    "related_concept_init", "unrelated_concept_init",
                    "related_plus_memory", "previous_experimental_memory"):
            success_rates[arm] = float(np.mean(
                [float(p["variants"][arm]["discovery_success"]) for p in pairs]))
        controls_compared = True
        negative_reported = True
    else:
        scratch_mean = related_mean = related_mem_mean = None
        related_reduction = related_mem_reduction = unrelated_reduction = None
        existing_reduction = None
        prev_red = []
        negative_counts = {}
        success_rates = {}
        controls_compared = False
        negative_reported = False
    cp = stage_g.get("frozen_checkpoint_integrity", {}) or {}
    checks_g = {
        "related_experiment_or_cost_reduction_vs_scratch": _check(
            cfg_g["related_experiment_or_cost_reduction_vs_scratch_min"],
            related_reduction,
            related_reduction is not None and related_reduction >= float(
                cfg_g["related_experiment_or_cost_reduction_vs_scratch_min"])),
        "frozen_checkpoints_intact": _check(
            True, bool(cp.get("frozen_checkpoints_intact")),
            bool(cp.get("frozen_checkpoints_intact"))),
        "compare_unrelated_and_conventional_transfer_controls": _check(
            True, controls_compared, controls_compared),
        "report_negative_transfer": _check(True, negative_reported,
                                           negative_reported),
    }
    gate_g = {"checks": checks_g,
              "satisfied": all(c["satisfied"] for c in checks_g.values()),
              "n_pairs": len(pairs),
              "scratch_mean_experiments": scratch_mean,
              "related_mean_experiments": related_mean,
              "related_plus_memory_mean_experiments": related_mem_mean,
              "related_reduction_vs_scratch": related_reduction,
              "related_plus_memory_reduction_vs_scratch": related_mem_reduction,
              "unrelated_reduction_vs_scratch": unrelated_reduction,
              "existing_composition_reduction_vs_scratch": existing_reduction,
              "previous_experimental_memory_mean_reduction_vs_same_relation_scratch":
                  float(np.mean(prev_red)) if prev_red else None,
              "negative_transfer_counts": negative_counts,
              "success_rates": success_rates,
              "frozen_checkpoint_integrity": cp,
              "target_discovery_cost_comparison": True}

    # ---------------------------------------------------------------- Gate H
    cfg_h = thr["gate_h_open_ended"]
    h_episodes = list(stage_h.get("episodes", []) or [])
    identifiable_profiles = set(BENCH.CATEGORICAL_IDENTIFIABLE_PROFILES) | set(
        BENCH.NUMERICAL_IDENTIFIABLE_PROFILES)
    h_ident = [e for e in h_episodes if e.get("profile") in identifiable_profiles]
    h_no_rel = [e for e in h_episodes if e.get("profile") == "no_relation"]
    h_abstain = [e for e in h_episodes
                 if e.get("profile") not in identifiable_profiles and
                 e.get("profile") != "no_relation"]
    ident_success = float(np.mean([float(e["score"]["discovery_success"])
                                   for e in h_ident])) if h_ident else 0.0
    no_rel_success = float(np.mean([float(e["score"]["no_relation_correct"])
                                    for e in h_no_rel])) if h_no_rel else 0.0
    abstain_success = float(np.mean([float(e["score"]["discovery_success"])
                                     for e in h_abstain])) if h_abstain else 0.0
    max_budget = {env: int(protocol["environment_config"][env]["max_experiments"])
                  for env in ("categorical", "numerical", "physics")}
    within_budget = all(
        e["score"]["total_experiments"] <= max_budget.get(e.get("environment"), 10**9)
        for e in h_episodes) if h_episodes else False
    no_identity = bool(all(
        (e.get("result_compact", {}).get("run_metadata", {}) or {}).get(
            "manual_task_specific_roles_supplied") is False for e in h_episodes)
        and len(h_episodes) > 0)
    checks_h = {
        "identifiable_open_ended_episode_success": _check(
            cfg_h["identifiable_episode_success_min"], ident_success,
            ident_success >= float(cfg_h["identifiable_episode_success_min"])),
        "no_missing_relationship_episodes_correct": _check(
            ">= 0.80 correctness", no_rel_success,
            bool(h_no_rel) and no_rel_success >= 0.80),
        "no_supplied_identity_or_experiment_sequence": _check(
            True, no_identity, no_identity),
        "stay_within_budget": _check(True, within_budget, within_budget),
    }
    gate_h = {"checks": checks_h,
              "satisfied": all(c["satisfied"] for c in checks_h.values()),
              "n_episodes": len(h_episodes),
              "identifiable_n": len(h_ident),
              "identifiable_success_rate": ident_success,
              "no_relation_n": len(h_no_rel),
              "no_relation_correct_rate": no_rel_success,
              "abstention_n": len(h_abstain),
              "abstention_success_rate": abstain_success,
              "all_episode_success_rate": float(np.mean(
                  [float(e["score"]["discovery_success"]) for e in h_episodes]))
              if h_episodes else None,
              "within_budget": within_budget,
              "max_total_experiments_used": max(
                  [e["score"]["total_experiments"] for e in h_episodes], default=0),
              "max_budget_by_env": max_budget}

    gates = {
        "gate_a_reference_isolation": gate_a,
        "gate_b_unexplained_diagnosis": gate_b,
        "gate_c_relationship_discovery": gate_c,
        "gate_d_experiment_efficiency": gate_d,
        "gate_e_dependency_roles": gate_e,
        "gate_f_validation_and_memory": gate_f,
        "gate_g_knowledge_reuse": gate_g,
        "gate_h_open_ended": gate_h,
    }
    gate_status = {name: bool(gate["satisfied"]) for name, gate in gates.items()}
    # Decision rule.
    isolation_failed = not bool(isolation.get("all_checks_passed"))
    missing_essential = not (stage_a and b_cases and c_records and h_episodes and pairs)
    if isolation_failed or missing_essential:
        decision = "BLOCKED"
        reasons = ["Environment isolation/leakage audit failed or essential confirmation "
                   "data are missing; credible evaluation is blocked."]
        if isolation_failed:
            reasons.append("isolation_and_leakage_audit=false")
        if missing_essential:
            reasons.append("essential confirmation stage outputs missing")
    elif all(gate_status.values()):
        decision = "PROCEED"
        reasons = ["All pre-registered Gates A-H are satisfied under the frozen M4 "
                   "protocol. Recommend separately reviewed next milestone; M4 does not "
                   "merge to main or start M5 automatically."]
    else:
        failed_gates = [k for k, v in gate_status.items() if not v]
        core_fail = (not gate_status["gate_c_relationship_discovery"] and
                     not gate_status["gate_g_knowledge_reuse"] and
                     not gate_status["gate_h_open_ended"])
        complete_stats = (baseline.get("aggregate", {}) or {}).get(
            "complete_mesh_investigator", {})
        random_stats = (baseline.get("aggregate", {}) or {}).get(
            "random_experimentation", {})
        no_advantage = bool(
            complete_stats and random_stats and
            (complete_stats.get("discovery_success_rate") or 0.0) <=
            (random_stats.get("discovery_success_rate") or 0.0) and
            not gate_status["gate_d_experiment_efficiency"])
        if core_fail:
            decision = "PIVOT"
            reasons = ["Core discovery, reuse and open-ended gates fail together; "
                       "evidence favors a substantially different architecture.",
                       "Failed gates: " + ", ".join(failed_gates)]
        elif no_advantage:
            decision = "STOP"
            reasons = ["No meaningful advantage survives fair comparison against strong "
                       "baselines.",
                       "Failed gates: " + ", ".join(failed_gates)]
        else:
            decision = "REVISE"
            reasons = ["Meaningful progress exists but essential pre-registered gates "
                       "remain insufficient; identify the smallest scientifically "
                       "justified follow-up under a new frozen protocol.",
                       "Failed gates: " + ", ".join(failed_gates)]
    return {
        "schema_version": "meshconcept-m4-confirmation-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "decision": decision,
        "reasons": reasons,
        "gates": gates,
        "gate_status": gate_status,
        "primary_policy": "adaptive",
        "seeds": protocol.get("seeds"),
        "confirmation_seed_bases": protocol.get("confirmation_seed_bases"),
        "formal_protocol_run": False,  # caller sets for non-smoke runs
        "baseline_summary": baseline.get("aggregate", {}),
        "missing_essential": missing_essential,
        "isolation_failed": isolation_failed,
    }


def _profile_success(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get("profile")), []).append(r)
    return {profile: {
        "n": len(items),
        "success_rate": float(np.mean([float(r["score"]["discovery_success"])
                                       for r in items])),
        "relevant_variable_f1": float(np.mean(
            [r["score"]["relevant_variable_f1"] for r in items
             if r["score"].get("relevant_variable_f1") is not None]))
        if any(r["score"].get("relevant_variable_f1") is not None for r in items)
        else None,
    } for profile, items in groups.items()}


def build_m4_statistics(combined: Mapping[str, Any],
                        gate_results: Mapping[str, Any]) -> dict[str, Any]:
    c_records = list((combined.get("stage_c", {}) or {}).get("records", []) or [])
    cat = [r["score"]["discovery_success"] for r in c_records
           if r.get("environment") == "categorical"]
    num = [r["score"]["discovery_success"] for r in c_records
           if r.get("environment") == "numerical"]
    phys = [r["score"]["discovery_success"] for r in c_records
            if r.get("environment") == "physics"]
    h_eps = list((combined.get("stage_h", {}) or {}).get("episodes", []) or [])
    b_cases = list((combined.get("stage_b", {}) or {}).get("cases", []) or [])
    g_pairs = list((combined.get("stage_g", {}) or {}).get("pair_records", []) or [])
    selection = ((combined.get("stage_c", {}) or {}).get(
        "selection_policy_comparison", {}) or {}).get("policies", {})
    return EXP.jsonable({
        "categorical_discovery_success": _ci(cat),
        "numerical_discovery_success": _ci(num),
        "physics_discovery_success": _ci(phys),
        "open_ended_episode_success": _ci(
            [e["score"]["discovery_success"] for e in h_eps]),
        "diagnosis_genuine_precision_recall": {
            "precision": gate_results["gates"]["gate_b_unexplained_diagnosis"][
                "metrics"]["genuine_precision"],
            "recall": gate_results["gates"]["gate_b_unexplained_diagnosis"][
                "metrics"]["genuine_recall"],
            "false_discovery_rate_on_known": gate_results["gates"][
                "gate_b_unexplained_diagnosis"]["metrics"][
                "false_discovery_rate_on_solvable_known"],
        },
        "reuse_experiment_reduction": {
            "related_concept_init": gate_results["gates"]["gate_g_knowledge_reuse"][
                "related_reduction_vs_scratch"],
            "related_plus_memory": gate_results["gates"]["gate_g_knowledge_reuse"][
                "related_plus_memory_reduction_vs_scratch"],
            "unrelated_control": gate_results["gates"]["gate_g_knowledge_reuse"][
                "unrelated_reduction_vs_scratch"],
        },
        "selection_policy_experiment_means": {
            p: _mean((stats or {}).get("experiments")) for p, stats in selection.items()},
        "selection_policy_success_rates": {
            p: _mean((stats or {}).get("success_rate")) for p, stats in selection.items()},
        "n_cases": {"diagnosis": len(b_cases), "discovery": len(c_records),
                    "open_ended": len(h_eps), "reuse_pairs": len(g_pairs)},
        "paired_model_seeds": gate_results.get("seeds"),
        "independent_confirmation_bases": gate_results.get("confirmation_seed_bases"),
        "note": "Mean/std/95% CI are descriptive; tasks span paired scenario seeds and "
                "two independent confirmation environment families.",
    })


def write_m4_results_csv(path: str | Path, combined: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for key, list_key in (("stage_b", "cases"), ("stage_c", "records"),
                          ("stage_d", "permutation_records"),
                          ("stage_f", "abstention_cases"),
                          ("stage_h", "episodes")):
        for case in (combined.get(key, {}) or {}).get(list_key, []) or []:
            score = case.get("score", {}) or {}
            rows.append({
                "stage": key, "case_id": case.get("case_id") or case.get("episode_id"),
                "environment": case.get("environment"),
                "profile": case.get("profile"), "seed": case.get("seed"),
                "status": score.get("status"),
                "discovery_success": score.get("discovery_success"),
                "abstention_correct": score.get("abstention_correct"),
                "false_validation": score.get("false_validation"),
                "relevant_variable_f1": score.get("relevant_variable_f1"),
                "experiments_used": score.get("experiments_used"),
                "validation_experiments": score.get("validation_experiments"),
                "total_experiments": score.get("total_experiments"),
                "wall_seconds": score.get("wall_seconds"),
            })
    fields = ["stage", "case_id", "environment", "profile", "seed", "status",
              "discovery_success", "abstention_correct", "false_validation",
              "relevant_variable_f1", "experiments_used", "validation_experiments",
              "total_experiments", "wall_seconds"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_m4_report(protocol: Mapping[str, Any], combined: Mapping[str, Any],
                     gate_results: Mapping[str, Any], environment: Mapping[str, Any],
                     dataset_manifest: Mapping[str, Any],
                     development_selection: Mapping[str, Any]) -> str:
    decision = gate_results["decision"]
    lines = [
        "# MeshConcept M4 — Autonomous Knowledge Gap Investigation and Relationship Discovery",
        "",
        f"- Protocol: `{protocol.get('protocol_id')}` SHA-256 "
        f"`{protocol.get('protocol_sha256')}`",
        f"- Formal protocol-compliant run: **{'yes' if gate_results.get('formal_protocol_run') else 'no'}**",
        f"- Seeds: {', '.join(str(s) for s in protocol.get('seeds', []))}; development "
        f"base `{protocol.get('dev_seed_base')}`, audit base `{protocol.get('audit_seed_base')}`, "
        f"confirmation bases `{protocol.get('confirmation_seed_bases')}`",
        f"- Device: `{environment.get('device') or environment.get('resolved_device') or (environment.get('resources', {}).get('totals', {}) or {}).get('device', 'cpu')}`; "
        f"git commit `{environment.get('git_commit', 'unknown')}`; Python "
        f"`{environment.get('python_version', 'unknown')}`",
        "- M2.1–M3 implementations, protocols, evidence and frozen concept checkpoints "
        "preserved unchanged; M4 compute tracked separately (budget 8 GPU-hours).",
        "",
        "## 1. Final research decision",
        "",
        f"### **{decision}**",
        "",
    ]
    for reason in gate_results.get("reasons", []):
        lines.append(f"- {reason}")
    lines += ["", "## 2. Gate summary", "",
              _table(["Gate", "Satisfied", "Key evidence"], [
                  ["A — Reference/isolation", _fmt(gate_results["gate_status"][
                      "gate_a_reference_isolation"]),
                   f"M3 reproduction {_fmt(gate_results['gates'][
                       'gate_a_reference_isolation']['m3_reproduction_accuracy'])}; "
                   f"checkpoint integrity "
                   f"{_fmt(gate_results['gates']['gate_a_reference_isolation']['checks'][
                       'checkpoint_integrity']['observed'])}; isolation pass "
                   f"{_fmt(gate_results['gates']['gate_a_reference_isolation']['checks'][
                       'isolation_and_leakage_audit']['observed'])}"],
                  ["B — Unexplained diagnosis", _fmt(gate_results["gate_status"][
                      "gate_b_unexplained_diagnosis"]),
                   f"precision {_fmt(gate_results['gates'][
                       'gate_b_unexplained_diagnosis']['metrics']['genuine_precision'])}, "
                   f"recall {_fmt(gate_results['gates'][
                       'gate_b_unexplained_diagnosis']['metrics']['genuine_recall'])}, "
                   f"FDR known {_fmt(gate_results['gates'][
                       'gate_b_unexplained_diagnosis']['metrics'][
                           'false_discovery_rate_on_solvable_known'])}"],
                  ["C — Relationship discovery", _fmt(gate_results["gate_status"][
                      "gate_c_relationship_discovery"]),
                   f"cat {_fmt(gate_results['gates'][
                       'gate_c_relationship_discovery']['categorical_success_rate'])} "
                   f"(n={gate_results['gates'][
                       'gate_c_relationship_discovery']['categorical_n']}), num "
                   f"{_fmt(gate_results['gates'][
                       'gate_c_relationship_discovery']['numerical_success_rate'])} "
                   f"(n={gate_results['gates'][
                       'gate_c_relationship_discovery']['numerical_n']}), physics "
                   f"reported separately "
                   f"{_fmt(gate_results['gates'][
                       'gate_c_relationship_discovery']['physics_success_rate'])}"],
                  ["D — Experiment efficiency", _fmt(gate_results["gate_status"][
                      "gate_d_experiment_efficiency"]),
                   f"adaptive vs random reduction "
                   f"{_fmt(gate_results['gates']['gate_d_experiment_efficiency'][
                       'adaptive_vs_random_experiment_reduction'])}; adaptive exp mean "
                   f"{_fmt(_mean((gate_results['gates'][
                       'gate_d_experiment_efficiency']['policies'].get(
                           'adaptive', {}) or {}).get('experiments')))}"],
                  ["E — Dependency/roles", _fmt(gate_results["gate_status"][
                      "gate_e_dependency_roles"]),
                   f"relevant-var F1 {_fmt(gate_results['gates'][
                       'gate_e_dependency_roles']['relevant_variable_f1']['mean'])}, "
                   f"permutation success {_fmt(gate_results['gates'][
                       'gate_e_dependency_roles']['permutation_predictive_success'])}"],
                  ["F — Validation/memory", _fmt(gate_results["gate_status"][
                      "gate_f_validation_and_memory"]),
                   f"false validation rate {_fmt(gate_results['gates'][
                       'gate_f_validation_and_memory']['false_validation_rate'])} "
                   f"({gate_results['gates'][
                       'gate_f_validation_and_memory']['false_validation_cases']}/"
                   f"{gate_results['gates'][
                       'gate_f_validation_and_memory']['validation_case_universe']})"],
                  ["G — Knowledge reuse", _fmt(gate_results["gate_status"][
                      "gate_g_knowledge_reuse"]),
                   f"related reduction {_fmt(gate_results['gates'][
                       'gate_g_knowledge_reuse']['related_reduction_vs_scratch'])}; "
                   f"unrelated control "
                   f"{_fmt(gate_results['gates'][
                       'gate_g_knowledge_reuse']['unrelated_reduction_vs_scratch'])}; "
                   f"checkpoints intact {_fmt(gate_results['gates'][
                       'gate_g_knowledge_reuse']['checks']['frozen_checkpoints_intact'][
                           'observed'])}"],
                  ["H — Open-ended episodes", _fmt(gate_results["gate_status"][
                      "gate_h_open_ended"]),
                   f"identifiable success {_fmt(gate_results['gates'][
                       'gate_h_open_ended']['identifiable_success_rate'])} "
                   f"(n={gate_results['gates'][
                       'gate_h_open_ended']['identifiable_n']}); no-relation correctness "
                   f"{_fmt(gate_results['gates'][
                       'gate_h_open_ended']['no_relation_correct_rate'])}; within budget "
                   f"{_fmt(gate_results['gates'][
                       'gate_h_open_ended']['within_budget'])}"],
              ]), ""]
    # Stage A
    ga = gate_results["gates"]["gate_a_reference_isolation"]
    lines += ["## 3. Stage A — M3 reproduction, checkpoint integrity and isolation", "",
              f"- Frozen M3 protocol SHA-256 preserved: "
              f"{_fmt(combined.get('stage_a', {}).get('m3_historical_protocol_preserved'))} "
              f"(`{combined.get('stage_a', {}).get('m3_frozen_protocol_file_sha256')}`)",
              f"- M3 reference reproduction accuracy (min of individual/seq5/seq10/OOD5): "
              f"{_fmt(ga['m3_reproduction_accuracy'])}; checkpoints "
              f"{_fmt(combined.get('stage_a', {}).get('m3_reference', {}).get('checkpoint_count'))}; "
              f"unchanged: "
              f"{_fmt(combined.get('stage_a', {}).get('m3_reference', {}).get('checkpoint_integrity_unchanged'))}",
              f"- Isolation/leakage audit: all checks passed "
              f"{_fmt(combined.get('stage_a', {}).get('isolation_and_leakage_pass'))} "
              f"(static import audit + runtime worker whitelist/leakage probes; see "
              f"`isolation_audit.json`).",
              ""]
    # Stage B
    gb = gate_results["gates"]["gate_b_unexplained_diagnosis"]
    lines += ["## 4. Stage B — Genuine unexplained diagnosis", "",
              f"Cases: {gb['n_cases']}; precision {_fmt(gb['metrics']['genuine_precision'])}, "
              f"recall {_fmt(gb['metrics']['genuine_recall'])}, false discovery on solvable "
              f"known {_fmt(gb['metrics']['false_discovery_rate_on_solvable_known'])}, "
              f"search-exhaustion vs missing-knowledge accuracy "
              f"{_fmt(gb['metrics']['search_exhaustion_vs_missing_knowledge_accuracy'])}.",
              "", "Label transitions: `" + json.dumps(gb["labels_breakdown"]) + "`", ""]
    # Stage C
    gc = gate_results["gates"]["gate_c_relationship_discovery"]
    lines += ["## 5. Stage C — Relationship discovery", "",
              _table(["Domain", "n", "Discovery success", "Relevant-var F1 mean"],
                     [["Categorical", gc["categorical_n"],
                       _fmt(gc["categorical_success_rate"]),
                       _fmt((gc.get("categorical_by_profile") or {}).get("in_language_atomic", {}).get(
                           "relevant_variable_f1"))],
                      ["Numerical", gc["numerical_n"],
                       _fmt(gc["numerical_success_rate"]), "see per-profile JSON"],
                      ["Physics (reported separately)", gc["physics_n"],
                       _fmt(gc["physics_success_rate"]), "see physics metrics"]]),
              "", "By categorical profile: `" + json.dumps(gc[
                  "categorical_by_profile"]) + "`", "",
              "By numerical profile: `" + json.dumps(gc[
                  "numerical_by_profile"]) + "`", "",
              "Physics metrics (separate, not merged into numerical gate): `" +
              json.dumps(gc.get("physics_metrics"))[:1200] + "`", ""]
    # Stage D
    gd = gate_results["gates"]["gate_d_experiment_efficiency"]
    lines += ["## 6. Stage C selection comparison / Gate D experiment efficiency", "",
              f"Adaptive vs random experiment reduction: "
              f"**{_fmt(gd['adaptive_vs_random_experiment_reduction'])}**; adaptive success "
              f"{_fmt(gd['adaptive_success'])}, random success {_fmt(gd['random_success'])}; "
              f"tasks {gd.get('n_tasks')}, budget {gd.get('budget')}.", "",
              _table(["Policy", "Experiments mean", "Success", "Redundant actions",
                      "Predictions evaluated", "Wall s"],
                     [[p, _fmt(_mean((stats or {}).get("experiments"))),
                       _fmt(_mean((stats or {}).get("success_rate"))),
                       _fmt(_mean((stats or {}).get("redundant_actions"))),
                       _fmt(_mean((stats or {}).get("predictions_evaluated"))),
                       _fmt(_mean((stats or {}).get("wall_seconds")))]
                      for p, stats in (gd.get("policies") or {}).items()]),
              "", f"Full-discovery adaptive vs random contrast: `" +
              json.dumps(gd["full_discovery_policy_contrast"] | {"records": "omitted"})
              + "`", ""]
    # Stage E dependency
    ge = gate_results["gates"]["gate_e_dependency_roles"]
    lines += ["## 7. Stage D/E — Dependency, roles and invariants", "",
              f"Relevant-variable F1 mean {_fmt(ge['relevant_variable_f1']['mean'])}; "
              f"variable-permutation predictive success "
              f"{_fmt(ge['permutation_predictive_success'])} (n={ge['permutation_n']}); "
              f"unidentifiable abstention {_fmt(ge['unidentifiable_abstention_rate'])} "
              f"(n={ge['unidentifiable_n']}).", "",
              "Dependency summary: `" + json.dumps(ge["dependency_summary"]) + "`", ""]
    # Stage E internal/external
    se = combined.get("stage_e", {}) or {}
    lines += ["## 8. Stage E — Internal simulation vs external evidence", "",
              f"All separation checks passed: **{_fmt(se.get('all_checks_passed'))}**; "
              f"external observations {se.get('external_observations_total')}; internal "
              f"predictions stored separately {se.get('internal_predictions_total')}; "
              f"provenance violations {len(se.get('provenance_violations', []) or [])}.",
              ""]
    # Stage F
    gf = gate_results["gates"]["gate_f_validation_and_memory"]
    lines += ["## 9. Stage F — Memory, resumption and validation", "",
              f"False validation rate {_fmt(gf['false_validation_rate'])} "
              f"({gf['false_validation_cases']}/{gf['validation_case_universe']}); "
              f"abstention correctness on outside/unidentifiable/changing "
              f"{_fmt(gf['abstention_correct_rate'])}.", "",
              f"Memory lifecycle all checks: `" + json.dumps(
                  gf["memory_lifecycle"].get("checks", {})) + "`; resume checks: `" +
              json.dumps(gf["resume_benchmark"].get("checks", {})) + "`; wrong-prediction "
              "rejection checks: `" + json.dumps(gf["wrong_rejection"].get("checks", {})) +
              "`.", ""]
    # Stage G
    gg = gate_results["gates"]["gate_g_knowledge_reuse"]
    lines += ["## 10. Stage G — Knowledge reuse", "",
              _table(["Variant", "Mean experiments or reduction", "Success rate"],
                     [["Scratch", _fmt(gg["scratch_mean_experiments"]),
                       _fmt(gg["success_rates"].get("scratch"))],
                      ["Related concept init",
                       f"{_fmt(gg['related_mean_experiments'])}; reduction " +
                       _fmt(gg["related_reduction_vs_scratch"]),
                       _fmt(gg["success_rates"].get("related_concept_init"))],
                      ["Related + memory",
                       f"{_fmt(gg['related_plus_memory_mean_experiments'])}; reduction " +
                       _fmt(gg["related_plus_memory_reduction_vs_scratch"]),
                       _fmt(gg["success_rates"].get("related_plus_memory"))],
                      ["Unrelated concept init (control)",
                       "reduction " + _fmt(gg["unrelated_reduction_vs_scratch"]),
                       _fmt(gg["success_rates"].get("unrelated_concept_init"))],
                      ["Existing concept composition",
                       "reduction " + _fmt(gg["existing_composition_reduction_vs_scratch"]),
                       _fmt(gg["success_rates"].get("existing_concept_composition"))],
                      ["Previous experimental memory",
                       "mean reduction vs same-relation scratch " +
                       _fmt(gg["previous_experimental_memory_mean_reduction_vs_same_relation_scratch"]),
                       _fmt(gg["success_rates"].get("previous_experimental_memory"))]]),
              "", f"Negative transfer counts: `" + json.dumps(
                  gg["negative_transfer_counts"]) + "`; frozen checkpoints intact: **" +
              _fmt(gg["checks"]["frozen_checkpoints_intact"]["observed"]) + "** "
              f"({gg['frozen_checkpoint_integrity'].get('file_count')} files).", ""]
    # Stage H
    gh = gate_results["gates"]["gate_h_open_ended"]
    lines += ["## 11. Stage H — Open-ended episodes", "",
              f"Total episodes {gh['n_episodes']}; identifiable success "
              f"{_fmt(gh['identifiable_success_rate'])} (n={gh['identifiable_n']}); "
              f"no-missing-relationship correctness {_fmt(gh['no_relation_correct_rate'])} "
              f"(n={gh['no_relation_n']}); abstention/unidentifiable/changing success "
              f"{_fmt(gh['abstention_success_rate'])} (n={gh['abstention_n']}); all episode "
              f"success {_fmt(gh['all_episode_success_rate'])}; within budget "
              f"**{_fmt(gh['within_budget'])}** (max {gh['max_total_experiments_used']} "
              "experiments).", ""]
    # Baseline comparison
    base_agg = (combined.get("baseline_comparison", {}) or {}).get("aggregate", {}) or {}
    lines += ["## 12. Strong baseline comparison", "",
              _table(["Baseline", "n applicable", "Success", "Relevant-var F1",
                      "Experiments mean", "Wall s"],
                     [[name, stats.get("n_applicable"),
                       _fmt(stats.get("discovery_success_rate")),
                       _fmt(_mean(stats.get("relevant_variable_f1"))),
                       _fmt(_mean(stats.get("experiments_used"))),
                       _fmt(_mean(stats.get("wall_seconds")))]
                      for name, stats in base_agg.items()]),
              "", "Continuous-only baselines are reported N/A on discrete categorical "
              "schemas; all baselines use the public isolated interface only.", ""]
    # Failed/imperfect, uncertainty, resources
    failed = combined.get("failed_experiments", {}) or {}
    calib = combined.get("uncertainty_calibration", {}) or {}
    resources = combined.get("resource_usage", {}) or {}
    traces = combined.get("traces", []) or []
    lines += ["## 13. Failed/imperfect configurations, calibration and resources", "",
              f"- Failed/imperfect configurations preserved: "
              f"**{failed.get('total_failures_or_imperfect_configs', 0)}** entries "
              "(see `failed_experiments.json`; includes imperfect policies, negative "
              "transfer controls and baseline failures).",
              f"- Uncertainty calibration: n={calib.get('n')}, ECE="
              f"{_fmt(calib.get('ece'))}, mean confidence "
              f"{_fmt(calib.get('mean_confidence'))}, mean accuracy "
              f"{_fmt(calib.get('mean_accuracy'))}.",
              f"- Complete investigation traces exported: {len(traces)} "
              "(successful and unsuccessful; see `traces/` and `investigation_traces.json`).",
              f"- Resource totals: `" + json.dumps(resources.get("totals", {})) + "`.", "",
              "## 14. Decision, interpretation and limitations", "",
              f"**Final decision: `{decision}`.**", ""]
    for reason in gate_results.get("reasons", []):
        lines.append(f"- {reason}")
    lines += [
        "", "Scope and limitations:",
        "- All discoveries are inside the declared machine-readable hypothesis language. "
        "No genuinely new representation is claimed; outside-language episodes require "
        "`OUTSIDE_HYPOTHESIS_LANGUAGE` / search-exhausted abstention.",
        "- Hidden equations/parameters/latent variants live only in the isolated worker; "
        "evaluation ground truth is computed in a separate evaluator/oracle module. "
        "Agent imports and runtime public payloads are audited for leakage.",
        "- Minimal 1-D friction physics is reported separately; acceleration data identify "
        "mass and the product mu*g but not mu and g individually (equivalence class).",
        "- Prior experimental memory on a same-relation clone did not necessarily reduce "
        "screening cost; negative transfer/unrelated controls are reported explicitly.",
        "- Synthetic benchmark scale is modest; mean/std/CIs are descriptive and not "
        "high-powered significance claims.",
        "", "## 15. Reproduction commands", "",
        "```bash",
        ".venv\\Scripts\\seedcode.exe mesh research-m4 --device cpu --smoke --output outputs/meshconcept/m4_smoke",
        ".venv\\Scripts\\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m4",
        "```", "",
        f"Artifacts: protocol.json, environment.json, dataset_manifest.json, "
        f"development_selection.json, stage_a_reference_report.json, isolation_audit.json, "
        f"diagnosis_results.json, discovery_results.json, experiment_selection.json, "
        f"dependency_discovery.json, internal_simulation.json, validation_memory.json, "
        f"knowledge_reuse.json, open_ended_results.json, baseline_comparison.json, "
        f"efficiency_curves.json, false_discovery.json, uncertainty_calibration.json, "
        f"statistical_analysis.json, failed_experiments.json, investigation_traces.json, "
        f"resource_usage.json, results.csv, report.md, traces/*.json, plots/*.svg.",
    ]
    return "\n".join(lines) + "\n"
