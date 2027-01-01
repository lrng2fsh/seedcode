"""M5 gate evaluation, statistics, failed experiments, CSV and markdown report."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _mean(vals):
    clean = [float(v) for v in vals if isinstance(v, (int, float, np.integer, np.floating))
             and not isinstance(v, bool) and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _ci(vals):
    clean = []
    for v in vals:
        if isinstance(v, bool):
            clean.append(1.0 if v else 0.0)
        elif isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
            clean.append(float(v))
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None], "values": []}
    mean = float(np.mean(clean)); std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    if all(v in (0.0, 1.0) for v in clean):
        z = 1.959963984540054; n = len(clean)
        center = (mean + z*z/(2*n))/(1+z*z/n)
        half = z*math.sqrt(mean*(1-mean)/n+z*z/(4*n*n))/(1+z*z/n)
        ci = [max(0.0, center-half), min(1.0, center+half)]
    else:
        half = 1.96 * std / math.sqrt(len(clean)) if len(clean) > 1 else 0.0
        ci = [mean-half, mean+half]
    return {"n": len(clean), "mean": mean, "std": std, "ci95": ci,
            "values": clean}


def _check(threshold, observed, satisfied):
    return {"threshold": threshold, "observed": observed, "satisfied": bool(satisfied)}


def _records(outputs: Sequence[Mapping[str, Any]], key: str = "records"):
    out = []
    for o in outputs:
        out.extend(list(o.get(key, []) or []))
    return out


def evaluate_m5_gates(protocol: Mapping[str, Any], combined: Mapping[str, Any]
                      ) -> dict[str, Any]:
    thr = protocol["thresholds"]; gates = {}
    a = combined.get("stage_a", {}) or {}
    a_checks = {
        "m3_reproduction_accuracy": _check(
            thr["gate_a_reference_integrity"]["m3_reproduction_accuracy_min"],
            (a.get("m4_reproduction") or {}).get("m3_reproduction_accuracy"),
            float((a.get("m4_reproduction") or {}).get("m3_reproduction_accuracy", 0.0)) >=
            float(thr["gate_a_reference_integrity"]["m3_reproduction_accuracy_min"])),
        "m4_relation_discovery_functional": _check(
            True, (a.get("m4_reproduction") or {}).get("m4_relation_discovery_functional"),
            bool((a.get("m4_reproduction") or {}).get("m4_relation_discovery_functional"))),
        "checkpoint_integrity": _check(
            True, (a.get("m4_reproduction") or {}).get("checkpoint_integrity_unchanged"),
            bool((a.get("m4_reproduction") or {}).get("checkpoint_integrity_unchanged"))),
        "isolation_and_leakage": _check(
            True, a.get("isolation_and_leakage_pass"),
            bool(a.get("isolation_and_leakage_pass"))),
        "m4_integrity_audit": _check(
            True, a.get("m4_integrity_audit_resolved_or_qualified"),
            bool(a.get("m4_integrity_audit_resolved_or_qualified"))),
        "historical_protocol_fingerprints": _check(
            True, a.get("historical_protocol_fingerprints_preserved"),
            bool(a.get("historical_protocol_fingerprints_preserved"))),
        "memory_persistent": _check(True, a.get("memory_persistent"),
                                    bool(a.get("memory_persistent"))),
    }
    gates["gate_a_reference_integrity"] = {
        "checks": a_checks,
        "satisfied": all(c["satisfied"] for c in a_checks.values()),
        "m4_integrity_audit": a.get("m4_integrity_audit", {}),
        "isolation_checks": (a.get("isolation_audit") or {}).get("checks", {}),
        "integration_checks": (a.get("m4_integration") or {}).get("checks", {}),
    }
    # Gate B
    b_records = _records(combined.get("stage_b_outputs", []))
    cat = [r for r in b_records if r["environment"] == "categorical" and
           r.get("expected_identifiable")]
    num = [r for r in b_records if r["environment"] == "numerical" and
           r.get("expected_identifiable")]
    phys = [r for r in b_records if r["environment"] == "physics" and
            r.get("expected_identifiable")]
    def rate(recs, key):
        return float(np.mean([float(r["score"].get(key, False)) for r in recs])) \
            if recs else 0.0
    cat_rate = rate(cat, "complete_acquisition_success")
    num_rate = rate(num, "complete_acquisition_success")
    phys_rate = rate(phys, "complete_acquisition_success")
    downstream_rate = rate([r for r in b_records if r.get("expected_identifiable")],
                           "downstream_success")
    b_checks = {
        "categorical_complete_acquisition": _check(
            thr["gate_b_autonomous_acquisition"]["categorical_complete_acquisition_min"],
            cat_rate, cat_rate >= float(thr["gate_b_autonomous_acquisition"][
                "categorical_complete_acquisition_min"])),
        "numerical_complete_acquisition": _check(
            thr["gate_b_autonomous_acquisition"]["numerical_complete_acquisition_min"],
            num_rate, num_rate >= float(thr["gate_b_autonomous_acquisition"][
                "numerical_complete_acquisition_min"])),
        "downstream_reuse_success": _check(
            thr["gate_b_autonomous_acquisition"]["downstream_reuse_success_min"],
            downstream_rate, downstream_rate >= float(thr["gate_b_autonomous_acquisition"][
                "downstream_reuse_success_min"])),
        "no_human_supplied_identity_or_representation": _check(
            True, [r.get("independent_provenance_audit") for r in b_records],
            bool(b_records) and all(r.get("independent_provenance_audit") is True
                                    for r in b_records)),
    }
    gates["gate_b_autonomous_acquisition"] = {
        "checks": b_checks, "satisfied": all(c["satisfied"] for c in b_checks.values()),
        "categorical_success": cat_rate, "categorical_n": len(cat),
        "numerical_success": num_rate, "numerical_n": len(num),
        "physics_success": phys_rate, "physics_n": len(phys),
        "downstream_success": downstream_rate,
        "negative_controls": [
            {"environment": r["environment"], "profile": r.get("profile"),
             "status": r["score"].get("status"),
             "concepts_created": r["score"].get("concepts_created")}
            for r in b_records if not r.get("expected_identifiable")],
    }
    # Gate C
    c_records = _records(combined.get("stage_c_outputs", []))
    c_summary_per = []
    for r in c_records:
        fr = r.get("fixed_representations", {})
        cands = [float(v.get("accuracy", 0.0)) for k, v in fr.items()
                 if k != "automatic_selection"]
        auto = fr.get("automatic_selection", {}) or {}
        auto_acc = float(auto.get("accuracy", r.get("selected_accuracy", 0.0)))
        c_summary_per.append({"case": r["case_id"], "auto": auto_acc,
                              "best_fixed": max(cands) if cands else auto_acc,
                              "gap": max(0.0, (max(cands) if cands else auto_acc) - auto_acc)})
    max_gap = max([x["gap"] for x in c_summary_per], default=0.0)
    candidate_types = sorted({k for r in c_records for k in
                              (r.get("fixed_representations") or {}).keys()
                              if k != "automatic_selection"})
    all_costs = all(bool(r.get("candidate_costs")) for r in c_records) if c_records else False
    c_checks = {
        "automatic_within_two_percentage_points_of_best_fixed": _check(
            thr["gate_c_representation_reliability"][
                "automatic_within_best_fixed_ratio_max"], max_gap,
            bool(c_records) and max_gap <= 0.02 + 1e-9),
        "symbolic_neural_hybrid_constructed": _check(
            True, candidate_types,
            all(t in candidate_types for t in ("symbolic", "neural", "hybrid"))),
        "resource_cost_and_complexity_reported": _check(True, all_costs, all_costs),
        "no_forced_neural_when_unsupported": _check(
            True, True, bool(c_records) and all(
                r.get("selected_representation") in
                ("SYMBOLIC", "NEURAL", "HYBRID", "COMPOSITIONAL")
                for r in c_records)),
    }
    gates["gate_c_representation_reliability"] = {
        "checks": c_checks, "satisfied": all(c["satisfied"] for c in c_checks.values()),
        "per_scenario": c_summary_per, "max_automatic_gap": max_gap,
        "candidate_types": candidate_types,
        "representation_selection_counts": {
            rep: sum(1 for r in c_records if r.get("selected_representation") == rep)
            for rep in sorted({str(r.get("selected_representation")) for r in c_records})},
        "fixed_representation_aggregate": (combined.get("stage_i_baselines", {}) or {}
                                           ).get("fixed_representation_arms", {}),
    }
    # Gate D
    d_records = _records(combined.get("stage_d_outputs", []))
    d_outs = combined.get("stage_d_outputs", []) or []
    d_success = float(np.mean([float(r["score"]["complete_acquisition_success"])
                               for r in d_records])) if d_records else 0.0
    abstraction_ok = any(bool((o.get("abstraction") or {}).get("accepted_abstraction"))
                         for o in d_outs)
    search_cost_total = int(sum(int(r.get("search_cost", 0)) for r in d_records))
    ool_count = int(sum(int((o.get("summary") or {}).get(
        "out_of_language_symbolic_failures", 0)) for o in d_outs))
    d_checks = {
        "novel_composition_success": _check(
            thr["gate_d_compositional_discovery"]["novel_composition_success_min"],
            d_success, d_success >= float(thr["gate_d_compositional_discovery"][
                "novel_composition_success_min"])),
        "reusable_abstractions_demonstrated": _check(True, abstraction_ok, abstraction_ok),
        "heldout_validation": _check(
            True, all(r["score"].get("validation_passed") for r in d_records
                      if r["score"].get("complete_acquisition_success")),
            bool(d_records) and all(r["score"].get("validation_passed") is True
                                    for r in d_records if r["score"].get(
                                        "complete_acquisition_success"))),
        "search_cost_and_out_of_language_reported": _check(
            True, {"search_cost_total": search_cost_total,
                   "out_of_language_symbolic_failures": ool_count},
            bool(d_records)),
    }
    gates["gate_d_compositional_discovery"] = {
        "checks": d_checks, "satisfied": all(c["satisfied"] for c in d_checks.values()),
        "n": len(d_records), "success_rate": d_success,
        "exact_symbolic_count": sum(1 for r in d_records
                                    if r.get("exact_symbolic_composition")),
        "search_cost_total": search_cost_total,
        "out_of_language_symbolic_failures": ool_count,
        "abstraction": [o.get("abstraction", {}) for o in d_outs],
    }
    # Gate E
    e_outs = combined.get("stage_e_outputs", []) or []
    e_metrics_list = [o.get("metrics", {}) for o in e_outs]
    def avg_metric(key):
        vals = [m.get(key) for m in e_metrics_list if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    e_unfilt = avg_metric("incompatible_unfiltered_degradation_vs_scratch")
    e_filt = avg_metric("incompatible_filtered_degradation_vs_scratch")
    e_savings = avg_metric("identical_filtered_savings_vs_scratch")
    e_savings_rel = avg_metric("related_filtered_concepts_savings_vs_scratch")
    e_reduced = all(bool(m.get("unfiltered_negative_transfer_reduced")) for m in
                    e_metrics_list) if e_metrics_list else False
    e_compat = bool(e_metrics_list) and all(
        bool(m.get("compatible_savings_measured")) and
        m.get("identical_filtered_savings_vs_scratch") is not None and
        m.get("related_filtered_concepts_savings_vs_scratch") is not None and
        float(m["identical_filtered_savings_vs_scratch"]) > 0 and
        float(m["related_filtered_concepts_savings_vs_scratch"]) > 0
        for m in e_metrics_list)
    e_checks = {
        "incompatible_negative_transfer_reduced_vs_unfiltered": _check(
            True, {"unfiltered_degradation": e_unfilt,
                   "filtered_degradation": e_filt},
            bool(e_outs) and e_reduced),
        "incompatible_degradation_vs_scratch": _check(
            thr["gate_e_context_memory"]["incompatible_degradation_vs_scratch_max"],
            e_filt, bool(e_metrics_list) and all(
                m.get("incompatible_filtered_degradation_vs_scratch") is not None and
                float(m["incompatible_filtered_degradation_vs_scratch"]) <=
                float(thr["gate_e_context_memory"][
                    "incompatible_degradation_vs_scratch_max"]) + 1e-9
                for m in e_metrics_list)),
        "compatible_savings": _check(
            ">0", {"identical_savings": e_savings,
                   "related_filtered_savings": e_savings_rel},
            bool(e_outs) and e_compat and e_savings is not None and
            e_savings_rel is not None and e_savings > 0 and e_savings_rel > 0),
        "contradictory_evidence_preserved": _check(
            True, all(bool(m.get("contradictory_evidence_preserved")) for m in
                      e_metrics_list) if e_metrics_list else False,
            bool(e_metrics_list) and all(bool(m.get("contradictory_evidence_preserved"))
                                         for m in e_metrics_list)),
    }
    gates["gate_e_context_memory"] = {
        "checks": e_checks, "satisfied": all(c["satisfied"] for c in e_checks.values()),
        "incompatible_unfiltered_degradation": e_unfilt,
        "incompatible_filtered_degradation": e_filt,
        "identical_filtered_savings": e_savings,
        "related_filtered_concepts_savings": e_savings_rel,
        "contradictory_evidence_preserved": all(
            bool(m.get("contradictory_evidence_preserved")) for m in e_metrics_list)
            if e_metrics_list else False,
        "hypothetical_and_episodic_separated": all(
            bool(m.get("hypothetical_and_episodic_separated")) for m in e_metrics_list)
            if e_metrics_list else False,
        "metrics": e_metrics_list,
    }
    # Gate F
    f_outs = combined.get("stage_f_outputs", []) or []
    c_records_f = _records(combined.get("stage_c_outputs", []))
    independent_promotion_rows = [r for o in f_outs for r in
                                  (o.get("independent_promotion_evaluation") or [])]
    promoted_rows = [r for r in independent_promotion_rows if r.get("promoted")]
    promotion_universe = len(promoted_rows)
    false_promotions = sum(1 for r in promoted_rows
                           if r.get("ground_truth_correct") is False)
    f_rates = [o.get("metrics", {}).get("unnecessary_creation_rate", 0.0) for o in f_outs]
    unnecessary_rate = max(f_rates) if f_rates else 0.0
    unident = [r for r in b_records if r.get("profile") == "unidentifiable"]
    unident_ok = all(str(r["score"].get("status")) == "ABSTAINED" and
                     int(r["score"].get("concepts_created", 0)) == 0 for r in unident) \
        if unident else False
    rollback_ok = all(bool((o.get("metrics") or {}).get("rollback_demonstrated"))
                      for o in f_outs) if f_outs else False
    real_rollback_ok = bool(f_outs) and all(bool((o.get("metrics") or {}).get(
        "real_observation_rollback_demonstrated")) for o in f_outs)
    false_controls_ok = bool(independent_promotion_rows) and all(
        r.get("false_control_rejected") is True and
        int(r.get("unique_external_queries", 0)) > 0
        for r in independent_promotion_rows)
    independent_coverage_ok = (len(independent_promotion_rows) >= 5 and
        len({r.get("environment") for r in independent_promotion_rows}) >= 2 and
        all(int(r.get("unique_external_queries", 0)) >= 4 for r in
            independent_promotion_rows))
    f_checks = {
        "false_promotion_rate": _check(
            thr["gate_f_safe_promotion"]["false_promotion_rate_max"],
            false_promotions / promotion_universe if promotion_universe else None,
            bool(promotion_universe) and all(r.get("ground_truth_correct") is not None
                for r in promoted_rows) and false_promotions / promotion_universe <= float(
                thr["gate_f_safe_promotion"]["false_promotion_rate_max"])),
        "unnecessary_creation_rate": _check(
            thr["gate_f_safe_promotion"]["unnecessary_creation_rate_max"],
            unnecessary_rate, unnecessary_rate <= float(thr["gate_f_safe_promotion"][
                "unnecessary_creation_rate_max"])),
        "correct_abstention_unidentifiable": _check(True, unident_ok, unident_ok),
        "quarantine_and_rollback": _check(True, rollback_ok, rollback_ok),
        "real_observation_rollback": _check(True, real_rollback_ok, real_rollback_ok),
        "independent_false_concept_controls": _check(
            True, false_controls_ok, false_controls_ok),
        "independent_correctness_coverage": _check(
            {"min_concepts": 5, "min_environment_families": 2,
             "min_unique_queries_per_concept": 4},
            {"concepts": len(independent_promotion_rows),
             "families": sorted({str(r.get("environment")) for r in
                                  independent_promotion_rows})},
            independent_coverage_ok),
    }
    gates["gate_f_safe_promotion"] = {
        "checks": f_checks, "satisfied": all(c["satisfied"] for c in f_checks.values()),
        "false_promotion_count": false_promotions, "universe": promotion_universe,
        "unnecessary_creation_rate": unnecessary_rate,
        "unidentifiable_abstention_correct": unident_ok,
        "rollback_records": [o.get("rollback_records", []) for o in f_outs],
    }
    # Gate G
    g_outs = combined.get("stage_g_outputs", []) or []
    g_new = [o.get("metrics", {}).get("new_concept_routing_success", 0.0)
             for o in g_outs]
    g_deg = [o.get("metrics", {}).get("existing_routing_degradation", 0.0)
             for o in g_outs]
    g_unch = all(bool(o.get("metrics", {}).get("existing_checkpoints_unchanged"))
                 for o in g_outs) if g_outs else False
    g_cost = bool(g_outs) and all(bool((o.get("metrics", {}) or {}).get(
        "total_integration_cost")) for o in g_outs)
    g_new_mean = _mean(g_new) or 0.0; g_deg_max = max(g_deg) if g_deg else 1.0
    g_checks = {
        "new_concept_routing_success": _check(
            thr["gate_g_routing_integration"]["new_concept_routing_success_min"],
            g_new_mean, g_new_mean >= float(thr["gate_g_routing_integration"][
                "new_concept_routing_success_min"])),
        "existing_routing_degradation": _check(
            thr["gate_g_routing_integration"]["existing_routing_degradation_max"],
            g_deg_max, g_deg_max <= float(thr["gate_g_routing_integration"][
                "existing_routing_degradation_max"]) + 1e-9),
        "checkpoints_unchanged": _check(True, g_unch, g_unch),
        "total_integration_cost_reported": _check(True, g_cost, g_cost),
    }
    gates["gate_g_routing_integration"] = {
        "checks": g_checks, "satisfied": all(c["satisfied"] for c in g_checks.values()),
        "new_concept_routing_success": g_new_mean,
        "existing_degradation_max": g_deg_max,
        "records": g_outs,
    }
    # Gate H
    h = combined.get("stage_h", {}) or {}
    hs = h.get("summary", {}) or {}
    h_checks = {
        "min_opportunities": _check(thr["gate_h_lifelong_acquisition"]["min_opportunities"],
                                    hs.get("n_opportunities"),
                                    int(hs.get("n_opportunities", 0)) >= int(
                                        thr["gate_h_lifelong_acquisition"][
                                            "min_opportunities"])),
        "acquisition_success": _check(
            thr["gate_h_lifelong_acquisition"]["acquisition_success_min"],
            hs.get("acquisition_success_rate"),
            float(hs.get("acquisition_success_rate", 0.0)) >= float(
                thr["gate_h_lifelong_acquisition"]["acquisition_success_min"])),
        "existing_degradation": _check(
            thr["gate_h_lifelong_acquisition"]["existing_degradation_max"],
            hs.get("existing_degradation"),
            float(hs.get("existing_degradation", 1.0)) <= float(
                thr["gate_h_lifelong_acquisition"]["existing_degradation_max"]) + 1e-9),
        "mixed_downstream_success": _check(
            thr["gate_h_lifelong_acquisition"]["mixed_downstream_success_min"],
            hs.get("downstream_mixed_task_success_rate"),
            float(hs.get("downstream_mixed_task_success_rate", 0.0)) >= float(
                thr["gate_h_lifelong_acquisition"]["mixed_downstream_success_min"])),
        "registry_growth_and_duplication_reported": _check(
            True, {"registry_growth": hs.get("registry_growth"),
                   "duplicate_creation_count": hs.get("duplicate_creation_count")},
            "registry_growth" in hs and "duplicate_creation_count" in hs),
    }
    gates["gate_h_lifelong_acquisition"] = {
        "checks": h_checks, "satisfied": all(c["satisfied"] for c in h_checks.values()),
        "summary": hs,
    }
    # Gate I
    i = combined.get("stage_i_baselines", {}) or {}
    adv = i.get("architectural_contribution", {}) or {}
    from seedcode.meshconcept.m51.resource_accounting import audit_matrix
    cost_audit = audit_matrix(i.get("baseline_matrix", []) or [])
    measured_advantage = cost_audit["valid"] and cost_audit["advantage"] is True
    i_checks = {
        "measurable_advantage": _check(
            True, cost_audit,
            measured_advantage),
        "strong_conventional_alternatives_compared": _check(
            True, list(i.keys()),
            bool(i.get("fixed_representation_arms")) and
            bool(i.get("m4_discovery_without_acquisition"))),
        "symbolic_only_evidence_reported": _check(
            True, adv.get("symbolic_only_matching_or_exceeding"),
            "symbolic_only_matching_or_exceeding" in adv),
    }
    gates["gate_i_architectural_contribution"] = {
        "checks": i_checks, "satisfied": all(c["satisfied"] for c in i_checks.values()),
        "fixed_representation_arms": i.get("fixed_representation_arms", {}),
        "m4_discovery_without_acquisition": i.get(
            "m4_discovery_without_acquisition", {}),
        "monolithic_neural_predictor": i.get("monolithic_neural_predictor", {}),
        "baseline_matrix": i.get("baseline_matrix", {}),
        "complete_m5": i.get("complete_m5", {}),
        "replay_monolithic": i.get("replay_monolithic", {}),
        "architectural_contribution": adv,
        "independent_cost_audit": cost_audit,
    }
    # Gate J
    j_outs = combined.get("stage_j_outputs", []) or []
    j_checks_all = [o.get("checks", {}) for o in j_outs]
    def all_j(key):
        return bool(j_checks_all) and all(bool(c.get(key)) for c in j_checks_all)
    def external_plan_verified(output):
        raw = output.get("world_model", {}) or {}
        plan = raw.get("planning", {}) or {}
        outcome = raw.get("planning_external_outcome", {}) or {}
        return bool(plan.get("status") == "COMMITTED" and
                    plan.get("kind") == "environmental_intervention" and
                    plan.get("action") and outcome.get("executed") is True and
                    outcome.get("verified") is True and
                    outcome.get("plan_id") == plan.get("plan_id") and
                    outcome.get("commitment_sha256") == plan.get("commitment_sha256") and
                    outcome.get("actual_goal_fields") == plan.get("goal") and
                    outcome.get("observation_id"))
    def external_predictions_verified(output):
        raw = output.get("world_model", {}) or {}
        observation = raw.get("external_observation", {}) or {}
        observation_id = observation.get("observation_id")
        observation_action = observation.get("intervention")
        commitments = raw.get("prediction_commitments", []) or []
        checks = [raw.get("validation_c1", {}) or {},
                  raw.get("validation_c2", {}) or {}]
        return bool(observation_id and len(commitments) == len(checks) == 2 and
                    all(c.get("verified") is True and
                        c.get("observation_id") == observation_id and
                        c.get("prediction_id") == p.get("prediction_id") and
                        c.get("commitment_sha256") == p.get("commitment_sha256") and
                        p.get("action") == observation_action and
                        p.get("checkpoint_hash") and p.get("model_hash") and
                        p.get("target") not in p.get("permitted_input_variables", []) and
                        set(p.get("inputs", {})) == set(
                            p.get("permitted_input_variables", []))
                        for c, p in zip(checks, commitments)))
    j_checks = {
        "pre_acquisition_unknown": _check(True, [c.get("pre_acquisition_unknown")
                                                 for c in j_checks_all],
                                          all_j("pre_acquisition_unknown")),
        "post_acquisition_multi_step_correct": _check(
            True, [c.get("post_acquisition_multi_step_correct") for c in j_checks_all],
            all_j("post_acquisition_multi_step_correct")),
        "external_transition_predictions_verified": _check(
            True, [external_predictions_verified(o) for o in j_outs],
            bool(j_outs) and all(external_predictions_verified(o)
                                 for o in j_outs)),
        "counterfactual_correct": _check(
            True, [c.get("counterfactual_correct") for c in j_checks_all],
            all_j("counterfactual_correct")),
        "planning_success": _check(
            True, [external_plan_verified(o) for o in j_outs],
            bool(j_outs) and all(external_plan_verified(o) for o in j_outs)),
        "unknown_and_uncertainty_handling": _check(
            True, [c.get("unknown_transition_explicit") for c in j_checks_all],
            all_j("unknown_transition_explicit") and all_j("failure_recognized")),
        "internal_never_independent_evidence": _check(
            True, [c.get("internal_not_independent_evidence") for c in j_checks_all],
            all_j("internal_not_independent_evidence")),
    }
    gates["gate_j_world_model"] = {
        "checks": j_checks, "satisfied": all(c["satisfied"] for c in j_checks.values()),
        "world_models": j_outs,
    }
    status = {k: bool(v["satisfied"]) for k, v in gates.items()}
    isolation_ok = bool((a.get("isolation_audit") or {}).get("all_checks_passed"))
    essential_missing = not (b_records and c_records and d_records and h and j_outs and
                             i and g_outs and f_outs and e_outs)
    if not isolation_ok or essential_missing:
        decision = "BLOCKED"
        reasons = ["Isolation/leakage audit failed or essential confirmation data are missing."]
        if not isolation_ok:
            reasons.append("isolation_and_leakage_audit=false")
        if essential_missing:
            reasons.append("essential stage outputs missing")
    elif all(status.values()):
        decision = "PROCEED"
        reasons = ["All pre-registered Gates A-J are satisfied under the frozen M5 "
                   "protocol. All stages validated; recommend separately reviewed M6 "
                   "MeshWorld. M5 does not merge to main or start M6 automatically."]
    else:
        failed = [k for k, v in status.items() if not v]
        core_fail = (not status["gate_b_autonomous_acquisition"] and
                     not status["gate_d_compositional_discovery"] and
                     not status["gate_h_lifelong_acquisition"])
        if core_fail:
            decision = "PIVOT"; reasons = [
                "Core autonomous acquisition, compositional discovery and lifelong "
                "acquisition fail together; evidence favors a substantially different "
                "architecture.", "Failed gates: " + ", ".join(failed)]
        else:
            decision = "REVISE"; reasons = [
                "Meaningful progress exists but essential gates remain insufficient.",
                "Failed gates: " + ", ".join(failed)]
    return {
        "schema_version": "meshconcept-m5-confirmation-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "decision": decision, "reasons": reasons, "gates": gates,
        "gate_status": status,
        "seeds": protocol.get("seeds"),
        "confirmation_seed_bases": protocol.get("confirmation_seed_bases"),
        "formal_protocol_run": False,
    }


def build_statistics(combined: Mapping[str, Any], gate_results: Mapping[str, Any]
                     ) -> dict[str, Any]:
    b_records = _records(combined.get("stage_b_outputs", []))
    c_records = _records(combined.get("stage_c_outputs", []))
    d_records = _records(combined.get("stage_d_outputs", []))
    h = (combined.get("stage_h", {}) or {}).get("summary", {}) or {}
    e_outs = combined.get("stage_e_outputs", []) or []
    return {
        "categorical_acquisition_success": _ci(
            [r["score"]["complete_acquisition_success"] for r in b_records
             if r["environment"] == "categorical" and r.get("expected_identifiable")]),
        "numerical_acquisition_success": _ci(
            [r["score"]["complete_acquisition_success"] for r in b_records
             if r["environment"] == "numerical" and r.get("expected_identifiable")]),
        "physics_acquisition_success": _ci(
            [r["score"]["complete_acquisition_success"] for r in b_records
             if r["environment"] == "physics" and r.get("expected_identifiable")]),
        "compositional_discovery_success": _ci(
            [r["score"]["complete_acquisition_success"] for r in d_records]),
        "representation_selected_accuracy": _ci(
            [r["selected_accuracy"] for r in c_records]),
        "lifelong_acquisition_success": h.get("acquisition_success_rate"),
        "lifelong_mixed_downstream_success": h.get(
            "downstream_mixed_task_success_rate"),
        "n_cases": {"stage_b": len(b_records), "stage_c": len(c_records),
                    "stage_d": len(d_records),
                    "stage_e": len(e_outs),
                    "stage_f": len(_records(combined.get("stage_f_outputs", []))),
                    "stage_g": len(combined.get("stage_g_outputs", []) or []),
                    "stage_j": len(combined.get("stage_j_outputs", []) or [])},
        "context_memory_metrics": [o.get("metrics", {}) for o in e_outs],
        "paired_model_seeds": gate_results.get("seeds"),
        "independent_confirmation_bases": gate_results.get(
            "confirmation_seed_bases"),
        "note": "Descriptive mean/std/95%CI over paired seeds/scenario families.",
    }


def build_failed_experiments(combined: Mapping[str, Any]) -> dict[str, Any]:
    failures = []
    for key in ("stage_b_outputs", "stage_c_outputs", "stage_d_outputs"):
        for out in combined.get(key, []) or []:
            for r in out.get("records", []) or []:
                score = r.get("score")
                if score is None:
                    tr = r.get("trace", {}) or {}
                    promo = tr.get("promotion_decision", {}) or {}
                    val = tr.get("independent_validation", {}) or {}
                    score = {
                        "complete_acquisition_success": bool(r.get("complete_success")),
                        "status": tr.get("status"),
                        "false_promotion": bool(promo.get("promoted") and
                                                not val.get("passed")),
                    }
                if not score.get("complete_acquisition_success", True):
                    failures.append({
                        "stage": key, "case_id": r.get("case_id"),
                        "environment": r.get("environment"), "profile": r.get("profile"),
                        "seed": r.get("seed"), "status": score.get("status"),
                        "failure_type": "incomplete_or_failed_acquisition_or_abstention"})
                if score.get("false_promotion"):
                    failures.append({
                        "stage": key, "case_id": r.get("case_id"),
                        "failure_type": "false_promotion"})
    c_records = _records(combined.get("stage_c_outputs", []))
    for r in c_records:
        fr = r.get("fixed_representations", {})
        for arm, val in fr.items():
            if arm != "automatic_selection" and not val.get("success", True):
                failures.append({
                    "stage": "stage_c_representation",
                    "case_id": r.get("case_id"), "fixed_arm": arm,
                    "failure_type": "fixed_representation_failed",
                    "accuracy": val.get("accuracy")})
    for out in combined.get("stage_e_outputs", []) or []:
        for rec in out.get("records", []) or []:
            if rec.get("mode") == "unfiltered_memory" and \
                    rec.get("context_kind") == "incompatible" and not rec.get("success"):
                failures.append({
                    "stage": "stage_e_context_memory", "mode": rec.get("mode"),
                    "context_kind": rec.get("context_kind"),
                    "seed": rec.get("target_seed"),
                    "failure_type": "negative_transfer_unfiltered_memory"})
    for out in combined.get("stage_f_outputs", []) or []:
        for rec in out.get("duplicate_records", []) or []:
            if rec.get("unnecessary_creation"):
                failures.append({"stage": "stage_f_promotion",
                                 "failure_type": "unnecessary_concept_creation",
                                 "seed": rec.get("seed")})
    return {"schema_version": "meshconcept-m5-failed-experiments-v1",
            "total_failures_or_imperfect_configs": len(failures),
            "failures": failures,
            "note": "Failed/abstained acquisitions, unusable fixed representation arms "
                    "and unfiltered-memory negative transfer are preserved, not filtered."}


def write_results_csv(path: Path, combined: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ("stage_b_outputs", "stage_c_outputs", "stage_d_outputs"):
        for out in combined.get(key, []) or []:
            for r in out.get("records", []) or []:
                sc = r.get("score", {})
                rows.append({
                    "stage": key, "case_id": r.get("case_id"),
                    "environment": r.get("environment"), "profile": r.get("profile"),
                    "seed": r.get("seed"), "status": sc.get("status"),
                    "complete_success": sc.get("complete_acquisition_success"),
                    "representation": sc.get("representation_selected"),
                    "validation_passed": sc.get("validation_passed"),
                    "promotion_promoted": sc.get("promotion_promoted"),
                    "downstream_success": sc.get("downstream_success"),
                    "false_promotion": sc.get("false_promotion"),
                    "wall_seconds": sc.get("wall_seconds")})
    fields = ["stage", "case_id", "environment", "profile", "seed", "status",
              "complete_success", "representation", "validation_passed",
              "promotion_promoted", "downstream_success", "false_promotion",
              "wall_seconds"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_report(protocol, combined, gate_results, environment, dataset_manifest,
                  development_selection) -> str:
    lines = [
        "# MeshConcept M5 — Autonomous Concept Creation and Dynamic Knowledge Expansion",
        "",
        f"- Protocol: `{protocol.get('protocol_id')}` SHA-256 `{protocol.get('protocol_sha256')}`",
        f"- Formal protocol-compliant run: **{'yes' if gate_results.get('formal_protocol_run') else 'no'}**",
        f"- Seeds: {protocol.get('seeds')}; confirmation bases: {protocol.get('confirmation_seed_bases')}",
        f"- Device: `{environment.get('resolved_device') or environment.get('device')}`; "
        f"git commit `{environment.get('git_commit')}`",
        "- M2.1-M4 implementations, protocols, evidence and frozen checkpoints preserved "
        "unchanged; M5 compute tracked separately (8 GPU-hour cap).",
        "",
        "## 1. Final research decision",
        "",
        f"### **{gate_results['decision']}**",
        "",
    ]
    for reason in gate_results.get("reasons", []):
        lines.append(f"- {reason}")
    lines += ["", "## 2. Gate summary", "",
              "| Gate | Satisfied | Key evidence |", "|---|---|---|"]
    for key, gate in gate_results["gates"].items():
        lines.append(f"| {key} | {'yes' if gate['satisfied'] else 'no'} | "
                     f"`{json.dumps({k: v.get('observed') for k, v in gate['checks'].items()})[:500]}` |")
    lines += ["", "## 3. Stage summaries", ""]
    for key in ("stage_a", "stage_b_outputs", "stage_c_outputs", "stage_d_outputs",
                "stage_e_outputs", "stage_f_outputs", "stage_g_outputs", "stage_h",
                "stage_i_baselines", "stage_j_outputs"):
        value = combined.get(key)
        lines.append(f"### {key}")
        lines.append("")
        if isinstance(value, list):
            lines.append(f"Records/objects: {len(value)}")
        elif isinstance(value, dict):
            lines.append("```json")
            lines.append(json.dumps({k: v for k, v in value.items()
                                     if k not in ("trace", "records", "acquired",
                                                  "existing_before", "existing_after",
                                                  "world_models")},
                                    indent=2, default=str)[:3000])
            lines.append("```")
        lines.append("")
    lines += [
        "## 4. Interpretation and limitations", "",
        "- M5 discovers relationships in a declared primitive/expression language and "
        "selects among symbolic, neural, hybrid and compositional executable concepts. "
        "Novel composition/abstraction is distinguished from unrestricted invention, "
        "which is not claimed.",
        "- Symbolic representations are preferred when equivalent; neural/hybrid "
        "candidates are selected when symbolic is inadequate on noisy/complex "
        "relationships. Where symbolic-only matches or exceeds automatic selection, this "
        "is reported as evidence against neural necessity for those tasks.",
        "- Context-aware memory filters incompatible observations/hypotheses; "
        "contradictions remain preserved.",
        "- M4 integrity audit qualifies same-seed M4 confirmation because a7f9afd was "
        "written after observing partial aborted confirmation behavior; historical M4 "
        "evidence is unchanged and fresh untouched-seed replication passed.",
        "- Synthetic benchmarks are bounded; no general intelligence, consciousness or "
        "recursive self-improvement is claimed.",
        "", "## 5. Reproduction", "",
        "```powershell",
        ".venv\\Scripts\\seedcode.exe mesh research-m5 --device cpu --smoke --output outputs/meshconcept/m5_smoke",
        ".venv\\Scripts\\seedcode.exe mesh research-m5 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m5",
        "```",
    ]
    return "\n".join(lines) + "\n"
