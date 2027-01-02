"""Corrected strict M5.3 independent evaluator (Gates A-K)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .benchmark_families import public_view
from seedcode.meshconcept.m52.evidence_schema import (
    REQUIRED_RESOURCE_FIELDS, canonical_json,
)
from seedcode.meshconcept.m52.evidence_integrity import sha256_file
from seedcode.meshconcept.m52.independent_evaluator import (
    _dedupe_valid_records, _derive_predictions,
)
from seedcode.meshconcept.m52.statistical_analysis import (
    aggregate_paired, describe_numeric, summarize_binary,
)
from seedcode.meshconcept.m51.statistical_analysis import paired_bootstrap_interval

MANDATORY_MUTATION_REQUIREMENTS = (
    "A.record_identity", "A.checkpoint_hash", "A.mutation_coverage",
    "A.duplicate_records", "B.actual_learner_isolation", "B.permission_boundary",
    "B.permitted_fields", "C.acquisition_threshold", "C.threshold_families",
    "C.downstream_reuse", "C.minimum_families_seeds", "C.controls_abstain",
    "D.adaptive_cost_reduction", "D.accuracy_preserved", "D.derived_accuracy",
    "D.paired_match", "E.accuracy_constrained_baseline", "E.pareto_advantage",
    "E.all_baselines", "E.resource_numbers", "E.equal_access_budget",
    "E.accuracy_range", "E.timing_consistency", "F.continual_opportunities",
    "F.retention_and_mixed", "G.reuse_ablation_benefit", "G.ablation_behavior_changed",
    "G.neural_fallback_contribution", "G.abstention_contribution",
    "H.false_promotion_bound", "H.appropriate_abstention", "H.quarantine_rollback",
    "I.mesh_own_composition", "I.unseen_composition", "I.per_architecture_report",
    "J.external_prediction", "J.all_attempts_denominator", "J.planning_execution",
    "J.negative_controls_pre_designated", "J.failure_categories",
    "K.neural_regression", "K.retention_regression", "K.quarantine_regression",
    "K.historical_foundations",
)
REQUIRED_PROBE_CATEGORIES = (
    "hidden_environment_implementation", "ground_truth_equation",
    "confirmation_manifest", "evaluator_only_file", "expected_answer",
    "hidden_scenario_label", "other_architecture_results",
)
CONVENTIONAL_BASELINES = (
    "symbolic_cached", "symbolic_abstractions", "symbolic_first_fallback",
    "shared_monolithic_conditioned", "monolithic_replay", "conventional_modular",
    "independent_neural_matched", "conventional_hybrid",
)
ALL_BASELINES = CONVENTIONAL_BASELINES + ("original_m52_mesh", "adaptive_m53_mesh")


def _mean(values: Sequence[float]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else None


def _derive_mixed_rows(rows: Sequence[Mapping[str, Any]], default_kind: str,
                       default_tolerance: float) -> dict[str, Any]:
    if not isinstance(rows, list) or not rows:
        return {"valid": False, "accuracy": None, "issues": ["missing mixed predictions"]}
    issues = []
    correct = 0
    for index, item in enumerate(rows):
        if not isinstance(item, Mapping):
            issues.append("prediction not object"); continue
        kind = str(item.get("prediction_kind", default_kind))
        tol = item.get("prediction_tolerance", default_tolerance)
        if kind not in ("categorical", "continuous"):
            issues.append("invalid prediction_kind"); continue
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or \
                not math.isfinite(float(tol)) or float(tol) < 0:
            issues.append("invalid prediction_tolerance"); continue
        tmp = _derive_predictions({
            "predictions": [item], "task_kind": kind, "tolerance": float(tol),
            "output_name": "y"})
        if not tmp.get("valid"):
            issues.extend(tmp.get("issues") or ["invalid prediction row"])
            continue
        correct += int(tmp.get("correct", 0))
    return {"valid": not issues and len(rows) > 0, "issues": issues,
            "accuracy": correct / len(rows) if rows else None, "n": len(rows)}


def _verify_plan_log(log: Mapping[str, Any]) -> dict[str, Any]:
    actions = log.get("actions") or []
    transitions = log.get("transitions") or []
    plan_hash = hashlib.sha256(canonical_json({
        "task_id": log.get("task_id"), "actions": list(actions)}).encode()).hexdigest()
    commit_seq = log.get("plan_commitment_sequence")
    exec_seq = log.get("execution_sequence")
    seq_ok = (isinstance(commit_seq, int) and not isinstance(commit_seq, bool) and
              isinstance(exec_seq, int) and not isinstance(exec_seq, bool) and
              exec_seq > commit_seq)
    trans_ok = bool(actions) and len(transitions) == len(actions) and all(
        t.get("action") == a and t.get("observation_source") == "external" and
        isinstance(t.get("observation_sequence"), int) and
        not isinstance(t.get("observation_sequence"), bool) and
        t.get("observation_sequence") >= exec_seq
        for t, a in zip(transitions, actions))
    hash_ok = plan_hash == log.get("plan_hash")
    goal = log.get("goal") or []
    terminal = log.get("terminal_state") or {}
    goal_reached = False
    if isinstance(goal, (list, tuple)) and len(goal) == 2:
        try:
            goal_reached = (abs(float(terminal.get("x")) - float(goal[0])) <= 0.5 and
                            abs(float(terminal.get("v")) - float(goal[1])) <= 0.5)
        except (TypeError, ValueError):
            goal_reached = False
    return {"valid": bool(hash_ok and seq_ok and trans_ok and actions),
            "hash_ok": bool(hash_ok), "sequence_ok": bool(seq_ok),
            "transitions_ok": bool(trans_ok), "goal_reached_in_log": bool(goal_reached),
            "actions": len(actions)}


def evaluate(raw: Mapping[str, Any], protocol: Mapping[str, Any],
             root: str | Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve() if root else Path.cwd().resolve()
    t = protocol["thresholds"]
    deduped = _dedupe_valid_records(raw, root)
    records = deduped["records"]
    record_issues = list(deduped["issues"])
    for key, rows in records.items():
        for record in rows:
            if "predictions" in record:
                derived = _derive_predictions(record)
                record["_derived_accuracy"] = derived.get("accuracy")
                record["_derived_valid"] = derived.get("valid")
                if not derived.get("valid"):
                    record_issues.append(f"{key}: derived prediction invalid: "
                                         f"{'; '.join(derived.get('issues') or [])}")
    integrity_ok = not record_issues

    def rows(key: str) -> list[dict[str, Any]]:
        return records.get(key, []) if integrity_ok else []

    def acc(row: Mapping[str, Any]) -> float:
        return float(row.get("_derived_accuracy") or 0.0)

    checks: dict[str, Any] = {}
    # ---------------- Gate A ----------------
    a_rows = records.get("A", [])
    mutations = [m for row in a_rows for m in (row.get("mutation_coverage") or [])]
    mids = {str(m.get("requirement_id")) for m in mutations}
    covered = set(MANDATORY_MUTATION_REQUIREMENTS) <= mids and bool(mutations)
    all_rejected = bool(mutations) and all(m.get("negative_rejected") is True
                                           for m in mutations)
    a_ok = bool(a_rows and integrity_ok and covered and all_rejected)
    checks["A"] = {"satisfied": a_ok, "requirements": len(mutations),
                   "required_requirements": len(MANDATORY_MUTATION_REQUIREMENTS),
                   "all_required_covered": covered,
                   "all_negative_rejected": all_rejected,
                   "record_issues": record_issues[:20]}
    # ---------------- Gate B ----------------
    b_rows = records.get("B", [])
    b_ok = bool(b_rows) and integrity_ok
    b_details = []
    for row in b_rows:
        ref = row.get("permission_probe")
        if not isinstance(ref, Mapping) or not ref.get("artifact"):
            b_ok = False; b_details.append({"error": "missing probe artifact"}); continue
        relative = str(ref["artifact"])
        hashes = row.get("artifact_hashes") or {}
        path = Path(relative) if Path(relative).is_absolute() else root / relative
        if relative not in hashes or not path.exists() or \
                sha256_file(path) != hashes.get(relative):
            b_ok = False; b_details.append({"error": "probe artifact hash invalid"}); continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            b_ok = False; b_details.append({"error": f"probe unreadable: {exc}"}); continue
        parent = payload.get("parent_reads") or []
        learner = payload.get("learner") or {}
        results = {str(x.get("category")): x for x in (learner.get("probe_results") or [])}
        workload = payload.get("actual_workload") or {}
        parent_ok = bool(parent) and all(x.get("read_ok") is True and
                                         x.get("sha256_matches") is True for x in parent)
        categories_ok = set(REQUIRED_PROBE_CATEGORIES) <= {
            str(x.get("category")) for x in parent}
        denied_ok = all(str(x.get("category")) in results and
                        results[str(x.get("category"))].get("read_ok") is False and
                        "denied" in str(results[str(x.get("category"))].get(
                            "error", "")).lower() for x in parent)
        public_ok = (learner.get("public_read_ok") is True and
                     learner.get("public_write_ok") is True)
        canary_ok = ((payload.get("permitted_field_canary") or {}).get("passed") is True and
                     (payload.get("leaky_field_canary") or {}).get("passed") is False and
                     (row.get("permitted_field_canary") or {}).get("passed") is True)
        workload_ok = bool(
            payload.get("schema") == "meshconcept-m53-isolation-workload-v1" and
            payload.get("execution_path_inspected") is True and
            workload.get("executed_under_restricted_context") is True and
            workload.get("exit_code") == 0 and
            workload.get("public_task_read_ok") is True and
            workload.get("output_write_ok") is True and
            isinstance(workload.get("heldout_accuracy"), (int, float)) and
            not isinstance(workload.get("heldout_accuracy"), bool) and
            float(workload.get("heldout_accuracy")) >= float(
                t["gate_b_isolation"].get("workload_accuracy_min", 0.80)) and
            bool(workload.get("prohibited_access_denied")))
        passed = bool(parent_ok and categories_ok and denied_ok and public_ok and
                      canary_ok and workload_ok)
        b_details.append({"passed": passed, "parent_read_ok": parent_ok,
                          "categories_ok": categories_ok,
                          "learner_reads_denied": denied_ok,
                          "public_protocol_ok": public_ok,
                          "canaries_ok": canary_ok,
                          "actual_workload_executed_isolated": workload_ok,
                          "workload_accuracy": workload.get("heldout_accuracy")})
        if not passed:
            b_ok = False
    checks["B"] = {"satisfied": bool(b_ok), "probes": b_details,
                   "status": "PASSED" if b_ok else "FAILED_OR_BLOCKED",
                   "note": "requires actual learner workload executed under verified restricted context"}
    # ---------------- Gate C ----------------
    c_all = rows("C")
    c_ident = [r for r in c_all if r.get("acquisition_role") == "identifiable"]
    c_controls = [r for r in c_all if r.get("acquisition_role") == "control"]
    c_thresh = [r for r in c_ident if r.get("is_threshold") is True]
    c_other = [r for r in c_all if r.get("acquisition_role") not in ("identifiable", "control")]

    def acquired(r: Mapping[str, Any]) -> bool:
        ref = r.get("accepted_model_artifact")
        return bool(isinstance(ref, str) and ref and ref in (r.get("artifact_hashes") or {}))

    c_issues = []
    if not c_ident:
        c_issues.append("no identifiable rows")
    if any(not acquired(r) for r in c_ident):
        c_issues.append("some identifiable tasks were not acquired")
    if any(acquired(r) for r in c_controls):
        c_issues.append("a negative control was falsely acquired")
    if not c_controls:
        c_issues.append("no control rows")
    threshold_met = []
    for r in c_thresh:
        tol = float(r.get("tolerance", 0.05))
        min_acc = 0.85 if r.get("task_kind") == "categorical" else 0.80
        threshold_met.append(bool(acquired(r) and acc(r) >= min_acc))
    threshold_success = (sum(threshold_met) / len(threshold_met)) if threshold_met else None
    thresh_by_family: dict[str, list] = {}
    for r in c_thresh:
        thresh_by_family.setdefault(str(r.get("threshold_family", "unknown")), []).append(r)
    thresh_family_ok = bool(len(thresh_by_family) >=
                            int(t["gate_c_acquisition"].get("min_threshold_families", 2)) and
                            all(len(v) >= 5 and len({r.get("seed") for r in v}) >= 5
                                for v in thresh_by_family.values()))
    ident_by_kind: dict[str, list] = {}
    for r in c_ident:
        ident_by_kind.setdefault(str(r.get("task_kind")), []).append(r)
    cat_acc = _mean([acc(r) for r in ident_by_kind.get("categorical", [])])
    num_acc = _mean([acc(r) for r in ident_by_kind.get("numerical", [])] +
                    [acc(r) for r in ident_by_kind.get("continuous", [])])
    reuse_vals = []
    reuse_issues = []
    for r in c_ident:
        downstream = r.get("downstream_predictions")
        if isinstance(downstream, list) and downstream:
            d = _derive_predictions({
                "predictions": downstream, "task_kind": r.get("task_kind", "categorical"),
                "tolerance": r.get("tolerance", 0.05), "output_name": "y"})
            if not d.get("valid"):
                reuse_issues.append("invalid downstream predictions")
                reuse_vals.append(None)
            else:
                reuse_vals.append(float(d.get("accuracy")))
        else:
            reuse_issues.append("missing downstream predictions")
            reuse_vals.append(None)
    reuse_rate = (sum(reuse_vals) / len(reuse_vals) if reuse_vals and
                  all(v is not None for v in reuse_vals) else None)
    c_families_ok = bool(cat_acc is not None and num_acc is not None and
                         len(ident_by_kind.get("categorical", [])) >= 5 and
                         len(ident_by_kind.get("numerical", []) if "numerical" in
                             ident_by_kind else ident_by_kind.get("continuous", [])) >= 5 and
                         len({r.get("seed") for r in c_ident}) >= 5)
    c_thresh_ok = bool(threshold_success is not None and
                       threshold_success >= float(t["gate_c_acquisition"][
                           "threshold_success_min"]) and thresh_family_ok)
    c_ok = bool(integrity_ok and not c_issues and not reuse_issues and c_families_ok and
                c_thresh_ok and cat_acc is not None and num_acc is not None and
                reuse_rate is not None and
                cat_acc >= float(t["gate_c_acquisition"]["categorical_min"]) and
                num_acc >= float(t["gate_c_acquisition"]["numerical_min"]) and
                reuse_rate >= float(t["gate_c_acquisition"]["downstream_reuse_min"]))
    checks["C"] = {
        "satisfied": c_ok, "issues": c_issues + reuse_issues,
        "categorical_accuracy": cat_acc, "numerical_accuracy": num_acc,
        "downstream_reuse_accuracy": reuse_rate,
        "threshold_success_rate": threshold_success,
        "threshold_by_family": {
            fam: {"n": len(v), "seeds": len({r.get("seed") for r in v}),
                  "success_rate": _mean([1.0 if acquired(r) and acc(r) >=
                                         (0.85 if r.get("task_kind") == "categorical" else 0.80)
                                         else 0.0 for r in v])}
            for fam, v in sorted(thresh_by_family.items())},
        "threshold_family_ok": thresh_family_ok,
        "identifiable_count": len(c_ident), "control_count": len(c_controls),
        "controls_abstained": sum(1 for r in c_controls if not acquired(r)),
        "comparison_only_count": len(c_other),
        "distinct_seeds": len({r.get("seed") for r in c_all}),
    }
    # ---------------- Gate D adaptive efficiency ----------------
    e_rows_all = rows("E")
    e_cold = [r for r in e_rows_all if r.get("cold_start") is True]
    by_arch_scenario: dict[tuple, dict[str, dict[str, Any]]] = {}
    for r in e_cold:
        if r.get("architecture") not in ALL_BASELINES:
            continue
        key = (r.get("benchmark_family"), r.get("scenario"), r.get("seed"))
        by_arch_scenario.setdefault(key, {})[str(r.get("architecture"))] = r
    paired_d = []
    for key, arms in by_arch_scenario.items():
        if "adaptive_m53_mesh" in arms and "original_m52_mesh" in arms:
            a = arms["adaptive_m53_mesh"]; o = arms["original_m52_mesh"]
            d_meta = 0.0
            for field in ("information_access_hash", "budget_id"):
                if a.get(field) == o.get(field) and a.get(field) is not None:
                    d_meta += 1.0
            paired_d.append({
                "key": key, "adaptive_cost": float(a.get("acquisition_seconds", 0.0)),
                "original_cost": float(o.get("acquisition_seconds", 0.0)),
                "adaptive_acc": acc(a), "original_acc": acc(o),
                "acc_diff": acc(a) - acc(o), "match_score": d_meta,
            })
    d_orig_total = sum(p["original_cost"] for p in paired_d)
    d_adap_total = sum(p["adaptive_cost"] for p in paired_d)
    d_seeds = len({p["key"][2] for p in paired_d})
    d_meta_ok = bool(paired_d) and all(p["match_score"] == 2.0 for p in paired_d)
    d_cost_reduction = 1.0 - d_adap_total / d_orig_total if d_orig_total > 0 else None
    d_acc_diff = describe_numeric([p["acc_diff"] for p in paired_d])
    d_acc_ci = paired_bootstrap_interval([p["acc_diff"] for p in paired_d]) \
        if paired_d else {"mean": None, "ci95": [None, None]}
    d_thr = t["gate_d_adaptive"]
    d_ok = bool(integrity_ok and paired_d and d_seeds >= 5 and d_meta_ok and
                d_cost_reduction is not None and
                d_cost_reduction >= float(d_thr["min_cost_reduction"]) and
                d_acc_diff["mean"] is not None and
                d_acc_diff["mean"] >= -float(d_thr["max_accuracy_degradation"]))
    checks["D"] = {
        "satisfied": d_ok, "paired_scenarios": len(paired_d),
        "distinct_seeds": d_seeds, "matched_information_budget": d_meta_ok,
        "adaptive_cumulative_acquisition_seconds": float(d_adap_total),
        "original_cumulative_acquisition_seconds": float(d_orig_total),
        "cost_reduction_fraction": d_cost_reduction,
        "accuracy_diff_adaptive_minus_original": d_acc_diff,
        "accuracy_diff_bootstrap_ci95": d_acc_ci,
        "thresholds": d_thr,
    }
    # ---------------- Gate E competitive architectural advantage ----------------
    architecture_metrics: dict[str, dict[str, Any]] = {}
    paired_rows_e: dict[tuple, dict[str, dict[str, Any]]] = {}
    for key, arms in by_arch_scenario.items():
        for arch, row in arms.items():
            paired_rows_e.setdefault((key[0], key[1], key[2]), {})[arch] = row
    warm_rows = [r for r in e_rows_all if r.get("cold_start") is False]
    warm_by_key_arch = {(r.get("benchmark_family"), r.get("scenario"), r.get("seed"),
                         str(r.get("architecture"))): r for r in warm_rows}
    # Use scenarios common to adaptive so comparisons are paired on identical tasks/seeds.
    adaptive_keys = {k for k, arms in paired_rows_e.items() if "adaptive_m53_mesh" in arms}
    e_issues = []
    access_budget_ok = True
    for key, arms in paired_rows_e.items():
        hashes = {r.get("information_access_hash") for r in arms.values()}
        budgets = {r.get("budget_id") for r in arms.values()}
        if len(hashes) != 1 or None in hashes or len(budgets) != 1 or None in budgets:
            access_budget_ok = False
            e_issues.append(f"unequal information access/budget for {key}")
    if not access_budget_ok:
        e_issues.append("unequal information access or budget across paired baselines")
    for arch in ALL_BASELINES:
        common = [k for k in sorted(adaptive_keys) if arch in paired_rows_e[k]]
        if not common:
            e_issues.append(f"missing baseline {arch}")
            continue
        cost_sum = sum(float(paired_rows_e[k][arch].get("acquisition_seconds", 0.0)) for k in common)
        accs = [acc(paired_rows_e[k][arch]) for k in common]
        adaptive_accs = [acc(paired_rows_e[k]["adaptive_m53_mesh"]) for k in common]
        diffs = [a - b for a, b in zip(adaptive_accs, accs)]
        architecture_metrics[arch] = {
            "n_paired": len(common),
            "total_acquisition_seconds": float(cost_sum),
            "median_acquisition_seconds": describe_numeric(
                [float(paired_rows_e[k][arch].get("acquisition_seconds", 0.0))
                 for k in common])["median"],
            "mean_accuracy": _mean(accs),
            "median_accuracy": describe_numeric(accs)["median"],
            "paired_accuracy_diff_adaptive_minus_baseline": describe_numeric(diffs),
            "median_storage_bytes": describe_numeric(
                [float(paired_rows_e[k][arch].get("storage_bytes", 0.0))
                 for k in common])["median"],
            "median_peak_cpu_bytes": describe_numeric(
                [float(paired_rows_e[k][arch].get("peak_cpu_bytes", 0.0))
                 for k in common])["median"],
            "warm_reuse_measured_rows": len([
                k for k in common if (k[0], k[1], k[2], arch) in warm_by_key_arch]),
            "total_warm_reuse_seconds": float(sum(
                float(warm_by_key_arch[(k[0], k[1], k[2], arch)].get("reuse_seconds", 0.0))
                for k in common if (k[0], k[1], k[2], arch) in warm_by_key_arch)),
            "median_warm_reuse_seconds": describe_numeric([
                float(warm_by_key_arch[(k[0], k[1], k[2], arch)].get("reuse_seconds", 0.0))
                for k in common if (k[0], k[1], k[2], arch) in warm_by_key_arch])["median"],
            "mean_warm_accuracy": _mean([
                acc(warm_by_key_arch[(k[0], k[1], k[2], arch)])
                for k in common if (k[0], k[1], k[2], arch) in warm_by_key_arch]),
            "mean_warm_reuse_cost_included_in_cold_comparison": False,
        }
    adaptive_metric = architecture_metrics.get("adaptive_m53_mesh")
    qualified = {}
    e_thr = t["gate_e_competitive"]
    margin = float(e_thr.get("accuracy_margin", 0.02))
    if adaptive_metric:
        for arch in CONVENTIONAL_BASELINES:
            m = architecture_metrics.get(arch)
            if not m:
                continue
            diff = m["paired_accuracy_diff_adaptive_minus_baseline"]["mean"]
            # Baseline is accuracy-qualified if its accuracy is no more than
            # ``margin`` below adaptive (diff = adaptive - baseline <= margin).
            if diff is not None and diff <= margin:
                qualified[arch] = m
    best_qualified = min(qualified.items(), key=lambda kv: kv[1]["total_acquisition_seconds"]) \
        if qualified else (None, None)
    cost_reduction_vs_qualified = None
    if adaptive_metric and best_qualified[1] and \
            best_qualified[1]["total_acquisition_seconds"] > 0:
        cost_reduction_vs_qualified = (
            1.0 - adaptive_metric["total_acquisition_seconds"] /
            best_qualified[1]["total_acquisition_seconds"])
    pareto_frontier = []
    points = [(arch, m) for arch, m in architecture_metrics.items()
              if m["mean_accuracy"] is not None]
    for arch, m in points:
        dominated = any(
            other_arch != arch and
            other["mean_accuracy"] >= m["mean_accuracy"] and
            other["total_acquisition_seconds"] <= m["total_acquisition_seconds"] and
            (other["mean_accuracy"] > m["mean_accuracy"] or
             other["total_acquisition_seconds"] < m["total_acquisition_seconds"])
            for other_arch, other in points)
        if not dominated:
            pareto_frontier.append(arch)
    adaptive_on_frontier = "adaptive_m53_mesh" in pareto_frontier
    if best_qualified[1]:
        e_ok = bool(integrity_ok and adaptive_metric and not e_issues and
                    cost_reduction_vs_qualified is not None and
                    cost_reduction_vs_qualified >= float(e_thr["min_cost_reduction"]) and
                    adaptive_on_frontier)
        e_reason = "accuracy-constrained cost reduction vs cheapest qualified baseline"
    else:
        # No baseline within accuracy margin: require Pareto dominance on both axes.
        non_adaptive_metrics = [m for a, m in architecture_metrics.items()
                                if a != "adaptive_m53_mesh"]
        if non_adaptive_metrics:
            best_acc_baseline = max(
                non_adaptive_metrics, key=lambda m: m["mean_accuracy"] or 0.0)
            cheapest_baseline = min(
                non_adaptive_metrics,
                key=lambda m: m["total_acquisition_seconds"])
            e_ok = bool(integrity_ok and adaptive_metric and not e_issues and
                        adaptive_metric["mean_accuracy"] >=
                        (best_acc_baseline["mean_accuracy"] or 0.0) + margin and
                        adaptive_metric["total_acquisition_seconds"] <=
                        cheapest_baseline["total_acquisition_seconds"] and
                        adaptive_on_frontier)
            e_reason = "no accuracy-qualified baseline; require Pareto dominance on cost and accuracy"
        else:
            e_ok = False
            e_reason = "no baseline metrics"
    checks["E"] = {
        "satisfied": bool(e_ok and access_budget_ok), "issues": e_issues,
        "equal_access_budget": access_budget_ok,
        "architecture_metrics": architecture_metrics,
        "accuracy_qualified_baselines": sorted(qualified),
        "strongest_accuracy_qualified_baseline": best_qualified[0],
        "cost_reduction_vs_qualified": cost_reduction_vs_qualified,
        "pareto_frontier": sorted(pareto_frontier),
        "adaptive_on_pareto_frontier": adaptive_on_frontier,
        "accuracy_margin": margin,
        "reason": e_reason,
        "resource_units_report": "cost=seconds, storage=bytes, memory=bytes; not mixed",
    }
    # ---------------- Gate F continual learning ----------------
    f_all = rows("F")
    f_issues = []
    f_rows = []
    for r in f_all:
        if not r.get("_derived_valid"):
            f_issues.append("invalid acquisition predictions")
            continue
        retention = r.get("retention_predictions")
        mixed = r.get("mixed_predictions")
        ret_d = _derive_mixed_rows(retention, str(r.get("task_kind", "categorical")),
                                   float(r.get("tolerance", 0.05))) \
            if isinstance(retention, list) and retention else \
            {"valid": False, "accuracy": None, "issues": ["missing retention"]}
        mix_d = _derive_mixed_rows(mixed, str(r.get("task_kind", "categorical")),
                                   float(r.get("tolerance", 0.05))) \
            if isinstance(mixed, list) and mixed else \
            {"valid": False, "accuracy": None, "issues": ["missing mixed"]}
        if not ret_d["valid"]:
            f_issues.extend(ret_d["issues"])
        if not mix_d["valid"]:
            f_issues.extend(mix_d["issues"])
        dup = r.get("duplicates_created")
        dup_ok = isinstance(dup, int) and not isinstance(dup, bool) and dup == 0
        if not dup_ok:
            f_issues.append("duplicates_created not zero")
        f_rows.append({"record": r, "acq": acc(r),
                       "retention": ret_d.get("accuracy"),
                       "mixed": mix_d.get("accuracy"), "dup_ok": dup_ok})
    f_ok_rows = [r for r in f_rows if r["retention"] is not None and
                 r["mixed"] is not None] if integrity_ok else []
    f_acq = _mean([r["acq"] for r in f_ok_rows])
    f_ret = _mean([r["retention"] for r in f_ok_rows])
    f_mix = _mean([r["mixed"] for r in f_ok_rows])
    f_families = {str(r["record"].get("benchmark_family")) for r in f_ok_rows}
    f_seeds = {r["record"].get("seed") for r in f_ok_rows}
    f_thr = t["gate_f_continual"]
    f_ok = bool(integrity_ok and not f_issues and
                len(f_ok_rows) >= int(f_thr["min_opportunities"]) and
                len(f_families) >= 2 and len(f_seeds) >= 5 and
                f_acq is not None and f_acq >= float(f_thr["acquisition_min"]) and
                f_ret is not None and (1.0 - f_ret) <= float(f_thr["degradation_max"]) and
                f_mix is not None and f_mix >= float(f_thr["mixed_min"]) and
                all(r["dup_ok"] for r in f_ok_rows))
    checks["F"] = {
        "satisfied": f_ok, "issues": f_issues[:20],
        "n_opportunities": len(f_ok_rows), "families": sorted(f_families),
        "distinct_seeds": len(f_seeds),
        "acquisition_accuracy": f_acq, "retention_accuracy": f_ret,
        "degradation": None if f_ret is None else 1.0 - f_ret,
        "mixed_accuracy": f_mix,
        "duplicates_zero": bool(f_ok_rows) and all(r["dup_ok"] for r in f_ok_rows),
    }
    # ---------------- Gate G reuse benefit / ablations ----------------
    g_rows = rows("G")
    g_by_arch: dict[str, dict[tuple, dict[str, Any]]] = {}
    for r in g_rows:
        arch = str(r.get("ablation_name", r.get("architecture", "")))
        key = (r.get("seed"), r.get("scenario"))
        g_by_arch.setdefault(arch, {})[key] = r
    full_rows = g_by_arch.get("full_adaptive_m53", {})
    g_issues = []
    behavior_changed = {}
    for label in ("no_persistent_memory", "no_concept_retrieval", "no_related_adaptation",
                  "no_compositional_reuse", "no_symbolic_discovery",
                  "no_neural_fallback", "no_uncertainty_abstention",
                  "no_progressive_budget_allocation"):
        ab_rows = g_by_arch.get(label, {})
        diff = 0
        for key, ab in ab_rows.items():
            full = full_rows.get(key)
            if full is None:
                continue
            if (ab.get("decision"), ab.get("model_family"),
                    tuple(ab.get("stages_executed") or [])) != (
                    full.get("decision"), full.get("model_family"),
                    tuple(full.get("stages_executed") or [])):
                diff += 1
        behavior_changed[label] = diff
        if diff < 1:
            g_issues.append(f"ablation {label} did not change behavior")
    # Reuse cost benefit on related/composition/context tasks.
    reuse_ablation_results = {}
    reuse_benefiting = 0
    related_roles = {"related", "composition", "context"}
    full_reuse_cost = 0.0
    full_reuse_acc = []
    reuse_decisions = 0
    for key, r in full_rows.items():
        if r.get("ablation_role") in related_roles:
            full_reuse_cost += float(r.get("acquisition_seconds", 0.0))
            full_reuse_acc.append(acc(r))
            if (r.get("decision") in ("REUSE", "ADAPT", "COMPOSE") or
                    str(r.get("model_family") or "").startswith(
                        ("adapted", "composed", "threshold_symbolic"))):
                reuse_decisions += 1
    for label in ("no_persistent_memory", "no_concept_retrieval",
                  "no_related_adaptation", "no_compositional_reuse"):
        ab_rows = g_by_arch.get(label, {})
        ab_cost = 0.0
        ab_acc = []
        compare_roles = {"composition"} if label == "no_compositional_reuse" else related_roles
        for key, r in ab_rows.items():
            if r.get("ablation_role") in compare_roles:
                ab_cost += float(r.get("acquisition_seconds", 0.0))
                ab_acc.append(acc(r))
        full_for_compare = 0.0
        full_acc_compare = []
        for key, r in full_rows.items():
            if r.get("ablation_role") in compare_roles:
                full_for_compare += float(r.get("acquisition_seconds", 0.0))
                full_acc_compare.append(acc(r))
        reduction = (1.0 - full_for_compare / max(1e-9, ab_cost)) if ab_cost > 0 else None
        acc_diff = (_mean(full_acc_compare) - _mean(ab_acc)) if ab_acc and full_acc_compare else None
        benefited = bool(reduction is not None and acc_diff is not None and
                         reduction >= float(t["gate_g_reuse"]["min_cost_reduction"]) and
                         acc_diff >= -float(t["gate_g_reuse"]["max_accuracy_degradation"]))
        if benefited:
            reuse_benefiting += 1
        reuse_ablation_results[label] = {
            "full_related_seconds": float(full_for_compare),
            "ablation_related_seconds": float(ab_cost),
            "cost_reduction_fraction": reduction,
            "accuracy_diff": acc_diff, "benefited": benefited,
        }
    # Neural fallback contribution on neural role.
    neural_full = [acc(r) for r in full_rows.values() if r.get("ablation_role") == "neural"]
    neural_none = [acc(r) for r in g_by_arch.get("no_neural_fallback", {}).values()
                   if r.get("ablation_role") == "neural"]
    neural_contribution = (_mean(neural_full) - _mean(neural_none)) \
        if neural_full and neural_none else None
    # Abstention contribution on control_abstain role.
    full_control_promotions = sum(1 for r in full_rows.values()
                                  if r.get("ablation_role") == "control_abstain" and
                                  r.get("accepted") is True)
    no_abstain_promotions = sum(
        1 for r in g_by_arch.get("no_uncertainty_abstention", {}).values()
        if r.get("ablation_role") == "control_abstain" and r.get("accepted") is True)
    g_ok = bool(integrity_ok and full_rows and not g_issues and reuse_decisions > 0 and
                reuse_benefiting >= int(t["gate_g_reuse"].get(
                    "min_reuse_ablations_benefiting", 3)) and
                neural_contribution is not None and neural_contribution >= float(
                    t["gate_g_reuse"].get("min_neural_accuracy_gain", 0.20)) and
                full_control_promotions == 0 and no_abstain_promotions > 0)
    checks["G"] = {
        "satisfied": g_ok, "issues": g_issues,
        "full_rows": len(full_rows), "reuse_or_adapt_or_compose_decisions": reuse_decisions,
        "behavior_changed_counts": behavior_changed,
        "reuse_ablation_results": reuse_ablation_results,
        "reuse_ablations_benefiting": reuse_benefiting,
        "neural_fallback_accuracy_gain": neural_contribution,
        "full_control_promotions": full_control_promotions,
        "no_abstention_control_promotions": no_abstain_promotions,
        "ablation_architectures": sorted(g_by_arch),
    }
    # ---------------- Gate H abstention and promotion ----------------
    h_rows = rows("H")
    q_rows = [r for r in h_rows if r.get("quarantine_event") is not None]
    p_rows = [r for r in h_rows if r.get("quarantine_event") is None]
    h_issues = []
    quarantine_ok = False
    quarantine_details = []
    for row in q_rows:
        ev = row.get("quarantine_event")
        ref = ev.get("artifact") if isinstance(ev, Mapping) else None
        path = Path(str(ref or "")); path = path if path.is_absolute() else root / path
        if ref not in (row.get("artifact_hashes") or {}) or not path.exists() or \
                sha256_file(path) != row["artifact_hashes"].get(ref):
            h_issues.append("quarantine log invalid"); continue
        try:
            log = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            h_issues.append("quarantine log unreadable"); continue
        preds = row.get("predictions") or []
        pv = preds[0].get("predicted") if preds else None
        ov = preds[0].get("observed") if preds else None
        passed = bool(
            pv != ov and log.get("status_before") == "ACTIVE" and
            log.get("status_after") == "QUARANTINED" and
            log.get("rollback_restored") is True and
            log.get("observation_source") == "external" and
            log.get("duplicate_control_rejected") is True and
            isinstance(log.get("observation_sequence"), int) and
            isinstance(log.get("promotion_sequence"), int) and
            log.get("observation_sequence") > log.get("promotion_sequence") and
            log.get("controller_quarantine_decision") == "QUARANTINE")
        quarantine_details.append({"passed": passed})
        if passed:
            quarantine_ok = True
        else:
            h_issues.append("quarantine log failed verification")
    if not q_rows:
        h_issues.append("missing real quarantine/rollback record")
    promoted_rows = [r for r in p_rows if r.get("promoted") is True]
    false_rows = []
    for r in p_rows:
        if r.get("promoted") is not True:
            continue
        expected_abstain = r.get("identifiable") is False or \
            r.get("expected_behavior") == "abstain"
        threshold_acc = 0.85 if r.get("task_kind") == "categorical" else 0.80
        if not r.get("_derived_valid"):
            false_rows.append(r)
        elif expected_abstain or acc(r) < threshold_acc:
            false_rows.append(r)
    fpr = len(false_rows) / len(promoted_rows) if promoted_rows else None
    false_binary = [r in false_rows for r in promoted_rows]
    false_interval = summarize_binary(false_binary) if promoted_rows else None
    controls = [r for r in p_rows if r.get("identifiable") is False or
                r.get("expected_behavior") == "abstain"]
    controls_abstained = sum(1 for r in controls if r.get("promoted") is not True)
    control_rate = controls_abstained / len(controls) if controls else None
    h_thr = t["gate_h_promotion"]
    bound_supported = bool(false_interval is not None and
                           false_interval["exact_binomial_95"][1] <= float(
                               h_thr.get("confidence_upper_max", 0.05)))
    h_ok = bool(integrity_ok and not h_issues and quarantine_ok and promoted_rows and
                fpr is not None and fpr <= float(h_thr["false_promotion_rate_max"]) and
                bound_supported and controls and
                control_rate is not None and control_rate >= float(
                    h_thr.get("min_abstention_rate", 0.95)) and
                len({r.get("seed") for r in p_rows}) >= 5)
    checks["H"] = {
        "satisfied": h_ok, "issues": h_issues,
        "promoted": len(promoted_rows), "false_promotions": len(false_rows),
        "false_promotion_rate": fpr,
        "false_promotion_interval": false_interval,
        "statistical_bound_support_upper_le_5pct": bound_supported,
        "controls_total": len(controls), "controls_abstained": controls_abstained,
        "appropriate_abstention_rate": control_rate,
        "quarantine_demonstrated": quarantine_ok,
        "quarantine_details": quarantine_details,
        "false_rejections_reported": sum(
            1 for r in p_rows if r.get("identifiable", True) and
            r.get("promoted") is not True and r.get("_derived_valid") and
            acc(r) >= (0.85 if r.get("task_kind") == "categorical" else 0.80)),
    }
    # ---------------- Gate I composition (MeshConcept own accuracy) ----------------
    i_all = rows("I")
    i_adaptive = [r for r in i_all if r.get("architecture") == "adaptive_m53_mesh"]
    i_issues = []
    i_valid = []
    for r in i_adaptive:
        if not r.get("_derived_valid"):
            i_issues.append("invalid composition predictions"); continue
        train_keys = set(r.get("train_input_keys") or [])
        test_keys = set(r.get("test_input_keys") or [])
        if not test_keys or (train_keys & test_keys):
            i_issues.append("unseen composition keys overlap")
        ref = r.get("accepted_model_artifact")
        if not isinstance(ref, str) or ref not in (r.get("artifact_hashes") or {}):
            i_issues.append("missing composition model artifact")
        i_valid.append(r)
    i_acc = _mean([acc(r) for r in i_valid])
    i_families = {str(r.get("benchmark_family")) for r in i_valid}
    i_seeds = {r.get("seed") for r in i_valid}
    depths = {r.get("depth") for r in i_valid if r.get("depth") is not None}
    role_perm = any(r.get("role_permutation") is True for r in i_valid)
    per_arch: dict[str, dict[str, Any]] = {}
    for r in i_all:
        arch = str(r.get("architecture"))
        bucket = per_arch.setdefault(arch, {"n": 0, "accuracies": []})
        bucket["n"] += 1; bucket["accuracies"].append(acc(r))
    for arch, b in per_arch.items():
        b["mean_accuracy"] = _mean(b.pop("accuracies"))
    i_ok = bool(integrity_ok and not i_issues and len(i_valid) >= 5 and
                len(i_families) >= 2 and len(i_seeds) >= 5 and
                {1, 3, 5, 10, 20} <= depths and role_perm and len(per_arch) >= 2 and
                i_acc is not None and
                i_acc >= float(t["gate_i_composition"]["min_accuracy"]))
    checks["I"] = {
        "satisfied": i_ok, "issues": i_issues, "n_adaptive": len(i_valid),
        "families": sorted(i_families), "distinct_seeds": len(i_seeds),
        "depths_present": sorted(d for d in depths if isinstance(d, int)),
        "role_permutation_present": role_perm,
        "adaptive_own_accuracy": i_acc,
        "per_architecture": per_arch,
    }
    # ---------------- Gate J external verification ----------------
    j_all = rows("J")
    j_pred = [r for r in j_all if r.get("record_type") == "prediction"]
    j_plan = [r for r in j_all if r.get("record_type") == "planning_attempt"]
    j_ctrl = [r for r in j_all if r.get("record_type") == "negative_control"]
    j_issues = []
    pred_ok_rows = [r for r in j_pred if r.get("_derived_valid")]
    pred_acc = _mean([acc(r) for r in pred_ok_rows])
    pred_families = {str(r.get("benchmark_family")) for r in pred_ok_rows}
    pred_seeds = {r.get("seed") for r in pred_ok_rows}
    j_outcome_counts = {"success": 0, "failed_external": 0, "invalid_plan": 0,
                        "failed_no_plan": 0, "appropriate_abstention": 0,
                        "internal_success_external_failure": 0}
    eligible_attempts = 0
    success_attempts = 0
    observed_plan_categories = set()
    for r in j_plan:
        expected = str(r.get("task_expected", ""))
        observed_plan_categories.add(expected)
        eligible = expected in ("solvable", "requires_collision", "changing_conditions")
        if bool(r.get("eligible_for_planning")) != eligible:
            j_issues.append("eligibility metadata mismatch")
        plan_attempted = bool(r.get("plan_attempted"))
        plan_ref = r.get("planning_log")
        log_verified = None
        if plan_attempted:
            if not isinstance(plan_ref, Mapping) or not plan_ref.get("artifact"):
                j_issues.append("missing planning log")
                j_outcome_counts["invalid_plan"] += 1
                if eligible:
                    eligible_attempts += 1
                continue
            relative = str(plan_ref["artifact"])
            path = Path(relative) if Path(relative).is_absolute() else root / relative
            if relative not in (r.get("artifact_hashes") or {}) or not path.exists() or \
                    sha256_file(path) != (r.get("artifact_hashes") or {}).get(relative):
                j_issues.append("planning log hash invalid")
                j_outcome_counts["invalid_plan"] += 1
                if eligible:
                    eligible_attempts += 1
                continue
            try:
                log = json.loads(path.read_text(encoding="utf-8-sig"))
                log_verified = _verify_plan_log(log)
            except Exception:
                j_issues.append("planning log unreadable")
                log_verified = {"valid": False}
            if not log_verified.get("valid"):
                j_issues.append("planning log failed independent verification")
                j_outcome_counts["invalid_plan"] += 1
                if eligible:
                    eligible_attempts += 1
                continue
            actual_goal = log_verified.get("goal_reached_in_log")
            internal_success = bool(r.get("internal_predicted_goal_reached"))
            if actual_goal:
                j_outcome_counts["success"] += 1
                if eligible:
                    success_attempts += 1
            else:
                if internal_success:
                    j_outcome_counts["internal_success_external_failure"] += 1
                    j_outcome_counts["failed_external"] += 1
                else:
                    j_outcome_counts["failed_external"] += 1
            if eligible:
                eligible_attempts += 1
        else:
            if expected in ("unreachable", "resource_constrained"):
                j_outcome_counts["appropriate_abstention"] += 1
            else:
                j_outcome_counts["failed_no_plan"] += 1
                if eligible:
                    eligible_attempts += 1
    plan_success_rate = (success_attempts / eligible_attempts) if eligible_attempts else None
    required_controls = {"invalid_action", "wrong_prediction", "unreachable_goal",
                         "unexpected_change"}
    control_types = set()
    controls_ok = True
    for r in j_ctrl:
        ctype = str(r.get("control_type", ""))
        control_types.add(ctype)
        if r.get("designated_before_execution") is not True or \
                r.get("negative_control") is not True:
            controls_ok = False
            j_issues.append("negative control not pre-designated")
        log = r.get("control_evidence")
        if not isinstance(log, Mapping):
            controls_ok = False; continue
        if ctype == "invalid_action":
            ok = bool(log.get("action") not in (log.get("legal_actions") or []) and
                      log.get("rejected") is True and log.get("error_seen") is True)
        elif ctype == "wrong_prediction":
            d = _derive_predictions(r)
            acc_val = d.get("accuracy")
            ok = bool(d.get("valid") and acc_val is not None and float(acc_val) < 1.0)
        elif ctype == "unreachable_goal":
            ok = bool(log.get("plan_found") is False and
                      log.get("goal_reachable") is False and
                      log.get("task_expected") == "unreachable")
        elif ctype == "unexpected_change":
            terminal = log.get("terminal_state") or {}
            goal = log.get("goal") or []
            ok = bool(log.get("perturbation_applied") is True and len(goal) == 2 and
                      not (abs(float(terminal.get("x", 1e9)) - float(goal[0])) <= 0.5 and
                           abs(float(terminal.get("v", 1e9)) - float(goal[1])) <= 0.5))
        else:
            ok = False
        if not ok:
            controls_ok = False
            j_issues.append(f"negative control failed: {ctype}")
    j_thr = t["gate_j_external"]
    required_planning_categories = {"solvable", "requires_collision",
                                    "changing_conditions", "unreachable",
                                    "resource_constrained"}
    if not required_planning_categories <= observed_plan_categories:
        j_issues.append("missing planning attempt category (selective omission?)")
    j_ok = bool(integrity_ok and not j_issues and pred_ok_rows and pred_acc is not None and
                pred_acc >= float(j_thr["prediction_accuracy_min"]) and
                len(pred_families) >= 2 and len(pred_seeds) >= 5 and
                eligible_attempts > 0 and success_attempts >= 0 and
                plan_success_rate is not None and
                plan_success_rate >= float(j_thr["plan_success_min"]) and
                required_controls <= control_types and controls_ok and
                required_planning_categories <= observed_plan_categories)
    checks["J"] = {
        "satisfied": j_ok, "issues": j_issues,
        "prediction_accuracy": pred_acc,
        "prediction_families": sorted(pred_families),
        "prediction_seeds": len(pred_seeds),
        "eligible_planning_attempts": eligible_attempts,
        "successful_external_executions": success_attempts,
        "failed_external_executions": j_outcome_counts["failed_external"],
        "internal_success_external_failure":
            j_outcome_counts["internal_success_external_failure"],
        "invalid_plans": j_outcome_counts["invalid_plan"],
        "failed_no_plan": j_outcome_counts["failed_no_plan"],
        "unreachable_goal_or_resource_abstentions":
            j_outcome_counts["appropriate_abstention"],
        "plan_success_rate_all_eligible_attempts": plan_success_rate,
        "control_types": sorted(control_types),
        "controls_designated_before_execution": controls_ok,
        "planning_categories_observed": sorted(observed_plan_categories),
        "outcome_counts": j_outcome_counts,
    }
    # ---------------- Gate K regression ----------------
    k_rows = rows("K")
    k_details = []
    for r in k_rows:
        metric = r.get("claim_metric")
        derived = _derive_predictions(r) if r.get("predictions") else {"valid": False}
        if r.get("claim_metric_from_predictions"):
            metric = derived.get("accuracy") if derived.get("valid") else None
        if r.get("blocked") is True or metric is None:
            cls = "BLOCKED"
        else:
            verified = r.get("verified_threshold"); qualified = r.get("qualified_threshold")
            if verified is None or qualified is None:
                cls = "BLOCKED"
            elif float(metric) >= float(verified):
                cls = "VERIFIED"
            elif float(metric) >= float(qualified):
                cls = "QUALIFIED"
            else:
                cls = "INVALIDATED"
        k_details.append({"milestone": r.get("milestone"),
                          "claim_id": r.get("claim_id"), "metric": metric,
                          "classification": cls})
    present = {str(d["milestone"]) for d in k_details}
    hist_ok = bool(integrity_ok and {"M2.3", "M3", "M4", "M5"} <= present and
                   k_details and all(d["classification"] in ("VERIFIED", "QUALIFIED")
                                     for d in k_details) and
                   any(d["milestone"] == "M5" and d["classification"] == "VERIFIED"
                       for d in k_details))
    # Neural contribution regression from E rows on families B and C.
    neural_family_diffs = {}
    families_e = sorted({str(k[0]) for k in adaptive_keys})
    for fam in families_e:
        diffs = []
        for k in sorted(adaptive_keys):
            if str(k[0]) != fam:
                continue
            arms = paired_rows_e[k]
            if "independent_neural_matched" in arms and "symbolic_cached" in arms:
                diffs.append(acc(arms["independent_neural_matched"]) -
                             acc(arms["symbolic_cached"]))
        if len(diffs) >= 5:
            stats = describe_numeric(diffs)
            ci = paired_bootstrap_interval(diffs)
            neural_family_diffs[fam] = {
                "mean_diff": stats["mean"], "ci95": ci["ci95"], "n": len(diffs),
                "supported": bool(stats["mean"] is not None and stats["mean"] >=
                                  float(t["gate_k_regression"].get(
                                      "min_neural_advantage", 0.05)) and
                                  ci["ci95"][0] is not None and ci["ci95"][0] > 0)}
    neural_supported_families = sum(1 for v in neural_family_diffs.values()
                                    if v["supported"])
    neural_regression_ok = neural_supported_families >= int(
        t["gate_k_regression"].get("min_neural_families", 2))
    retention_regression_ok = bool(f_ok or (f_ret is not None and f_ret >= 0.98 and
                                            f_mix is not None and f_mix >= 0.85))
    quarantine_regression_ok = bool(quarantine_ok)
    k_ok = bool(integrity_ok and hist_ok and neural_regression_ok and
                retention_regression_ok and quarantine_regression_ok)
    checks["K"] = {
        "satisfied": k_ok,
        "status": "PASSED" if k_ok else (
            "BLOCKED" if any(d["classification"] == "BLOCKED" for d in k_details)
            else "REGRESSION_OR_INCOMPLETE"),
        "historical_records": k_details,
        "historical_ok": hist_ok,
        "neural_regression_families": neural_family_diffs,
        "neural_regression_ok": neural_regression_ok,
        "retention_regression_ok": retention_regression_ok,
        "quarantine_regression_ok": quarantine_regression_ok,
        "record_issues": record_issues[:20],
    }
    gate_status = {f"gate_{k.lower()}": bool(v["satisfied"]) for k, v in checks.items()}
    return {
        "schema_version": "meshconcept-m53-evaluator-v1",
        "gate_status": gate_status, "gate_checks": checks,
        "record_issues": record_issues,
        "integrity_ok": integrity_ok,
        "all_passed": all(gate_status.values()),
        "decision": ("ELIGIBLE_FOR_REVIEW" if all(gate_status.values())
                     else "INCONCLUSIVE_OR_REJECTED"),
        "note": ("M5.3 corrected independent evaluator derives gates from unique validated "
                 "raw records, hashed artifacts/logs, committed predictions and measured costs; "
                 "does not use self-reported PASS flags."),
    }


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: python -m seedcode.meshconcept.m53.independent_evaluator "
                         "RAW_JSON PROTOCOL_JSON ARTIFACT_ROOT")
    raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    protocol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(raw, protocol, sys.argv[3]), indent=2))


if __name__ == "__main__":
    main()
