"""M4 research orchestration: development screening, audit, confirmation, artifacts, resume."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.core.runtime import get_device
from seedcode.meshconcept.experiments.benchmark import collect_environment
from seedcode.meshconcept.m21.common import (
    ResourceBudget, ResourceTracker, StageCache, fingerprint_mapping, read_json, write_json,
)
from seedcode.meshconcept.m21.plots import bar_chart, line_chart
from seedcode.meshconcept.m4 import audit as AUDIT
from seedcode.meshconcept.m4 import benchmarks as BENCH
from seedcode.meshconcept.m4 import experiments as EXP
from seedcode.meshconcept.m4 import protocol as P4
from seedcode.meshconcept.m4 import report as R4

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M4_PROTOCOL = ROOT / "configs" / "meshconcept" / "m4_protocol_v1.json"


def _printer(verbose: bool = True):
    if not verbose:
        return lambda message: None
    return lambda message: print(f"[mesh-m4] {message}", flush=True)


def _smoke_protocol() -> dict[str, Any]:
    from dataclasses import replace
    smoke_counts = P4._smoke_stage_counts(P4.DEFAULT_STAGE_COUNTS)
    prot = P4.create_m4_protocol(stage_counts=smoke_counts, smoke=True,
                                 resource_budget={"max_hours": 0.5})
    prot = replace(prot, protocol_id="meshconcept-m4-smoke", protocol_sha256="")
    prot = replace(prot, protocol_sha256=P4.compute_m4_protocol_sha256(prot))
    return prot.to_dict()


def _merge_case_lists(stage_outputs: Sequence[Mapping[str, Any]], key: str
                      ) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for out in stage_outputs:
        merged.extend(copy.deepcopy(list(out.get(key, []) or [])))
    return merged


def _merge_accounting_totals(stage_outputs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    total: dict[str, int] = {}
    for out in stage_outputs:
        if not isinstance(out, Mapping):
            continue
        for key, value in (out.get("accounting", {}) or {}).items():
            if isinstance(value, (int, np.integer)):
                total[str(key)] = int(total.get(str(key), 0)) + int(value)
    return total


def _run_development(output_dir: Path, protocol: Mapping[str, Any], *,
                     tracker: ResourceTracker | None = None, smoke: bool = False
                     ) -> dict[str, Any]:
    cfg = protocol["stage_counts"].get("gate_d_selection", {})
    comparison = BENCH.run_experiment_selection_comparison(
        n_tasks=int(cfg.get("n_tasks", 16)), budget=int(cfg.get("budget", 20)),
        seed=int(protocol["seeds"][0]))
    policies = comparison.get("policies", {}) or {}
    ranked = []
    for name, stats in policies.items():
        success = R4._mean((stats or {}).get("success_rate"))
        exp = R4._mean((stats or {}).get("experiments"))
        if success is None or exp is None:
            continue
        ranked.append((float(success), -float(exp), name, float(exp)))
    selected = "adaptive"
    if ranked:
        max_success = max(item[0] for item in ranked)
        eligible = [item for item in ranked if item[0] >= max_success - 0.02]
        eligible.sort(key=lambda item: (item[3], 0 if item[2] == "adaptive" else 1))
        best = eligible[0]
        # Composite adaptive is selected when its success is within 2% of the best and
        # its experiment count is within 10% of the most efficient eligible policy.
        adaptive_item = next((item for item in ranked if item[2] == "adaptive"), None)
        if adaptive_item is not None and adaptive_item[0] >= max_success - 0.02 and \
                adaptive_item[3] <= best[3] * 1.10 + 0.25:
            selected = "adaptive"
        else:
            selected = str(best[2])
    selection = {
        "schema_version": "meshconcept-m4-development-selection-v1",
        "selected_primary_policy": selected,
        "selection_rule": "maximise discovery success; among eligible policies minimise "
                          "mean experiments with preference for composite adaptive within "
                          "stability tolerance",
        "selection_policy_comparison": comparison,
        "selected_thresholds": copy.deepcopy(protocol["thresholds"]),
        "notes": "Development screening uses the development seed family only; thresholds "
                 "are frozen from this selection before audit/confirmation.",
    }
    write_json(output_dir / "development_selection.json", EXP.jsonable(selection))
    return selection


def _run_audit(output_dir: Path, protocol: Mapping[str, Any], *, device: torch.device,
               tracker: ResourceTracker, progress, smoke: bool, force: bool
               ) -> dict[str, Any]:
    cache = StageCache(output_dir, force=force)
    rel = "stages/audit.json"
    key = fingerprint_mapping({"stage": "m4_audit",
                               "protocol_sha": protocol.get("protocol_sha256"),
                               "smoke": bool(smoke)})
    if cache.is_complete("audit", rel, key):
        progress("audit: cached")
        return read_json(output_dir / rel)
    progress("audit: running...")
    audit: dict[str, Any] = {"stage": "audit", "split": "audit",
                             "protocol_sha256": protocol.get("protocol_sha256")}
    # Stage A/isolation sanity.
    stage_a_key = fingerprint_mapping({"stage": "m4_stage_a",
                                       "protocol_sha": protocol.get("protocol_sha256"),
                                       "smoke": bool(smoke)})
    if cache.is_complete("stage_a", "stages/stage_a.json", stage_a_key):
        stage_a = read_json(output_dir / "stages" / "stage_a.json")
    else:
        with tracker.stage("m4_stage_a_audit"):
            stage_a = EXP.run_stage_a(output_dir, protocol, device=str(device),
                                      tracker=tracker, smoke=smoke)
        write_json(output_dir / "stages" / "stage_a.json", stage_a)
        cache.mark("stage_a", "stages/stage_a.json", stage_a_key)
    audit["stage_a_gate_checks"] = stage_a.get("gate_checks", {})
    audit["isolation_audit"] = AUDIT.run_isolation_audit(protocol)
    # Compact audit scenario checks from the separate audit seed family.
    audit_suite = protocol["fingerprints"]["splits"]["audit"]["suite_seeds"]
    checks: dict[str, Any] = {}
    samples = []
    for environment in ("categorical", "numerical", "physics"):
        profile_map = audit_suite["gate_c"].get(environment, {})
        for profile, seeds in list(profile_map.items())[:1]:
            seed = int(seeds[0])
            with tracker.stage(f"m4_audit_{environment}_{profile}"):
                result = EXP.execute_scenario(
                    environment, seed, protocol=protocol, policy="adaptive",
                    tracker=tracker)
            score = BENCH.score_result(result, environment, seed)
            samples.append({"environment": environment, "profile": profile,
                            "seed": seed, "score": score,
                            "result_compact": EXP.strip_result(result)})
            checks[f"{environment}_{profile}"] = bool(score["discovery_success"])
    diagnosis_samples = []
    for case_kind in ("known_solvable", "genuine_unexplained"):
        env_map = audit_suite["gate_b"].get(case_kind, {})
        for environment, profile_map in list(env_map.items())[:1]:
            for profile, seeds in list(profile_map.items())[:1]:
                seed = int(seeds[0])
                brief = BENCH.build_diagnosis_brief(environment, seed, case_kind)
                prior = (EXP.Hypothesis(spec=copy.deepcopy(brief["prior_spec"]))
                         if brief.get("prior_spec") else None)
                with tracker.stage(f"m4_audit_diag_{case_kind}_{environment}"):
                    result = EXP.execute_scenario(
                        environment, seed, protocol=protocol, policy="adaptive",
                        prior_hypotheses=[prior] if prior is not None else [],
                        tracker=tracker)
                predicted = BENCH.classify_diagnosis(result, brief.get("prior_spec"))
                diagnosis_samples.append({
                    "case_kind": case_kind, "environment": environment,
                    "seed": seed, "expected": brief["expected_diagnosis"],
                    "predicted": predicted,
                    "correct": predicted == brief["expected_diagnosis"]})
                checks[f"diagnosis_{case_kind}_{environment}"] = bool(
                    predicted == brief["expected_diagnosis"])
    audit["scenario_samples"] = samples
    audit["diagnosis_samples"] = diagnosis_samples
    audit["integrity_checks"] = checks
    audit["all_integrity_checks_passed"] = (
        bool(stage_a.get("gate_checks") and all(stage_a["gate_checks"].values())) and
        bool(audit["isolation_audit"].get("all_checks_passed")) and
        all(checks.values()))
    write_json(output_dir / rel, EXP.jsonable(audit))
    cache.mark("audit", rel, key)
    return audit


def _cached_stage(cache: StageCache, output_dir: Path, name: str, rel: str, key: str,
                  fn, tracker: ResourceTracker | None, progress,
                  stage_label: str | None = None):
    if cache.is_complete(name, rel, key):
        progress(f"{name}: cached")
        return read_json(output_dir / rel)
    progress(f"{name}: running...")
    if tracker is not None:
        with tracker.stage(stage_label or f"m4_{name}"):
            value = fn()
    else:
        value = fn()
    write_json(output_dir / rel, EXP.jsonable(value))
    cache.mark(name, rel, key)
    return value


def _aggregate_confirmation(split_outputs: dict[str, dict[str, Any]],
                            protocol: Mapping[str, Any]) -> dict[str, Any]:
    b_outs = [split_outputs[s]["stage_b"] for s in split_outputs]
    c_outs = [split_outputs[s]["stage_c"] for s in split_outputs]
    d_outs = [split_outputs[s]["stage_d"] for s in split_outputs]
    f_outs = [split_outputs[s]["stage_f"] for s in split_outputs]
    g_outs = [split_outputs[s]["stage_g"] for s in split_outputs]
    h_outs = [split_outputs[s]["stage_h"] for s in split_outputs]

    stage_b = {
        "stage": "stage_b_diagnosis",
        "cases": _merge_case_lists(b_outs, "cases"),
    }
    stage_b["metrics"] = BENCH.compute_diagnosis_metrics(stage_b["cases"])
    stage_c = {
        "stage": "stage_c_discovery",
        "records": _merge_case_lists(c_outs, "records"),
        "selection_policy_comparison": copy.deepcopy(
            c_outs[0].get("selection_policy_comparison", {})),
        "discovery_policy_contrast": _merge_case_lists(
            c_outs, "discovery_policy_contrast"),
    }
    stage_c["dependency_summary"] = EXP._dependency_summary_from_records(stage_c)
    stage_d = {
        "stage": "stage_d_dependency_permutation",
        "permutation_records": _merge_case_lists(d_outs, "permutation_records"),
        "dependency_summary": stage_c["dependency_summary"],
    }
    stage_d["permutation_summary"] = {
        "n": len(stage_d["permutation_records"]),
        "predictive_success_after_variable_permutation": (
            float(np.mean([r["score"]["discovery_success"]
                           for r in stage_d["permutation_records"]]))
            if stage_d["permutation_records"] else None),
    }
    memory_life = copy.deepcopy(f_outs[0].get("memory_lifecycle", {}))
    resume = copy.deepcopy(f_outs[0].get("resume", {}))
    wrong_rej_cases = []
    for out in f_outs:
        wrong_rej_cases.extend(out.get("wrong_rejection", {}).get("cases", []) or [])
    wrong_rej_checks = {
        "true_hypotheses_pass": all(r.get("true_hypothesis_passed") for r in
                                    wrong_rej_cases) if wrong_rej_cases else False,
        "wrong_hypotheses_rejected": all(r.get("wrong_rejected") for r in
                                         wrong_rej_cases) if wrong_rej_cases else False,
        "independent_verification_required": True,
    }
    stage_f = {
        "stage": "stage_f_validation_memory",
        "abstention_cases": _merge_case_lists(f_outs, "abstention_cases"),
        "memory_lifecycle": memory_life,
        "resume": resume,
        "wrong_rejection": {
            "cases": wrong_rej_cases, "checks": wrong_rej_checks,
            "all_checks_passed": all(wrong_rej_checks.values())},
    }
    stage_g = {
        "stage": "stage_g_knowledge_reuse",
        "pair_records": _merge_case_lists(g_outs, "pair_records"),
    }
    # Recompute aggregate reuse summary.
    pairs = stage_g["pair_records"]
    if pairs:
        scratch_mean = float(np.mean([p["variants"]["scratch"]["experiments_total"]
                                      for p in pairs]))
        related_mean = float(np.mean([
            p["variants"]["related_concept_init"]["experiments_total"] for p in pairs]))
        summary = {
            "n_pairs": len(pairs),
            "scratch_mean_experiments": scratch_mean,
            "related_mean_experiments": related_mean,
            "related_reduction_vs_scratch": float(1.0 - related_mean /
                                                  max(1.0, scratch_mean)),
        }
    else:
        summary = {"n_pairs": 0}
    stage_g["summary"] = summary
    stage_g["frozen_checkpoint_integrity"] = copy.deepcopy(
        g_outs[0].get("frozen_checkpoint_integrity", {}))
    stage_h = {
        "stage": "stage_h_open_ended",
        "episodes": _merge_case_lists(h_outs, "episodes"),
    }
    return {
        "stage_b": stage_b, "stage_c": stage_c, "stage_d": stage_d,
        "stage_f": stage_f, "stage_g": stage_g, "stage_h": stage_h,
    }


def _build_plots(output_dir: Path, combined: Mapping[str, Any],
                 gate_results: Mapping[str, Any]) -> list[str]:
    plots_dir = output_dir / "plots"; plots_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    selection = gate_results["gates"]["gate_d_experiment_efficiency"]
    policies = selection.get("policies", {}) or {}
    curves = selection.get("efficiency_curves", {}) or {}
    if policies:
        labels = list(policies.keys())
        exp_means = [R4._mean((policies[p] or {}).get("experiments"))
                     for p in labels]
        bar_chart(plots_dir / "experiment_selection_efficiency.svg",
                  "M4 active experiment selection (mean experiments)",
                  "experiments", labels,
                  [("mean experiments", exp_means)])
        files.append("experiment_selection_efficiency.svg")
    if curves:
        steps = list(range(len(next(iter(curves.values())))))
        series = [(policy, steps, [float(v) for v in curve])
                  for policy, curve in curves.items()]
        line_chart(plots_dir / "selection_efficiency_curves.svg",
                   "M4 solved fraction vs experiments", "experiment step",
                   "solved fraction", series)
        files.append("selection_efficiency_curves.svg")
    gc = gate_results["gates"]["gate_c_relationship_discovery"]
    cat_rows = gc.get("categorical_by_profile", {}) or {}
    num_rows = gc.get("numerical_by_profile", {}) or {}
    labels = list(cat_rows.keys()) + list(num_rows.keys())
    values = [cat_rows[k].get("success_rate") for k in cat_rows] + [
        num_rows[k].get("success_rate") for k in num_rows]
    if labels:
        bar_chart(plots_dir / "discovery_success_by_profile.svg",
                  "M4 discovery success by profile", "success rate", labels,
                  [("discovery success", values)])
        files.append("discovery_success_by_profile.svg")
    gg = gate_results["gates"]["gate_g_knowledge_reuse"]
    arms = ["scratch", "existing_concept_composition", "related_concept_init",
            "unrelated_concept_init", "related_plus_memory"]
    vals = [gg.get("scratch_mean_experiments"),
            R4._mean(gg.get("existing_composition_reduction_vs_scratch")),
            gg.get("related_mean_experiments"), None,
            gg.get("related_plus_memory_mean_experiments")]
    # Plot experiment means for arms that have direct means.
    exp_vals = [gg.get("scratch_mean_experiments"), None,
                gg.get("related_mean_experiments"), None,
                gg.get("related_plus_memory_mean_experiments")]
    # Use the summary records if present for a complete bar chart.
    pairs = (combined.get("stage_g", {}) or {}).get("pair_records", []) or []
    if pairs:
        arm_means = []
        for arm in arms:
            vals_arm = [float(p["variants"][arm]["experiments_total"]) for p in pairs
                        if arm in p["variants"]]
            arm_means.append(float(np.mean(vals_arm)) if vals_arm else None)
        bar_chart(plots_dir / "reuse_experiments.svg",
                  "M4 knowledge-reuse target experiment cost", "experiments",
                  arms, [("mean experiments", arm_means)])
        files.append("reuse_experiments.svg")
    return files


def _assemble_artifacts(output_dir: Path, protocol: Mapping[str, Any],
                        stage_a: Mapping[str, Any], audit_stage: Mapping[str, Any] | None,
                        split_outputs: dict[str, dict[str, Any]],
                        baseline: Mapping[str, Any], tracker: ResourceTracker,
                        device: torch.device, development_selection: Mapping[str, Any],
                        smoke: bool, protocol_compliant: bool,
                        progress) -> dict[str, Any]:
    merged = _aggregate_confirmation(split_outputs, protocol)
    # Internal/external separation stage over all compact results.
    all_results = []
    collected_for_traces = []
    collected_scores = []
    for tag, key, list_key in (("stage_b", "stage_b", "cases"),
                               ("stage_c", "stage_c", "records"),
                               ("stage_d", "stage_d", "permutation_records"),
                               ("stage_f", "stage_f", "abstention_cases"),
                               ("stage_h", "stage_h", "episodes")):
        for case in merged[key].get(list_key, []) or []:
            rc = case.get("result_compact", {})
            if rc:
                all_results.append(rc)
            collected_for_traces.append(case)
            collected_scores.append({"score": case.get("score", {}),
                                     "confidence": rc.get("confidence")})
    # Add reuse variant traces for trace diversity / duplicate detection.
    for pair in merged["stage_g"].get("pair_records", []) or []:
        for arm, variant in (pair.get("variants", {}) or {}).items():
            rc = variant.get("result_compact", {})
            if rc:
                all_results.append(rc)
            collected_for_traces.append({
                "case_id": f"g_{pair.get('environment')}_{pair.get('profile')}_"
                           f"pair{pair.get('pair_index')}_{arm}",
                "environment": pair.get("environment"), "profile": pair.get("profile"),
                "seed": pair.get("related_target_seed"),
                "result_compact": rc, "score": variant.get("score", {}),
            })
            collected_scores.append({"score": variant.get("score", {}),
                                     "confidence": rc.get("confidence")})
    progress("stage_e: internal/external separation analysis")
    stage_e = EXP.run_stage_e(all_results, stage_c=merged["stage_c"])
    merged["stage_e"] = stage_e
    traces = EXP.select_investigation_traces(collected_for_traces, limit=8)
    # Flatten the required trace fields to the top level of each trace object.
    flat_traces = []
    for trace in traces:
        flat = {**copy.deepcopy(trace.get("trace", {})),
                "trace_id": trace.get("trace_id"),
                "case_id": trace.get("case_id"),
                "environment": trace.get("environment"),
                "profile": trace.get("profile"),
                "seed": trace.get("seed"),
                "status": trace.get("status"),
                "discovery_success": trace.get("discovery_success"),
                "experiments": trace.get("experiments"),
                "score": trace.get("score"),
                "discovered_relations": trace.get("discovered_relations"),
                "validation_reports": trace.get("validation_reports")}
        flat_traces.append(flat)
    calib = EXP.build_uncertainty_calibration(collected_scores)
    for key in ("stage_a", "stage_b", "stage_c", "stage_d", "stage_f", "stage_g",
                "stage_h"):
        pass
    combined_so_far = {
        "stage_a": stage_a, **merged,
        "baseline_comparison": baseline,
        "traces": flat_traces,
        "uncertainty_calibration": calib,
    }
    failed = EXP.build_failed_experiments({
        "stage_b": merged["stage_b"], "stage_c": merged["stage_c"],
        "stage_d": merged["stage_d"], "stage_f": merged["stage_f"],
        "stage_h": merged["stage_h"],
        "experiment_selection": {
            "selection_policy_comparison": merged["stage_c"].get(
                "selection_policy_comparison", {})},
        "knowledge_reuse": merged["stage_g"],
        "baseline_comparison": baseline,
    })
    resources = tracker.summary()
    m4_accounting = _merge_accounting_totals(
        [stage_a, merged["stage_b"], merged["stage_c"], merged["stage_d"],
         merged["stage_f"], merged["stage_g"], merged["stage_h"], baseline])
    resources["m4_accounting"] = m4_accounting
    write_json(output_dir / "stages" / "resource_state.json", EXP.jsonable(resources))
    environment = collect_environment(device)
    environment["resources"] = EXP.jsonable(resources)
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    dataset_manifest = {
        "schema_version": "meshconcept-m4-dataset-manifest-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "dev_seed_base": protocol.get("dev_seed_base"),
        "audit_seed_base": protocol.get("audit_seed_base"),
        "confirmation_seed_bases": protocol.get("confirmation_seed_bases"),
        "paired_model_seeds": protocol.get("seeds"),
        "scenario_suite_seeds": protocol.get("fingerprints", {}).get(
            "splits", {}),
        "scenario_spec_fingerprints": protocol.get("fingerprints", {}).get(
            "scenario_spec_fingerprints", {}),
        "evaluation_independence": "Development seed family used only for screening; "
                                   "audit seed family is separate integrity split; two "
                                   "independent confirmation seed families are used for "
                                   "final scoring; task/scenario seeds are independent of "
                                   "paired model seeds.",
        "split_names": sorted(split_outputs.keys()),
        "stage_a_m3_dataset_seed": stage_a.get("m3_reference", {}).get("dataset_seed"),
    }
    combined = {
        **combined_so_far,
        "failed_experiments": failed,
        "resource_usage": resources,
    }
    gate_results = R4.evaluate_m4_gates(protocol, combined)
    gate_results["formal_protocol_run"] = bool(protocol_compliant and not smoke)
    if smoke:
        gate_results["computed_decision"] = gate_results.get("decision")
        gate_results["decision"] = "SMOKE_ONLY"
        gate_results["recommendation"] = "SMOKE_ONLY"
        gate_results["reasons"] = [
            "CPU smoke mode with minimal compute exercises paths only and is not a "
            "research result.", *gate_results.get("reasons", [])]
    gate_results["protocol_id"] = protocol.get("protocol_id")
    gate_results["protocol_sha256"] = protocol.get("protocol_sha256")
    gate_results["seeds"] = protocol.get("seeds")
    gate_results["confirmation_seed_bases"] = protocol.get("confirmation_seed_bases")
    stats = R4.build_m4_statistics(combined, gate_results)
    plots = _build_plots(output_dir, combined, gate_results)
    # Write artifacts.
    artifacts: dict[str, Any] = {
        "protocol.json": protocol,
        "environment.json": environment,
        "dataset_manifest.json": dataset_manifest,
        "stage_a_reference_report.json": stage_a,
        "isolation_audit.json": stage_a.get("isolation_audit", {}),
        "diagnosis_results.json": {
            **merged["stage_b"], "metrics": merged["stage_b"].get("metrics", {})},
        "discovery_results.json": merged["stage_c"],
        "experiment_selection.json": {
            "selection_policy_comparison": merged["stage_c"].get(
                "selection_policy_comparison", {}),
            "efficiency_curves": (merged["stage_c"].get(
                "selection_policy_comparison", {}) or {}).get(
                "efficiency_curves", {}),
            "discovery_policy_contrast": merged["stage_c"].get(
                "discovery_policy_contrast", []),
        },
        "dependency_discovery.json": merged["stage_d"],
        "internal_simulation.json": stage_e,
        "validation_memory.json": merged["stage_f"],
        "knowledge_reuse.json": merged["stage_g"],
        "open_ended_results.json": merged["stage_h"],
        "baseline_comparison.json": baseline,
        "efficiency_curves.json": {
            "selection_policy_curves": (merged["stage_c"].get(
                "selection_policy_comparison", {}) or {}).get(
                "efficiency_curves", {}),
            "selection_policy_metrics": (merged["stage_c"].get(
                "selection_policy_comparison", {}) or {}).get("policies", {}),
            "discovery_policy_contrast": merged["stage_c"].get(
                "discovery_policy_contrast", []),
        },
        "false_discovery.json": {
            "gate_b_metrics": merged["stage_b"].get("metrics", {}),
            "stage_f_false_validation_count": len([
                c for c in merged["stage_f"].get("abstention_cases", [])
                if c.get("score", {}).get("false_validation")]),
            "stage_h_false_validation_count": len([
                e for e in merged["stage_h"].get("episodes", [])
                if e.get("score", {}).get("false_validation")]),
            "abstention_cases": [
                {"case_id": c.get("case_id"), "environment": c.get("environment"),
                 "profile": c.get("profile"), "seed": c.get("seed"),
                 "status": c.get("score", {}).get("status"),
                 "abstention_correct": c.get("score", {}).get("abstention_correct"),
                 "false_validation": c.get("score", {}).get("false_validation")}
                for c in merged["stage_f"].get("abstention_cases", [])],
        },
        "uncertainty_calibration.json": calib,
        "statistical_analysis.json": stats,
        "failed_experiments.json": failed,
        "learning_curves.json": {
            "selection_policy_solved_fraction": (merged["stage_c"].get(
                "selection_policy_comparison", {}) or {}).get(
                "efficiency_curves", {}),
            "selection_policy_metrics": (merged["stage_c"].get(
                "selection_policy_comparison", {}) or {}).get("policies", {}),
            "neural_baseline_training": [
                {"seed": rec.get("neural_seed"),
                 "model_state": (rec.get("details", {}) or {}).get(
                     "model_state", {})}
                for rec in (baseline.get("baseline_records", {}) or {}).get(
                    "small_neural_predictor", [])
                if rec.get("neural_seed") is not None],
        },
        "investigation_traces.json": {
            "schema_version": "meshconcept-m4-investigation-traces-v1",
            "required_fields": [
                "initial_observation", "existing_prediction", "prediction_failure",
                "competing_hypotheses", "selected_experiment", "observed_result",
                "evidence_update", "rejected_explanations",
                "final_discovered_relationship", "independent_validation"],
            "n_traces": len(flat_traces), "traces": flat_traces,
        },
        "audit_results.json": audit_stage or {},
        "development_selection.json": development_selection,
        "confirmation_results.json": gate_results,
        "resource_usage.json": resources,
        "results.csv": None,
    }
    for name, payload in artifacts.items():
        if name == "results.csv":
            continue
        write_json(output_dir / name, EXP.jsonable(payload))
    R4.write_m4_results_csv(output_dir / "results.csv", combined)
    # Traces directory (full per-trace JSON files).
    traces_dir = output_dir / "traces"; traces_dir.mkdir(parents=True, exist_ok=True)
    for old in traces_dir.glob("trace_*.json"):
        old.unlink()
    for trace in flat_traces:
        write_json(traces_dir / f"{trace.get('trace_id', 'trace')}.json",
                   EXP.jsonable(trace))
    # Copy persistent scientific memory if present.
    memory_src = output_dir / "memory" / "scientific_memory.json"
    if memory_src.exists():
        shutil.copy2(memory_src, output_dir / "scientific_memory.json")
        artifacts["scientific_memory.json"] = None
    report_text = R4.render_m4_report(
        protocol, combined, gate_results, environment, dataset_manifest,
        development_selection)
    (output_dir / "report.md").write_text(report_text, encoding="utf-8")
    artifact_names = sorted(set(
        list(artifacts.keys()) + ["protocol.json", "environment.json",
                                  "development_selection.json", "stage_a_reference_report.json",
                                  "isolation_audit.json", "investigation_traces.json",
                                  "resource_usage.json", "results.csv", "report.md"]))
    return {
        "output_dir": str(output_dir), "decision": gate_results["decision"],
        "formal_protocol_run": gate_results["formal_protocol_run"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "reasons": gate_results.get("reasons", []),
        "gate_status": gate_results.get("gate_status"),
        "report": str(output_dir / "report.md"),
        "artifacts": artifact_names,
        "resource_totals": resources.get("totals"),
        "plots": plots,
    }


def run_research_m4(
    output_dir: str | Path = "outputs/meshconcept/m4", *, device: str = "cpu",
    max_hours: float = 8.0, protocol_path: str | Path = DEFAULT_M4_PROTOCOL,
    stage: str = "all", smoke: bool = False, force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if max_hours > 8.0:
        raise ValueError("M4 max-hours may not exceed 8 without approval")
    if stage not in ("development", "audit", "confirmation", "all",
                     "stage_a", "stage_b", "stage_c", "stage_d", "stage_e",
                     "stage_f", "stage_g", "stage_h"):
        raise ValueError(f"unknown M4 stage: {stage}")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    progress = _printer(verbose)
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    state_path = output_dir / "stages" / "resource_state.json"
    if force and state_path.exists():
        state_path.unlink()
    protocol_compliant = False
    if smoke:
        protocol = _smoke_protocol(); protocol_compliant = False
    else:
        protocol_path = Path(protocol_path)
        if protocol_path.exists():
            loaded = P4.load_m4_protocol(protocol_path)
            P4.verify_m4_fingerprints(loaded)
            protocol = loaded.to_dict(); protocol_compliant = True
            progress(f"loaded frozen protocol {loaded.protocol_sha256}")
        elif stage in ("development",):
            protocol = P4.create_m4_protocol().to_dict()
        else:
            raise FileNotFoundError(
                f"frozen M4 protocol not found: {protocol_path}. Run development "
                "screening and freeze the protocol before audit/confirmation.")
    budget_hours = min(float(max_hours),
                       float(protocol["resource_budget"]["max_hours"]))
    tracker = ResourceTracker(
        ResourceBudget(max_hours=budget_hours,
                       max_parameters_per_model=int(protocol["resource_budget"].get(
                           "max_parameters_per_model", 100000))),
        target_device, state_path=state_path)
    development_selection: dict[str, Any] = {}
    if stage in ("development", "all"):
        selection_path = output_dir / "development_selection.json"
        if not force and selection_path.exists():
            development_selection = read_json(selection_path)
            progress("development selection: cached")
        else:
            progress("development screening on development seed family only")
            development_selection = _run_development(
                output_dir, protocol, tracker=tracker, smoke=smoke)
    if stage == "development":
        return {
            "output_dir": str(output_dir), "stage": "development",
            "selection_file": str(output_dir / "development_selection.json"),
            "selection": development_selection,
            "resource_totals": tracker.summary().get("totals"),
        }
    if not development_selection and (output_dir / "development_selection.json").exists():
        development_selection = read_json(output_dir / "development_selection.json")
    cache = StageCache(output_dir, force=force)
    stage_a_key = fingerprint_mapping({"stage": "m4_stage_a",
                                       "protocol_sha": protocol.get("protocol_sha256"),
                                       "smoke": bool(smoke)})
    if cache.is_complete("stage_a", "stages/stage_a.json", stage_a_key):
        progress("stage_a: cached")
        stage_a = read_json(output_dir / "stages" / "stage_a.json")
    else:
        progress("stage_a: reproduction / integrity / isolation")
        with tracker.stage("m4_stage_a"):
            stage_a = EXP.run_stage_a(output_dir, protocol, device=str(target_device),
                                      tracker=tracker, smoke=smoke)
        write_json(output_dir / "stages" / "stage_a.json", EXP.jsonable(stage_a))
        cache.mark("stage_a", "stages/stage_a.json", stage_a_key)
    if stage in ("stage_a",):
        return {"output_dir": str(output_dir), "stage": "stage_a",
                "result": stage_a, "resource_totals": tracker.summary().get("totals")}
    audit_stage = None
    if stage in ("audit", "all", "stage_b", "stage_c", "stage_d", "stage_e",
                 "stage_f", "stage_g", "stage_h"):
        if stage in ("audit", "all"):
            audit_stage = _run_audit(output_dir, protocol, device=target_device,
                                     tracker=tracker, progress=progress, smoke=smoke,
                                     force=force)
            if stage == "audit":
                return {"output_dir": str(output_dir), "stage": "audit",
                        "integrity_checks": audit_stage.get("integrity_checks"),
                        "all_integrity_checks_passed": audit_stage.get(
                            "all_integrity_checks_passed"),
                        "protocol_sha256": protocol.get("protocol_sha256"),
                        "resource_totals": tracker.summary().get("totals")}
        # Single scientific stage (confirmation_1 split) support.
        split_name = "confirmation_1"
        if stage == "stage_b":
            value = _cached_stage(
                cache, output_dir, "single_stage_b", "stages/single_stage_b.json",
                fingerprint_mapping({"stage": "single_b", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                lambda: EXP.run_stage_b(protocol, split_name, smoke=smoke,
                                        tracker=tracker, device=str(target_device)),
                tracker, progress, "m4_stage_b_single")
            return {"output_dir": str(output_dir), "stage": "stage_b",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_c":
            value = _cached_stage(
                cache, output_dir, "single_stage_c", "stages/single_stage_c.json",
                fingerprint_mapping({"stage": "single_c", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                lambda: EXP.run_stage_c(protocol, split_name, smoke=smoke,
                                        tracker=tracker, device=str(target_device)),
                tracker, progress, "m4_stage_c_single")
            return {"output_dir": str(output_dir), "stage": "stage_c",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_d":
            def run_d():
                c = _cached_stage(
                    cache, output_dir, "single_stage_c",
                    "stages/single_stage_c.json",
                    fingerprint_mapping({"stage": "single_c", "split": split_name,
                                         "protocol_sha": protocol.get(
                                             "protocol_sha256"),
                                         "smoke": bool(smoke)}),
                    lambda: EXP.run_stage_c(protocol, split_name, smoke=smoke,
                                            tracker=tracker,
                                            device=str(target_device)),
                    tracker, progress, "m4_stage_c_single")
                return EXP.run_stage_d(protocol, split_name, stage_c=c, smoke=smoke,
                                       tracker=tracker, device=str(target_device))
            value = _cached_stage(
                cache, output_dir, "single_stage_d", "stages/single_stage_d.json",
                fingerprint_mapping({"stage": "single_d", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                run_d, tracker, progress, "m4_stage_d_single")
            return {"output_dir": str(output_dir), "stage": "stage_d",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_f":
            value = _cached_stage(
                cache, output_dir, "single_stage_f", "stages/single_stage_f.json",
                fingerprint_mapping({"stage": "single_f", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                lambda: EXP.run_stage_f(output_dir, protocol, split_name, smoke=smoke,
                                        tracker=tracker, device=str(target_device)),
                tracker, progress, "m4_stage_f_single")
            return {"output_dir": str(output_dir), "stage": "stage_f",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_g":
            value = _cached_stage(
                cache, output_dir, "single_stage_g", "stages/single_stage_g.json",
                fingerprint_mapping({"stage": "single_g", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                lambda: EXP.run_stage_g(output_dir, protocol, split_name, smoke=smoke,
                                        tracker=tracker, device=str(target_device),
                                        stage_a=stage_a),
                tracker, progress, "m4_stage_g_single")
            return {"output_dir": str(output_dir), "stage": "stage_g",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_h":
            value = _cached_stage(
                cache, output_dir, "single_stage_h", "stages/single_stage_h.json",
                fingerprint_mapping({"stage": "single_h", "split": split_name,
                                     "protocol_sha": protocol.get("protocol_sha256"),
                                     "smoke": bool(smoke)}),
                lambda: EXP.run_stage_h(protocol, split_name, smoke=smoke,
                                        tracker=tracker, device=str(target_device)),
                tracker, progress, "m4_stage_h_single")
            return {"output_dir": str(output_dir), "stage": "stage_h",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
        if stage == "stage_e":
            value = AUDIT.internal_external_separation_audit()
            return {"output_dir": str(output_dir), "stage": "stage_e",
                    "artifact": value, "resource_totals": tracker.summary().get("totals")}
    # Audit cached stage for audit/confirmation if it was run separately.
    if audit_stage is None and (output_dir / "stages" / "audit.json").exists():
        audit_stage = read_json(output_dir / "stages" / "audit.json")
    progress("final confirmation")
    split_names = ["confirmation_1"] if smoke else [
        f"confirmation_{i + 1}" for i in range(len(protocol[
            "confirmation_seed_bases"]))]
    split_outputs: dict[str, dict[str, Any]] = {}
    for split_name in split_names:
        split_out: dict[str, Any] = {}
        for name, fn, single_label in (
            ("stage_b", lambda s=split_name: EXP.run_stage_b(
                protocol, s, smoke=smoke, tracker=tracker, device=str(target_device)),
             "m4_confirmation_{split}_stage_b"),
            ("stage_c", lambda s=split_name: EXP.run_stage_c(
                protocol, s, smoke=smoke, tracker=tracker, device=str(target_device)),
             "m4_confirmation_{split}_stage_c"),
            ("stage_d", None, "m4_confirmation_{split}_stage_d"),
            ("stage_f", lambda s=split_name: EXP.run_stage_f(
                output_dir, protocol, s, smoke=smoke, tracker=tracker,
                device=str(target_device)),
             "m4_confirmation_{split}_stage_f"),
            ("stage_g", lambda s=split_name: EXP.run_stage_g(
                output_dir, protocol, s, smoke=smoke, tracker=tracker,
                device=str(target_device), stage_a=stage_a),
             "m4_confirmation_{split}_stage_g"),
            ("stage_h", lambda s=split_name: EXP.run_stage_h(
                protocol, s, smoke=smoke, tracker=tracker, device=str(target_device)),
             "m4_confirmation_{split}_stage_h"),
        ):
            rel = f"stages/{split_name}_{name}.json"
            key = fingerprint_mapping({
                "stage": f"m4_{split_name}_{name}",
                "protocol_sha": protocol.get("protocol_sha256"),
                "split": split_name, "smoke": bool(smoke)})
            if name == "stage_d":
                if cache.is_complete(f"{split_name}_{name}", rel, key):
                    progress(f"{split_name}_{name}: cached")
                    split_out[name] = read_json(output_dir / rel)
                    continue
                # Stage D depends on stage C of the same split.
                c_value = split_out["stage_c"]
                fn = lambda s=split_name, c=c_value: EXP.run_stage_d(
                    protocol, s, stage_c=c, smoke=smoke, tracker=tracker,
                    device=str(target_device))
                split_out[name] = _cached_stage(
                    cache, output_dir, f"{split_name}_{name}", rel, key, fn, tracker,
                    progress, f"m4_confirmation_{split_name}_stage_d")
            else:
                split_out[name] = _cached_stage(
                    cache, output_dir, f"{split_name}_{name}", rel, key, fn, tracker,
                    progress, single_label.format(split=split_name))
        split_outputs[split_name] = split_out
    # Baseline comparison uses the first confirmation split.
    baseline_key = fingerprint_mapping({
        "stage": "m4_baseline", "protocol_sha": protocol.get("protocol_sha256"),
        "split": split_names[0], "smoke": bool(smoke)})
    baseline = _cached_stage(
        cache, output_dir, "baseline", "stages/baseline_comparison.json", baseline_key,
        lambda: EXP.run_baseline_comparison(
            protocol, split_names[0], smoke=smoke, tracker=tracker,
            device=str(target_device),
            stage_c=split_outputs[split_names[0]].get("stage_c")),
        tracker, progress, "m4_baseline_comparison")
    progress("assembling artifacts")
    return _assemble_artifacts(
        output_dir, protocol, stage_a, audit_stage, split_outputs, baseline, tracker,
        target_device, development_selection, smoke, protocol_compliant, progress)
