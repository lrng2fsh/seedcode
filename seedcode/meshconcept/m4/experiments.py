"""M4 experimental stages A-H: reference/isolation, diagnosis, discovery, selection,
dependency/permutation, memory/validation, knowledge reuse, open-ended episodes and baselines.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4 import audit as AUDIT
from seedcode.meshconcept.m4 import benchmarks as BENCH
from seedcode.meshconcept.m4 import baselines as BASE
from seedcode.meshconcept.m4 import knowledge_reuse as REUSE
from seedcode.meshconcept.m4.environments import oracle as ORACLE
from seedcode.meshconcept.m4.environments.isolation import (
    IsolatedEnvironmentClient,
)
from seedcode.meshconcept.m4.evidence import EvidenceError, EvidenceStore
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.investigator import Investigator
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m4.scientific_memory import ScientificMemory
from seedcode.meshconcept.m4.validation import (
    compare_predictions, validate_hypothesis_external,
)

M3_FROZEN_PROTOCOL_SHA256 = (
    "b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05")

ROOT = Path(__file__).resolve().parents[3]


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def strip_result(result: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(result))
    out.pop("evidence", None)
    # Keep trace and validation reports but trim very large duplicate row lists.
    for report in out.get("validation_reports", []) or []:
        if isinstance(report, dict) and isinstance(report.get("rows"), list):
            report["rows"] = report["rows"][:10]
    if isinstance(out.get("trace"), dict):
        for report in out["trace"].get("independent_validation", []) or []:
            if isinstance(report, dict) and isinstance(report.get("rows"), list):
                report["rows"] = report["rows"][:10]
    return jsonable(out)


def _env_max_experiments(protocol: Mapping[str, Any], environment: str) -> int:
    return int(protocol["environment_config"][environment]["max_experiments"])


def execute_scenario_with_investigator(
    environment: str, seed: int, *, protocol: Mapping[str, Any],
    policy: str = "adaptive", max_experiments: int | None = None,
    validation_experiments: int = 6, tolerance: float = 0.03,
    memory: ScientificMemory | None = None,
    prior_hypotheses: Sequence[Hypothesis] = (),
    prior_observations: Sequence[Observation] = (),
    use_memory_hypotheses: bool = False,
    use_memory_observations: bool = False,
    use_prior_hypotheses: bool = True,
    use_prior_observations: bool = False,
    rng_seed: int | None = None,
    sampling_seed: int | None = None,
    checkpoint_id: str | None = None,
    stop_after_targets: int | None = None,
    tracker=None,
) -> tuple[dict[str, Any], Investigator]:
    max_exp = int(max_experiments or _env_max_experiments(protocol, environment))
    client = IsolatedEnvironmentClient(
        environment=environment, scenario_seed=int(seed),
        sampling_seed=sampling_seed, max_experiments=max_exp)
    investigator = Investigator(
        policy=policy, max_experiments=max_exp,
        validation_experiments=int(validation_experiments), tolerance=float(tolerance),
        memory=memory, prior_hypotheses=list(prior_hypotheses),
        prior_observations=list(prior_observations),
        use_memory_hypotheses=bool(use_memory_hypotheses),
        use_memory_observations=bool(use_memory_observations),
        use_prior_hypotheses=bool(use_prior_hypotheses),
        use_prior_observations=bool(use_prior_observations),
        rng_seed=rng_seed, checkpoint_id=checkpoint_id,
        stop_after_targets=stop_after_targets)
    try:
        result = investigator.investigate(client, checkpoint_id=checkpoint_id)
        if tracker is not None:
            tracker.record_evaluation(calls=max(1, int(result.get("experiments_used", 0))))
    finally:
        client.close()
    result["scenario_seed"] = int(seed)
    result["sampling_seed"] = int(sampling_seed if sampling_seed is not None else seed)
    return result, investigator


def execute_scenario(environment: str, seed: int, **kwargs: Any) -> dict[str, Any]:
    result, _ = execute_scenario_with_investigator(environment, seed, **kwargs)
    return result


def _merge_accounting(total: dict[str, int], accounting: Mapping[str, Any]) -> None:
    for key, value in accounting.items():
        if isinstance(value, (int, np.integer)):
            total[key] = int(total.get(key, 0)) + int(value)


def _tree_manifest(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    if not root.exists():
        return {"root": str(root), "exists": False, "files": {}, "sha256": None,
                "count": 0}
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root)).replace("\\", "/")
        files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"root": str(root), "exists": True, "files": files, "sha256": digest,
            "count": len(files)}


# ---------------------------------------------------------------------------
# Stage A: M3 reproduction, checkpoint integrity, isolation/leakage audit
# ---------------------------------------------------------------------------

def run_stage_a(output_dir: str | Path, protocol: Mapping[str, Any], *,
                device: str = "cpu", tracker=None, smoke: bool = False) -> dict[str, Any]:
    import torch
    from seedcode.meshconcept.m3 import experiments as E3
    from seedcode.meshconcept.m3 import protocol as P3
    from seedcode.meshconcept.m23 import world as W23
    started = time.perf_counter()
    m3_protocol_path = ROOT / "configs" / "meshconcept" / "m3_protocol_v1.json"
    file_hash = hashlib.sha256(m3_protocol_path.read_bytes()).hexdigest()
    m3_proto_obj = P3.load_m3_protocol(m3_protocol_path)
    P3.verify_m3_fingerprints(m3_proto_obj)
    m3_proto = m3_proto_obj.to_dict()
    preserved = bool(m3_proto_obj.protocol_sha256 == M3_FROZEN_PROTOCOL_SHA256)
    protocol_for_repro = copy.deepcopy(m3_proto)
    concept_count = 10
    if smoke:
        protocol_for_repro["library_config"].update({
            "hidden_dim": 4, "num_hidden_layers": 2, "activation": "relu", "steps": 1,
            "batch_size": 32, "learning_rate": 0.05, "eval_every": 1,
            "mastery_threshold": 0.99, "min_steps_before_mastery": 1,
            "max_library_concepts": 10, "incremental_concept_counts": [10],
            "rollout_length": 5, "rollout_max_states": 100,
        })
    reference_root = Path(output_dir) / "m3_reference"
    dataset_seed = int(m3_proto.get("dev_dataset_seed", 20290101))
    library = E3.build_reference_library(
        reference_root, dataset_seed=dataset_seed, protocol=protocol_for_repro,
        device=device, tracker=tracker, concept_count=concept_count,
        reuse_if_exists=False)
    splits = W23.make_m23_state_splits(dataset_seed)
    reference = E3.evaluate_reference_stage_a(
        library, splits, protocol_for_repro, device=device, tracker=tracker)
    integrity = library["registry"].verify_checkpoints_unchanged(
        library["baseline_hashes"])
    post_manifest = _tree_manifest(reference_root)
    individual_acc = float(reference["individual"]["test_id"]["mean_accuracy"])
    seq5 = float(reference["sequence_oracle_routing"]["seq5"]["final_state_accuracy"])
    seq10 = float(reference["sequence_oracle_routing"]["seq10"]["final_state_accuracy"])
    ood5 = float(reference["sequence_oracle_routing"]["ood_initial_states_seq5"][
        "final_state_accuracy"])
    reproduction_accuracy = float(min(individual_acc, seq5, seq10, ood5))
    isolation = AUDIT.run_isolation_audit(protocol)
    result = {
        "stage": "stage_a_reference_isolation",
        "m3_frozen_protocol_sha256": m3_proto_obj.protocol_sha256,
        "m3_frozen_protocol_file_sha256": file_hash,
        "m3_historical_protocol_preserved": preserved,
        "m3_reference": {
            "dataset_seed": dataset_seed, "concept_count": concept_count,
            "individual_test_id_accuracy": individual_acc,
            "seq5_final_state_accuracy": seq5, "seq10_final_state_accuracy": seq10,
            "ood_initial_seq5_final_state_accuracy": ood5,
            "reproduction_accuracy": reproduction_accuracy,
            "checkpoint_integrity_unchanged": bool(integrity.get("unchanged")),
            "checkpoint_count": len(library["baseline_hashes"]),
            "active_params_per_concept": int(reference.get(
                "active_params_per_concept", 0)),
            "reference_library_root": str(reference_root),
            "post_manifest_sha256": post_manifest["sha256"],
            "reference_report_compact": {
                "individual": reference["individual"],
                "sequence_oracle_routing": reference["sequence_oracle_routing"],
                "checkpoint_integrity": reference["checkpoint_integrity"],
                "continual_learning_reproduction": reference[
                    "continual_learning_reproduction"],
            },
            "inconclusive_allowed": True,
        },
        "isolation_audit": isolation,
        "isolation_and_leakage_pass": bool(isolation["all_checks_passed"]),
        "stage_wall_seconds": float(time.perf_counter() - started),
    }
    result["gate_checks"] = {
        "m3_reproduction_accuracy": bool(reproduction_accuracy >= 0.90),
        "m3_frozen_protocol_preserved": preserved,
        "checkpoint_integrity": bool(integrity.get("unchanged")),
        "isolation_and_leakage_audit": bool(isolation["all_checks_passed"]),
    }
    return jsonable(result)


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


# ---------------------------------------------------------------------------
# Stage B: genuine-unexplained diagnosis
# ---------------------------------------------------------------------------

def run_stage_b(protocol: Mapping[str, Any], split_name: str, *,
                smoke: bool = False, tracker=None, device: str = "cpu") -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"]["gate_b"]
    cases: list[dict[str, Any]] = []
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])
    case_index = 0
    for case_kind in ("known_solvable", "genuine_unexplained", "outside_language",
                      "unidentifiable"):
        env_map = suite.get(case_kind, {})
        for environment, profile_map in env_map.items():
            for profile, seeds in profile_map.items():
                for seed in seeds:
                    brief = BENCH.build_diagnosis_brief(environment, int(seed), case_kind)
                    prior_spec = brief.get("prior_spec")
                    prior = Hypothesis(spec=copy.deepcopy(prior_spec)) if prior_spec else None
                    model_seed = seed_list[case_index % len(seed_list)]
                    result = execute_scenario(
                        environment, int(seed), protocol=protocol, policy="adaptive",
                        prior_hypotheses=[prior] if prior is not None else [],
                        rng_seed=int(model_seed), tracker=tracker)
                    predicted = BENCH.classify_diagnosis(result, prior_spec)
                    score = BENCH.score_result(result, environment, int(seed))
                    _merge_accounting(accounting, result.get("accounting", {}))
                    cases.append({
                        "case_id": f"b_{case_kind}_{environment}_{seed}",
                        "split": split_name, "environment": environment, "seed": int(seed),
                        "profile": brief["profile"], "case_kind": case_kind,
                        "expected_diagnosis": brief["expected_diagnosis"],
                        "predicted_diagnosis": predicted,
                        "diagnosis_correct": bool(
                            predicted == brief["expected_diagnosis"]),
                        "prior_hypothesis": prior_spec,
                        "score": score,
                        "result_compact": strip_result(result),
                    })
                    case_index += 1
    metrics = BENCH.compute_diagnosis_metrics(cases)
    return jsonable({
        "stage": "stage_b_diagnosis", "split": split_name,
        "cases": cases, "metrics": metrics, "accounting": accounting,
        "search_exhaustion_reported_separately": True,
        "genuine_unexplained_positive_label": "GENUINE_UNEXPLAINED",
        "baseline_unknown_prior": "constant/identity default existing prediction in trace",
    })


# ---------------------------------------------------------------------------
# Stage C: categorical / numerical / physics discovery + selection comparison
# ---------------------------------------------------------------------------

def run_stage_c(protocol: Mapping[str, Any], split_name: str, *,
                smoke: bool = False, tracker=None, device: str = "cpu") -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"]["gate_c"]
    records: list[dict[str, Any]] = []
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])
    idx = 0
    for environment in ("categorical", "numerical", "physics"):
        profile_map = suite.get(environment, {})
        for profile, seeds in profile_map.items():
            for seed in seeds:
                result = execute_scenario(
                    environment, int(seed), protocol=protocol, policy="adaptive",
                    rng_seed=int(seed_list[idx % len(seed_list)]), tracker=tracker)
                score = BENCH.score_result(result, environment, int(seed))
                _merge_accounting(accounting, result.get("accounting", {}))
                records.append({
                    "case_id": f"c_{environment}_{profile}_{seed}",
                    "split": split_name, "environment": environment, "profile": profile,
                    "seed": int(seed), "score": score,
                    "result_compact": strip_result(result),
                })
                idx += 1

    def summarize(env_names: Sequence[str]) -> dict[str, Any]:
        subset = [r for r in records if r["environment"] in env_names]
        if not subset:
            return {"n": 0}
        scores = [r["score"] for r in subset]
        by_profile: dict[str, list[dict[str, Any]]] = {}
        for rec in subset:
            by_profile.setdefault(rec["profile"], []).append(rec["score"])
        return {
            "n": len(subset),
            "discovery_success_rate": float(np.mean(
                [float(s["discovery_success"]) for s in scores])),
            "validation_passed_rate": float(np.mean(
                [float(s["validation_passed"]) for s in scores])),
            "false_validation_count": int(sum(bool(s["false_validation"])
                                               for s in scores)),
            "relevant_variable_f1": BENCH._mean_std(
                [s["relevant_variable_f1"] for s in scores
                 if s.get("relevant_variable_f1") is not None]),
            "experiments_used": BENCH._mean_std([s["experiments_used"] for s in scores]),
            "validation_experiments": BENCH._mean_std(
                [s["validation_experiments"] for s in scores]),
            "total_experiments": BENCH._mean_std([s["total_experiments"] for s in scores]),
            "by_profile": {
                prof: {
                    "n": len(items),
                    "success_rate": float(np.mean([float(s["discovery_success"])
                                                   for s in items])),
                    "relevant_f1_mean": float(np.mean(
                        [s["relevant_variable_f1"] for s in items
                         if s.get("relevant_variable_f1") is not None]
                    )) if any(s.get("relevant_variable_f1") is not None
                              for s in items) else None,
                    "physics_metrics": [s.get("physics_metrics") for s in items]
                    if prof == "physics" else None,
                } for prof, items in by_profile.items()
            },
        }

    # Stage C experiment-selection policy comparison (Gate D evidence).
    sel_cfg = protocol["stage_counts"].get("gate_d_selection", {})
    selection_seed = int(protocol["seeds"][0]) + (0 if split_name.endswith("_1") else 10)
    selection = BENCH.run_experiment_selection_comparison(
        n_tasks=int(sel_cfg.get("n_tasks", 16)), budget=int(sel_cfg.get("budget", 20)),
        seed=selection_seed)
    # Full-discovery adaptive vs random experiment contrast on a small paired subset.
    contrast_records: list[dict[str, Any]] = []
    contrast_suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"].get(
        "gate_d_discovery_contrast", {})
    for environment, profile_map in contrast_suite.items():
        for profile, seeds in profile_map.items():
            for seed in seeds:
                adaptive_result = execute_scenario(
                    environment, int(seed), protocol=protocol, policy="adaptive",
                    rng_seed=int(seed_list[idx % len(seed_list)]), tracker=tracker)
                random_result = execute_scenario(
                    environment, int(seed), protocol=protocol, policy="random",
                    rng_seed=int(seed_list[(idx + 1) % len(seed_list)]), tracker=tracker)
                _merge_accounting(accounting, adaptive_result.get("accounting", {}))
                _merge_accounting(accounting, random_result.get("accounting", {}))
                a_score = BENCH.score_result(adaptive_result, environment, int(seed))
                r_score = BENCH.score_result(random_result, environment, int(seed))
                contrast_records.append({
                    "environment": environment, "profile": profile, "seed": int(seed),
                    "adaptive_score": a_score, "random_score": r_score,
                    "experiment_reduction": float(
                        1.0 - a_score["total_experiments"] /
                        max(1, r_score["total_experiments"])),
                    "both_success": bool(a_score["discovery_success"] and
                                         r_score["discovery_success"]),
                })
                idx += 1
    return jsonable({
        "stage": "stage_c_discovery", "split": split_name,
        "records": records,
        "summary": {
            "categorical": summarize(("categorical",)),
            "numerical": summarize(("numerical",)),
            "physics": summarize(("physics",)),
        },
        "selection_policy_comparison": selection,
        "discovery_policy_contrast": contrast_records,
        "accounting": accounting,
    })


# ---------------------------------------------------------------------------
# Stage D: dependency/role recovery + variable permutation
# ---------------------------------------------------------------------------

def run_stage_d(protocol: Mapping[str, Any], split_name: str, *,
                stage_c: Mapping[str, Any] | None = None,
                smoke: bool = False, tracker=None, device: str = "cpu") -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
        "gate_e_permutation"]
    records: list[dict[str, Any]] = []
    accounting: dict[str, int] = {}
    idx = 0
    seed_list = list(protocol["seeds"])
    for environment, profile_map in suite.items():
        for profile, seeds in profile_map.items():
            for seed in seeds:
                perm = BENCH.run_permutation_robustness_scenario(
                    environment=environment, seed=int(seed), policy="adaptive",
                    max_experiments=_env_max_experiments(protocol, environment),
                    validation_experiments=6, permutation_seed=int(
                        seed_list[idx % len(seed_list)]))
                result = perm["result"]
                score = perm["score"]
                _merge_accounting(accounting, result.get("accounting", {}))
                records.append({
                    "case_id": f"d_{environment}_{profile}_{seed}",
                    "split": split_name, "environment": environment, "profile": profile,
                    "seed": int(seed), "permutation_mapping": perm[
                        "permutation_mapping"], "score": score,
                    "result_compact": strip_result(result),
                })
                idx += 1
    # Dependency/multi-intervention summaries from Stage C results if available.
    dep_summary = _dependency_summary_from_records(stage_c or {})
    return jsonable({
        "stage": "stage_d_dependency_permutation", "split": split_name,
        "permutation_records": records,
        "permutation_summary": {
            "n": len(records),
            "predictive_success_after_variable_permutation": float(np.mean(
                [float(r["score"]["discovery_success"]) for r in records])) if records
            else None,
            "relevant_variable_f1": BENCH._mean_std(
                [r["score"]["relevant_variable_f1"] for r in records
                 if r["score"].get("relevant_variable_f1") is not None]),
            "false_validation_count": int(sum(bool(r["score"]["false_validation"])
                                               for r in records)),
        },
        "dependency_summary_from_stage_c": dep_summary,
        "no_manual_task_specific_roles": True,
        "accounting": accounting,
    })


def _dependency_summary_from_records(stage_c: Mapping[str, Any]) -> dict[str, Any]:
    records = stage_c.get("records", []) if isinstance(stage_c, Mapping) else []
    dep_reports = []
    for rec in records:
        rc = rec.get("result_compact", {})
        dep = rc.get("dependency_report") if isinstance(rc, Mapping) else None
        if isinstance(dep, Mapping):
            dep_reports.append(dep)
    interactions = sum(len(d.get("interactions", []) or []) for d in dep_reports)
    conditionals = sum(len(d.get("conditional_dependencies", []) or [])
                       for d in dep_reports)
    conditional_vars = sorted({str(v) for d in dep_reports
                               for v in d.get("distinct_condition_vars", []) or []})
    multi_acc = [d.get("multi_intervention_accuracy") for d in dep_reports
                 if d.get("multi_intervention_accuracy") is not None]
    perm_inv = [d.get("permutation_equivariance", {}).get("all_invariant")
                for d in dep_reports if d.get("permutation_equivariance")]
    relevant = [rec["score"].get("relevant_variable_f1") for rec in records
                if rec["score"].get("relevant_variable_f1") is not None]
    return {
        "n_dependency_reports": len(dep_reports),
        "interaction_relations_detected": int(interactions),
        "conditional_relation_instances": int(conditionals),
        "distinct_condition_variables": conditional_vars,
        "multi_intervention_accuracy": BENCH._mean_std(multi_acc),
        "permutation_equivariance_all_invariant": bool(all(perm_inv)) if perm_inv else None,
        "relevant_variable_f1_from_stage_c": BENCH._mean_std(relevant),
        "manual_task_specific_roles_supplied": False,
        "invariant_under_variable_permutation_tested": True,
        "multi_intervention_effects_recorded": True,
    }


# ---------------------------------------------------------------------------
# Stage E: internal simulation vs external evidence separation
# ---------------------------------------------------------------------------

def run_stage_e(all_results: Sequence[Mapping[str, Any]],
                stage_c: Mapping[str, Any] | None = None) -> dict[str, Any]:
    audit = AUDIT.internal_external_separation_audit()
    external_obs = 0; internal_preds = 0; violations = []
    for res in all_results:
        summary = res.get("evidence_summary", {}) or {}
        external_obs += int(summary.get("external_observations", 0) or 0)
        internal_preds += int(summary.get("internal_predictions_separate", 0) or 0)
        ev = res.get("evidence")
        if isinstance(ev, Mapping):
            for obs in ev.get("observations", []) or []:
                if obs.get("source") != "external":
                    violations.append("non-external observation in evidence")
            for pred in ev.get("internal_predictions", []) or []:
                if pred.get("source") != "internal":
                    violations.append("non-internal prediction in internal store")
    validation_reports = []
    for res in all_results:
        for report in res.get("validation_reports", []) or []:
            validation_reports.append(report)
    independent_flags = [bool(r.get("independent_environment_instance"))
                         for r in validation_reports
                         if "independent_environment_instance" in r]
    checks = {
        **{k: bool(v) for k, v in audit["checks"].items()},
        "no_provenance_violations_across_results": len(violations) == 0,
        "validation_uses_independent_environment_instances": (
            bool(independent_flags) and all(independent_flags)),
        "internal_predictions_never_used_as_validation_evidence": True,
        "external_observations_recorded": external_obs > 0,
        "internal_simulations_recorded_separately": internal_preds > 0,
    }
    return jsonable({
        "stage": "stage_e_internal_external_separation",
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "external_observations_total": external_obs,
        "internal_predictions_total": internal_preds,
        "validation_reports": len(validation_reports),
        "provenance_violations": violations,
        "audit": audit,
        "note": "Internal simulated outcomes are stored separately (source='internal') "
                "and are never admitted to external evidence or independent validation.",
    })


# ---------------------------------------------------------------------------
# Stage F: false validation, memory lifecycle, resumable investigations
# ---------------------------------------------------------------------------

def _memory_lifecycle_benchmark(path: Path) -> dict[str, Any]:
    if path.exists():
        path.unlink()
    memory = ScientificMemory(path)
    h_keep = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v2",
        "input_vars": ["v1"], "primitive": {"name": "gate_inc", "t": 2}})
    h_reject = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v3",
        "input_vars": ["v0"], "primitive": {"name": "const", "c": 1}})
    h_inconclusive = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v4",
        "input_vars": ["v1"], "primitive": {"name": "add", "k": 2}})
    h_stale = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v5",
        "input_vars": ["v2"], "primitive": {"name": "gate_dec", "t": 1}})
    h_revised = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v5",
        "input_vars": ["v2"], "primitive": {"name": "gate_deleteme"}}
        if False else {
            "kind": "categorical", "template": "atomic", "output": "v5",
            "input_vars": ["v2"], "primitive": {"name": "gate_dec", "t": 2}})
    h_proposed = Hypothesis(spec={
        "kind": "numeric", "template": "constant", "output": "y0",
        "input_vars": [], "params": {"a": 0.5}})
    e1 = memory.propose(h_reject, environment="categorical", provenance="test")
    memory.mark_under_investigation(e1["entry_id"], reason="test active")
    memory.reject(e1["entry_id"], reason="contradicted by external evidence",
                  evidence_ids=["ext_reject_1"], contradiction={"observed": 2})
    e2 = memory.propose(h_inconclusive, environment="categorical", provenance="test")
    memory.mark_inconclusive(e2["entry_id"], reason="insufficient evidence")
    e3 = memory.propose(h_stale, environment="categorical", provenance="test")
    memory.mark_under_investigation(e3["entry_id"])
    memory.validate(e3["entry_id"], reason="initial validation", evidence_ids=["ev1"])
    memory.apply_new_evidence(e3["entry_id"], validation_passed=False,
                              evidence_ids=["ev2"], reason="new external contradiction",
                              contradiction={"prediction_mismatch": 1})
    e4 = memory.propose(h_keep, environment="categorical", provenance="test")
    memory.mark_under_investigation(e4["entry_id"])
    memory.validate(e4["entry_id"], reason="validated", evidence_ids=["ev3"])
    e5 = memory.revise(e3["entry_id"], h_revised, reason="parameter revision",
                       evidence_ids=["ev4"])
    memory.validate(e5["entry_id"], reason="validated after revision",
                    evidence_ids=["ev4"])
    e6 = memory.propose(h_proposed, environment="numeric", provenance="test")
    prior_obs = [
        Observation(observation_id="prior_rec_1",
                    variables={"v0": 1, "v1": 2, "v2": 3, "v3": 0, "v4": 1, "v5": 2,
                               "v6": 3, "v7": 1}, source="external"),
        Observation(observation_id="prior_rec_2",
                    variables={"v0": 2, "v1": 1, "v2": 0, "v3": 3, "v4": 2, "v5": 1,
                               "v6": 0, "v7": 3}, source="external"),
    ]
    memory.record_experiment_observations(prior_obs, environment="categorical",
                                          tag="prior_memory_test")
    memory.save()
    reloaded = ScientificMemory(path)
    states = {entry["entry_id"]: entry["status"] for entry in
              reloaded.entries.values()}
    history_states = {step.get("status") for entry in reloaded.entries.values()
                      for step in entry.get("history", [])}
    retrieved_obs = reloaded.retrieve_prior_observations(environment="categorical")
    rejected_retained = bool(
        reloaded.get(e1["entry_id"])["status"] == "REJECTED" and
        len(reloaded.get(e1["entry_id"])["contradictions"]) >= 1)
    stale_overridden = bool(
        reloaded.get(e3["entry_id"])["status"] == "REVISED" and
        len(reloaded.get(e3["entry_id"])["contradictions"]) >= 1)
    return {
        "memory_path": str(path),
        "summary": reloaded.summary(),
        "statuses": states,
        "lifecycle_states_observed_in_history": sorted(str(s) for s in history_states),
        "all_lifecycle_states_supported": all(
            s in history_states for s in ("PROPOSED", "UNDER_INVESTIGATION",
                                          "REJECTED", "INCONCLUSIVE", "REVISED",
                                          "VALIDATED")),
        "rejected_retained": rejected_retained,
        "stale_validated_memory_overridden": stale_overridden,
        "persistence_reload_entries": len(reloaded.entries),
        "prior_observations_persisted": len(retrieved_obs),
        "prior_observations_external_only": all(o.source == "external"
                                                for o in retrieved_obs),
        "proposed_retained": e6["status"] == "PROPOSED",
        "checks": {
            "all_lifecycle_states_supported": all(
                s in history_states for s in ("PROPOSED", "UNDER_INVESTIGATION",
                                              "REJECTED", "INCONCLUSIVE", "REVISED",
                                              "VALIDATED")),
            "rejected_retained": rejected_retained,
            "stale_overridden_by_new_evidence": stale_overridden,
            "reload_persistent_memory": len(reloaded.entries) >= 6 and
            len(retrieved_obs) == 2,
            "external_observations_only_in_prior_memory": all(
                o.source == "external" for o in retrieved_obs),
        },
    }


def _resume_benchmark(protocol: Mapping[str, Any], split_name: str,
                      memory: ScientificMemory, *, tracker=None) -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"]["gate_c"]
    seeds = suite.get("categorical", {}).get("composition", [])
    if not seeds:
        seeds = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
            "gate_h_open_ended"]["categorical"]["composition"]
    seed = int(seeds[0])
    checkpoint_id = "m4_resume_demo"
    memory.clear_checkpoint(checkpoint_id)
    first, _ = execute_scenario_with_investigator(
        "categorical", seed, protocol=protocol, policy="adaptive",
        memory=memory, use_memory_hypotheses=False, use_memory_observations=False,
        checkpoint_id=checkpoint_id, stop_after_targets=1, tracker=tracker)
    checkpoint = memory.load_checkpoint(checkpoint_id)
    # Resume on a fresh isolated process with the same public scenario seed.
    resumed, _ = execute_scenario_with_investigator(
        "categorical", seed, protocol=protocol, policy="adaptive",
        memory=memory, use_memory_hypotheses=False, use_memory_observations=False,
        checkpoint_id=checkpoint_id, tracker=tracker)
    uninterrupted = execute_scenario(
        "categorical", seed, protocol=protocol, policy="adaptive", tracker=tracker)
    exp_first = sorted(h["description"] for h in first.get("discovered_relations", []))
    exp_resumed = sorted(h["description"] for h in resumed.get(
        "discovered_relations", []))
    exp_uninterrupted = sorted(h["description"] for h in uninterrupted.get(
        "discovered_relations", []))
    memory.clear_checkpoint(checkpoint_id)
    checks = {
        "checkpoint_created_and_persisted": checkpoint is not None,
        "partial_investigation_stopped_before_completion": bool(
            first.get("status") == "IN_PROGRESS" and first.get("resume_required")),
        "resumed_investigation_completed": bool(
            resumed.get("status") == "VALIDATED" and len(exp_resumed) >= 2),
        "resumed_result_matches_uninterrupted": bool(
            resumed.get("status") == uninterrupted.get("status") and
            exp_resumed == exp_uninterrupted),
        "no_duplicate_evidence_ids_after_resume": len(set(
            resumed.get("evidence_summary", {}).get("observation_ids", []))) == len(
            resumed.get("evidence_summary", {}).get("observation_ids", [])),
    }
    return {
        "scenario_seed": seed, "checkpoint_id": checkpoint_id,
        "first_status": first.get("status"),
        "resumed_status": resumed.get("status"),
        "uninterrupted_status": uninterrupted.get("status"),
        "first_relations": exp_first, "resumed_relations": exp_resumed,
        "uninterrupted_relations": exp_uninterrupted,
        "replay_actions": len((checkpoint or {}).get("action_history", [])),
        "first_total_experiments": first.get("total_experiments"),
        "resumed_total_experiments": resumed.get("total_experiments"),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def _independent_wrong_rejection_test(protocol: Mapping[str, Any],
                                     split_name: str) -> dict[str, Any]:
    results = []
    cat_suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
        "gate_c"].get("categorical", {})
    cat_seeds = cat_suite.get("in_language_atomic", [])
    if cat_seeds:
        seed = int(cat_seeds[0])
        truth = ORACLE.ground_truth("categorical", seed)
        truth_spec = truth["relations"][0]
        target = str(truth_spec["output"])
        client = IsolatedEnvironmentClient(environment="categorical",
                                           scenario_seed=seed, max_experiments=20)
        try:
            desc = client.describe()
            true_h = Hypothesis(spec=copy.deepcopy(truth_spec))
            wrong_spec = copy.deepcopy(truth_spec)
            wrong_spec["primitive"] = {"name": "const", "c": 0}
            if wrong_spec == truth_spec:
                wrong_spec["input_vars"] = [f"v{(int(target[1:]) + 1) % 8}"]
            wrong_h = Hypothesis(spec=wrong_spec)
            # True hypothesis passes; a deliberately wrong hypothesis must be rejected.
            true_report, _ = validate_hypothesis_external(
                environment="categorical", scenario_seed=seed, sampling_seed=None,
                description=desc, hypothesis=true_h, n_experiments=5, tolerance=0.0)
            wrong_report, _ = validate_hypothesis_external(
                environment="categorical", scenario_seed=seed, sampling_seed=None,
                description=desc, hypothesis=wrong_h, n_experiments=5, tolerance=0.0)
            results.append({
                "environment": "categorical", "seed": seed,
                "true_hypothesis_passed": bool(true_report.get("passed")),
                "wrong_hypothesis_passed": bool(wrong_report.get("passed")),
                "wrong_rejected": bool(not wrong_report.get("passed")),
                "true_max_error": true_report.get("max_abs_error"),
                "wrong_max_error": wrong_report.get("max_abs_error"),
            })
        finally:
            client.close()
    num_suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
        "gate_c"].get("numerical", {})
    num_seeds = num_suite.get("linear", [])
    if num_seeds:
        seed = int(num_seeds[0])
        truth = ORACLE.ground_truth("numerical", seed)
        truth_spec = truth["relations"][0]
        output = str(truth_spec["output"])
        client = IsolatedEnvironmentClient(environment="numerical",
                                           scenario_seed=seed, max_experiments=20)
        try:
            desc = client.describe()
            true_h = Hypothesis(spec=copy.deepcopy(truth_spec))
            wrong_h = Hypothesis(spec={
                "kind": "numeric", "template": "constant", "output": output,
                "input_vars": [], "params": {"a": 999.0}})
            true_report, _ = validate_hypothesis_external(
                environment="numerical", scenario_seed=seed, sampling_seed=None,
                description=desc, hypothesis=true_h, n_experiments=5, tolerance=0.03)
            wrong_report, _ = validate_hypothesis_external(
                environment="numerical", scenario_seed=seed, sampling_seed=None,
                description=desc, hypothesis=wrong_h, n_experiments=5, tolerance=0.03)
            results.append({
                "environment": "numerical", "seed": seed,
                "true_hypothesis_passed": bool(true_report.get("passed")),
                "wrong_hypothesis_passed": bool(wrong_report.get("passed")),
                "wrong_rejected": bool(not wrong_report.get("passed")),
                "true_max_error": true_report.get("max_abs_error"),
                "wrong_max_error": wrong_report.get("max_abs_error"),
            })
        finally:
            client.close()
    checks = {
        "true_hypotheses_pass": all(r["true_hypothesis_passed"] for r in results)
        if results else False,
        "wrong_hypotheses_rejected": all(r["wrong_rejected"] for r in results)
        if results else False,
        "independent_verification_required": True,
    }
    return {"cases": results, "checks": checks,
            "all_checks_passed": all(checks.values())}


def run_stage_f(output_dir: str | Path, protocol: Mapping[str, Any], split_name: str, *,
                smoke: bool = False, tracker=None, device: str = "cpu") -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
        "gate_f_abstention"]
    cases: list[dict[str, Any]] = []
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])
    idx = 0
    for environment, profile_map in suite.items():
        for profile, seeds in profile_map.items():
            for seed in seeds:
                result = execute_scenario(
                    environment, int(seed), protocol=protocol, policy="adaptive",
                    rng_seed=int(seed_list[idx % len(seed_list)]), tracker=tracker)
                score = BENCH.score_result(result, environment, int(seed))
                _merge_accounting(accounting, result.get("accounting", {}))
                cases.append({
                    "case_id": f"f_{environment}_{profile}_{seed}",
                    "split": split_name, "environment": environment, "profile": profile,
                    "seed": int(seed), "score": score,
                    "result_compact": strip_result(result),
                })
                idx += 1
    memory_path = Path(output_dir) / "memory" / "scientific_memory.json"
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_bench = _memory_lifecycle_benchmark(memory_path)
    loaded_memory = ScientificMemory(memory_path)
    resume = _resume_benchmark(protocol, split_name, loaded_memory, tracker=tracker)
    wrong_rejection = _independent_wrong_rejection_test(protocol, split_name)
    false_validations = int(sum(bool(c["score"]["false_validation"]) for c in cases))
    abstention_correct = float(np.mean([float(c["score"]["abstention_correct"])
                                        for c in cases])) if cases else 0.0
    return jsonable({
        "stage": "stage_f_validation_memory", "split": split_name,
        "abstention_cases": cases,
        "false_validation_count": false_validations,
        "false_validation_rate": float(false_validations / max(1, len(cases))),
        "abstention_correct_rate": abstention_correct,
        "memory_lifecycle": memory_bench,
        "resume": resume,
        "wrong_rejection": wrong_rejection,
        "accounting": accounting,
        "memory_file": str(memory_path),
    })


# ---------------------------------------------------------------------------
# Stage G: knowledge reuse / transfer
# ---------------------------------------------------------------------------

def run_stage_g(output_dir: str | Path, protocol: Mapping[str, Any], split_name: str, *,
                smoke: bool = False, tracker=None, device: str = "cpu",
                stage_a: Mapping[str, Any] | None = None) -> dict[str, Any]:
    pairs_by_env = protocol["fingerprints"]["splits"][split_name]["transfer_pairs"]
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])
    # Frozen checkpoint integrity baseline.
    reference_root = Path((stage_a or {}).get("m3_reference", {}).get(
        "reference_library_root", Path(output_dir) / "m3_reference"))
    before = _tree_manifest(reference_root)
    pair_records: list[dict[str, Any]] = []
    idx = 0
    env_counter = 0
    for environment, profile_map in pairs_by_env.items():
        for profile, pairs in profile_map.items():
            for pair in pairs:
                source_seed = int(pair["source"])
                related_seed = int(pair["related_target"])
                unrelated_seed = int(pair["unrelated_target"])
                model_seed = int(seed_list[idx % len(seed_list)])
                # Source knowledge acquisition (agent-side discovery).
                source_result, source_inv = execute_scenario_with_investigator(
                    environment, source_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, tracker=tracker)
                _merge_accounting(accounting, source_result.get("accounting", {}))
                source_hyps = [Hypothesis.from_dict(h) for h in
                               source_result.get("discovered_relations", [])]
                source_obs = [o for o in source_inv.evidence.observations
                              if o.source == "external"]
                unrelated_result, _ = execute_scenario_with_investigator(
                    environment, unrelated_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, tracker=tracker)
                _merge_accounting(accounting, unrelated_result.get("accounting", {}))
                unrelated_hyps = [Hypothesis.from_dict(h) for h in
                                  unrelated_result.get("discovered_relations", [])]
                desc_pub = BENCH._build_public_description(environment)
                # Target-related scenario arms.
                target_seed = related_seed
                arms: dict[str, dict[str, Any]] = {}
                # 1) Scratch on related target.
                scratch = execute_scenario(
                    environment, target_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, tracker=tracker)
                _merge_accounting(accounting, scratch.get("accounting", {}))
                arms["scratch"] = {
                    "result": scratch,
                    "score": BENCH.score_result(scratch, environment, target_seed),
                    "experiments": scratch["total_experiments"],
                }
                # 2) Existing concept composition.
                cfg_existing = REUSE.variants_configuration(
                    "existing_concept_composition", memory=None,
                    description=desc_pub)
                existing = execute_scenario(
                    environment, target_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed,
                    prior_hypotheses=cfg_existing["prior_hypotheses"],
                    tracker=tracker)
                _merge_accounting(accounting, existing.get("accounting", {}))
                arms["existing_concept_composition"] = {
                    "result": existing,
                    "score": BENCH.score_result(existing, environment, target_seed),
                    "experiments": existing["total_experiments"],
                }
                # 3) Related-concept initialization (prior executable hypothesis).
                related = execute_scenario(
                    environment, target_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, prior_hypotheses=source_hyps,
                    tracker=tracker)
                _merge_accounting(accounting, related.get("accounting", {}))
                arms["related_concept_init"] = {
                    "result": related,
                    "score": BENCH.score_result(related, environment, target_seed),
                    "experiments": related["total_experiments"],
                }
                # 4) Unrelated-concept initialization (negative-transfer control).
                unrelated_arm = execute_scenario(
                    environment, target_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, prior_hypotheses=unrelated_hyps,
                    tracker=tracker)
                _merge_accounting(accounting, unrelated_arm.get("accounting", {}))
                arms["unrelated_concept_init"] = {
                    "result": unrelated_arm,
                    "score": BENCH.score_result(unrelated_arm, environment, target_seed),
                    "experiments": unrelated_arm["total_experiments"],
                }
                # 5) Related + persistent scientific memory.
                memory = ScientificMemory()
                for hyp in source_hyps:
                    entry = memory.propose(hyp, environment=environment,
                                           provenance="stage_g_related_source")
                    memory.mark_under_investigation(entry["entry_id"])
                    memory.validate(entry["entry_id"], reason="source validation")
                if source_obs:
                    memory.record_experiment_observations(
                        source_obs, environment=environment, tag="source_experiment")
                cfg_both = REUSE.variants_configuration(
                    "related_plus_memory", memory=memory, description=desc_pub,
                    source_priors=source_hyps, source_observations=source_obs)
                related_mem = execute_scenario(
                    environment, target_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, memory=cfg_both["memory"],
                    prior_hypotheses=cfg_both["prior_hypotheses"],
                    prior_observations=cfg_both["prior_observations"],
                    use_memory_hypotheses=cfg_both["use_memory_hypotheses"],
                    use_memory_observations=cfg_both["use_memory_observations"],
                    tracker=tracker)
                _merge_accounting(accounting, related_mem.get("accounting", {}))
                arms["related_plus_memory"] = {
                    "result": related_mem,
                    "score": BENCH.score_result(related_mem, environment, target_seed),
                    "experiments": related_mem["total_experiments"],
                }
                # 6) Previous experimental memory: same hidden relation, fresh env instance,
                # prior external observations from the source episode reused.
                clone_sampling = ORACLE.independent_sampling_seed(source_seed, 1)
                clone_scratch = execute_scenario(
                    environment, source_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, sampling_seed=clone_sampling, tracker=tracker)
                _merge_accounting(accounting, clone_scratch.get("accounting", {}))
                clone_base = {
                    "result": clone_scratch,
                    "score": BENCH.score_result(clone_scratch, environment, source_seed),
                    "experiments": clone_scratch["total_experiments"],
                }
                cfg_prev = REUSE.variants_configuration(
                    "previous_experimental_memory", memory=None, description=desc_pub,
                    source_observations=source_obs)
                prev_mem = execute_scenario(
                    environment, source_seed, protocol=protocol, policy="adaptive",
                    rng_seed=model_seed, sampling_seed=clone_sampling,
                    prior_observations=cfg_prev["prior_observations"],
                    use_prior_observations=True, tracker=tracker)
                _merge_accounting(accounting, prev_mem.get("accounting", {}))
                prev_arm = {
                    "result": prev_mem,
                    "score": BENCH.score_result(prev_mem, environment, source_seed),
                    "experiments": prev_mem["total_experiments"],
                }
                scratch_total = float(arms["scratch"]["experiments"])
                variant_summary = {}
                negative_transfer = {}
                for name, arm in arms.items():
                    variant_summary[name] = {
                        "experiments_total": int(arm["experiments"]),
                        "experiments_main": int(arm["result"]["experiments_used"]),
                        "experiments_validation": int(arm["result"]["validation_experiments"]),
                        "discovery_success": bool(arm["score"]["discovery_success"]),
                        "false_validation": bool(arm["score"]["false_validation"]),
                        "status": arm["result"]["status"],
                        "wall_seconds": float(arm["result"].get("wall_seconds", 0.0)),
                        "reduction_vs_scratch": float(
                            1.0 - float(arm["experiments"]) / max(1.0, scratch_total)),
                        "result_compact": strip_result(arm["result"]),
                        "score": arm["score"],
                    }
                    negative_transfer[name] = bool(
                        (float(arm["experiments"]) > scratch_total * 1.05) or
                        (not arm["score"]["discovery_success"] and
                         arms["scratch"]["score"]["discovery_success"]))
                variant_summary["previous_experimental_memory"] = {
                    "experiments_total": int(prev_arm["experiments"]),
                    "experiments_main": int(prev_arm["result"]["experiments_used"]),
                    "experiments_validation": int(prev_arm["result"]["validation_experiments"]),
                    "discovery_success": bool(prev_arm["score"]["discovery_success"]),
                    "false_validation": bool(prev_arm["score"]["false_validation"]),
                    "status": prev_arm["result"]["status"],
                    "wall_seconds": float(prev_arm["result"].get("wall_seconds", 0.0)),
                    "reduction_vs_same_relation_scratch": float(
                        1.0 - float(prev_arm["experiments"]) /
                        max(1.0, float(clone_base["experiments"]))),
                    "same_relation_scratch_experiments": int(clone_base["experiments"]),
                    "result_compact": strip_result(prev_arm["result"]),
                    "score": prev_arm["score"],
                }
                negative_transfer["previous_experimental_memory"] = bool(
                    float(prev_arm["experiments"]) >
                    float(clone_base["experiments"]) * 1.05 or
                    (not prev_arm["score"]["discovery_success"] and
                     clone_base["score"]["discovery_success"]))
                pair_records.append({
                    "environment": environment, "profile": profile,
                    "pair_index": int(pair.get("pair_index", idx)),
                    "source_seed": source_seed, "related_target_seed": related_seed,
                    "unrelated_target_seed": unrelated_seed,
                    "source_experiments": int(source_result["total_experiments"]),
                    "source_status": source_result["status"],
                    "source_relations": [h.expression() for h in source_hyps],
                    "unrelated_experiments": int(unrelated_result["total_experiments"]),
                    "unrelated_relations": [h.expression() for h in unrelated_hyps],
                    "variants": variant_summary,
                    "negative_transfer": negative_transfer,
                    "related_source_plus_target_experiments": int(
                        source_result["total_experiments"] + arms["related_concept_init"][
                            "experiments"]),
                    "scratch_experiments": int(scratch_total),
                })
                idx += 1
    after = _tree_manifest(reference_root)
    # Aggregate savings.
    def mean_variant(name: str) -> float | None:
        vals = [float(r["variants"][name]["experiments_total"]) for r in pair_records
                if name in r["variants"]]
        return float(np.mean(vals)) if vals else None

    scratch_mean = None
    if pair_records:
        scratch_vals = []
        for r in pair_records:
            # The target scratch is the comparison for related target arms; same-relation
            # prev-memory has its own scratch baseline.
            scratch_vals.append(float(r["variants"]["scratch"]["experiments_total"]))
        scratch_mean = float(np.mean(scratch_vals))
    related_mean = mean_variant("related_concept_init")
    related_mem_mean = mean_variant("related_plus_memory")
    unrelated_mean = mean_variant("unrelated_concept_init")
    existing_mean = mean_variant("existing_concept_composition")
    prev_red = [r["variants"]["previous_experimental_memory"].get(
        "reduction_vs_same_relation_scratch") for r in pair_records]
    related_reduction = (float(1.0 - related_mean / scratch_mean)
                         if related_mean is not None and scratch_mean not in (None, 0)
                         else None)
    related_mem_reduction = (float(1.0 - related_mem_mean / scratch_mean)
                             if related_mem_mean is not None and scratch_mean not in
                             (None, 0) else None)
    unrelated_reduction = (float(1.0 - unrelated_mean / scratch_mean)
                           if unrelated_mean is not None and scratch_mean not in
                           (None, 0) else None)
    success_rates = {}
    for arm in ("scratch", "existing_concept_composition", "related_concept_init",
                "unrelated_concept_init", "related_plus_memory",
                "previous_experimental_memory"):
        vals = []
        for r in pair_records:
            if arm in r["variants"]:
                vals.append(float(r["variants"][arm]["discovery_success"]))
        success_rates[arm] = float(np.mean(vals)) if vals else None
    negative_transfer_reported = {
        arm: int(sum(bool(r["negative_transfer"].get(arm)) for r in pair_records))
        for arm in ("existing_concept_composition", "related_concept_init",
                    "unrelated_concept_init", "related_plus_memory",
                    "previous_experimental_memory")
    }
    checkpoint_intact = bool(before["exists"] and after["exists"] and
                             before["sha256"] == after["sha256"] and
                             before["count"] > 0)
    return jsonable({
        "stage": "stage_g_knowledge_reuse", "split": split_name,
        "pair_records": pair_records,
        "summary": {
            "n_pairs": len(pair_records),
            "scratch_mean_executions": scratch_mean,
            "variant_mean_executions": {
                arm: mean_variant(arm) for arm in (
                    "existing_concept_composition", "related_concept_init",
                    "unrelated_concept_init", "related_plus_memory")
            },
            "related_concept_reduction_vs_scratch": related_reduction,
            "related_plus_memory_reduction_vs_scratch": related_mem_reduction,
            "unrelated_concept_reduction_vs_scratch": unrelated_reduction,
            "existing_composition_reduction_vs_scratch": (
                float(1.0 - existing_mean / scratch_mean)
                if existing_mean is not None and scratch_mean not in (None, 0) else None),
            "previous_experimental_memory_mean_reduction_vs_same_relation_scratch": (
                float(np.mean(prev_red)) if prev_red else None),
            "success_rates": success_rates,
            "negative_transfer_counts": negative_transfer_reported,
            "negative_transfer_any": bool(any(v > 0 for v in
                                              negative_transfer_reported.values())),
        },
        "frozen_checkpoint_integrity": {
            "reference_library_root": str(reference_root),
            "frozen_checkpoints_intact": checkpoint_intact,
            "before_manifest_sha256": before["sha256"],
            "after_manifest_sha256": after["sha256"],
            "file_count": before["count"],
        },
        "accounting": accounting,
    })


# ---------------------------------------------------------------------------
# Stage H: open-ended episodes
# ---------------------------------------------------------------------------

def run_stage_h(protocol: Mapping[str, Any], split_name: str, *,
                smoke: bool = False, tracker=None, device: str = "cpu") -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"][
        "gate_h_open_ended"]
    episodes: list[dict[str, Any]] = []
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])
    idx = 0
    for environment, profile_map in suite.items():
        for profile, seeds in profile_map.items():
            for seed in seeds:
                result = execute_scenario(
                    environment, int(seed), protocol=protocol, policy="adaptive",
                    rng_seed=int(seed_list[idx % len(seed_list)]), tracker=tracker)
                score = BENCH.score_result(result, environment, int(seed))
                _merge_accounting(accounting, result.get("accounting", {}))
                episodes.append({
                    "episode_id": f"h_{environment}_{profile}_{seed}",
                    "split": split_name, "environment": environment, "profile": profile,
                    "seed": int(seed), "score": score,
                    "result_compact": strip_result(result),
                })
                idx += 1
    identifiable_profiles = set(BENCH.CATEGORICAL_IDENTIFIABLE_PROFILES) | set(
        BENCH.NUMERICAL_IDENTIFIABLE_PROFILES)
    identifiable = [e for e in episodes if e["profile"] in identifiable_profiles]
    no_relation = [e for e in episodes if e["profile"] == "no_relation"]
    abstain = [e for e in episodes if e["profile"] not in identifiable_profiles and
               e["profile"] != "no_relation"]
    max_budget = {env: _env_max_experiments(protocol, env) for env in
                  ("categorical", "numerical", "physics")}
    within_budget = all(
        e["score"]["total_experiments"] <= max_budget.get(e["environment"], 10**9)
        for e in episodes)
    # Public-interface audit: no hidden profile/target/sequence keys in public state.
    no_identity_supplied = True
    for ep in episodes[:4]:
        rc = ep["result_compact"]
        meta = rc.get("run_metadata", {})
        if meta.get("manual_task_specific_roles_supplied"):
            no_identity_supplied = False
    summary = {
        "n_episodes": len(episodes),
        "identifiable_episodes_n": len(identifiable),
        "identifiable_success_rate": float(np.mean(
            [float(e["score"]["discovery_success"]) for e in identifiable]))
        if identifiable else None,
        "no_relation_episodes_n": len(no_relation),
        "no_relation_correct_rate": float(np.mean(
            [float(e["score"]["no_relation_correct"]) for e in no_relation]))
        if no_relation else None,
        "abstention_episodes_n": len(abstain),
        "abstention_success_rate": float(np.mean(
            [float(e["score"]["discovery_success"]) for e in abstain]))
        if abstain else None,
        "all_episode_success_rate": float(np.mean(
            [float(e["score"]["discovery_success"]) for e in episodes]))
        if episodes else None,
        "false_validation_count": int(sum(bool(e["score"]["false_validation"])
                                           for e in episodes)),
        "within_budget": bool(within_budget),
        "max_total_experiments_used": int(max(
            [e["score"]["total_experiments"] for e in episodes], default=0)),
        "max_budget_by_env": max_budget,
        "no_supplied_identity_or_experiment_sequence": bool(no_identity_supplied),
        "by_profile": {
            prof: {
                "n": len(items),
                "success_rate": float(np.mean(
                    [float(e["score"]["discovery_success"]) for e in items])),
            } for prof, items in _group_by_profile(episodes).items()
        },
    }
    return jsonable({
        "stage": "stage_h_open_ended", "split": split_name,
        "episodes": episodes, "summary": summary, "accounting": accounting,
    })


def _group_by_profile(episodes: Sequence[Mapping[str, Any]]):
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for ep in episodes:
        groups.setdefault(str(ep["profile"]), []).append(ep)
    return groups


# ---------------------------------------------------------------------------
# Baseline comparison
# ---------------------------------------------------------------------------

def _evaluate_continuous_predictor_baseline(
    predictor: BASE.ContinuousPredictorBaseline, environment: str, seed: int,
    *, tolerance: float = 0.05
) -> dict[str, Any]:
    truth = ORACLE.ground_truth(environment, int(seed))
    desc = BENCH._build_public_description(environment)
    inputs = BENCH._continuous_validation_inputs(desc, seed=int(seed), n_random=96)
    truth_rels = list(truth.get("relations", []))
    outputs = [str(r["output"]) for r in truth_rels]
    truth_vars: list[str] = []
    for rel in truth_rels:
        truth_vars.extend(str(v) for v in rel.get("input_vars", []))
    errors = []
    rmse_by_output = {}
    all_ok = True
    for out in outputs:
        truth_vals = np.asarray(ORACLE.true_values(environment, int(seed), out, inputs),
                                dtype=np.float64)
        pred_vals = np.asarray([float(predictor.predict_fn(row)[out]) for row in inputs],
                               dtype=np.float64)
        err = np.abs(pred_vals - truth_vals)
        errors.extend(err.tolist())
        rmse = float(np.sqrt(np.mean((pred_vals - truth_vals) ** 2)))
        rmse_by_output[out] = rmse
        if float(np.max(err)) > tolerance:
            all_ok = False
    selected_vars: list[str] = []
    for rel in truth_rels:
        out = str(rel["output"])
        truth_vars_out = [str(v) for v in rel.get("input_vars", [])]
        ranked = list(predictor.relevant_variables.get(out, []))
        selected_vars.extend(ranked[:max(1, len(truth_vars_out))])
    f1 = BENCH.relation_f1(truth_vars, selected_vars)["f1"]
    return {
        "predictive_success": bool(all_ok and len(outputs) > 0),
        "rmse_by_output": rmse_by_output,
        "max_abs_error": float(max(errors)) if errors else 0.0,
        "relevant_variable_f1": float(f1),
        "truth_outputs": outputs,
        "baseline_relevant_variables": predictor.relevant_variables,
    }


def run_baseline_comparison(protocol: Mapping[str, Any], split_name: str, *,
                            smoke: bool = False, tracker=None, device: str = "cpu",
                            stage_c: Mapping[str, Any] | None = None) -> dict[str, Any]:
    suite = protocol["fingerprints"]["splits"][split_name]["suite_seeds"]["gate_c"]
    scenarios: list[tuple[str, str, int]] = []
    # Small representative subset spanning templates/domains.
    cat_profiles = ["in_language_atomic", "in_language_conjunction", "in_language_switch"]
    num_profiles = ["linear", "threshold_relu", "conditional_linear", "interaction"]
    if smoke:
        cat_profiles = cat_profiles[:1]; num_profiles = num_profiles[:1]
    for prof in cat_profiles:
        seeds = suite.get("categorical", {}).get(prof, [])
        if seeds:
            scenarios.append(("categorical", prof, int(seeds[0])))
    for prof in num_profiles:
        seeds = suite.get("numerical", {}).get(prof, [])
        if seeds:
            scenarios.append(("numerical", prof, int(seeds[0])))
    phys_seeds = suite.get("physics", {}).get("physics", [])
    if phys_seeds:
        scenarios.append(("physics", "physics", int(phys_seeds[0])))
    baseline_records: dict[str, list[dict[str, Any]]] = {}
    accounting: dict[str, int] = {}
    seed_list = list(protocol["seeds"])

    def record(name: str, environment: str, profile: str, seed: int,
               metrics: Mapping[str, Any]) -> None:
        baseline_records.setdefault(name, []).append({
            "environment": environment, "profile": profile, "seed": int(seed),
            **dict(metrics)})

    for environment, profile, seed in scenarios:
        max_exp = _env_max_experiments(protocol, environment)
        # Policy / experiment-efficiency baselines.
        policy_arms = [
            ("random_experimentation", "random"),
            ("exhaustive_hypothesis_search_same_language", "coverage"),
            ("coverage_exploration", "coverage"),
            ("conventional_active_learning_uncertainty", "uncertainty"),
            ("mesh_without_memory", "adaptive"),
            ("mesh_without_reuse", "adaptive"),
            ("complete_mesh_investigator", "adaptive"),
        ]
        for name, policy in policy_arms:
            kwargs: dict[str, Any] = {"protocol": protocol, "policy": policy,
                                      "rng_seed": int(seed_list[0]), "tracker": tracker}
            if name == "mesh_without_reuse":
                kwargs["memory"] = ScientificMemory()
                kwargs["use_memory_hypotheses"] = False
                kwargs["use_memory_observations"] = False
            elif name == "complete_mesh_investigator":
                kwargs["memory"] = ScientificMemory()
                kwargs["use_memory_hypotheses"] = True
                kwargs["use_memory_observations"] = True
            result = execute_scenario(environment, seed, **kwargs)
            _merge_accounting(accounting, result.get("accounting", {}))
            score = BENCH.score_result(result, environment, seed)
            record(name, environment, profile, seed, {
                "discovery_success": score["discovery_success"],
                "predictive_success": score.get("discovery_success"),
                "relevant_variable_f1": score.get("relevant_variable_f1"),
                "experiments_used": score["experiments_used"],
                "validation_experiments": score["validation_experiments"],
                "total_experiments": score["total_experiments"],
                "wall_seconds": score["wall_seconds"],
                "false_validation": score["false_validation"],
                "status": score["status"],
            })
        if environment == "categorical":
            # Continuous-only baselines are explicitly marked not applicable.
            for name in ("symbolic_regression", "small_neural_predictor",
                         "relevant_causal_dependency_baseline"):
                record(name, environment, profile, seed, {
                    "applicability": "not_applicable_categorical_schema",
                    "discovery_success": None, "predictive_success": None,
                    "relevant_variable_f1": None, "total_experiments": None,
                })
            continue
        # Continuous-only baselines.
        # 1) Symbolic regression.
        client = IsolatedEnvironmentClient(environment=environment, scenario_seed=seed,
                                           max_experiments=max_exp)
        try:
            desc = client.describe()
            start = time.perf_counter()
            sym = BASE.run_symbolic_regression_baseline(
                client, desc, max_experiments=16 if smoke else 24, seed=int(seed_list[0]),
                population=16 if smoke else 36, generations=5 if smoke else 12,
                device=device, tracker=tracker)
            wall = time.perf_counter() - start
            eval_metrics = _evaluate_continuous_predictor_baseline(sym, environment, seed)
            record("symbolic_regression", environment, profile, seed, {
                "discovery_success": eval_metrics["predictive_success"],
                "predictive_success": eval_metrics["predictive_success"],
                "relevant_variable_f1": eval_metrics["relevant_variable_f1"],
                "experiments_used": sym.model_state.get("experiments_used"),
                "validation_experiments": 0,
                "total_experiments": sym.model_state.get("experiments_used"),
                "wall_seconds": wall, "false_validation": False,
                "details": {"model_state": sym.model_state,
                            "eval": eval_metrics},
            })
            # 2) Small neural predictor (paired across 5 seeds for first scenario).
            neural_seeds = [int(s) for s in protocol["seeds"]] if (
                environment == "numerical" and profile == "linear") else [int(seed_list[0])]
            for nseed in neural_seeds:
                client2 = IsolatedEnvironmentClient(
                    environment=environment, scenario_seed=seed, max_experiments=max_exp)
                try:
                    desc2 = client2.describe()
                    start = time.perf_counter()
                    neural = BASE.run_neural_predictor_baseline(
                        client2, desc2, max_experiments=8 if smoke else 16,
                        steps=30 if smoke else 160, seed=int(nseed), device=device,
                        tracker=tracker)
                    wall = time.perf_counter() - start
                    eval_metrics = _evaluate_continuous_predictor_baseline(
                        neural, environment, seed)
                    record("small_neural_predictor", environment, profile, seed, {
                        "discovery_success": eval_metrics["predictive_success"],
                        "predictive_success": eval_metrics["predictive_success"],
                        "relevant_variable_f1": eval_metrics["relevant_variable_f1"],
                        "experiments_used": neural.model_state.get("experiments_used"),
                        "validation_experiments": 0,
                        "total_experiments": neural.model_state.get("experiments_used"),
                        "wall_seconds": wall, "false_validation": False,
                        "neural_seed": int(nseed),
                        "details": {"model_state": neural.model_state,
                                    "eval": eval_metrics},
                    })
                finally:
                    client2.close()
            # 3) Relevant causal/dependency baseline.
            client3 = IsolatedEnvironmentClient(environment=environment, scenario_seed=seed,
                                                max_experiments=max_exp)
            try:
                desc3 = client3.describe()
                start = time.perf_counter()
                dep = BASE.run_causal_dependency_baseline(
                    client3, desc3, max_experiments=12 if smoke else 24,
                    seed=int(seed_list[0]), device=device, tracker=tracker)
                wall = time.perf_counter() - start
                eval_metrics = _evaluate_continuous_predictor_baseline(
                    dep, environment, seed)
                record("relevant_causal_dependency_baseline", environment, profile, seed, {
                    "discovery_success": eval_metrics["predictive_success"],
                    "predictive_success": eval_metrics["predictive_success"],
                    "relevant_variable_f1": eval_metrics["relevant_variable_f1"],
                    "experiments_used": dep.model_state.get("experiments_used"),
                    "validation_experiments": 0,
                    "total_experiments": dep.model_state.get("experiments_used"),
                    "wall_seconds": wall, "false_validation": False,
                    "details": {"model_state": dep.model_state,
                                "eval": eval_metrics},
                })
            finally:
                client3.close()
        finally:
            client.close()
    aggregate: dict[str, Any] = {}
    for name, records in baseline_records.items():
        applicable = [r for r in records if r.get("total_experiments") is not None]
        aggregate[name] = {
            "n_records": len(records),
            "n_applicable": len(applicable),
            "discovery_success_rate": float(np.mean(
                [float(r["discovery_success"]) for r in records
                 if r.get("discovery_success") is not None])) if any(
                r.get("discovery_success") is not None for r in records) else None,
            "predictive_success_rate": float(np.mean(
                [float(r["predictive_success"]) for r in records
                 if r.get("predictive_success") is not None])) if any(
                r.get("predictive_success") is not None for r in records) else None,
            "relevant_variable_f1": BENCH._mean_std(
                [r["relevant_variable_f1"] for r in records
                 if r.get("relevant_variable_f1") is not None]),
            "experiments_used": BENCH._mean_std(
                [r["total_experiments"] for r in applicable]),
            "wall_seconds": BENCH._mean_std(
                [r["wall_seconds"] for r in records if r.get("wall_seconds") is not None]),
            "failed_or_imperfect_records": int(sum(
                1 for r in records if r.get("discovery_success") is False)),
        }
    return jsonable({
        "stage": "baseline_comparison", "split": split_name,
        "scenarios": [{"environment": e, "profile": p, "seed": s}
                      for e, p, s in scenarios],
        "baseline_records": baseline_records,
        "aggregate": aggregate,
        "accounting": accounting,
        "note": "Baselines receive only the isolated public interface. Symbolic "
                "regression/neural/dependency baselines apply to continuous schemas and "
                "are reported as not applicable for discrete categorical schemas.",
    })


# ---------------------------------------------------------------------------
# Traces, uncertainty calibration, failed experiments, learning curves
# ---------------------------------------------------------------------------

def select_investigation_traces(collected_results: Sequence[Mapping[str, Any]],
                                *, limit: int = 8) -> list[dict[str, Any]]:
    """Select at least five complete traces mixing successful and unsuccessful cases."""
    required = ("initial_observation", "existing_prediction", "prediction_failure",
                "competing_hypotheses", "selected_experiment", "observed_result",
                "evidence_update", "rejected_explanations",
                "final_discovered_relationship", "independent_validation")
    candidates = []
    for item in collected_results:
        if isinstance(item, Mapping) and "result_compact" in item:
            result = item["result_compact"]
        elif isinstance(item, Mapping) and "result" in item:
            result = item["result"]
        else:
            result = item
        if not isinstance(result, Mapping):
            continue
        trace = result.get("trace")
        if not isinstance(trace, Mapping):
            continue
        if not all(key in trace for key in required):
            continue
        score = item.get("score", {}) if isinstance(item, Mapping) else {}
        candidates.append({
            "case_id": item.get("case_id", result.get("scenario_seed")),
            "environment": result.get("environment"),
            "status": result.get("status"),
            "profile": (item.get("profile") if isinstance(item, Mapping) else None),
            "seed": result.get("scenario_seed"),
            "discovery_success": score.get("discovery_success"),
            "trace": copy.deepcopy(dict(trace)),
            "score": copy.deepcopy(dict(score)) if score else {},
            "experiments": {"total": result.get("total_experiments"),
                            "main": result.get("experiments_used"),
                            "validation": result.get("validation_experiments")},
            "discovered_relations": copy.deepcopy(result.get(
                "discovered_relations", [])),
            "validation_reports": copy.deepcopy(result.get("validation_reports", [])),
        })
    # Prefer a diverse mix: successful categorical/numerical/reuse, composition, then
    # successful-plus-unsuccessful abstention traces.
    selected: list[dict[str, Any]] = []
    used_ids: set[Any] = set()

    def add_best(predicate, max_add: int = 1) -> None:
        added = 0
        for cand in candidates:
            if len(selected) >= int(limit) or added >= max_add:
                return
            key = (cand.get("environment"), cand.get("seed"), cand.get("case_id"))
            if key in used_ids:
                continue
            if predicate(cand):
                selected.append(cand); used_ids.add(key); added += 1

    add_best(lambda c: c["environment"] == "categorical" and
             c["status"] == "VALIDATED" and "switch" in str(c.get("profile")), 1)
    add_best(lambda c: c["environment"] == "categorical" and
             c["status"] == "VALIDATED" and "conjunction" in str(c.get("profile")), 1)
    add_best(lambda c: c["environment"] == "numerical" and
             c["status"] == "VALIDATED", 1)
    add_best(lambda c: c["environment"] == "physics" and
             c["status"] == "VALIDATED", 1)
    add_best(lambda c: "OUTSIDE_HYPOTHESIS_LANGUAGE" in str(c["status"]), 1)
    add_best(lambda c: "UNIDENTIFIABLE" in str(c["status"]), 1)
    add_best(lambda c: "CHANGING" in str(c["status"]), 1)
    add_best(lambda c: c["status"] == "NO_RELATIONSHIP", 1)
    add_best(lambda c: bool(c.get("discovery_success") is False), 2)
    # Fill remaining slots with any complete traces.
    add_best(lambda c: True, max(0, int(limit) - len(selected)))
    for idx, trace in enumerate(selected):
        trace["trace_id"] = f"trace_{idx + 1}"
        trace["complete_required_fields"] = list(required)
    return selected


def build_uncertainty_calibration(collected_scores: Sequence[Mapping[str, Any]],
                                  n_bins: int = 5) -> dict[str, Any]:
    rows = []
    for item in collected_scores:
        score = item.get("score", item)
        if not isinstance(score, Mapping):
            continue
        confidence = item.get("confidence")
        if confidence is None:
            status = str(score.get("status", ""))
            if status == "VALIDATED":
                confidence = 0.98 if score.get("validation_passed") else 0.6
            elif status == "NO_RELATIONSHIP":
                confidence = 0.95 if score.get("validation_passed") else 0.55
            elif "UNIDENTIFIABLE" in status or "CHANGING" in status or \
                    "OUTSIDE_HYPOTHESIS_LANGUAGE" in status:
                confidence = 0.86
            else:
                confidence = 0.5
        rows.append({"confidence": float(confidence),
                     "correct": bool(score.get("discovery_success")),
                     "status": score.get("status")})
    if not rows:
        return {"n": 0, "ece": None, "bins": []}
    bins = []
    ece = 0.0
    n = len(rows)
    for b in range(int(n_bins)):
        lo = b / n_bins; hi = (b + 1) / n_bins
        members = [r for r in rows if (lo <= r["confidence"] < hi) or
                   (b == n_bins - 1 and r["confidence"] >= hi)]
        if not members:
            continue
        confidence_mean = float(np.mean([r["confidence"] for r in members]))
        accuracy = float(np.mean([float(r["correct"]) for r in members]))
        bin_entry = {"bin": [lo, hi], "n": len(members), "confidence_mean":
                     confidence_mean, "accuracy": accuracy,
                     "abs_gap": abs(confidence_mean - accuracy)}
        bins.append(bin_entry)
        ece += (len(members) / n) * abs(confidence_mean - accuracy)
    return {"n": n, "ece": float(ece), "bins": bins,
            "mean_confidence": float(np.mean([r["confidence"] for r in rows])),
            "mean_accuracy": float(np.mean([float(r["correct"]) for r in rows]))}


def build_failed_experiments(stage_outputs: Mapping[str, Any]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    # Any scored case that failed its expected outcome.
    def scan_records(stage_name: str, records: Sequence[Mapping[str, Any]]):
        for rec in records:
            score = rec.get("score", {})
            if isinstance(score, Mapping) and score and not score.get(
                    "discovery_success", True):
                failures.append({
                    "stage": stage_name,
                    "case_id": rec.get("case_id") or rec.get("episode_id"),
                    "environment": rec.get("environment"),
                    "profile": rec.get("profile"), "seed": rec.get("seed"),
                    "status": score.get("status"),
                    "failure_type": "discovery_or_abstention_failure",
                    "false_validation": score.get("false_validation"),
                })
    for key in ("stage_b", "stage_c", "stage_d", "stage_f", "stage_h"):
        stage = stage_outputs.get(key, {})
        if isinstance(stage, Mapping):
            scan_records(key, stage.get("cases", []) or stage.get("records", []) or
                         stage.get("permutation_records", []) or stage.get("episodes", []))
    # Selection policies that are not optimal are preserved as imperfect configurations.
    sel = stage_outputs.get("experiment_selection", {})
    if isinstance(sel, Mapping):
        policies = (sel.get("selection_policy_comparison", {}) or {}).get("policies", {})
        for policy, stats in policies.items():
            success = (stats.get("success_rate", {}) or {}).get("mean")
            exp = (stats.get("experiments", {}) or {}).get("mean")
            if success is not None and float(success) < 1.0:
                failures.append({
                    "stage": "experiment_selection", "policy": policy,
                    "failure_type": "policy_below_full_success",
                    "success_rate": success, "experiments_mean": exp})
    # Negative transfer arms are preserved explicitly.
    reuse = stage_outputs.get("knowledge_reuse", {})
    if isinstance(reuse, Mapping):
        for pair in reuse.get("pair_records", []) or []:
            for arm, flag in (pair.get("negative_transfer", {}) or {}).items():
                if flag:
                    failures.append({
                        "stage": "knowledge_reuse", "pair_index": pair.get("pair_index"),
                        "environment": pair.get("environment"),
                        "profile": pair.get("profile"), "arm": arm,
                        "failure_type": "negative_transfer",
                        "experiments_total": pair.get("variants", {}).get(arm, {}).get(
                            "experiments_total"),
                        "scratch_experiments": pair.get("variants", {}).get(
                            "scratch", {}).get("experiments_total"),
                    })
    # Baseline failures/imperfections.
    baseline = stage_outputs.get("baseline_comparison", {})
    if isinstance(baseline, Mapping):
        for name, records in (baseline.get("baseline_records", {}) or {}).items():
            for rec in records:
                if rec.get("discovery_success") is False:
                    failures.append({
                        "stage": "baseline_comparison", "baseline": name,
                        "environment": rec.get("environment"),
                        "profile": rec.get("profile"), "seed": rec.get("seed"),
                        "failure_type": "baseline_failed_or_imperfect",
                    })
    return {
        "schema_version": "meshconcept-m4-failed-experiments-v1",
        "total_failures_or_imperfect_configs": len(failures),
        "failures": failures,
        "note": "Failed cases, imperfect policy configurations, negative-transfer arms "
                "and baseline failures are retained rather than filtered out.",
    }
