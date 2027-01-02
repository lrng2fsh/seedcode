"""Standalone reviewer scorer for MeshConcept M5.2 raw evidence.

Reads only raw_evidence.json, protocol JSON and the artifact root.  It does not
import MeshConcept reporting modules or any PASS flags.  Gates are recomputed
from committed predictions, independently hashed files, execution logs and
measured resource fields.

Usage:
    python scripts/m52_independent_score.py RAW_JSON PROTOCOL_JSON ARTIFACT_ROOT
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping

BASELINES = (
    "symbolic_cached", "symbolic_abstractions", "monolithic_neural",
    "monolithic_replay", "modular_neural", "independent_neural",
    "hybrid_symbolic_neural", "mesh_full", "mesh_no_memory",
    "mesh_no_transfer", "mesh_no_composition",
)
RESOURCE_FIELDS = (
    "external_queries", "training_examples", "optimizer_updates",
    "candidate_models_trained", "search_candidates_evaluated",
    "hypotheses_evaluated", "training_seconds", "inference_seconds",
    "routing_seconds", "registration_indexing_seconds", "validation_seconds",
    "model_loading_seconds", "peak_cpu_bytes", "peak_gpu_bytes",
    "storage_bytes", "active_parameters", "total_parameters",
    "estimated_flops", "failed_candidate_count", "failed_candidate_seconds",
    "rejected_hypothesis_count", "rejected_hypothesis_seconds",
    "acquisition_seconds", "reuse_seconds", "wall_seconds",
)
UNITS = {
    "external_queries": "count", "training_examples": "count",
    "optimizer_updates": "count", "candidate_models_trained": "count",
    "search_candidates_evaluated": "count", "hypotheses_evaluated": "count",
    "training_seconds": "seconds", "inference_seconds": "seconds",
    "routing_seconds": "seconds", "registration_indexing_seconds": "seconds",
    "validation_seconds": "seconds", "model_loading_seconds": "seconds",
    "peak_cpu_bytes": "bytes", "peak_gpu_bytes": "bytes",
    "storage_bytes": "bytes", "active_parameters": "count",
    "total_parameters": "count", "estimated_flops": "flops",
    "failed_candidate_count": "count", "failed_candidate_seconds": "seconds",
    "rejected_hypothesis_count": "count", "rejected_hypothesis_seconds": "seconds",
    "acquisition_seconds": "seconds", "reuse_seconds": "seconds",
    "wall_seconds": "seconds",
}
INTEGER_FIELDS = {
    "external_queries", "training_examples", "optimizer_updates",
    "candidate_models_trained", "search_candidates_evaluated",
    "hypotheses_evaluated", "failed_candidate_count",
    "rejected_hypothesis_count", "active_parameters", "total_parameters",
    "storage_bytes", "peak_cpu_bytes", "peak_gpu_bytes",
}
IDENTITY = ("benchmark_family", "scenario", "seed", "architecture",
            "configuration", "execution_attempt", "implementation_commit")
MUTATION_REQUIREMENTS = {
    "A.record_identity", "A.checkpoint_hash", "A.mutation_coverage",
    "A.duplicate_records", "B.permission_boundary", "B.permitted_fields",
    "C.acquisition_threshold", "C.downstream_reuse", "C.predictions_committed",
    "C.minimum_families_seeds", "D.neural_advantage", "D.derived_accuracy",
    "E.all_baselines", "E.resource_numbers", "E.equal_access_budget",
    "E.efficiency_target", "E.accuracy_range", "E.timing_consistency",
    "F.continual_opportunities", "F.retention_and_mixed",
    "G.unseen_composition", "H.transfer_paired", "I.external_prediction",
    "I.planning_execution", "I.negative_controls", "J.false_promotion",
    "J.real_quarantine", "K.historical_foundations",
}
PROBE_CATEGORIES = {
    "hidden_environment_implementation", "ground_truth_equation",
    "confirmation_manifest", "evaluator_only_file", "expected_answer",
    "hidden_scenario_label", "other_architecture_results",
}
EVALUATOR_ONLY = {
    "expected_answer", "expected_answer_variable", "target_concept_identity",
    "hidden_equation", "profile", "confirmation_seed", "evaluator_only_note",
    "ground_truth", "true_values", "scenario_profile", "hidden_spec",
    "relations", "latent_relation_sets", "regime_relations",
}
CENTRAL = ("C", "F", "G", "I", "J")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_hash(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


def finite_number(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def paired_bootstrap(values: list[float], *, n_boot: int = 2000,
                     seed: int = 5100) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = max(0, int(math.floor(0.025 * n_boot)))
    hi = min(n_boot - 1, int(math.ceil(0.975 * n_boot)) - 1)
    return {"n": len(values), "mean": sum(values) / len(values),
            "ci95": [means[lo], means[hi]]}


def check_record(record: Mapping[str, Any], root: Path,
                 require_resources: bool) -> list[str]:
    issues: list[str] = []
    for field in ("record_id", "benchmark_family", "scenario", "seed", "architecture",
                  "configuration", "execution_attempt", "implementation_commit",
                  "measurement_source", "artifact_hashes"):
        if record.get(field) in (None, ""):
            issues.append(f"missing {field}")
    if not isinstance(record.get("seed"), int) or isinstance(record.get("seed"), bool):
        issues.append("invalid seed")
    attempt = record.get("execution_attempt")
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
        issues.append("invalid execution_attempt")
    expected_id = hashlib.sha256(canonical(
        {field: record.get(field) for field in IDENTITY}).encode()).hexdigest()
    if record.get("record_id") != expected_id:
        issues.append("record_id mismatch")
    hashes = record.get("artifact_hashes")
    if not isinstance(hashes, Mapping) or not hashes:
        issues.append("missing artifact_hashes")
        hashes = {}
    for relative, expected in hashes.items():
        path = Path(str(relative))
        if not path.is_absolute():
            path = root / path
        if not is_hash(expected) or not path.exists() or sha256_file(path) != expected:
            issues.append(f"artifact invalid: {relative}")
    checkpoint = record.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        issues.append("missing checkpoint")
    else:
        before, after = checkpoint.get("before"), checkpoint.get("after")
        before_path = Path(str(checkpoint.get("before_artifact", "")))
        after_path = Path(str(checkpoint.get("after_artifact", "")))
        if not before_path.is_absolute():
            before_path = root / before_path
        if not after_path.is_absolute():
            after_path = root / after_path
        if not (is_hash(before) and is_hash(after) and before_path.exists() and
                after_path.exists() and sha256_file(before_path) == before and
                sha256_file(after_path) == after):
            issues.append("checkpoint invalid")
        if checkpoint.get("must_change") and before == after:
            issues.append("checkpoint change required but unchanged")
        if checkpoint.get("same_artifact_required") and before != after:
            issues.append("checkpoint preservation required but changed")
    frozen = record.get("historical_checkpoint")
    if frozen is not None:
        path = Path(str(frozen.get("path", "")))
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            issues.append("historical checkpoint missing")
        else:
            actual = sha256_file(path)
            if frozen.get("sha256_before") != actual or frozen.get("sha256_after") != actual:
                issues.append("historical checkpoint hash mismatch")
    if "accuracy" in record and record.get("accuracy") is not None:
        if not finite_number(record["accuracy"]) or not 0 <= float(record["accuracy"]) <= 1:
            issues.append("invalid accuracy")
    present = [f for f in RESOURCE_FIELDS if f in record and record[f] is not None]
    if require_resources:
        missing = [f for f in RESOURCE_FIELDS if f not in record or record[f] is None]
        if missing:
            issues.append("missing resources: " + ",".join(missing))
    if present:
        units = record.get("resource_units")
        if not isinstance(units, Mapping):
            issues.append("missing resource_units")
        else:
            for field in present:
                if units.get(field) != UNITS[field]:
                    issues.append(f"unit mismatch {field}")
        justification = record.get("zero_value_justification")
        if require_resources and not isinstance(justification, Mapping):
            issues.append("missing zero_value_justification")
    for field in present:
        value = record[field]
        if not finite_number(value) or float(value) < 0:
            issues.append(f"invalid resource value {field}")
            continue
        if field in INTEGER_FIELDS and float(value) != int(float(value)):
            issues.append(f"noninteger count {field}")
        if require_resources and float(value) == 0.0:
            reason = (record.get("zero_value_justification") or {}).get(field)
            if not isinstance(reason, str) or not reason.strip():
                issues.append(f"unjustified zero {field}")
    wall = record.get("wall_seconds")
    if finite_number(wall):
        for field in RESOURCE_FIELDS:
            if field.endswith("_seconds") and field != "wall_seconds" and \
                    finite_number(record.get(field)) and \
                    float(record[field]) > float(wall) + 1e-6:
                issues.append(f"{field} exceeds wall")
        if record.get("cold_start") is True and finite_number(record.get("reuse_seconds")) \
                and float(record["reuse_seconds"]) > 0:
            issues.append("cold row reuse_seconds nonzero")
        if record.get("cold_start") is False and \
                finite_number(record.get("acquisition_seconds")) and \
                float(record["acquisition_seconds"]) > 0:
            issues.append("warm row acquisition_seconds nonzero")
    return issues


def derive_predictions(record: Mapping[str, Any]) -> dict[str, Any]:
    rows = record.get("predictions")
    if not isinstance(rows, list) or not rows:
        return {"valid": False, "accuracy": None, "issues": ["missing predictions"]}
    issues = []
    correct = 0
    categorical = record.get("task_kind") == "categorical"
    tolerance = record.get("tolerance", 1e-6)
    if not finite_number(tolerance) or float(tolerance) < 0:
        issues.append("invalid tolerance")
        tolerance = 0
    output_name = str(record.get("output_name", "y"))
    for i, item in enumerate(rows):
        if not isinstance(item, Mapping):
            issues.append("prediction not object"); continue
        for field in ("predicted", "observed", "commitment_sequence", "outcome_sequence",
                      "permitted_fields", "input_fields", "observed_fields",
                      "observation_source"):
            if field not in item:
                issues.append(f"missing {field}")
        sc, so = item.get("commitment_sequence"), item.get("outcome_sequence")
        if not (isinstance(sc, int) and not isinstance(sc, bool) and
                isinstance(so, int) and not isinstance(so, bool) and 1 <= sc < so):
            issues.append("bad commitment sequence")
        if item.get("observation_source") != "external":
            issues.append("non-external observation")
        inputs = set(item.get("input_fields") or [])
        permitted = set(item.get("permitted_fields") or [])
        observed = set(item.get("observed_fields") or [])
        if (inputs | observed) & EVALUATOR_ONLY:
            issues.append("evaluator-only field used")
        if not inputs <= permitted:
            issues.append("undeclared input field")
        if output_name in inputs or output_name in permitted:
            issues.append("target alias leaked")
        pred, obs = item.get("predicted"), item.get("observed")
        if pred is None or obs is None:
            issues.append("missing value"); continue
        try:
            if isinstance(pred, bool) or isinstance(obs, bool):
                raise TypeError
            if categorical:
                ok = pred == obs
            else:
                ok = (math.isfinite(float(pred)) and math.isfinite(float(obs)) and
                      abs(float(pred) - float(obs)) <= float(tolerance))
        except (TypeError, ValueError):
            ok = False
        correct += int(ok)
    return {"valid": not issues, "issues": issues,
            "accuracy": correct / len(rows)}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))



CONVENTIONAL = (
    "symbolic_cached", "symbolic_abstractions", "symbolic_first_fallback",
    "shared_monolithic_conditioned", "monolithic_replay", "conventional_modular",
    "independent_neural_matched", "conventional_hybrid",
)
M53_BASELINES = CONVENTIONAL + ("original_m52_mesh", "adaptive_m53_mesh")
M53_REQUIREMENTS = {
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
}


def _mixed_rows(rows, default_kind, default_tol):
    if not isinstance(rows, list) or not rows:
        return {"valid": False, "accuracy": None}
    correct = 0
    for item in rows:
        if not isinstance(item, Mapping):
            return {"valid": False, "accuracy": None}
        kind = str(item.get("prediction_kind", default_kind))
        tol = item.get("prediction_tolerance", default_tol)
        if kind not in ("categorical", "continuous") or not finite_number(tol):
            return {"valid": False, "accuracy": None}
        d = derive_predictions({"predictions": [item], "task_kind": kind,
                                "tolerance": float(tol), "output_name": "y"})
        if not d["valid"]:
            return {"valid": False, "accuracy": None}
        correct += int(round(d["accuracy"]))
    return {"valid": True, "accuracy": correct / len(rows)}


def _exact_upper(k, n, alpha=0.05):
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha / 2.0) ** (1.0 / n)
    import math as _m

    def cdf(kk, p):
        if p <= 0:
            return 1.0
        if p >= 1:
            return 1.0 if kk >= n else 0.0
        return sum(_m.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
                   for i in range(0, kk + 1))
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if cdf(k, mid) > alpha / 2.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _verify_plan(log):
    actions = log.get("actions") or []
    transitions = log.get("transitions") or []
    ph = hashlib.sha256(canonical({
        "task_id": log.get("task_id"), "actions": list(actions)}).encode()).hexdigest()
    cs, es = log.get("plan_commitment_sequence"), log.get("execution_sequence")
    seq_ok = (isinstance(cs, int) and not isinstance(cs, bool) and
              isinstance(es, int) and not isinstance(es, bool) and es > cs)
    trans_ok = bool(actions) and len(transitions) == len(actions) and all(
        t.get("action") == a and t.get("observation_source") == "external" and
        isinstance(t.get("observation_sequence"), int) and
        not isinstance(t.get("observation_sequence"), bool) and
        t.get("observation_sequence") >= es for t, a in zip(transitions, actions))
    goal = log.get("goal") or []
    terminal = log.get("terminal_state") or {}
    goal_ok = False
    if isinstance(goal, (list, tuple)) and len(goal) == 2:
        try:
            goal_ok = (abs(float(terminal.get("x")) - float(goal[0])) <= 0.5 and
                       abs(float(terminal.get("v")) - float(goal[1])) <= 0.5)
        except (TypeError, ValueError):
            goal_ok = False
    return {"valid": bool(ph == log.get("plan_hash") and seq_ok and trans_ok and actions),
            "goal_reached": bool(goal_ok)}


def score(raw, protocol, root):
    root = Path(root)
    th = protocol["thresholds"]
    records = {}
    issues = []
    seen_ids, seen_identity, seen_payload = set(), set(), set()
    for gate, rows in (raw or {}).items():
        records[gate] = []
        if not isinstance(rows, list):
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                issues.append(f"{gate}[{index}] not object"); continue
            row = dict(row)
            ri = check_record(row, root, require_resources=(
                gate == "E" or row.get("cold_start") is not None))
            rid = row.get("record_id")
            identity = tuple(row.get(f) for f in IDENTITY)
            payload = hashlib.sha256(canonical({
                k: v for k, v in row.items()
                if k not in ("record_id", "execution_attempt", "timestamp",
                             "ledger_sequence", "ledger_entry_hash")
            }).encode()).hexdigest()
            if rid in seen_ids:
                ri.append("duplicate record_id")
            if identity in seen_identity:
                ri.append("duplicate identity")
            if payload in seen_payload:
                ri.append("replayed payload")
            seen_ids.add(rid); seen_identity.add(identity); seen_payload.add(payload)
            if ri:
                issues.append(f"{gate}[{index}]: " + "; ".join(ri)); continue
            if "predictions" in row:
                d = derive_predictions(row)
                row["_acc"] = d["accuracy"]; row["_valid"] = d["valid"]
                if not d["valid"]:
                    issues.append(f"{gate}[{index}]: invalid predictions")
            records[gate].append(row)
    integrity = not issues

    def R(g):
        return records.get(g, []) if integrity else []

    def A(r):
        return float(r.get("_acc") or 0.0)

    def mean(xs):
        vals = [float(v) for v in xs if v is not None]
        return sum(vals) / len(vals) if vals else None

    checks = {}
    # A
    a_rows = records.get("A", [])
    muts = [m for r in a_rows for m in (r.get("mutation_coverage") or [])]
    ids = {str(m.get("requirement_id")) for m in muts}
    checks["A"] = {"satisfied": bool(a_rows and integrity and
                                     M53_REQUIREMENTS <= ids and muts and
                                     all(m.get("negative_rejected") is True
                                         for m in muts))}
    # B
    b_ok = bool(records.get("B")) and integrity
    for row in records.get("B", []):
        ref = row.get("permission_probe")
        if not isinstance(ref, Mapping) or not ref.get("artifact"):
            b_ok = False; continue
        rel = str(ref["artifact"])
        path = Path(rel) if Path(rel).is_absolute() else root / rel
        if rel not in (row.get("artifact_hashes") or {}) or not path.exists() or \
                sha256_file(path) != row["artifact_hashes"].get(rel):
            b_ok = False; continue
        p = load_json(path)
        parent = p.get("parent_reads") or []
        learner = p.get("learner") or {}
        res = {str(x.get("category")): x for x in learner.get("probe_results") or []}
        wl = p.get("actual_workload") or {}
        if not (p.get("schema") == "meshconcept-m53-isolation-workload-v1" and
                p.get("execution_path_inspected") is True and
                parent and all(x.get("read_ok") is True and
                               x.get("sha256_matches") is True for x in parent) and
                PROBE_CATEGORIES <= {str(x.get("category")) for x in parent} and
                all(str(x.get("category")) in res and
                    res[str(x.get("category"))].get("read_ok") is False and
                    "denied" in str(res[str(x.get("category"))].get("error", "")).lower()
                    for x in parent) and
                learner.get("public_read_ok") is True and
                learner.get("public_write_ok") is True and
                (p.get("permitted_field_canary") or {}).get("passed") is True and
                (p.get("leaky_field_canary") or {}).get("passed") is False and
                (row.get("permitted_field_canary") or {}).get("passed") is True and
                wl.get("executed_under_restricted_context") is True and
                wl.get("exit_code") == 0 and wl.get("public_task_read_ok") is True and
                wl.get("output_write_ok") is True and
                finite_number(wl.get("heldout_accuracy")) and
                float(wl.get("heldout_accuracy")) >= float(
                    th["gate_b_isolation"].get("workload_accuracy_min", 0.8)) and
                wl.get("prohibited_access_denied") is True):
            b_ok = False
    checks["B"] = {"satisfied": b_ok}
    # C
    c_all = R("C")
    ident = [r for r in c_all if r.get("acquisition_role") == "identifiable"]
    ctrl = [r for r in c_all if r.get("acquisition_role") == "control"]
    thr = [r for r in ident if r.get("is_threshold") is True]

    def acq(r):
        ref = r.get("accepted_model_artifact")
        return isinstance(ref, str) and ref in (r.get("artifact_hashes") or {})

    issues_c = []
    if any(not acq(r) for r in ident):
        issues_c.append("identifiable not acquired")
    if any(acq(r) for r in ctrl):
        issues_c.append("control acquired")
    by_kind = {}
    for r in ident:
        by_kind.setdefault(str(r.get("task_kind")), []).append(r)
    cat = mean([A(r) for r in by_kind.get("categorical", [])])
    num = mean([A(r) for r in by_kind.get("numerical", []) +
                by_kind.get("continuous", [])])
    reuse = []
    for r in ident:
        dp = r.get("downstream_predictions")
        if isinstance(dp, list) and dp:
            d = derive_predictions({"predictions": dp,
                                    "task_kind": r.get("task_kind", "categorical"),
                                    "tolerance": r.get("tolerance", 0.05),
                                    "output_name": "y"})
            reuse.append(d["accuracy"] if d["valid"] else None)
        else:
            reuse.append(None)
    reuse_rate = mean(reuse) if reuse and all(v is not None for v in reuse) else None
    thr_ok = [bool(acq(r) and A(r) >= (0.85 if r.get("task_kind") == "categorical"
                                        else 0.80)) for r in thr]
    thr_rate = mean([1.0 if x else 0.0 for x in thr_ok]) if thr_ok else None
    fams = {}
    for r in thr:
        fams.setdefault(str(r.get("threshold_family")), []).append(r)
    fam_ok = (len(fams) >= int(th["gate_c_acquisition"].get("min_threshold_families", 2))
              and all(len(v) >= 5 and len({r.get("seed") for r in v}) >= 5
                      for v in fams.values()))
    c_ok = bool(integrity and not issues_c and ident and ctrl and cat is not None and
                num is not None and reuse_rate is not None and thr_rate is not None and
                len({r.get("seed") for r in ident}) >= 5 and
                cat >= float(th["gate_c_acquisition"]["categorical_min"]) and
                num >= float(th["gate_c_acquisition"]["numerical_min"]) and
                reuse_rate >= float(th["gate_c_acquisition"]["downstream_reuse_min"]) and
                thr_rate >= float(th["gate_c_acquisition"]["threshold_success_min"]) and
                fam_ok)
    checks["C"] = {"satisfied": c_ok, "threshold_rate": thr_rate,
                   "cat": cat, "num": num, "reuse": reuse_rate}
    # D/E
    e_all = R("E")
    cold = [r for r in e_all if r.get("cold_start") is True]
    by_key = {}
    for r in cold:
        if r.get("architecture") in M53_BASELINES:
            by_key.setdefault((r.get("benchmark_family"), r.get("scenario"),
                               r.get("seed")), {})[str(r.get("architecture"))] = r
    pairs_d = []
    for key, arms in by_key.items():
        if "adaptive_m53_mesh" in arms and "original_m52_mesh" in arms:
            a, o = arms["adaptive_m53_mesh"], arms["original_m52_mesh"]
            pairs_d.append((float(a.get("acquisition_seconds", 0)),
                            float(o.get("acquisition_seconds", 0)),
                            A(a) - A(o), a.get("information_access_hash") ==
                            o.get("information_access_hash") and
                            a.get("budget_id") == o.get("budget_id")))
    orig = sum(p[1] for p in pairs_d)
    adap = sum(p[0] for p in pairs_d)
    red = (1 - adap / orig) if orig > 0 else None
    diff_d = mean([p[2] for p in pairs_d])
    d_ok = bool(integrity and pairs_d and len({p[2] for p in []}) == 0 and
                len({k[2] for k, arms in by_key.items()
                     if "adaptive_m53_mesh" in arms and "original_m52_mesh" in arms}) >= 5 and
                all(p[3] for p in pairs_d) and red is not None and
                red >= float(th["gate_d_adaptive"]["min_cost_reduction"]) and
                diff_d is not None and diff_d >= -float(
                    th["gate_d_adaptive"]["max_accuracy_degradation"]))
    checks["D"] = {"satisfied": d_ok, "cost_reduction": red, "acc_diff": diff_d}
    # E
    access_ok = True
    for key, arms in by_key.items():
        hs = {r.get("information_access_hash") for r in arms.values()}
        bs = {r.get("budget_id") for r in arms.values()}
        if len(hs) != 1 or None in hs or len(bs) != 1 or None in bs:
            access_ok = False
    adaptive_keys = {k for k, arms in by_key.items() if "adaptive_m53_mesh" in arms}
    arch_metrics = {}
    e_issues = []
    for arch in M53_BASELINES:
        common = [k for k in sorted(adaptive_keys) if arch in by_key[k]]
        if not common:
            e_issues.append(f"missing baseline {arch}"); continue
        cost = sum(float(by_key[k][arch].get("acquisition_seconds", 0)) for k in common)
        accs = [A(by_key[k][arch]) for k in common]
        diffs = [A(by_key[k]["adaptive_m53_mesh"]) - A(by_key[k][arch]) for k in common]
        arch_metrics[arch] = {"cost": cost, "mean_accuracy": mean(accs),
                              "mean_diff": mean(diffs)}
    am = arch_metrics.get("adaptive_m53_mesh")
    margin = float(th["gate_e_competitive"].get("accuracy_margin", 0.02))
    qualified = {a: m for a, m in arch_metrics.items()
                 if a in CONVENTIONAL and m.get("mean_diff") is not None and
                 m["mean_diff"] <= margin}
    best = min(qualified.items(), key=lambda kv: kv[1]["cost"]) \
        if qualified else (None, None)
    frontier = []
    pts = [(a, m) for a, m in arch_metrics.items() if m["mean_accuracy"] is not None]
    for a, m in pts:
        dom = any(a2 != a and m2["mean_accuracy"] >= m["mean_accuracy"] and
                  m2["cost"] <= m["cost"] and
                  (m2["mean_accuracy"] > m["mean_accuracy"] or m2["cost"] < m["cost"])
                  for a2, m2 in pts)
        if not dom:
            frontier.append(a)
    on_frontier = "adaptive_m53_mesh" in frontier
    if best[1]:
        e_red = 1 - am["cost"] / max(1e-9, best[1]["cost"]) if am else None
        e_ok = bool(integrity and not e_issues and access_ok and am and
                    e_red is not None and e_red >= float(
                        th["gate_e_competitive"]["min_cost_reduction"]) and on_frontier)
    else:
        others = [m for a, m in arch_metrics.items() if a != "adaptive_m53_mesh"]
        e_red = None
        e_ok = bool(integrity and not e_issues and access_ok and am and others and
                    am["mean_accuracy"] >= max(m["mean_accuracy"] for m in others) + margin and
                    am["cost"] <= min(m["cost"] for m in others) and on_frontier)
    checks["E"] = {"satisfied": e_ok, "qualified": sorted(qualified),
                   "best": best[0], "cost_reduction": e_red, "frontier": frontier,
                   "arch_metrics": arch_metrics}
    # F
    f_rows = []
    f_bad = []
    for r in R("F"):
        if not r.get("_valid"):
            f_bad.append("invalid acq"); continue
        ret = _mixed_rows(r.get("retention_predictions"),
                          r.get("task_kind", "categorical"), r.get("tolerance", .05))
        mix = _mixed_rows(r.get("mixed_predictions"),
                          r.get("task_kind", "categorical"), r.get("tolerance", .05))
        if not ret["valid"] or not mix["valid"]:
            f_bad.append("invalid retention/mixed"); continue
        dup = r.get("duplicates_created")
        if not (isinstance(dup, int) and not isinstance(dup, bool) and dup == 0):
            f_bad.append("duplicates")
        f_rows.append((A(r), ret["accuracy"], mix["accuracy"], r))
    f_acq = mean([x[0] for x in f_rows])
    f_ret = mean([x[1] for x in f_rows])
    f_mix = mean([x[2] for x in f_rows])
    f_fams = {str(x[3].get("benchmark_family")) for x in f_rows}
    f_seeds = {x[3].get("seed") for x in f_rows}
    f_ok = bool(integrity and not f_bad and len(f_rows) >= int(
        th["gate_f_continual"]["min_opportunities"]) and len(f_fams) >= 2 and
        len(f_seeds) >= 5 and f_acq is not None and f_ret is not None and
        f_mix is not None and
        f_acq >= float(th["gate_f_continual"]["acquisition_min"]) and
        1 - f_ret <= float(th["gate_f_continual"]["degradation_max"]) and
        f_mix >= float(th["gate_f_continual"]["mixed_min"]))
    checks["F"] = {"satisfied": f_ok, "acq": f_acq, "ret": f_ret, "mix": f_mix}
    # G
    g_by = {}
    for r in R("G"):
        g_by.setdefault(str(r.get("ablation_name")), {})[
            (r.get("seed"), r.get("scenario"))] = r
    full = g_by.get("full_adaptive_m53", {})
    g_issues = []
    expected_ab = ("no_persistent_memory", "no_concept_retrieval",
                   "no_related_adaptation", "no_compositional_reuse",
                   "no_symbolic_discovery", "no_neural_fallback",
                   "no_uncertainty_abstention", "no_progressive_budget_allocation")
    for label in expected_ab:
        diff = sum(1 for k, r in g_by.get(label, {}).items()
                   if k in full and (r.get("decision"), r.get("model_family"),
                                     tuple(r.get("stages_executed") or [])) !=
                   (full[k].get("decision"), full[k].get("model_family"),
                    tuple(full[k].get("stages_executed") or [])))
        if diff < 1:
            g_issues.append("behavior " + label)
    reuse_benefit = 0
    for label, roles in (
        ("no_persistent_memory", {"related", "composition", "context"}),
        ("no_concept_retrieval", {"related", "composition", "context"}),
        ("no_related_adaptation", {"related", "composition", "context"}),
        ("no_compositional_reuse", {"composition"}),
    ):
        fc = sum(float(r.get("acquisition_seconds", 0)) for r in full.values()
                 if r.get("ablation_role") in roles)
        fa = [A(r) for r in full.values() if r.get("ablation_role") in roles]
        ac = sum(float(r.get("acquisition_seconds", 0))
                 for r in g_by.get(label, {}).values()
                 if r.get("ablation_role") in roles)
        aa = [A(r) for r in g_by.get(label, {}).values()
              if r.get("ablation_role") in roles]
        red = 1 - fc / max(1e-9, ac) if ac > 0 else None
        ad = (mean(fa) - mean(aa)) if fa and aa else None
        if red is not None and ad is not None and red >= float(
                th["gate_g_reuse"]["min_cost_reduction"]) and ad >= -float(
                th["gate_g_reuse"]["max_accuracy_degradation"]):
            reuse_benefit += 1
    nf = [A(r) for r in full.values() if r.get("ablation_role") == "neural"]
    nn = [A(r) for r in g_by.get("no_neural_fallback", {}).values()
          if r.get("ablation_role") == "neural"]
    ngain = (mean(nf) - mean(nn)) if nf and nn else None
    full_ctrl = sum(1 for r in full.values() if r.get("ablation_role") == "control_abstain"
                    and r.get("accepted") is True)
    noabs_ctrl = sum(1 for r in g_by.get("no_uncertainty_abstention", {}).values()
                     if r.get("ablation_role") == "control_abstain" and
                     r.get("accepted") is True)
    reuse_dec = sum(1 for r in full.values()
                    if r.get("decision") in ("REUSE", "ADAPT", "COMPOSE") or
                    str(r.get("model_family") or "").startswith(
                        ("adapted", "composed", "threshold_symbolic")))
    g_ok = bool(integrity and full and not g_issues and reuse_dec > 0 and
                reuse_benefit >= int(th["gate_g_reuse"].get(
                    "min_reuse_ablations_benefiting", 3)) and ngain is not None and
                ngain >= float(th["gate_g_reuse"].get("min_neural_accuracy_gain", .2)) and
                full_ctrl == 0 and noabs_ctrl > 0)
    checks["G"] = {"satisfied": g_ok, "reuse_benefit": reuse_benefit,
                   "neural_gain": ngain, "full_ctrl": full_ctrl,
                   "noabs_ctrl": noabs_ctrl}
    # H
    h_all = R("H")
    q_rows = [r for r in h_all if r.get("quarantine_event") is not None]
    p_rows = [r for r in h_all if r.get("quarantine_event") is None]
    q_ok = False
    h_issues = []
    for row in q_rows:
        ev = row["quarantine_event"]
        ref = ev.get("artifact") if isinstance(ev, Mapping) else None
        path = Path(str(ref or "")); path = path if path.is_absolute() else root / path
        if ref not in (row.get("artifact_hashes") or {}) or not path.exists() or \
                sha256_file(path) != row["artifact_hashes"].get(ref):
            h_issues.append("qlog"); continue
        log = load_json(path)
        preds = row.get("predictions") or []
        pv = preds[0].get("predicted") if preds else None
        ov = preds[0].get("observed") if preds else None
        if bool(pv != ov and log.get("status_before") == "ACTIVE" and
                log.get("status_after") == "QUARANTINED" and
                log.get("rollback_restored") is True and
                log.get("observation_source") == "external" and
                log.get("duplicate_control_rejected") is True and
                log.get("observation_sequence", 0) > log.get("promotion_sequence", 0) and
                log.get("controller_quarantine_decision") == "QUARANTINE"):
            q_ok = True
        else:
            h_issues.append("qlog failed")
    promoted = [r for r in p_rows if r.get("promoted") is True]
    false_count = 0
    for r in promoted:
        exp_abstain = r.get("identifiable") is False or \
            r.get("expected_behavior") == "abstain"
        thr_acc = 0.85 if r.get("task_kind") == "categorical" else 0.80
        if not r.get("_valid") or exp_abstain or A(r) < thr_acc:
            false_count += 1
    fpr = false_count / len(promoted) if promoted else None
    upper = _exact_upper(false_count, len(promoted)) if promoted else None
    controls = [r for r in p_rows if r.get("identifiable") is False or
                r.get("expected_behavior") == "abstain"]
    abst = sum(1 for r in controls if r.get("promoted") is not True)
    crate = abst / len(controls) if controls else None
    h_ok = bool(integrity and not h_issues and q_ok and promoted and fpr is not None and
                fpr <= float(th["gate_h_promotion"]["false_promotion_rate_max"]) and
                upper is not None and upper <= float(
                    th["gate_h_promotion"].get("confidence_upper_max", .05)) and
                crate is not None and crate >= float(
                    th["gate_h_promotion"].get("min_abstention_rate", .95)) and
                len({r.get("seed") for r in p_rows}) >= 5)
    checks["H"] = {"satisfied": h_ok, "promoted": len(promoted),
                   "false": false_count, "upper": upper, "abstention": crate,
                   "quarantine": q_ok}
    # I
    i_all = R("I")
    i_adapt = [r for r in i_all if r.get("architecture") == "adaptive_m53_mesh"]
    i_bad = []
    for r in i_adapt:
        if not r.get("_valid"):
            i_bad.append("invalid")
        if set(r.get("train_input_keys") or []) & set(r.get("test_input_keys") or []) or \
                not r.get("test_input_keys"):
            i_bad.append("keys")
        ref = r.get("accepted_model_artifact")
        if not isinstance(ref, str) or ref not in (r.get("artifact_hashes") or {}):
            i_bad.append("artifact")
    per_arch = {}
    for r in i_all:
        per_arch.setdefault(str(r.get("architecture")), []).append(A(r))
    idepths = {r.get("depth") for r in i_adapt if r.get("depth") is not None}
    i_acc = mean([A(r) for r in i_adapt])
    i_ok = bool(integrity and not i_bad and len(i_adapt) >= 5 and
                len({str(r.get("benchmark_family")) for r in i_adapt}) >= 2 and
                len({r.get("seed") for r in i_adapt}) >= 5 and
                {1, 3, 5, 10, 20} <= idepths and
                any(r.get("role_permutation") is True for r in i_adapt) and
                len(per_arch) >= 2 and i_acc is not None and
                i_acc >= float(th["gate_i_composition"]["min_accuracy"]))
    checks["I"] = {"satisfied": i_ok, "adaptive_accuracy": i_acc,
                   "per_arch": {k: mean(v) for k, v in per_arch.items()}}
    # J
    j_all = R("J")
    j_pred = [r for r in j_all if r.get("record_type") == "prediction"]
    j_plan = [r for r in j_all if r.get("record_type") == "planning_attempt"]
    j_ctrl = [r for r in j_all if r.get("record_type") == "negative_control"]
    j_issues = []
    pred_acc = mean([A(r) for r in j_pred if r.get("_valid")])
    eligible = success = 0
    cats = set()
    counts = {"success": 0, "failed": 0, "invalid": 0, "no_plan": 0,
              "abstention": 0, "internal_fail": 0}
    for r in j_plan:
        expected = str(r.get("task_expected", ""))
        cats.add(expected)
        exp_elig = expected in ("solvable", "requires_collision", "changing_conditions")
        if bool(r.get("eligible_for_planning")) != exp_elig:
            j_issues.append("eligibility")
        attempted = bool(r.get("plan_attempted"))
        if attempted:
            if exp_elig:
                eligible += 1
            ref = r.get("planning_log")
            if not isinstance(ref, Mapping) or not ref.get("artifact"):
                j_issues.append("missing log"); counts["invalid"] += 1; continue
            rel = str(ref["artifact"])
            path = Path(rel) if Path(rel).is_absolute() else root / rel
            if rel not in (r.get("artifact_hashes") or {}) or not path.exists() or \
                    sha256_file(path) != row_hash(r, rel):
                j_issues.append("bad log hash"); counts["invalid"] += 1; continue
            log = load_json(path)
            ver = _verify_plan(log)
            if not ver["valid"]:
                j_issues.append("log verification"); counts["invalid"] += 1; continue
            if ver["goal_reached"]:
                counts["success"] += 1
                if exp_elig:
                    success += 1
            else:
                counts["failed"] += 1
                if r.get("internal_predicted_goal_reached"):
                    counts["internal_fail"] += 1
        else:
            if expected in ("unreachable", "resource_constrained"):
                counts["abstention"] += 1
            else:
                counts["no_plan"] += 1
                if exp_elig:
                    eligible += 1
    rate = success / eligible if eligible else None
    required_controls = {"invalid_action", "wrong_prediction", "unreachable_goal",
                         "unexpected_change"}
    types = set()
    ctrl_ok = True
    for r in j_ctrl:
        ctype = str(r.get("control_type", ""))
        types.add(ctype)
        log = r.get("control_evidence")
        if r.get("designated_before_execution") is not True or \
                r.get("negative_control") is not True or not isinstance(log, Mapping):
            ctrl_ok = False; continue
        if ctype == "invalid_action":
            ok = (log.get("action") not in (log.get("legal_actions") or []) and
                  log.get("rejected") is True and log.get("error_seen") is True)
        elif ctype == "wrong_prediction":
            d = derive_predictions(r)
            ok = bool(d["valid"] and d["accuracy"] is not None and d["accuracy"] < 1.0)
        elif ctype == "unreachable_goal":
            ok = (log.get("plan_found") is False and
                  log.get("goal_reachable") is False and
                  log.get("task_expected") == "unreachable")
        elif ctype == "unexpected_change":
            term = log.get("terminal_state") or {}
            goal = log.get("goal") or []
            ok = (log.get("perturbation_applied") is True and len(goal) == 2 and not (
                abs(float(term.get("x", 1e9)) - float(goal[0])) <= 0.5 and
                abs(float(term.get("v", 1e9)) - float(goal[1])) <= 0.5))
        else:
            ok = False
        ctrl_ok = ctrl_ok and bool(ok)
    req_cats = {"solvable", "requires_collision", "changing_conditions",
                "unreachable", "resource_constrained"}
    j_ok = bool(integrity and not j_issues and pred_acc is not None and
                pred_acc >= float(th["gate_j_external"]["prediction_accuracy_min"]) and
                len({str(r.get("benchmark_family")) for r in j_pred if r.get("_valid")}) >= 2 and
                len({r.get("seed") for r in j_pred if r.get("_valid")}) >= 5 and
                eligible > 0 and rate is not None and
                rate >= float(th["gate_j_external"]["plan_success_min"]) and
                required_controls <= types and ctrl_ok and req_cats <= cats)
    checks["J"] = {"satisfied": j_ok, "pred_acc": pred_acc, "rate": rate,
                   "counts": counts, "controls": sorted(types)}
    # K
    k_rows = R("K")
    k_details = []
    for r in k_rows:
        metric = r.get("claim_metric")
        d = derive_predictions(r) if r.get("predictions") else {"valid": False}
        if r.get("claim_metric_from_predictions"):
            metric = d["accuracy"] if d["valid"] else None
        if r.get("blocked") is True or metric is None:
            cls = "BLOCKED"
        else:
            v, q = r.get("verified_threshold"), r.get("qualified_threshold")
            if v is None or q is None:
                cls = "BLOCKED"
            elif metric >= float(v):
                cls = "VERIFIED"
            elif metric >= float(q):
                cls = "QUALIFIED"
            else:
                cls = "INVALIDATED"
        k_details.append({"milestone": r.get("milestone"), "classification": cls})
    present = {str(d["milestone"]) for d in k_details}
    hist_ok = bool(integrity and {"M2.3", "M3", "M4", "M5"} <= present and k_details and
                   all(d["classification"] in ("VERIFIED", "QUALIFIED") for d in k_details) and
                   any(d["milestone"] == "M5" and d["classification"] == "VERIFIED"
                       for d in k_details))
    neural_supported = 0
    for fam in sorted({str(k[0]) for k in adaptive_keys}):
        diffs = [A(by_key[k]["independent_neural_matched"]) -
                 A(by_key[k]["symbolic_cached"]) for k in sorted(adaptive_keys)
                 if str(k[0]) == fam and "independent_neural_matched" in by_key[k] and
                 "symbolic_cached" in by_key[k]]
        if len(diffs) >= 5:
            ci = paired_bootstrap(diffs)
            if ci["mean"] is not None and ci["mean"] >= float(
                    th["gate_k_regression"].get("min_neural_advantage", .05)) and \
                    ci["ci95"][0] is not None and ci["ci95"][0] > 0:
                neural_supported += 1
    neural_ok = neural_supported >= int(
        th["gate_k_regression"].get("min_neural_families", 2))
    k_ok = bool(integrity and hist_ok and neural_ok and
                (f_ok or (f_ret is not None and f_ret >= 0.98 and
                          f_mix is not None and f_mix >= 0.85)) and q_ok)
    checks["K"] = {"satisfied": k_ok,
                   "status": ("PASSED" if k_ok else
                              "BLOCKED" if any(d["classification"] == "BLOCKED"
                                               for d in k_details) else
                              "REGRESSION_OR_INCOMPLETE"),
                   "historical": hist_ok, "neural": neural_ok}
    status = {f"gate_{k.lower()}": bool(v["satisfied"]) for k, v in checks.items()}
    decision = decide(status, checks)
    return {"schema_version": "meshconcept-m53-reviewer-score-v1",
            "gate_status": status, "gate_checks": checks,
            "record_issues": issues, "integrity_ok": integrity,
            "all_passed": all(status.values()), "decision": decision}


def row_hash(row, rel):
    return (row.get("artifact_hashes") or {}).get(rel)


def decide(status, checks):
    if not status.get("gate_a") or not status.get("gate_b"):
        return "BLOCKED"
    if str((checks.get("K") or {}).get("status", "")) == "BLOCKED":
        return "BLOCKED"
    if all(status.values()) and len(status) >= 11:
        return "PROCEED"
    if not status.get("gate_c") and not status.get("gate_g"):
        return "STOP"
    if not status.get("gate_e"):
        e = checks.get("E") or {}
        am = (e.get("arch_metrics") or {}).get("adaptive_m53_mesh")
        if am is not None:
            for arch in e.get("qualified") or []:
                m = (e.get("arch_metrics") or {}).get(arch)
                if m and m.get("cost") is not None and am.get("cost") is not None and \
                        float(m["cost"]) <= float(am["cost"]) + 1e-9:
                    return "PIVOT"
    return "REVISE"


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: python scripts/m53_independent_score.py "
                         "RAW_JSON PROTOCOL_JSON ARTIFACT_ROOT")
    raw = load_json(Path(sys.argv[1]))
    protocol = load_json(Path(sys.argv[2]))
    print(json.dumps(score(raw, protocol, sys.argv[3]), indent=2, default=str))


if __name__ == "__main__":
    main()
