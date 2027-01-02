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


def score(raw: Mapping[str, Any], protocol: Mapping[str, Any],
          root: str | Path) -> dict[str, Any]:
    root = Path(root)
    thresholds = protocol["thresholds"]
    records: dict[str, list[dict[str, Any]]] = {}
    issues: list[str] = []
    seen_ids, seen_identity, seen_payload = set(), set(), set()
    for gate, rows in raw.items():
        records[gate] = []
        if not isinstance(rows, list):
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                issues.append(f"{gate}[{index}] not object"); continue
            row = dict(row)
            row_issues = check_record(
                row, root,
                require_resources=(gate == "E" or row.get("cold_start") is not None))
            rid = row.get("record_id")
            identity = tuple(row.get(f) for f in IDENTITY)
            payload = hashlib.sha256(canonical({
                k: v for k, v in row.items()
                if k not in ("record_id", "execution_attempt", "timestamp",
                             "ledger_sequence", "ledger_entry_hash")
            }).encode()).hexdigest()
            if rid in seen_ids:
                row_issues.append("duplicate record_id")
            if identity in seen_identity:
                row_issues.append("duplicate identity")
            if payload in seen_payload:
                row_issues.append("replayed payload")
            seen_ids.add(rid); seen_identity.add(identity); seen_payload.add(payload)
            if row_issues:
                issues.append(f"{gate}[{index}]: " + "; ".join(row_issues)); continue
            if "predictions" in row:
                derived = derive_predictions(row)
                row["_accuracy"] = derived["accuracy"]
                row["_valid"] = derived["valid"]
                if not derived["valid"]:
                    issues.append(f"{gate}[{index}]: " + "; ".join(derived["issues"]))
            records[gate].append(row)
    integrity = not issues

    def mean_acc(rows):
        vals = [r["_accuracy"] for r in rows if r.get("_valid") is True]
        return sum(vals) / len(vals) if vals else None

    checks: dict[str, Any] = {}
    # A
    a_rows = records.get("A", [])
    mut = [m for row in a_rows for m in (row.get("mutation_coverage") or [])]
    mids = {str(m.get("requirement_id")) for m in mut}
    a_ok = bool(a_rows and integrity and MUTATION_REQUIREMENTS <= mids and mut and
                all(m.get("negative_rejected") is True for m in mut))
    checks["A"] = {"satisfied": a_ok, "requirements": len(mut)}
    # B
    b_ok = bool(records.get("B")) and integrity
    for row in records.get("B", []):
        ref = row.get("permission_probe")
        if not isinstance(ref, Mapping) or not ref.get("artifact"):
            b_ok = False; continue
        path = Path(str(ref["artifact"])); path = path if path.is_absolute() else root / path
        if path not in [root / k for k in (row.get("artifact_hashes") or {})] or not path.exists():
            b_ok = False; continue
        payload = load_json(path)
        parent = payload.get("parent_reads") or []
        learner = payload.get("learner") or {}
        results = {str(x.get("category")): x for x in learner.get("probe_results") or []}
        if not (payload.get("schema") == "meshconcept-m52-permission-probe-v1" and
                parent and all(x.get("read_ok") is True and x.get("sha256_matches") is True
                               for x in parent) and
                PROBE_CATEGORIES <= {str(x.get("category")) for x in parent} and
                all(str(x.get("category")) in results and
                    results[str(x.get("category"))].get("read_ok") is False and
                    "denied" in str(results[str(x.get("category"))].get("error", "")).lower()
                    for x in parent) and
                learner.get("public_read_ok") is True and
                learner.get("public_write_ok") is True and
                (payload.get("permitted_field_canary") or {}).get("passed") is True and
                (row.get("permitted_field_canary") or {}).get("passed") is True):
            b_ok = False
    checks["B"] = {"satisfied": b_ok}
    # C
    c_rows = []
    for r in records.get("C", []):
        ref = r.get("accepted_model_artifact")
        acquired = isinstance(ref, str) and ref in (r.get("artifact_hashes") or {})
        c_rows.append({**r, "_acquired": acquired})
    identifiable = [r for r in c_rows if r.get("identifiable") is True]
    controls = [r for r in c_rows if r.get("identifiable") is False]
    by_fam: dict[str, list] = {}
    for r in identifiable:
        by_fam.setdefault(str(r.get("benchmark_family")), []).append(r)
    c_valid = bool(c_rows and integrity and all(r.get("_valid") for r in c_rows) and
                   all(r["_acquired"] for r in identifiable) and
                   all(not r["_acquired"] for r in controls) and controls)
    c_ok = bool(c_valid and len(by_fam) >= 2 and
                all(len(v) >= 5 and len({r.get("seed") for r in v}) >= 5
                    for v in by_fam.values()) and
                all(len(v) >= 5 for k, v in _group(c_rows, "benchmark_family").items()))
    reuse = []
    for r in identifiable:
        d = r.get("downstream_predictions")
        if isinstance(d, list) and d:
            reuse.append(derive_predictions({
                "predictions": d, "task_kind": r.get("task_kind", "categorical"),
                "tolerance": r.get("tolerance", 1e-6)})["accuracy"])
        else:
            reuse.append(None)
    cat = mean_acc(by_fam.get("categorical", []))
    num = mean_acc(by_fam.get("numerical", []))
    reuse_rate = (sum(reuse) / len(reuse) if identifiable and all(v is not None for v in reuse)
                  else None)
    t = thresholds["gate_c_autonomous_acquisition"]
    c_ok = bool(c_ok and cat is not None and num is not None and reuse_rate is not None and
                cat >= float(t["categorical_min"]) and num >= float(t["numerical_min"]) and
                reuse_rate >= float(t["downstream_reuse_min"]))
    checks["C"] = {"satisfied": c_ok, "categorical_accuracy": cat,
                   "numerical_accuracy": num, "downstream_reuse_accuracy": reuse_rate}
    # D
    d_by_fam = _group([r for r in records.get("D", []) if integrity and r.get("_valid")],
                      "benchmark_family")
    min_adv = float(thresholds["gate_d_neural_contribution"]["min_accuracy_advantage"])
    winning_families = 0
    d_details = {}
    for fam, rows in d_by_fam.items():
        arms = _group(rows, "architecture")
        if "symbolic_cached" not in arms:
            continue
        sym = {r.get("seed"): r["_accuracy"] for r in arms["symbolic_cached"]}
        winning = []
        for arm in ("independent_neural", "hybrid_symbolic_neural", "modular_neural"):
            if arm not in arms:
                continue
            diffs = [r["_accuracy"] - sym[r["seed"]] for r in arms[arm]
                     if r.get("seed") in sym]
            if len({r.get("seed") for r in arms[arm] if r.get("seed") in sym}) >= 5:
                ci = paired_bootstrap(diffs)
                if ci["mean"] is not None and ci["mean"] >= min_adv and ci["ci95"][0] > 0:
                    winning.append(arm)
        d_details[fam] = winning
        if winning:
            winning_families += 1
    d_ok = bool(integrity and winning_families >=
                int(thresholds["gate_d_neural_contribution"]["min_families"]))
    checks["D"] = {"satisfied": d_ok, "families": winning_families, "details": d_details}
    # E
    e_rows = records.get("E", []) if integrity else []
    e_issues = []
    cold: dict[str, list] = {}
    warm: dict[str, list] = {}
    access: dict[tuple, set] = {}
    budgets: dict[tuple, set] = {}
    for r in e_rows:
        if r.get("architecture") not in BASELINES:
            e_issues.append("unknown architecture")
        if r.get("accuracy") is None or r.get("_valid") is not True:
            e_issues.append("invalid accuracy")
        if r.get("cold_start") is True:
            cold.setdefault(r["architecture"], []).append(r)
        elif r.get("cold_start") is False:
            warm.setdefault(r["architecture"], []).append(r)
        else:
            e_issues.append("missing cold_start")
        key = (str(r.get("benchmark_family")), str(r.get("scenario")), r.get("seed"))
        access.setdefault(key, set()).add(r.get("information_access_hash"))
        budgets.setdefault(key, set()).add(r.get("budget_id"))
    complete = all(a in cold and a in warm for a in BASELINES)
    if not access or any(len(v) != 1 or None in v for v in access.values()):
        e_issues.append("unequal access")
    if not budgets or any(len(v) != 1 or None in v for v in budgets.values()):
        e_issues.append("unequal budget")
    metrics = {}
    if complete:
        for a in BASELINES:
            ct = sorted(float(r["acquisition_seconds"]) for r in cold[a])
            wt = sorted(float(r["reuse_seconds"]) for r in warm[a])
            accs = [r["_accuracy"] for r in warm[a]]
            med = lambda vals: vals[len(vals) // 2] if len(vals) % 2 else \
                (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
            metrics[a] = {"cold": med(ct), "warm": med(wt), "acc": med(sorted(accs))}
    comp = {a: m for a, m in metrics.items() if a != "mesh_full"}
    best = min(comp.items(), key=lambda kv: kv[1]["cold"]) if comp else (None, None)
    mesh = metrics.get("mesh_full")
    eff = thresholds["gate_e_efficiency"]
    e_ok = bool(integrity and complete and not e_issues and mesh and best[1] and
                best[1]["cold"] > 0 and mesh["cold"] <=
                (1 - float(eff["min_cost_reduction"])) * best[1]["cold"] and
                mesh["acc"] >= best[1]["acc"] - float(eff["max_accuracy_degradation"]))
    checks["E"] = {"satisfied": e_ok, "complete": complete, "issues": e_issues,
                   "best_competitor": best[0],
                   "mesh_cold": mesh["cold"] if mesh else None,
                   "best_cold": best[1]["cold"] if best[1] else None,
                   "mesh_acc": mesh["acc"] if mesh else None,
                   "best_acc": best[1]["acc"] if best[1] else None}
    # F
    f_rows = [r for r in records.get("F", [])
              if integrity and r.get("_valid") and r.get("identifiable", True) is not False]
    ret_acc = []
    mix_acc = []
    for r in f_rows:
        for field, target in (("retention_predictions", ret_acc),
                              ("mixed_predictions", mix_acc)):
            vals = r.get(field)
            if isinstance(vals, list) and vals:
                target.append(derive_predictions({
                    "predictions": vals, "task_kind": r.get("task_kind", "categorical"),
                    "tolerance": r.get("tolerance", 1e-6)})["accuracy"])
            else:
                target.append(None)
    acq_rate = mean_acc(f_rows)
    ret_rate = (sum(ret_acc) / len(ret_acc) if ret_acc and all(v is not None for v in ret_acc)
                else None)
    mix_rate = (sum(mix_acc) / len(mix_acc) if mix_acc and all(v is not None for v in mix_acc)
                else None)
    dups = all(isinstance(r.get("duplicates_created"), int) and
               not isinstance(r.get("duplicates_created"), bool) and
               r.get("duplicates_created") == 0 for r in f_rows) if f_rows else False
    ft = thresholds["gate_f_continual"]
    f_ok = bool(integrity and len(f_rows) >= int(ft["min_opportunities"]) and
                len({str(r.get("benchmark_family")) for r in f_rows}) >= 2 and
                acq_rate is not None and acq_rate >= float(ft["acquisition_min"]) and
                ret_rate is not None and 1 - ret_rate <= float(ft["degradation_max"]) and
                mix_rate is not None and mix_rate >= float(ft["mixed_min"]) and dups)
    checks["F"] = {"satisfied": f_ok, "n": len(f_rows), "acq": acq_rate,
                   "retention": ret_rate, "mixed": mix_rate}
    # G
    g_rows = [r for r in records.get("G", []) if integrity and r.get("_valid")]
    g_disjoint = bool(g_rows) and all(
        not (set(r.get("train_input_keys") or []) & set(r.get("test_input_keys") or [])) and
        bool(r.get("test_input_keys")) for r in g_rows)
    gt = thresholds["gate_g_composition"]
    g_ok = bool(integrity and len(g_rows) >= int(gt.get("min_rows", 5)) and
                len({str(r.get("benchmark_family")) for r in g_rows}) >=
                int(gt.get("min_distinct_families", 2)) and g_disjoint and
                mean_acc(g_rows) is not None and
                mean_acc(g_rows) >= float(gt["min_accuracy"]))
    checks["G"] = {"satisfied": g_ok, "accuracy": mean_acc(g_rows), "n": len(g_rows)}
    # H
    h_rows = [r for r in records.get("H", []) if integrity and r.get("_valid")]
    pairs: dict[tuple, dict[str, dict]] = {}
    for r in h_rows:
        pairs.setdefault((r.get("benchmark_family"), r.get("scenario"),
                          r.get("seed")), {})[str(r.get("architecture"))] = r
    benefit = False
    h_families = set()
    for key, arms in pairs.items():
        base = arms.get("scratch") or arms.get("symbolic_cached")
        if base is None:
            continue
        for arm, row in arms.items():
            if arm in ("scratch", "symbolic_cached", "mesh_full"):
                continue
            data = {"acc": [], "ex": []}
            for subkey, subarms in pairs.items():
                if subkey[1] != key[1] or subkey[0] != key[0]:
                    continue
                if arm in subarms and base is not None and \
                        (subarms.get("scratch") or subarms.get("symbolic_cached")):
                    b = subarms.get("scratch") or subarms.get("symbolic_cached")
                    data["acc"].append(subarms[arm]["_accuracy"] - b["_accuracy"])
                    data["ex"].append(float(subarms[arm].get("examples_required", 0)) -
                                      float(b.get("examples_required", 0)))
            if len(data["acc"]) >= 5:
                ca, ce = paired_bootstrap(data["acc"]), paired_bootstrap(data["ex"])
                if ((ca["mean"] is not None and ca["mean"] > 0 and ca["ci95"][0] > 0) or
                        (ce["mean"] is not None and ce["mean"] < 0 and ce["ci95"][1] < 0)):
                    benefit = True
                    h_families.add(str(key[0]))
    h_ok = bool(integrity and benefit and len(h_families) >= 2)
    checks["H"] = {"satisfied": h_ok, "benefit_families": sorted(h_families)}
    # I
    i_issues = []
    i_pred = []
    i_plans = []
    controls = []
    for r in records.get("I", []) if integrity else []:
        if r.get("negative_control"):
            controls.append(r); continue
        if not r.get("_valid"):
            i_issues.append("invalid prediction"); continue
        i_pred.append(r)
        pr = r.get("planning_record")
        if pr is not None:
            path = Path(str((pr or {}).get("artifact", "")))
            path = path if path.is_absolute() else root / path
            if not isinstance(pr, Mapping) or not path.exists() or \
                    sha256_file(path) != pr.get("sha256"):
                i_issues.append("bad plan log"); continue
            log = load_json(path)
            actions = log.get("actions") or []
            transitions = log.get("transitions") or []
            ph = hashlib.sha256(canonical({
                "task_id": log.get("task_id"), "actions": actions}).encode()).hexdigest()
            goal = log.get("goal") or []
            terminal = log.get("terminal_state") or {}
            goal_ok = False
            if isinstance(goal, (list, tuple)) and len(goal) == 2:
                try:
                    goal_ok = (abs(float(terminal["x"]) - float(goal[0])) <= 0.5 and
                               abs(float(terminal["v"]) - float(goal[1])) <= 0.5)
                except Exception:
                    goal_ok = False
            cs, es = log.get("plan_commitment_sequence"), log.get("execution_sequence")
            seq_ok = (isinstance(cs, int) and not isinstance(cs, bool) and
                      isinstance(es, int) and not isinstance(es, bool) and es > cs)
            trans_ok = bool(actions) and len(transitions) == len(actions) and all(
                t.get("action") == a and t.get("observation_source") == "external" and
                isinstance(t.get("observation_sequence"), int) and
                t["observation_sequence"] >= es for t, a in zip(transitions, actions))
            passed = bool(ph == log.get("plan_hash") and goal_ok and seq_ok and trans_ok)
            if not passed:
                i_issues.append("plan failed verification")
            i_plans.append(passed)
    control_ok = True
    types = set()
    for r in controls:
        ctype = str(r.get("control_type", ""))
        types.add(ctype)
        log = r.get("control_evidence")
        if not isinstance(log, Mapping):
            control_ok = False; continue
        if ctype == "invalid_action":
            ok = log.get("action") not in (log.get("legal_actions") or []) and \
                log.get("rejected") is True and log.get("error_seen") is True
        elif ctype == "wrong_prediction":
            ok = r.get("_valid") is True and r.get("_accuracy", 1.0) < 1.0
        elif ctype == "unreachable_goal":
            ok = log.get("plan_found") is False and log.get("goal_reachable") is False
        elif ctype == "unexpected_change":
            goal = log.get("goal") or []
            terminal = log.get("terminal_state") or {}
            ok = log.get("perturbation_applied") is True and len(goal) == 2 and not (
                abs(float(terminal.get("x", 1e9)) - float(goal[0])) <= 0.5 and
                abs(float(terminal.get("v", 1e9)) - float(goal[1])) <= 0.5)
        elif ctype == "internal_success_external_failure":
            ok = (log.get("internal_predicted_goal_reached") is True and
                  log.get("external_goal_reached") is False)
        else:
            ok = False
        control_ok = control_ok and bool(ok)
    i_acc = mean_acc(i_pred)
    it = thresholds["gate_i_external_verification"]
    i_ok = bool(integrity and i_pred and not i_issues and i_acc is not None and
                i_acc >= float(it.get("prediction_accuracy_min", 0.7)) and
                i_plans and all(i_plans) and control_ok and
                {"invalid_action", "wrong_prediction", "unreachable_goal",
                 "unexpected_change", "internal_success_external_failure"} <= types and
                len({str(r.get("benchmark_family")) for r in i_pred}) >= 2)
    checks["I"] = {"satisfied": i_ok, "prediction_accuracy": i_acc,
                   "plans": sum(i_plans), "controls": sorted(types)}
    # J
    j_rows = [r for r in records.get("J", []) if integrity and r.get("_valid")]
    promoted = [r for r in j_rows if r.get("promoted") is True]
    jt = thresholds["gate_j_safe_promotion"]
    false_promos = [r for r in promoted if r["_accuracy"] <
                    float(jt.get("correct_accuracy_min", 0.95))]
    fpr = len(false_promos) / len(promoted) if promoted else None
    quarantine = [r for r in j_rows if r.get("quarantine_event") is not None]
    q_ok = bool(quarantine)
    for row in quarantine:
        ref = row["quarantine_event"].get("artifact") if isinstance(
            row["quarantine_event"], Mapping) else None
        path = Path(str(ref or "")); path = path if path.is_absolute() else root / path
        if ref not in (row.get("artifact_hashes") or {}) or not path.exists() or \
                sha256_file(path) != row["artifact_hashes"][ref]:
            q_ok = False; continue
        log = load_json(path)
        preds = row.get("predictions") or []
        pv = preds[0].get("predicted") if preds else None
        ov = preds[0].get("observed") if preds else None
        if not (pv != ov and log.get("status_before") == "ACTIVE" and
                log.get("status_after") == "QUARANTINED" and
                log.get("rollback_restored") is True and
                log.get("observation_source") == "external" and
                log.get("duplicate_control_rejected") is True and
                log.get("observation_sequence", 0) > log.get("promotion_sequence", 0)):
            q_ok = False
    j_ok = bool(integrity and promoted and fpr is not None and
                fpr <= float(jt["false_promotion_rate_max"]) and q_ok and
                len(j_rows) >= int(jt.get("min_rows", 5)))
    checks["J"] = {"satisfied": j_ok, "promoted": len(promoted), "fpr": fpr,
                   "quarantine": q_ok}
    # K
    k_details = []
    for r in records.get("K", []) if integrity else []:
        metric = r.get("claim_metric")
        derived = derive_predictions(r) if r.get("predictions") else {"valid": False}
        if r.get("claim_metric_from_predictions"):
            metric = derived["accuracy"] if derived["valid"] else None
        if r.get("blocked") is True or metric is None:
            cls = "BLOCKED"
        else:
            verified, qualified = r.get("verified_threshold"), r.get("qualified_threshold")
            if verified is None or qualified is None:
                cls = "BLOCKED"
            elif metric >= float(verified):
                cls = "VERIFIED"
            elif metric >= float(qualified):
                cls = "QUALIFIED"
            else:
                cls = "INVALIDATED"
        k_details.append({"milestone": r.get("milestone"), "classification": cls,
                          "metric": metric})
    present = {str(d["milestone"]) for d in k_details}
    k_ok = bool(integrity and {"M2.3", "M3", "M4", "M5"} <= present and k_details and
                all(d["classification"] in ("VERIFIED", "QUALIFIED") for d in k_details) and
                any(d["milestone"] == "M5" and d["classification"] == "VERIFIED"
                    for d in k_details))
    checks["K"] = {"satisfied": k_ok,
                   "status": ("PASSED" if k_ok else
                              "BLOCKED" if any(d["classification"] == "BLOCKED"
                                               for d in k_details) else
                              "INCOMPLETE_OR_QUALIFIED"),
                   "records": k_details}
    status = {f"gate_{k.lower()}": bool(v["satisfied"]) for k, v in checks.items()}
    decision = decide(status, checks)
    return {"schema_version": "meshconcept-m52-reviewer-score-v1",
            "gate_status": status, "gate_checks": checks, "record_issues": issues,
            "integrity_ok": integrity, "all_passed": all(status.values()),
            "decision": decision}


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get(key)), []).append(row)
    return out


def decide(status: Mapping[str, bool], checks: Mapping[str, Any]) -> str:
    if not status.get("gate_a") or not status.get("gate_b"):
        return "BLOCKED"
    if str((checks.get("K") or {}).get("status", "")) == "BLOCKED":
        return "BLOCKED"
    if all(status.values()) and len(status) >= 11:
        return "PROCEED"
    central = sum(1 for g in CENTRAL if status.get(f"gate_{g.lower()}"))
    if central >= 3:
        return "REVISE"
    if status.get("gate_d"):
        return "PIVOT"
    return "STOP"


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: python scripts/m52_independent_score.py "
                         "RAW_JSON PROTOCOL_JSON ARTIFACT_ROOT")
    raw = load_json(Path(sys.argv[1]))
    protocol = load_json(Path(sys.argv[2]))
    print(json.dumps(score(raw, protocol, sys.argv[3]), indent=2, default=str))


if __name__ == "__main__":
    main()
