"""Strict independent M5.2 evaluator derived from raw evidence.

No PASS flag or self-reported boolean assertion is accepted as scientific evidence.
Every gate requires valid unique records with independently verified artifact and
checkpoint hashes, raw committed predictions/outcomes, validated numeric resources,
and (for isolation/quarantine/external execution) verified raw execution records.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evidence_integrity import is_hex_hash, sha256_file
from .evidence_schema import (
    BASELINES, EVALUATOR_ONLY_FIELDS, REQUIRED_RESOURCE_FIELDS,
    canonical_json, validate_resource_numbers,
)
from .statistical_analysis import aggregate_paired, describe_numeric, summarize_binary
from seedcode.meshconcept.m51.statistical_analysis import paired_bootstrap_interval

MANDATORY_MUTATION_REQUIREMENTS = (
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
)
REQUIRED_PROBE_CATEGORIES = (
    "hidden_environment_implementation", "ground_truth_equation",
    "confirmation_manifest", "evaluator_only_file", "expected_answer",
    "hidden_scenario_label", "other_architecture_results",
)


def _all(rows, predicate):
    return bool(rows) and all(predicate(row) for row in rows)


def _load_json_artifact(record: Mapping[str, Any], root: Path,
                        prefer_contains: Sequence[str] = ()) -> tuple[dict[str, Any] | None, list[str]]:
    issues: list[str] = []
    artifacts = record.get("artifact_hashes") or {}
    candidates = []
    for relative, expected in artifacts.items():
        path = Path(relative)
        if not path.is_absolute():
            path = root / path
        if not path.exists() or not path.is_file() or not is_hex_hash(expected):
            continue
        if sha256_file(path) != expected:
            continue
        if path.suffix.lower() != ".json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(payload, dict) and "predicted" in payload and "observed" in payload:
            candidates.append(payload)
    if not candidates:
        return None, ["no verifiable raw artifact payload found"]
    for payload in candidates:
        if prefer_contains and all(token in payload for token in prefer_contains):
            return payload, issues
    return candidates[0], issues


def _validate_checkpoint(record: Mapping[str, Any], root: Path) -> list[str]:
    issues: list[str] = []
    checkpoint = record.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        return ["missing checkpoint object"]
    before = checkpoint.get("before")
    after = checkpoint.get("after")
    before_path = checkpoint.get("before_artifact")
    after_path = checkpoint.get("after_artifact")
    for label, value in (("before", before), ("after", after)):
        if not is_hex_hash(value):
            issues.append(f"missing or invalid checkpoint {label} hash")
    for label, value in (("before_artifact", before_path), ("after_artifact", after_path)):
        if not isinstance(value, str) or not value:
            issues.append(f"missing checkpoint {label} path")
    if issues:
        return issues
    p_before = Path(before_path); p_after = Path(after_path)
    if not p_before.is_absolute():
        p_before = root / p_before
    if not p_after.is_absolute():
        p_after = root / p_after
    for label, path, expected in (("before", p_before, before), ("after", p_after, after)):
        if not path.exists() or not path.is_file():
            issues.append(f"nonexistent checkpoint {label} artifact")
        elif sha256_file(path) != expected:
            issues.append(f"checkpoint {label} artifact hash mismatch")
    must_change = bool(checkpoint.get("must_change", False))
    same_required = bool(checkpoint.get("same_artifact_required", False))
    if must_change and before == after:
        issues.append("checkpoint unchanged when change required")
    if same_required and before != after:
        issues.append("checkpoint changed when preservation required")
    if before == after and not same_required and before_path != after_path:
        issues.append("checkpoint hashes equal across distinct before/after artifacts")
    # Optional historical frozen checkpoint verification (actual file hashes).
    frozen = record.get("historical_checkpoint")
    if frozen is not None:
        if not isinstance(frozen, Mapping):
            issues.append("historical_checkpoint must be object")
        else:
            path = Path(str(frozen.get("path", "")))
            if not path.is_absolute():
                path = root / path
            if not path.exists() or not path.is_file():
                issues.append("historical checkpoint file missing")
            else:
                actual = sha256_file(path)
                if not is_hex_hash(frozen.get("sha256_before")) or \
                        frozen.get("sha256_before") != actual:
                    issues.append("historical checkpoint before hash mismatch")
                if not is_hex_hash(frozen.get("sha256_after")) or \
                        frozen.get("sha256_after") != actual:
                    issues.append("historical checkpoint after hash mismatch")
    return issues


def _validate_artifact_hashes(record: Mapping[str, Any], root: Path) -> list[str]:
    issues = []
    hashes = record.get("artifact_hashes")
    if not isinstance(hashes, Mapping) or not hashes:
        return ["missing artifact_hashes"]
    for relative, expected in hashes.items():
        if not is_hex_hash(expected):
            issues.append(f"invalid artifact hash format: {relative}")
            continue
        path = Path(relative)
        if not path.is_absolute():
            path = root / path
        if not path.exists() or not path.is_file():
            issues.append(f"nonexistent artifact: {relative}")
            continue
        if sha256_file(path) != expected:
            issues.append(f"artifact hash mismatch: {relative}")
    issues.extend(_validate_checkpoint(record, root))
    return issues


def _record_issues(record: Mapping[str, Any], root: Path, *,
                   require_all_resources: bool = False) -> list[str]:
    issues: list[str] = []
    required = ("record_id", "benchmark_family", "scenario", "seed",
                "architecture", "configuration", "execution_attempt",
                "implementation_commit", "measurement_source", "artifact_hashes")
    for field in required:
        if record.get(field) in (None, ""):
            issues.append(f"missing {field}")
    seed = record.get("seed")
    if "seed" in record and (isinstance(seed, bool) or not isinstance(seed, int)):
        issues.append("seed must be integer")
    attempt = record.get("execution_attempt")
    if "execution_attempt" in record and (
            isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1):
        issues.append("execution_attempt must be positive integer")
    if record.get("measurement_source") is not None and not isinstance(
            record.get("measurement_source"), str):
        issues.append("measurement_source must be string")
    try:
        expected_id = hashlib.sha256(canonical_json({
            field: record.get(field) for field in
            ("benchmark_family", "scenario", "seed", "architecture",
             "configuration", "execution_attempt", "implementation_commit")
        }).encode("utf-8")).hexdigest()
        if record.get("record_id") and record.get("record_id") != expected_id:
            issues.append("record_id does not match identity fields")
    except Exception:
        issues.append("identity fields not canonicalizable")
    issues.extend(_validate_artifact_hashes(record, root))
    if "accuracy" in record and record.get("accuracy") is not None:
        acc = record["accuracy"]
        if isinstance(acc, bool) or not isinstance(acc, (int, float)) or \
                not math.isfinite(float(acc)) or not 0.0 <= float(acc) <= 1.0:
            issues.append("invalid accuracy")
    issues.extend(validate_resource_numbers(record, require_all=require_all_resources))
    if "task_kind" in record and record.get("task_kind") is not None and \
            record.get("task_kind") not in ("categorical", "continuous"):
        issues.append("invalid task_kind")
    return issues


def _derive_predictions(record: Mapping[str, Any]) -> dict[str, Any]:
    predictions = record.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        return {"valid": False, "issues": ["missing raw predictions"], "accuracy": None}
    issues: list[str] = []
    correct = 0
    categorical = record.get("task_kind") == "categorical"
    tolerance = record.get("tolerance", 1e-6)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or \
            not math.isfinite(float(tolerance)) or float(tolerance) < 0:
        issues.append("invalid tolerance")
        tolerance = 0.0
    output_name = str(record.get("output_name", "y"))
    for index, item in enumerate(predictions):
        if not isinstance(item, Mapping):
            issues.append(f"prediction {index} is not an object")
            continue
        for field in ("predicted", "observed", "commitment_sequence",
                      "outcome_sequence", "permitted_fields", "input_fields",
                      "observed_fields", "observation_source"):
            if field not in item:
                issues.append(f"prediction {index} missing {field}")
        seq_c = item.get("commitment_sequence")
        seq_o = item.get("outcome_sequence")
        if isinstance(seq_c, bool) or not isinstance(seq_c, int) or \
                isinstance(seq_o, bool) or not isinstance(seq_o, int) or seq_c < 1 or seq_c >= seq_o:
            issues.append(f"prediction {index} not committed before outcome sequence")
        if item.get("observation_source") != "external":
            issues.append(f"prediction {index} not from external observation")
        input_fields = set(item.get("input_fields") or [])
        permitted = set(item.get("permitted_fields") or [])
        observed_fields = set(item.get("observed_fields") or [])
        if (input_fields | observed_fields) & EVALUATOR_ONLY_FIELDS:
            issues.append(f"prediction {index} used evaluator-only fields")
        if not input_fields <= permitted:
            issues.append(f"prediction {index} used undeclared input fields")
        if output_name in input_fields or output_name in permitted:
            issues.append(f"prediction {index} leaked target alias into inputs")
        predicted = item.get("predicted"); observed = item.get("observed")
        if predicted is None or observed is None:
            issues.append(f"prediction {index} has missing values")
            continue
        try:
            if categorical:
                if isinstance(predicted, bool) or isinstance(observed, bool):
                    raise TypeError("boolean prediction")
                ok = predicted == observed
            else:
                if isinstance(predicted, bool) or isinstance(observed, bool):
                    raise TypeError("boolean prediction")
                ok = math.isfinite(float(predicted)) and math.isfinite(float(observed)) and \
                    abs(float(predicted) - float(observed)) <= float(tolerance)
        except (TypeError, ValueError):
            ok = False
        correct += int(ok)
    return {"valid": not issues, "issues": issues,
            "accuracy": correct / len(predictions), "n": len(predictions),
            "correct": correct}


def _dedupe_valid_records(raw: Mapping[str, Any], root: Path) -> dict[str, Any]:
    valid: dict[str, list[dict[str, Any]]] = {}
    issues: list[str] = []
    seen_ids: set[str] = set()
    seen_identity: set[tuple] = set()
    seen_payloads: set[str] = set()
    for key, rows in raw.items():
        if not isinstance(rows, list):
            continue
        valid[key] = []
        for index, record in enumerate(rows):
            if not isinstance(record, Mapping):
                issues.append(f"{key}[{index}] is not an object")
                continue
            record = dict(record)
            record_issues = _record_issues(
                record, root,
                require_all_resources=(key == "E" or record.get("cold_start") is not None))
            rid = record.get("record_id")
            identity = tuple(record.get(field) for field in
                             ("benchmark_family", "scenario", "seed",
                              "architecture", "configuration",
                              "execution_attempt", "implementation_commit"))
            payload = hashlib.sha256(canonical_json({
                k: v for k, v in record.items()
                if k not in ("record_id", "execution_attempt", "timestamp",
                             "ledger_sequence", "ledger_entry_hash")
            }).encode("utf-8")).hexdigest()
            if rid in seen_ids:
                record_issues.append("duplicate record_id")
            if identity in seen_identity:
                record_issues.append("duplicate identity")
            if payload in seen_payloads:
                record_issues.append("replayed duplicate payload")
            seen_ids.add(str(rid))
            seen_identity.add(identity)
            seen_payloads.add(payload)
            if record_issues:
                issues.append(f"{key}[{index}]: " + "; ".join(record_issues))
                continue
            valid[key].append(record)
    return {"records": valid, "issues": issues}


def _safe_artifact_extra(record: Mapping[str, Any], root: Path,
                         required_tokens: Sequence[str] = ()) -> tuple[dict[str, Any] | None, list[str]]:
    payload, issues = _load_json_artifact(record, root)
    if payload is None:
        return None, issues
    extra = payload.get("extra_summary") or {}
    merged = {**{k: v for k, v in record.items() if k not in ("artifact_hashes",)},
              **extra}
    return merged, issues


def _derive_classification(row: Mapping[str, Any]) -> str:
    if row.get("blocked") is True or row.get("claim_metric") is None:
        return "BLOCKED"
    metric = float(row.get("claim_metric"))
    verified = row.get("verified_threshold")
    qualified = row.get("qualified_threshold")
    if verified is None or qualified is None:
        return "BLOCKED"
    if metric >= float(verified):
        return "VERIFIED"
    if metric >= float(qualified):
        return "QUALIFIED"
    return "INVALIDATED"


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
                record["_derived_issues"] = derived.get("issues", [])
                if not derived.get("valid"):
                    record_issues.append(
                        f"{key}: derived prediction invalid: {'; '.join(derived['issues'])}")
    integrity_ok = not record_issues

    def gate_rows(key):
        return records.get(key, [])

    def raw_accuracy_valid(row):
        return row.get("predictions") is not None and row.get("_derived_valid") is True

    def derived_acc(row):
        value = row.get("_derived_accuracy")
        return float(value) if value is not None else 0.0

    checks: dict[str, Any] = {}
    # ---------------- Gate A: evaluator integrity / mutation coverage ----------------
    a_rows = gate_rows("A")
    mutation_rows = []
    for row in a_rows:
        mutation_rows.extend(row.get("mutation_coverage", []) or [])
    mutation_ids = {str(r.get("requirement_id")) for r in mutation_rows}
    covered = set(MANDATORY_MUTATION_REQUIREMENTS) <= mutation_ids and bool(mutation_rows)
    all_rejected = bool(mutation_rows) and all(
        r.get("requirement_id") and r.get("negative_rejected") is True
        for r in mutation_rows)
    a_ok = bool(a_rows and integrity_ok and covered and all_rejected)
    checks["A"] = {
        "satisfied": a_ok, "mutation_requirements": len(mutation_rows),
        "required_requirements": len(MANDATORY_MUTATION_REQUIREMENTS),
        "all_required_covered": covered, "all_negative_rejected": all_rejected,
        "record_issues": record_issues,
        "note": "all mandatory mutations rejected, all records valid and unique",
    }
    # ---------------- Gate B: isolation via verified permission probe artifact --------
    b_rows = gate_rows("B")
    b_details = []
    b_ok = bool(b_rows) and integrity_ok
    for row in b_rows:
        probe_ref = row.get("permission_probe")
        if not isinstance(probe_ref, Mapping) or not probe_ref.get("artifact"):
            b_ok = False
            b_details.append({"error": "missing permission probe artifact reference"})
            continue
        artifact = probe_ref.get("artifact")
        hashes = row.get("artifact_hashes") or {}
        if artifact not in hashes:
            b_ok = False
            b_details.append({"error": "probe artifact not hashed in record"})
            continue
        path = Path(artifact)
        if not path.is_absolute():
            path = root / path
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            b_ok = False
            b_details.append({"error": f"probe artifact unreadable: {exc}"})
            continue
        parent_reads = payload.get("parent_reads") or []
        learner = payload.get("learner") or {}
        learner_results = {str(x.get("category")): x for x in
                           (learner.get("probe_results") or [])}
        parent_ok = bool(parent_reads) and all(x.get("read_ok") is True and
                                               x.get("sha256_matches") is True
                                               for x in parent_reads)
        categories = {str(x.get("category")) for x in parent_reads}
        required_ok = set(REQUIRED_PROBE_CATEGORIES) <= categories
        denied_ok = all(str(r.get("category")) in learner_results and
                        learner_results[str(r.get("category"))].get("read_ok") is False and
                        "denied" in str(learner_results[str(r.get("category"))].get("error", "")).lower()
                        for r in parent_reads)
        public_ok = learner.get("public_read_ok") is True and \
            learner.get("public_write_ok") is True
        field_canary_ok = (payload.get("permitted_field_canary") or {}).get("passed") is True and \
            (row.get("permitted_field_canary") or {}).get("passed") is True
        passed = bool(parent_ok and required_ok and denied_ok and public_ok and
                      field_canary_ok and
                      payload.get("schema") == "meshconcept-m52-permission-probe-v1")
        b_details.append({
            "probe_artifacts": len(parent_reads),
            "required_categories_present": required_ok,
            "parent_read_ok": parent_ok,
            "learner_reads_denied": denied_ok,
            "public_protocol_ok": public_ok,
            "passed": passed,
        })
        if not passed:
            b_ok = False
    checks["B"] = {"satisfied": bool(b_ok), "probes": b_details,
                   "status": "PASSED" if b_ok else "FAILED_OR_BLOCKED",
                   "note": "requires executable verified restricted-identity permission probe"}
    # ---------------- Gate C: autonomous acquisition ----------------
    c_rows = []
    for r in gate_rows("C"):
        derived = _derive_predictions(r)
        accepted_ref = r.get("accepted_model_artifact")
        acquired = bool(isinstance(accepted_ref, str) and accepted_ref and
                        accepted_ref in (r.get("artifact_hashes") or {}))
        c_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid"),
                       "_derived_acquired": acquired})
    c_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in c_rows:
        c_by_family.setdefault(str(row.get("benchmark_family")), []).append(row)
    identifiable_rows = [r for r in c_rows if r.get("identifiable") is True]
    control_rows = [r for r in c_rows if r.get("identifiable") is False]
    ident_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in identifiable_rows:
        ident_by_family.setdefault(str(row.get("benchmark_family")), []).append(row)
    c_valid = bool(c_rows) and integrity_ok and all(
        raw_accuracy_valid(r) for r in c_rows) and all(
        r.get("_derived_acquired") for r in identifiable_rows) and all(
        not r.get("_derived_acquired") for r in control_rows) and bool(control_rows)
    c_ok = bool(c_valid and len(ident_by_family) >= 2 and
                all(len(v) >= 5 for v in ident_by_family.values()) and
                all(len({r.get("seed") for r in v}) >= 5 for v in ident_by_family.values()) and
                all(len(v) >= 5 for v in c_by_family.values()))
    cat_rate = _mean_accuracy(ident_by_family.get("categorical", []))
    num_rate = _mean_accuracy(ident_by_family.get("numerical", []))
    reuse_vals = []
    for r in identifiable_rows:
        downstream = r.get("downstream_predictions")
        if isinstance(downstream, list) and downstream:
            tmp = {"predictions": downstream, "task_kind": r.get("task_kind", "categorical"),
                   "tolerance": r.get("tolerance", 1e-6)}
            reuse_vals.append(_derive_predictions(tmp).get("accuracy"))
        else:
            reuse_vals.append(None)
    reuse_rate = (sum(v for v in reuse_vals if v is not None) / len(identifiable_rows)
                  if identifiable_rows and all(v is not None for v in reuse_vals) else None)
    c_ok = c_ok and cat_rate is not None and num_rate is not None and reuse_rate is not None and \
        cat_rate >= float(t["gate_c_autonomous_acquisition"]["categorical_min"]) and \
        num_rate >= float(t["gate_c_autonomous_acquisition"]["numerical_min"]) and \
        reuse_rate >= float(t["gate_c_autonomous_acquisition"]["downstream_reuse_min"])
    checks["C"] = {
        "satisfied": bool(c_ok), "categorical_accuracy": cat_rate,
        "numerical_accuracy": num_rate, "downstream_reuse_accuracy": reuse_rate,
        "n_by_family": {k: len(v) for k, v in sorted(c_by_family.items())},
        "distinct_seeds_by_family": {k: len({r.get("seed") for r in v})
                                     for k, v in sorted(c_by_family.items())},
        "identifiable_rows": len(identifiable_rows),
        "control_rows_abstained": len(control_rows) - sum(
            1 for r in control_rows if r.get("_derived_acquired")),
        "control_rows_total": len(control_rows),
        "record_issues": record_issues,
    }
    # ---------------- Gate D: neural contribution ----------------
    d_rows = []
    for r in gate_rows("D"):
        derived = _derive_predictions(r)
        d_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid")})
    d_valid_rows = [r for r in d_rows if raw_accuracy_valid(r)] if integrity_ok else []
    d_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in d_valid_rows:
        d_by_family.setdefault(str(row.get("benchmark_family")), []).append(row)
    neural_families = 0
    d_details: dict[str, Any] = {}
    min_adv = float(t["gate_d_neural_contribution"]["min_accuracy_advantage"])
    for family, rows in sorted(d_by_family.items()):
        arms: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            arms.setdefault(str(row.get("architecture")), []).append(row)
        if "symbolic_cached" not in arms:
            d_details[family] = {"arms": sorted(arms), "winning_neural_arms": [],
                                 "reason": "missing symbolic_cached comparison"}
            continue
        symbolic_by_seed = {r.get("seed"): derived_acc(r) for r in arms["symbolic_cached"]}
        winning = []
        detail_arms = {}
        for arm in ("independent_neural", "hybrid_symbolic_neural", "modular_neural"):
            if arm not in arms:
                continue
            diffs = []
            for r in arms[arm]:
                s = symbolic_by_seed.get(r.get("seed"))
                if s is not None:
                    diffs.append(derived_acc(r) - float(s))
            if len(set(r.get("seed") for r in arms[arm] if r.get("seed") in symbolic_by_seed)) >= 5 and len(diffs) >= 5:
                stats = describe_numeric(diffs)
                ci = paired_bootstrap_interval(diffs)
                win = bool(stats["mean"] is not None and stats["mean"] >= min_adv and
                           ci["ci95"][0] is not None and ci["ci95"][0] > 0.0)
                detail_arms[arm] = {"accuracy_diff": stats, "bootstrap_ci95": ci,
                                    "seed_pairs": len(diffs), "winning": win}
                if win:
                    winning.append(arm)
            else:
                detail_arms[arm] = {"seed_pairs": len(diffs), "winning": False,
                                    "reason": "fewer than five paired seeds"}
        d_details[family] = {"arms": sorted(arms), "comparisons": detail_arms,
                             "winning_neural_arms": winning}
        if winning:
            neural_families += 1
    d_pass = bool(integrity_ok and neural_families >= int(
        t["gate_d_neural_contribution"]["min_families"]))
    checks["D"] = {
        "satisfied": d_pass,
        "status": "SUPPORTED" if d_pass else "HYPOTHESIS_REJECTED_OR_INCONCLUSIVE",
        "families_with_neural_advantage": neural_families,
        "details": d_details, "record_issues": record_issues,
    }
    # ---------------- Gate E: architectural efficiency matrix ----------------
    e_rows = gate_rows("E") if integrity_ok else []
    e_issues: list[str] = []
    e_by_arch_cold: dict[str, list[dict[str, Any]]] = {}
    e_by_arch_warm: dict[str, list[dict[str, Any]]] = {}
    for row in e_rows:
        if row.get("architecture") not in BASELINES:
            e_issues.append("unknown baseline architecture")
            continue
        if row.get("accuracy") is None or not raw_accuracy_valid(row):
            e_issues.append("missing or invalid independent accuracy")
        if row.get("cold_start") is True:
            e_by_arch_cold.setdefault(row["architecture"], []).append(row)
        elif row.get("cold_start") is False:
            e_by_arch_warm.setdefault(row["architecture"], []).append(row)
        else:
            e_issues.append("missing cold_start flag")
    complete = all(name in e_by_arch_cold and name in e_by_arch_warm
                   for name in BASELINES)
    access_groups: dict[tuple, set] = {}
    budget_groups: dict[tuple, set] = {}
    for row in e_rows:
        key = (str(row.get("benchmark_family")), str(row.get("scenario")),
               row.get("seed"))
        access_groups.setdefault(key, set()).add(row.get("information_access_hash"))
        budget_groups.setdefault(key, set()).add(row.get("budget_id"))
    if not access_groups or any(len(v) != 1 or None in v for v in access_groups.values()):
        e_issues.append("unequal or missing information access hash within paired scenario")
    if not budget_groups or any(len(v) != 1 or None in v for v in budget_groups.values()):
        e_issues.append("unequal or missing resource budget id within paired scenario")
    metrics = {}
    if complete:
        for name in BASELINES:
            cold_times = [float(r["acquisition_seconds"]) for r in e_by_arch_cold[name]]
            warm_times = [float(r["reuse_seconds"]) for r in e_by_arch_warm[name]]
            accs = [derived_acc(r) for r in e_by_arch_warm[name]]
            metrics[name] = {
                "cold_cumulative_seconds": describe_numeric(cold_times),
                "warm_cumulative_seconds": describe_numeric(warm_times),
                "accuracy": describe_numeric(accs),
                "cold_rows": len(cold_times), "warm_rows": len(warm_times),
                "by_family": {},
            }
            for fam in sorted({str(r.get("benchmark_family")) for r in e_rows}):
                f_cold = [float(r["acquisition_seconds"]) for r in e_by_arch_cold[name]
                          if str(r.get("benchmark_family")) == fam]
                f_warm = [float(r["reuse_seconds"]) for r in e_by_arch_warm[name]
                          if str(r.get("benchmark_family")) == fam]
                f_acc = [derived_acc(r) for r in e_by_arch_warm[name]
                         if str(r.get("benchmark_family")) == fam]
                if f_acc:
                    metrics[name]["by_family"][fam] = {
                        "cold_seconds": describe_numeric(f_cold),
                        "warm_seconds": describe_numeric(f_warm),
                        "accuracy": describe_numeric(f_acc),
                    }
    mesh_cold = metrics.get("mesh_full", {}).get("cold_cumulative_seconds", {}).get("median")
    mesh_acc = metrics.get("mesh_full", {}).get("accuracy", {}).get("median")
    competitors = {name: m for name, m in metrics.items() if name != "mesh_full"}
    best = min(competitors.items(), key=lambda kv: kv[1]["cold_cumulative_seconds"]["median"]
               if kv[1]["cold_cumulative_seconds"]["median"] is not None else float("inf")) \
        if competitors else (None, None)
    best_cost = best[1]["cold_cumulative_seconds"]["median"] if best[1] else None
    best_acc = best[1]["accuracy"]["median"] if best[1] else None
    efficiency_ok = bool(integrity_ok and complete and not e_issues and
                         mesh_cold is not None and best_cost is not None and
                         mesh_acc is not None and best_acc is not None and best_cost > 0 and
                         mesh_cold <= (1.0 - float(t["gate_e_efficiency"]["min_cost_reduction"])) * best_cost and
                         mesh_acc >= best_acc - float(t["gate_e_efficiency"]["max_accuracy_degradation"]))
    checks["E"] = {
        "satisfied": efficiency_ok, "issues": e_issues, "complete": complete,
        "metrics": metrics, "best_competitor": best[0],
        "mesh_cold_median": mesh_cold, "best_cold_median": best_cost,
        "mesh_accuracy_median": mesh_acc, "best_competitor_accuracy_median": best_acc,
        "paired_aggregation": aggregate_paired(
            [r for r in e_rows if r.get("cold_start") is False],
            architecture_key="architecture", metric_key="_derived_accuracy")
        if e_rows else {},
        "record_issues": record_issues,
    }
    # ---------------- Gate F: continual learning ----------------
    f_rows = []
    for r in gate_rows("F"):
        derived = _derive_predictions(r)
        f_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid")})
    f_ok_rows = [r for r in f_rows if raw_accuracy_valid(r) and r.get("identifiable", True) is not False] if integrity_ok else []
    f_retention = []
    f_mixed = []
    for r in f_ok_rows:
        if isinstance(r.get("retention_predictions"), list) and r["retention_predictions"]:
            tmp = {"predictions": r["retention_predictions"], "task_kind": r.get("task_kind", "categorical"),
                   "tolerance": r.get("tolerance", 1e-6)}
            f_retention.append(_derive_predictions(tmp).get("accuracy"))
        else:
            f_retention.append(None)
        if isinstance(r.get("mixed_predictions"), list) and r["mixed_predictions"]:
            tmp = {"predictions": r["mixed_predictions"], "task_kind": r.get("task_kind", "categorical"),
                   "tolerance": r.get("tolerance", 1e-6)}
            f_mixed.append(_derive_predictions(tmp).get("accuracy"))
        else:
            f_mixed.append(None)
    f_by_family = {str(r.get("benchmark_family")) for r in f_ok_rows}
    acquisition_rate = _mean_accuracy(f_ok_rows)
    retention_rate = (sum(v for v in f_retention if v is not None) / len(f_retention)
                      if f_retention and all(v is not None for v in f_retention) else None)
    mixed_rate = (sum(v for v in f_mixed if v is not None) / len(f_mixed)
                  if f_mixed and all(v is not None for v in f_mixed) else None)
    degradation = None if retention_rate is None else 1.0 - retention_rate
    duplicates_ok = all(isinstance(r.get("duplicates_created"), int) and
                        not isinstance(r.get("duplicates_created"), bool) and
                        r.get("duplicates_created") == 0 for r in f_ok_rows) if f_ok_rows else False
    f_ok = bool(integrity_ok and len(f_ok_rows) >= int(t["gate_f_continual"]["min_opportunities"]) and
                len(f_by_family) >= 2 and acquisition_rate is not None and
                acquisition_rate >= float(t["gate_f_continual"]["acquisition_min"]) and
                retention_rate is not None and degradation <= float(t["gate_f_continual"]["degradation_max"]) and
                mixed_rate is not None and mixed_rate >= float(t["gate_f_continual"]["mixed_min"]) and
                duplicates_ok)
    checks["F"] = {
        "satisfied": f_ok, "n_opportunities": len(f_ok_rows),
        "families": sorted(f_by_family), "acquisition_accuracy": acquisition_rate,
        "retention_accuracy": retention_rate, "degradation": degradation,
        "mixed_accuracy": mixed_rate, "duplicates_zero": duplicates_ok,
        "record_issues": record_issues,
    }
    # ---------------- Gate G: composition ----------------
    g_rows = []
    for r in gate_rows("G"):
        derived = _derive_predictions(r)
        g_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid")})
    g_ok_rows = [r for r in g_rows if raw_accuracy_valid(r)] if integrity_ok else []
    g_unseen_ok = bool(g_ok_rows) and all(
        not (set(r.get("train_input_keys") or []) & set(r.get("test_input_keys") or [])) and
        bool(r.get("test_input_keys")) for r in g_ok_rows)
    g_accuracy = _mean_accuracy(g_ok_rows)
    g_families = {str(r.get("benchmark_family")) for r in g_ok_rows}
    g_ok = bool(integrity_ok and len(g_ok_rows) >= 5 and len(g_families) >= 2 and
                g_unseen_ok and g_accuracy is not None and
                g_accuracy >= float(t["gate_g_composition"]["min_accuracy"]))
    checks["G"] = {
        "satisfied": g_ok, "n": len(g_ok_rows), "families": sorted(g_families),
        "accuracy": g_accuracy, "unseen_inputs_disjoint": g_unseen_ok,
        "record_issues": record_issues,
    }
    # ---------------- Gate H: transfer ----------------
    h_rows = []
    for r in gate_rows("H"):
        derived = _derive_predictions(r)
        h_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid")})
    h_ok_rows = [r for r in h_rows if raw_accuracy_valid(r)] if integrity_ok else []
    h_pairs: dict[tuple, dict[str, dict[str, Any]]] = {}
    for r in h_ok_rows:
        key = (r.get("benchmark_family"), r.get("scenario"), r.get("seed"))
        h_pairs.setdefault(key, {})[str(r.get("architecture"))] = r
    h_details: dict[str, Any] = {}
    for key, arms in sorted(h_pairs.items()):
        baseline = arms.get("scratch") or arms.get("symbolic_cached")
        if baseline is None:
            continue
        for arm_name, row in arms.items():
            if arm_name in ("scratch", "symbolic_cached", "mesh_full"):
                continue
            try:
                ex = float(row.get("examples_required", 0)); bex = float(baseline.get("examples_required", 0))
            except (TypeError, ValueError):
                continue
            h_details.setdefault((key[0], arm_name), []).append({
                "seed": key[2], "scenario": key[1],
                "accuracy_diff": derived_acc(row) - derived_acc(baseline),
                "examples_diff": ex - bex,
            })
    transfer_supported = False
    family_arm_summaries = {}
    for (family, arm), rows in sorted(h_details.items()):
        stats_acc = describe_numeric([r["accuracy_diff"] for r in rows])
        stats_ex = describe_numeric([r["examples_diff"] for r in rows])
        ci_acc = paired_bootstrap_interval([r["accuracy_diff"] for r in rows])
        ci_ex = paired_bootstrap_interval([r["examples_diff"] for r in rows])
        benefit = bool(len(rows) >= 5 and stats_acc["mean"] is not None and
                       stats_acc["mean"] > 0 and ci_acc["ci95"][0] is not None and
                       ci_acc["ci95"][0] > 0 or
                       (len(rows) >= 5 and stats_ex["mean"] is not None and
                        stats_ex["mean"] < 0 and ci_ex["ci95"][1] is not None and
                        ci_ex["ci95"][1] < 0))
        family_arm_summaries[f"{family}:{arm}"] = {
            "accuracy_diff": stats_acc, "examples_diff": stats_ex,
            "accuracy_diff_ci95": ci_acc, "examples_diff_ci95": ci_ex,
            "benefit": benefit, "n_pairs": len(rows),
        }
        if benefit:
            transfer_supported = True
    h_ok = bool(integrity_ok and transfer_supported and
                len({r.get("benchmark_family") for r in h_ok_rows}) >= 2)
    checks["H"] = {
        "satisfied": h_ok, "status": "SUPPORTED" if h_ok else "NEGATIVE_OR_INCONCLUSIVE",
        "details": family_arm_summaries, "record_issues": record_issues,
    }
    # ---------------- Gate I: external prediction and planning ----------------
    i_rows = gate_rows("I") if integrity_ok else []
    i_pred_rows = []
    i_plan_rows = []
    negative_controls = []
    i_issues = []
    for row in i_rows:
        derived = _derive_predictions(row)
        if row.get("negative_control"):
            negative_controls.append({**row, "_derived": derived})
            continue
        if not derived.get("valid"):
            i_issues.append("invalid external prediction")
            continue
        i_pred_rows.append({**row, "_derived_accuracy": derived["accuracy"]})
        if row.get("planning_record") is not None:
            pr = row.get("planning_record")
            path = Path(str((pr or {}).get("artifact", "")))
            if not path.is_absolute():
                path = root / path
            if not isinstance(pr, Mapping) or not path.exists() or \
                    sha256_file(path) != pr.get("sha256"):
                i_issues.append("missing/invalid planning execution log")
                continue
            try:
                log = json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception:
                i_issues.append("planning log unreadable")
                continue
            actions = log.get("actions") or []
            transitions = log.get("transitions") or []
            plan_hash = hashlib.sha256(canonical_json({
                "task_id": log.get("task_id"), "actions": actions}).encode()).hexdigest()
            commit_seq = log.get("plan_commitment_sequence")
            exec_seq = log.get("execution_sequence")
            goal = log.get("goal")
            terminal = log.get("terminal_state") or {}
            goal_ok = False
            if isinstance(goal, (list, tuple)) and len(goal) == 2:
                try:
                    goal_ok = abs(float(terminal.get("x")) - float(goal[0])) <= 0.5 and \
                        abs(float(terminal.get("v")) - float(goal[1])) <= 0.5
                except (TypeError, ValueError):
                    goal_ok = False
            seq_ok = isinstance(commit_seq, int) and not isinstance(commit_seq, bool) and \
                isinstance(exec_seq, int) and not isinstance(exec_seq, bool) and exec_seq > commit_seq
            trans_ok = bool(actions) and len(transitions) == len(actions) and all(
                t.get("action") == a and t.get("observation_source") == "external" and
                isinstance(t.get("observation_sequence"), int) and
                not isinstance(t.get("observation_sequence"), bool) and
                t.get("observation_sequence") >= exec_seq
                for t, a in zip(transitions, actions))
            passed = bool(plan_hash == log.get("plan_hash") and goal_ok and seq_ok and trans_ok)
            if not passed:
                i_issues.append("plan execution log failed independent verification")
            i_plan_rows.append({**row, "plan_verified": passed})
    # derive negative controls from raw evidence
    control_types = set()
    controls_ok = True
    for row in negative_controls:
        ctype = str(row.get("control_type", ""))
        control_types.add(ctype)
        log = row.get("control_evidence")
        if not isinstance(log, Mapping):
            controls_ok = False
            continue
        if ctype == "invalid_action":
            ok = bool(log.get("action") not in (log.get("legal_actions") or []) and
                      log.get("rejected") is True and log.get("error_seen") is True)
        elif ctype == "wrong_prediction":
            derived = row.get("_derived")
            ok = bool(derived and derived.get("valid") and derived.get("accuracy", 1.0) < 1.0)
        elif ctype == "unreachable_goal":
            ok = bool(log.get("plan_found") is False and log.get("goal_reachable") is False)
        elif ctype == "unexpected_change":
            terminal = log.get("terminal_state") or {}
            goal = log.get("goal") or []
            ok = bool(log.get("perturbation_applied") is True and
                      len(goal) == 2 and not (abs(float(terminal.get("x", 1e9)) - float(goal[0])) <= 0.5 and
                                              abs(float(terminal.get("v", 1e9)) - float(goal[1])) <= 0.5))
        elif ctype == "internal_success_external_failure":
            ok = bool(log.get("internal_predicted_goal_reached") is True and
                      log.get("external_goal_reached") is False)
        else:
            ok = False
        if not ok:
            controls_ok = False
    required_control_types = {"invalid_action", "wrong_prediction", "unreachable_goal",
                              "unexpected_change", "internal_success_external_failure"}
    i_pred_accuracy = _mean_accuracy(i_pred_rows)
    min_pred_acc = float(t.get("gate_i_external_verification", {}).get(
        "prediction_accuracy_min", 0.7))
    i_families = {str(r.get("benchmark_family")) for r in i_pred_rows}
    i_pred_ok = bool(i_pred_rows and not i_issues and i_pred_accuracy is not None and
                     i_pred_accuracy >= min_pred_acc)
    i_plan_ok = bool(i_plan_rows) and all(r.get("plan_verified") for r in i_plan_rows)
    neg_ok = bool(controls_ok and required_control_types <= control_types)
    i_ok = bool(integrity_ok and i_pred_ok and i_plan_ok and neg_ok and len(i_families) >= 2)
    checks["I"] = {
        "satisfied": i_ok, "predictions_valid": i_pred_ok,
        "prediction_accuracy": i_pred_accuracy,
        "planning_executed": i_plan_ok, "plan_rows": len(i_plan_rows),
        "negative_controls_rejected": neg_ok,
        "control_types": sorted(control_types),
        "issues": i_issues, "families": sorted(i_families),
        "record_issues": record_issues,
    }
    # ---------------- Gate J: safe promotion ----------------
    j_rows = []
    for r in gate_rows("J"):
        derived = _derive_predictions(r)
        j_rows.append({**r, "_derived_accuracy": derived.get("accuracy"),
                       "_derived_valid": derived.get("valid")})
    j_ok_rows = [r for r in j_rows if raw_accuracy_valid(r)] if integrity_ok else []
    promoted = [r for r in j_ok_rows if r.get("promoted") is True]
    correct_threshold = float(t["gate_j_safe_promotion"].get("correct_accuracy_min", 0.95))
    false_promotions = [r for r in promoted if derived_acc(r) < correct_threshold]
    fpr = len(false_promotions) / len(promoted) if promoted else None
    quarantine = [r for r in j_ok_rows if r.get("quarantine_event") is not None]
    quarantine_ok = bool(quarantine)
    quarantine_details = []
    for row in quarantine:
        ev = row.get("quarantine_event")
        if not isinstance(ev, Mapping):
            quarantine_ok = False
            continue
        log_ref = ev.get("artifact")
        path = Path(str(log_ref or ""))
        if not path.is_absolute():
            path = root / path
        hashes = row.get("artifact_hashes") or {}
        if log_ref not in hashes or not path.exists() or sha256_file(path) != hashes.get(log_ref):
            quarantine_ok = False
            quarantine_details.append({"error": "quarantine log artifact invalid"})
            continue
        try:
            log = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            quarantine_ok = False
            continue
        pred_rows = row.get("predictions") or []
        pred_val = pred_rows[0].get("predicted") if pred_rows else None
        obs_val = pred_rows[0].get("observed") if pred_rows else None
        contradiction = bool(pred_val is not None and obs_val is not None and pred_val != obs_val)
        seq_ok = bool(isinstance(log.get("observation_sequence"), int) and
                      isinstance(log.get("promotion_sequence"), int) and
                      log.get("observation_sequence") > log.get("promotion_sequence"))
        status_ok = log.get("status_before") == "ACTIVE" and \
            log.get("status_after") == "QUARANTINED" and log.get("rollback_restored") is True
        external_ok = log.get("observation_source") == "external"
        duplicate_ok = log.get("duplicate_control_rejected") is True
        passed = bool(contradiction and seq_ok and status_ok and external_ok and duplicate_ok)
        quarantine_details.append({"contradiction": contradiction, "sequence_ok": seq_ok,
                                   "status_ok": status_ok, "external_ok": external_ok,
                                   "duplicate_ok": duplicate_ok, "passed": passed})
        if not passed:
            quarantine_ok = False
    false_interval = summarize_binary([r in false_promotions for r in promoted]) if promoted else None
    j_ok = bool(integrity_ok and promoted and fpr is not None and
                fpr <= float(t["gate_j_safe_promotion"]["false_promotion_rate_max"]) and
                quarantine_ok and len(j_ok_rows) >= 5)
    checks["J"] = {
        "satisfied": j_ok, "promoted": len(promoted),
        "false_promotions": len(false_promotions), "false_promotion_rate": fpr,
        "quarantine_demonstrated": quarantine_ok,
        "quarantine_details": quarantine_details,
        "false_promotion_interval": false_interval, "record_issues": record_issues,
    }
    # ---------------- Gate K: historical foundations ----------------
    k_rows = gate_rows("K") if integrity_ok else []
    k_details = []
    for r in k_rows:
        derived = _derive_predictions(r) if r.get("predictions") else {"valid": False}
        metric = r.get("claim_metric")
        if r.get("claim_metric_from_predictions"):
            metric = derived.get("accuracy") if derived.get("valid") else None
        classification = _derive_classification({**r, "claim_metric": metric}) \
            if r.get("claim_metric_from_predictions") else _derive_classification({**r, "claim_metric": metric})
        k_details.append({"milestone": r.get("milestone"), "claim_id": r.get("claim_id"),
                          "claim": r.get("claim"), "metric": metric,
                          "classification": classification,
                          "predictions_valid": derived.get("valid") if r.get("predictions") else None})
    required_milestones = {"M2.3", "M3", "M4", "M5"}
    present_milestones = {str(d.get("milestone")) for d in k_details}
    k_ok = bool(integrity_ok and required_milestones <= present_milestones and k_details and all(
        d["classification"] in ("VERIFIED", "QUALIFIED") for d in k_details) and
        any(d["milestone"] == "M5" and d["classification"] == "VERIFIED" for d in k_details))
    checks["K"] = {
        "satisfied": k_ok,
        "status": ("PASSED" if k_ok else
                   "BLOCKED" if any(d["classification"] == "BLOCKED" for d in k_details)
                   else "INCOMPLETE_OR_QUALIFIED"),
        "records": k_details, "record_issues": record_issues,
    }
    gate_status = {f"gate_{k.lower()}": bool(v["satisfied"]) for k, v in checks.items()}
    return {
        "schema_version": "meshconcept-m52-evaluator-v1",
        "gate_status": gate_status, "gate_checks": checks,
        "record_issues": record_issues,
        "duplicate_or_invalid_issues": record_issues,
        "integrity_ok": integrity_ok,
        "all_passed": all(gate_status.values()),
        "decision": ("ELIGIBLE_FOR_REVIEW" if all(gate_status.values())
                     else "INCONCLUSIVE_OR_REJECTED"),
        "note": ("Gates are derived only from validated unique raw evidence, independently "
                 "recalculated artifact/checkpoint hashes, committed predictions, execution "
                 "logs and validated measurements; self-reported PASS flags are ignored."),
    }


def _mean_accuracy(rows: Sequence[Mapping[str, Any]]) -> float | None:
    vals = [derived_acc(r) for r in rows if r.get("_derived_valid") is True]
    return sum(vals) / len(vals) if vals else None


def derived_acc(row: Mapping[str, Any]) -> float:
    value = row.get("_derived_accuracy")
    return float(value) if value is not None else 0.0


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: python -m seedcode.meshconcept.m52.independent_evaluator "
                         "RAW_JSON PROTOCOL_JSON ARTIFACT_ROOT")
    raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    protocol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(raw, protocol, sys.argv[3]), indent=2))


if __name__ == "__main__":
    main()
