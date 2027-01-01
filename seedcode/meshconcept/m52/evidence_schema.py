"""Strict evidence schema, record identity and numeric validation for M5.2."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

BASELINES = (
    "symbolic_cached", "symbolic_abstractions", "monolithic_neural",
    "monolithic_replay", "modular_neural", "independent_neural",
    "hybrid_symbolic_neural", "mesh_full", "mesh_no_memory",
    "mesh_no_transfer", "mesh_no_composition",
)

REQUIRED_RESOURCE_FIELDS = (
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
INTEGER_FIELDS = (
    "external_queries", "training_examples", "optimizer_updates",
    "candidate_models_trained", "search_candidates_evaluated",
    "hypotheses_evaluated", "failed_candidate_count",
    "rejected_hypothesis_count", "active_parameters", "total_parameters",
    "storage_bytes", "peak_cpu_bytes", "peak_gpu_bytes",
)
TIME_FIELDS = (
    "training_seconds", "inference_seconds", "routing_seconds",
    "registration_indexing_seconds", "validation_seconds",
    "model_loading_seconds", "failed_candidate_seconds",
    "rejected_hypothesis_seconds", "acquisition_seconds", "reuse_seconds",
    "wall_seconds",
)
RESOURCE_UNITS = {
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
IDENTITY_FIELDS = (
    "benchmark_family", "scenario", "seed", "architecture", "configuration",
    "execution_attempt", "implementation_commit",
)

EVALUATOR_ONLY_FIELDS = {
    "expected_answer", "expected_answer_variable", "target_concept_identity",
    "hidden_equation", "profile", "confirmation_seed", "evaluator_only_note",
    "ground_truth", "true_values", "scenario_profile", "hidden_spec",
    "relations", "latent_relation_sets", "regime_relations",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def record_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    missing = [field for field in IDENTITY_FIELDS
               if record.get(field) in (None, "")]
    if missing:
        raise ValueError(f"missing identity fields: {', '.join(missing)}")
    seed = record.get("seed")
    attempt = record.get("execution_attempt")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("execution_attempt must be a positive integer")
    identity = {field: record.get(field) for field in IDENTITY_FIELDS}
    identity["record_id"] = hashlib.sha256(
        canonical_json(identity).encode("utf-8")).hexdigest()
    return identity


def with_record_id(record: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out.update(record_identity(out))
    return out


def _finite(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def validate_resource_numbers(record: Mapping[str, Any], *,
                              require_all: bool = False) -> list[str]:
    issues: list[str] = []
    present = [f for f in REQUIRED_RESOURCE_FIELDS if f in record and record[f] is not None]
    if require_all:
        missing = [f for f in REQUIRED_RESOURCE_FIELDS
                   if f not in record or record[f] is None]
        if missing:
            issues.append("missing resource fields: " + ",".join(missing))
    if present:
        units = record.get("resource_units")
        if not isinstance(units, Mapping):
            issues.append("missing resource_units measurement provenance")
        else:
            for field in present:
                if units.get(field) != RESOURCE_UNITS[field]:
                    issues.append(f"inconsistent unit for {field}: {units.get(field)!r}")
        justifications = record.get("zero_value_justification")
        if require_all and not isinstance(justifications, Mapping):
            issues.append("missing zero_value_justification mapping")
    for field in present:
        value = record[field]
        if not _finite(value):
            issues.append(f"invalid numeric value for {field}: {value!r}")
            continue
        if float(value) < 0:
            issues.append(f"negative {field}")
        if field in INTEGER_FIELDS:
            if isinstance(value, float) and not value.is_integer():
                issues.append(f"non-integer count for {field}")
        if require_all and float(value) == 0.0:
            justification = (record.get("zero_value_justification") or {}).get(field)
            if not isinstance(justification, str) or not justification.strip():
                issues.append(f"unjustified zero value for {field}")
    wall = record.get("wall_seconds")
    if _finite(wall):
        for field in TIME_FIELDS:
            value = record.get(field)
            if field == "wall_seconds" or not _finite(value):
                continue
            if float(value) > float(wall) + 1e-6:
                issues.append(f"{field} exceeds wall_seconds")
        for field in ("failed_candidate_seconds", "rejected_hypothesis_seconds",
                      "validation_seconds", "training_seconds", "inference_seconds",
                      "routing_seconds", "registration_indexing_seconds",
                      "model_loading_seconds", "acquisition_seconds", "reuse_seconds"):
            if field in present and _finite(record.get(field)) and \
                    float(record["wall_seconds"]) < 0:
                issues.append("invalid wall time")
        acq = record.get("acquisition_seconds")
        reuse = record.get("reuse_seconds")
        if _finite(acq) and _finite(reuse) and _finite(wall):
            if float(acq) + float(reuse) > float(wall) + 1e-6:
                issues.append("acquisition_seconds + reuse_seconds exceeds wall_seconds")
            if record.get("cold_start") is True and float(reuse) > 0:
                issues.append("cold acquisition row must use reuse_seconds=0")
            if record.get("cold_start") is False and float(acq) > 0:
                issues.append("warm reuse row must use acquisition_seconds=0")
    if "accuracy" in record and record.get("accuracy") is not None:
        acc = record["accuracy"]
        if not _finite(acc) or not 0.0 <= float(acc) <= 1.0:
            issues.append("accuracy outside [0, 1] or invalid type")
    if record.get("cold_start") is not None and not isinstance(record.get("cold_start"), bool):
        issues.append("cold_start must be boolean")
    if "tolerance" in record and record.get("tolerance") is not None:
        tol = record["tolerance"]
        if not _finite(tol) or float(tol) < 0:
            issues.append("tolerance invalid")
    return issues


REQUIRED_RESOURCE_UNITS = RESOURCE_UNITS
