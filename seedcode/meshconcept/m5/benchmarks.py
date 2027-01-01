"""M5 benchmark helpers: acquisition scoring, trace sanitization and suite execution."""
from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m5.acquisition_loop import AcquisitionLoop

REQUIRED_TRACE_FIELDS = (
    "initial_knowledge", "initial_observation", "failed_prediction",
    "knowledge_gap_assessment", "competing_hypotheses", "selected_experiments",
    "external_evidence", "discovered_relationship", "candidate_representations",
    "representation_selection", "training_history", "independent_validation",
    "promotion_decision", "registry_update", "routing_result", "subsequent_task",
    "downstream_reuse_result", "historical_capability_verification",
)


def sanitize_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in trace.items():
        if str(k).startswith("_"):
            continue
        out[str(k)] = copy.deepcopy(v)
    return out


def score_acquisition_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    created = list(trace.get("concept_ids_created", []))
    status = str(trace.get("status"))
    downstream = trace.get("downstream_reuse_result", {}) or {}
    promotion = trace.get("promotion_decision", {}) or {}
    validation = trace.get("independent_validation", {}) or {}
    historical = trace.get("historical_capability_verification", {}) or {}
    complete_success = bool(
        status == "ACQUIRED" and created and
        bool(downstream.get("success") or downstream.get("status") == "REUSED") and
        bool(promotion.get("promoted")) and bool(validation.get("passed")) and
        bool(historical.get("existing_artifacts_unchanged", True)))
    false_promotion = bool(promotion.get("promoted") and not validation.get("passed"))
    return {
        "status": status, "outcome": trace.get("outcome"),
        "complete_acquisition_success": complete_success,
        "concepts_created": len(created),
        "representation_selected": (trace.get("representation_selection", {}) or {}).get(
            "selected_representation"),
        "validation_passed": bool(validation.get("passed")),
        "promotion_promoted": bool(promotion.get("promoted")),
        "false_promotion": false_promotion,
        "downstream_success": bool(downstream.get("success")),
        "downstream_status": downstream.get("status"),
        "historical_artifacts_unchanged": bool(historical.get(
            "existing_artifacts_unchanged", True)),
        "existing_degradation": float(historical.get("existing_degradation", 0.0)),
        "trace_has_required_fields": all(k in trace for k in REQUIRED_TRACE_FIELDS),
        "wall_seconds": float(trace.get("wall_seconds", 0.0)),
        "validation_n_queries": int(validation.get("n_queries", 0)),
        "experiments": int((trace.get("external_evidence", {}) or {}).get("count", 0)),
    }


def execute_acquisition_cases(loop: AcquisitionLoop, cases: Sequence[Mapping[str, Any]],
                              *, max_experiments: int | None = None
                              ) -> list[dict[str, Any]]:
    records = []
    for case in cases:
        env = str(case["environment"])
        seed = int(case["seed"])
        noisy = case.get("noisy_config")
        trace = loop.acquire_episode(
            env, seed, max_experiments=case.get("max_experiments", max_experiments),
            noisy=noisy, force_approximation=bool(case.get("force_approximation", False)))
        score = score_acquisition_trace(trace)
        records.append({
            "case_id": f"{env}_{case.get('profile', 'unknown')}_{seed}",
            "environment": env, "profile": case.get("profile"), "seed": seed,
            "expected_identifiable": bool(case.get("identifiable", True)),
            "noisy": bool(case.get("noisy", False)),
            "score": score,
            "trace": sanitize_trace(trace),
        })
    return records


def summarize_acquisition_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    identifiable = [r for r in records if r.get("expected_identifiable")]
    def rate(items, key):
        return float(np.mean([float(r["score"].get(key, False)) for r in items])) \
            if items else None
    return {
        "n": len(records),
        "identifiable_n": len(identifiable),
        "complete_acquisition_success": rate(identifiable,
                                              "complete_acquisition_success"),
        "false_promotion_rate": float(np.mean(
            [float(r["score"].get("false_promotion", False)) for r in records])),
        "downstream_success_rate": rate(records, "downstream_success"),
        "historical_artifacts_unchanged_rate": rate(
            records, "historical_artifacts_unchanged"),
        "by_environment": {
            env: {
                "n": len(group),
                "complete_acquisition_success": rate(group,
                                                      "complete_acquisition_success"),
                "downstream_success": rate(group, "downstream_success"),
            } for env in sorted({r["environment"] for r in records})
            for group in [[r for r in records if r["environment"] == env]]
        },
        "by_profile": {
            f"{env}:{profile}": {
                "n": len(group),
                "complete_acquisition_success": rate(group,
                                                      "complete_acquisition_success"),
                "statuses": sorted({r["score"].get("status") for r in group}),
            } for (env, profile) in sorted({(r["environment"], str(r.get("profile")))
                                            for r in records})
            for group in [[r for r in records if r["environment"] == env and
                           str(r.get("profile")) == profile]]
        },
    }
