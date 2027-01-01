"""Independent M5.1 gate calculation from explicit raw observations.

This deliberately does not import M5's reporter or accept its PASS flags.
Missing records fail closed. Synthetic fixtures are solely for mutation tests.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


BASELINES = {"symbolic_cached", "symbolic_abstractions", "monolithic_neural",
             "monolithic_replay", "modular_neural", "independent_neural",
             "hybrid_symbolic_neural", "mesh_full", "mesh_no_memory",
             "mesh_no_transfer", "mesh_no_composition"}
RESOURCE_FIELDS = ("external_queries", "training_examples", "optimizer_updates",
                   "candidate_models_trained", "search_candidates_evaluated",
                   "training_seconds", "inference_seconds", "routing_seconds",
                   "registration_indexing_seconds", "validation_seconds",
                   "model_loading_seconds", "peak_cpu_bytes", "peak_gpu_bytes",
                   "storage_bytes", "active_parameters", "total_parameters",
                   "estimated_flops", "failed_candidate_count",
                   "failed_candidate_seconds", "rejected_hypothesis_count",
                   "rejected_hypothesis_seconds", "acquisition_seconds",
                   "reuse_seconds", "wall_seconds")


def _all(rows, predicate):
    return bool(rows) and all(predicate(row) for row in rows)


def _rate(rows, key):
    return sum(r.get(key) is True for r in rows) / len(rows) if rows else 0.0


def evaluate(raw: dict, protocol: dict) -> dict:
    t = protocol["thresholds"]
    a = raw.get("A", [])
    b = raw.get("B", [])
    c = raw.get("C", [])
    d = raw.get("D", [])
    e = raw.get("E", [])
    f = raw.get("F", [])
    g = raw.get("G", [])
    h = raw.get("H", [])
    i = raw.get("I", [])
    j = raw.get("J", [])
    b_cat = [r for r in b if r.get("family") == "categorical"]
    b_num = [r for r in b if r.get("family") == "numerical"]
    comparison = {r.get("baseline"): r for r in i if r.get("cold_start") is False}
    mesh = comparison.get("mesh_full", {})
    alternatives = [r for name, r in comparison.items() if name != "mesh_full"]
    measured_advantage = bool(mesh and alternatives) and all(
        mesh.get("accuracy", -1) >= r.get("accuracy", 2) - 0.02
        for r in alternatives) and mesh.get("wall_seconds", float("inf")) < min(
        r.get("wall_seconds", 0) for r in alternatives)
    checks = {
        "A": _all(a, lambda r: r.get("checkpoint_before") == r.get("checkpoint_after")
                  and r.get("independent_reference_correct") is True
                  and r.get("isolation_canary_passed") is True),
        "B": _all(b, lambda r: r.get("provenance_audited") is True
                  and r.get("hidden_answer_inaccessible") is True
                  and r.get("independent_correct") is not None
                  and r.get("downstream_reuse_correct") is not None)
             and _rate(b_cat, "independent_correct") >= t["gate_b_autonomous_acquisition"]["categorical_complete_acquisition_min"]
             and _rate(b_num, "independent_correct") >= t["gate_b_autonomous_acquisition"]["numerical_complete_acquisition_min"]
             and _rate(b, "downstream_reuse_correct") >= t["gate_b_autonomous_acquisition"]["downstream_reuse_success_min"],
        "C": _all(c, lambda r: isinstance(r.get("automatic_accuracy"), (int, float))
                  and isinstance(r.get("best_fixed_accuracy"), (int, float))
                  and r["best_fixed_accuracy"] - r["automatic_accuracy"] <= t["gate_c_representation_reliability"]["automatic_within_best_fixed_ratio_max"]
                  and r.get("selection_independent") is True
                  and r.get("resource_measurements_present") is True),
        "D": _all(d, lambda r: r.get("heldout_validation_passed") is True
                  and r.get("confirmation_independent") is True
                  and r.get("complete_acquisition_success") is not None)
             and _rate(d, "complete_acquisition_success") >= t["gate_d_compositional_discovery"]["novel_composition_success_min"],
        "E": _all(e, lambda r: r.get("negative_transfer_reduced") is True
                  and r.get("contradictions_preserved") is True
                  and r.get("filtered_degradation") is not None
                  and r["filtered_degradation"] <= t["gate_e_context_memory"]["incompatible_degradation_vs_scratch_max"]
                  and r.get("related_savings") is not None
                  and r["related_savings"] > 0)
             and len({r.get("family") for r in e}) >= 2,
        "F": len(f) >= 5 and len({r.get("family") for r in f}) >= 2 and
             _all(f, lambda r: r.get("ground_truth_correct") is not None
                  and (not r.get("promoted") or r["ground_truth_correct"] is True)
                  and r.get("rollback_from_real_observation") is True
                  and r.get("duplicate_control_passed") is True
                  and r.get("false_control_rejected") is True
                  and r.get("unique_external_queries", 0) >= 4),
        "G": _all(g, lambda r: r.get("new_routing_correct") is True
                  and r.get("existing_retained") is True
                  and r.get("checkpoint_before") == r.get("checkpoint_after")
                  and r.get("routing_time_seconds") is not None),
        "H": len(h) >= t["gate_h_lifelong_acquisition"]["min_opportunities"] and
             _all(h, lambda r: r.get("acquisition_correct") is True
                  and r.get("existing_retained") is True
                  and r.get("duplicates") == 0
                  and r.get("downstream_correct") is True),
        "I": _all(i, lambda r: r.get("baseline") in BASELINES
                  and all(r.get(field) is not None for field in RESOURCE_FIELDS)
                  and r.get("accuracy") is not None
                  and r.get("cold_start") is not None
                  and r.get("acquisition_included") is True
                  and r.get("wall_seconds", -1) >= r.get("acquisition_seconds", float("inf"))
                  and r.get("information_access_hash") is not None
                  and r.get("budget_id") is not None)
             and {r.get("baseline") for r in i} == BASELINES
             and all({r.get("cold_start") for r in i if r.get("baseline") == name}
                     == {True, False} for name in BASELINES)
             and len({r.get("information_access_hash") for r in i}) == 1
             and len({r.get("budget_id") for r in i}) == 1
             and measured_advantage,
        "J": _all(j, lambda r: r.get("prediction_committed_before_outcome") is True
                  and r.get("permitted_fields_only") is True
                  and r.get("externally_executed") is True
                  and r.get("observed_terminal_goal") is True
                  and r.get("invalid_action_rejected") is True),
    }
    return {"gate_status": {f"gate_{k.lower()}": value for k, value in checks.items()},
            "all_passed": all(checks.values()),
            "decision": "INCONCLUSIVE" if not all(checks.values()) else "ELIGIBLE_FOR_REVIEW",
            "note": "A pass requires complete raw evidence; historical M5 PASS flags are ignored."}


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m seedcode.meshconcept.m51.independent_evaluator RAW_JSON PROTOCOL_JSON")
    raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    protocol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    print(json.dumps(evaluate(raw, protocol), indent=2))


if __name__ == "__main__":
    main()
