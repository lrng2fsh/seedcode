"""Synthetic gate mutations: verifies rejection, not scientific performance."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .independent_evaluator import BASELINES, RESOURCE_FIELDS, evaluate


def fixture() -> dict:
    return {
        "A": [{"checkpoint_before": "a", "checkpoint_after": "a",
               "independent_reference_correct": True, "isolation_canary_passed": True}],
        "B": [{"family": family, "independent_correct": True,
               "provenance_audited": True, "hidden_answer_inaccessible": True,
               "downstream_reuse_correct": True}
              for family in ("categorical", "numerical")],
        "C": [{"automatic_accuracy": 1.0, "best_fixed_accuracy": 1.0,
               "selection_independent": True, "resource_measurements_present": True}],
        "D": [{"complete_acquisition_success": True,
               "heldout_validation_passed": True, "confirmation_independent": True}],
        "E": [{"family": family, "negative_transfer_reduced": True,
               "contradictions_preserved": True, "filtered_degradation": 0.0,
               "related_savings": 0.1} for family in ("one", "two")],
        "F": [{"family": "one" if i < 3 else "two",
               "ground_truth_correct": True, "promoted": True,
               "rollback_from_real_observation": True, "duplicate_control_passed": True,
               "false_control_rejected": True, "unique_external_queries": 4}
              for i in range(5)],
        "G": [{"new_routing_correct": True, "existing_retained": True,
               "checkpoint_before": "a", "checkpoint_after": "a",
               "routing_time_seconds": 0.1}],
        "H": [{"acquisition_correct": True, "existing_retained": True,
               "duplicates": 0, "downstream_correct": True} for _ in range(25)],
        "I": [{**{field: 1 for field in RESOURCE_FIELDS},
               "baseline": name,
               "wall_seconds": 2.0 if name == "mesh_full" else 3.0,
               "accuracy": 1.0,
               "cold_start": cold, "acquisition_included": True,
               "information_access_hash": "same", "budget_id": "same"}
              for name in sorted(BASELINES) for cold in (True, False)],
        "J": [{"prediction_committed_before_outcome": True,
               "permitted_fields_only": True, "externally_executed": True,
               "observed_terminal_goal": True, "invalid_action_rejected": True}],
    }


def run(protocol: dict) -> dict:
    base = fixture()
    assert evaluate(base, protocol)["all_passed"]
    mutations = {
        "A": ("checkpoint_after", "changed"),
        "B": ("hidden_answer_inaccessible", False),
        "C": ("automatic_accuracy", 0.0),
        "D": ("heldout_validation_passed", False),
        "E": ("related_savings", -0.1),
        "F": ("ground_truth_correct", False),
        "G": ("existing_retained", False),
        "H": ("duplicates", 3),
        "I": ("external_queries", None),
        "J": ("externally_executed", False),
    }
    results = []
    for gate, (key, value) in mutations.items():
        mutated = copy.deepcopy(base)
        mutated[gate][0][key] = value
        status = evaluate(mutated, protocol)["gate_status"][f"gate_{gate.lower()}"]
        results.append({"gate": gate, "mutation": key, "rejected": not status})
        missing = copy.deepcopy(base); missing.pop(gate)
        results.append({"gate": gate, "mutation": "missing_required_evidence",
                        "rejected": not evaluate(missing, protocol)["gate_status"][f"gate_{gate.lower()}"]})
    return {"synthetic_only": True, "mutations": results,
            "rejected": sum(r["rejected"] for r in results), "total": len(results)}


if __name__ == "__main__":
    path = Path("configs/meshconcept/m5_protocol_v1.json")
    print(json.dumps(run(json.loads(path.read_text(encoding="utf-8"))), indent=2))
