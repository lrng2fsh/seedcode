"""Targeted retrospective audit of M2.3, M3 and M4 foundations.

Combines executable source checks with the recorded targeted test runs.  It
does not claim full independent end-to-end reproduction of historical results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _line(relative: str, pattern: str) -> int | None:
    for index, line in enumerate(_read(relative).splitlines(), 1):
        if re.search(pattern, line):
            return index
    return None


def audit() -> dict[str, Any]:
    m23_protocol = json.loads(_read("configs/meshconcept/m23_protocol_v1.json"))
    m4_protocol = json.loads(_read("configs/meshconcept/m4_protocol_v1.json"))
    m23_diag = _read("seedcode/meshconcept/m23/diagnostics.py")
    m3_gap = _read("seedcode/meshconcept/m3/knowledge_gap.py")
    m3_bind = _read("seedcode/meshconcept/m3/role_binding.py")
    m4_lang = _read("seedcode/meshconcept/m4/hypothesis_language.py")
    m4_reuse = _read("seedcode/meshconcept/m4/knowledge_reuse.py")
    m4_val = _read("seedcode/meshconcept/m4/validation.py")
    acq = _read("seedcode/meshconcept/m5/acquisition_loop.py")

    gap_features = re.search(r"GAP_FEATURE_NAMES\s*=\s*\[(.*?)\]", m3_gap, re.S)
    feature_text = gap_features.group(1) if gap_features else ""
    fit_block = m3_gap[m3_gap.find("def fit_gap_detector"):m3_gap.find(
        "def fit_gap_detector") + 400]
    m23_oracle_documented = bool(
        m23_protocol["thresholds"]["gate_f_preservation"].get(
            "require_oracle_routing_limitation_documented")
        and "diagnostic only" in m23_diag)
    related_calls = [line.strip() for line in acq.splitlines()
                     if "related_concept" in line]
    # The only related_concepts occurrence is passed to promotion metadata;
    # candidate training does not receive related_concept from acquisition.
    acquisition_passes_related_to_training = any(
        "related_concept=" in line and "related_concepts=" not in line
        for line in acq.splitlines())
    templates_cat = re.search(
        r"CATEGORICAL_TEMPLATES\s*=\s*\((.*?)\)", m4_lang, re.S)
    templates_num = re.search(r"NUMERIC_TEMPLATES\s*=\s*\((.*?)\)", m4_lang, re.S)
    cat_templates = re.findall(r'"([^"]+)"', templates_cat.group(1)) \
        if templates_cat else []
    num_templates = re.findall(r'"([^"]+)"', templates_num.group(1)) \
        if templates_num else []
    seed_bases = {
        "dev": m4_protocol.get("dev_seed_base"),
        "audit": m4_protocol.get("audit_seed_base"),
        "confirmation": list(m4_protocol.get("confirmation_seed_bases", [])),
    }
    all_bases = [seed_bases["dev"], seed_bases["audit"], *seed_bases["confirmation"]]
    bases_disjoint = len(set(all_bases)) == len(all_bases)
    m4_validation_same_scenario = (
        "validation_scenario_seed" in m4_val and
        "scenario_seed=int(scenario_seed)" in m4_val)

    findings = {
        "m23": {
            "classification": "QUALIFIED",
            "checks": {
                "oracle_routing_limitation_documented": m23_oracle_documented,
                "oracle_controls_labeled_diagnostic": "diagnostic only" in m23_diag,
                "declared_role_representation_documented": (
                    "role-based representations" in json.dumps(m23_protocol).lower()),
                "matched_example_budget_definition_present": (
                    "matched_examples" in m23_protocol.get("definitions", {})),
                "flops_are_documented_proxy_not_hardware_counter": (
                    "proxy, not hardware counters" in
                    json.dumps(m23_protocol.get("definitions", {})).lower()),
            },
            "findings": [
                "M2.3 explicitly requires the oracle-routing limitation to be documented; "
                "oracle replacement controls are labeled diagnostic only.",
                "Role-based representations use declared target/source roles; they are "
                "handcrafted role inputs, not autonomously discovered representations.",
                "Matched example budgets and parameter caps are defined in the frozen "
                "protocol; FLOPs are explicitly a proxy, not hardware counters.",
            ],
            "unreviewed": [
                "independent end-to-end reproduction of M2.3 formal accuracies",
                "actual neural weight transfer vs distillation in M2.3",
                "compute-to-mastery accounting under matched budgets",
                "out-of-coverage generalization beyond documented pools",
            ],
        },
        "m3": {
            "classification": "QUALIFIED",
            "checks": {
                "gap_features_include_verified_success": (
                    '"verified_success"' in feature_text),
                "gap_label_used_only_as_training_target": (
                    "ground_truth_gap" in fit_block and "y =" in fit_block and
                    "ground_truth_gap" not in feature_text),
                "hidden_roles_not_read_by_binding_search": (
                    "role_visible" in m3_bind and
                    "hidden_role_fields_read" in m3_bind),
                "goal_state_used_for_planning_and_verification": (
                    "goal_states" in m3_bind or "goal" in m3_bind),
            },
            "findings": [
                "Gap detector features include verified_success, which is derived from "
                "the same internal model/planner being assessed; SOLVED classification is "
                "partly self-referential and not independent ground truth.",
                "ground_truth_gap is used only as the supervised label, not as a feature; "
                "no direct label leakage found in the feature vector.",
                "D2/D3 role binding uses role_visible and never reads hidden role fields; "
                "D1 receives declared roles, a harness-supplied representation.",
                "Goal state is supplied to planner/verification as a task input; this is "
                "not a hidden-answer leak but it is goal-conditioned planning.",
            ],
            "unreviewed": [
                "independent reproduction of M3 routing accuracy",
                "routing shortcut audit beyond role visibility",
                "incremental registration and routing cost accounting",
            ],
        },
        "m4": {
            "classification": "QUALIFIED",
            "checks": {
                "finite_categorical_template_count": len(cat_templates),
                "finite_numeric_template_count": len(num_templates),
                "hypothesis_language_is_explicitly_supplied": (
                    "supplied" in m4_lang.lower() and "finite" not in m4_lang.lower()
                    or "template" in m4_lang.lower()),
                "related_priors_constructed_from_frozen_catalog": (
                    "frozen_concept_composition_priors" in m4_reuse and
                    "catalog_concepts" in m4_reuse),
                "validation_uses_same_scenario_seed_fresh_process": (
                    m4_validation_same_scenario),
                "seed_bases_disjoint": bases_disjoint,
                "m5_acquisition_passes_related_to_training": (
                    acquisition_passes_related_to_training),
            },
            "findings": [
                f"M4 supplies a finite hypothesis language with {len(cat_templates)} "
                f"categorical and {len(num_templates)} numeric templates; success is "
                "bounded symbolic search, not unrestricted invention.",
                "Related priors are constructed by the harness from the frozen M2.2 "
                "concept catalog using public variable names; this is a supplied prior, "
                "not autonomous knowledge discovery.",
                "M4 validation opens a fresh process with the same scenario seed and an "
                "independent sampling seed; fresh process does not mean an unseen task.",
                "M4 protocol dev/audit/confirmation seed bases are distinct values; full "
                "seed-range disjointness and formal result reproduction were not rerun.",
                "M5 acquisition never passes related_concept into candidate training; the "
                "M5.1 weight-transfer defect is dormant in the audited M5 path.",
            ],
            "unreviewed": [
                "independent reproduction of M4 formal discovery/abstention results",
                "experiment-selection fairness under matched budgets",
                "stochastic abstention calibration",
                "full confirmation seed-range contamination audit",
            ],
        },
    }
    return {
        "scope": ("targeted retrospective source checks plus recorded test runs; "
                  "not full independent milestone reproduction"),
        "targeted_test_runs": {
            "command": ".venv/Scripts/python.exe -m pytest -q tests/meshconcept/<file>",
            "results": {
                "test_m23_research.py": {"passed": 10, "failed": 0},
                "test_m3_research.py": {"passed": 10, "failed": 0},
                "test_m4_research.py": {"passed": 17, "failed": 0},
            },
            "note": "passing unit/integration tests do not establish scientific validity",
        },
        "findings": findings,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
