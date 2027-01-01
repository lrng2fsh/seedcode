"""Resumable M5.2 research driver across stages A-J."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .experiment_utils import raw_record, write_artifact
from .evidence_integrity import (
    AppendOnlyLedger, sha256_file, verify_integrity_manifest,
    write_integrity_manifest,
)
from .independent_evaluator import evaluate
from .isolation import isolation_evidence
from .mutation_testing import run_mutation_testing
from .neural_contribution import run_baseline_matrix
from .acquisition_experiments import run_acquisition_experiments
from .transfer_experiments import run_transfer_experiments
from .continual_learning import run_continual_experiments
from .composition_experiments import run_composition_experiments
from .external_verification import run_external_experiments
from .promotion_experiment import run_promotion_experiments
from .historical_reproduction import run_historical_reproduction
from .benchmark_families import verify_out_of_language_definitions
from .resource_accounting import BudgetTracker, summarize_resource_matrix
from .report import write_report

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "configs/meshconcept/m52_protocol_v1.json"
STAGES = tuple("ABCDEFGHIJ")
INFRASTRUCTURE_GATES = ("A", "B")
CENTRAL_GATES = ("C", "F", "G", "I", "J")


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def _git_head(root: Path = ROOT) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True).strip()
    except Exception:
        return "UNKNOWN"


def decide(gate_status: Mapping[str, bool], gate_checks: Mapping[str, Any],
           protocol: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Pre-registered deterministic decision mapping from independent gates."""
    reasons: list[str] = []
    if not gate_status.get("gate_a") or not gate_status.get("gate_b"):
        if not gate_status.get("gate_a"):
            reasons.append("Gate A evaluator integrity/mutation coverage not satisfied")
        if not gate_status.get("gate_b"):
            reasons.append("Gate B verified permission isolation not established")
        return "BLOCKED", reasons
    k_status = str((gate_checks.get("K") or {}).get("status", ""))
    if k_status == "BLOCKED":
        reasons.append("Gate K historical reproduction is BLOCKED")
        return "BLOCKED", reasons
    if all(bool(v) for v in gate_status.values()) and len(gate_status) >= 11:
        and_required = True
    else:
        and_required = False
    if and_required:
        return "PROCEED", ["All independent gates A-K satisfied"]
    for name, passed in sorted(gate_status.items()):
        if not passed:
            reasons.append(f"{name.upper()} not satisfied")
    central = sum(1 for gate in CENTRAL_GATES
                  if gate_status.get(f"gate_{gate.lower()}"))
    d_ok = bool(gate_status.get("gate_d"))
    if central >= 3:
        return "REVISE", reasons
    if d_ok:
        return "PIVOT", reasons + ["Gate D supports neural contribution but central "
                                   "mesh architecture gates are insufficient"]
    return "STOP", reasons + ["Gate D not supported and central architecture gates "
                              "are insufficient"]


def reproduce_evaluator_defects(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Show old M5.1 evaluator accepted malformed evidence rejected by M5.2."""
    from seedcode.meshconcept.m51.independent_evaluator import evaluate as old_eval
    raw_old = {"A": [{"checkpoint_before": None, "checkpoint_after": None,
                      "independent_reference_correct": True,
                      "isolation_canary_passed": True}],
               "B": [{"family": "categorical", "independent_correct": True,
                      "provenance_audited": True,
                      "hidden_answer_inaccessible": True,
                      "downstream_reuse_correct": True},
                     {"family": "numerical", "independent_correct": True,
                      "provenance_audited": True,
                      "hidden_answer_inaccessible": True,
                      "downstream_reuse_correct": True}],
               "C": [{"automatic_accuracy": 1.0, "best_fixed_accuracy": 1.0,
                      "selection_independent": True,
                      "resource_measurements_present": True}],
               "D": [{"complete_acquisition_success": True,
                      "heldout_validation_passed": True,
                      "confirmation_independent": True}],
               "E": [{"family": "a", "negative_transfer_reduced": True,
                      "contradictions_preserved": True,
                      "filtered_degradation": 0.0, "related_savings": 0.1},
                     {"family": "b", "negative_transfer_reduced": True,
                      "contradictions_preserved": True,
                      "filtered_degradation": 0.0, "related_savings": 0.1}],
               "F": [{"ground_truth_correct": True, "promoted": True,
                      "rollback_from_real_observation": True,
                      "duplicate_control_passed": True,
                      "false_control_rejected": True,
                      "unique_external_queries": 4,
                      "family": f} for f in ("a", "b", "a", "b", "a")],
               "G": [{"new_routing_correct": True, "existing_retained": True,
                      "checkpoint_before": "a", "checkpoint_after": "a",
                      "routing_time_seconds": 0.1}],
               "H": [{"acquisition_correct": True, "existing_retained": True,
                      "duplicates": 0, "downstream_correct": True}
                     for _ in range(25)],
               "I": [], "J": []}
    old_protocol_path = ROOT / "configs/meshconcept/m51_protocol_v1.json"
    old_protocol = json.loads(old_protocol_path.read_text(encoding="utf-8"))
    old_result = old_eval(raw_old, old_protocol)
    defects = {
        "old_m51_results": {
            "checkpoint_none_equals_none_accepted_by_m51_gate_a":
                old_result["gate_status"].get("gate_a") is True,
            "self_reported_booleans_accepted_by_m51_gate_b":
                old_result["gate_status"].get("gate_b") is True,
            "empty_gate_i_or_j_accepted":
                old_result["gate_status"].get("gate_i") is True or
                old_result["gate_status"].get("gate_j") is True,
        },
        "m51_defects_list": [
            "None == None accepted for checkpoint hashes",
            "negative/NaN/boolean resource values not validated",
            "self-reported boolean assertions accepted as evidence",
            "duplicate/replayed records not rejected",
            "warm runs collapsed into one record per baseline",
            "accuracy not range-checked",
            "internal goal-state comparison mislabeled external planning verification",
            "arbitrary cost proxy compared with experiment count",
        ],
        "corrected_by": "seedcode/meshconcept/m52/independent_evaluator.py",
    }
    return {"schema_version": "meshconcept-m52-evaluator-defects-v1", **defects}


def _record_mutation(root: Path, commit: str, protocol: Mapping[str, Any],
                     mutation: Mapping[str, Any], defects: Mapping[str, Any],
                     *, config_id: str) -> dict[str, Any]:
    coverage = [{"requirement_id": c["requirement_id"],
                 "negative_rejected": c["all_negative_rejected"],
                 "mutation_count": c.get("mutation_count", c.get("count"))}
                for c in mutation["coverage"]]
    artifact = write_artifact(
        root, f"artifacts/raw/A/{config_id}_mutation_coverage.json",
        {"mutation": mutation, "evaluator_defects": defects})
    oc_artifact = write_artifact(
        root, f"artifacts/raw/A/{config_id}_family_c_verification.json",
        verify_out_of_language_definitions(1))
    return raw_record(
        root, gate="A", family="meta", scenario="evaluator_integrity",
        seed=1, architecture="mesh_full", kind="categorical",
        predicted=[0], observed=[0], input_names=["x0"], tolerance=0.0,
        extra={"mutation_coverage": coverage,
               "mutation_total": mutation["total_mutations"],
               "mutation_rejected": mutation["rejected"],
               "requirements_all_rejected": mutation["requirements_all_rejected"],
               "requirements_total": mutation["requirements_total"],
               "evaluator_defects": defects},
        artifact_rel=f"artifacts/raw/A/{config_id}_evaluator_integrity.json",
        commit=commit, config_id=config_id,
        artifact_paths=[artifact, oc_artifact])


def _record_isolation(root: Path, commit: str, isolation: Mapping[str, Any],
                      *, config_id: str) -> dict[str, Any]:
    payload = isolation.get("permission_probe_payload") or {}
    probe_path = write_artifact(
        root, f"artifacts/isolation/{config_id}_permission_probe.json", payload)
    rel = str(probe_path.relative_to(root)).replace("\\", "/")
    return raw_record(
        root, gate="B", family="meta", scenario="permission_isolation",
        seed=1, architecture="mesh_full", kind="categorical",
        predicted=[0], observed=[0], input_names=["x0"], tolerance=0.0,
        extra={"permission_probe": {"artifact": rel,
                                    "sha256": sha256_file(probe_path)},
               "permitted_field_canary": payload.get("permitted_field_canary") or {}},
        artifact_rel=f"artifacts/raw/B/{config_id}_permission_isolation.json",
        commit=commit, config_id=config_id,
        artifact_paths=[probe_path])


def _statistical_summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    checks = evaluation.get("gate_checks") or {}
    summary: dict[str, Any] = {
        "gate_status": evaluation.get("gate_status"),
        "gate_d_details": checks.get("D", {}).get("details"),
        "gate_h_details": checks.get("H", {}).get("details"),
        "gate_j_false_promotion_interval":
            checks.get("J", {}).get("false_promotion_interval"),
        "gate_e_paired_aggregation_present": bool(
            (checks.get("E") or {}).get("paired_aggregation")),
        "method_note": ("Wilson 95% and exact binomial 95% intervals for binary rates; "
                        "paired bootstrap for paired accuracy/example differences; "
                        "family/scenario/seed paired aggregation"),
    }
    return summary


def run(output: str | Path, *, stage: str = "all", device: str = "cpu",
        smoke: bool = False, max_hours: float = 8.0,
        seeds: Sequence[int] | None = None,
        freeze_manifest: str | Path | None = None,
        confirmation_manifest: str | Path | None = None,
        max_experiments: int = 240) -> dict[str, Any]:
    started = time.perf_counter()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    if max_hours < float(protocol.get("budgets", {}).get("research_wall_hours_max", 24)):
        protocol.setdefault("budgets", {})["research_wall_hours_max"] = float(max_hours)
    selected = list(STAGES) if stage == "all" else [stage.upper().replace("STAGE_", "")]
    if selected[0] not in STAGES:
        raise ValueError(f"unknown M5.2 stage: {stage}")
    if seeds is None:
        seeds = [42] if smoke else list(protocol.get("seeds", [42, 43, 44, 45, 46]))
    seeds = [int(s) for s in seeds]
    commit = _git_head(ROOT)
    source_paths = sorted((ROOT / "seedcode/meshconcept").rglob("*.py"))
    fingerprint = {
        "protocol": _hash_file(PROTOCOL),
        "sources": {str(p.relative_to(ROOT)): _hash_file(p) for p in source_paths},
        "seeds": seeds, "smoke": bool(smoke), "selected": selected,
        "freeze_manifest": (_hash_file(Path(freeze_manifest))
                            if freeze_manifest else None),
        "confirmation_manifest": (_hash_file(Path(confirmation_manifest))
                                  if confirmation_manifest else None),
    }
    prior = output / "audit_summary.json"
    if prior.exists():
        try:
            cached = json.loads(prior.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint and not smoke:
                return {**cached, "cache_hit": True}
        except Exception:
            pass
    environment = {"python": sys.version, "platform": platform.platform(),
                   "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(),
                   "gpu": (torch.cuda.get_device_name(0)
                           if torch.cuda.is_available() else None),
                   "device_requested": device, "max_hours": float(max_hours),
                   "commit": commit}
    _write(output / "environment.json", environment)
    tracker = BudgetTracker(protocol, device, output / "budget_state.json")
    raw: dict[str, list[dict[str, Any]]] = {k: [] for k in "ABCDEFGHIJK"}
    outcomes: dict[str, Any] = {}
    root = output

    # Stage A: evaluator defects, mutation coverage and grammar verification.
    if "A" in selected:
        tracker.start_stage("A")
        defects = reproduce_evaluator_defects(protocol)
        _write(output / "evaluator_defects.json", defects)
        mutation = run_mutation_testing(protocol)
        _write(output / "mutation_coverage.json", mutation)
        raw["A"].append(_record_mutation(root, commit, protocol, mutation, defects,
                                         config_id="integrity_v1"))
        outcomes["A"] = {
            "status": "COMPLETE" if mutation["base_fixture_all_gates_passed"]
            else "FAILED",
            "mutation_rejected": mutation["rejected"],
            "mutation_total": mutation["total_mutations"],
            "requirements_all_rejected": mutation["requirements_all_rejected"],
            "requirements_total": mutation["requirements_total"],
        }
        tracker.end_stage("A")
    else:
        mutation = None
        outcomes["A"] = {"status": "NOT_EXECUTED"}

    # Stage B: executable OS/filesystem isolation probe.
    if "B" in selected:
        tracker.start_stage("B")
        isolation = isolation_evidence()
        _write(output / "isolation.json", isolation)
        raw["B"].append(_record_isolation(root, commit, isolation,
                                         config_id="isolation_v1"))
        probe_ok = bool(isolation.get("permission_probe_passed"))
        outcomes["B"] = {
            "status": "PASSED" if probe_ok else "BLOCKED",
            "permission_probe_passed": bool(isolation.get("permission_probe_passed")),
            "protected_files_hashed": isolation.get("protected_files_hashed"),
        }
        tracker.end_stage("B")
    else:
        outcomes["B"] = {"status": "NOT_EXECUTED"}

    # Stage C: autonomous acquisition, downstream reuse and negative controls.
    if "C" in selected:
        tracker.start_stage("C")
        acquisition = run_acquisition_experiments(
            root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
        _write(output / "acquisition_experiments.json", acquisition)
        raw["C"].extend(acquisition["rows"])
        outcomes["C"] = {"status": "COMPLETE",
                         "rows": len(acquisition["rows"]),
                         "summaries": len(acquisition["summaries"])}
        tracker.end_stage("C")
    else:
        outcomes["C"] = {"status": "NOT_EXECUTED"}

    # Stage D: eleven-baseline matrix and neural contribution.
    if "D" in selected:
        tracker.start_stage("D")
        baseline_result = run_baseline_matrix(
            root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
        _write(output / "baseline_matrix.json", baseline_result)
        resource_summary = summarize_resource_matrix(baseline_result["rows_cold_warm"])
        _write(output / "resource_matrix.json", {
            "schema_version": "meshconcept-m52-resource-matrix-v1",
            "smoke": bool(smoke), "seeds": seeds,
            "tasks": baseline_result["tasks"],
            "summary": resource_summary,
            "rows": baseline_result["rows_cold_warm"],
        })
        raw["E"].extend(baseline_result["rows_cold_warm"])
        raw["D"].extend(baseline_result["gate_d_rows"])
        outcomes["D"] = {"status": "COMPLETE",
                         "tasks": baseline_result["tasks"],
                         "rows_cold_warm": len(baseline_result["rows_cold_warm"]),
                         "wall_seconds": baseline_result["wall_seconds"]}
        tracker.end_stage("D")
    else:
        resource_summary = None
        outcomes["D"] = {"status": "NOT_EXECUTED"}

    # Stage E: knowledge transfer experiments (Gate H).
    if "E" in selected:
        tracker.start_stage("E")
        transfer = run_transfer_experiments(root=root, commit=commit, seeds=seeds,
                                            smoke=smoke, device=device)
        _write(output / "transfer_experiments.json", transfer)
        raw["H"].extend(transfer["rows"])
        outcomes["E"] = {"status": "COMPLETE", "rows": len(transfer["rows"])}
        tracker.end_stage("E")
    else:
        outcomes["E"] = {"status": "NOT_EXECUTED"}

    # Stage F: continual learning (Gate F) and composition/abstraction (Gate G).
    if "F" in selected:
        tracker.start_stage("F")
        continual = run_continual_experiments(root=root, commit=commit, seeds=seeds,
                                              smoke=smoke, device=device)
        _write(output / "continual_learning.json", continual)
        raw["F"].extend(continual["rows"])
        composition = run_composition_experiments(root=root, commit=commit,
                                                  seeds=seeds, smoke=smoke,
                                                  device=device)
        _write(output / "composition_experiments.json", composition)
        raw["G"].extend(composition["rows"])
        outcomes["F"] = {"status": "COMPLETE",
                         "continual_rows": len(continual["rows"]),
                         "composition_rows": len(composition["rows"]),
                         "scaling_sizes": continual.get("sizes")}
        tracker.end_stage("F")
    else:
        outcomes["F"] = {"status": "NOT_EXECUTED"}

    # Stage G: external verification (Gate I) and promotion/quarantine (Gate J).
    if "G" in selected:
        tracker.start_stage("G")
        external = run_external_experiments(root=root, commit=commit, seeds=seeds)
        _write(output / "external_verification.json", external)
        raw["I"].extend(external["rows"])
        promotion = run_promotion_experiments(root=root, commit=commit, seeds=seeds)
        _write(output / "promotion_experiments.json", promotion)
        raw["J"].extend(promotion["rows"])
        outcomes["G"] = {"status": "COMPLETE",
                         "external_rows": len(external["rows"]),
                         "promotion_rows": len(promotion["rows"]),
                         "false_promotion_rate": promotion.get("false_promotion_rate"),
                         "task_summaries": external["task_summaries"]}
        tracker.end_stage("G")
    else:
        outcomes["G"] = {"status": "NOT_EXECUTED"}

    # Stage H: historical foundations reproduction (Gate K).
    if "H" in selected:
        tracker.start_stage("H")
        historical = run_historical_reproduction(
            root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
        _write(output / "historical_reproduction.json", historical)
        raw["K"].extend(historical["rows"])
        outcomes["H"] = {"status": "COMPLETE",
                         "rows": len(historical["rows"]),
                         "errors": historical.get("errors")}
        tracker.end_stage("H")
    else:
        outcomes["H"] = {"status": "NOT_EXECUTED"}

    # Stage I: post-freeze untouched confirmation (separate manifest).
    if "I" in selected:
        if freeze_manifest and confirmation_manifest:
            from .confirmation import run_confirmation
            tracker.start_stage("I")
            confirmation = run_confirmation(
                freeze_manifest, confirmation_manifest, output / "confirmation",
                protocol_path=PROTOCOL, device=device, smoke=smoke)
            outcomes["I"] = {
                "status": "COMPLETE",
                "decision": confirmation.get("decision"),
                "decision_reasons": confirmation.get("decision_reasons"),
                "gate_status": confirmation.get("gate_status"),
                "freeze_manifest_sha256": confirmation.get("freeze_manifest_sha256"),
                "confirmation_manifest_sha256":
                    confirmation.get("confirmation_manifest_sha256"),
                "seeds": confirmation.get("seeds"),
            }
            tracker.end_stage("I")
        else:
            outcomes["I"] = {"status": "NOT_EXECUTED",
                             "reason": "no post-freeze confirmation manifest supplied"}
    else:
        outcomes["I"] = {"status": "NOT_EXECUTED"}

    # Stage J: strict independent evaluator and final decision/report.
    tracker.start_stage("J")
    _write(output / "raw_evidence.json", raw)
    evaluation = evaluate(raw, protocol, root=root)
    _write(output / "independent_gate_results.json", evaluation)
    statistical_summary = _statistical_summary(evaluation)
    _write(output / "statistical_summary.json", statistical_summary)
    development_decision, development_reasons = decide(
        evaluation["gate_status"], evaluation["gate_checks"], protocol)
    decision = development_decision
    reasons = development_reasons
    decision_source = "development_evidence"
    if outcomes.get("I", {}).get("status") == "COMPLETE":
        decision = str(outcomes["I"].get("decision") or development_decision)
        reasons = list(outcomes["I"].get("decision_reasons") or development_reasons)
        decision_source = "post_freeze_confirmation"
    ledger_check = AppendOnlyLedger(root / "evidence_ledger.jsonl").verify()
    _write(output / "evidence_ledger_verification.json", ledger_check)
    outcomes["J"] = {"status": "COMPLETE", "decision": decision,
                     "all_gates_passed": evaluation["all_passed"],
                     "ledger_valid": ledger_check["valid"]}
    environment["elapsed_wall_seconds"] = float(time.perf_counter() - started)
    _write(output / "environment.json", environment)
    budget_summary = tracker.end_stage("J")
    _write(output / "budget_summary.json", budget_summary)
    result = {
        "schema_version": "meshconcept-m52-audit-v1",
        "fingerprint": fingerprint, "selected_stages": selected,
        "stage_outcomes": outcomes,
        "gate_status": evaluation["gate_status"],
        "decision": decision,
        "decision_reasons": reasons,
        "decision_source": decision_source,
        "development_decision": development_decision,
        "development_decision_reasons": development_reasons,
        "decision_preliminary": not (freeze_manifest and confirmation_manifest and
                                     outcomes["I"].get("status") == "COMPLETE"),
        "statistical_summary": statistical_summary,
        "resource_matrix_path": ("resource_matrix.json" if resource_summary else None),
        "budget_summary": budget_summary,
        "ledger_verification": ledger_check,
        "cache_hit": False,
    }
    _write(prior, result)
    _write(output / "final_decision.json", {
        "schema_version": "meshconcept-m52-final-decision-v1",
        "decision": decision, "decision_reasons": reasons,
        "decision_source": decision_source,
        "development_decision": development_decision,
        "development_decision_reasons": development_reasons,
        "development_gate_status": evaluation["gate_status"],
        "confirmation_decision": outcomes.get("I", {}).get("decision"),
        "confirmation_gate_status": outcomes.get("I", {}).get("gate_status"),
    })
    write_report(output, result, evaluation, resource_summary, statistical_summary)
    write_integrity_manifest(
        output, output / "evidence_integrity_manifest.json",
        exclude=(output / "evidence_integrity_manifest.json",))
    result["integrity_manifest_verification"] = verify_integrity_manifest(
        output / "evidence_integrity_manifest.json", output)
    _write(output / "evidence_integrity_verification.json",
           result["integrity_manifest_verification"])
    return result
