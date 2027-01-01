"""Human-readable reporting for M5.2 independent validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def build_markdown_report(summary: Mapping[str, Any],
                          gate_results: Mapping[str, Any],
                          resource_summary: Mapping[str, Any] | None = None,
                          statistical_summary: Mapping[str, Any] | None = None) -> str:
    lines = ["# MeshConcept M5.2 independent validation report", ""]
    decision = summary.get("decision", "UNKNOWN")
    reasons = summary.get("decision_reasons") or []
    lines.append(f"## Decision: {decision}")
    lines.append("")
    if reasons:
        lines.append("Reasons:")
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")
    lines.append("## Independent gate results")
    lines.append("")
    lines.append("| Gate | Satisfied | Status / key metrics |")
    lines.append("|---|---|---|")
    checks = gate_results.get("gate_checks") or {}
    for gate in "ABCDEFGHIJK":
        info = checks.get(gate) or {}
        satisfied = bool(info.get("satisfied"))
        status = info.get("status")
        if status is None:
            if gate == "C":
                status = (f"cat={info.get('categorical_accuracy')} "
                          f"num={info.get('numerical_accuracy')} "
                          f"reuse={info.get('downstream_reuse_accuracy')}")
            elif gate == "D":
                status = (f"neural_families={info.get('families_with_neural_advantage')}")
            elif gate == "E":
                status = (f"mesh_cold={info.get('mesh_cold_median')} "
                          f"best_cold={info.get('best_cold_median')} "
                          f"best={info.get('best_competitor')} "
                          f"mesh_acc={info.get('mesh_accuracy_median')} "
                          f"best_acc={info.get('best_competitor_accuracy_median')}")
            elif gate == "F":
                status = (f"n={info.get('n_opportunities')} "
                          f"acq={info.get('acquisition_accuracy')} "
                          f"ret={info.get('retention_accuracy')} "
                          f"mixed={info.get('mixed_accuracy')}")
            elif gate == "G":
                status = (f"n={info.get('n')} acc={info.get('accuracy')} "
                          f"unseen={info.get('unseen_inputs_disjoint')}")
            elif gate == "H":
                status = (f"status={info.get('status')} pairs="
                          f"{len(info.get('details') or {})}")
            elif gate == "I":
                status = (f"pred_acc={info.get('prediction_accuracy')} "
                          f"plans={info.get('plan_rows')} "
                          f"controls={info.get('negative_controls_rejected')}")
            elif gate == "J":
                status = (f"promoted={info.get('promoted')} "
                          f"fpr={info.get('false_promotion_rate')} "
                          f"quarantine={info.get('quarantine_demonstrated')}")
            elif gate == "K":
                status = f"status={info.get('status')} records={len(info.get('records') or [])}"
            elif gate == "A":
                status = (f"requirements={info.get('mutation_requirements')}/"
                          f"{info.get('required_requirements')} "
                          f"rejected={info.get('all_negative_rejected')}")
            elif gate == "B":
                status = f"status={info.get('status')}"
            else:
                status = ""
        lines.append(f"| {gate} | {'PASS' if satisfied else 'FAIL'} | {status} |")
    lines.append("")
    if summary.get("stage_outcomes"):
        lines.append("## Stage outcomes")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(summary["stage_outcomes"], indent=2, default=str))
        lines.append("```")
        lines.append("")
    if statistical_summary:
        lines.append("## Statistical summary")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(statistical_summary, indent=2, default=str)[:12000])
        lines.append("```")
        lines.append("")
    if resource_summary:
        compact = {k: v for k, v in resource_summary.items() if k != "by_family"}
        lines.append("## Resource matrix summary")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(compact, indent=2, default=str)[:12000])
        lines.append("```")
        lines.append("")
    issues = gate_results.get("record_issues") or []
    lines.append("## Record integrity issues")
    lines.append("")
    lines.append(f"Total: {len(issues)}")
    if issues:
        lines.extend(f"- {x}" for x in issues[:50])
    lines.append("")
    return "\n".join(lines)


def write_report(output: Path, summary: Mapping[str, Any],
                 gate_results: Mapping[str, Any],
                 resource_summary: Mapping[str, Any] | None = None,
                 statistical_summary: Mapping[str, Any] | None = None) -> Path:
    text = build_markdown_report(summary, gate_results, resource_summary,
                                 statistical_summary)
    path = Path(output) / "report.md"
    path.write_text(text + "\n", encoding="utf-8")
    return path
