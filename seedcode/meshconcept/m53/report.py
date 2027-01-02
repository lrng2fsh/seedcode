"""Markdown report for M5.3 independent validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def build_markdown_report(summary: Mapping[str, Any],
                          gate_results: Mapping[str, Any],
                          resource_summary: Mapping[str, Any] | None = None,
                          statistical_summary: Mapping[str, Any] | None = None) -> str:
    lines = ["# MeshConcept M5.3 adaptive acquisition — independent report", ""]
    lines.append(f"## Decision: {summary.get('decision', 'UNKNOWN')}")
    lines.append("")
    lines.append(f"- Decision source: {summary.get('decision_source', 'UNKNOWN')}")
    lines.append(f"- Decision rule: {summary.get('decision_rule', 'UNKNOWN')}")
    development_decision = summary.get("development_decision")
    if development_decision:
        lines.append(f"- Development decision: {development_decision}")
    lines.append("")
    for reason in summary.get("decision_reasons") or []:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append("Gate table scope: **post-freeze confirmation**"
                 if summary.get("decision_source") == "post_freeze_confirmation"
                 else "Gate table scope: **development evidence**")
    lines.append("")
    lines.append("| Gate | Result | Key metrics |")
    lines.append("|---|---|---|")
    checks = gate_results.get("gate_checks") or {}
    for gate in "ABCDEFGHIJK":
        info = checks.get(gate) or {}
        ok = bool(info.get("satisfied"))
        if gate == "C":
            detail = (f"cat={info.get('categorical_accuracy')} "
                      f"num={info.get('numerical_accuracy')} "
                      f"reuse={info.get('downstream_reuse_accuracy')} "
                      f"threshold={info.get('threshold_success_rate')}")
        elif gate == "D":
            detail = (f"cost_reduction={info.get('cost_reduction_fraction')} "
                      f"acc_diff={info.get('accuracy_diff_adaptive_minus_original', {}).get('mean')}")
        elif gate == "E":
            detail = (f"qualified={info.get('accuracy_qualified_baselines')} "
                      f"best={info.get('strongest_accuracy_qualified_baseline')} "
                      f"reduction={info.get('cost_reduction_vs_qualified')} "
                      f"frontier={info.get('pareto_frontier')}")
        elif gate == "F":
            detail = (f"n={info.get('n_opportunities')} acq={info.get('acquisition_accuracy')} "
                      f"ret={info.get('retention_accuracy')} mixed={info.get('mixed_accuracy')}")
        elif gate == "G":
            detail = (f"reuse_benefiting={info.get('reuse_ablations_benefiting')} "
                      f"neural_gain={info.get('neural_fallback_accuracy_gain')} "
                      f"no_abstain_promotions={info.get('no_abstention_control_promotions')}")
        elif gate == "H":
            detail = (f"promoted={info.get('promoted')} fpr={info.get('false_promotion_rate')} "
                      f"upper5={info.get('statistical_bound_support_upper_le_5pct')} "
                      f"abstain={info.get('appropriate_abstention_rate')} "
                      f"quarantine={info.get('quarantine_demonstrated')}")
        elif gate == "I":
            detail = (f"adaptive_own={info.get('adaptive_own_accuracy')} "
                      f"n={info.get('n_adaptive')} depths={info.get('depths_present')} "
                      f"per_arch={info.get('per_architecture')}")
        elif gate == "J":
            detail = (f"pred={info.get('prediction_accuracy')} "
                      f"attempts={info.get('eligible_planning_attempts')} "
                      f"success={info.get('successful_external_executions')} "
                      f"rate={info.get('plan_success_rate_all_eligible_attempts')} "
                      f"controls={info.get('control_types')}")
        elif gate == "K":
            detail = (f"status={info.get('status')} hist={info.get('historical_ok')} "
                      f"neural={info.get('neural_regression_ok')} "
                      f"retention={info.get('retention_regression_ok')}")
        else:
            detail = json.dumps({k: v for k, v in info.items()
                                 if k not in ("record_issues", "probes")},
                                default=str)[:400]
        lines.append(f"| {gate} | {'PASS' if ok else 'FAIL'} | {detail} |")
    lines.append("")
    lines.append("## Stage outcomes")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(summary.get("stage_outcomes") or {}, indent=2, default=str)[:12000])
    lines.append("```")
    if resource_summary:
        lines.append("")
        lines.append("## Resource summary")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(
            {k: v for k, v in resource_summary.items() if k not in ("rows",)},
            indent=2, default=str)[:12000])
        lines.append("```")
    if statistical_summary:
        lines.append("")
        lines.append("## Statistical summary")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(statistical_summary, indent=2, default=str)[:12000])
        lines.append("```")
    issues = gate_results.get("record_issues") or []
    lines.append("")
    lines.append(f"## Record integrity issues: {len(issues)}")
    for issue in issues[:50]:
        lines.append(f"- {issue}")
    return "\n".join(lines) + "\n"


def write_report(output: Path, summary: Mapping[str, Any],
                 gate_results: Mapping[str, Any],
                 resource_summary: Mapping[str, Any] | None = None,
                 statistical_summary: Mapping[str, Any] | None = None) -> Path:
    path = Path(output) / "report.md"
    path.write_text(build_markdown_report(summary, gate_results, resource_summary,
                                          statistical_summary), encoding="utf-8")
    return path
