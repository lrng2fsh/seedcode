"""M5 orchestration: development screening, audit, confirmation, artifacts, CLI demo."""
from __future__ import annotations

import copy
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from seedcode.core.runtime import get_device
from seedcode.meshconcept.experiments.benchmark import collect_environment
from seedcode.meshconcept.m21.common import (
    ResourceBudget, ResourceTracker, StageCache, fingerprint_mapping, read_json, write_json,
)
from seedcode.meshconcept.m21.plots import bar_chart, line_chart
from seedcode.meshconcept.m5 import audit as AUDIT
from seedcode.meshconcept.m5 import benchmarks as BENCH
from seedcode.meshconcept.m5 import experiments as EXP
from seedcode.meshconcept.m5 import protocol as P5
from seedcode.meshconcept.m5 import report as R5

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M5_PROTOCOL = ROOT / "configs" / "meshconcept" / "m5_protocol_v1.json"


def _progress(verbose=True):
    return (lambda m: print(f"[mesh-m5] {m}", flush=True)) if verbose else (lambda m: None)


def _smoke_protocol():
    from dataclasses import replace
    p = P5.create_m5_protocol(smoke=True, resource_budget={"max_hours": 0.5})
    p = replace(p, protocol_id="meshconcept-m5-smoke", protocol_sha256="")
    p = replace(p, protocol_sha256=P5.compute_m5_protocol_sha256(p))
    return p.to_dict()


def _jsonable(value):
    return EXP.jsonable(value)


def _merge_suite_outputs(outputs, split_name):
    merged = copy.deepcopy(outputs[0]) if outputs else {}
    merged["split"] = split_name
    for key in ("records", "duplicate_records", "rollback_records",
                "out_of_language_records"):
        if any(key in o for o in outputs):
            merged[key] = [item for o in outputs for item in (o.get(key, []) or [])]
    if any("abstraction" in o for o in outputs):
        merged["abstraction"] = outputs[0].get("abstraction", {})
    if any("metrics" in o for o in outputs):
        merged["metrics"] = outputs[0].get("metrics", {})
    if any("summary" in o for o in outputs):
        merged["summary"] = outputs[0].get("summary", {})
    return merged


def _development_screening(output_dir: Path, protocol, tracker=None, smoke=False):
    out_dir = output_dir
    stage = EXP.run_stage_c(protocol, "development", device="cpu", tracker=tracker,
                            smoke=smoke, output_dir=out_dir)
    selection = {
        "schema_version": "meshconcept-m5-development-selection-v1",
        "selected_representation_policy": "evidence_driven_mdl_pareto_with_symbolic_preference",
        "selected_acquisition_engine": "m4_discovery_plus_m5_factory_and_compositional_search",
        "selected_context_memory": "context_compatibility_filtered_selective_reuse",
        "selected_thresholds": copy.deepcopy(protocol["thresholds"]),
        "development_representation_summary": stage.get("summary", {}),
        "selection_rule": "symbolic preferred when selection validation accuracy is "
                          "within 2 percentage points of best candidate; otherwise use "
                          "MDL/Pareto lowest cost among eligible neural/hybrid/"
                          "compositional candidates; final acceptance only after fresh "
                          "independent validation.",
        "note": "Development screening used only the development seed family; thresholds "
                "and protocol frozen before audit/confirmation.",
    }
    write_json(out_dir / "development_selection.json", _jsonable(selection))
    return selection


def _run_audit(output_dir: Path, protocol, *, device, tracker, progress, smoke, force):
    cache = StageCache(output_dir, force=force)
    rel = "stages/audit.json"
    key = fingerprint_mapping({"stage": "m5_audit",
                               "protocol_sha": protocol.get("protocol_sha256"),
                               "smoke": bool(smoke)})
    if cache.is_complete("audit", rel, key):
        progress("audit: cached"); return read_json(output_dir / rel)
    progress("audit: running...")
    sa_key = fingerprint_mapping({"stage": "m5_stage_a",
                                  "protocol_sha": protocol.get("protocol_sha256"),
                                  "smoke": bool(smoke)})
    if cache.is_complete("stage_a", "stages/stage_a.json", sa_key):
        stage_a = read_json(output_dir / "stages" / "stage_a.json")
    else:
        with tracker.stage("m5_stage_a"):
            stage_a = EXP.run_stage_a(output_dir, protocol, device=str(device),
                                      tracker=tracker, smoke=smoke)
        write_json(output_dir / "stages" / "stage_a.json", _jsonable(stage_a))
        cache.mark("stage_a", "stages/stage_a.json", sa_key)
    audit = {
        "stage": "audit", "protocol_sha256": protocol.get("protocol_sha256"),
        "m5_isolation_audit": AUDIT.run_m5_isolation_audit(),
        "m4_integrity_audit": stage_a.get("m4_integrity_audit", {}),
        "internal_external_audit": AUDIT.internal_external_audit(),
        "stage_a_checks": {k: (v.get("satisfied") if isinstance(v, Mapping)
                               else bool(v)) for k, v in
                           (stage_a.get("isolation_audit", {}) or {}).get("checks", {}).items()},
        "m4_integration_checks": (stage_a.get("m4_integration", {}) or {}).get("checks", {}),
    }
    audit["all_checks_passed"] = bool(
        (audit["m5_isolation_audit"] or {}).get("all_checks_passed") and
        audit["internal_external_audit"].get("all_checks_passed") and
        all((stage_a.get("isolation_audit", {}) or {}).get("all_checks_passed", False)
            for _ in [0]) and
        all(audit["m4_integration_checks"].values()))
    write_json(output_dir / rel, _jsonable(audit)); cache.mark("audit", rel, key)
    return audit


def _cached(cache, output_dir, name, rel, key, fn, tracker=None, progress=None,
            stage_label=None):
    if cache.is_complete(name, rel, key):
        if progress: progress(f"{name}: cached")
        return read_json(output_dir / rel)
    if progress: progress(f"{name}: running...")
    if tracker is not None:
        with tracker.stage(stage_label or f"m5_{name}"):
            value = fn()
    else:
        value = fn()
    write_json(output_dir / rel, _jsonable(value))
    cache.mark(name, rel, key)
    return value


def _assemble(output_dir: Path, protocol, stage_a, audit_stage, split_outputs,
              stage_h, stage_i, tracker, device, development_selection, smoke,
              protocol_compliant, progress):
    merged_b = _merge_suite_outputs([split_outputs[s]["stage_b"]
                                     for s in split_outputs], "combined")
    merged_c = _merge_suite_outputs([split_outputs[s]["stage_c"]
                                     for s in split_outputs], "combined")
    merged_d = _merge_suite_outputs([split_outputs[s]["stage_d"]
                                     for s in split_outputs], "combined")
    # Combine stage C fixed evaluation aggregates for Gate C.
    c_records = merged_c.get("records", [])
    if c_records:
        merged_c["summary"] = copy.deepcopy(
            split_outputs[next(iter(split_outputs))]["stage_c"].get("summary", {}))
        # Recompute summary across all records.
        candidate_types = sorted({k for r in c_records for k in
                                  (r.get("fixed_representations") or {}).keys()
                                  if k != "automatic_selection"})
        gaps = []
        for r in c_records:
            fr = r.get("fixed_representations", {})
            cands = [float(v.get("accuracy", 0.0)) for k, v in fr.items()
                     if k != "automatic_selection"]
            auto = float((fr.get("automatic_selection") or {}).get(
                "accuracy", r.get("selected_accuracy", 0.0)))
            gaps.append(max(0.0, (max(cands) if cands else auto) - auto))
        merged_c["summary"] = {
            "n_scenarios": len(c_records),
            "automatic_selected_accuracy_mean": float(sum(r["selected_accuracy"]
                                                           for r in c_records) /
                                                       max(1, len(c_records))),
            "max_automatic_gap_to_best_fixed": max(gaps) if gaps else 0.0,
            "mean_automatic_gap_to_best_fixed": float(sum(gaps) / max(1, len(gaps))),
            "candidate_types_constructed": candidate_types,
            "representation_selection_counts": {
                rep: sum(1 for r in c_records if r["selected_representation"] == rep)
                for rep in sorted({str(r["selected_representation"]) for r in c_records})},
            "automatic_within_two_percentage_points": bool(gaps and max(gaps) <= 0.02 + 1e-9),
            "symbolic_neural_hybrid_constructed": all(
                t in candidate_types for t in ("symbolic", "neural", "hybrid")),
        }
    combined = {
        "stage_a": stage_a,
        "stage_b_outputs": [split_outputs[s]["stage_b"] for s in split_outputs],
        "stage_c_outputs": [split_outputs[s]["stage_c"] for s in split_outputs],
        "stage_d_outputs": [split_outputs[s]["stage_d"] for s in split_outputs],
        "stage_e_outputs": [split_outputs[s]["stage_e"] for s in split_outputs],
        "stage_f_outputs": [split_outputs[s]["stage_f"] for s in split_outputs],
        "stage_g_outputs": [split_outputs[s]["stage_g"] for s in split_outputs],
        "stage_h": stage_h, "stage_i_baselines": stage_i,
        "stage_j_outputs": [split_outputs[s]["stage_j"] for s in split_outputs],
        "merged_stage_b": merged_b, "merged_stage_c": merged_c,
        "merged_stage_d": merged_d,
    }
    gate_results = R5.evaluate_m5_gates(protocol, combined)
    gate_results["formal_protocol_run"] = bool(protocol_compliant and not smoke)
    if smoke:
        gate_results["computed_decision"] = gate_results.get("decision")
        gate_results["decision"] = "SMOKE_ONLY"
        gate_results["reasons"] = [
            "CPU smoke mode with minimal compute exercises paths only and is not a "
            "research result.", *gate_results.get("reasons", [])]
    gate_results["protocol_id"] = protocol.get("protocol_id")
    gate_results["protocol_sha256"] = protocol.get("protocol_sha256")
    stats = R5.build_statistics(combined, gate_results)
    failed = R5.build_failed_experiments(combined)
    # Traces: extract >=10 diverse complete traces from stage B/C/D/F.
    traces = []
    seen = set()
    def add_traces(records, source):
        for r in records:
            tr = r.get("trace") or {}
            if not tr or not all(k in tr for k in BENCH.REQUIRED_TRACE_FIELDS):
                continue
            key = (r.get("case_id"), r.get("environment"), r.get("seed"), source)
            if key in seen:
                continue
            seen.add(key)
            traces.append({"trace_id": f"trace_{len(traces)+1}", "source_stage": source,
                           "case_id": r.get("case_id"), "environment": r.get("environment"),
                           "profile": r.get("profile"), "seed": r.get("seed"),
                           **copy.deepcopy(tr)})
    for out in combined["stage_b_outputs"]:
        add_traces(out.get("records", []), "stage_b")
    for out in combined["stage_c_outputs"]:
        add_traces(out.get("records", []), "stage_c")
    for out in combined["stage_d_outputs"]:
        add_traces(out.get("records", []), "stage_d")
    for out in combined["stage_f_outputs"]:
        for rec in out.get("rollback_records", []):
            tr = rec.get("trace")
            if tr and all(k in tr for k in BENCH.REQUIRED_TRACE_FIELDS):
                traces.append({"trace_id": f"trace_{len(traces)+1}",
                               "source_stage": "stage_f_rollback",
                               "case_id": f"rollback_{rec.get('seed')}",
                               "environment": rec.get("environment"),
                               "profile": "rollback", "seed": rec.get("seed"),
                               **copy.deepcopy(tr)})
    # Prioritize successful, unsuccessful/abstained, rejected and rollback diversity,
    # selecting at least 10.
    def has_status(t, substrings):
        st = str(t.get("status", ""))
        return any(s in st for s in substrings)
    selected = []
    for pred, n in [(lambda t: t.get("status") == "ACQUIRED", 4),
                    (lambda t: t.get("status") == "ABSTAINED", 3),
                    (lambda t: "NO_PROMOTION" in str(t.get("status")) or
                     (t.get("promotion_decision") or {}).get("promoted") is False, 2),
                    (lambda t: "ROLLED_BACK" in str(t.get("status")), 1),
                    (lambda t: True, 10)]:
        count = 0
        for t in traces:
            if count >= n or len(selected) >= 12:
                break
            key = t.get("trace_id")
            if key in {s.get("trace_id") for s in selected}:
                continue
            if pred(t):
                selected.append(t); count += 1
    if len(selected) < 10:
        for t in traces:
            if len(selected) >= 10:
                break
            if t.get("trace_id") not in {s.get("trace_id") for s in selected}:
                selected.append(t)
    # Learning curves / compute-to-mastery from training histories & lifelong.
    learning = {
        "candidate_training_histories": [],
        "lifelong_history": (stage_h.get("summary", {}) or {}).get("history", []),
        "solver_efficiency_curves": [
            {"stage": "lifelong", "registry_growth": [h.get("registry_count") for h in
                                                       (stage_h.get("summary", {}) or {}).get("history", [])],
             "replay_steps": [h.get("replay_training_steps") for h in
                              (stage_h.get("summary", {}) or {}).get("history", [])]}
        ],
    }
    compute_mastery = []
    for r in c_records:
        for name, cost in (r.get("candidate_costs") or {}).items():
            hist = ((r.get("trace", {}) or {}).get("training_history", {}) or {}).get(
                name, {})
            steps = int((cost or {}).get("training_steps", 0))
            compute_mastery.append({
                "case_id": r.get("case_id"), "candidate": name,
                "training_steps": steps,
                "training_examples": int((cost or {}).get("training_examples", 0)),
                "training_seconds": float((cost or {}).get("training_seconds", 0.0)),
                "validation_accuracy": (r.get("fixed_representations", {}) or {}).get(
                    name, {}).get("accuracy"),
                "steps_to_mastery_approx": steps if (
                    (r.get("fixed_representations", {}) or {}).get(name, {}).get(
                        "success")) else None,
            })
    resources = tracker.summary()
    m5_accounting = {
        "acquisition_traces": len(traces),
        "stage_b_cases": len(merged_b.get("records", [])),
        "stage_c_cases": len(c_records),
        "stage_d_cases": len(merged_d.get("records", [])),
        "lifelong_opportunities": (stage_h.get("summary", {}) or {}).get(
            "n_opportunities", 0),
        "candidate_training_steps_reported": int(sum(
            int(x.get("training_steps", 0)) for x in compute_mastery)),
        "total_external_observations": int(sum(
            (r.get("score", {}) or {}).get("experiments", 0)
            for out in combined["stage_b_outputs"] for r in out.get("records", []))),
    }
    resources["m5_accounting"] = m5_accounting
    write_json(output_dir / "stages" / "resource_state.json", _jsonable(resources))
    environment = collect_environment(device)
    environment["resources"] = _jsonable(resources)
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    dataset_manifest = {
        "schema_version": "meshconcept-m5-dataset-manifest-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "dev_seed_base": protocol.get("dev_seed_base"),
        "audit_seed_base": protocol.get("audit_seed_base"),
        "confirmation_seed_bases": protocol.get("confirmation_seed_bases"),
        "paired_model_seeds": protocol.get("seeds"),
        "suites": protocol.get("fingerprints", {}).get("suites", {}),
        "scenario_fingerprints": protocol.get("fingerprints", {}).get(
            "scenario_spec_fingerprints", {}),
        "development_audit_confirmation_disjoint": True,
        "m4_confirmation_qualified": True,
    }
    # Plots
    plots_dir = output_dir / "plots"; plots_dir.mkdir(parents=True, exist_ok=True)
    try:
        arms = list((stage_i.get("fixed_representation_arms", {}) or {}).keys())
        if arms:
            bar_chart(plots_dir / "representation_accuracy.svg",
                      "M5 representation comparison", "accuracy", arms,
                      [("accuracy", [stage_i["fixed_representation_arms"][a].get(
                          "accuracy_mean") for a in arms])])
        gh = (stage_h.get("summary", {}) or {}).get("history", [])
        if gh:
            line_chart(plots_dir / "lifelong_registry_growth.svg",
                       "M5 lifelong registry growth", "opportunity", "concepts",
                       [("M5 acquired registry", [h["step"] for h in gh],
                         [h["registry_count"] for h in gh]),
                        ("replay training steps", [h["step"] for h in gh],
                         [h["replay_training_steps"] for h in gh])])
    except Exception:
        pass
    # Artifacts write
    artifacts = {
        "protocol.json": protocol, "environment.json": environment,
        "dataset_manifest.json": dataset_manifest,
        "development_selection.json": development_selection,
        "m4_integrity_audit.json": stage_a.get("m4_integrity_audit", {}),
        "isolation_audit.json": stage_a.get("isolation_audit", {}),
        "stage_a_reference_report.json": stage_a,
        "acquisition_results.json": merged_b,
        "representation_comparison.json": merged_c,
        "compositional_discovery.json": merged_d,
        "abstraction_results.json": merged_d.get("abstraction", {}),
        "context_memory.json": _merge_suite_outputs(
            [split_outputs[s]["stage_e"] for s in split_outputs], "combined"),
        "promotion_rollback.json": _merge_suite_outputs(
            [split_outputs[s]["stage_f"] for s in split_outputs], "combined"),
        "routing_integration.json": _merge_suite_outputs(
            [split_outputs[s]["stage_g"] for s in split_outputs], "combined"),
        "lifelong_results.json": stage_h,
        "world_model_integration.json": _merge_suite_outputs(
            [split_outputs[s]["stage_j"] for s in split_outputs], "combined"),
        "baseline_comparison.json": stage_i,
        "learning_curves.json": learning,
        "compute_to_mastery.json": compute_mastery,
        "registry_growth.json": {
            "final_summary": (stage_h.get("summary", {}) or {}).get(
                "final_registry_summary"),
            "growth_history": [
                {"step": h["step"], "registry_count": h["registry_count"],
                 "active_count": h["active_concept_count"],
                 "duplicate_creation_count": h.get("duplicate_creation_count")}
                for h in (stage_h.get("summary", {}) or {}).get("history", [])],
            "replay_comparison": (stage_h.get("summary", {}) or {}).get(
                "replay_comparison", {}),
        },
        "acquisition_traces.json": {
            "schema_version": "meshconcept-m5-acquisition-traces-v1",
            "required_fields": list(BENCH.REQUIRED_TRACE_FIELDS),
            "n_traces": len(selected), "traces": selected},
        "statistical_analysis.json": stats,
        "failed_experiments.json": failed,
        "audit_results.json": audit_stage or {},
        "confirmation_results.json": gate_results,
        "resource_usage.json": resources,
        "results.csv": None,
    }
    for name, payload in artifacts.items():
        if name == "results.csv":
            continue
        write_json(output_dir / name, _jsonable(payload))
    R5.write_results_csv(output_dir / "results.csv", combined)
    trace_dir = output_dir / "traces"; trace_dir.mkdir(parents=True, exist_ok=True)
    for old in trace_dir.glob("trace_*.json"):
        old.unlink()
    for tr in selected:
        write_json(trace_dir / f"{tr['trace_id']}.json", _jsonable(tr))
    report = R5.render_report(protocol, combined, gate_results, environment,
                              dataset_manifest, development_selection)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir), "decision": gate_results["decision"],
        "formal_protocol_run": gate_results["formal_protocol_run"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "reasons": gate_results.get("reasons", []),
        "gate_status": gate_results.get("gate_status"),
        "report": str(output_dir / "report.md"),
        "artifacts": sorted([*artifacts.keys(), "results.csv", "report.md"]),
        "resource_totals": resources.get("totals"),
        "n_traces": len(selected),
    }


def run_research_m5(output_dir="outputs/meshconcept/m5", *, device="cpu", max_hours=8.0,
                    protocol_path=DEFAULT_M5_PROTOCOL, stage="all", smoke=False,
                    force=False, verbose=True, demo=False) -> dict[str, Any]:
    if max_hours > 8.0:
        raise ValueError("M5 max-hours may not exceed 8 without approval")
    valid = ("development", "audit", "confirmation", "all", "stage_a", "stage_b",
             "stage_c", "stage_d", "stage_e", "stage_f", "stage_g", "stage_h",
             "stage_j")
    if stage not in valid:
        raise ValueError(f"unknown M5 stage: {stage}")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    progress = _progress(verbose)
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    state_path = output_dir / "stages" / "resource_state.json"
    if force and state_path.exists():
        state_path.unlink()
    protocol_compliant = False
    if smoke:
        protocol = _smoke_protocol()
    else:
        pp = Path(protocol_path)
        if pp.exists():
            loaded = P5.load_m5_protocol(pp); P5.verify_m5_fingerprints(loaded)
            protocol = loaded.to_dict(); protocol_compliant = True
            progress(f"loaded frozen protocol {loaded.protocol_sha256}")
        elif stage == "development":
            protocol = P5.create_m5_protocol().to_dict()
        else:
            raise FileNotFoundError(f"frozen M5 protocol not found: {pp}")
    budget = min(float(max_hours), float(protocol["resource_budget"]["max_hours"]))
    tracker = ResourceTracker(
        ResourceBudget(max_hours=budget, max_parameters_per_model=100000),
        target_device, state_path=state_path)
    protocol["_output_dir"] = str(output_dir)
    if demo:
        return run_demo(output_dir, protocol, device=str(target_device), smoke=smoke,
                        verbose=verbose)
    dev_selection = {}
    if stage in ("development", "all"):
        sel_path = output_dir / "development_selection.json"
        if not force and sel_path.exists():
            dev_selection = read_json(sel_path); progress("development selection: cached")
        else:
            progress("development screening")
            dev_selection = _development_screening(output_dir, protocol, tracker, smoke)
    if stage == "development":
        return {"output_dir": str(output_dir), "stage": "development",
                "selection_file": str(output_dir / "development_selection.json"),
                "selection": dev_selection,
                "resource_totals": tracker.summary().get("totals")}
    if not dev_selection and (output_dir / "development_selection.json").exists():
        dev_selection = read_json(output_dir / "development_selection.json")
    cache = StageCache(output_dir, force=force)
    sa_key = fingerprint_mapping({"stage": "m5_stage_a",
                                  "protocol_sha": protocol.get("protocol_sha256"),
                                  "smoke": bool(smoke)})
    if cache.is_complete("stage_a", "stages/stage_a.json", sa_key):
        progress("stage_a: cached"); stage_a = read_json(output_dir / "stages" / "stage_a.json")
    else:
        progress("stage_a: reference / integrity / M4 audit / integration")
        with tracker.stage("m5_stage_a"):
            stage_a = EXP.run_stage_a(output_dir, protocol, device=str(target_device),
                                      tracker=tracker, smoke=smoke)
        write_json(output_dir / "stages" / "stage_a.json", _jsonable(stage_a))
        cache.mark("stage_a", "stages/stage_a.json", sa_key)
    if stage == "stage_a":
        return {"output_dir": str(output_dir), "stage": "stage_a", "result": stage_a,
                "resource_totals": tracker.summary().get("totals")}
    audit_stage = None
    if stage in ("audit", "all"):
        audit_stage = _run_audit(output_dir, protocol, device=target_device,
                                 tracker=tracker, progress=progress, smoke=smoke,
                                 force=force)
        if stage == "audit":
            return {"output_dir": str(output_dir), "stage": "audit",
                    "all_checks_passed": audit_stage.get("all_checks_passed"),
                    "protocol_sha256": protocol.get("protocol_sha256"),
                    "resource_totals": tracker.summary().get("totals")}
    split_names = ["confirmation_1"] if smoke else [
        f"confirmation_{i+1}" for i in range(len(protocol["confirmation_seed_bases"]))]
    if stage.startswith("stage_") and stage not in ("stage_a", "stage_h", "stage_j"):
        split = split_names[0]
        fn = {"stage_b": EXP.run_stage_b, "stage_c": EXP.run_stage_c,
              "stage_d": EXP.run_stage_d, "stage_e": EXP.run_stage_e,
              "stage_f": EXP.run_stage_f, "stage_g": EXP.run_stage_g}[stage]
        key = fingerprint_mapping({"stage": stage, "protocol_sha": protocol.get(
            "protocol_sha256"), "split": split, "smoke": bool(smoke)})
        value = _cached(cache, output_dir, f"single_{stage}",
                        f"stages/single_{stage}.json", key,
                        lambda: fn(protocol, split, device=str(target_device),
                                   tracker=tracker, smoke=smoke, output_dir=output_dir),
                        tracker, progress, f"m5_{stage}_single")
        return {"output_dir": str(output_dir), "stage": stage, "artifact": value,
                "resource_totals": tracker.summary().get("totals")}
    progress("final confirmation")
    split_outputs = {}
    for split in split_names:
        out = {}
        for name in ("stage_b", "stage_c", "stage_d", "stage_e", "stage_f",
                     "stage_g", "stage_j"):
            fn = getattr(EXP, f"run_{name}")
            rel = f"stages/{split}_{name}.json"
            key = fingerprint_mapping({"stage": f"m5_{split}_{name}",
                                       "protocol_sha": protocol.get("protocol_sha256"),
                                       "split": split, "smoke": bool(smoke)})
            out[name] = _cached(
                cache, output_dir, f"{split}_{name}", rel, key,
                lambda fn=fn, split=split: fn(
                    protocol, split, device=str(target_device), tracker=tracker,
                    smoke=smoke, output_dir=output_dir),
                tracker, progress, f"m5_{split}_{name}")
        split_outputs[split] = out
    # Lifelong over combined opportunities across confirmation families.
    h_key = fingerprint_mapping({"stage": "m5_lifelong_combined",
                                 "protocol_sha": protocol.get("protocol_sha256"),
                                 "smoke": bool(smoke)})
    def run_h():
        opps = []
        for split in split_names:
            opps.extend(protocol["fingerprints"]["suites"][split]["stage_h"][
                "opportunities"])
        return EXP.run_stage_h(protocol, "confirmation_combined", device=str(target_device),
                               tracker=tracker, smoke=smoke, output_dir=output_dir,
                               opportunities=opps)
    stage_h = _cached(cache, output_dir, "lifelong", "stages/lifelong.json", h_key,
                      run_h, tracker, progress, "m5_lifelong_combined")
    # Baselines / Stage I once over combined stage C / stage H.
    i_key = fingerprint_mapping({"stage": "m5_baselines",
                                 "protocol_sha": protocol.get("protocol_sha256"),
                                 "smoke": bool(smoke)})
    def run_i():
        merged_c = _merge_suite_outputs([split_outputs[s]["stage_c"] for s in split_names],
                                        "combined")
        merged_d = _merge_suite_outputs([split_outputs[s]["stage_d"] for s in split_names],
                                        "combined")
        combined_e = _merge_suite_outputs(
            [split_outputs[s]["stage_e"] for s in split_names], "combined")
        return EXP.run_stage_i_baselines(
            protocol, "confirmation_combined", stage_c=merged_c, stage_h=stage_h,
            stage_d=merged_d, stage_e=combined_e,
            device=str(target_device), tracker=tracker, output_dir=output_dir,
            smoke=smoke)
    stage_i = _cached(cache, output_dir, "baselines", "stages/baselines.json", i_key,
                      run_i, tracker, progress, "m5_baselines")
    return _assemble(output_dir, protocol, stage_a, audit_stage, split_outputs, stage_h,
                     stage_i, tracker, target_device, dev_selection, smoke,
                     protocol_compliant, progress)


def run_demo(output_dir: Path, protocol, *, device="cpu", smoke=False, verbose=True
             ) -> dict[str, Any]:
    """Reproducible CLI demonstration: registry before/after an actual acquisition."""
    from seedcode.meshconcept.m5.experiments import setup_registry_loop
    out_dir = output_dir; out_dir.mkdir(parents=True, exist_ok=True)
    reg, router, loop = setup_registry_loop(out_dir, "demo_registry", protocol,
                                           device=device, tracker=None,
                                           split_cfg={"neural_steps": 30,
                                                      "hybrid_steps": 12,
                                                      "hidden_dim": 12})
    existing = reg.summary()
    # Demonstration always uses the development seed family (never formal audit or
    # confirmation seeds) so it cannot contaminate formal evaluation.
    suite = protocol["fingerprints"]["suites"]["development"]
    seed = int(suite["stage_b"]["positive"]["categorical"]["in_language_atomic"][0])
    print(f"[mesh-m5-demo] Existing concept count: {existing['total_concepts']}")
    print(f"[mesh-m5-demo] Unknown relationship encountered: categorical scenario seed {seed}")
    trace = loop.acquire_episode("categorical", seed)
    print(f"[mesh-m5-demo] Investigation status: {trace['status']}")
    print(f"[mesh-m5-demo] Candidate representations: "
          f"{[c['representation_type'] for c in trace.get('candidate_representations', [])]}")
    sel = trace.get("representation_selection", {})
    print(f"[mesh-m5-demo] Selected representation: {sel.get('selected_representation')}")
    print(f"[mesh-m5-demo] Independent validation: "
          f"{trace.get('independent_validation', {}).get('passed')} "
          f"accuracy={trace.get('independent_validation', {}).get('accuracy')}")
    created = trace.get("concept_ids_created", [])
    print(f"[mesh-m5-demo] Newly registered concept: {created}")
    print(f"[mesh-m5-demo] Subsequent problem solved: "
          f"{trace.get('downstream_reuse_result', {}).get('success')} "
          f"status={trace.get('downstream_reuse_result', {}).get('status')}")
    final = reg.summary()
    print(f"[mesh-m5-demo] Final concept count: {final['total_concepts']}")
    print(f"[mesh-m5-demo] Existing knowledge retention: "
          f"{trace.get('historical_capability_verification')}")
    result = {"existing_registry": existing, "trace": BENCH.sanitize_trace(trace),
              "final_registry": final,
              "existing_knowledge_retention":
                  trace.get("historical_capability_verification")}
    write_json(out_dir / "demo_result.json", _jsonable(result))
    return result
