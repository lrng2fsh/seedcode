"""M2.3 orchestration: development screening, protocol freeze use, audit and confirmation."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.core.runtime import get_device
from seedcode.meshconcept.experiments.benchmark import collect_environment
from seedcode.meshconcept.m21.common import (
    ResourceBudget, ResourceTracker, StageCache, fingerprint_mapping, read_json, write_json,
)
from seedcode.meshconcept.m21.plots import bar_chart, line_chart
from seedcode.meshconcept.m23 import confirmation as C23
from seedcode.meshconcept.m23 import development as D23dev
from seedcode.meshconcept.m23 import protocol as P23
from seedcode.meshconcept.m23 import report as R23
from seedcode.meshconcept.m23 import scaling as S23
from seedcode.meshconcept.m23 import world as W23

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M23_PROTOCOL = ROOT / "configs" / "meshconcept" / "m23_protocol_v1.json"


def _printer(verbose: bool = True):
    if not verbose:
        return lambda message: None

    def printer(message: str) -> None:
        print(f"[mesh-m23] {message}", flush=True)
    return printer


def _smoke_protocol() -> dict[str, Any]:
    concept = {"hidden_dim": 4, "num_hidden_layers": 2, "activation": "relu",
               "learning_rate": 0.02, "batch_size": 32, "steps": 2, "eval_every": 2,
               "stop_on_mastery": False, "mastery_threshold": 0.99,
               "min_steps_before_mastery": 1}
    transfer = {"new_steps": 2, "batch_size": 32, "learning_rate": 0.02,
                "distill_weight": 0.5, "distill_temperature": 1.0, "eval_every": 2,
                "min_steps_before_mastery": 1, "dense_batch_size": 16,
                "dense_learning_rate": 0.02, "dense_eval_every": 2}
    arms = json.loads(json.dumps(P23.DEFAULT_SELECTED_ARMS))
    for key in ("A", "D", "F"):
        arms[key]["model_config"]["hidden_dim"] = 4
    arms["E"]["model_config"]["hidden_dim"] = 4
    arms["H"]["model_config"]["hidden_dim"] = 4
    arms["H"]["coverage"] = "stratified"
    arms["H"]["representation"] = "local_role"
    arms["H"]["composition_training"] = "rollout"
    arms["G"]["encoder_config"].update({"trunk_hidden": 4, "trunk_layers": 1,
                                        "head_hidden": 2})
    arms["G"]["head_config"]["hidden_dim"] = 4
    evaluation = {"diagnostic_model_seeds": [42], "audit_model_seeds": [42],
                  "scaling_dataset_seeds": [W23.M23_CONFIRMATION_DATASET_SEEDS[0]],
                  "scaling_model_seeds": [42], "scaling_concept_counts": [10, 25],
                  "composition_depths": [1, 5, 10, 15, 20], "develop_model_seeds": [42]}
    thresholds = {
        "gate_a_diagnosis": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_a_diagnosis"])),
            "mesh_individual_id_min": 0.0, "mesh_seq10_absolute_tolerance": 1.0,
            "mesh_ood_reproduction_max": 1.0, "modular_ood_reproduction_min": 0.0},
        "gate_b_generalization": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_b_generalization"])),
            "ood_initial_state_accuracy_min": 0.0, "heldout_composition_accuracy_min": 0.0,
            "seq5_accuracy_min": 0.0, "seq10_accuracy_min": 0.0,
            "seq15_accuracy_min": 0.0, "max_accuracy_regression_vs_strongest_modular": 1.0},
        "gate_c_continual": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_c_continual"])),
            "new_concept_accuracy_min": 0.0, "max_old_accuracy_degradation": 1.0,
            "mixed_old_new_sequence_accuracy_min": 0.0,
            "cumulative_flops_vs_best_replay_max_ratio": 1e9},
        "gate_d_transfer": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_d_transfer"])),
            "min_examples_or_flops_reduction": -1e9, "min_paired_seed_fraction": 0.0},
        "gate_e_efficiency": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_e_efficiency"])),
            "flops_reduction_vs_strongest_modular_min": 0.0,
            "min_wall_clock_efficiency_ratio": 0.0,
            "min_paired_seed_fraction": 0.0, "max_accuracy_regression": 1.0},
        "gate_f_preservation": {
            **json.loads(json.dumps(P23.DEFAULT_M23_THRESHOLDS["gate_f_preservation"])),
            "required_concept_counts": [10, 25], "min_concepts": 10,
            "active_parameter_ratio_max": 1e9, "measured_latency_ratio_max": 1e9,
            "min_individual_accuracy_at_100": 0.0,
            "min_composition_accuracy_at_100": 0.0},
    }
    prot = P23.create_m23_protocol(
        base_config=concept, transfer_config=transfer, evaluation_config=evaluation,
        selected_arms=arms, primary_candidate_arm="H", seeds=(42,),
        dev_dataset_seed=W23.M23_DEV_DATASET_SEED,
        audit_dataset_seed=W23.M23_AUDIT_DATASET_SEED,
        confirmation_dataset_seeds=(W23.M23_CONFIRMATION_DATASET_SEEDS[0],
                                    W23.M23_CONFIRMATION_DATASET_SEEDS[1]),
        thresholds=thresholds, resource_budget={"max_hours": 0.1})
    return prot.to_dict()


def _run_m23_confirmation(
    output_dir: Path, *, protocol: Mapping[str, Any], device: torch.device,
    tracker: ResourceTracker, progress, smoke: bool = False, force: bool = False,
) -> dict[str, Any]:
    cache = StageCache(output_dir, force=force)
    ds_seeds = ([int(protocol["confirmation_dataset_seeds"][0])] if smoke
                else [int(s) for s in protocol["confirmation_dataset_seeds"]])
    model_seeds = ([int(protocol["seeds"][0])] if smoke else
                   [int(s) for s in protocol["seeds"]])
    runs: list[dict[str, Any]] = []
    runs_dir = output_dir / "stages" / "confirmation_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for dataset_seed in ds_seeds:
        for model_seed in model_seeds:
            rel = f"stages/confirmation_runs/run_ds{dataset_seed}_seed{model_seed}.json"
            key = fingerprint_mapping({
                "stage": "m23_final_run", "protocol_sha": protocol.get("protocol_sha256"),
                "dataset_seed": dataset_seed, "model_seed": model_seed, "smoke": bool(smoke)})
            cache_stage = f"confirmation_run_ds{dataset_seed}_seed{model_seed}"
            if cache.is_complete(cache_stage, rel, key):
                progress(f"confirmation run ds={dataset_seed} seed={model_seed}: cached")
                runs.append(read_json(output_dir / rel))
                continue
            progress(f"confirmation run ds={dataset_seed} seed={model_seed}: running...")
            with tracker.stage(f"m23_final_run_ds{dataset_seed}_seed{model_seed}"):
                run = C23.run_architecture_run(
                    protocol, dataset_seed, model_seed, device=device, tracker=tracker,
                    run_extra_stages=True, progress=progress)
            write_json(output_dir / rel, run)
            cache.mark(cache_stage, rel, key)
            runs.append(run)
    # Scaling revalidation once for final confirmation.
    scale_rel = "stages/scaling.json"
    scale_key = fingerprint_mapping({
        "stage": "m23_scaling", "protocol_sha": protocol.get("protocol_sha256"),
        "smoke": bool(smoke)})
    if cache.is_complete("scaling", scale_rel, scale_key):
        progress("scaling: cached")
        scaling = read_json(output_dir / scale_rel)
    else:
        progress("scaling: running...")
        with tracker.stage("m23_scaling"):
            scaling = S23.run_scaling_m23(
                output_dir, protocol=protocol, device=device, tracker=tracker,
                smoke=smoke)
        write_json(output_dir / scale_rel, scaling)
        cache.mark("scaling", scale_rel, scale_key)
    result = {"stage": "final_confirmation", "mode": "smoke" if smoke else "final",
              "protocol_sha256": protocol.get("protocol_sha256"),
              "runs": runs, "scaling": scaling}
    return result


def _run_m23_audit(
    output_dir: Path, *, protocol: Mapping[str, Any], device: torch.device,
    tracker: ResourceTracker, progress, smoke: bool = False, force: bool = False,
) -> dict[str, Any]:
    cache = StageCache(output_dir, force=force)
    rel = "stages/audit.json"
    key = fingerprint_mapping({"stage": "m23_audit",
                               "protocol_sha": protocol.get("protocol_sha256"),
                               "smoke": bool(smoke)})
    if cache.is_complete("audit", rel, key):
        progress("audit: cached")
        return read_json(output_dir / rel)
    progress("audit: running...")
    dataset_seed = int(protocol["audit_dataset_seed"])
    model_seeds = [int(s) for s in protocol.get("evaluation_config", {}).get(
        "audit_model_seeds", protocol["seeds"][:2])]
    if smoke:
        model_seeds = [model_seeds[0]]
    runs = []
    for model_seed in model_seeds:
        with tracker.stage(f"m23_audit_ds{dataset_seed}_seed{model_seed}"):
            run = C23.run_architecture_run(
                protocol, dataset_seed, model_seed, device=device, tracker=tracker,
                run_extra_stages=False, progress=progress)
        runs.append(run)
    result = {"stage": "audit", "mode": "audit", "protocol_sha256":
              protocol.get("protocol_sha256"), "dataset_seed": dataset_seed,
              "runs": runs, "note": "Separate audit dataset seed; integrity check only, not "
              "used for gate scoring or protocol changes."}
    write_json(output_dir / rel, result)
    cache.mark("audit", rel, key)
    return result


def _build_plots(output_dir: Path, protocol: Mapping[str, Any], stage: Mapping[str, Any],
                 gate_results: Mapping[str, Any]) -> list[str]:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    files = []
    runs = stage.get("runs", [])
    arms_present = list(_get_runs_arms(runs).keys())
    if arms_present:
        labels = [a for a in arms_present if a != "symbolic"]
        heldout = []
        ood = []
        for arm in labels:
            heldout.append(_mean_of_col([_get(r, "arms", arm, "evaluation",
                                              "heldout_composition_mean") for r in runs]))
            ood.append(_mean_of_col([_get(r, "arms", arm, "evaluation",
                                           "ood_initial_state_accuracy") for r in runs]))
        bar_chart(plots_dir / "generalization_accuracy.svg",
                  "M2.3 held-out composition and OOD initial-state accuracy", "accuracy",
                  labels, [("held-out mean", heldout), ("OOD initial states", ood)])
        files.append("generalization_accuracy.svg")
        flops = [_mean_of_col([_get(r, "arms", arm, "cost",
                                     "estimated_training_flops") for r in runs])
                 for arm in labels]
        bar_chart(plots_dir / "efficiency_flops.svg", "M2.3 estimated training FLOPs "
                  "(all costs)", "FLOPs", labels, [("estimated FLOPs", flops)])
        files.append("efficiency_flops.svg")
    agg_f = _get(stage, "scaling", "aggregate", default={}) or {}
    if agg_f:
        counts = sorted(agg_f, key=lambda x: int(x))
        line_chart(plots_dir / "scaling_latency.svg",
                   "M2.3 scaling: fixed 5-step latency", "concept count",
                   "latency ms/sequence",
                   [("latency", [int(c) for c in counts],
                     [_get(agg_f, c, "fixed_seq5_latency_ms_per_sequence", "mean")
                      for c in counts])])
        files.append("scaling_latency.svg")
    return files


def _mean_of_col(values: Sequence[Any]) -> float | None:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return float(np.mean(clean)) if clean else None


def _get(mapping: Any, *keys: Any, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if isinstance(current, Mapping):
            if key not in current:
                return default
            current = current[key]
        elif isinstance(current, (list, tuple)) and isinstance(key, int):
            if key < 0 or key >= len(current):
                return default
            current = current[key]
        else:
            return default
    return current


def _get_runs_arms(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return dict(_get(runs, 0, "arms", default={}) or {}) if runs else {}


def assemble_m23_artifacts(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    stage: Mapping[str, Any], tracker: ResourceTracker, device: torch.device,
    development_selection: Mapping[str, Any] | None = None,
    root_cause_dev: Mapping[str, Any] | None = None,
    smoke: bool = False, protocol_compliant: bool = True,
    audit_stage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    resources = tracker.summary()
    write_json(output_dir / "stages" / "resource_state.json", resources)
    write_json(output_dir / "resource_usage.json", resources)
    environment = collect_environment(device)
    environment["resources"] = resources
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    write_json(output_dir / "environment.json", environment)
    write_json(output_dir / "protocol.json", dict(protocol))
    stage = dict(stage)
    stage["smoke"] = bool(smoke)
    stage["development_selection"] = dict(development_selection or {})
    if root_cause_dev:
        stage["root_cause_dev"] = dict(root_cause_dev)
    gate_results = R23.evaluate_m23_gates(protocol, stage)
    if smoke:
        gate_results["computed_decision"] = gate_results.get("decision")
        gate_results["decision"] = "SMOKE_ONLY"
        gate_results["recommendation"] = "SMOKE_ONLY"
        gate_results["reasons"] = [
            "CPU smoke mode with minimal compute exercises paths only and is not a research "
            "result.", *gate_results.get("reasons", [])]
    gate_results["formal_protocol_run"] = bool(protocol_compliant and not smoke)
    gate_results["protocol_id"] = protocol.get("protocol_id")
    gate_results["protocol_sha256"] = protocol.get("protocol_sha256")
    gate_results["seeds"] = protocol.get("seeds")
    gate_results["confirmation_dataset_seeds"] = protocol.get("confirmation_dataset_seeds")
    statistical = R23.build_statistical_analysis(stage, gate_results)
    failed = R23.build_failed_experiments(stage, gate_results)
    stage["resource_usage"] = resources
    stage["failed_experiments"] = failed
    # Root-cause combined report (dev detailed + final aggregated indicators).
    root_cause = dict(root_cause_dev or {})
    root_cause["final_confirmation_indicators"] = gate_results["gates"][
        "gate_a_diagnosis"].get("root_cause_indicators", {})
    write_json(output_dir / "stage_a_root_cause_report.json", root_cause)
    plots = _build_plots(output_dir, protocol, stage, gate_results)
    # Derived task artifacts.
    arm_comparison = {}
    for arm in _get_runs_arms(stage.get("runs", [])).keys():
        arm_comparison[arm] = {
            "metrics": {metric: R23._collect_arm_metric(stage["runs"], arm, [metric])
                        for metric in ("heldout_composition_mean",
                                       "ood_initial_state_accuracy", "seq1_accuracy",
                                       "seq5_accuracy", "seq10_accuracy", "seq15_accuracy",
                                       "seq20_accuracy", "individual_ood_accuracy",
                                       "individual_extrapolation_accuracy",
                                       "individual_role_substitution_accuracy")},
            "cost": {metric: R23._collect_cost_metric(stage["runs"], arm, metric)
                     for metric in ("estimated_training_flops",
                                    "model_estimated_training_flops", "rollout_flops_proxy",
                                    "train_seconds", "prep_seconds", "total_seconds",
                                    "param_count_total", "active_params_per_call")},
        }
    depth_results = {
        "definition": "Sequence final-state accuracy at depths 1,5,10,15,20; seq20 is an "
                      "exploratory endpoint.",
        "arms": {arm: {key: R23._collect_arm_metric(stage["runs"], arm, [key])
                       for key in ("seq1_accuracy", "seq5_accuracy", "seq10_accuracy",
                                   "seq15_accuracy", "seq20_accuracy")}
                 for arm in arm_comparison}}
    ood_results = {
        "definition": "Initial-state and individual OOD accuracy; boundary/structural/"
                      "extrapolation/role-substitution regimes reported separately.",
        "arms": {arm: {key: R23._collect_arm_metric(stage["runs"], arm, [key])
                       for key in ("ood_initial_state_accuracy", "individual_ood_accuracy",
                                   "boundary_initial_state_accuracy",
                                   "structural_initial_state_accuracy",
                                   "extrapolation_initial_state_accuracy",
                                   "individual_role_substitution_accuracy",
                                   "individual_extrapolation_accuracy")}
                 for arm in arm_comparison}}
    retention_results = {
        "runs": [run.get("retention") for run in stage.get("runs", [])
                 if run.get("retention")],
        "gate": gate_results["gates"]["gate_c_continual"]}
    transfer_results = {
        "runs": [run.get("transfer") for run in stage.get("runs", [])
                 if run.get("transfer")],
        "gate": gate_results["gates"]["gate_d_transfer"]}
    efficiency_results = {
        "gate": gate_results["gates"]["gate_e_efficiency"],
        "costs_by_arm": arm_comparison}
    baseline_comparison = {
        "schema_version": "meshconcept-m23-baseline-comparison-v1",
        "protocol_sha256": protocol.get("protocol_sha256"),
        "gate_status": gate_results["gate_status"],
        "primary_candidate_arm": gate_results["primary_candidate_arm"],
        "strongest_conventional_modular_arm":
            gate_results["strongest_conventional_modular_arm"],
        "baseline_arms": gate_results["baseline_arms"],
        "arms": arm_comparison,
        "note": "Symbolic execution is a correctness reference only and is never counted as "
                "a learned baseline.",
    }
    dataset_manifest = {
        "schema_version": "meshconcept-m23-dataset-manifest-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "protocol_fingerprints": protocol.get("fingerprints"),
        "development_dataset_seed": protocol.get("dev_dataset_seed"),
        "audit_dataset_seed": protocol.get("audit_dataset_seed"),
        "confirmation_dataset_seeds": protocol.get("confirmation_dataset_seeds"),
        "evaluation_independence": "Development seed is used only for screening; audit seed "
                                   "is a separate integrity split (not gate-scored); two final "
                                   "confirmation datasets are independently generated. Within "
                                   "every dataset seed, validation/test/OOD/boundary/structural/"
                                   "extrapolation/unseen pools are pairwise disjoint; training-"
                                   "only rollout pools exclude all evaluation rows.",
        "stage_dataset_pairs": {
            "final_confirmation": [[run["dataset_seed"], run["model_seed"]]
                                   for run in stage.get("runs", [])],
            "audit": [[run["dataset_seed"], run["model_seed"]]
                      for run in (audit_stage or {}).get("runs", [])],
        },
        "plots": plots,
    }
    artifacts = {
        "dataset_manifest.json": dataset_manifest,
        "confirmation_results.json": gate_results,
        "architecture_comparison.json": {"arms": arm_comparison,
                                          "runs": stage.get("runs", [])},
        "diagnostic_results.json": {
            "runs": [run.get("diagnostics") for run in stage.get("runs", [])],
            "root_cause_report": root_cause},
        "intervention_ablations.json": {
            "development_variants": (development_selection or {}).get(
                "development_variants", {}),
            "dense_dev_comparisons": (development_selection or {}).get(
                "dense_dev_comparisons", {}),
            "selection_rules": (development_selection or {}).get("selection_rules", {})},
        "representation_comparisons.json": {
            "development_variants": {
                name: payload for name, payload in (development_selection or {}).get(
                    "development_variants", {}).items() if name.startswith("B2_")},
            "role_aware_baseline": (development_selection or {}).get(
                "conventional_modular_role_aware_summary")},
        "composition_depth_results.json": depth_results,
        "ood_results.json": ood_results,
        "retention_results.json": retention_results,
        "transfer_results.json": transfer_results,
        "scaling_results.json": stage.get("scaling", {}),
        "efficiency_results.json": efficiency_results,
        "baseline_comparison.json": baseline_comparison,
        "statistical_analysis.json": statistical,
        "failed_experiments.json": failed,
        "learning_curves.json": {
            "mesh_concept_histories": {
                f"ds{run['dataset_seed']}_seed{run['model_seed']}": {
                    arm: {str(k): v.get("history", []) for k, v in
                          run["arms"][arm].get("training_result", {}).items()
                          if isinstance(v, Mapping)} if isinstance(
                              run["arms"][arm].get("training_result"), Mapping) else {}
                    for arm in ("A", "D", "E", "F", "H") if arm in run.get("arms", {})}
                for run in stage.get("runs", [])},
            "transfer_histories": {
                f"ds{run['dataset_seed']}_seed{run['model_seed']}": {
                    variant: {concept: entry.get("history", [])
                              for concept, entry in stats.get("per_concept", {}).items()}
                    for variant, stats in _get(run, "transfer", "variants",
                                               default={}).items()}
                for run in stage.get("runs", []) if run.get("transfer")},
        },
        "audit_results.json": audit_stage or {},
    }
    for name, payload in artifacts.items():
        write_json(output_dir / name, payload)
    R23.write_m23_results_csv(output_dir / "results.csv", stage)
    report = R23.render_m23_report(
        protocol, stage, gate_results, environment, dataset_manifest, root_cause)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir), "decision": gate_results["decision"],
        "formal_protocol_run": gate_results["formal_protocol_run"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "reasons": gate_results.get("reasons", []),
        "gate_status": gate_results.get("gate_status"),
        "report": str(output_dir / "report.md"),
        "artifacts": sorted(set([*artifacts.keys(), "protocol.json", "environment.json",
                                 "dataset_manifest.json", "development_selection.json",
                                 "stage_a_root_cause_report.json", "resource_usage.json",
                                 "results.csv", "report.md"])),
        "resource_totals": resources.get("totals"),
    }


def run_research_m23(
    output_dir: str | Path = "outputs/meshconcept/m23", *, device: str = "cpu",
    max_hours: float = 8.0, protocol_path: str | Path = DEFAULT_M23_PROTOCOL,
    stage: str = "all", smoke: bool = False, force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if max_hours > 8.0:
        raise ValueError("M2.3 max-hours may not exceed 8 without approval")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = _printer(verbose)
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    state_path = output_dir / "stages" / "resource_state.json"
    if force and state_path.exists():
        state_path.unlink()
    protocol: dict[str, Any] | None = None
    protocol_compliant = False
    if smoke:
        protocol = _smoke_protocol()
        protocol_compliant = False
    else:
        protocol_path = Path(protocol_path)
        if protocol_path.exists():
            loaded = P23.load_m23_protocol(protocol_path)
            P23.verify_m23_fingerprints(loaded)
            protocol = loaded.to_dict()
            protocol_compliant = True
            progress(f"loaded frozen protocol {loaded.protocol_sha256}")
        elif stage in ("audit", "confirmation", "all"):
            raise FileNotFoundError(
                f"frozen M2.3 protocol not found: {protocol_path}. Run development screening "
                "and commit the frozen protocol before audit/confirmation.")
    if protocol is not None:
        budget_hours = min(float(max_hours),
                           float(protocol["resource_budget"]["max_hours"]))
    else:
        # Overall program cap is 8 GPU-hours and M2.2 recorded 1.748 GPU-hours.
        budget_hours = min(float(max_hours), 6.25)
    tracker = ResourceTracker(
        ResourceBudget(max_hours=budget_hours, max_parameters_per_model=100000),
        target_device, state_path=state_path)
    development_selection = None
    root_cause_dev = None
    if stage in ("development", "all"):
        if smoke:
            if not force and (output_dir / "development_selection.json").exists():
                development_selection = read_json(output_dir / "development_selection.json")
                progress("development selection: cached")
            else:
                progress("development screening (smoke)...")
                with tracker.stage("m23_development_screening"):
                    development_selection = D23dev.run_development_screening(
                        output_dir, protocol=protocol, device=target_device,
                        tracker=tracker, seed=int(protocol["seeds"][0]), smoke=True)
        elif stage == "development" or not (output_dir / "development_selection.json").exists() \
                or force:
            dev_protocol = protocol if protocol is not None else P23.create_m23_protocol(
                resource_budget={"max_hours": budget_hours}).to_dict()
            progress("development screening (dev dataset only)...")
            dev_seed = int(dev_protocol.get("evaluation_config", {}).get(
                "develop_model_seeds", [42])[0])
            with tracker.stage("m23_development_screening"):
                development_selection = D23dev.run_development_screening(
                    output_dir, protocol=dev_protocol, device=target_device,
                    tracker=tracker, seed=dev_seed, smoke=False)
        else:
            development_selection = read_json(output_dir / "development_selection.json")
            progress("development selection: cached")
        if protocol is not None and not smoke:
            mismatches = []
            if fingerprint_mapping(development_selection.get("selected_arms", {})) != \
                    fingerprint_mapping(protocol.get("selected_arms", {})):
                mismatches.append("selected_arms")
            if fingerprint_mapping(development_selection.get(
                    "base_config", protocol.get("base_config"))) != fingerprint_mapping(
                    protocol.get("base_config")):
                mismatches.append("base_config")
            if fingerprint_mapping(development_selection.get(
                    "transfer_config", protocol.get("transfer_config"))) != fingerprint_mapping(
                    protocol.get("transfer_config")):
                mismatches.append("transfer_config")
            if mismatches:
                raise RuntimeError(
                    "cached development selection differs from the frozen protocol in "
                    + ", ".join(mismatches) + "; rerun development or freeze a new protocol.")
    if smoke:
        development_selection = read_json(output_dir / "development_selection.json") \
            if (output_dir / "development_selection.json").exists() else development_selection
    root_cause_dev_path = output_dir / "stage_a_root_cause_dev.json"
    if root_cause_dev_path.exists():
        root_cause_dev = read_json(root_cause_dev_path)
    if stage == "development":
        return {
            "output_dir": str(output_dir), "stage": "development",
            "selection_file": str(output_dir / "development_selection.json"),
            "selection": development_selection,
            "resource_totals": tracker.summary().get("totals"),
        }
    if protocol is None:
        raise FileNotFoundError("frozen protocol required for audit/confirmation")
    if development_selection is None and (output_dir / "development_selection.json").exists():
        development_selection = read_json(output_dir / "development_selection.json")
    audit_stage = None
    if stage in ("audit", "all"):
        audit_stage = _run_m23_audit(
            output_dir, protocol=protocol, device=target_device, tracker=tracker,
            progress=progress, smoke=smoke, force=force)
    if stage == "audit":
        return {"output_dir": str(output_dir), "stage": "audit",
                "protocol_sha256": protocol.get("protocol_sha256"),
                "runs": len(audit_stage.get("runs", [])),
                "resource_totals": tracker.summary().get("totals")}
    if audit_stage is None and (output_dir / "stages" / "audit.json").exists():
        audit_stage = read_json(output_dir / "stages" / "audit.json")
    confirmation_stage = _run_m23_confirmation(
        output_dir, protocol=protocol, device=target_device, tracker=tracker,
        progress=progress, smoke=smoke, force=force)
    write_json(output_dir / "stages" / "final_confirmation.json", confirmation_stage)
    return assemble_m23_artifacts(
        output_dir, protocol=protocol, stage=confirmation_stage, tracker=tracker,
        device=target_device, development_selection=development_selection,
        root_cause_dev=root_cause_dev, smoke=smoke,
        protocol_compliant=protocol_compliant, audit_stage=audit_stage)
