"""M3 orchestration: development screening, audit, confirmation, artifact assembly."""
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
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import audit as AUDIT
from seedcode.meshconcept.m3 import development as DEV
from seedcode.meshconcept.m3 import experiments as EXP
from seedcode.meshconcept.m3 import protocol as P3
from seedcode.meshconcept.m3 import report as R3
from seedcode.meshconcept.m3 import router_experiments as RE
from seedcode.meshconcept.m3 import scaling_incremental as SI

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M3_PROTOCOL = ROOT / "configs" / "meshconcept" / "m3_protocol_v1.json"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def _printer(verbose: bool = True):
    if not verbose:
        return lambda message: None
    return lambda message: print(f"[mesh-m3] {message}", flush=True)


def _smoke_protocol() -> dict[str, Any]:
    library = {
        "representation": "local_role", "hidden_dim": 4, "num_hidden_layers": 2,
        "activation": "relu", "learning_rate": 0.05, "batch_size": 32, "steps": 1,
        "eval_every": 1, "stop_on_mastery": False, "mastery_threshold": 0.99,
        "min_steps_before_mastery": 1, "coverage": "boundary_mixture",
        "composition_training": "rollout", "rollout_length": 5,
        "rollout_max_states": 100, "library_training_seed": 2029,
        "incremental_concept_counts": [10, 25], "max_library_concepts": 25,
    }
    router = {
        "primary_router": "hierarchical_compatibility_retrieval",
        "compatibility": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                          "hidden": 4},
        "embedding": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                      "embedding_dim": 8, "hidden": 8},
        "classifier": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                       "hidden": 8},
        "knn": {"k": 3, "metric": "cosine"},
        "hybrid": {"retrieval_k": 3},
        "hierarchical": {"use_role_retrieval": True, "top_k": 1},
        "training_tasks": {"train_count": 24, "validation_count": 16},
        "evaluation_tasks": {"single_count": 20, "identifiable_min": 5},
        "gap": {"library_size": 10, "detector_threshold": 0.5,
                "support_distance_threshold": 0.30,
                "planner": {"mode": "goal_conditioned_beam", "beam_width": 4,
                            "action_k": 3, "expansion_budget": 50, "retrieval_k": 5}},
        "role": {"library_size": 10, "task_count": 5,
                 "conditions": ["D1_declared_roles", "D2_source_hidden",
                                "D3_fully_hidden"]},
    }
    planner = {
        "primary_mode": "goal_conditioned_beam",
        "primary": {"beam_width": 4, "action_k": 3, "expansion_budget": 50},
        "compare_modes": ["greedy", "goal_conditioned_beam"],
        "depths": [1, 5], "tasks_per_depth": {"1": 6, "5": 6},
        "distractor_pool_size": 4, "primary_noise_diagnostic_prob": 0.05,
    }
    evaluation = {
        "audit_model_seeds": [42], "audit_library_concepts": 25,
        "confirmation_library_concepts": 25, "development_model_seeds": [42],
        "gap_counts": {"known_single": 4, "known_composition": 2, "no_action": 2,
                       "known_unfamiliar_inputs": 2, "withheld_concept": 4,
                       "impossible_goal": 2, "ambiguous_goal": 2,
                       "information_missing": 2, "stochastic_outcome": 2},
        "smoke": True,
    }
    prot = P3.create_m3_protocol(
        library_config=library, router_config=router, planner_config=planner,
        evaluation_config=evaluation, seeds=(42,),
        confirmation_dataset_seeds=P3.DEFAULT_CONFIRMATION_DATASET_SEEDS,
        resource_budget={"max_hours": 0.5})
    return prot.to_dict()


def run_m3_experiment_run(
    dataset_seed: int, model_seed: int, protocol: Mapping[str, Any],
    library: Mapping[str, Any], *, device: str | torch.device = "cpu",
    modes: Sequence[str] | None = None, depths: Sequence[int] | None = None,
    smoke: bool = False, progress=None,
) -> dict[str, Any]:
    log = progress or (lambda msg: None)
    target_device = torch.device(device)
    registry = library["registry"]
    splits = W23.make_m23_state_splits(int(dataset_seed))
    view10 = registry.subset(min(10, len(registry)))
    log("routing architecture comparison")
    router_bundle = RE.train_and_evaluate_routers(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device)
    log("compositional routing")
    composition = RE.evaluate_compositional_routing(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, router_bundle=router_bundle, modes=modes, depths=depths,
        full_registry=registry)
    log("role identification")
    roles = RE.evaluate_role_identification(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, primary_score_fn=router_bundle["primary"]["score_fn"])
    log("knowledge gap detection")
    gap = RE.evaluate_knowledge_gap(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, router_bundle=router_bundle)
    log("sparse computation")
    sparse = SI.evaluate_sparse_routing(
        registry, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, router_bundle=router_bundle)
    log("incremental registration")
    incremental = SI.evaluate_incremental_registration(
        registry, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, router_bundle=router_bundle)
    leakage = AUDIT.run_leakage_audit(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed))
    interface = AUDIT.validate_world_interface(
        view10, splits, protocol, dataset_seed=int(dataset_seed), seed=int(model_seed),
        device=target_device, router_bundle=router_bundle)
    routing = {
        "primary_kind": router_bundle["primary_kind"],
        "architectures": router_bundle["results"],
        "training_evaluation_fingerprints": {
            "train": router_bundle["tasks"]["train"]["fingerprint"],
            "validation": router_bundle["tasks"]["validation"]["fingerprint"],
            "evaluation": router_bundle["tasks"]["evaluation"]["fingerprint"],
        },
    }
    return _jsonable({
        "dataset_seed": int(dataset_seed), "model_seed": int(model_seed),
        "primary_kind": router_bundle["primary_kind"],
        "routing": routing,
        "composition": composition,
        "roles": roles,
        "gap": gap,
        "sparse": sparse,
        "incremental": incremental,
        "leakage_audit": leakage,
        "world_interface_validation": interface,
    })


def _run_suite(
    output_dir: Path, *, protocol: Mapping[str, Any], mode: str,
    dataset_seeds: Sequence[int], model_seeds: Sequence[int],
    library_concepts: int | None, device: torch.device, tracker: ResourceTracker,
    progress, smoke: bool = False, force: bool = False,
) -> dict[str, Any]:
    cache = StageCache(output_dir, force=force)
    reference_results: dict[str, Any] = {}
    library_info: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    runs_dir = output_dir / "stages" / ("audit_runs" if mode == "audit" else "confirmation_runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    for ds_index, ds in enumerate(dataset_seeds):
        count = int(library_concepts or protocol["evaluation_config"].get(
            "confirmation_library_concepts",
            protocol["library_config"]["max_library_concepts"]))
        if mode == "audit":
            count = int(protocol["evaluation_config"].get("audit_library_concepts", count))
        progress(f"library ds={ds} n={count}")
        meta_file = (output_dir / "models" / "m3" /
                     f"library_ds{int(ds)}_n{count}" / "registry_metadata.json")
        if meta_file.exists() and not force:
            library = EXP.build_reference_library(
                output_dir, dataset_seed=int(ds), protocol=protocol, device=device,
                tracker=tracker, concept_count=count, reuse_if_exists=True)
        else:
            with tracker.stage(f"m3_library_ds{ds}"):
                library = EXP.build_reference_library(
                    output_dir, dataset_seed=int(ds), protocol=protocol, device=device,
                    tracker=tracker, concept_count=count, reuse_if_exists=False)
        splits = W23.make_m23_state_splits(int(ds))
        progress(f"Stage A reference ds={ds}")
        ref_rel = f"stages/reference_ds{int(ds)}_n{count}_{mode}.json"
        ref_key = fingerprint_mapping({
            "stage": "m3_stage_a", "protocol_sha": protocol.get("protocol_sha256"),
            "dataset_seed": int(ds), "concept_count": count, "mode": mode,
            "smoke": bool(smoke)})
        ref_cache_name = f"stage_a_ds{ds}_n{count}_{mode}"
        if cache.is_complete(ref_cache_name, ref_rel, ref_key):
            stage_a = read_json(output_dir / ref_rel)
        else:
            with tracker.stage(f"m3_stage_a_ds{ds}"):
                stage_a = EXP.evaluate_reference_stage_a(
                    library, splits, protocol, device=device, tracker=tracker)
            write_json(output_dir / ref_rel, _jsonable(stage_a))
            cache.mark(ref_cache_name, ref_rel, ref_key)
        reference_results[str(int(ds))] = stage_a
        library_info[str(int(ds))] = {
            "concept_count": int(library["concept_count"]),
            "library_root": library["library_root"],
            "reused_cached_library": bool(library.get("reused_cached_library")),
            "training_cost": library.get("training_cost", {}),
            "baseline_hashes_count": len(library["baseline_hashes"]),
        }
        for seed in model_seeds:
            cache_name = f"{mode}_run_ds{ds}_seed{seed}_n{count}"
            rel = f"stages/{runs_dir.name}/run_ds{ds}_seed{seed}.json"
            key = fingerprint_mapping({
                "stage": f"m3_{mode}_run", "protocol_sha": protocol.get("protocol_sha256"),
                "dataset_seed": int(ds), "model_seed": int(seed), "smoke": bool(smoke),
                "library_concepts": count})
            if cache.is_complete(cache_name, rel, key):
                progress(f"{mode} run ds={ds} seed={seed}: cached")
                runs.append(read_json(output_dir / rel))
                continue
            progress(f"{mode} run ds={ds} seed={seed}: running...")
            with tracker.stage(f"m3_{mode}_run_ds{ds}_seed{seed}"):
                run = run_m3_experiment_run(
                    int(ds), int(seed), protocol, library, device=device,
                    smoke=smoke, progress=progress)
            write_json(output_dir / rel, _jsonable(run))
            cache.mark(cache_name, rel, key)
            runs.append(run)
        # Verify frozen concept checkpoints unchanged after all routing experiments.
        integrity = library["registry"].verify_checkpoints_unchanged(
            library["baseline_hashes"])
        reference_results[str(int(ds))]["post_experiment_checkpoint_integrity"] = integrity
    return {"stage": "audit" if mode == "audit" else "final_confirmation",
            "mode": mode, "protocol_sha256": protocol.get("protocol_sha256"),
            "runs": runs, "reference_results": reference_results,
            "library_info": library_info}


def _build_plots(output_dir: Path, stage: Mapping[str, Any], gate_results: Mapping[str, Any]
                 ) -> list[str]:
    plots_dir = output_dir / "plots"; plots_dir.mkdir(parents=True, exist_ok=True)
    files = []
    runs = stage.get("runs", [])
    archs = list(_get_run_architectures(runs).keys())
    if archs:
        labels = [a for a in archs if a not in ("random", "exhaustive_concept_evaluation",
                                                "oracle_reference")]
        success = [_mean_ci_val([_get(r, "routing", "architectures", a, "task_success_rate")
                                 for r in runs]) for a in labels]
        ident = [_mean_ci_val([_get(r, "routing", "architectures", a,
                                    "identifiable_selection_accuracy") for r in runs])
                 for a in labels]
        bar_chart(plots_dir / "routing_accuracy.svg", "M3 learned routing architectures",
                  "accuracy", labels, [("task success", success),
                                       ("identifiable selection", ident)])
        files.append("routing_accuracy.svg")
    primary_mode = gate_results["primary_planner_mode"]
    depths = sorted({int(d) for r in runs for d in _get(
        r, "composition", "depths", default={}).keys()})
    if depths:
        succ = []
        for d in depths:
            succ.append(_mean_ci_val([_get(r, "composition", "depths", str(d), "modes",
                                           primary_mode, "task_success_rate")
                                      for r in runs]))
        line_chart(plots_dir / "composition_depth.svg",
                   "M3 compositional routing success by depth", "depth",
                   "task success", [("primary planner", depths, succ)])
        files.append("composition_depth.svg")
    return files


def _mean_ci_val(values):
    clean = [float(v) for v in values if isinstance(v, (int, float))
             and not isinstance(v, bool)]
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


def _get_run_architectures(runs):
    return dict(_get(runs, 0, "routing", "architectures", default={}) or {}) if runs else {}


def assemble_m3_artifacts(
    output_dir: str | Path, *, protocol: Mapping[str, Any], stage: Mapping[str, Any],
    tracker: ResourceTracker, device: torch.device,
    development_selection: Mapping[str, Any] | None = None,
    audit_stage: Mapping[str, Any] | None = None,
    smoke: bool = False, protocol_compliant: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    resources = tracker.summary()
    write_json(output_dir / "stages" / "resource_state.json", _jsonable(resources))
    write_json(output_dir / "resource_usage.json", _jsonable(resources))
    environment = collect_environment(device)
    environment["resources"] = _jsonable(resources)
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    write_json(output_dir / "environment.json", _jsonable(environment))
    write_json(output_dir / "protocol.json", _jsonable(dict(protocol)))
    stage = _jsonable(dict(stage))
    dev = _jsonable(dict(development_selection or {}))
    stage["smoke"] = bool(smoke)
    stage["development_selection"] = dev
    stage["audit_results"] = _jsonable(audit_stage or {})
    gate_results = R3.evaluate_m3_gates(protocol, stage)
    if smoke:
        gate_results["computed_decision"] = gate_results.get("decision")
        gate_results["decision"] = "SMOKE_ONLY"
        gate_results["recommendation"] = "SMOKE_ONLY"
        gate_results["reasons"] = [
            "CPU smoke mode with minimal compute exercises paths only and is not a "
            "research result.", *gate_results.get("reasons", [])]
    gate_results["formal_protocol_run"] = bool(protocol_compliant and not smoke)
    gate_results["protocol_id"] = protocol.get("protocol_id")
    gate_results["protocol_sha256"] = protocol.get("protocol_sha256")
    gate_results["seeds"] = protocol.get("seeds")
    gate_results["confirmation_dataset_seeds"] = protocol.get("confirmation_dataset_seeds")
    statistics = R3.build_m3_statistics(stage, gate_results)
    failed = R3.build_m3_failed_experiments(stage, gate_results)
    stage["resource_usage"] = resources
    stage["failed_experiments"] = failed
    plots = _build_plots(output_dir, stage, gate_results)
    runs = stage.get("runs", [])
    # Derived artifacts.
    routing_comparisons = {
        "primary_router": gate_results["primary_router"],
        "runs": [r.get("routing") for r in runs],
        "architecture_summary": gate_results["gates"]["gate_b_learned_routing"][
            "architecture_comparison"],
        "gate": gate_results["gates"]["gate_b_learned_routing"],
    }
    composition_routing = {
        "primary_planner_mode": gate_results["primary_planner_mode"],
        "depths": gate_results["gates"]["gate_c_compositional_routing"][
            "sequence_success_rates"],
        "planner_mode_comparison": gate_results["gates"]["gate_c_compositional_routing"][
            "planner_mode_comparison"],
        "distractor_condition": gate_results["gates"]["gate_c_compositional_routing"][
            "distractor_condition"],
        "noisy_prediction_diagnostic": gate_results["gates"][
            "gate_c_compositional_routing"]["noisy_prediction_diagnostic"],
        "gate": gate_results["gates"]["gate_c_compositional_routing"],
        "runs": [r.get("composition") for r in runs],
    }
    role_identification = {
        "gate": gate_results["gates"]["gate_g_role_identification"],
        "runs": [r.get("roles") for r in runs],
    }
    gap_detection = {
        "gate": gate_results["gates"]["gate_f_knowledge_gap"],
        "runs": [r.get("gap") for r in runs],
    }
    sparse_computation = {
        "gate": gate_results["gates"]["gate_d_sparse_computation"],
        "runs": [r.get("sparse") for r in runs],
    }
    incremental_registration = {
        "gate": gate_results["gates"]["gate_e_incremental_registration"],
        "runs": [r.get("incremental") for r in runs],
    }
    world_validation = {
        "runs": [r.get("world_interface_validation") for r in runs],
    }
    leakage_audit = {"runs": [r.get("leakage_audit") for r in runs]}
    stage_a_report = {
        "reference_results": stage.get("reference_results", {}),
        "library_info": stage.get("library_info", {}),
        "gate": gate_results["gates"]["gate_a_reference"],
    }
    learning_curves = {
        "note": "Router training histories/learning curves and incremental full-retrain "
                "histories on confirmation datasets; compute-to-mastery steps/FLOPs are stored "
                "in each training record.",
        "routing_histories": {
            f"ds{r['dataset_seed']}_seed{r['model_seed']}": {
                arch: {"history": res.get("training", {}).get("history", []),
                       "steps_to_mastery_95":
                           res.get("training", {}).get("steps_to_mastery_95"),
                       "estimated_training_flops":
                           res.get("training", {}).get("estimated_training_flops"),
                       "train_seconds": res.get("training", {}).get("train_seconds")}
                for arch, res in r.get("routing", {}).get("architectures", {}).items()}
            for r in runs},
        "incremental_retraining_histories": {
            f"ds{r['dataset_seed']}_seed{r['model_seed']}": {
                n: st.get("mechanisms", {}).get("full_router_retraining", {}).get(
                    "router_history", [])
                for n, st in r.get("incremental", {}).get("stages", {}).items()
                if isinstance(st.get("mechanisms"), Mapping)}
            for r in runs},
    }
    baseline_comparison = {
        "schema_version": "meshconcept-m3-baseline-comparison-v1",
        "protocol_sha256": protocol.get("protocol_sha256"),
        "gate_status": gate_results["gate_status"],
        "primary_router": gate_results["primary_router"],
        "primary_planner_mode": gate_results["primary_planner_mode"],
        "routing_architecture_summary": gate_results["gates"][
            "gate_b_learned_routing"]["architecture_comparison"],
        "composition_summary": gate_results["gates"]["gate_c_compositional_routing"][
            "sequence_success_rates"],
        "role_summary": gate_results["gates"]["gate_g_role_identification"],
        "gap_summary": gate_results["gates"]["gate_f_knowledge_gap"],
        "sparse_summary": gate_results["gates"]["gate_d_sparse_computation"],
        "incremental_summary": gate_results["gates"]["gate_e_incremental_registration"],
        "note": "Oracle routing and exhaustive evaluation are references/controls only; "
                "symbolic verifier is ground truth for benchmarks, not learned reasoning.",
    }
    dataset_manifest = {
        "schema_version": "meshconcept-m3-dataset-manifest-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "protocol_fingerprints": protocol.get("fingerprints"),
        "development_dataset_seed": protocol.get("dev_dataset_seed"),
        "audit_dataset_seed": protocol.get("audit_dataset_seed"),
        "confirmation_dataset_seeds": protocol.get("confirmation_dataset_seeds"),
        "evaluation_independence": "Development seed used only for screening; audit seed is "
                                   "a separate integrity split not used for gate scoring; "
                                   "final datasets are independently generated. Task training "
                                   "uses training-state pools; evaluation tasks use disjoint "
                                   "test/unseen/OOD pools; task seeds are independent of "
                                   "model seeds; feature/leakage audits verify no concept "
                                   "identity channel.",
        "stage_dataset_pairs": {
            "final_confirmation": [[r["dataset_seed"], r["model_seed"]] for r in runs],
            "audit": [[r["dataset_seed"], r["model_seed"]]
                      for r in (audit_stage or {}).get("runs", [])],
        },
        "task_fingerprints": {
            f"ds{r['dataset_seed']}_seed{r['model_seed']}": _get(
                r, "routing", "training_evaluation_fingerprints", default={})
            for r in runs},
        "plots": plots,
    }
    artifacts = {
        "dataset_manifest.json": dataset_manifest,
        "confirmation_results.json": gate_results,
        "stage_a_reference_report.json": stage_a_report,
        "routing_comparisons.json": routing_comparisons,
        "composition_routing.json": composition_routing,
        "role_identification.json": role_identification,
        "knowledge_gap_detection.json": gap_detection,
        "sparse_computation.json": sparse_computation,
        "incremental_registration.json": incremental_registration,
        "world_interface_validation.json": world_validation,
        "leakage_audit.json": leakage_audit,
        "audit_results.json": audit_stage or {},
        "baseline_comparison.json": baseline_comparison,
        "statistical_analysis.json": statistics,
        "failed_experiments.json": failed,
        "learning_curves.json": learning_curves,
    }
    for name, payload in artifacts.items():
        write_json(output_dir / name, _jsonable(payload))
    R3.write_m3_results_csv(output_dir / "results.csv", stage, gate_results)
    report = R3.render_m3_report(protocol, stage, gate_results, environment,
                                 dataset_manifest, dev)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir), "decision": gate_results["decision"],
        "formal_protocol_run": gate_results["formal_protocol_run"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "reasons": gate_results.get("reasons", []),
        "gate_status": gate_results.get("gate_status"),
        "report": str(output_dir / "report.md"),
        "artifacts": sorted(set([*artifacts.keys(), "protocol.json", "environment.json",
                                 "development_selection.json", "resource_usage.json",
                                 "results.csv", "report.md"])),
        "resource_totals": resources.get("totals"),
    }


def run_research_m3(
    output_dir: str | Path = "outputs/meshconcept/m3", *, device: str = "cpu",
    max_hours: float = 8.0, protocol_path: str | Path = DEFAULT_M3_PROTOCOL,
    stage: str = "all", smoke: bool = False, force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if max_hours > 8.0:
        raise ValueError("M3 max-hours may not exceed 8 without approval")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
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
        protocol = _smoke_protocol(); protocol_compliant = False
    else:
        protocol_path = Path(protocol_path)
        if protocol_path.exists():
            loaded = P3.load_m3_protocol(protocol_path)
            P3.verify_m3_fingerprints(loaded)
            protocol = loaded.to_dict(); protocol_compliant = True
            progress(f"loaded frozen protocol {loaded.protocol_sha256}")
        elif stage in ("audit", "confirmation", "all"):
            raise FileNotFoundError(
                f"frozen M3 protocol not found: {protocol_path}. Run development screening "
                "and commit the frozen protocol before audit/confirmation.")
    budget_hours = min(float(max_hours),
                       float(protocol["resource_budget"]["max_hours"])) if protocol else \
        min(float(max_hours), 8.0)
    tracker = ResourceTracker(
        ResourceBudget(max_hours=budget_hours, max_parameters_per_model=100000),
        target_device, state_path=state_path)
    development_selection = None
    if stage in ("development", "all"):
        selection_path = output_dir / "development_selection.json"
        if not force and selection_path.exists():
            development_selection = read_json(selection_path)
            progress("development selection: cached")
        else:
            if smoke:
                dev_protocol = protocol
            elif protocol is not None:
                dev_protocol = protocol
            else:
                dev_protocol = P3.create_m3_protocol(
                    resource_budget={"max_hours": budget_hours}).to_dict()
            progress("development screening on dev dataset only")
            development_selection = DEV.run_m3_development(
                output_dir, protocol=dev_protocol, device=target_device,
                tracker=tracker, seed=int(dev_protocol["seeds"][0]), smoke=smoke)
        if protocol is not None and not smoke:
            mismatches = []
            for key, protocol_key in (
                    ("selected_router_config", "router_config"),
                    ("selected_planner_config", "planner_config")):
                if fingerprint_mapping(development_selection.get(key, {})) != \
                        fingerprint_mapping(protocol.get(protocol_key, {})):
                    mismatches.append(protocol_key)
            if fingerprint_mapping(development_selection.get(
                    "selected_library_config", {})) != fingerprint_mapping(
                    protocol.get("library_config", {})):
                mismatches.append("library_config")
            if mismatches:
                raise RuntimeError(
                    "cached development selection differs from the frozen protocol in "
                    + ", ".join(mismatches) + "; rerun development or freeze a new protocol.")
    if stage == "development":
        return {"output_dir": str(output_dir), "stage": "development",
                "selection_file": str(output_dir / "development_selection.json"),
                "selection": development_selection,
                "resource_totals": tracker.summary().get("totals")}
    if protocol is None:
        raise FileNotFoundError("frozen protocol required for audit/confirmation")
    if development_selection is None and (output_dir / "development_selection.json").exists():
        development_selection = read_json(output_dir / "development_selection.json")
    audit_stage = None
    if stage in ("audit", "all"):
        cache = StageCache(output_dir, force=force)
        rel = "stages/audit.json"
        key = fingerprint_mapping({"stage": "m3_audit",
                                   "protocol_sha": protocol.get("protocol_sha256"),
                                   "smoke": bool(smoke)})
        if cache.is_complete("audit", rel, key):
            progress("audit: cached"); audit_stage = read_json(output_dir / rel)
        else:
            progress("audit: running...")
            audit_seeds = [int(s) for s in protocol["evaluation_config"].get(
                "audit_model_seeds", protocol["seeds"][:2])]
            if smoke:
                audit_seeds = [audit_seeds[0]]
            audit_stage = _run_suite(
                output_dir, protocol=protocol, mode="audit",
                dataset_seeds=[int(protocol["audit_dataset_seed"])],
                model_seeds=audit_seeds, library_concepts=None, device=target_device,
                tracker=tracker, progress=progress, smoke=smoke, force=force)
            write_json(output_dir / rel, _jsonable(audit_stage)); cache.mark("audit", rel, key)
    if stage == "audit":
        return {"output_dir": str(output_dir), "stage": "audit",
                "protocol_sha256": protocol.get("protocol_sha256"),
                "runs": len(audit_stage.get("runs", [])),
                "resource_totals": tracker.summary().get("totals")}
    if audit_stage is None and (output_dir / "stages" / "audit.json").exists():
        audit_stage = read_json(output_dir / "stages" / "audit.json")
    progress("final confirmation")
    if smoke:
        ds_seeds = [int(protocol["confirmation_dataset_seeds"][0])]
        model_seeds = [int(protocol["seeds"][0])]
        final_library_concepts = int(protocol["evaluation_config"].get(
            "confirmation_library_concepts", protocol["library_config"]["max_library_concepts"]))
        final_modes = protocol["planner_config"]["compare_modes"]
        final_depths = protocol["planner_config"]["depths"]
    else:
        ds_seeds = [int(s) for s in protocol["confirmation_dataset_seeds"]]
        model_seeds = [int(s) for s in protocol["seeds"]]
        final_library_concepts = int(protocol["evaluation_config"].get(
            "confirmation_library_concepts", protocol["library_config"]["max_library_concepts"]))
        final_modes = protocol["planner_config"]["compare_modes"]
        final_depths = protocol["planner_config"]["depths"]
    confirmation_stage = _run_suite(
        output_dir, protocol=protocol, mode="confirmation", dataset_seeds=ds_seeds,
        model_seeds=model_seeds, library_concepts=final_library_concepts,
        device=target_device, tracker=tracker, progress=progress, smoke=smoke, force=force)
    write_json(output_dir / "stages" / "final_confirmation.json",
               _jsonable(confirmation_stage))
    return assemble_m3_artifacts(
        output_dir, protocol=protocol, stage=confirmation_stage, tracker=tracker,
        device=target_device, development_selection=development_selection,
        audit_stage=audit_stage, smoke=smoke, protocol_compliant=protocol_compliant)
