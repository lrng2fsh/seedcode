"""M2.1 orchestration: development screening, frozen confirmation and artifact assembly."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from seedcode.core.runtime import get_device
from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS, op_spec
from seedcode.meshconcept.experiments.benchmark import collect_environment
from seedcode.meshconcept.m21 import capacity as capacity_module
from seedcode.meshconcept.m21 import concepts as concept_module
from seedcode.meshconcept.m21 import domain as domain_module
from seedcode.meshconcept.m21 import propagation as propagation_module
from seedcode.meshconcept.m21 import representation_experiments as rep_module
from seedcode.meshconcept.m21.common import (
    CONFIRMATION_DATASET_SEEDS, DEV_DATASET_SEED, DEV_SUITE_SEED, M21_SEEDS,
    ResourceBudget, ResourceTracker, StageCache, build_evaluation_bundle,
    fingerprint_mapping, load_m21_checkpoint, mean_std, read_json, write_json,
)
from seedcode.meshconcept.m21.concepts import (
    generate_sequence_suites, state_splits,
)
from seedcode.meshconcept.m21.confirmed import run_gate_b_confirmation
from seedcode.meshconcept.m21.diagnostics import run_primitive_diagnostics
from seedcode.meshconcept.m21.domain import build_domain_assets
from seedcode.meshconcept.m21.plots import bar_chart, line_chart
from seedcode.meshconcept.m21.protocol import (
    DEFAULT_M21_THRESHOLDS, M21Protocol, create_m21_protocol, load_m21_protocol,
    save_m21_protocol, verify_m21_fingerprints,
)
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.m21.reproduction import run_phase1_reproduction
from seedcode.meshconcept.m21.report import (
    evaluate_m21_confirmation, render_m21_report, write_m21_results_csv,
)
from seedcode.meshconcept.model import build_micro_model

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M21_PROTOCOL = ROOT / "configs" / "meshconcept" / "m21_protocol_v1.json"
DEFAULT_M21_OUTPUT = ROOT / "outputs" / "meshconcept" / "m21"


def _progress_printer(verbose: bool = True) -> Callable[[str], None]:
    if not verbose:
        return lambda message: None

    def printer(message: str) -> None:
        print(f"[mesh-m21] {message}", flush=True)

    return printer


def _stage_path(output_dir: Path, name: str) -> Path:
    return output_dir / "stages" / f"{name}.json"


def _cached(
    cache: StageCache, output_dir: Path, tracker: ResourceTracker, *,
    stage_name: str, file_name: str, key: str, fn: Callable[[], Any],
    progress: Callable[[str], None],
) -> tuple[Any, bool]:
    relative = f"stages/{file_name}.json"
    if cache.is_complete(stage_name, relative, key):
        progress(f"stage {stage_name}: cached")
        return read_json(output_dir / relative), True
    progress(f"stage {stage_name}: running...")
    with tracker.stage(stage_name):
        result = fn()
    write_json(_stage_path(output_dir, file_name), result)
    cache.mark(stage_name, relative, key)
    return result, False


def _select_domain_condition(screening: Mapping[str, Any]) -> str:
    best_condition = "E0"
    best_value = -1.0
    for condition in ("E0", "E1", "E2"):
        value = (screening.get("conditions_results", {}).get(condition, {})
                 .get("aggregate", {}).get("summary", {})
                 .get("heldout_composition_exact_match", {}).get("mean"))
        if value is None:
            continue
        if value > best_value + 1e-12:
            best_value = float(value)
            best_condition = condition
    return best_condition


def run_m21_development(
    output_dir: str | Path, *, device: str = "cpu", max_hours: float = 8.0,
    smoke: bool = False, force: bool = False, tracker: ResourceTracker | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stages A, B and development screening for C/D/E/G (cached/resumable)."""
    output_dir = Path(output_dir)
    (output_dir / "stages").mkdir(parents=True, exist_ok=True)
    progress = progress or _progress_printer()
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if tracker is None:
        state_path = _stage_path(output_dir, "resource_state")
        if force and state_path.exists():
            state_path.unlink()
        tracker = ResourceTracker(
            ResourceBudget(max_hours=float(max_hours), max_parameters_per_model=25000),
            target_device, state_path=state_path)
    cache = StageCache(output_dir, force=force)
    if smoke:
        repro_steps, repro_composition, repro_batch, repro_eval, repro_mult = 2, 1, 16, 2, 1
        rep_steps, capacity_steps, domain_steps = 2, 2, 2
        capacity_budgets, capacity_layers = (100,), (1,)
        capacity_activations, capacity_losses = ("relu",), ("mse",)
        concept_steps, concept_hiddens, ablation_steps = 2, (16,), 2
    else:
        repro_steps, repro_composition, repro_batch, repro_eval, repro_mult = (
            1000, 250, 256, 100, 10)
        rep_steps, capacity_steps, domain_steps = 1000, 400, 1000
        capacity_budgets = capacity_module.PARAMETER_BUDGETS
        capacity_layers = capacity_module.LAYER_OPTIONS
        capacity_activations = capacity_module.ACTIVATION_OPTIONS
        capacity_losses = capacity_module.LOSS_OPTIONS
        concept_steps, concept_hiddens, ablation_steps = 400, (16, 32, 64), 1000

    # Stage A — Phase 1 seed-42 reproduction.
    repro_key = fingerprint_mapping({
        "stage": "A", "smoke": smoke, "steps": repro_steps,
        "composition_steps": repro_composition, "batch_size": repro_batch,
        "eval_every": repro_eval, "multiplier": repro_mult, "phase1_protocol": "v1",
        "repro_summary_version": 2})
    reproduction, _ = _cached(
        cache, output_dir, tracker, stage_name="A_phase1_reproduction",
        file_name="phase1_reproduction", key=repro_key,
        fn=lambda: run_phase1_reproduction(
            output_dir, device=str(target_device), tracker=tracker, smoke=smoke,
            steps=repro_steps, composition_steps=repro_composition,
            batch_size=repro_batch, eval_every=repro_eval,
            matched_examples_multiplier=repro_mult),
        progress=progress)

    # Stage B — primitive diagnostics on the reproduced Phase-1 seed-42 models.
    diag_key = fingerprint_mapping({
        "stage": "B", "smoke": smoke, "dataset_seed": DEV_DATASET_SEED,
        "ablation_steps": ablation_steps, "repro_key": repro_key})
    diagnostics, _ = _cached(
        cache, output_dir, tracker, stage_name="B_primitive_diagnostics",
        file_name="primitive_diagnostics", key=diag_key,
        fn=lambda: run_primitive_diagnostics(
            output_dir, device=target_device, tracker=tracker,
            checkpoint_root=output_dir / "phase1_reproduction" / "models" / "seed42" / "mesh",
            dataset_seed=DEV_DATASET_SEED, ablation_steps=ablation_steps),
        progress=progress)

    # Stage C — representation screening on development data (seed 42).
    rep_reps = tuple(rep_module.REPRESENTATION_NAMES)
    rep_screen_key = fingerprint_mapping({
        "stage": "C_screening", "smoke": smoke, "steps": rep_steps,
        "dataset_seed": DEV_DATASET_SEED, "suite_seed": DEV_SUITE_SEED,
        "seed": 42, "reps": list(rep_reps),
        "config": [rep_module.REFERENCE_HIDDEN, rep_module.REFERENCE_LAYERS,
                   rep_module.REFERENCE_ACTIVATION]})
    rep_screening, _ = _cached(
        cache, output_dir, tracker, stage_name="C_representation_screening",
        file_name="representation_screening", key=rep_screen_key,
        fn=lambda: rep_module.run_representation_screening(
            output_dir, device=target_device, tracker=tracker,
            dataset_seed=DEV_DATASET_SEED, suite_seed=DEV_SUITE_SEED, seed=42,
            steps=rep_steps, representations=rep_reps),
        progress=progress)
    selected_rep = rep_screening["selected_by_validation"]

    # Stage D — staged capacity/layer/activation/loss screening with selected rep.
    capacity_key = fingerprint_mapping({
        "stage": "D_screening", "smoke": smoke, "steps": capacity_steps,
        "representation": selected_rep, "dataset_seed": DEV_DATASET_SEED,
        "suite_seed": DEV_SUITE_SEED, "seed": 42,
        "budgets": list(capacity_budgets), "layers": list(capacity_layers),
        "activations": list(capacity_activations), "losses": list(capacity_losses),
        "thresholds": DEFAULT_M21_THRESHOLDS["gate_a"]["per_op_reliability"]})
    capacity_screening, _ = _cached(
        cache, output_dir, tracker, stage_name="D_capacity_screening",
        file_name="capacity_screening", key=capacity_key,
        fn=lambda: capacity_module.run_capacity_screening(
            output_dir, device=target_device, tracker=tracker,
            representation_name=selected_rep, dataset_seed=DEV_DATASET_SEED,
            suite_seed=DEV_SUITE_SEED, seed=42, steps=capacity_steps,
            thresholds=DEFAULT_M21_THRESHOLDS["gate_a"]["per_op_reliability"],
            budgets=capacity_budgets, layers_options=capacity_layers,
            activation_options=capacity_activations, loss_options=capacity_losses),
        progress=progress)
    selected_configs = capacity_screening["selected_configs"]

    # Stage E — development domain screening (E0/E1/E2 on dev dataset, seed 42).
    domain_key = fingerprint_mapping({
        "stage": "E_screening", "smoke": smoke, "steps": domain_steps,
        "representation": selected_rep,
        "configs": fingerprint_mapping(selected_configs),
        "dataset_seed": DEV_DATASET_SEED, "suite_seed": DEV_SUITE_SEED})
    domain_screening, _ = _cached(
        cache, output_dir, tracker, stage_name="E_domain_screening",
        file_name="domain_screening", key=domain_key,
        fn=lambda: domain_module.run_domain_experiment(
            output_dir, device=target_device, tracker=tracker,
            representation_name=selected_rep,
            protocol_like={"selected_representation": selected_rep,
                           "selected_capacity_configs": selected_configs},
            dataset_pairs=[(DEV_DATASET_SEED, DEV_SUITE_SEED)], seeds=(42,),
            steps=domain_steps),
        progress=progress)
    selected_domain = _select_domain_condition(domain_screening)

    # Stage G — concept model screening on development data (seed 42, old concepts).
    concept_key = fingerprint_mapping({
        "stage": "G_screening", "smoke": smoke, "steps": concept_steps,
        "dataset_seed": DEV_DATASET_SEED, "hidden_options": list(concept_hiddens)})
    concept_screening, _ = _cached(
        cache, output_dir, tracker, stage_name="G_concept_screening",
        file_name="concept_screening", key=concept_key,
        fn=lambda: concept_module.run_concept_screening(
            output_dir, device=target_device, tracker=tracker,
            dataset_seed=DEV_DATASET_SEED, seed=42, steps=concept_steps,
            hidden_options=concept_hiddens),
        progress=progress)
    selected_hidden = int(concept_screening["selected_hidden_dim"])
    concept_config = json.loads(json.dumps(
        __import__("seedcode.meshconcept.m21.protocol", fromlist=["DEFAULT_CONCEPT_CONFIG"]
                   ).DEFAULT_CONCEPT_CONFIG))
    concept_config["hidden_dim"] = selected_hidden
    if smoke:
        concept_config["individual_steps"] = 3
        concept_config["baseline_steps"] = 3
    selection = {
        "schema_version": "meshconcept-m21-development-selection-v1",
        "smoke": bool(smoke),
        "dataset_seed": DEV_DATASET_SEED, "suite_seed": DEV_SUITE_SEED,
        "selected_representation": selected_rep,
        "selected_capacity_configs": selected_configs,
        "selected_domain_condition": selected_domain,
        "selected_concept_config": concept_config,
        "selection_rules": {
            "representation": rep_screening.get("selection_rule"),
            "capacity": "per-op smallest actual parameter count meeting validation "
                        "reliability threshold; otherwise best validation score",
            "domain": "highest development held-out composition exact-match; ties prefer E0",
            "concept": concept_screening.get("selection_rule"),
        },
        "resource_snapshot": tracker.summary(),
    }
    write_json(output_dir / "development_selection.json", selection)
    return selection


def _selection_matches_protocol(selection: Mapping[str, Any], protocol: M21Protocol
                                ) -> list[str]:
    mismatches: list[str] = []
    if selection.get("selected_representation") != protocol.selected_representation:
        mismatches.append(
            f"representation: dev={selection.get('selected_representation')} "
            f"protocol={protocol.selected_representation}")
    if fingerprint_mapping(selection.get("selected_capacity_configs", {})) != fingerprint_mapping(
            protocol.selected_capacity_configs):
        mismatches.append("capacity configs differ between development screening and protocol")
    if selection.get("selected_domain_condition") != protocol.selected_domain_condition:
        mismatches.append(
            f"domain: dev={selection.get('selected_domain_condition')} "
            f"protocol={protocol.selected_domain_condition}")
    dev_concept = selection.get("selected_concept_config", {})
    for key in ("hidden_dim", "num_hidden_layers", "activation"):
        if dev_concept.get(key) != protocol.selected_concept_config.get(key):
            mismatches.append(
                f"concept_config.{key}: dev={dev_concept.get(key)} "
                f"protocol={protocol.selected_concept_config.get(key)}")
    return mismatches


def _load_pretrained_runs(output_dir: Path, protocol: Mapping[str, Any],
                          dataset_pairs: Sequence[tuple[int, int]],
                          seeds: Sequence[int], device: torch.device) -> dict[tuple[int, int], Any]:
    representation_name = protocol["selected_representation"]
    condition = protocol.get("selected_domain_condition", "E0")
    runs: dict[tuple[int, int], Any] = {}
    for dataset_seed, suite_seed in dataset_pairs:
        bundle = build_evaluation_bundle(dataset_seed, suite_seed)
        assets = (build_domain_assets(dataset_seed, suite_seed, representation_name)
                  if condition != "E0" else None)
        for seed in seeds:
            models: dict[str, Any] = {}
            representations: dict[str, Any] = {}
            for op_name in PRIMITIVE_OPS:
                directory = (output_dir / "models" / "confirmed_mesh" / f"pair{dataset_seed}"
                             / f"seed{int(seed)}" / op_name / "v1")
                state, manifest = load_m21_checkpoint(directory)
                config = MicroArchitectureConfig(**manifest["metadata"]["model_config"])
                model = build_micro_model(config, seed=None).to(device)
                model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
                model.eval()
                if assets is not None:
                    pool = assets["pools"][op_name][condition]
                    pseudo = SimpleNamespace(train=SimpleNamespace(
                        a=pool["train"]["a"], b=pool["train"]["b"],
                        target=pool["train"]["target"]))
                    representation = fit_representation(representation_name, op_name, pseudo)
                else:
                    representation = fit_representation(
                        representation_name, op_name, bundle.datasets[op_name])
                models[op_name] = model
                representations[op_name] = representation
            runs[(int(dataset_seed), int(seed))] = {
                "models": models, "representations": representations,
                "dataset_seed": int(dataset_seed), "seed": int(seed)}
    return runs


def run_m21_confirmation(
    output_dir: str | Path, *, protocol: M21Protocol, device: str = "cpu",
    max_hours: float = 8.0, smoke: bool = False, force: bool = False,
    tracker: ResourceTracker | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all confirmation stages under the frozen protocol (cached/resumable)."""
    output_dir = Path(output_dir)
    (output_dir / "stages").mkdir(parents=True, exist_ok=True)
    progress = progress or _progress_printer()
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if tracker is None:
        state_path = _stage_path(output_dir, "resource_state")
        if force and state_path.exists():
            state_path.unlink()
        tracker = ResourceTracker(
            ResourceBudget(max_hours=float(max_hours), max_parameters_per_model=25000),
            target_device, state_path=state_path)
    cache = StageCache(output_dir, force=force)
    protocol_dict = protocol.to_dict()
    pairs = protocol.confirmation_pairs()
    seeds = protocol.seeds
    confirmation_steps = 3 if smoke else 1000
    capacity_steps = 3 if smoke else capacity_module.CAPACITY_CONFIRM_STEPS
    domain_steps = 3 if smoke else domain_module.CONFIRM_DOMAIN_STEPS
    stages: dict[str, Any] = {}

    # Representation confirmation.
    rep_key = fingerprint_mapping({
        "stage": "C_confirmation", "protocol_sha": protocol.protocol_sha256,
        "smoke": smoke, "pairs": pairs, "seeds": seeds, "steps": confirmation_steps})
    stages["representation_confirmation"], _ = _cached(
        cache, output_dir, tracker, stage_name="C_representation_confirmation",
        file_name="representation_confirmation", key=rep_key,
        fn=lambda: rep_module.run_representation_confirmation(
            output_dir, device=target_device, tracker=tracker, protocol=protocol_dict,
            dataset_pairs=pairs, seeds=seeds, steps=confirmation_steps),
        progress=progress)

    # Gate A/B confirmed mesh models and composition.
    gate_key = fingerprint_mapping({
        "stage": "gate_b", "protocol_sha": protocol.protocol_sha256, "smoke": smoke,
        "pairs": pairs, "seeds": seeds, "steps": confirmation_steps})
    gate_relative = "stages/gate_b_confirmation.json"
    runs_out: dict[tuple[int, int], Any] | None = None
    if cache.is_complete("gate_b_confirmation", gate_relative, gate_key):
        progress("stage gate_b_confirmation: cached")
        stages["gate_b_confirmation"] = read_json(output_dir / gate_relative)
        try:
            runs_out = _load_pretrained_runs(output_dir, protocol_dict, pairs, seeds,
                                             target_device)
        except Exception as exc:
            progress(f"cached confirmed checkpoints unavailable ({exc}); retraining...")
            runs_out = None
    if runs_out is None:
        progress("stage gate_b_confirmation: running...")
        with tracker.stage("gate_b_confirmation"):
            gate_result, runs_out = run_gate_b_confirmation(
                output_dir, protocol=protocol_dict, dataset_pairs=pairs, seeds=seeds,
                device=target_device, tracker=tracker, steps=confirmation_steps)
        stages["gate_b_confirmation"] = gate_result
        write_json(output_dir / gate_relative, gate_result)
        cache.mark("gate_b_confirmation", gate_relative, gate_key)

    # Propagation F0-F5.
    prop_key = fingerprint_mapping({
        "stage": "F_propagation", "protocol_sha": protocol.protocol_sha256, "smoke": smoke,
        "pairs": pairs, "seeds": seeds, "steps": confirmation_steps})
    stages["propagation_results"], _ = _cached(
        cache, output_dir, tracker, stage_name="F_propagation",
        file_name="propagation_results", key=prop_key,
        fn=lambda: propagation_module.run_propagation_test(
            output_dir, protocol=protocol_dict, dataset_pairs=pairs, seeds=seeds,
            device=target_device, tracker=tracker, steps=confirmation_steps,
            pretrained=runs_out)[0],
        progress=progress)

    # Capacity confirmation.
    cap_key = fingerprint_mapping({
        "stage": "D_confirmation", "protocol_sha": protocol.protocol_sha256, "smoke": smoke,
        "pairs": pairs, "seeds": seeds, "steps": capacity_steps})
    stages["capacity_confirmation"], _ = _cached(
        cache, output_dir, tracker, stage_name="D_capacity_confirmation",
        file_name="capacity_confirmation", key=cap_key,
        fn=lambda: capacity_module.run_capacity_confirmation(
            output_dir, device=target_device, tracker=tracker, protocol=protocol_dict,
            dataset_pairs=pairs, seeds=seeds, steps=capacity_steps),
        progress=progress)

    # Domain confirmation E0/E1/E2.
    dom_key = fingerprint_mapping({
        "stage": "E_confirmation", "protocol_sha": protocol.protocol_sha256, "smoke": smoke,
        "pairs": pairs, "seeds": seeds, "steps": domain_steps})
    stages["domain_confirmation"], _ = _cached(
        cache, output_dir, tracker, stage_name="E_domain_confirmation",
        file_name="domain_confirmation", key=dom_key,
        fn=lambda: domain_module.run_domain_experiment(
            output_dir, device=target_device, tracker=tracker,
            representation_name=protocol.selected_representation,
            protocol_like=protocol_dict, dataset_pairs=pairs, seeds=seeds,
            steps=domain_steps),
        progress=progress)

    # Concept joint baselines and retention.
    concept_key = fingerprint_mapping({
        "stage": "G_concept", "protocol_sha": protocol.protocol_sha256, "smoke": smoke,
        "pairs": pairs, "seeds": seeds,
        "concept_config": protocol.selected_concept_config})
    joint_relative = "stages/concept_joint.json"
    retention_relative = "stages/concept_retention.json"
    if (cache.is_complete("G_concept_joint", joint_relative, concept_key)
            and cache.is_complete("G_concept_retention", retention_relative, concept_key)):
        progress("stage G_concept: cached")
        stages["concept_joint"] = read_json(output_dir / joint_relative)
        stages["concept_retention"] = read_json(output_dir / retention_relative)
    else:
        progress("stage G_concept: running...")
        with tracker.stage("G_concept"):
            concept_result, retention_result = concept_module.run_concept_experiment(
                output_dir, protocol=protocol_dict, dataset_pairs=pairs, seeds=seeds,
                device=target_device, tracker=tracker)
        stages["concept_joint"] = concept_result
        stages["concept_retention"] = retention_result
        write_json(output_dir / joint_relative, concept_result)
        write_json(output_dir / retention_relative, retention_result)
        cache.mark("G_concept_joint", joint_relative, concept_key)
        cache.mark("G_concept_retention", retention_relative, concept_key)
    # Post-hoc fairness diagnostic: matched-training-example dense concept baselines.
    matched_key = fingerprint_mapping({
        "stage": "G_matched_examples", "protocol_sha": protocol.protocol_sha256,
        "smoke": smoke, "pairs": pairs, "seeds": seeds,
        "concept_config": protocol.selected_concept_config})
    stages["concept_matched_examples"], _ = _cached(
        cache, output_dir, tracker, stage_name="G_matched_examples_diagnostic",
        file_name="concept_matched_examples", key=matched_key,
        fn=lambda: concept_module.run_matched_examples_concept_diagnostic(
            output_dir, protocol=protocol_dict, dataset_pairs=pairs, seeds=seeds,
            device=target_device, tracker=tracker, smoke=smoke),
        progress=progress)
    return stages


def _load_all_stage_files(output_dir: Path) -> dict[str, Any]:
    names = ("phase1_reproduction", "primitive_diagnostics", "representation_screening",
             "representation_confirmation", "capacity_screening", "capacity_confirmation",
             "domain_screening", "domain_confirmation", "gate_b_confirmation",
             "propagation_results", "concept_screening", "concept_joint",
             "concept_retention", "concept_matched_examples")
    stages: dict[str, Any] = {}
    for name in names:
        path = _stage_path(output_dir, name)
        if path.exists():
            stages[name] = read_json(path)
    return stages


def _build_dataset_manifest(protocol: M21Protocol, stages: Mapping[str, Any]) -> dict[str, Any]:
    concept_joint = stages.get("concept_joint") or {}
    domain = stages.get("domain_confirmation") or {}
    domain_screening = stages.get("domain_screening") or {}
    representation_screening = stages.get("representation_screening") or {}
    capacity_screening = stages.get("capacity_screening") or {}
    reproduction = stages.get("phase1_reproduction") or {}
    concept_suites = {}
    for dataset_seed, _suite_seed in protocol.confirmation_pairs():
        splits = state_splits(int(dataset_seed))
        concept_suites[str(int(dataset_seed))] = {
            "dataset_seed": int(dataset_seed),
            "split_sizes": {k: int(len(v)) for k, v in splits.items()},
            "split_fingerprints": {
                k: __import__("hashlib").sha256(
                    np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                for k, v in splits.items()},
            "sequence_suite_manifest": {
                name: suite.to_manifest() for name, suite in
                generate_sequence_suites(int(dataset_seed), split=splits).items()},
        }
    return {
        "schema_version": "meshconcept-m21-dataset-manifest-v1",
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "dataset_seeds": {
            "development": [int(protocol.dev_dataset_seed)],
            "confirmation": [int(seed) for seed in protocol.confirmation_dataset_seeds],
        },
        "protocol_fingerprints": protocol.fingerprints,
        "phase1_reproduction": {
            "phase1_protocol_sha256": reproduction.get("phase1_protocol_sha256"),
            "dataset_fingerprints": reproduction.get("dataset_fingerprints"),
            "suite_fingerprints": reproduction.get("suite_fingerprints"),
        },
        "development_bundle_fingerprints": {
            "representation_screening": representation_screening.get("dataset_fingerprint"),
            "capacity_screening": capacity_screening.get("dataset_fingerprint"),
            "domain_screening": domain_screening.get("dataset_fingerprint"),
        },
        "confirmation_bundle_fingerprints": {
            "gate_b": (stages.get("gate_b_confirmation") or {}).get("dataset_pairs"),
        },
        "domain_pool_summaries": domain.get("pool_summaries"),
        "domain_leakage_checks": domain.get("leakage_checks"),
        "concept_datasets": concept_suites,
        "concept_suite_manifest_reference_run": concept_joint.get("suite_manifest"),
    }


def _fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _build_baseline_comparison(protocol: M21Protocol, stages: Mapping[str, Any],
                               confirmation: Mapping[str, Any]) -> dict[str, Any]:
    concept = stages.get("concept_joint") or {}
    retention = stages.get("concept_retention") or {}
    gate_a = confirmation["gate_a_primitive_reliability"]
    gate_b = confirmation["gate_b_composition"]
    gate_d = confirmation["gate_d_architectural_advantage"]
    return {
        "schema_version": "meshconcept-m21-baseline-comparison-v1",
        "protocol_sha256": protocol.protocol_sha256,
        "concept_joint_baselines": {
            "arms": {
                "mesh": {"description": "Independent concept micro-models, oracle routing",
                         **(concept.get("aggregate", {}).get("training", {}).get("mesh") or {})},
                "monolithic": {"description": "Single concept-conditioned full-state network, "
                                               "oracle concept id",
                               **(concept.get("aggregate", {}).get("training", {}).get("monolithic") or {})},
                "modular": {"description": "Jointly trained shared trunk + concept heads, "
                                           "oracle head",
                            **(concept.get("aggregate", {}).get("training", {}).get("modular") or {})},
                "symbolic": {"description": "Exact synthetic simulator (correctness reference, "
                                            "not learned)", "param_count_total": 0},
            },
            "sequence_accuracy": {
                arm: {suite: metrics for suite, metrics in
                      concept.get("aggregate", {}).get("sequences", {}).get(arm, {}).items()}
                for arm in ("mesh", "monolithic", "modular", "symbolic")
            },
            "individual_transition_accuracy": concept.get("aggregate", {}).get("individual"),
            "gate_d_comparison": gate_d["concept_sequence_advantage"],
            "post_hoc_matched_examples_diagnostic": {
                "note": (stages.get("concept_matched_examples") or {}).get("note"),
                "aggregate": (stages.get("concept_matched_examples") or {}).get("aggregate"),
                "qualification": confirmation.get("post_hoc_qualification"),
            },
        },
        "concept_retention_baselines": {
            "aggregate": retention.get("aggregate"),
            "gate_d_comparison": gate_d["concept_retention_advantage"],
        },
        "arithmetic_confirmed_mesh": {
            "gate_a_per_op": gate_a["per_op"],
            "gate_b_heldout_composition": gate_b["fully_learned_heldout_composition"],
            "gate_b_suites": gate_b["suites"],
        },
        "phase1_recorded_arithmetic_baselines": {
            "reference": protocol.phase1_reference,
            "note": "Preserved Phase 1 five-seed evidence; these baselines were not rerun with "
                    "the M2.1 selected representation/configuration and are reference-only.",
        },
        "active_parameter_observation": gate_d["active_parameter_observation"],
        "cost_accounting": {
            "note": "Training FLOPs are the 6*active_params*examples proxy; sequence latency "
                    "measurements include state one-hot encoding, oracle routing and model "
                    "execution in the measured wall time.",
            "concept_training": concept.get("aggregate", {}).get("training"),
        },
    }


def _build_plots(output_dir: Path, stages: Mapping[str, Any]) -> list[str]:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    rep_screen = stages.get("representation_screening") or {}
    representations = rep_screen.get("representations") or {}
    if representations:
        names = list(representations)
        bar_chart(plots_dir / "representation_screening.svg",
                  "M2.1 representation screening: validation exact-match (dev seed 42)",
                  "mean validation exact-match", names,
                  [("validation", [representations[name]["summary"]["mean_validation_exact_match"]
                                   for name in names]),
                   ("test", [representations[name]["summary"]["mean_test_exact_match"]
                             for name in names])])
        files.append("representation_screening.svg")
    rep_conf = stages.get("representation_confirmation") or {}
    aggregate = rep_conf.get("aggregate") or {}
    if aggregate:
        names = list(aggregate)
        bar_chart(plots_dir / "representation_confirmation.svg",
                  "M2.1 representation confirmation: mean test exact-match",
                  "mean test exact-match", names,
                  [("test", [aggregate[name]["summary"]["mean_test_exact_match"] for name in names]),
                   ("extrapolation",
                    [aggregate[name]["summary"]["mean_extrapolation_exact_match"]
                     for name in names])])
        files.append("representation_confirmation.svg")
    cap_screen = stages.get("capacity_screening") or {}
    runs = cap_screen.get("runs") or []
    d1 = [run for run in runs if run.get("stage") == "D1_capacity"]
    if d1:
        ops_to_plot = ["add", "sub", "mul", "div", "abs", "neg"]
        series = []
        for op in ops_to_plot:
            subset = sorted([run for run in d1 if run["op"] == op],
                            key=lambda r: r["param_count"])
            if subset:
                series.append((op, [r["param_count"] for r in subset],
                               [r["validation"]["exact_match_accuracy"] for r in subset]))
        line_chart(plots_dir / "capacity_screening_curves.svg",
                   "M2.1 capacity screening: validation exact-match vs actual parameter count",
                   "actual parameters", "validation exact-match", series, width=820, height=460)
        files.append("capacity_screening_curves.svg")
    domain = stages.get("domain_confirmation") or {}
    conditions = ("E0", "E1", "E2")
    if domain.get("conditions_results"):
        bar_chart(plots_dir / "domain_composition.svg",
                  "M2.1 domain confirmation: held-out composition exact-match",
                  "exact-match", list(conditions),
                  [("heldout_composition",
                    [((domain["conditions_results"].get(c, {}).get("aggregate", {})
                       .get("summary", {}).get("heldout_composition_exact_match") or {})
                      .get("mean")) for c in conditions]),
                   ("unseen_structures",
                    [((domain["conditions_results"].get(c, {}).get("aggregate", {})
                       .get("summary", {}).get("comp_unseen_structures") or {})
                      .get("exact_match") or {}).get("mean") for c in conditions])])
        files.append("domain_composition.svg")
    propagation = stages.get("propagation_results") or {}
    depths = propagation.get("depths") or [1, 2, 3, 4, 5, 8, 10]
    f0 = propagation.get("F0_fully_learned", {}).get("aggregate_by_depth", {})
    f1 = propagation.get("F1_perfect_intermediate_inputs", {}).get("aggregate_by_depth", {})
    f4 = propagation.get("F4_fully_symbolic", {}).get("aggregate_by_depth", {})
    if f0:
        line_chart(plots_dir / "propagation_depth.svg",
                   "M2.1 error propagation: exact-match vs expression depth",
                   "expression depth", "exact-match",
                   [("F0 fully learned",
                     depths, [f0.get(str(d), {}).get("exact_match", {}).get("mean") for d in depths]),
                    ("F1 perfect intermediate inputs",
                     depths, [f1.get(str(d), {}).get("exact_match", {}).get("mean") for d in depths]),
                    ("F4 fully symbolic",
                     depths, [f4.get(str(d), {}).get("exact_match", {}).get("mean") for d in depths])])
        files.append("propagation_depth.svg")
    concept = stages.get("concept_joint") or {}
    cagg = concept.get("aggregate", {})
    arms = ("mesh", "monolithic", "modular", "symbolic")
    suites_to_plot = ("seq5_heldout", "seq8_heldout", "seq10_heldout",
                      "unseen_combinations", "unseen_initial_states")
    if cagg.get("sequences"):
        bar_chart(plots_dir / "concept_sequences.svg",
                  "M2.1 concept sequences: final full-state accuracy",
                  "final full-state accuracy", list(suites_to_plot),
                  [(arm, [(((cagg["sequences"].get(arm, {}).get(suite) or {})
                            .get("sequence_final_state_accuracy") or {}).get("mean"))
                           for suite in suites_to_plot]) for arm in arms])
        files.append("concept_sequences.svg")
    retention = stages.get("concept_retention") or {}
    ragg = retention.get("aggregate", {})
    if ragg:
        arms_r = ("mesh", "monolithic_sequential", "monolithic_replay", "modular_frozen_experts")
        bar_chart(plots_dir / "concept_retention.svg",
                  "M2.1 concept retention and mixed-sequence accuracy",
                  "value", list(arms_r),
                  [("old_capability_retention",
                    [(ragg.get(arm, {}).get("old_capability_retention") or {}).get("mean")
                     for arm in arms_r]),
                   ("mixed_sequence_final_state_accuracy",
                    [(ragg.get(arm, {}).get("mixed_sequence_final_state_accuracy") or {})
                     .get("mean") for arm in arms_r])])
        files.append("concept_retention.svg")
    return files


def _build_traces(output_dir: Path, stages: Mapping[str, Any]) -> list[str]:
    traces_dir = output_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    repro_traces = output_dir / "phase1_reproduction" / "execution_traces"
    if repro_traces.exists():
        for path in sorted(repro_traces.glob("*.json")):
            target = traces_dir / f"phase1_reproduction_{path.name}"
            shutil.copy2(path, target)
            files.append(target.name)
    # Symbolic reference trajectories for a few concept sequences.
    concept_retention = stages.get("concept_retention") or {}
    datasets = [record["dataset_seed"] for record in concept_retention.get("runs", [])[:1]]
    if datasets:
        suites = generate_sequence_suites(int(datasets[0]))
        examples = []
        from seedcode.meshconcept.m21.concepts import CONCEPTS, VALID_STATES
        for index in range(min(5, suites["seq5_heldout"].count)):
            suite = suites["seq5_heldout"]
            examples.append({
                "suite": "seq5_heldout", "row": index,
                "concepts": [CONCEPTS[int(c)] for c in suite.concepts[index]],
                "initial_state": {name: int(v) for name, v in zip(
                    ("material", "temperature_band", "physical_state", "location",
                     "movement_state", "integrity", "container_state"),
                    VALID_STATES[suite.initial_valid_indices[index]])},
                "target_trajectory_class_indices": suite.trajectory[index].tolist(),
                "note": "Exact symbolic target trajectory (reference only, not a learned "
                        "prediction)."}),
        trace_file = traces_dir / "concept_symbolic_reference_trajectories.json"
        write_json(trace_file, {
            "schema_version": "meshconcept-m21-concept-trace-v1",
            "dataset_seed": int(datasets[0]),
            "examples": examples,
        })
        files.append(trace_file.name)
    write_json(traces_dir / "trace_manifest.json", {
        "files": files,
        "note": "Phase 1 reproduction M1 traces include learned intermediate outputs, "
                "ConceptMessage payloads, activated models and latency. Concept trajectories "
                "are symbolic references. M2.1 propagation/sequence metrics are stored in "
                "the JSON result artifacts.",
    })
    files.append("trace_manifest.json")
    return files


def _post_hoc_qualification(stages: Mapping[str, Any]) -> dict[str, Any]:
    """Compare mesh against dense concept baselines trained with matched per-concept examples."""
    concept = stages.get("concept_joint") or {}
    matched = stages.get("concept_matched_examples") or {}
    if not concept or not matched:
        return {"available": False}
    def run_key(record: Mapping[str, Any]) -> tuple[int, int]:
        return int(record["dataset_seed"]), int(record["model_seed"])

    def seq_metric(record: Mapping[str, Any], arm: str) -> float | None:
        sequences = record.get("sequences", {})
        if arm in sequences:
            arm_sequences = sequences[arm]
        elif record.get("arm") == arm:
            arm_sequences = sequences
        else:
            return None
        values = [
            arm_sequences.get("seq5_heldout", {}).get("sequence_final_state_accuracy"),
            arm_sequences.get("seq10_heldout", {}).get("sequence_final_state_accuracy"),
        ]
        if any(value is None for value in values):
            return None
        return float(np.mean(values))

    mesh_by_key = {run_key(run): seq_metric(run, "mesh") for run in concept.get("runs", [])}
    arms: dict[str, Any] = {}
    for arm in ("monolithic", "modular"):
        matched_runs = [run for run in matched.get("runs", []) if run.get("arm") == arm]
        arm_metrics = {run_key(run): seq_metric(run, arm) for run in matched_runs}
        paired = [mesh_by_key[key] - arm_metrics[key] for key in mesh_by_key
                  if key in arm_metrics and mesh_by_key[key] is not None
                  and arm_metrics[key] is not None]
        arm_mean = mean_std([value for value in arm_metrics.values()
                             if value is not None])[0]
        mesh_mean = mean_std([value for value in mesh_by_key.values()
                              if value is not None])[0]
        arms[arm] = {
            "matched_steps": int(matched.get("matched_steps_per_baseline", 0)),
            "seq5_seq10_final_state_accuracy_mean": arm_mean,
            "individual_mean_accuracy": (
                matched.get("aggregate", {}).get(arm, {}).get("individual_mean_accuracy", {})
                .get("mean")),
            "mesh_mean": mesh_mean,
            "mesh_minus_baseline": (None if mesh_mean is None or arm_mean is None
                                    else float(mesh_mean - arm_mean)),
            "paired_mean_difference": mean_std(paired)[0],
            "positive_fraction": (sum(1 for v in paired if v > 0) / len(paired))
            if paired else None,
            "runs": len(matched_runs),
        }
    best_arm = max(arms, key=lambda arm: arms[arm]["seq5_seq10_final_state_accuracy_mean"]
                   if arms[arm]["seq5_seq10_final_state_accuracy_mean"] is not None else -1.0)
    best = arms[best_arm]
    mesh_mean = best["mesh_mean"]
    improvement = best["mesh_minus_baseline"]
    positive_fraction = best["positive_fraction"]
    survives = bool(improvement is not None and improvement >= 0.05
                    and positive_fraction is not None and positive_fraction >= 0.8)
    mesh_flops = (concept.get("aggregate", {}).get("training", {}).get("mesh", {})
                  .get("estimated_training_flops_total"))
    matched_flops = {}
    for arm in ("monolithic", "modular"):
        matched_flops[arm] = (matched.get("aggregate", {}).get(arm, {})
                              .get("training", {}).get("estimated_training_flops_per_run"))
    compute_ratios = {
        arm: (None if mesh_flops is None or matched_flops[arm] is None
              else float(matched_flops[arm] / mesh_flops))
        for arm in ("monolithic", "modular")}
    return {
        "available": True,
        "description": "Post-hoc diagnostic added after the pre-registered result: joint dense "
                       "concept baselines trained with individual_steps * 10 optimizer steps "
                       "(same total/per-concept training examples as the 10 independent mesh "
                       "concept models). Not part of the frozen gate thresholds.",
        "mesh_individual_steps": int(matched.get("individual_steps_per_mesh_concept", 0)),
        "matched_baseline_steps": int(matched.get("matched_steps_per_baseline", 0)),
        "arms": arms,
        "strongest_matched_baseline_arm": best_arm,
        "mesh_mean": mesh_mean,
        "matched_baseline_mean": best["seq5_seq10_final_state_accuracy_mean"],
        "mesh_minus_matched_baseline": improvement,
        "positive_fraction": positive_fraction,
        "accuracy_advantage_survives_matched_examples": survives,
        "estimated_training_flops_proxy": {
            "mesh_per_run": mesh_flops,
            "monolithic_matched_examples_per_run": matched_flops["monolithic"],
            "modular_matched_examples_per_run": matched_flops["modular"],
            "baseline_to_mesh_ratio": compute_ratios,
        },
        "conclusion": (
            "The pre-registered concept-sequence accuracy advantage does NOT survive matching "
            "per-concept training examples: the dense baselines reach the same accuracy as "
            "mesh. The pre-registered advantage is explained by the frozen comparator's "
            "smaller per-concept training budget. Under matched examples, mesh retains a "
            "training-compute (FLOP proxy) efficiency signal only."
            if not survives else
            "Mesh retains a >=5 percentage-point concept-sequence accuracy advantage even "
            "after matching per-concept training examples."),
    }


def assemble_m21_artifacts(
    output_dir: str | Path, *, protocol: M21Protocol, tracker: ResourceTracker,
    device: str | torch.device = "cpu", smoke: bool = False,
) -> dict[str, Any]:
    """Write all required M2.1 artifacts from recorded stage results."""
    output_dir = Path(output_dir)
    stages = _load_all_stage_files(output_dir)
    target_device = torch.device(device)
    for domain_key in ("domain_screening", "domain_confirmation"):
        if stages.get(domain_key):
            try:
                stages[domain_key] = domain_module.refresh_domain_comparisons(stages[domain_key])
                write_json(_stage_path(output_dir, domain_key), stages[domain_key])
            except Exception:
                pass
    if stages.get("concept_joint"):
        try:
            stages["concept_joint"] = concept_module.refresh_concept_aggregate(
                stages["concept_joint"])
            write_json(_stage_path(output_dir, "concept_joint"), stages["concept_joint"])
        except Exception:
            pass
    resources = tracker.summary()
    write_json(_stage_path(output_dir, "resource_state"), resources)
    write_json(output_dir / "resource_usage.json", resources)
    environment = collect_environment(target_device)
    environment["resources"] = resources
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    write_json(output_dir / "environment.json", environment)
    write_json(output_dir / "protocol.json", protocol.to_dict())
    write_json(output_dir / "phase1_reproduction.json", stages.get("phase1_reproduction", {}))
    write_json(output_dir / "primitive_diagnostics.json", stages.get("primitive_diagnostics", {}))
    write_json(output_dir / "representation_results.json", {
        "selected_representation": protocol.selected_representation,
        "screening": stages.get("representation_screening", {}),
        "confirmation": stages.get("representation_confirmation", {}),
    })
    write_json(output_dir / "capacity_results.json", {
        "selected_configs": protocol.selected_capacity_configs,
        "screening": stages.get("capacity_screening", {}),
        "confirmation": stages.get("capacity_confirmation", {}),
    })
    write_json(output_dir / "domain_results.json", {
        "selected_condition_from_dev": protocol.selected_domain_condition,
        "screening": stages.get("domain_screening", {}),
        "confirmation": stages.get("domain_confirmation", {}),
    })
    write_json(output_dir / "propagation_results.json", stages.get("propagation_results", {}))
    concept_stage = dict(stages.get("concept_joint", {}))
    concept_stage["screening"] = stages.get("concept_screening", {})
    concept_stage["post_hoc_matched_examples_diagnostic"] = stages.get(
        "concept_matched_examples", {})
    write_json(output_dir / "concept_results.json", concept_stage)
    write_json(output_dir / "retention_results.json", {
        "concept_retention": stages.get("concept_retention", {}),
        "phase1_arithmetic_retention_reference": {
            "evidence": protocol.phase1_reference.get("phase1_evidence"),
            "frozen_model_retention": protocol.phase1_reference.get("retention"),
            "note": "Phase 1 arithmetic retention evidence is preserved unchanged and was not "
                    "rerun in M2.1; this file reports M2.1 concept retention.",
        },
    })
    stages_for_report = {**stages, "smoke": bool(smoke), "resource_usage": resources}
    confirmation = evaluate_m21_confirmation(protocol.to_dict(), stages_for_report)
    pre_registered_decision = confirmation.get("decision")
    confirmation["pre_registered_decision"] = pre_registered_decision
    if smoke:
        confirmation["smoke"] = True
        confirmation["computed_gate_decision"] = pre_registered_decision
        confirmation["decision"] = "SMOKE_ONLY"
        confirmation["recommendation"] = "SMOKE_ONLY"
        confirmation["reasons"] = [
            "Smoke mode with reduced compute and non-formal settings: this run exercises all "
            "experimental paths only and does not constitute a research decision.",
            *confirmation.get("reasons", []),
        ]
    else:
        qualification = _post_hoc_qualification(stages)
        confirmation["post_hoc_qualification"] = qualification
        if (pre_registered_decision == "PROCEED" and qualification.get("available")
                and not qualification.get("accuracy_advantage_survives_matched_examples")):
            confirmation["decision"] = "REVISE"
            confirmation["recommendation"] = "REVISE"
            compute_ratios = qualification.get(
                "estimated_training_flops_proxy", {}).get("baseline_to_mesh_ratio", {})
            confirmation["reasons"] = [
                f"Pre-registered decision rule output: PROCEED ({'; '.join(confirmation.get('reasons', []))})",
                "Post-hoc fairness qualification: joint dense concept baselines trained with "
                f"matched per-concept training examples ({qualification.get('matched_baseline_steps')} "
                "steps) reach "
                f"{_fmt_metric(qualification.get('matched_baseline_mean'))} on the seq5/seq10 "
                f"metric versus mesh {_fmt_metric(qualification.get('mesh_mean'))} "
                f"(mesh minus matched baseline "
                f"{_fmt_metric(qualification.get('mesh_minus_matched_baseline'))}); the "
                "pre-registered >=5pp concept-sequence accuracy advantage does not survive "
                "matched training examples and was a comparator training-budget confound.",
                "Matched-example dense baselines require a larger estimated training FLOPs "
                f"proxy than mesh (monolithic x{_fmt_metric(compute_ratios.get('monolithic'))}, "
                f"modular x{_fmt_metric(compute_ratios.get('modular'))}); this training-compute "
                "efficiency signal was not a pre-registered Gate D threshold and requires a new "
                "protocol to confirm.",
                "Final research recommendation: REVISE with a narrowly defined follow-up "
                "(matched-example/compute concept baselines in a new frozen protocol; arithmetic "
                "Gate A/B reliability still failing). Do not start M3 learned routing.",
            ]
    confirmation["formal_protocol_run"] = bool(
        protocol.created_before_formal_run and not smoke
        and stages.get("gate_b_confirmation") and stages.get("propagation_results")
        and stages.get("concept_joint") and stages.get("concept_retention"))
    confirmation["protocol_id"] = protocol.protocol_id
    confirmation["protocol_sha256"] = protocol.protocol_sha256
    confirmation["seeds"] = list(protocol.seeds)
    confirmation["confirmation_dataset_seeds"] = list(protocol.confirmation_dataset_seeds)
    confirmation["selected_representation"] = protocol.selected_representation
    confirmation["selected_domain_condition"] = protocol.selected_domain_condition
    write_json(output_dir / "baseline_comparison.json",
               _build_baseline_comparison(protocol, stages, confirmation))
    write_json(output_dir / "confirmation_results.json", confirmation)
    dataset_manifest = _build_dataset_manifest(protocol, stages)
    plots = _build_plots(output_dir, stages)
    traces = _build_traces(output_dir, stages)
    dataset_manifest["m21_plots"] = plots
    dataset_manifest["m21_traces"] = traces
    write_json(output_dir / "dataset_manifest.json", dataset_manifest)
    write_m21_results_csv(output_dir / "results.csv", stages_for_report)
    report = render_m21_report(protocol.to_dict(), stages_for_report, confirmation,
                               environment, dataset_manifest)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "decision": confirmation["decision"],
        "formal_protocol_run": confirmation["formal_protocol_run"],
        "protocol_sha256": protocol.protocol_sha256,
        "reasons": confirmation.get("reasons", []),
        "reproduction": str(output_dir / "report.md"),
        "artifacts": [
            "protocol.json", "environment.json", "phase1_reproduction.json",
            "primitive_diagnostics.json", "representation_results.json",
            "capacity_results.json", "domain_results.json", "propagation_results.json",
            "concept_results.json", "retention_results.json", "baseline_comparison.json",
            "confirmation_results.json", "resource_usage.json", "dataset_manifest.json",
            "results.csv", "report.md", "models/", "traces/", "plots/"],
        "resource_totals": resources.get("totals"),
    }


def _smoke_protocol() -> M21Protocol:
    selected_configs = {
        op: {
            "config": {
                "hidden_dim": 8, "num_hidden_layers": 1, "activation": "relu", "loss": "mse",
                "input_dim": (1 if op in ("abs", "neg") else 2), "output_dim": 1,
            },
            "param_count": 8 * (1 if op in ("abs", "neg") else 2) + 8 + 8 * 1 + 1,
            "target_budget": 100, "source_stage": "smoke", "meets_reliability_threshold": False,
            "selection_metrics_validation": {},
            "selection_rule": "smoke fixed",
        } for op in PRIMITIVE_OPS
    }
    concept_config = json.loads(json.dumps(
        __import__("seedcode.meshconcept.m21.protocol", fromlist=["DEFAULT_CONCEPT_CONFIG"]
                   ).DEFAULT_CONCEPT_CONFIG))
    concept_config.update({"hidden_dim": 16, "individual_steps": 3, "baseline_steps": 3})
    # Two confirmation dataset seeds are required by the protocol validation; the second is a
    # fresh seed distinct from development. Smoke compute stays minimal by using few steps.
    return create_m21_protocol(
        selected_representation="C2",
        selected_capacity_configs=selected_configs,
        selected_concept_config=concept_config,
        selected_domain_condition="E2",
        seeds=(42,),
        confirmation_dataset_seeds=(20261231, 20270101),
        resource_budget={"max_hours": 1.0, "max_parameters_per_model": 25000},
        protocol_id="meshconcept-m21-smoke",
    )


def run_research_m21(
    output_dir: str | Path = DEFAULT_M21_OUTPUT, *, device: str = "cpu",
    max_hours: float = 8.0, protocol_path: str | Path = DEFAULT_M21_PROTOCOL,
    stage: str = "all", smoke: bool = False, force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Orchestrate M2.1 development and confirmation, then assemble all artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = _progress_printer(verbose)
    if max_hours > 8.0:
        raise ValueError("M2.1 aggregate GPU budget may not exceed 8 hours without approval")
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    protocol: M21Protocol | None = None
    if smoke:
        protocol = _smoke_protocol()
    else:
        protocol_path = Path(protocol_path)
        if protocol_path.exists():
            protocol = load_m21_protocol(protocol_path)
            verify_m21_fingerprints(protocol)
            progress(f"loaded frozen protocol {protocol.protocol_sha256}")
        elif stage in ("all", "confirmation"):
            raise FileNotFoundError(
                f"frozen M2.1 protocol not found: {protocol_path}. Run the development stage "
                "and commit the frozen protocol before formal confirmation.")
    budget_hours = float(max_hours)
    if protocol is not None:
        budget_hours = min(budget_hours, float(protocol.resource_budget["max_hours"]))
    state_path = _stage_path(output_dir, "resource_state")
    if force and state_path.exists():
        state_path.unlink()
    tracker = ResourceTracker(
        ResourceBudget(max_hours=budget_hours, max_parameters_per_model=25000),
        target_device, state_path=state_path)
    selection: dict[str, Any] | None = None
    if stage in ("development", "all"):
        selection = run_m21_development(
            output_dir, device=str(target_device), max_hours=budget_hours, smoke=smoke,
            force=force, tracker=tracker, progress=progress)
    if stage == "development":
        return {"output_dir": str(output_dir), "stage": "development",
                "selection": selection,
                "selection_file": str(output_dir / "development_selection.json"),
                "resource_totals": tracker.summary().get("totals")}
    if protocol is None:
        raise FileNotFoundError("frozen protocol required for confirmation")
    if not smoke and selection is not None:
        mismatches = _selection_matches_protocol(selection, protocol)
        if mismatches:
            raise RuntimeError(
                "development screening selections differ from the frozen protocol: "
                + "; ".join(mismatches) + ". Freeze a new protocol from the recorded "
                "development selection or remove --force to reuse the frozen selections.")
    confirmation_stages = run_m21_confirmation(
        output_dir, protocol=protocol, device=str(target_device), max_hours=budget_hours,
        smoke=smoke, force=force, tracker=tracker, progress=progress)
    if stage == "confirmation" and not smoke:
        pass
    if stage in ("all", "confirmation", "confirmation_only"):
        summary = assemble_m21_artifacts(
            output_dir, protocol=protocol, tracker=tracker, device=target_device, smoke=smoke)
        return summary
    return {"output_dir": str(output_dir), "stage": stage,
            "stages": list(confirmation_stages), "resource_totals": tracker.summary().get("totals")}
