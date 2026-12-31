"""Basic continual-learning knowledge-retention experiment (five old + five new ops)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from seedcode.meshconcept.baselines.monolithic import build_dense_baseline
from seedcode.meshconcept.baselines.training import (
    evaluate_dense_primitive_model, evaluate_dense_suite,
    train_dense_primitive_stage,
)
from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.contracts import VECTOR8_SCHEMA_ID
from seedcode.meshconcept.datasets.arithmetic import PrimitiveDataset
from seedcode.meshconcept.datasets.expressions import ExpressionSuite
from seedcode.meshconcept.evaluator import evaluate_mesh_suite, evaluate_primitive_model
from seedcode.meshconcept.experiments.mesh_models import (
    directory_size_bytes, train_registered_mesh_models,
)
from seedcode.meshconcept.mesh import Mesh
from seedcode.meshconcept.persistence import (
    load_dense_checkpoint_state, save_dense_checkpoint, sha256_file, verify_checkpoint,
)
from seedcode.meshconcept.registry import JsonRegistryStore, ModelRegistry
from seedcode.meshconcept.router import OracleRouter


def _primitive_subset(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "test": dict(evaluation["test"]),
        "extrapolation": dict(evaluation["extrapolation"]),
        "generalization_gap": float(evaluation["generalization_gap"]),
    }


def _retention_ratios(old_before: Mapping[str, Mapping[str, Any]],
                      old_after: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, float | None],
                                                                             float | None]:
    per_op: dict[str, float | None] = {}
    for op_name in old_before:
        before = float(old_before[op_name]["test"]["exact_match_accuracy"])
        after = float(old_after[op_name]["test"]["exact_match_accuracy"])
        per_op[op_name] = None if before == 0.0 else after / before
    values = list(per_op.values())
    system = None if any(value is None for value in values) else float(sum(values) / len(values))
    return per_op, system


def _sum_training_cost(stages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "total_steps": int(sum(int(stage.get("steps", 0)) for stage in stages)),
        "total_examples_seen": int(sum(int(stage.get("examples_seen", 0)) for stage in stages)),
        "new_examples_seen": int(sum(int(stage.get("new_examples_seen", 0)) for stage in stages)),
        "total_train_seconds": float(sum(float(stage.get("train_seconds", 0.0))
                                         for stage in stages)),
        "estimated_training_flops": float(sum(float(stage.get("estimated_training_flops", 0.0))
                                              for stage in stages)),
    }


def _run_mesh_retention(
    workspace: Path, *, seed: int, datasets: Mapping[str, PrimitiveDataset],
    suites: Mapping[str, ExpressionSuite], config: MeshConceptConfig,
    device: str | torch.device,
) -> dict[str, Any]:
    old_ops = list(config.retention_old_ops)
    new_ops = list(config.retention_new_ops)
    all_ops = old_ops + new_ops
    registry = ModelRegistry(JsonRegistryStore(workspace / f"registry_retention_seed{seed}.json"))
    prefix = f"models/seed{seed}/retention/mesh"

    old_results = train_registered_mesh_models(
        workspace, registry, seed=seed, op_names=old_ops, datasets=datasets,
        config=config, device=device, checkpoint_prefix=prefix)
    parameters_before = registry.total_parameter_count()
    old_hashes_before: dict[str, dict[str, str]] = {}
    for op_name in old_ops:
        result = old_results[op_name]
        checkpoint_dir = Path(result["checkpoint_dir"])
        weights_file = checkpoint_dir / result["manifest"]["weights_file"]
        old_hashes_before[op_name] = {
            "manifest_sha256": result["manifest_sha256"],
            "tensor_sha256": result["tensor_sha256"],
            "weights_sha256": result["weights_sha256"],
            "weights_file_sha256": sha256_file(weights_file),
        }
    old_before = {op: _primitive_subset(old_results[op]["evaluation"]) for op in old_ops}

    new_results = train_registered_mesh_models(
        workspace, registry, seed=seed, op_names=new_ops, datasets=datasets,
        config=config, device=device, checkpoint_prefix=prefix)
    parameters_after = registry.total_parameter_count()

    # Verify frozen old checkpoint bytes and manifests after new training.
    old_hashes_after: dict[str, dict[str, str]] = {}
    old_checkpoint_unchanged = True
    for op_name in old_ops:
        result = old_results[op_name]
        checkpoint_dir = Path(result["checkpoint_dir"])
        manifest = verify_checkpoint(checkpoint_dir, verify_tensors=True)
        weights_file = checkpoint_dir / manifest["weights_file"]
        after = {
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": manifest["tensor_sha256"],
            "weights_sha256": manifest["weights_sha256"],
            "weights_file_sha256": sha256_file(weights_file),
        }
        old_hashes_after[op_name] = after
        old_checkpoint_unchanged = old_checkpoint_unchanged and (after == old_hashes_before[op_name])

    # Re-evaluate the original capabilities from the frozen checkpoints.
    old_after: dict[str, dict[str, Any]] = {}
    max_degradation = 0.0
    for op_name in old_ops:
        model = registry.load(f"primitive.{op_name}", device=device)
        evaluation = evaluate_primitive_model(model, datasets[op_name], device=device)
        old_after[op_name] = _primitive_subset(evaluation)
        max_degradation = max(
            max_degradation,
            float(old_before[op_name]["test"]["exact_match_accuracy"])
            - float(old_after[op_name]["test"]["exact_match_accuracy"]),
            float(old_before[op_name]["extrapolation"]["exact_match_accuracy"])
            - float(old_after[op_name]["extrapolation"]["exact_match_accuracy"]),
            abs(float(old_before[op_name]["test"]["mae"]) - float(old_after[op_name]["test"]["mae"])),
        )
    new_after = {op: _primitive_subset(new_results[op]["evaluation"]) for op in new_ops}
    per_op_retention, system_retention = _retention_ratios(old_before, old_after)

    model_ids = {op: f"primitive.{op}" for op in all_ops}
    mesh = Mesh(registry, device=str(device))
    combined = evaluate_mesh_suite(mesh, suites["retention_combined"], model_ids)
    combined.pop("example_traces", None)

    # Routing / interface compatibility after adding new models.
    routing_ok = True
    interface_ok = True
    try:
        router = OracleRouter(registry, assignments=model_ids)
        for op_name in all_ops:
            record = registry.get(model_ids[op_name])
            routing_ok = routing_ok and router.select(op_name) == model_ids[op_name]
            interface_ok = interface_ok and (
                record.input_contract.schema_id == VECTOR8_SCHEMA_ID
                and record.output_contract.schema_id == VECTOR8_SCHEMA_ID)
        old_discoverable = all(
            model_ids[op] in [record.model_id for record in registry.discover(capability=op)]
            for op in old_ops)
        new_discoverable = all(
            model_ids[op] in [record.model_id for record in registry.discover(capability=op)]
            for op in new_ops)
    except Exception:
        old_discoverable = new_discoverable = False
        routing_ok = interface_ok = False

    stage_costs = [old_results[op]["training"] for op in old_ops]
    new_costs = [new_results[op]["training"] for op in new_ops]
    return {
        "arm": "mesh",
        "seed": int(seed),
        "parameters": {
            "before": int(parameters_before),
            "after": int(parameters_after),
            "growth": int(parameters_after - parameters_before),
            "active_per_call": int(old_results[old_ops[0]]["manifest"]["param_count"]),
        },
        "old_ops_before": old_before,
        "old_ops_after": old_after,
        "new_ops": new_after,
        "old_capability_retention": system_retention,
        "old_capability_retention_by_op": per_op_retention,
        "retention_combined_exact_match": float(
            combined["metrics"]["exact_match_accuracy"]),
        "retention_combined_mae": float(combined["metrics"]["mae"]),
        "retention_combined": combined,
        "frozen_checkpoints_unchanged": bool(old_checkpoint_unchanged),
        "old_checkpoint_hashes": {"before": old_hashes_before, "after": old_hashes_after},
        "old_weights_modified": not bool(old_checkpoint_unchanged),
        "isolated_performance_unchanged": bool(max_degradation <= 1e-12),
        "isolated_degradation_max_abs": float(max_degradation),
        "routing_compatible": bool(routing_ok),
        "interface_compatible": bool(interface_ok),
        "old_models_discoverable": bool(old_discoverable),
        "new_models_discoverable": bool(new_discoverable),
        "training_cost": {
            "old_stage": _sum_training_cost(stage_costs),
            "new_stage": _sum_training_cost(new_costs),
            "total": _sum_training_cost(stage_costs + new_costs),
        },
        "old_stage_training": {op: old_results[op]["training"] for op in old_ops},
        "new_stage_training": {op: new_results[op]["training"] for op in new_ops},
        "checkpoint_load_ms_mean": float(
            (sum(old_results[op]["checkpoint_load_ms"] for op in old_ops)
             + sum(new_results[op]["checkpoint_load_ms"] for op in new_ops))
            / len(all_ops)),
        "registry_parameter_accounting": registry.parameter_accounting(),
        "total_parameters": int(parameters_after),
        "active_parameters_per_call": int(old_results[old_ops[0]]["manifest"]["param_count"]),
    }


def _probe_all_ops(model, datasets: Mapping[str, PrimitiveDataset], device: torch.device,
                   op_names: Sequence[str]) -> bool:
    try:
        with torch.inference_mode():
            for op_name in op_names:
                x = datasets[op_name].test.x[:8].to(device)
                # Use the model's own public op-call interface to verify all ten heads/ids.
                a = x[:, 0]
                b = x[:, 1]
                from seedcode.meshconcept.datasets.arithmetic import op_spec
                b_arg = b if op_spec(op_name).arity == 2 else None
                out = model.call_op(op_name, a, b_arg)
                if out.shape[0] != a.shape[0] or not bool(torch.isfinite(out).all()):
                    return False
        return True
    except Exception:
        return False


def _run_dense_retention_arm(
    workspace: Path, *, kind: str, arm_name: str, seed: int,
    datasets: Mapping[str, PrimitiveDataset], suites: Mapping[str, ExpressionSuite],
    config: MeshConceptConfig, device: str | torch.device,
    multiplier: int, replay: bool,
) -> dict[str, Any]:
    target_device = torch.device(device)
    old_ops = list(config.retention_old_ops)
    new_ops = list(config.retention_new_ops)
    all_ops = old_ops + new_ops
    train_config = config.training_config()
    model = build_dense_baseline(kind, seed=seed, device=target_device)
    old_steps = config.steps * multiplier
    new_steps = config.steps * multiplier

    stage1 = train_dense_primitive_stage(
        model, datasets, op_names=old_ops, train_config=train_config, seed=seed,
        device=target_device, steps=old_steps, rng_salt=0)
    stage1_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    stage1_dir = workspace / f"models/seed{seed}/retention/{arm_name}/stage1/v1"
    stage1_manifest = save_dense_checkpoint(
        model, stage1_dir, model_id=f"retention.{arm_name}.stage1", architecture=model.architecture_dict(),
        seed=seed, training_history=stage1["history"],
        metadata={"stage": "old_capabilities", "op_names": old_ops, "arm": arm_name},
        tags=["meshconcept", "phase1", "retention", arm_name, "stage1"])
    stage1_hashes_before = {
        "manifest_sha256": stage1_manifest["manifest_sha256"],
        "weights_sha256": stage1_manifest["weights_sha256"],
        "weights_file_sha256": sha256_file(stage1_dir / stage1_manifest["weights_file"]),
    }
    old_before_full = evaluate_dense_primitive_model(
        model, datasets, op_names=old_ops, device=target_device)
    old_before = {op: _primitive_subset(old_before_full[op]) for op in old_ops}

    stage2 = train_dense_primitive_stage(
        model, datasets, op_names=new_ops, train_config=train_config, seed=seed,
        device=target_device, steps=new_steps,
        replay_op_names=old_ops if replay else None,
        initial_state=stage1_state, rng_salt=1)
    stage2_dir = workspace / f"models/seed{seed}/retention/{arm_name}/stage2/v1"
    stage2_manifest = save_dense_checkpoint(
        model, stage2_dir, model_id=f"retention.{arm_name}.stage2",
        architecture=model.architecture_dict(), seed=seed,
        training_history=stage2["history"],
        metadata={"stage": "after_new_capabilities", "new_op_names": new_ops,
                  "replay": replay, "replay_op_names": old_ops if replay else [],
                  "arm": arm_name},
        tags=["meshconcept", "phase1", "retention", arm_name, "stage2"])
    load_start = time.perf_counter()
    _, stage2_verified = load_dense_checkpoint_state(stage2_dir)
    stage2_load_ms = (time.perf_counter() - load_start) * 1000.0
    assert stage2_verified["manifest_sha256"] == stage2_manifest["manifest_sha256"]
    stage1_manifest_after = verify_checkpoint(stage1_dir)
    stage1_hashes_after = {
        "manifest_sha256": stage1_manifest_after["manifest_sha256"],
        "weights_sha256": stage1_manifest_after["weights_sha256"],
        "weights_file_sha256": sha256_file(stage1_dir / stage1_manifest_after["weights_file"]),
    }

    old_after_full = evaluate_dense_primitive_model(
        model, datasets, op_names=old_ops, device=target_device)
    new_after_full = evaluate_dense_primitive_model(
        model, datasets, op_names=new_ops, device=target_device)
    old_after = {op: _primitive_subset(old_after_full[op]) for op in old_ops}
    new_after = {op: _primitive_subset(new_after_full[op]) for op in new_ops}
    per_op_retention, system_retention = _retention_ratios(old_before, old_after)
    combined = evaluate_dense_suite(model, suites["retention_combined"], device=target_device)

    stage2_state_hash = stage2["state_sha256"]
    old_weights_modified = stage1["state_sha256"] != stage2_state_hash
    probe_ok = _probe_all_ops(model, datasets, target_device, all_ops)
    cost = _sum_training_cost([stage1, stage2])
    checkpoint_size = directory_size_bytes(stage1_dir) + directory_size_bytes(stage2_dir)
    return {
        "arm": arm_name,
        "seed": int(seed),
        "kind": kind,
        "parameters": {
            "before": int(model.param_count()),
            "after": int(model.param_count()),
            "growth": 0,
            "active_per_call": int(model.active_parameter_count_per_call()),
        },
        "old_ops_before": old_before,
        "old_ops_after": old_after,
        "new_ops": new_after,
        "old_capability_retention": system_retention,
        "old_capability_retention_by_op": per_op_retention,
        "retention_combined_exact_match": float(combined["metrics"]["exact_match_accuracy"]),
        "retention_combined_mae": float(combined["metrics"]["mae"]),
        "retention_combined": combined,
        "frozen_checkpoints_unchanged": False,
        "old_checkpoint_hashes": {
            "before": stage1_hashes_before, "after": stage1_hashes_after,
            "stage1_checkpoint_files_unchanged": stage1_hashes_before == stage1_hashes_after,
            "stage1_state_sha256": stage1["state_sha256"],
            "stage2_state_sha256": stage2_state_hash,
        },
        "old_weights_modified": bool(old_weights_modified),
        "isolated_performance_unchanged": None,
        "isolated_degradation_max_abs": None,
        "routing_compatible": bool(probe_ok),
        "interface_compatible": True,
        "old_models_discoverable": None,
        "new_models_discoverable": None,
        "training_cost": {
            "old_stage": _sum_training_cost([stage1]),
            "new_stage": _sum_training_cost([stage2]),
            "total": cost,
            "new_stage_replay": bool(replay),
            "matched_examples_multiplier": int(multiplier),
        },
        "stage1_training": stage1,
        "stage2_training": stage2,
        "checkpoints": {
            "stage1": {"manifest_sha256": stage1_manifest["manifest_sha256"],
                       "checkpoint_size_bytes": directory_size_bytes(stage1_dir)},
            "stage2": {"manifest_sha256": stage2_manifest["manifest_sha256"],
                       "checkpoint_size_bytes": directory_size_bytes(stage2_dir),
                       "checkpoint_load_ms": stage2_load_ms},
        },
        "checkpoint_size_bytes": checkpoint_size,
        "total_parameters": int(model.param_count()),
        "active_parameters_per_call": int(model.active_parameter_count_per_call()),
    }


def run_retention_seed(
    workspace: str | Path, *, seed: int,
    datasets: Mapping[str, PrimitiveDataset], suites: Mapping[str, ExpressionSuite],
    config: MeshConceptConfig, device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run the full retention comparison for one seed."""
    workspace = Path(workspace)
    target_device = torch.device(device)
    arms: dict[str, dict[str, Any]] = {}
    arms["mesh"] = _run_mesh_retention(
        workspace, seed=seed, datasets=datasets, suites=suites,
        config=config, device=target_device)
    multiplier = max(len(config.retention_old_ops), 1)
    arms["monolithic_sequential"] = _run_dense_retention_arm(
        workspace, kind="monolithic", arm_name="monolithic_sequential", seed=seed,
        datasets=datasets, suites=suites, config=config, device=target_device,
        multiplier=1, replay=False)
    arms["monolithic_replay"] = _run_dense_retention_arm(
        workspace, kind="monolithic", arm_name="monolithic_replay", seed=seed,
        datasets=datasets, suites=suites, config=config, device=target_device,
        multiplier=1, replay=True)
    arms["monolithic_sequential_matched_examples"] = _run_dense_retention_arm(
        workspace, kind="monolithic",
        arm_name="monolithic_sequential_matched_examples", seed=seed,
        datasets=datasets, suites=suites, config=config, device=target_device,
        multiplier=multiplier, replay=False)
    arms["monolithic_replay_matched_examples"] = _run_dense_retention_arm(
        workspace, kind="monolithic",
        arm_name="monolithic_replay_matched_examples", seed=seed,
        datasets=datasets, suites=suites, config=config, device=target_device,
        multiplier=multiplier, replay=True)
    return {"seed": int(seed), "arms": arms}
