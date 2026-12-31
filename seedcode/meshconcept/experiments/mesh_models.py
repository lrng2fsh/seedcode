"""Helpers for training, checkpointing and registering individual micro-models."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.contracts import input_contract_for_arity
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, PrimitiveDataset, primitive_capability,
)
from seedcode.meshconcept.evaluator import evaluate_primitive_model
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.persistence import (
    load_micro_model_checkpoint, record_from_manifest, save_micro_model_checkpoint,
    verify_checkpoint,
)
from seedcode.meshconcept.registry import ModelRegistry
from seedcode.meshconcept.trainer import MicroModelTrainer


def mesh_training_seed(seed: int, op_name: str) -> int:
    """Deterministic per-seed, per-operation initialization/training seed."""
    return int(seed) * 1000 + PRIMITIVE_OPS.index(op_name)


def directory_size_bytes(path: str | Path) -> int:
    path = Path(path)
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def train_mesh_primitive(
    workspace: str | Path,
    *,
    seed: int,
    op_name: str,
    dataset: PrimitiveDataset,
    config: MeshConceptConfig,
    device: str | torch.device,
    checkpoint_relative: str,
    model_id: str | None = None,
    version: str = "1",
    steps: int | None = None,
) -> dict[str, Any]:
    """Train one micro-model from its own data, persist it and evaluate it."""
    workspace = Path(workspace)
    checkpoint_dir = workspace / checkpoint_relative
    train_seed = mesh_training_seed(seed, op_name)
    model = build_micro_model(config.architecture, seed=train_seed)
    train_config = config.training_config()
    trainer = MicroModelTrainer(model, train_config, device=device, seed=train_seed)
    result = trainer.train(dataset.train.x, dataset.train.y,
                           dataset.val.x, dataset.val.y, total_steps=steps)
    capability = primitive_capability(op_name)
    resolved_model_id = model_id or f"primitive.{op_name}"
    manifest = save_micro_model_checkpoint(
        model, checkpoint_dir,
        model_id=resolved_model_id,
        version=version,
        seed=train_seed,
        capabilities=[op_name],
        training_history=result.history,
        evaluation_metrics={"stage": "post_training_primitive_evaluation"},
        tags=["meshconcept", "phase1", "primitive", op_name],
        metadata={
            "operation": op_name,
            "base_seed": int(seed),
            "derived_training_seed": train_seed,
            "capability_arity": capability.arity,
            "capability_source": "manual",
            "training_steps": result.steps,
        },
        input_contract=input_contract_for_arity(capability.arity),
        checkpoint_reference=checkpoint_relative,
    )
    # Measure checkpoint loading time and evaluate the reloaded model.
    reload_start = time.perf_counter()
    reloaded, verified_manifest = load_micro_model_checkpoint(checkpoint_dir, device=device)
    load_ms = (time.perf_counter() - reload_start) * 1000.0
    assert verified_manifest["manifest_sha256"] == manifest["manifest_sha256"]
    evaluation = evaluate_primitive_model(reloaded, dataset, device=device)
    manifest = save_micro_model_checkpoint(
        model, checkpoint_dir, model_id=resolved_model_id, version=version,
        seed=train_seed, capabilities=[op_name], training_history=result.history,
        evaluation_metrics=evaluation, tags=["meshconcept", "phase1", "primitive", op_name],
        metadata=manifest["metadata"], checkpoint_reference=checkpoint_relative,
        input_contract=input_contract_for_arity(capability.arity), overwrite=True,
    )
    verification = verify_checkpoint(checkpoint_dir, verify_tensors=True)
    assert verification["manifest_sha256"] == manifest["manifest_sha256"]
    return {
        "op": op_name,
        "model_id": resolved_model_id,
        "version": version,
        "checkpoint_relative": checkpoint_relative,
        "checkpoint_dir": str(checkpoint_dir),
        "training_seed": train_seed,
        "training": result.to_dict(),
        "evaluation": evaluation,
        "manifest": manifest,
        "manifest_sha256": manifest["manifest_sha256"],
        "tensor_sha256": manifest["tensor_sha256"],
        "weights_sha256": manifest["weights_sha256"],
        "checkpoint_size_bytes": directory_size_bytes(checkpoint_dir),
        "checkpoint_load_ms": load_ms,
    }


def register_checkpoint(registry: ModelRegistry, checkpoint_relative: str,
                        manifest: Mapping[str, Any], *, replace: bool = False):
    """Register a saved checkpoint in a registry using a workspace-relative path."""
    record = record_from_manifest(manifest, checkpoint_relative, status="registered")
    return registry.register(record, replace=replace)


def train_registered_mesh_models(
    workspace: str | Path,
    registry: ModelRegistry,
    *,
    seed: int,
    op_names: Sequence[str],
    datasets: Mapping[str, PrimitiveDataset],
    config: MeshConceptConfig,
    device: str | torch.device,
    checkpoint_prefix: str,
    steps: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Train/register several micro-models; each sees only its own operation data."""
    results: dict[str, dict[str, Any]] = {}
    for op_name in op_names:
        checkpoint_relative = f"{checkpoint_prefix}/{op_name}/v1"
        result = train_mesh_primitive(
            workspace, seed=seed, op_name=op_name, dataset=datasets[op_name],
            config=config, device=device, checkpoint_relative=checkpoint_relative,
            steps=steps,
        )
        register_checkpoint(registry, checkpoint_relative, result["manifest"])
        results[op_name] = result
    return results
