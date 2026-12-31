"""Integrity-checked checkpoint persistence for individual micro-models."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.contracts import (
    INPUT_CONTRACT, OUTPUT_CONTRACT, InterfaceContract, ModelRecord, utcnow,
)
from seedcode.meshconcept.model import MicroModel, build_micro_model, preserve_rng_state

CHECKPOINT_SCHEMA_VERSION = "meshconcept-checkpoint-v1"
MANIFEST_FILENAME = "manifest.json"
WEIGHTS_SAFETENSORS = "weights.safetensors"
WEIGHTS_TORCH = "weights.pt"


class CheckpointError(ValueError):
    """Base error for checkpoint problems."""


class CheckpointCorruptionError(CheckpointError):
    """Raised when checkpoint hashes or contents fail verification."""


class CheckpointIncompleteError(CheckpointError):
    """Raised when a checkpoint directory or required file is missing."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write via a same-directory temporary file, fsync and atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                        dir=str(path.parent))
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        tmp.write_bytes(data)
        with open(tmp, "r+b") as stream:
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
                              + "\n").encode("utf-8"))


def _atomic_write_with(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                        dir=str(path.parent))
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        with open(tmp, "r+b") as stream:
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over tensor names, dtypes, shapes and raw bytes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointError(f"state entry {name!r} is not a tensor")
        cpu_tensor = tensor.detach().cpu().contiguous()
        header = f"{name}|{cpu_tensor.dtype}|{tuple(cpu_tensor.shape)}|".encode("utf-8")
        digest.update(header)
        digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest()


def _safetensors():
    try:
        from safetensors.torch import load_file, save_file
    except ImportError:
        return None
    return load_file, save_file


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def _write_state_checkpoint(state: Mapping[str, torch.Tensor], directory: Path,
                            manifest_base: dict[str, Any], *, overwrite: bool) -> dict[str, Any]:
    if (directory / MANIFEST_FILENAME).exists() and not overwrite:
        raise FileExistsError(f"checkpoint already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    clean_state = {name: tensor.detach().cpu().contiguous().clone()
                   for name, tensor in sorted(state.items())}
    tensor_sha = state_dict_sha256(clean_state)
    backend = _safetensors()
    if backend is not None:
        _, save_file = backend
        weights_file = WEIGHTS_SAFETENSORS
        weights_format = "safetensors"

        def writer(tmp: Path) -> None:
            save_file(clean_state, str(tmp),
                      metadata={"format": "pt", "tensor_sha256": tensor_sha})
    else:
        weights_file = WEIGHTS_TORCH
        weights_format = "torch"

        def writer(tmp: Path) -> None:
            torch.save(clean_state, tmp)

    weights_path = directory / weights_file
    _atomic_write_with(weights_path, writer)
    other = directory / (WEIGHTS_TORCH if weights_file == WEIGHTS_SAFETENSORS
                         else WEIGHTS_SAFETENSORS)
    if other.exists():
        other.unlink()
    weights_sha = sha256_file(weights_path)
    manifest = dict(manifest_base)
    manifest.update({
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "weights_file": weights_file,
        "weights_format": weights_format,
        "weights_sha256": weights_sha,
        "tensor_sha256": tensor_sha,
        "created_at": utcnow(),
        "param_count": int(sum(t.numel() for t in clean_state.values())),
        "dtype": str(next((t.dtype for t in clean_state.values() if t.is_floating_point()),
                          torch.float32)),
    })
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    atomic_write_json(directory / MANIFEST_FILENAME, manifest)
    return manifest


def save_micro_model_checkpoint(
    model: MicroModel,
    directory: str | Path,
    *,
    model_id: str,
    version: str = "1",
    seed: int | None = None,
    capabilities: list[str] | tuple[str, ...] | None = None,
    training_history: list[dict[str, Any]] | None = None,
    evaluation_metrics: dict[str, Any] | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    metadata: dict[str, Any] | None = None,
    input_contract: InterfaceContract | None = None,
    output_contract: InterfaceContract | None = None,
    checkpoint_reference: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save one micro-model checkpoint directory with a self-hashing manifest."""
    if not isinstance(model, MicroModel):
        raise TypeError("model must be a MicroModel")
    manifest_base: dict[str, Any] = {
        "model_id": model_id,
        "version": version,
        "model_kind": "micro_model",
        "architecture": model.architecture_dict(),
        "input_contract": (input_contract or INPUT_CONTRACT).to_dict(),
        "output_contract": (output_contract or OUTPUT_CONTRACT).to_dict(),
        "capabilities": list(capabilities or []),
        "capability_source": "manual",
        "seed": seed,
        "training_history": list(training_history or []),
        "evaluation_metrics": dict(evaluation_metrics or {}),
        "tags": list(tags or []),
        "metadata": dict(metadata or {}),
        "checkpoint_reference": checkpoint_reference or f"models/{model_id}/{version}",
    }
    return _write_state_checkpoint(model.state_dict(), Path(directory), manifest_base,
                                   overwrite=overwrite)


def save_dense_checkpoint(
    model: Any,
    directory: str | Path,
    *,
    model_id: str,
    architecture: Mapping[str, Any],
    version: str = "1",
    seed: int | None = None,
    training_history: list[dict[str, Any]] | None = None,
    evaluation_metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | tuple[str, ...] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save a dense baseline (monolithic or modular) state dict with integrity metadata."""
    manifest_base: dict[str, Any] = {
        "model_id": model_id,
        "version": version,
        "model_kind": "dense_baseline",
        "architecture": dict(architecture),
        "input_contract": INPUT_CONTRACT.to_dict(),
        "output_contract": OUTPUT_CONTRACT.to_dict(),
        "capabilities": [],
        "capability_source": "manual",
        "seed": seed,
        "training_history": list(training_history or []),
        "evaluation_metrics": dict(evaluation_metrics or {}),
        "tags": list(tags or []),
        "metadata": dict(metadata or {}),
        "checkpoint_reference": f"models/{model_id}/{version}",
    }
    return _write_state_checkpoint(model.state_dict(), Path(directory), manifest_base,
                                   overwrite=overwrite)


def load_dense_checkpoint_state(directory: str | Path, *,
                                verify: bool = True) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    directory = Path(directory)
    manifest = read_manifest(directory) if verify else json.loads(
        (directory / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    if manifest.get("model_kind") != "dense_baseline":
        raise CheckpointError("checkpoint is not a dense baseline checkpoint")
    return _load_state(manifest, directory), manifest


def read_manifest(directory_or_manifest: str | Path) -> dict[str, Any]:
    path = Path(directory_or_manifest)
    manifest_path = path / MANIFEST_FILENAME if path.is_dir() else path
    if not manifest_path.exists():
        raise CheckpointIncompleteError(f"checkpoint manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointCorruptionError(f"invalid checkpoint manifest JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise CheckpointCorruptionError("checkpoint manifest must be a JSON object")
    required = {
        "schema_version", "model_id", "version", "architecture", "param_count",
        "weights_file", "weights_format", "weights_sha256", "tensor_sha256",
        "manifest_sha256",
    }
    missing = required - set(manifest)
    if missing:
        raise CheckpointCorruptionError(f"checkpoint manifest missing keys: {sorted(missing)}")
    if manifest["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointCorruptionError("unsupported checkpoint schema version")
    if not isinstance(manifest["manifest_sha256"], str):
        raise CheckpointCorruptionError("invalid manifest hash")
    if compute_manifest_sha256(manifest) != manifest["manifest_sha256"]:
        raise CheckpointCorruptionError("checkpoint manifest content hash mismatch")
    if manifest["weights_format"] not in ("safetensors", "torch"):
        raise CheckpointCorruptionError("unsupported weights format")
    expected_file = (WEIGHTS_SAFETENSORS if manifest["weights_format"] == "safetensors"
                     else WEIGHTS_TORCH)
    if manifest["weights_file"] != expected_file:
        raise CheckpointCorruptionError("weights file does not match declared format")
    return manifest


def _load_state(manifest: Mapping[str, Any], directory: Path) -> dict[str, torch.Tensor]:
    weights_path = directory / manifest["weights_file"]
    if not weights_path.exists():
        raise CheckpointIncompleteError(f"checkpoint weights missing: {weights_path}")
    if sha256_file(weights_path) != manifest["weights_sha256"]:
        raise CheckpointCorruptionError("checkpoint weights file hash mismatch")
    if manifest["weights_format"] == "safetensors":
        backend = _safetensors()
        if backend is None:
            raise CheckpointError("safetensors is required to load this checkpoint")
        load_file, _ = backend
        try:
            state = load_file(str(weights_path), device="cpu")
        except Exception as exc:
            raise CheckpointCorruptionError("corrupted safetensors weights") from exc
    else:
        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise CheckpointCorruptionError("corrupted torch weights") from exc
    if not isinstance(state, dict) or not all(
            isinstance(key, str) and torch.is_tensor(value) for key, value in state.items()):
        raise CheckpointCorruptionError("invalid checkpoint state dict")
    if state_dict_sha256(state) != manifest["tensor_sha256"]:
        raise CheckpointCorruptionError("checkpoint tensor state hash mismatch")
    return state


def verify_checkpoint(directory: str | Path, *, verify_tensors: bool = True) -> dict[str, Any]:
    directory = Path(directory)
    manifest = read_manifest(directory)
    if verify_tensors:
        _load_state(manifest, directory)
    return manifest


def load_micro_model_checkpoint(directory: str | Path, *, device: str | torch.device = "cpu",
                                verify: bool = True) -> tuple[MicroModel, dict[str, Any]]:
    """Verify hashes, reconstruct the architecture and load its state dict."""
    directory = Path(directory)
    manifest = read_manifest(directory) if verify else json.loads(
        (directory / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    state = _load_state(manifest, directory)
    architecture = MicroArchitectureConfig.from_dict(manifest["architecture"])
    with preserve_rng_state():
        model = build_micro_model(architecture, seed=None)
    expected_keys = set(model.state_dict())
    if set(state) != expected_keys:
        raise CheckpointCorruptionError("checkpoint tensor keys do not match architecture")
    model.load_state_dict(state, strict=True)
    if state_dict_sha256(model.state_dict()) != manifest["tensor_sha256"]:
        raise CheckpointCorruptionError("loaded tensor state hash mismatch")
    model.to(device=device)
    return model, manifest


def record_from_manifest(manifest: Mapping[str, Any], checkpoint: str | Path,
                         *, status: str = "registered") -> ModelRecord:
    """Build a registry ModelRecord from a verified checkpoint manifest."""
    return ModelRecord(
        model_id=manifest["model_id"],
        version=manifest["version"],
        architecture=dict(manifest["architecture"]),
        input_contract=InterfaceContract.from_dict(manifest["input_contract"]),
        output_contract=InterfaceContract.from_dict(manifest["output_contract"]),
        capabilities=list(manifest.get("capabilities", [])),
        capability_source=manifest.get("capability_source", "manual"),
        status=status,
        checkpoint=str(checkpoint),
        checkpoint_sha256=manifest["manifest_sha256"],
        tensor_sha256=manifest["tensor_sha256"],
        param_count=int(manifest["param_count"]),
        training_history=list(manifest.get("training_history", [])),
        evaluation_metrics=dict(manifest.get("evaluation_metrics", {})),
        seed=manifest.get("seed"),
        tags=list(manifest.get("tags", [])),
        metadata=dict(manifest.get("metadata", {})),
    )
