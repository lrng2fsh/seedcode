"""Fixed-topology training intervals for adaptive graph models (M3 + review fixes).

Topology is fixed inside an interval.  At interval boundaries the optimizer is
rebuilt transactionally: AdamW moments and step are migrated only for unchanged
stable parameter IDs with matching shape/dtype, while new parameters start with
fresh state.  If any operation in a multi-operation boundary fails, the model,
optimizer, growth records, boundary state and optional GraphArtifactStore active
pointer are preserved.

Scheduled boundary mutations and manual boundary mutations have deterministic
order: all scheduled operations at a boundary run first (in configured order),
then any manual operation in the same transaction; scheduled operations run
exactly once.  Trainer checkpoints use immutable version directories plus an
atomic active pointer, with explicit recovery and dataset/tokenizer/split/batch
source fingerprint verification.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from seedcode.neural_graph.budgets import (
    BudgetExceededError, ResourceBudget, ResourceMonitor,
)
from seedcode.neural_graph.morphism import (
    MorphismRecord, state_dict_sha256, tensor_sha256,
)
from seedcode.neural_graph.mutation import (
    SUPPORTED_OPERATIONS, apply_morphism, apply_random_growth,
)
from seedcode.neural_graph.optimizer_state import rebuild_adamw_optimizer
from seedcode.neural_graph.persistence import (
    ArtifactCorruptionError, ArtifactIncompleteError, _atomic_write, _atomic_write_json,
    _sha256_file, compute_manifest_sha256, detect_implementation_commit, load_artifact,
    preserve_rng_state, read_manifest, save_model_artifact, verify_artifact,
)
from seedcode.neural_graph.schema import canonical_json

TRAINER_STATE_SCHEMA_VERSION = "adaptive-neural-graph-trainer-state-v2"
TRAINER_CHECKPOINT_SCHEMA_VERSION = "adaptive-neural-graph-trainer-checkpoint-v2"
TRAINER_CHECKPOINT_POINTER_SCHEMA_VERSION = "adaptive-neural-graph-trainer-active-v1"
CHECKPOINT_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
FINGERPRINT_KEYS = ("dataset", "tokenizer", "split", "batch_source")
REQUIRED_TRAINER_MANIFEST_KEYS = frozenset({
    "schema_version", "checkpoint_version_id", "model_version_id",
    "model_manifest_sha256", "trainer_state_sha256", "global_step",
    "data_position", "total_steps", "interval_steps", "fingerprints",
    "manifest_sha256",
})
REQUIRED_POINTER_KEYS = frozenset({
    "schema_version", "checkpoint_version_id", "manifest_sha256",
})


class StructuralChangeError(ValueError):
    """Raised when a structural change is attempted outside an interval boundary."""


@dataclass(frozen=True)
class GlobalStepScheduler:
    """LR schedule defined purely by global step (so progress survives rebuilds)."""

    total_steps: int
    lr: float
    warmup_steps: int = 0
    min_lr: float = 0.0

    def lr_at(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be non-negative")
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.lr * step / max(self.warmup_steps, 1)
        if self.total_steps <= self.warmup_steps:
            return self.lr
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (
            1.0 + math.cos(math.pi * progress))

    def state_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "lr": self.lr,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
        }


@dataclass(frozen=True)
class GraphTrainingConfig:
    total_steps: int
    interval_steps: int
    lr: float = 1e-3
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    warmup_steps: int = 0
    min_lr: float = 0.0
    device: str = "cpu"
    seed: int | None = None
    reset_optimizer_on_growth: bool = False
    tokenizer_sha256: str = "unspecified"
    dataset_sha256: str = "unspecified"
    split_sha256: str = "unspecified"
    batch_source_fingerprint: str | None = None
    budget: ResourceBudget = field(default_factory=ResourceBudget)
    growth_schedule: tuple[tuple[int, tuple[dict[str, Any], ...]], ...] = field(default_factory=tuple)

    def __post_init__(self):
        if isinstance(self.total_steps, bool) or not isinstance(self.total_steps, int) or self.total_steps < 1:
            raise ValueError("total_steps must be a positive integer")
        if (isinstance(self.interval_steps, bool) or not isinstance(self.interval_steps, int)
                or self.interval_steps < 1):
            raise ValueError("interval_steps must be a positive integer")
        if (isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int)
                or self.warmup_steps < 0):
            raise ValueError("warmup_steps must be a non-negative integer")
        if self.lr <= 0 or self.min_lr < 0 or self.min_lr > self.lr:
            raise ValueError("Invalid learning rate configuration")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda or auto")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError("seed must be an integer or None")
        for name in ("tokenizer_sha256", "dataset_sha256", "split_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.batch_source_fingerprint is not None and (
                not isinstance(self.batch_source_fingerprint, str)
                or not self.batch_source_fingerprint):
            raise ValueError("batch_source_fingerprint must be a non-empty string or None")
        budget = self.budget
        if isinstance(budget, Mapping):
            budget = ResourceBudget.from_dict(dict(budget))
        if not isinstance(budget, ResourceBudget):
            raise TypeError("budget must be a ResourceBudget")
        object.__setattr__(self, "budget", budget)
        betas = tuple(float(value) for value in self.betas)
        if len(betas) != 2:
            raise ValueError("betas must contain two values")
        object.__setattr__(self, "betas", betas)

        raw = self.growth_schedule
        if isinstance(raw, Mapping):
            items = list(raw.items())
        elif isinstance(raw, (tuple, list)):
            items = list(raw)
        else:
            raise ValueError("growth_schedule must be a mapping or sequence of pairs")
        normalized: list[tuple[int, tuple[dict[str, Any], ...]]] = []
        seen_boundaries: set[int] = set()
        for boundary, ops in items:
            if isinstance(boundary, bool) or not isinstance(boundary, int) or boundary <= 0:
                raise ValueError("growth boundary must be a positive integer")
            if boundary % self.interval_steps != 0:
                raise ValueError("Structural changes are only allowed at interval boundaries")
            if boundary >= self.total_steps:
                raise ValueError("growth boundary must be before total_steps")
            if boundary in seen_boundaries:
                raise ValueError(f"Duplicate growth boundary: {boundary}")
            seen_boundaries.add(boundary)
            if isinstance(ops, Mapping):
                op_list = (ops,)
            elif isinstance(ops, (tuple, list)):
                op_list = tuple(ops)
            else:
                raise ValueError("growth boundary operations must be mappings or sequences")
            clean_ops = []
            for op in op_list:
                if not isinstance(op, Mapping):
                    raise ValueError("growth operation must be a mapping")
                op_dict = dict(op)
                if "operation" not in op_dict or "edge_id" not in op_dict:
                    raise ValueError("growth operation requires operation and edge_id")
                if op_dict.get("initialization", "preserving") not in ("preserving", "random"):
                    raise ValueError("growth initialization must be preserving or random")
                canonical_json(op_dict)
                clean_ops.append(op_dict)
            normalized.append((boundary, tuple(clean_ops)))
        object.__setattr__(self, "growth_schedule", tuple(sorted(normalized)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "interval_steps": self.interval_steps,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "betas": list(self.betas),
            "eps": self.eps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "device": self.device,
            "seed": self.seed,
            "reset_optimizer_on_growth": self.reset_optimizer_on_growth,
            "tokenizer_sha256": self.tokenizer_sha256,
            "dataset_sha256": self.dataset_sha256,
            "split_sha256": self.split_sha256,
            "batch_source_fingerprint": self.batch_source_fingerprint,
            "budget": self.budget.to_dict(),
            "growth_schedule": [
                [boundary, [dict(op) for op in ops]]
                for boundary, ops in self.growth_schedule
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GraphTrainingConfig":
        schedule = tuple(
            (int(pair[0]), tuple(dict(op) for op in pair[1]))
            for pair in data.get("growth_schedule", ())
        )
        return cls(
            total_steps=data["total_steps"],
            interval_steps=data["interval_steps"],
            lr=data.get("lr", 1e-3),
            weight_decay=data.get("weight_decay", 0.0),
            betas=tuple(data.get("betas", (0.9, 0.999))),
            eps=data.get("eps", 1e-8),
            warmup_steps=data.get("warmup_steps", 0),
            min_lr=data.get("min_lr", 0.0),
            device=data.get("device", "cpu"),
            seed=data.get("seed"),
            reset_optimizer_on_growth=data.get("reset_optimizer_on_growth", False),
            tokenizer_sha256=data.get("tokenizer_sha256", "unspecified"),
            dataset_sha256=data.get("dataset_sha256", "unspecified"),
            split_sha256=data.get("split_sha256", "unspecified"),
            batch_source_fingerprint=data.get("batch_source_fingerprint"),
            budget=ResourceBudget.from_dict(data.get("budget")),
            growth_schedule=schedule,
        )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def fingerprint_batch_source(batch_source) -> str:
    """Deterministic fingerprint of a batch source (sequence, callable or provider)."""
    for attr in ("fingerprint_sha256", "fingerprint"):
        value = getattr(batch_source, attr, None)
        if value is None:
            continue
        if callable(value):
            value = value()
        if isinstance(value, str):
            if re.fullmatch(r"[0-9a-f]{64}", value):
                return value
            return hashlib.sha256(value.encode("utf-8")).hexdigest()
        return _canonical_hash(value)
    if isinstance(batch_source, (list, tuple)):
        digest = hashlib.sha256()
        digest.update(f"sequence:{len(batch_source)}".encode("utf-8"))
        for index, batch in enumerate(batch_source):
            if (not isinstance(batch, (tuple, list)) or len(batch) != 2
                    or not all(torch.is_tensor(item) for item in batch)):
                raise TypeError("Batch source items must be (tensor, tensor) pairs")
            digest.update(f"|{index}|".encode("utf-8"))
            for tensor in batch:
                digest.update(
                    f"{tuple(tensor.shape)}|{tensor.dtype}|{tensor_sha256(tensor)}".encode("utf-8"))
        return digest.hexdigest()
    if callable(batch_source):
        code = getattr(batch_source, "__code__", None)
        payload = {
            "type": f"{type(batch_source).__module__}.{type(batch_source).__qualname__}",
            "module": getattr(batch_source, "__module__", None),
            "qualname": getattr(batch_source, "__qualname__", None),
        }
        if code is not None:
            payload["code_sha256"] = hashlib.sha256(code.co_code).hexdigest()
            defaults = getattr(batch_source, "__defaults__", None)
            if defaults is not None:
                payload["defaults_repr"] = repr(defaults)
        return _canonical_hash(payload)
    payload = {"type": f"{type(batch_source).__module__}.{type(batch_source).__qualname__}"}
    if hasattr(batch_source, "__dict__"):
        try:
            canonical_json(batch_source.__dict__)
            payload["state"] = batch_source.__dict__
        except Exception:
            pass
    return _canonical_hash(payload)


def _trainer_manifest_sha(manifest: Mapping[str, Any]) -> str:
    return compute_manifest_sha256(manifest)


def _write_checkpoint_pointer(root: Path, manifest: Mapping[str, Any]) -> None:
    pointer = {
        "schema_version": TRAINER_CHECKPOINT_POINTER_SCHEMA_VERSION,
        "checkpoint_version_id": manifest["checkpoint_version_id"],
        "manifest_sha256": manifest["manifest_sha256"],
    }
    _atomic_write_json(root / "active.json", pointer)


def _validate_checkpoint_version_id(value: str) -> str:
    if (not isinstance(value, str) or not CHECKPOINT_VERSION_RE.fullmatch(value)
            or ".." in value):
        raise ValueError(f"Invalid checkpoint version id: {value!r}")
    return value


def _checkpoint_versions_dir(root: Path) -> Path:
    return root / "versions"


def _read_trainer_manifest(version_dir: Path) -> dict[str, Any]:
    manifest_path = version_dir / "trainer_manifest.json"
    if not manifest_path.exists():
        raise ArtifactIncompleteError(f"Trainer manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactCorruptionError("Invalid trainer manifest JSON") from exc
    if not isinstance(manifest, dict) or set(manifest) != REQUIRED_TRAINER_MANIFEST_KEYS:
        raise ArtifactCorruptionError("Trainer manifest keys mismatch")
    if manifest["schema_version"] != TRAINER_CHECKPOINT_SCHEMA_VERSION:
        raise ArtifactCorruptionError("Unsupported trainer checkpoint schema")
    if not isinstance(manifest["manifest_sha256"], str):
        raise ArtifactCorruptionError("Invalid trainer manifest hash")
    if _trainer_manifest_sha(manifest) != manifest["manifest_sha256"]:
        raise ArtifactCorruptionError("Trainer manifest hash mismatch")
    _validate_checkpoint_version_id(manifest["checkpoint_version_id"])
    if manifest["checkpoint_version_id"] != version_dir.name:
        raise ArtifactCorruptionError("Trainer manifest version id mismatch")
    return manifest


def _read_checkpoint_pointer(root: Path) -> tuple[str, dict[str, Any]] | None:
    pointer_path = root / "active.json"
    if not pointer_path.exists():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactCorruptionError("Invalid trainer active pointer JSON") from exc
    if not isinstance(pointer, dict) or set(pointer) != REQUIRED_POINTER_KEYS:
        raise ArtifactCorruptionError("Invalid trainer active pointer")
    if pointer["schema_version"] != TRAINER_CHECKPOINT_POINTER_SCHEMA_VERSION:
        raise ArtifactCorruptionError("Unsupported trainer active pointer schema")
    version_id = _validate_checkpoint_version_id(pointer["checkpoint_version_id"])
    version_dir = _checkpoint_versions_dir(root) / version_id
    manifest = _read_trainer_manifest(version_dir)
    if manifest["manifest_sha256"] != pointer["manifest_sha256"]:
        raise ArtifactCorruptionError("Trainer active pointer manifest hash mismatch")
    return version_id, manifest


def _verify_checkpoint_version(version_dir: Path) -> dict[str, Any]:
    manifest = _read_trainer_manifest(version_dir)
    model_dir = version_dir / "model"
    model_manifest = verify_artifact(model_dir, verify_tensors=True)
    if model_manifest["version_id"] != manifest["model_version_id"]:
        raise ArtifactCorruptionError("Trainer model version mismatch")
    if model_manifest["manifest_sha256"] != manifest["model_manifest_sha256"]:
        raise ArtifactCorruptionError("Trainer model manifest hash mismatch")
    state_path = version_dir / "trainer_state.pt"
    if not state_path.exists():
        raise ArtifactIncompleteError("Trainer state missing")
    if _sha256_file(state_path) != manifest["trainer_state_sha256"]:
        raise ArtifactCorruptionError("Trainer state hash mismatch")
    return manifest


def recover_trainer_checkpoint(path: str | Path) -> dict[str, Any]:
    """Explicit recovery: select the latest complete checkpoint version and fix pointer."""
    root = Path(path)
    versions_dir = _checkpoint_versions_dir(root)
    if not versions_dir.exists():
        raise ArtifactIncompleteError("No trainer checkpoint versions directory")
    candidates = []
    for entry in sorted(versions_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            manifest = _verify_checkpoint_version(entry)
        except Exception:
            continue
        candidates.append((int(manifest["global_step"]), manifest["checkpoint_version_id"], manifest))
    if not candidates:
        raise ArtifactIncompleteError("No complete trainer checkpoint version found")
    candidates.sort(key=lambda item: (item[0], item[1]))
    manifest = candidates[-1][2]
    _write_checkpoint_pointer(root, manifest)
    return manifest


class GraphIntervalTrainer:
    """Train one GraphCodeModel with fixed topology per interval and boundary rebuilds."""

    def __init__(self, model, batch_source, config: GraphTrainingConfig, *,
                 artifact_store=None, seed_rng: bool = True):
        from seedcode.neural_graph.model import GraphCodeModel

        if not isinstance(model, GraphCodeModel):
            raise TypeError("model must be a GraphCodeModel")
        if not isinstance(config, GraphTrainingConfig):
            raise TypeError("config must be a GraphTrainingConfig")
        self.model = model
        self.batch_source = batch_source
        self.config = config
        self.artifact_store = artifact_store
        self.device = _resolve_device(config.device)
        self.model.to(device=self.device)
        self.scheduler = GlobalStepScheduler(
            total_steps=config.total_steps, lr=config.lr,
            warmup_steps=config.warmup_steps, min_lr=config.min_lr)
        if seed_rng and config.seed is not None:
            torch.manual_seed(config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(config.seed)
        self._batch_source_fingerprint = fingerprint_batch_source(batch_source)
        if (config.batch_source_fingerprint is not None
                and config.batch_source_fingerprint != self._batch_source_fingerprint):
            raise ValueError("batch_source fingerprint does not match config")
        self.monitor = ResourceMonitor(config.budget)
        self._disk_paths = [artifact_store.root] if artifact_store is not None else []
        self.optimizer = self._build_optimizer()
        self.global_step = 0
        self.data_position = 0
        self.losses: list[float] = []
        self.lr_history: list[float] = []
        self.processed_boundaries: set[int] = set()
        self.boundary_history: list[dict[str, Any]] = []
        self.growth_records: list[MorphismRecord] = []
        self.initial_artifact_manifest: dict[str, Any] | None = None
        self._set_lr(self.scheduler.lr_at(0))
        self.monitor.check(model=self.model, paths=self._disk_paths, device=self.device)
        if artifact_store is not None:
            if artifact_store.active_version() is None:
                self.initial_artifact_manifest = artifact_store.commit(
                    self.model,
                    tokenizer_sha256=self.config.tokenizer_sha256,
                    seed=self._artifact_seed(),
                    mutation=None,
                    metrics={"phase": "initial", "global_step": 0,
                             "data_position": 0, "fingerprints": self.fingerprints()},
                    implementation_commit=detect_implementation_commit())
            else:
                self.initial_artifact_manifest = artifact_store.verify(
                    verify_tensors=True, verify_lineage=True)

    def _artifact_seed(self) -> int:
        return self.config.seed if self.config.seed is not None else 0

    def fingerprints(self) -> dict[str, str]:
        return {
            "dataset": self.config.dataset_sha256,
            "tokenizer": self.config.tokenizer_sha256,
            "split": self.config.split_sha256,
            "batch_source": self._batch_source_fingerprint,
        }

    def _build_optimizer(self):
        from seedcode.neural_graph.optimizer_state import create_adamw_optimizer
        return create_adamw_optimizer(
            self.model, lr=self.config.lr, weight_decay=self.config.weight_decay,
            betas=self.config.betas, eps=self.config.eps)

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _is_boundary(self) -> bool:
        return self.global_step > 0 and self.global_step % self.config.interval_steps == 0

    def _next_batch(self):
        source = self.batch_source
        if callable(source):
            batch = source(self.data_position)
        else:
            length = len(source)
            if length == 0:
                raise ValueError("batch_source is empty")
            batch = source[self.data_position % length]
        self.data_position += 1
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("batch_source must return (input_ids, targets)")
        x, y = batch
        if not torch.is_tensor(x) or not torch.is_tensor(y):
            raise TypeError("batch tensors must be torch tensors")
        return x.to(self.device), y.to(self.device)

    def _step(self) -> float:
        x, y = self._next_batch()
        lr = self.scheduler.lr_at(self.global_step)
        self._set_lr(lr)
        self.lr_history.append(lr)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        _, loss = self.model(x, y)
        loss.backward()
        self.optimizer.step()
        loss_value = float(loss.detach().cpu())
        self.losses.append(loss_value)
        self.global_step += 1
        context_pair_units = int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1])
        self.monitor.record_step(self.model, int(x.numel()), context_pair_units)
        self.monitor.check(model=self.model, paths=self._disk_paths, device=self.device)
        return loss_value

    def _apply_growth_and_rebuild(self, boundary: int, ops: Sequence[Mapping[str, Any]],
                                  *, record_boundary: bool) -> dict[str, Any]:
        old_model = self.model
        old_optimizer = self.optimizer
        old_artifact_version = (
            self.artifact_store.active_version() if self.artifact_store is not None else None)
        staged_models = []
        staged_records: list[MorphismRecord] = []
        try:
            with preserve_rng_state():
                candidate = old_model
                for op in ops:
                    operation = op.get("operation")
                    if operation not in SUPPORTED_OPERATIONS:
                        from seedcode.neural_graph.mutation import GrowthNotImplementedError
                        raise GrowthNotImplementedError(
                            f"Unsupported growth operation: {operation}")
                    initialization = op.get("initialization", "preserving")
                    if initialization == "preserving":
                        child, record = apply_morphism(
                            candidate, operation, op["edge_id"], width=op.get("width"),
                            seed=op.get("seed", 0))
                    elif initialization == "random":
                        child, record = apply_random_growth(
                            candidate, operation, op["edge_id"], width=op.get("width"),
                            seed=op.get("seed", 0))
                    else:
                        raise ValueError(
                            f"Unsupported growth initialization: {initialization}")
                    candidate = child
                    staged_models.append(child)
                    staged_records.append(record)
                new_optimizer, report = rebuild_adamw_optimizer(
                    old_model, old_optimizer, candidate,
                    reset=self.config.reset_optimizer_on_growth)
                for group in new_optimizer.param_groups:
                    group["lr"] = self.scheduler.lr_at(self.global_step)
                self.monitor.check(model=candidate, paths=self._disk_paths, device=self.device)

                artifact_manifests: list[dict[str, Any]] = []
                if self.artifact_store is not None:
                    store = self.artifact_store
                    try:
                        if ops:
                            pre_hash = state_dict_sha256(old_model)
                            active_manifest = (
                                store.read_manifest(old_artifact_version)
                                if old_artifact_version is not None else None)
                            if (active_manifest is None
                                    or active_manifest["tensor_sha256"] != pre_hash
                                    or active_manifest["graph_sha256"] != old_model.graph.sha256):
                                pre_manifest = store.commit(
                                    old_model,
                                    tokenizer_sha256=self.config.tokenizer_sha256,
                                    seed=self._artifact_seed(),
                                    mutation=None,
                                    metrics={"phase": "pre_boundary",
                                             "boundary": boundary,
                                             "global_step": self.global_step,
                                             "data_position": self.data_position},
                                    implementation_commit=detect_implementation_commit())
                            else:
                                pre_manifest = active_manifest
                            parent_manifest = pre_manifest
                            for model_step, record in zip(staged_models, staged_records):
                                manifest = store.commit(
                                    model_step,
                                    tokenizer_sha256=self.config.tokenizer_sha256,
                                    seed=self._artifact_seed(),
                                    parent_version=parent_manifest["version_id"],
                                    mutation=record,
                                    metrics={"phase": "boundary_growth",
                                             "boundary": boundary,
                                             "global_step": self.global_step,
                                             "data_position": self.data_position},
                                    implementation_commit=detect_implementation_commit())
                                artifact_manifests.append(manifest)
                                parent_manifest = manifest
                        else:
                            manifest = store.commit(
                                old_model,
                                tokenizer_sha256=self.config.tokenizer_sha256,
                                seed=self._artifact_seed(),
                                mutation=None,
                                metrics={"phase": "boundary",
                                         "boundary": boundary,
                                         "global_step": self.global_step,
                                         "data_position": self.data_position},
                                implementation_commit=detect_implementation_commit())
                            artifact_manifests.append(manifest)
                        final_manifest = artifact_manifests[-1]
                        if (final_manifest["graph_sha256"] != candidate.graph.sha256
                                or final_manifest["tensor_sha256"] != state_dict_sha256(candidate)):
                            raise ArtifactCorruptionError(
                                "Boundary artifact manifest does not match candidate model")
                        self.monitor.check(
                            model=candidate, paths=self._disk_paths, device=self.device)
                    except BaseException:
                        if old_artifact_version is not None:
                            try:
                                store.activate(old_artifact_version)
                            except Exception:
                                pass
                        raise
            # Commit transaction only after every operation, optimizer rebuild and
            # optional boundary artifact commit succeeded.
            self.model = candidate
            self.optimizer = new_optimizer
            self.growth_records.extend(staged_records)
            entry = {
                "boundary": boundary,
                "global_step": self.global_step,
                "data_position": self.data_position,
                "growth_records": [record.to_dict() for record in staged_records],
                "growth_record_hashes": [record.sha256 for record in staged_records],
                "optimizer_migration": report.to_dict(),
                "optimizer_reset": bool(self.config.reset_optimizer_on_growth),
                "model_graph_sha256": self.model.graph.sha256,
                "model_state_sha256": state_dict_sha256(self.model),
                "parameter_count": self.model.param_count(),
                "num_layers": self.model.config.num_layers,
            }
            if artifact_manifests:
                entry.update({
                    "artifact_version": artifact_manifests[-1]["version_id"],
                    "artifact_manifest_sha256": artifact_manifests[-1]["manifest_sha256"],
                    "artifact_parent_version": artifact_manifests[-1]["parent_version"],
                    "artifact_versions": [item["version_id"] for item in artifact_manifests],
                    "artifact_manifest_sha256s": [item["manifest_sha256"]
                                                 for item in artifact_manifests],
                })
            self.boundary_history.append(entry)
            if record_boundary:
                self.processed_boundaries.add(boundary)
            return entry
        except BaseException:
            # Pure local transaction: nothing on self was changed before commit.
            raise

    def _maybe_handle_boundary(self) -> None:
        if (self.global_step > 0
                and self.global_step % self.config.interval_steps == 0
                and self.global_step < self.config.total_steps
                and self.global_step not in self.processed_boundaries):
            ops = dict(self.config.growth_schedule).get(self.global_step, ())
            self._apply_growth_and_rebuild(
                self.global_step, ops, record_boundary=True)

    def apply_structural_change(self, operation: str | Mapping[str, Any], *,
                                edge_id: str | None = None, width: int | None = None,
                                seed: int = 0) -> dict[str, Any]:
        """Apply an explicit structural change at an interval boundary only.

        If the boundary has not yet processed scheduled operations, scheduled
        operations run first in configured order and the manual operation follows
        in the same transaction.  Already-processed scheduled boundaries are not
        repeated.
        """
        if not self._is_boundary():
            raise StructuralChangeError(
                "Structural changes are only allowed at interval boundaries")
        if isinstance(operation, Mapping):
            op = dict(operation)
        else:
            op = {"operation": operation, "edge_id": edge_id, "seed": seed}
            if width is not None:
                op["width"] = width
        if "operation" not in op or "edge_id" not in op:
            raise ValueError("Structural change requires operation and edge_id")
        if self.global_step not in self.processed_boundaries:
            scheduled = [dict(item) for item in
                         dict(self.config.growth_schedule).get(self.global_step, ())]
            return self._apply_growth_and_rebuild(
                self.global_step, scheduled + [op], record_boundary=True)
        return self._apply_growth_and_rebuild(
            self.global_step, (op,), record_boundary=False)

    def train(self, steps: int | None = None) -> list[float]:
        if steps is None:
            target = self.config.total_steps
        else:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
                raise ValueError("steps must be a non-negative integer")
            target = min(self.config.total_steps, self.global_step + steps)
        step_losses: list[float] = []
        while self.global_step < target:
            self._maybe_handle_boundary()
            remaining = self.config.interval_steps - (
                self.global_step % self.config.interval_steps)
            chunk = min(remaining, target - self.global_step)
            for _ in range(chunk):
                step_losses.append(self._step())
            self._maybe_handle_boundary()
        return step_losses

    def state_dict(self) -> dict[str, Any]:
        cuda_rng = (torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else [])
        return {
            "schema_version": TRAINER_STATE_SCHEMA_VERSION,
            "global_step": self.global_step,
            "data_position": self.data_position,
            "config": self.config.to_dict(),
            "scheduler": self.scheduler.state_dict(),
            "losses": list(self.losses),
            "lr_history": list(self.lr_history),
            "processed_boundaries": sorted(self.processed_boundaries),
            "boundary_history": [dict(entry) for entry in self.boundary_history],
            "growth_records": [record.to_dict() for record in self.growth_records],
            "optimizer_state_dict": self.optimizer.state_dict(),
            "rng_state": {
                "cpu": torch.get_rng_state().clone(),
                "cuda": [state.clone() for state in cuda_rng],
            },
            "model_graph_sha256": self.model.graph.sha256,
            "model_state_sha256": state_dict_sha256(self.model),
            "device": str(self.device),
            "fingerprints": self.fingerprints(),
            "resource_usage": self.monitor.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any], *, restore_rng: bool = True,
                        expected_fingerprints: Mapping[str, str] | None = None):
        if not isinstance(state, Mapping) or state.get("schema_version") != TRAINER_STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported trainer state schema")
        if state["model_graph_sha256"] != self.model.graph.sha256:
            raise ValueError("Trainer state graph hash does not match model")
        if state["model_state_sha256"] != state_dict_sha256(self.model):
            raise ValueError("Trainer state model tensor hash does not match model")
        saved_config = GraphTrainingConfig.from_dict(state["config"])
        saved_dict = saved_config.to_dict()
        current_dict = self.config.to_dict()
        saved_dict.pop("device", None)
        current_dict.pop("device", None)
        if saved_dict != current_dict:
            raise ValueError("Trainer state config does not match trainer")
        if state.get("scheduler") != self.scheduler.state_dict():
            raise ValueError("Trainer scheduler state does not match trainer config")
        state_fingerprints = state.get("fingerprints")
        if not isinstance(state_fingerprints, Mapping) or set(state_fingerprints) != set(FINGERPRINT_KEYS):
            raise ValueError("Trainer state is missing required fingerprints")
        current_fingerprints = self.fingerprints()
        if dict(state_fingerprints) != current_fingerprints:
            raise ValueError("Trainer dataset/tokenizer/split/batch-source fingerprint mismatch")
        if expected_fingerprints is not None:
            for key, expected in expected_fingerprints.items():
                if key not in FINGERPRINT_KEYS:
                    raise ValueError(f"Unknown fingerprint key: {key}")
                if current_fingerprints.get(key) != expected:
                    raise ValueError(f"Trainer {key} fingerprint mismatch on resume")
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.global_step = int(state["global_step"])
        self.data_position = int(state["data_position"])
        self.losses = list(state.get("losses", []))
        self.lr_history = list(state.get("lr_history", []))
        self.processed_boundaries = {int(value) for value in state.get("processed_boundaries", [])}
        self.boundary_history = [dict(entry) for entry in state.get("boundary_history", [])]
        self.growth_records = [MorphismRecord.from_dict(record)
                               for record in state.get("growth_records", [])]
        self.monitor.load_state_dict(state.get("resource_usage"))
        self._set_lr(self.scheduler.lr_at(self.global_step))
        if restore_rng:
            rng = state["rng_state"]
            torch.set_rng_state(rng["cpu"].cpu())
            saved_cuda = rng.get("cuda", [])
            if torch.cuda.is_available() and saved_cuda:
                if len(saved_cuda) != torch.cuda.device_count():
                    raise ValueError("Saved CUDA RNG device count does not match current environment")
                torch.cuda.set_rng_state_all([item.cpu() for item in saved_cuda])
        return self

    def save_checkpoint(self, path: str | Path, *, tokenizer_sha256: str | None = None,
                        implementation_commit: str | None = None,
                        metrics: Mapping[str, Any] | None = None,
                        seed: int | None = None,
                        version_id: str | None = None) -> dict[str, Any]:
        """Publish an immutable checkpoint version and atomically move active pointer."""
        root = Path(path)
        versions_dir = _checkpoint_versions_dir(root)
        versions_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", suffix=".tmp", dir=str(versions_dir)))
        try:
            token_hash = tokenizer_sha256 or self.config.tokenizer_sha256
            commit = implementation_commit or detect_implementation_commit()
            seed_value = self.config.seed if seed is None else seed
            if seed_value is None:
                seed_value = 0
            model_metrics = dict(metrics or {})
            model_metrics.setdefault("global_step", self.global_step)
            model_manifest = save_model_artifact(
                self.model, staging / "model",
                tokenizer_sha256=token_hash, seed=seed_value,
                mutation=self.growth_records[-1] if self.growth_records else None,
                metrics=model_metrics, implementation_commit=commit,
                version_id=version_id)
            state = self.state_dict()
            state_path = staging / "trainer_state.pt"
            torch.save(state, state_path)
            core = {
                "schema_version": TRAINER_CHECKPOINT_SCHEMA_VERSION,
                "model_version_id": model_manifest["version_id"],
                "model_manifest_sha256": model_manifest["manifest_sha256"],
                "trainer_state_sha256": _sha256_file(state_path),
                "global_step": self.global_step,
                "data_position": self.data_position,
                "total_steps": self.config.total_steps,
                "interval_steps": self.config.interval_steps,
                "fingerprints": self.fingerprints(),
            }
            version_digest = hashlib.sha256(canonical_json(core).encode("utf-8")).hexdigest()
            checkpoint_version_id = f"ckpt_{version_digest[:16]}"
            manifest = dict(core)
            manifest["checkpoint_version_id"] = checkpoint_version_id
            manifest = json.loads(canonical_json(manifest))
            manifest["manifest_sha256"] = _trainer_manifest_sha(manifest)
            _atomic_write_json(staging / "trainer_manifest.json", manifest)
            self.monitor.check(model=self.model, paths=[root], device=self.device)
            final_dir = versions_dir / checkpoint_version_id
            if final_dir.exists():
                existing = _verify_checkpoint_version(final_dir)
                if existing["manifest_sha256"] != manifest["manifest_sha256"]:
                    raise ArtifactCorruptionError(
                        f"Checkpoint version {checkpoint_version_id} already exists differently")
                shutil.rmtree(staging)
                staging = None
            else:
                os.replace(staging, final_dir)
                staging = None
            _write_checkpoint_pointer(root, manifest)
            return manifest
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    @classmethod
    def load_checkpoint(cls, path: str | Path, batch_source, *,
                        device: str | None = None, artifact_store=None,
                        version_id: str | None = None, recover: bool = False,
                        expected_fingerprints: Mapping[str, str] | None = None):
        root = Path(path)
        versions_dir = _checkpoint_versions_dir(root)
        if version_id is not None:
            version_id = _validate_checkpoint_version_id(version_id)
            manifest = _verify_checkpoint_version(versions_dir / version_id)
        else:
            try:
                pointer = _read_checkpoint_pointer(root)
            except ArtifactCorruptionError:
                if not recover:
                    raise
                pointer = None
            if pointer is None:
                if not recover:
                    raise ArtifactIncompleteError("Trainer active pointer missing")
                manifest = recover_trainer_checkpoint(root)
                version_id = manifest["checkpoint_version_id"]
            else:
                version_id, manifest = pointer
        version_dir = versions_dir / version_id
        manifest = _verify_checkpoint_version(version_dir)
        state_path = version_dir / "trainer_state.pt"
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or state.get("schema_version") != TRAINER_STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported trainer state schema")
        if dict(state.get("fingerprints", {})) != dict(manifest["fingerprints"]):
            raise ValueError("Trainer state fingerprints do not match checkpoint manifest")
        if state["global_step"] != manifest["global_step"] or state["data_position"] != manifest["data_position"]:
            raise ValueError("Trainer checkpoint manifest/state step mismatch")
        config = GraphTrainingConfig.from_dict(state["config"])
        if (manifest["total_steps"] != config.total_steps
                or manifest["interval_steps"] != config.interval_steps):
            raise ValueError("Trainer checkpoint manifest/config mismatch")
        if device is not None:
            config = replace(config, device=device)
        model, model_manifest = load_artifact(
            version_dir / "model", device=_resolve_device(config.device).type)
        if model_manifest["manifest_sha256"] != manifest["model_manifest_sha256"]:
            raise ValueError("Loaded model manifest mismatch")
        if model_manifest["tokenizer_sha256"] != config.tokenizer_sha256:
            raise ValueError("Model artifact tokenizer hash does not match trainer config")
        trainer = cls(model, batch_source, config, artifact_store=artifact_store,
                      seed_rng=False)
        trainer.load_state_dict(state, expected_fingerprints=expected_fingerprints)
        return trainer
