"""Fixed-topology training intervals for adaptive graph models (M3).

Topology is fixed inside an interval.  At interval boundaries the optimizer is
rebuilt: AdamW moments and step are migrated only for unchanged stable
parameter IDs with matching shape/dtype, while new parameters start with fresh
state.  ``reset_optimizer_on_growth`` selects the explicit reset matched-control
mode.  Scheduler global progress, data position and RNG state are never reset
at boundaries (the same rule applies to migrate and reset controls).
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from seedcode.neural_graph.morphism import MorphismRecord, state_dict_sha256
from seedcode.neural_graph.mutation import SUPPORTED_OPERATIONS, apply_morphism
from seedcode.neural_graph.optimizer_state import rebuild_adamw_optimizer
from seedcode.neural_graph.persistence import (
    _atomic_write_json, _sha256_file, compute_manifest_sha256, detect_implementation_commit,
    load_artifact, preserve_rng_state, read_manifest, save_model_artifact,
)
from seedcode.neural_graph.schema import canonical_json

TRAINER_STATE_SCHEMA_VERSION = "adaptive-neural-graph-trainer-state-v1"
TRAINER_CHECKPOINT_SCHEMA_VERSION = "adaptive-neural-graph-trainer-checkpoint-v1"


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
    tokenizer_sha256: str = "unknown"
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
        if not isinstance(self.tokenizer_sha256, str) or not self.tokenizer_sha256:
            raise ValueError("tokenizer_sha256 must be a non-empty string")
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
                canonical_json(op_dict)  # reject non-serializable values early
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
            tokenizer_sha256=data.get("tokenizer_sha256", "unknown"),
            growth_schedule=schedule,
        )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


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
        self.optimizer = self._build_optimizer()
        self.global_step = 0
        self.data_position = 0
        self.losses: list[float] = []
        self.lr_history: list[float] = []
        self.processed_boundaries: set[int] = set()
        self.boundary_history: list[dict[str, Any]] = []
        self.growth_records: list[MorphismRecord] = []
        self._set_lr(self.scheduler.lr_at(0))

    def _build_optimizer(self):
        from seedcode.neural_graph.optimizer_state import create_adamw_optimizer
        optimizer = create_adamw_optimizer(
            self.model, lr=self.config.lr, weight_decay=self.config.weight_decay,
            betas=self.config.betas, eps=self.config.eps)
        return optimizer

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
        return loss_value

    def _apply_growth_and_rebuild(self, boundary: int, ops: Sequence[Mapping[str, Any]],
                                  *, record_boundary: bool) -> dict[str, Any]:
        old_model = self.model
        old_optimizer = self.optimizer
        growth_records: list[MorphismRecord] = []
        with preserve_rng_state():
            for op in ops:
                operation = op.get("operation")
                if operation not in SUPPORTED_OPERATIONS:
                    from seedcode.neural_graph.mutation import GrowthNotImplementedError
                    raise GrowthNotImplementedError(
                        f"Unsupported growth operation: {operation}")
                child, record = apply_morphism(
                    self.model, operation, op["edge_id"], width=op.get("width"),
                    seed=op.get("seed", 0))
                self.model = child
                self.growth_records.append(record)
                growth_records.append(record)
            new_optimizer, report = rebuild_adamw_optimizer(
                old_model, old_optimizer, self.model,
                reset=self.config.reset_optimizer_on_growth)
            self.optimizer = new_optimizer
            self._set_lr(self.scheduler.lr_at(self.global_step))
        entry = {
            "boundary": boundary,
            "global_step": self.global_step,
            "data_position": self.data_position,
            "growth_records": [record.to_dict() for record in growth_records],
            "growth_record_hashes": [record.sha256 for record in growth_records],
            "optimizer_migration": report.to_dict(),
            "optimizer_reset": bool(self.config.reset_optimizer_on_growth),
            "model_graph_sha256": self.model.graph.sha256,
            "model_state_sha256": state_dict_sha256(self.model),
        }
        self.boundary_history.append(entry)
        if record_boundary:
            self.processed_boundaries.add(boundary)
        return entry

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
        """Explicitly apply a structural change at an interval boundary only."""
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
        return self._apply_growth_and_rebuild(
            self.global_step, (op,), record_boundary=True)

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
        }

    def load_state_dict(self, state: Mapping[str, Any], *, restore_rng: bool = True):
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
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.global_step = int(state["global_step"])
        self.data_position = int(state["data_position"])
        self.losses = list(state.get("losses", []))
        self.lr_history = list(state.get("lr_history", []))
        self.processed_boundaries = {int(value) for value in state.get("processed_boundaries", [])}
        self.boundary_history = [dict(entry) for entry in state.get("boundary_history", [])]
        self.growth_records = [MorphismRecord.from_dict(record)
                               for record in state.get("growth_records", [])]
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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)))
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
            }
            trainer_manifest = dict(core)
            trainer_manifest["manifest_sha256"] = compute_manifest_sha256(trainer_manifest)
            _atomic_write_json(staging / "trainer_manifest.json", trainer_manifest)
            if path.exists():
                backup = path.with_name(f".{path.name}.bak-{uuid.uuid4().hex}")
                os.replace(path, backup)
                try:
                    os.replace(staging, path)
                except BaseException:
                    os.replace(backup, path)
                    raise
                else:
                    shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staging, path)
            staging = None
            return trainer_manifest
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    @classmethod
    def load_checkpoint(cls, path: str | Path, batch_source, *,
                        device: str | None = None, artifact_store=None):
        from seedcode.neural_graph.model import GraphCodeModel  # noqa: F401
        path = Path(path)
        manifest_path = path / "trainer_manifest.json"
        if not manifest_path.exists():
            raise ValueError("Trainer checkpoint manifest missing")
        import json
        try:
            trainer_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError("Invalid trainer checkpoint manifest") from exc
        required = {"schema_version", "model_version_id", "model_manifest_sha256",
                    "trainer_state_sha256", "global_step", "data_position",
                    "total_steps", "interval_steps", "manifest_sha256"}
        if not isinstance(trainer_manifest, dict) or set(trainer_manifest) != required:
            raise ValueError("Invalid trainer checkpoint manifest keys")
        if trainer_manifest["schema_version"] != TRAINER_CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("Unsupported trainer checkpoint schema")
        if compute_manifest_sha256(trainer_manifest) != trainer_manifest["manifest_sha256"]:
            raise ValueError("Trainer checkpoint manifest hash mismatch")
        state_path = path / "trainer_state.pt"
        if not state_path.exists():
            raise ValueError("Trainer checkpoint state missing")
        if _sha256_file(state_path) != trainer_manifest["trainer_state_sha256"]:
            raise ValueError("Trainer checkpoint state hash mismatch")
        model_dir = path / "model"
        model_manifest = read_manifest(model_dir)
        if model_manifest["manifest_sha256"] != trainer_manifest["model_manifest_sha256"]:
            raise ValueError("Trainer checkpoint model manifest hash mismatch")
        if model_manifest["version_id"] != trainer_manifest["model_version_id"]:
            raise ValueError("Trainer checkpoint model version mismatch")
        # Load trainer state after artifact; model load preserves RNG.
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or state.get("schema_version") != TRAINER_STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported trainer state schema")
        config = GraphTrainingConfig.from_dict(state["config"])
        if trainer_manifest["total_steps"] != config.total_steps or trainer_manifest["interval_steps"] != config.interval_steps:
            raise ValueError("Trainer checkpoint manifest/config mismatch")
        if device is not None:
            config = replace(config, device=device)
        model, manifest = load_artifact(
            model_dir, device=_resolve_device(config.device).type)
        if manifest["manifest_sha256"] != trainer_manifest["model_manifest_sha256"]:
            raise ValueError("Loaded model manifest mismatch")
        trainer = cls(model, batch_source, config, artifact_store=artifact_store,
                      seed_rng=False)
        trainer.load_state_dict(state)
        return trainer
