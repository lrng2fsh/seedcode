"""Arms A-F model construction and interval trainers for M4."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

import torch

from seedcode.core.config import ModelConfig
from seedcode.evolution.weight_inherit import inherit_weights
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import persistence as persistence_module
from seedcode.neural_graph.budgets import ResourceBudget, ResourceMonitor
from seedcode.neural_graph.interval_trainer import (
    CHECKPOINT_VERSION_RE, FINGERPRINT_KEYS, GlobalStepScheduler,
    GraphIntervalTrainer, GraphTrainingConfig, _resolve_device,
    fingerprint_batch_source,
)
from seedcode.neural_graph.morphism import state_dict_sha256, tensor_sha256
from seedcode.neural_graph.optimizer_state import (
    create_adamw_optimizer, rebuild_adamw_optimizer,
)
from seedcode.neural_graph.persistence import (
    ArtifactCorruptionError, ArtifactIncompleteError, GraphArtifactStore,
    _atomic_write_json, _sha256_file, compute_manifest_sha256, load_artifact,
    preserve_rng_state, verify_artifact,
)
from seedcode.neural_graph.schema import canonical_json
from seedcode.training.trainer import set_seed

TRANSFORMER_STATE_SCHEMA_VERSION = "adaptive-neural-graph-m4-transformer-state-v1"
TRANSFORMER_CHECKPOINT_SCHEMA_VERSION = "adaptive-neural-graph-m4-transformer-checkpoint-v1"
TRANSFORMER_POINTER_SCHEMA_VERSION = "adaptive-neural-graph-m4-transformer-active-v1"
GRAPH_ARMS = ("D", "E", "F")
TRANSFORMER_ARMS = ("A", "B", "C")


def model_config_for(protocol, tokenizer, num_layers: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=protocol.context_length,
        hidden_size=protocol.hidden_size,
        num_layers=num_layers,
        num_heads=protocol.num_heads,
        dropout=protocol.dropout,
        activation="gelu",
    )


def create_initial_model(arm: str, protocol, tokenizer, seed: int, device):
    """Create paired initial models: A/C/D/E share base weights; B/F share final wiring."""
    from seedcode.neural_graph.model import GraphCodeModel
    if arm not in ("A", "B", "C", "D", "E", "F"):
        raise ValueError(f"Unknown arm: {arm}")
    set_seed(seed)
    base_cfg = model_config_for(protocol, tokenizer, protocol.num_layers)
    final_cfg = model_config_for(
        protocol, tokenizer, protocol.num_layers + protocol.growth_blocks)
    if arm in ("A", "C", "D", "E"):
        tiny_base = TinyCodeModel(base_cfg)
        if arm == "A":
            model = tiny_base
        elif arm == "C":
            model = copy.deepcopy(tiny_base)
            model.head.weight = model.tok_emb.weight
        else:
            model = GraphCodeModel.from_transformer(
                tiny_base, max_parameters=protocol.max_parameters)
    else:
        tiny_final = TinyCodeModel(final_cfg)
        if arm == "B":
            model = tiny_final
        else:
            model = GraphCodeModel.from_transformer(
                tiny_final, max_parameters=protocol.max_parameters)
    model.to(device=device)
    return model


def growth_schedule_for_arm(arm: str, protocol, seed: int) -> dict[int, tuple[dict[str, Any], ...]]:
    if arm not in ("D", "E"):
        return {}
    base = protocol.growth_schedule_for_seed(seed)
    result: dict[int, tuple[dict[str, Any], ...]] = {}
    for boundary, ops in base.items():
        clean = []
        for op in ops:
            item = dict(op)
            item["initialization"] = "random" if arm == "E" else "preserving"
            clean.append(item)
        result[boundary] = tuple(clean)
    return result


def graph_training_config(arm: str, protocol, bundle, seed: int,
                          device) -> GraphTrainingConfig:
    fps = bundle.fingerprints
    return GraphTrainingConfig(
        total_steps=protocol.max_steps,
        interval_steps=protocol.interval_steps,
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
        warmup_steps=protocol.warmup_steps,
        min_lr=protocol.min_lr,
        device=str(device),
        seed=seed,
        reset_optimizer_on_growth=(arm == "E"),
        tokenizer_sha256=fps["tokenizer"],
        dataset_sha256=fps["dataset"],
        split_sha256=fps["split"],
        batch_source_fingerprint=fps.get(f"batch_source_{seed}"),
        budget=protocol.budget,
        growth_schedule=growth_schedule_for_arm(arm, protocol, seed),
    )


def transformer_training_config(protocol, bundle, seed: int, device) -> GraphTrainingConfig:
    fps = bundle.fingerprints
    return GraphTrainingConfig(
        total_steps=protocol.max_steps,
        interval_steps=protocol.interval_steps,
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
        warmup_steps=protocol.warmup_steps,
        min_lr=protocol.min_lr,
        device=str(device),
        seed=seed,
        reset_optimizer_on_growth=False,
        tokenizer_sha256=fps["tokenizer"],
        dataset_sha256=fps["dataset"],
        split_sha256=fps["split"],
        batch_source_fingerprint=fps.get(f"batch_source_{seed}"),
        budget=protocol.budget,
        growth_schedule={},
    )


def build_graph_trainer(arm: str, protocol, bundle, seed: int, device,
                        model=None, *, checkpoint_root: Path | None = None):
    from seedcode.neural_graph.model import GraphCodeModel
    if arm not in GRAPH_ARMS:
        raise ValueError("Not a graph arm")
    if model is None:
        model = create_initial_model(arm, protocol, bundle.tokenizer, seed, device)
    if not isinstance(model, GraphCodeModel):
        raise TypeError("Graph arm requires GraphCodeModel")
    config = graph_training_config(arm, protocol, bundle, seed, device)
    store = None
    if checkpoint_root is not None:
        store = GraphArtifactStore(Path(checkpoint_root) / "boundary_store")
    trainer = GraphIntervalTrainer(model, bundle_batch_source(bundle, protocol, seed),
                                   config, artifact_store=store)
    return trainer, config, store


def bundle_batch_source(bundle, protocol, seed: int):
    from seedcode.experiments.adaptive_graph.data import build_batch_source
    return build_batch_source(bundle, protocol, seed)


class TransformerArmTrainer:
    """Interval trainer for fixed/evolving TinyCodeModel arms A, B and C."""

    def __init__(self, model: TinyCodeModel, batch_source, config: GraphTrainingConfig, *,
                 arm: str, growth_boundaries: tuple[int, ...] = (), seed_rng: bool = True):
        if not isinstance(model, TinyCodeModel):
            raise TypeError("TransformerArmTrainer requires TinyCodeModel")
        self.model = model
        self.batch_source = batch_source
        self.config = config
        self.arm = arm
        self.growth_boundaries = tuple(sorted(int(value) for value in growth_boundaries))
        for boundary in self.growth_boundaries:
            if boundary <= 0 or boundary % config.interval_steps != 0 or boundary >= config.total_steps:
                raise ValueError("Transformer growth boundary must be before total_steps and on interval")
        self.device = _resolve_device(config.device)
        self.model.to(self.device)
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
        self.optimizer = self._build_optimizer()
        self.global_step = 0
        self.data_position = 0
        self.losses: list[float] = []
        self.lr_history: list[float] = []
        self.processed_boundaries: set[int] = set()
        self.boundary_history: list[dict[str, Any]] = []
        self.growth_events: list[dict[str, Any]] = []
        self._set_lr(self.scheduler.lr_at(0))
        self.monitor.check(model=self.model, paths=[], device=self.device)

    def fingerprints(self) -> dict[str, str]:
        return {
            "dataset": self.config.dataset_sha256,
            "tokenizer": self.config.tokenizer_sha256,
            "split": self.config.split_sha256,
            "batch_source": self._batch_source_fingerprint,
        }

    def _build_optimizer(self):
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
        self.monitor.check(model=self.model, paths=[], device=self.device)
        return loss_value

    def _apply_boundary(self, boundary: int) -> dict[str, Any]:
        old_model = self.model
        old_optimizer = self.optimizer
        staged_model = old_model
        staged_optimizer = None
        event: dict[str, Any]
        try:
            with preserve_rng_state():
                if boundary in self.growth_boundaries:
                    new_cfg = replace(old_model.config, num_layers=old_model.config.num_layers + 1)
                    growth_seed = int(self.config.seed or 0) * 1000 + boundary
                    torch.manual_seed(growth_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(growth_seed)
                    child = TinyCodeModel(new_cfg).to(self.device)
                    with tempfile.TemporaryDirectory() as temp_dir:
                        parent_path = Path(temp_dir) / "parent.pt"
                        torch.save({"config": old_model.config,
                                    "state_dict": old_model.state_dict()}, parent_path)
                        child, inherited = inherit_weights(
                            child, parent_path, device=str(self.device))
                    child.head.weight = child.tok_emb.weight
                    staged_model = child
                    staged_optimizer = create_adamw_optimizer(
                        child, lr=self.config.lr, weight_decay=self.config.weight_decay,
                        betas=self.config.betas, eps=self.config.eps)
                    for group in staged_optimizer.param_groups:
                        group["lr"] = self.scheduler.lr_at(self.global_step)
                    event = {
                        "operation": "config_add_layer",
                        "boundary": boundary,
                        "step": self.global_step,
                        "old_layers": old_model.config.num_layers,
                        "new_layers": new_cfg.num_layers,
                        "inherited_count": len(inherited),
                        "inherited_tensors": inherited,
                        "parameter_delta": child.param_count() - old_model.param_count(),
                        "optimizer_reset": True,
                        "optimizer_migration": {"mode": "reset",
                                                "fresh_parameter_ids": [],
                                                "migrated_parameter_ids": [],
                                                "mismatched_parameter_ids": [],
                                                "dropped_parameter_ids": []},
                    }
                else:
                    staged_optimizer, report = rebuild_adamw_optimizer(
                        old_model, old_optimizer, old_model, reset=False)
                    for group in staged_optimizer.param_groups:
                        group["lr"] = self.scheduler.lr_at(self.global_step)
                    event = {
                        "operation": "fixed_boundary_rebuild",
                        "boundary": boundary,
                        "step": self.global_step,
                        "optimizer_reset": False,
                        "optimizer_migration": report.to_dict(),
                        "parameter_delta": 0,
                    }
                self.monitor.check(model=staged_model, paths=[], device=self.device)
            self.model = staged_model
            self.optimizer = staged_optimizer
            self.processed_boundaries.add(boundary)
            event.update({
                "params": self.model.param_count(),
                "num_layers": self.model.config.num_layers,
                "model_state_sha256": state_dict_sha256(self.model),
            })
            self.boundary_history.append(event)
            if boundary in self.growth_boundaries:
                self.growth_events.append(event)
            return event
        except BaseException:
            raise

    def _maybe_handle_boundary(self) -> None:
        if (self.global_step > 0
                and self.global_step % self.config.interval_steps == 0
                and self.global_step < self.config.total_steps
                and self.global_step not in self.processed_boundaries):
            self._apply_boundary(self.global_step)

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
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        return {
            "schema_version": TRANSFORMER_STATE_SCHEMA_VERSION,
            "arm": self.arm,
            "model_config": asdict(self.model.config),
            "model_state_dict": {
                key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
            "growth_boundaries": list(self.growth_boundaries),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "data_position": self.data_position,
            "losses": list(self.losses),
            "lr_history": list(self.lr_history),
            "processed_boundaries": sorted(self.processed_boundaries),
            "boundary_history": [dict(item) for item in self.boundary_history],
            "growth_events": [dict(item) for item in self.growth_events],
            "fingerprints": self.fingerprints(),
            "resource_usage": self.monitor.state_dict(),
            "rng_state": {
                "cpu": torch.get_rng_state().clone(),
                "cuda": [state.clone() for state in cuda_rng],
            },
            "model_param_count": self.model.param_count(),
            "model_layers": self.model.config.num_layers,
        }

    def load_state_dict(self, state: Mapping[str, Any], *, restore_rng: bool = True,
                        expected_fingerprints: Mapping[str, str] | None = None):
        if not isinstance(state, Mapping) or state.get("schema_version") != TRANSFORMER_STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported transformer trainer state schema")
        if state.get("arm") != self.arm:
            raise ValueError("Transformer checkpoint arm mismatch")
        saved_config = GraphTrainingConfig.from_dict(state["config"])
        saved_dict = saved_config.to_dict()
        current_dict = self.config.to_dict()
        saved_dict.pop("device", None)
        current_dict.pop("device", None)
        if saved_dict != current_dict:
            raise ValueError("Transformer trainer config mismatch")
        if [int(value) for value in state.get("growth_boundaries", [])] != list(self.growth_boundaries):
            raise ValueError("Transformer growth boundaries mismatch")
        if state.get("model_config") != asdict(self.model.config):
            raise ValueError("Transformer model config mismatch")
        state_fps = state.get("fingerprints")
        if not isinstance(state_fps, Mapping) or set(state_fps) != set(FINGERPRINT_KEYS):
            raise ValueError("Transformer state missing fingerprints")
        current_fps = self.fingerprints()
        if dict(state_fps) != current_fps:
            raise ValueError("Transformer dataset/tokenizer/split/batch-source fingerprint mismatch")
        if expected_fingerprints is not None:
            for key, expected in expected_fingerprints.items():
                if key not in FINGERPRINT_KEYS:
                    raise ValueError(f"Unknown fingerprint key: {key}")
                if current_fps.get(key) != expected:
                    raise ValueError(f"Transformer {key} fingerprint mismatch on resume")
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.head.weight = self.model.tok_emb.weight
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.global_step = int(state["global_step"])
        self.data_position = int(state["data_position"])
        self.losses = list(state.get("losses", []))
        self.lr_history = list(state.get("lr_history", []))
        self.processed_boundaries = {int(value) for value in state.get("processed_boundaries", [])}
        self.boundary_history = [dict(item) for item in state.get("boundary_history", [])]
        self.growth_events = [dict(item) for item in state.get("growth_events", [])]
        self.monitor.load_state_dict(state.get("resource_usage"))
        self._set_lr(self.scheduler.lr_at(self.global_step))
        if restore_rng:
            rng = state["rng_state"]
            torch.set_rng_state(rng["cpu"].cpu())
            saved_cuda = rng.get("cuda", [])
            if torch.cuda.is_available() and saved_cuda:
                if len(saved_cuda) != torch.cuda.device_count():
                    raise ValueError("Saved CUDA RNG count mismatch")
                torch.cuda.set_rng_state_all([item.cpu() for item in saved_cuda])
        return self

    @staticmethod
    def _version_dir(root: Path, version_id: str) -> Path:
        if not CHECKPOINT_VERSION_RE.fullmatch(version_id) or ".." in version_id:
            raise ValueError("Invalid transformer checkpoint version id")
        return root / "versions" / version_id

    def save_checkpoint(self, path: str | Path, *,
                        expected_fingerprints: Mapping[str, str] | None = None) -> dict[str, Any]:
        if expected_fingerprints is not None:
            current = self.fingerprints()
            for key, expected in expected_fingerprints.items():
                if current.get(key) != expected:
                    raise ValueError(f"Transformer {key} fingerprint mismatch")
        root = Path(path)
        versions = root / "versions"
        versions.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", suffix=".tmp", dir=str(versions)))
        try:
            state = self.state_dict()
            state_path = staging / "state.pt"
            torch.save(state, state_path)
            core = {
                "schema_version": TRANSFORMER_CHECKPOINT_SCHEMA_VERSION,
                "arm": self.arm,
                "state_sha256": _sha256_file(state_path),
                "global_step": self.global_step,
                "data_position": self.data_position,
                "total_steps": self.config.total_steps,
                "interval_steps": self.config.interval_steps,
                "fingerprints": self.fingerprints(),
            }
            digest = hashlib.sha256(
                canonical_json(core).encode("utf-8")).hexdigest()
            version_id = f"tckpt_{digest[:16]}"
            manifest = dict(core)
            manifest["checkpoint_version_id"] = version_id
            manifest = json.loads(canonical_json(manifest))
            manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
            _atomic_write_json(staging / "manifest.json", manifest)
            self.monitor.check(model=self.model, paths=[root], device=self.device)
            final_dir = self._version_dir(root, version_id)
            if final_dir.exists():
                existing = self._read_manifest(final_dir)
                if existing["manifest_sha256"] != manifest["manifest_sha256"]:
                    raise ArtifactCorruptionError("Transformer checkpoint version collision")
            else:
                final_dir.parent.mkdir(parents=True, exist_ok=True)
                import os
                os.replace(staging, final_dir)
                staging = None
            _atomic_write_json(root / "active.json", {
                "schema_version": TRANSFORMER_POINTER_SCHEMA_VERSION,
                "checkpoint_version_id": version_id,
                "manifest_sha256": manifest["manifest_sha256"],
            })
            return manifest
        finally:
            if staging is not None and staging.exists():
                import shutil
                shutil.rmtree(staging, ignore_errors=True)

    @classmethod
    def _read_manifest(cls, version_dir: Path) -> dict[str, Any]:
        manifest_path = version_dir / "manifest.json"
        if not manifest_path.exists():
            raise ArtifactIncompleteError("Transformer checkpoint manifest missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ArtifactCorruptionError("Invalid transformer manifest")
        if manifest.get("schema_version") != TRANSFORMER_CHECKPOINT_SCHEMA_VERSION:
            raise ArtifactCorruptionError("Unsupported transformer checkpoint schema")
        if compute_manifest_sha256(manifest) != manifest.get("manifest_sha256"):
            raise ArtifactCorruptionError("Transformer manifest hash mismatch")
        if manifest.get("checkpoint_version_id") != version_dir.name:
            raise ArtifactCorruptionError("Transformer checkpoint version id mismatch")
        return manifest

    @classmethod
    def load_checkpoint(cls, path: str | Path, batch_source, *,
                        device: str | None = None,
                        growth_boundaries: tuple[int, ...] | None = None,
                        expected_fingerprints: Mapping[str, str] | None = None,
                        version_id: str | None = None):
        root = Path(path)
        if version_id is None:
            pointer_path = root / "active.json"
            if not pointer_path.exists():
                raise ArtifactIncompleteError("Transformer active pointer missing")
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            if pointer.get("schema_version") != TRANSFORMER_POINTER_SCHEMA_VERSION:
                raise ArtifactCorruptionError("Invalid transformer active pointer")
            version_id = pointer["checkpoint_version_id"]
            expected_manifest_sha = pointer["manifest_sha256"]
        else:
            expected_manifest_sha = None
        version_dir = cls._version_dir(root, version_id)
        manifest = cls._read_manifest(version_dir)
        if expected_manifest_sha is not None and manifest["manifest_sha256"] != expected_manifest_sha:
            raise ArtifactCorruptionError("Transformer pointer manifest hash mismatch")
        state_path = version_dir / "state.pt"
        if not state_path.exists():
            raise ArtifactIncompleteError("Transformer state missing")
        if _sha256_file(state_path) != manifest["state_sha256"]:
            raise ArtifactCorruptionError("Transformer state hash mismatch")
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        config = GraphTrainingConfig.from_dict(state["config"])
        if device is not None:
            config = replace(config, device=device)
        if growth_boundaries is None:
            growth_boundaries = tuple(int(v) for v in state.get("growth_boundaries", []))
        with preserve_rng_state():
            model = TinyCodeModel(ModelConfig(**state["model_config"]))
            model.to(device=_resolve_device(config.device))
            model.load_state_dict(state["model_state_dict"], strict=True)
            model.head.weight = model.tok_emb.weight
        trainer = cls(model, batch_source, config, arm=state["arm"],
                      growth_boundaries=tuple(growth_boundaries), seed_rng=False)
        trainer.load_state_dict(state, expected_fingerprints=expected_fingerprints)
        return trainer


def recover_transformer_checkpoint(path: str | Path) -> dict[str, Any]:
    """Select the latest complete transformer checkpoint version and update pointer."""
    root = Path(path)
    versions = root / "versions"
    if not versions.exists():
        raise ArtifactIncompleteError("Transformer checkpoint versions missing")
    candidates = []
    for entry in sorted(versions.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            manifest = TransformerArmTrainer._read_manifest(entry)
            state_path = entry / "state.pt"
            if not state_path.exists() or _sha256_file(state_path) != manifest["state_sha256"]:
                continue
            candidates.append((int(manifest["global_step"]), manifest["checkpoint_version_id"], manifest))
        except Exception:
            continue
    if not candidates:
        raise ArtifactIncompleteError("No complete transformer checkpoint version found")
    candidates.sort(key=lambda item: (item[0], item[1]))
    manifest = candidates[-1][2]
    _atomic_write_json(root / "active.json", {
        "schema_version": TRANSFORMER_POINTER_SCHEMA_VERSION,
        "checkpoint_version_id": manifest["checkpoint_version_id"],
        "manifest_sha256": manifest["manifest_sha256"],
    })
    return manifest


def load_checkpoint_model(arm: str, checkpoint_root: str | Path, version_id: str,
                          device):
    """Load the initial/selected model snapshot from an immutable arm checkpoint."""
    from seedcode.neural_graph.interval_trainer import _verify_checkpoint_version
    from seedcode.neural_graph.model import GraphCodeModel
    root = Path(checkpoint_root)
    if arm in GRAPH_ARMS:
        version_dir = root / "versions" / version_id
        manifest = _verify_checkpoint_version(version_dir)
        model, model_manifest = load_artifact(
            version_dir / "model", device=str(device))
        if model_manifest["manifest_sha256"] != manifest["model_manifest_sha256"]:
            raise ArtifactCorruptionError("Arm checkpoint model manifest mismatch")
        return model
    version_dir = TransformerArmTrainer._version_dir(root, version_id)
    manifest = TransformerArmTrainer._read_manifest(version_dir)
    state_path = version_dir / "state.pt"
    if _sha256_file(state_path) != manifest["state_sha256"]:
        raise ArtifactCorruptionError("Arm transformer state hash mismatch")
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state.get("arm") != arm:
        raise ArtifactCorruptionError("Transformer arm mismatch")
    with preserve_rng_state():
        model = TinyCodeModel(ModelConfig(**state["model_config"]))
        model.to(device=_resolve_device(str(device)))
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.head.weight = model.tok_emb.weight
    return model
