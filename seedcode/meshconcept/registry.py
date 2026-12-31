"""Lightweight model registry with an in-memory index and JSON persistence.

The registry never instantiates one Python object per hypothetical population
member; it only tracks registered micro-models.  Storage is behind an explicit
``RegistryStore`` interface so an indexed backend (for example SQLite) can be
added later without changing registry semantics.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch

from seedcode.meshconcept.contracts import (
    LIFECYCLE_STATUSES, ModelRecord, utcnow,
)
from seedcode.meshconcept.model import MicroModel
from seedcode.meshconcept.persistence import (
    CheckpointCorruptionError, atomic_write_json, load_micro_model_checkpoint,
)

REGISTRY_SCHEMA_VERSION = "meshconcept-registry-v1"


class RegistryError(ValueError):
    """Base error for registry operations."""


class RegistryStore(ABC):
    """Persistence interface for registry metadata."""

    @abstractmethod
    def load_records(self) -> dict[str, dict[str, Any]]:
        """Return mapping model_id -> serialized ModelRecord."""

    @abstractmethod
    def save_records(self, records: Mapping[str, Mapping[str, Any]]) -> None:
        """Persist the complete metadata snapshot."""


class InMemoryRegistryStore(RegistryStore):
    """Volatile store; records live only for the lifetime of the registry."""

    def __init__(self, initial: Mapping[str, Mapping[str, Any]] | None = None):
        self._records: dict[str, dict[str, Any]] = {
            key: dict(value) for key, value in (initial or {}).items()
        }

    def load_records(self) -> dict[str, dict[str, Any]]:
        return {key: dict(value) for key, value in self._records.items()}

    def save_records(self, records: Mapping[str, Mapping[str, Any]]) -> None:
        self._records = {key: dict(value) for key, value in records.items()}


class JsonRegistryStore(RegistryStore):
    """Atomic JSON file store for persistent metadata (one file, full snapshot)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load_records(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != REGISTRY_SCHEMA_VERSION:
            raise RegistryError(f"unsupported or invalid registry file: {self.path}")
        models = data.get("models", {})
        if not isinstance(models, dict):
            raise RegistryError("registry 'models' must be an object")
        return {str(key): dict(value) for key, value in models.items()}

    def save_records(self, records: Mapping[str, Mapping[str, Any]]) -> None:
        payload = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "models": {key: dict(value) for key, value in sorted(records.items())},
        }
        atomic_write_json(self.path, payload)


class ModelRegistry:
    """In-memory metadata index with pluggable persistence and lazy checkpoint loading."""

    def __init__(self, store: RegistryStore | None = None):
        self.store = store or InMemoryRegistryStore()
        self._records: dict[str, ModelRecord] = {}
        self._loaded: dict[str, tuple[MicroModel, torch.device]] = {}
        for model_id, payload in self.store.load_records().items():
            record = ModelRecord.from_dict(payload)
            # A fresh process has no models loaded in memory.
            if record.status == "loaded":
                record.status = "unloaded"
            self._records[model_id] = record

    # ------------------------------------------------------------------ CRUD
    def register(self, record: ModelRecord, *, replace: bool = False) -> ModelRecord:
        if not isinstance(record, ModelRecord):
            raise TypeError("record must be a ModelRecord")
        existing = self._records.get(record.model_id)
        if existing is not None:
            if not replace:
                raise RegistryError(f"model already registered: {record.model_id}")
            if record.version == existing.version:
                if existing.version.isdigit():
                    record.version = str(int(existing.version) + 1)
                else:
                    raise RegistryError(
                        "replacing a model requires a new version identifier")
            self._loaded.pop(record.model_id, None)
            if record.status == "loaded":
                record.status = "registered"
            record.created_at = existing.created_at
        record.updated_at = utcnow()
        self._records[record.model_id] = record
        self._persist()
        return record

    def get(self, model_id: str) -> ModelRecord:
        try:
            return self._records[model_id]
        except KeyError as exc:
            raise KeyError(f"unknown model id: {model_id}") from exc

    def has(self, model_id: str) -> bool:
        return model_id in self._records

    def list_models(self, *, status: str | None = None,
                    capability: str | None = None,
                    include_retired: bool = True) -> list[ModelRecord]:
        records = []
        for record in self._records.values():
            if not include_retired and record.status == "retired":
                continue
            if status is not None and record.status != status:
                continue
            if capability is not None and capability not in record.capabilities:
                continue
            records.append(record)
        return sorted(records, key=lambda item: item.model_id)

    def discover(self, *, capability: str | None = None,
                 input_schema: str | None = None,
                 output_schema: str | None = None,
                 status: str | None = None,
                 arity: int | None = None,
                 include_retired: bool = False) -> list[ModelRecord]:
        """Discover models compatible with the requested interface/capability."""
        found = []
        for record in self.list_models(status=status, capability=capability,
                                       include_retired=include_retired):
            if input_schema is not None and record.input_contract.schema_id != input_schema:
                continue
            if output_schema is not None and record.output_contract.schema_id != output_schema:
                continue
            if arity is not None and record.input_contract.arity != arity:
                continue
            found.append(record)
        return found

    def remove(self, model_id: str) -> ModelRecord:
        record = self.get(model_id)
        self._loaded.pop(model_id, None)
        del self._records[model_id]
        self._persist()
        return record

    def retire(self, model_id: str) -> ModelRecord:
        self._loaded.pop(model_id, None)
        record = self.get(model_id)
        record.status = "retired"
        record.updated_at = utcnow()
        self._persist()
        return record

    # ------------------------------------------------------------- lifecycle
    def set_status(self, model_id: str, status: str) -> ModelRecord:
        if status not in LIFECYCLE_STATUSES:
            raise RegistryError(f"invalid lifecycle status: {status!r}")
        record = self.get(model_id)
        if status != "loaded":
            self._loaded.pop(model_id, None)
        record.status = status
        record.updated_at = utcnow()
        self._persist()
        return record

    def load(self, model_id: str, *, device: str | torch.device = "cpu",
             loader: Callable[..., tuple[MicroModel, dict[str, Any]]] | None = None) -> MicroModel:
        """Load (and cache) a model checkpoint, verifying recorded hashes."""
        record = self.get(model_id)
        if record.status == "retired":
            raise RegistryError(f"cannot load retired model: {model_id}")
        if record.checkpoint is None:
            raise RegistryError(f"model {model_id} has no checkpoint reference")
        target_device = torch.device(device)
        cached = self._loaded.get(model_id)
        if cached is not None and cached[1] == target_device:
            return cached[0]
        load_fn = loader or load_micro_model_checkpoint
        checkpoint_path = Path(record.checkpoint)
        if not checkpoint_path.is_absolute() and hasattr(self.store, "path"):
            candidate = Path(self.store.path).parent / checkpoint_path
            if candidate.exists():
                checkpoint_path = candidate
        model, manifest = load_fn(checkpoint_path, device=target_device)
        if record.checkpoint_sha256 is not None and manifest.get(
                "manifest_sha256") != record.checkpoint_sha256:
            raise CheckpointCorruptionError(
                f"checkpoint manifest hash for {model_id} does not match registry")
        if record.tensor_sha256 is not None and manifest.get(
                "tensor_sha256") != record.tensor_sha256:
            raise CheckpointCorruptionError(
                f"checkpoint tensor hash for {model_id} does not match registry")
        model.eval()
        self._loaded[model_id] = (model, target_device)
        record.status = "loaded"
        record.updated_at = utcnow()
        self._persist()
        return model

    def unload(self, model_id: str) -> ModelRecord:
        record = self.get(model_id)
        self._loaded.pop(model_id, None)
        if record.status == "loaded":
            record.status = "unloaded"
            record.updated_at = utcnow()
            self._persist()
        return record

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._loaded

    def get_loaded(self, model_id: str) -> MicroModel:
        if model_id not in self._loaded:
            raise RegistryError(f"model is not loaded: {model_id}")
        return self._loaded[model_id][0]

    def active_model_ids(self) -> list[str]:
        return sorted(model_id for model_id in self._loaded)

    def inactive_model_ids(self) -> list[str]:
        return sorted(
            model_id for model_id, record in self._records.items()
            if model_id not in self._loaded and record.status != "retired")

    # -------------------------------------------------------------- metadata
    def update_metrics(self, model_id: str, metrics: Mapping[str, Any]) -> ModelRecord:
        record = self.get(model_id)
        record.evaluation_metrics.update(dict(metrics))
        record.updated_at = utcnow()
        self._persist()
        return record

    def update_training_history(self, model_id: str,
                                history: Iterable[Mapping[str, Any]]) -> ModelRecord:
        record = self.get(model_id)
        record.training_history = [dict(item) for item in history]
        record.updated_at = utcnow()
        self._persist()
        return record

    def add_capabilities(self, model_id: str, capabilities: Iterable[str]) -> ModelRecord:
        record = self.get(model_id)
        for capability in capabilities:
            if capability not in record.capabilities:
                record.capabilities.append(capability)
        record.updated_at = utcnow()
        self._persist()
        return record

    # ------------------------------------------------------- parameter counts
    def total_parameter_count(self) -> int:
        return sum(record.param_count for record in self._records.values()
                   if record.status != "retired")

    def active_parameter_count(self) -> int:
        return sum(record.param_count for model_id, record in self._records.items()
                   if model_id in self._loaded and record.status != "retired")

    def parameter_accounting(self) -> dict[str, Any]:
        return {
            "total_registered_models": sum(1 for r in self._records.values()
                                           if r.status != "retired"),
            "active_loaded_models": len(self._loaded),
            "inactive_models": len(self.inactive_model_ids()),
            "retired_models": sum(1 for r in self._records.values() if r.status == "retired"),
            "total_parameters": self.total_parameter_count(),
            "active_parameters": self.active_parameter_count(),
        }

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "models": {model_id: record.to_dict()
                       for model_id, record in sorted(self._records.items())},
        }

    def _persist(self) -> None:
        self.store.save_records({model_id: record.to_dict()
                                 for model_id, record in self._records.items()})

    def save(self, path: str | Path | None = None) -> None:
        """Persist registry metadata to the store's path or an explicit JSON path."""
        if path is not None:
            JsonRegistryStore(path).save_records(
                {model_id: record.to_dict() for model_id, record in self._records.items()})
        else:
            self._persist()

    @classmethod
    def load_json(cls, path: str | Path) -> "ModelRegistry":
        return cls(JsonRegistryStore(path))

    def __len__(self) -> int:
        return len(self._records)
