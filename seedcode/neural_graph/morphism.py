"""Deterministic morphism records for function-preserving graph growth (M2)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Optional

import torch

MORPHISM_SCHEMA_VERSION = "adaptive-neural-graph-morphism-v1"


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Deterministic raw bytes for FP32/FP16/BF16 and other PyTorch dtypes.

    NumPy has no bfloat16 dtype, so use the raw byte view of a contiguous CPU
    tensor.  For scalar tensors reshape to one element because ``view(uint8)``
    requires the last dimension to exist.
    """
    value = tensor.detach().cpu().contiguous()
    if value.numel() == 0:
        return b""
    if value.dim() == 0:
        value = value.reshape(1)
    return value.view(torch.uint8).numpy().tobytes()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Deterministic content hash for one tensor (shape, dtype, raw bytes)."""
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(_tensor_bytes(tensor))
    return digest.hexdigest()


def state_dict_sha256(model_or_state) -> str:
    """Stable hash of model state tensors for parent checkpoint identity.

    Accepts a model (uses ``state_dict()``) or a mapping of state tensors.
    The byte layout is device-independent and matches the M2 FP32 hash.
    """
    state = (model_or_state.state_dict()
             if hasattr(model_or_state, "state_dict") else model_or_state)
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(_tensor_bytes(tensor))
    return digest.hexdigest()


@dataclass(frozen=True)
class MorphismRecord:
    operation: str
    parent_graph_sha256: str
    seed: int
    parent_checkpoint_sha256: Optional[str] = None
    changed_ids: tuple[str, ...] = ()
    added_nodes: tuple[str, ...] = ()
    added_edges: tuple[str, ...] = ()
    removed_edges: tuple[str, ...] = ()
    tensor_mapping: tuple[tuple[str, Optional[str]], ...] = ()
    parameter_delta: int = 0
    schema_version: str = MORPHISM_SCHEMA_VERSION
    # Graph-only mutations change topology and cannot copy weights.  Only the
    # model-level apply_morphism path performs weight-preserving initialization.
    scope: str = "graph_only"
    weight_preserving_initialization: bool = False

    def __post_init__(self):
        for field in ("changed_ids", "added_nodes", "added_edges", "removed_edges"):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field))))
        object.__setattr__(self, "tensor_mapping", tuple(sorted(
            (str(child), None if parent is None else str(parent))
            for child, parent in self.tensor_mapping)))
        if self.scope not in ("graph_only", "model"):
            raise ValueError("Morphism scope must be 'graph_only' or 'model'")
        if self.scope == "graph_only" and self.weight_preserving_initialization:
            raise ValueError("Graph-only mutations cannot claim weight-preserving initialization")
        # A model-level mutation may explicitly record non-weight-preserving
        # initialization (for example an experimental random-init control);
        # graph-only mutations can never claim weight preservation.

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "operation": self.operation,
            "parent_graph_sha256": self.parent_graph_sha256,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "seed": self.seed,
            "changed_ids": list(self.changed_ids),
            "added_nodes": list(self.added_nodes),
            "added_edges": list(self.added_edges),
            "removed_edges": list(self.removed_edges),
            "tensor_mapping": [[child, parent] for child, parent in self.tensor_mapping],
            "parameter_delta": self.parameter_delta,
            "scope": self.scope,
            "weight_preserving_initialization": self.weight_preserving_initialization,
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> "MorphismRecord":
        tensor_mapping = tuple((pair[0], pair[1]) for pair in data.get("tensor_mapping", ()))
        scope = data.get("scope")
        if scope is None:
            # Records written before the scope field existed: non-empty tensor
            # mappings came only from model-level apply_morphism.
            scope = "model" if tensor_mapping else "graph_only"
        return cls(
            operation=data["operation"], parent_graph_sha256=data["parent_graph_sha256"],
            seed=data["seed"], parent_checkpoint_sha256=data.get("parent_checkpoint_sha256"),
            changed_ids=tuple(data.get("changed_ids", ())),
            added_nodes=tuple(data.get("added_nodes", ())),
            added_edges=tuple(data.get("added_edges", ())),
            removed_edges=tuple(data.get("removed_edges", ())),
            tensor_mapping=tensor_mapping,
            parameter_delta=data.get("parameter_delta", 0),
            schema_version=data.get("schema_version", MORPHISM_SCHEMA_VERSION),
            scope=scope,
            weight_preserving_initialization=data.get(
                "weight_preserving_initialization", scope == "model"),
        )


def build_morphism_record(**kwargs) -> MorphismRecord:
    return MorphismRecord(**kwargs)
