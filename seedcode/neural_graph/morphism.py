"""Deterministic morphism records for function-preserving graph growth (M2)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Optional

import torch

MORPHISM_SCHEMA_VERSION = "adaptive-neural-graph-morphism-v1"


def state_dict_sha256(model) -> str:
    """Stable hash of model state tensors for parent checkpoint identity."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(array.tobytes())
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

    def __post_init__(self):
        for field in ("changed_ids", "added_nodes", "added_edges", "removed_edges"):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field))))
        object.__setattr__(self, "tensor_mapping", tuple(sorted(
            (str(child), None if parent is None else str(parent))
            for child, parent in self.tensor_mapping)))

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
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> "MorphismRecord":
        return cls(
            operation=data["operation"], parent_graph_sha256=data["parent_graph_sha256"],
            seed=data["seed"], parent_checkpoint_sha256=data.get("parent_checkpoint_sha256"),
            changed_ids=tuple(data.get("changed_ids", ())),
            added_nodes=tuple(data.get("added_nodes", ())),
            added_edges=tuple(data.get("added_edges", ())),
            removed_edges=tuple(data.get("removed_edges", ())),
            tensor_mapping=tuple((pair[0], pair[1]) for pair in data.get("tensor_mapping", ())),
            parameter_delta=data.get("parameter_delta", 0),
            schema_version=data.get("schema_version", MORPHISM_SCHEMA_VERSION),
        )


def build_morphism_record(**kwargs) -> MorphismRecord:
    return MorphismRecord(**kwargs)
