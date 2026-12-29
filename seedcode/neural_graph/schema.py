"""Immutable, canonically serializable adaptive neural graph specification (v1)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

GRAPH_SCHEMA_VERSION = "adaptive-neural-graph-v1"
NODE_TYPES = ("input", "transformer_block", "identity", "residual_adapter", "sum", "output")
MODEL_CONFIG_KEYS = (
    "vocab_size", "context_length", "hidden_size", "num_layers",
    "num_heads", "dropout", "activation",
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _unfreeze(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_unfreeze(v) for v in value]
    return value


def canonical_json(value: Any) -> str:
    """Stable JSON for hashing/serialization; rejects NaN/Infinity and non-JSON values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class NodeSpec:
    id: str
    type: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        raw = self.params
        if isinstance(raw, Mapping):
            items = [(str(k), _freeze(v)) for k, v in raw.items()]
        elif isinstance(raw, (tuple, list)):
            items = []
            for item in raw:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise ValueError("Node params must be key/value pairs")
                items.append((str(item[0]), _freeze(item[1])))
        else:
            raise ValueError("Node params must be a mapping or key/value pairs")
        object.__setattr__(self, "params", tuple(sorted(items, key=lambda pair: pair[0])))

    def params_dict(self) -> dict[str, Any]:
        return {k: _unfreeze(v) for k, v in self.params}

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "type": self.type, "params": self.params_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NodeSpec":
        if not isinstance(data, Mapping) or set(data) != {"id", "type", "params"}:
            raise ValueError("Invalid node object")
        return cls(data["id"], data["type"], data["params"])


@dataclass(frozen=True)
class EdgeSpec:
    source: str
    target: str
    source_port: str = "out"
    target_port: str = "in"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target,
                "source_port": self.source_port, "target_port": self.target_port}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EdgeSpec":
        if (not isinstance(data, Mapping) or
                set(data) != {"source", "target", "source_port", "target_port"}):
            raise ValueError("Invalid edge object")
        return cls(data["source"], data["target"], data["source_port"], data["target_port"])


@dataclass(frozen=True)
class GraphSpec:
    schema_version: str
    model_config: tuple[tuple[str, Any], ...]
    nodes: tuple[NodeSpec, ...]
    edges: tuple[EdgeSpec, ...]

    def __post_init__(self):
        raw_cfg = self.model_config
        if isinstance(raw_cfg, Mapping):
            cfg_items = sorted((str(k), _freeze(v)) for k, v in raw_cfg.items())
        elif isinstance(raw_cfg, (tuple, list)):
            cfg_items = sorted(((str(k), _freeze(v)) for k, v in raw_cfg), key=lambda pair: pair[0])
        else:
            raise ValueError("model_config must be a mapping")
        nodes = tuple(self.nodes)
        edges = tuple(self.edges)
        if any(not isinstance(node, NodeSpec) for node in nodes):
            raise ValueError("nodes must contain NodeSpec values")
        if any(not isinstance(edge, EdgeSpec) for edge in edges):
            raise ValueError("edges must contain EdgeSpec values")
        object.__setattr__(self, "model_config", tuple(cfg_items))
        object.__setattr__(self, "nodes", tuple(sorted(nodes, key=lambda node: node.id)))
        object.__setattr__(self, "edges", tuple(sorted(
            edges, key=lambda edge: (edge.source, edge.source_port, edge.target, edge.target_port))))

    @classmethod
    def create(cls, model_config: Mapping[str, Any], nodes, edges,
               schema_version: str = GRAPH_SCHEMA_VERSION) -> "GraphSpec":
        return cls(schema_version, model_config, tuple(nodes), tuple(edges))

    def config_dict(self) -> dict[str, Any]:
        return {k: _unfreeze(v) for k, v in self.model_config}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_config": self.config_dict(),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
        }

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GraphSpec":
        if not isinstance(data, Mapping) or set(data) != {
                "schema_version", "model_config", "nodes", "edges"}:
            raise ValueError("Invalid graph object")
        if not isinstance(data["nodes"], (list, tuple)) or not isinstance(data["edges"], (list, tuple)):
            raise ValueError("nodes and edges must be lists")
        return cls(
            data["schema_version"],
            data["model_config"],
            tuple(NodeSpec.from_dict(node) for node in data["nodes"]),
            tuple(EdgeSpec.from_dict(edge) for edge in data["edges"]),
        )


def spec_sha256(spec: GraphSpec) -> str:
    return spec.sha256
