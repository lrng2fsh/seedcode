"""Immutable, canonically serializable adaptive neural graph specification (v1).

Graph topology is authoritative for layer count: ``model_config['num_layers']``
is retained as source metadata, while ``GraphCodeModel.config.num_layers`` is
synchronized to the number of ``transformer_block`` nodes by the compiler.
"""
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


def _pair_items(raw: Any, what: str) -> tuple[tuple[str, Any], ...]:
    """Normalize string-keyed pairs and reject duplicate/non-string keys before serialization."""
    if isinstance(raw, Mapping):
        items = list(raw.items())
    elif isinstance(raw, (tuple, list)):
        items = []
        for item in raw:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"{what} must be key/value pairs")
            items.append((item[0], item[1]))
    else:
        raise ValueError(f"{what} must be a mapping or key/value pairs")
    seen = set()
    clean = []
    for key, value in items:
        if not isinstance(key, str):
            raise ValueError(f"{what} keys must be strings")
        if key in seen:
            raise ValueError(f"Duplicate {what} key: {key}")
        seen.add(key)
        clean.append((key, _freeze(value)))
    return tuple(sorted(clean, key=lambda pair: pair[0]))


def canonical_json(value: Any) -> str:
    """Stable JSON for hashing/serialization; rejects NaN/Infinity and non-JSON values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _edge_id_for(source: str, source_port: str, target: str, target_port: str) -> str:
    raw = f"{source}|{source_port}|{target}|{target_port}".encode("utf-8")
    return "e_" + hashlib.sha1(raw).hexdigest()[:12]


@dataclass(frozen=True)
class NodeSpec:
    id: str
    type: str
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "params", _pair_items(self.params, "node parameter"))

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
    id: str = ""

    def __post_init__(self):
        if self.id == "":
            object.__setattr__(self, "id", _edge_id_for(
                str(self.source), str(self.source_port), str(self.target), str(self.target_port)))

    @property
    def edge_id(self) -> str:
        return self.id

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "source": self.source, "target": self.target,
                "source_port": self.source_port, "target_port": self.target_port}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EdgeSpec":
        if not isinstance(data, Mapping):
            raise ValueError("Invalid edge object")
        required = {"id", "source", "target", "source_port", "target_port"}
        if set(data) not in (required, required - {"id"}):
            raise ValueError("Invalid edge object")
        return cls(data["source"], data["target"], data["source_port"], data["target_port"],
                   data.get("id", ""))


@dataclass(frozen=True)
class GraphSpec:
    schema_version: str
    model_config: tuple[tuple[str, Any], ...]
    nodes: tuple[NodeSpec, ...]
    edges: tuple[EdgeSpec, ...]

    def __post_init__(self):
        object.__setattr__(self, "model_config", _pair_items(self.model_config, "model configuration"))
        nodes = tuple(self.nodes)
        edges = tuple(self.edges)
        if any(not isinstance(node, NodeSpec) for node in nodes):
            raise ValueError("nodes must contain NodeSpec values")
        if any(not isinstance(edge, EdgeSpec) for edge in edges):
            raise ValueError("edges must contain EdgeSpec values")
        object.__setattr__(self, "nodes", tuple(sorted(nodes, key=lambda node: node.id)))
        object.__setattr__(self, "edges", tuple(sorted(
            edges, key=lambda edge: (edge.source, edge.source_port, edge.target,
                                     edge.target_port, edge.id))))

    @property
    def version(self) -> str:
        return self.schema_version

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
