"""Immutable, canonically serializable adaptive neural graph specification (v2).

Graph topology is authoritative for layer count: ``model_config['num_layers']``
is retained as source metadata, while ``GraphCodeModel.config.num_layers`` is
synchronized to the number of ``transformer_block`` nodes by the compiler.

Schema v2 requires explicit edge IDs.  Legacy v1 graphs (including original M1
graphs whose edges had no ``id`` field) are upgraded only through
``migrate_graph_dict`` with verification of the original graph hash.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

GRAPH_SCHEMA_VERSION = "adaptive-neural-graph-v2"
LEGACY_GRAPH_SCHEMA_VERSIONS = ("adaptive-neural-graph-v1",)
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


class GraphMigrationError(ValueError):
    """Raised when a legacy graph cannot be verified or migrated safely."""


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
    def from_dict(cls, data: Mapping[str, Any], *, require_id: bool = True) -> "EdgeSpec":
        if not isinstance(data, Mapping):
            raise ValueError("Invalid edge object")
        required = {"id", "source", "target", "source_port", "target_port"}
        if require_id:
            if set(data) != required:
                raise ValueError(
                    "Invalid edge object: id is required in current schema; "
                    "legacy graphs must be upgraded with migrate_graph_dict")
        elif set(data) not in (required, required - {"id"}):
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
        if not isinstance(data["schema_version"], str):
            raise ValueError("Invalid schema version")
        return cls(
            data["schema_version"],
            data["model_config"],
            tuple(NodeSpec.from_dict(node) for node in data["nodes"]),
            tuple(EdgeSpec.from_dict(edge) for edge in data["edges"]),
        )


def spec_sha256(spec: GraphSpec) -> str:
    return spec.sha256


def _legacy_edges(data: Mapping[str, Any]) -> tuple[tuple[EdgeSpec, ...], bool]:
    raw_edges = data["edges"]
    if not isinstance(raw_edges, (list, tuple)):
        raise GraphMigrationError("edges must be a list")
    has_id = []
    for edge in raw_edges:
        if not isinstance(edge, Mapping):
            raise GraphMigrationError("Invalid edge object")
        has_id.append("id" in edge)
    if any(has_id) and not all(has_id):
        raise GraphMigrationError("Legacy graph mixes edges with and without IDs")
    with_ids = all(has_id)
    edges = tuple(EdgeSpec.from_dict(edge, require_id=with_ids) for edge in raw_edges)
    return edges, with_ids


def legacy_graph_sha256(data: Mapping[str, Any]) -> str:
    """Hash a v1 graph exactly as its producing M1 code did.

    Original M1 graphs had no edge IDs and sorted edges by endpoints; the later
    M1 review fix added edge IDs and sorted by endpoint plus ID.  Both legacy
    forms are normalized here for original-hash verification before migration.
    """
    if not isinstance(data, Mapping) or set(data) != {
            "schema_version", "model_config", "nodes", "edges"}:
        raise GraphMigrationError("Invalid graph object")
    nodes_raw = data["nodes"]
    if not isinstance(nodes_raw, (list, tuple)):
        raise GraphMigrationError("nodes must be a list")
    nodes = tuple(sorted((NodeSpec.from_dict(node) for node in nodes_raw),
                         key=lambda node: node.id))
    edges, with_ids = _legacy_edges(data)
    if with_ids:
        edges = tuple(sorted(
            edges, key=lambda edge: (edge.source, edge.source_port, edge.target,
                                     edge.target_port, edge.id)))
        edge_dicts = [edge.to_dict() for edge in edges]
    else:
        edges = tuple(sorted(
            edges, key=lambda edge: (edge.source, edge.source_port, edge.target,
                                     edge.target_port)))
        edge_dicts = [{"source": edge.source, "target": edge.target,
                       "source_port": edge.source_port, "target_port": edge.target_port}
                      for edge in edges]
    config = {key: _unfreeze(value)
              for key, value in _pair_items(data["model_config"], "model configuration")}
    payload = {
        "schema_version": data["schema_version"],
        "model_config": config,
        "nodes": [node.to_dict() for node in nodes],
        "edges": edge_dicts,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def migrate_graph_dict(data: Mapping[str, Any], *,
                       expected_sha256: str | None = None) -> GraphSpec:
    """Return a current-schema GraphSpec from graph JSON.

    Current-schema graphs are verified against ``expected_sha256`` when given.
    Legacy v1 graphs REQUIRE ``expected_sha256`` and are verified against the
    hash of the original legacy payload before deterministic edge IDs and the
    v2 schema version are added.
    """
    if not isinstance(data, Mapping) or set(data) != {
            "schema_version", "model_config", "nodes", "edges"}:
        raise GraphMigrationError("Invalid graph object")
    version = data.get("schema_version")
    if not isinstance(version, str):
        raise GraphMigrationError("Invalid schema version")
    if version == GRAPH_SCHEMA_VERSION:
        spec = GraphSpec.from_dict(data)
        if expected_sha256 is not None and spec.sha256 != expected_sha256:
            raise GraphMigrationError("Graph specification hash mismatch")
        return spec
    if version not in LEGACY_GRAPH_SCHEMA_VERSIONS:
        raise GraphMigrationError(f"Unsupported schema version: {version}")
    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise GraphMigrationError(
            "Legacy graph migration requires the original expected_sha256 for verification")
    original_sha = legacy_graph_sha256(data)
    if original_sha != expected_sha256:
        raise GraphMigrationError(
            "Legacy graph hash mismatch before migration; refusing to add edge IDs")
    nodes_raw = data["nodes"]
    nodes = tuple(NodeSpec.from_dict(node) for node in nodes_raw)
    edges, _ = _legacy_edges(data)
    # EdgeSpec generates deterministic IDs when legacy edges had none.
    spec = GraphSpec(
        GRAPH_SCHEMA_VERSION,
        data["model_config"],
        nodes,
        edges,
    )
    return spec
