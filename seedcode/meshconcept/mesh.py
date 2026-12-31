"""Directed acyclic execution graphs for deterministic micro-model composition.

Phase 1 supports acyclic graphs only: no recurrence, no autonomous graph
generation and no unrestricted model-to-model messaging.  Graph utilities
validate topology, interface compatibility and execution limits before any
model is activated.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Mapping

from seedcode.meshconcept.contracts import ModelRecord
from seedcode.meshconcept.registry import ModelRegistry
from seedcode.meshconcept.router import OracleRouter


class GraphValidationError(ValueError):
    """Raised for structurally invalid or incompatible execution graphs."""


class GraphCycleError(GraphValidationError):
    """Raised when an execution graph contains a directed cycle."""


class ExecutionLimitError(GraphValidationError):
    """Raised when a graph exceeds configured execution limits."""


@dataclass(frozen=True)
class ExecutionLimits:
    """Hard limits enforced before graph execution."""

    max_nodes: int = 64
    max_inputs: int = 16
    max_depth: int = 32
    max_activated_models: int = 64
    max_outputs: int = 8

    def __post_init__(self) -> None:
        for name in ("max_nodes", "max_inputs", "max_depth", "max_activated_models", "max_outputs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_nodes": self.max_nodes,
            "max_inputs": self.max_inputs,
            "max_depth": self.max_depth,
            "max_activated_models": self.max_activated_models,
            "max_outputs": self.max_outputs,
        }


@dataclass(frozen=True)
class GraphNode:
    """One micro-model invocation inside an execution graph.

    ``inputs`` are references to external input names or to other node ids.
    They are placed in order into the model's input-vector operand slots.
    ``capability`` is an optional oracle-routing label verified against the
    model's manually assigned capabilities.
    """

    node_id: str
    model_id: str
    inputs: tuple[str, ...]
    capability: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise GraphValidationError("node_id must be a non-empty string")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise GraphValidationError("model_id must be a non-empty string")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if not self.inputs:
            raise GraphValidationError(f"node {self.node_id!r} must have at least one input")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "model_id": self.model_id,
            "inputs": list(self.inputs),
            "capability": self.capability,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GraphNode":
        return cls(
            node_id=data["node_id"],
            model_id=data["model_id"],
            inputs=tuple(data["inputs"]),
            capability=data.get("capability"),
        )


@dataclass
class ExecutionGraph:
    graph_id: str
    input_names: tuple[str, ...]
    nodes: tuple[GraphNode, ...]
    outputs: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.graph_id, str) or not self.graph_id:
            raise GraphValidationError("graph_id must be a non-empty string")
        object.__setattr__(self, "input_names", tuple(self.input_names))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        self.outputs = dict(self.outputs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "input_names": list(self.input_names),
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": dict(self.outputs),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionGraph":
        return cls(
            graph_id=data["graph_id"],
            input_names=tuple(data["input_names"]),
            nodes=tuple(GraphNode.from_dict(item) for item in data["nodes"]),
            outputs=dict(data["outputs"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ExecutionPlan:
    graph_id: str
    order: tuple[str, ...]
    depth_by_node: dict[str, int]
    graph_depth: int
    activated_model_ids: tuple[str, ...]
    output_refs: dict[str, str]
    node_map: dict[str, GraphNode]
    limits: ExecutionLimits


def _would_have_cycle(graph: ExecutionGraph, node_map: dict[str, GraphNode],
                      output_refs: dict[str, str], external: set[str]) -> bool:
    # Depth-first search for reporting precise cycle errors.
    state: dict[str, int] = {}

    def visit(ref: str) -> bool:
        if ref in external:
            return False
        if state.get(ref) == 1:
            return True
        if state.get(ref) == 2:
            return False
        state[ref] = 1
        for child in node_map[ref].inputs:
            if child not in external and visit(child):
                return True
        state[ref] = 2
        return False

    for output_ref in output_refs.values():
        if output_ref not in external and visit(output_ref):
            return True
    for node_id in node_map:
        if node_id not in state and visit(node_id):
            return True
    return False


def topological_order(graph: ExecutionGraph) -> tuple[str, ...]:
    """Return a deterministic dependency order or raise on invalid graphs/cycles."""
    external = set(graph.input_names)
    node_map = {node.node_id: node for node in graph.nodes}
    index = {node.node_id: i for i, node in enumerate(graph.nodes)}
    indegree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {node_id: [] for node_id in node_map}
    for node in graph.nodes:
        count = 0
        for source in node.inputs:
            if source in external:
                continue
            if source not in node_map:
                raise GraphValidationError(
                    f"node {node.node_id!r} references unknown source {source!r}")
            if source == node.node_id:
                raise GraphCycleError(f"node {node.node_id!r} references itself")
            count += 1
            dependents[source].append(node.node_id)
        indegree[node.node_id] = count
    ready = [(index[node_id], node_id) for node_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        _, node_id = heapq.heappop(ready)
        order.append(node_id)
        for dependent in dependents[node_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (index[dependent], dependent))
    if len(order) != len(node_map):
        raise GraphCycleError(f"execution graph {graph.graph_id!r} contains a cycle")
    return tuple(order)


def validate_graph(graph: ExecutionGraph, *, registry: ModelRegistry | None = None,
                   limits: ExecutionLimits | None = None) -> ExecutionPlan:
    """Validate graph structure, interfaces, limits and model compatibility."""
    limits = limits or ExecutionLimits()
    if not isinstance(graph, ExecutionGraph):
        raise GraphValidationError("graph must be an ExecutionGraph")
    if not graph.input_names:
        raise GraphValidationError("graph must declare at least one external input")
    if any(not isinstance(name, str) or not name for name in graph.input_names):
        raise GraphValidationError("input names must be non-empty strings")
    if len(set(graph.input_names)) != len(graph.input_names):
        raise GraphValidationError("duplicate external input names")
    if len(graph.input_names) > limits.max_inputs:
        raise ExecutionLimitError(
            f"graph has {len(graph.input_names)} inputs; limit is {limits.max_inputs}")
    if not graph.nodes:
        raise GraphValidationError("graph must contain at least one model node")
    if len(graph.nodes) > limits.max_nodes:
        raise ExecutionLimitError(f"graph has {len(graph.nodes)} nodes; limit is {limits.max_nodes}")
    if not isinstance(graph.outputs, dict) or not graph.outputs:
        raise GraphValidationError("graph must declare at least one output")
    if len(graph.outputs) > limits.max_outputs:
        raise ExecutionLimitError(
            f"graph has {len(graph.outputs)} outputs; limit is {limits.max_outputs}")

    external = set(graph.input_names)
    node_map: dict[str, GraphNode] = {}
    for node in graph.nodes:
        if node.node_id in node_map:
            raise GraphValidationError(f"duplicate node id: {node.node_id!r}")
        if node.node_id in external:
            raise GraphValidationError(
                f"node id {node.node_id!r} collides with an external input name")
        node_map[node.node_id] = node

    output_refs: dict[str, str] = {}
    for output_name, ref in graph.outputs.items():
        if not isinstance(output_name, str) or not output_name:
            raise GraphValidationError("output names must be non-empty strings")
        if ref not in node_map and ref not in external:
            raise GraphValidationError(
                f"output {output_name!r} references unknown node or input {ref!r}")
        output_refs[output_name] = ref

    for node in graph.nodes:
        for source in node.inputs:
            if source not in node_map and source not in external:
                raise GraphValidationError(
                    f"node {node.node_id!r} references unknown source {source!r}")

    if _would_have_cycle(graph, node_map, output_refs, external):
        raise GraphCycleError(f"execution graph {graph.graph_id!r} contains a cycle")
    order = topological_order(graph)

    # Every node must contribute to an output (avoid activating irrelevant models).
    needed: set[str] = set()
    stack = [ref for ref in output_refs.values() if ref in node_map]
    while stack:
        node_id = stack.pop()
        if node_id in needed:
            continue
        needed.add(node_id)
        for source in node_map[node_id].inputs:
            if source in node_map:
                stack.append(source)
    unused = [node_id for node_id in node_map if node_id not in needed]
    if unused:
        raise GraphValidationError(f"graph contains nodes that do not reach an output: {unused}")

    # Depth and interface/model compatibility.
    depth_by_node: dict[str, int] = {}
    records: dict[str, ModelRecord] = {}
    for node_id in order:
        node = node_map[node_id]
        depth = 1
        for source in node.inputs:
            if source in node_map:
                depth = max(depth, depth_by_node[source] + 1)
        depth_by_node[node_id] = depth
        if registry is not None:
            if not registry.has(node.model_id):
                raise GraphValidationError(f"unknown model id in graph: {node.model_id!r}")
            record = registry.get(node.model_id)
            if record.status == "retired":
                raise GraphValidationError(f"graph references retired model: {node.model_id!r}")
            if node.capability is not None and node.capability not in record.capabilities:
                raise GraphValidationError(
                    f"model {node.model_id!r} lacks capability {node.capability!r}")
            arity = record.input_contract.arity
            if len(node.inputs) != arity:
                raise GraphValidationError(
                    f"node {node_id!r} supplies {len(node.inputs)} input(s) but model "
                    f"{node.model_id!r} requires arity {arity}")
            records[node_id] = record
        for source in node.inputs:
            if source in node_map:
                source_record = records.get(source)
                if source_record is not None and registry is not None:
                    record = records[node_id]
                    if (source_record.output_contract.schema_id
                            != record.input_contract.schema_id):
                        raise GraphValidationError(
                            f"schema mismatch on edge {source!r} -> {node_id!r}: "
                            f"{source_record.output_contract.schema_id!r} vs "
                            f"{record.input_contract.schema_id!r}")

    graph_depth = max(depth_by_node.values()) if depth_by_node else 0
    if graph_depth > limits.max_depth:
        raise ExecutionLimitError(
            f"graph depth {graph_depth} exceeds limit {limits.max_depth}")

    activated_models: list[str] = []
    seen_models: set[str] = set()
    for node_id in order:
        model_id = node_map[node_id].model_id
        if model_id not in seen_models:
            seen_models.add(model_id)
            activated_models.append(model_id)
    if len(activated_models) > limits.max_activated_models:
        raise ExecutionLimitError(
            f"graph activates {len(activated_models)} models; limit is "
            f"{limits.max_activated_models}")

    return ExecutionPlan(
        graph_id=graph.graph_id,
        order=order,
        depth_by_node=depth_by_node,
        graph_depth=graph_depth,
        activated_model_ids=tuple(activated_models),
        output_refs=output_refs,
        node_map=node_map,
        limits=limits,
    )


class Mesh:
    """Facade binding a registry, optional oracle router and executor."""

    def __init__(self, registry: ModelRegistry, *, router: OracleRouter | None = None,
                 device: str = "cpu", limits: ExecutionLimits | None = None):
        from seedcode.meshconcept.executor import MeshExecutor

        self.registry = registry
        self.router = router or OracleRouter(registry)
        self.limits = limits or ExecutionLimits()
        self.executor = MeshExecutor(registry, device=device, limits=self.limits)

    def execute(self, graph: ExecutionGraph, inputs: Mapping[str, Any], *,
                trace_id: str | None = None, record_messages: bool = False):
        return self.executor.execute(graph, inputs, trace_id=trace_id,
                                     record_messages=record_messages)
