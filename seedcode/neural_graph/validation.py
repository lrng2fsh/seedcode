"""Graph specification validation, topological ordering and parameter-budget checks."""
from __future__ import annotations

import heapq
import keyword
import math
import re
from collections import defaultdict

import torch.nn as nn

from seedcode.neural_graph.schema import (
    GRAPH_SCHEMA_VERSION, MODEL_CONFIG_KEYS, NODE_TYPES, GraphSpec,
)

MAX_GRAPH_PARAMETERS = 5_000_000
NODE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
EDGE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
SUM_PORT = re.compile(r"in([0-9]+)\Z")
RESERVED_NODE_IDS = frozenset(
    set(dir(nn.ModuleDict)) | set(dir(nn.Module)) |
    {"config", "graph", "spec", "node_modules", "tok_emb", "pos_emb", "drop",
     "ln_f", "head", "training"}
)


class GraphValidationError(ValueError):
    pass


def _require_int(name, value, low, high=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise GraphValidationError(f"{name} must be an integer")
    if value < low or (high is not None and value > high):
        raise GraphValidationError(f"{name} out of range")
    return value


def _validate_model_config(config):
    if set(config) != set(MODEL_CONFIG_KEYS):
        raise GraphValidationError("Invalid model_config keys")
    vocab = _require_int("vocab_size", config["vocab_size"], 1)
    context = _require_int("context_length", config["context_length"], 1)
    hidden = _require_int("hidden_size", config["hidden_size"], 1)
    layers = _require_int("num_layers", config["num_layers"], 0)
    heads = _require_int("num_heads", config["num_heads"], 1)
    if hidden % heads != 0:
        raise GraphValidationError("hidden_size must be divisible by num_heads")
    dropout = config["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise GraphValidationError("dropout must be a number")
    dropout = float(dropout)
    if not math.isfinite(dropout) or not 0.0 <= dropout <= 1.0:
        raise GraphValidationError("dropout must be between 0 and 1")
    activation = config["activation"]
    if activation not in ("gelu", "relu"):
        raise GraphValidationError("Unsupported activation")
    return {"vocab_size": vocab, "context_length": context, "hidden_size": hidden,
            "num_layers": layers, "num_heads": heads, "dropout": dropout,
            "activation": activation}


def _validate_nodes(spec):
    if not spec.nodes:
        raise GraphValidationError("Graph has no nodes")
    ids = [node.id for node in spec.nodes]
    if len(ids) != len(set(ids)):
        raise GraphValidationError("Duplicate node IDs")
    by_id = {}
    for node in spec.nodes:
        if (not isinstance(node.id, str) or not NODE_ID.fullmatch(node.id) or
                keyword.iskeyword(node.id) or node.id in RESERVED_NODE_IDS):
            raise GraphValidationError(f"Invalid node id: {node.id!r}")
        if node.type not in NODE_TYPES:
            raise GraphValidationError(f"Unsupported node type: {node.type}")
        params = node.params_dict()
        if node.type in ("input", "output", "identity", "transformer_block", "sum"):
            if params:
                raise GraphValidationError(f"Node {node.id} does not accept params")
        elif node.type == "residual_adapter":
            if set(params) != {"width"}:
                raise GraphValidationError("residual_adapter requires only width")
            _require_int("width", params["width"], 1, 4096)
        by_id[node.id] = node
    inputs = [node for node in spec.nodes if node.type == "input"]
    outputs = [node for node in spec.nodes if node.type == "output"]
    if len(inputs) != 1:
        raise GraphValidationError("Graph requires exactly one input node")
    if len(outputs) != 1:
        raise GraphValidationError("Graph requires exactly one output node")
    return by_id, inputs[0].id, outputs[0].id


def _validate_edges(spec, by_id):
    seen = set()
    edge_ids = set()
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    for edge in spec.edges:
        if not isinstance(edge.id, str) or not EDGE_ID.fullmatch(edge.id):
            raise GraphValidationError(f"Invalid edge id: {edge.id!r}")
        if edge.id in edge_ids:
            raise GraphValidationError("Duplicate edge ID")
        edge_ids.add(edge.id)
        key = (edge.source, edge.source_port, edge.target, edge.target_port)
        if key in seen:
            raise GraphValidationError("Duplicate edge")
        seen.add(key)
        if edge.source not in by_id or edge.target not in by_id:
            raise GraphValidationError("Edge references unknown node")
        if edge.source == edge.target:
            raise GraphValidationError("Self edges are not allowed")
        source, target = by_id[edge.source], by_id[edge.target]
        if edge.source_port != "out" or source.type == "output":
            raise GraphValidationError("Invalid source port")
        if not isinstance(edge.target_port, str):
            raise GraphValidationError("Invalid target port")
        incoming[edge.target].append(edge)
        outgoing[edge.source].append(edge)
    input_id = next(node.id for node in spec.nodes if node.type == "input")
    output_id = next(node.id for node in spec.nodes if node.type == "output")
    if incoming[input_id]:
        raise GraphValidationError("Input node cannot have incoming edges")
    if outgoing[output_id]:
        raise GraphValidationError("Output node cannot have outgoing edges")
    for node in spec.nodes:
        edges_in = incoming[node.id]
        if node.type == "input":
            continue
        if node.type == "output":
            if len(edges_in) != 1 or edges_in[0].target_port != "in":
                raise GraphValidationError("Output requires exactly one 'in' edge")
        elif node.type == "sum":
            if len(edges_in) < 2:
                raise GraphValidationError("Sum requires at least two inputs")
            ports = []
            for edge in edges_in:
                match = SUM_PORT.fullmatch(edge.target_port)
                if not match:
                    raise GraphValidationError("Invalid sum input port")
                ports.append(int(match.group(1)))
            if sorted(ports) != list(range(len(ports))):
                raise GraphValidationError("Sum input ports must be contiguous from in0")
        else:
            if len(edges_in) != 1 or edges_in[0].target_port != "in":
                raise GraphValidationError(f"Node {node.id} requires exactly one 'in' edge")
    return incoming, outgoing


def topological_order(spec: GraphSpec) -> tuple[str, ...]:
    """Deterministic Kahn topological order (node-id tie breaking)."""
    ids = sorted(node.id for node in spec.nodes)
    indegree = {node_id: 0 for node_id in ids}
    outgoing = defaultdict(list)
    for edge in spec.edges:
        if edge.source not in indegree or edge.target not in indegree:
            raise GraphValidationError("Edge references unknown node")
        outgoing[edge.source].append(edge.target)
        indegree[edge.target] += 1
    ready = [node_id for node_id in ids if indegree[node_id] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node_id = heapq.heappop(ready)
        order.append(node_id)
        for target in sorted(outgoing[node_id]):
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, target)
    if len(order) != len(ids):
        raise GraphValidationError("Graph contains a cycle")
    return tuple(order)


def _reachable(start, adjacency):
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(adjacency[node])
    return seen


def transformer_block_count(spec: GraphSpec) -> int:
    """Graph topology is authoritative for layer count; config.num_layers is metadata/synced."""
    return sum(node.type == "transformer_block" for node in spec.nodes)


def estimate_parameter_count(config, nodes):
    hidden = config["hidden_size"]
    params = config["vocab_size"] * hidden + config["context_length"] * hidden + 2 * hidden
    for node in nodes:
        if node.type == "transformer_block":
            params += 12 * hidden * hidden + 13 * hidden
        elif node.type == "residual_adapter":
            width = node.params_dict()["width"]
            params += 2 * hidden * width + width + hidden
    return params


def validate_graph_spec(spec: GraphSpec, *, max_parameters: int = MAX_GRAPH_PARAMETERS) -> GraphSpec:
    if not isinstance(spec, GraphSpec):
        raise GraphValidationError("Expected GraphSpec")
    if spec.schema_version != GRAPH_SCHEMA_VERSION:
        raise GraphValidationError(f"Unsupported schema version: {spec.schema_version}")
    _require_int("max_parameters", max_parameters, 1)
    config = _validate_model_config(spec.config_dict())
    by_id, input_id, output_id = _validate_nodes(spec)
    incoming, outgoing = _validate_edges(spec, by_id)
    topological_order(spec)
    forward_adj = {node_id: [edge.target for edge in outgoing[node_id]] for node_id in by_id}
    reverse_adj = {node_id: [edge.source for edge in incoming[node_id]] for node_id in by_id}
    if _reachable(input_id, forward_adj) != set(by_id):
        raise GraphValidationError("Graph has nodes unreachable from input")
    if _reachable(output_id, reverse_adj) != set(by_id):
        raise GraphValidationError("Graph has nodes that cannot reach output")
    total = estimate_parameter_count(config, spec.nodes)
    if total > max_parameters:
        raise GraphValidationError(f"Graph parameter budget exceeded: {total} > {max_parameters}")
    return spec
