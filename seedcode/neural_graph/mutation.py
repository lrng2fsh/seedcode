"""M2 bounded, function-preserving graph growth operators and morphism recording."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn

from seedcode.neural_graph.model import GraphCodeModel, _copy_module
from seedcode.neural_graph.morphism import MorphismRecord, state_dict_sha256
from seedcode.neural_graph.schema import EdgeSpec, GraphSpec, NodeSpec
from seedcode.neural_graph.validation import (
    MAX_GRAPH_PARAMETERS, GraphValidationError, estimate_parameter_count,
    validate_graph_spec,
)

SUPPORTED_OPERATIONS = ("insert_identity_block", "add_residual_adapter")


class GrowthNotImplementedError(NotImplementedError):
    pass


def _next_node_id(graph: GraphSpec, prefix: str) -> str:
    existing = {node.id for node in graph.nodes}
    index = 0
    while f"{prefix}_{index}" in existing:
        index += 1
    return f"{prefix}_{index}"


def _resolve_budget(value) -> int:
    budget = MAX_GRAPH_PARAMETERS if value is None else value
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("max_parameters must be a positive integer")
    return budget


def _split_edge(graph: GraphSpec, edge_id: str, new_node: NodeSpec, operation: str,
                *, seed: int, parent_checkpoint_sha256: str | None = None,
                max_parameters: int | None = None):
    budget = _resolve_budget(max_parameters)
    graph = validate_graph_spec(graph, max_parameters=budget)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    matches = [edge for edge in graph.edges if edge.id == edge_id]
    if len(matches) != 1:
        raise GraphValidationError(f"Unknown edge id: {edge_id}")
    edge = matches[0]
    new_id = new_node.id
    first = EdgeSpec(edge.source, new_id, source_port=edge.source_port, target_port="in")
    second = EdgeSpec(new_id, edge.target, source_port="out", target_port=edge.target_port)
    new_graph = GraphSpec(
        graph.schema_version, graph.model_config,
        tuple(graph.nodes) + (new_node,),
        tuple(e for e in graph.edges if e.id != edge.id) + (first, second))
    validate_graph_spec(new_graph, max_parameters=budget)
    added_nodes = (new_id,)
    added_edges = tuple(sorted((first.id, second.id)))
    removed_edges = (edge.id,)
    changed_ids = tuple(sorted(set(added_nodes) | set(added_edges) | set(removed_edges)))
    delta = (estimate_parameter_count(new_graph.config_dict(), new_graph.nodes) -
             estimate_parameter_count(graph.config_dict(), graph.nodes))
    record = MorphismRecord(
        operation=operation, parent_graph_sha256=graph.sha256,
        parent_checkpoint_sha256=parent_checkpoint_sha256, seed=seed,
        changed_ids=changed_ids, added_nodes=added_nodes, added_edges=added_edges,
        removed_edges=removed_edges, parameter_delta=delta,
        scope="graph_only", weight_preserving_initialization=False)
    return new_graph, record


def insert_identity_block(graph, edge_id: str, *, seed: int = 0,
                          parent_checkpoint_sha256: str | None = None,
                          max_parameters: int | None = None):
    """Insert a zero-output-projection transformer block on edge_id.

    Accepts GraphSpec (returns new GraphSpec, MorphismRecord with scope
    ``graph_only`` and no weights initialized) or GraphCodeModel (returns new
    GraphCodeModel, MorphismRecord with scope ``model`` and unchanged tensors
    copied by node ID).
    """
    if isinstance(graph, GraphCodeModel):
        return apply_morphism(graph, "insert_identity_block", edge_id, seed=seed,
                              max_parameters=max_parameters)
    if not isinstance(graph, GraphSpec):
        raise TypeError("graph must be GraphSpec or GraphCodeModel")
    budget = _resolve_budget(max_parameters)
    # Use an internal temporary name for allocation; _split_edge validates the final ID.
    node_id = _next_node_id(graph, "block")
    return _split_edge(graph, edge_id, NodeSpec(node_id, "transformer_block"),
                       "insert_identity_block", seed=seed,
                       parent_checkpoint_sha256=parent_checkpoint_sha256,
                       max_parameters=budget)


def add_residual_adapter(graph, edge_id: str, width: int, *, seed: int = 0,
                         parent_checkpoint_sha256: str | None = None,
                         max_parameters: int | None = None):
    """Insert a zero-output-projection residual adapter on edge_id.

    GraphSpec calls are topology-only (``graph_only`` scope).  GraphCodeModel
    calls perform weight-preserving model-level initialization.
    """
    if isinstance(graph, GraphCodeModel):
        return apply_morphism(graph, "add_residual_adapter", edge_id, width=width,
                              seed=seed, max_parameters=max_parameters)
    if not isinstance(graph, GraphSpec):
        raise TypeError("graph must be GraphSpec or GraphCodeModel")
    budget = _resolve_budget(max_parameters)
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= 4096:
        raise GraphValidationError("Invalid residual adapter width")
    node_id = _next_node_id(graph, "adapter")
    return _split_edge(graph, edge_id, NodeSpec(node_id, "residual_adapter", {"width": width}),
                       "add_residual_adapter", seed=seed,
                       parent_checkpoint_sha256=parent_checkpoint_sha256,
                       max_parameters=budget)


def apply_morphism(parent_model, operation: str, edge_id: str, *, width: int | None = None,
                   seed: int = 0, max_parameters: int | None = None):
    """Grow a GraphCodeModel, copying unchanged tensors by stable node ID."""
    if not isinstance(parent_model, GraphCodeModel):
        raise TypeError("parent_model must be a GraphCodeModel")
    if operation not in SUPPORTED_OPERATIONS:
        raise GrowthNotImplementedError(f"Unsupported growth operation: {operation}")
    budget = (parent_model.max_parameters if max_parameters is None
              else _resolve_budget(max_parameters))
    parent_checkpoint_hash = state_dict_sha256(parent_model)
    if operation == "insert_identity_block":
        new_graph, record = insert_identity_block(
            parent_model.graph, edge_id, seed=seed,
            parent_checkpoint_sha256=parent_checkpoint_hash,
            max_parameters=budget)
    else:
        if width is None:
            raise GraphValidationError("add_residual_adapter requires width")
        new_graph, record = add_residual_adapter(
            parent_model.graph, edge_id, width, seed=seed,
            parent_checkpoint_sha256=parent_checkpoint_hash,
            max_parameters=budget)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        child = GraphCodeModel(new_graph, max_parameters=budget)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    reference = next(parent_model.parameters())
    child.to(device=reference.device, dtype=reference.dtype)
    with torch.no_grad():
        _copy_module(child.tok_emb, parent_model.tok_emb)
        _copy_module(child.pos_emb, parent_model.pos_emb)
        _copy_module(child.ln_f, parent_model.ln_f)
        for node in parent_model.graph.nodes:
            if node.id in child.node_modules:
                _copy_module(child.node_modules[node.id], parent_model.node_modules[node.id])
        child.head.weight = child.tok_emb.weight
    new_id = record.added_nodes[0]
    new_module = child.node_modules[new_id]
    if operation == "insert_identity_block":
        nn.init.zeros_(new_module.attn.proj.weight)
        nn.init.zeros_(new_module.attn.proj.bias)
        nn.init.zeros_(new_module.mlp[2].weight)
        nn.init.zeros_(new_module.mlp[2].bias)
    elif operation == "add_residual_adapter":
        nn.init.zeros_(new_module.up.weight)
        nn.init.zeros_(new_module.up.bias)
    child.train(parent_model.training)
    parent_keys = set(parent_model.state_dict())
    child_keys = set(child.state_dict())
    mapping = tuple(sorted((key, key if key in parent_keys else None) for key in child_keys))
    record = replace(record, tensor_mapping=mapping,
                     parameter_delta=child.param_count() - parent_model.param_count(),
                     scope="model", weight_preserving_initialization=True)
    return child, record


def apply_random_growth(parent_model, operation: str, edge_id: str, *,
                        width: int | None = None, seed: int = 0,
                        max_parameters: int | None = None):
    """Grow topology with a freshly random-initialized child (experimental control)."""
    if not isinstance(parent_model, GraphCodeModel):
        raise TypeError("parent_model must be a GraphCodeModel")
    if operation not in SUPPORTED_OPERATIONS:
        raise GrowthNotImplementedError(f"Unsupported growth operation: {operation}")
    budget = (parent_model.max_parameters if max_parameters is None
              else _resolve_budget(max_parameters))
    parent_checkpoint_hash = state_dict_sha256(parent_model)
    if operation == "insert_identity_block":
        new_graph, record = insert_identity_block(
            parent_model.graph, edge_id, seed=seed,
            parent_checkpoint_sha256=parent_checkpoint_hash,
            max_parameters=budget)
    else:
        if width is None:
            raise GraphValidationError("add_residual_adapter requires width")
        new_graph, record = add_residual_adapter(
            parent_model.graph, edge_id, width, seed=seed,
            parent_checkpoint_sha256=parent_checkpoint_hash,
            max_parameters=budget)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        child = GraphCodeModel(new_graph, max_parameters=budget)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    reference = next(parent_model.parameters())
    child.to(device=reference.device, dtype=reference.dtype)
    child.head.weight = child.tok_emb.weight
    child.train(parent_model.training)
    mapping = tuple(sorted((key, None) for key in child.state_dict()))
    record = replace(record, tensor_mapping=mapping,
                     parameter_delta=child.param_count() - parent_model.param_count(),
                     parent_checkpoint_sha256=parent_checkpoint_hash,
                     scope="model", weight_preserving_initialization=False)
    return child, record


def apply_morphism_plan(parent_model, operations: Iterable[Mapping[str, Any]], *,
                        max_parameters: int | None = None):
    """Apply multiple growth operations transactionally (parent untouched on failure)."""
    if not isinstance(parent_model, GraphCodeModel):
        raise TypeError("parent_model must be a GraphCodeModel")
    candidate = parent_model
    records = []
    budget = max_parameters if max_parameters is not None else parent_model.max_parameters
    for operation_spec in operations:
        if not isinstance(operation_spec, Mapping):
            raise TypeError("Each growth operation must be a mapping")
        operation = operation_spec.get("operation")
        edge_id = operation_spec.get("edge_id")
        if not isinstance(operation, str) or not isinstance(edge_id, str):
            raise ValueError("Growth operation requires operation and edge_id")
        seed = operation_spec.get("seed", 0)
        width = operation_spec.get("width")
        initialization = operation_spec.get("initialization", "preserving")
        if initialization == "preserving":
            child, record = apply_morphism(
                candidate, operation, edge_id, width=width, seed=seed,
                max_parameters=budget)
        elif initialization == "random":
            child, record = apply_random_growth(
                candidate, operation, edge_id, width=width, seed=seed,
                max_parameters=budget)
        else:
            raise ValueError(f"Unsupported growth initialization: {initialization}")
        candidate = child
        records.append(record)
    return candidate, tuple(records)


def mutate_graph(graph, operation: str, edge_id: str, *, width: int | None = None,
                 seed: int = 0, max_parameters: int | None = None):
    if operation == "insert_identity_block":
        return insert_identity_block(graph, edge_id, seed=seed, max_parameters=max_parameters)
    if operation == "add_residual_adapter":
        return add_residual_adapter(graph, edge_id, width, seed=seed,
                                    max_parameters=max_parameters)
    raise GrowthNotImplementedError(f"Unsupported growth operation: {operation}")
