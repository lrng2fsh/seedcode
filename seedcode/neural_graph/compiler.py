"""Validator-driven compiler turning a GraphSpec into executable PyTorch modules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn as nn

from seedcode.core.config import ModelConfig
from seedcode.neural_graph.nodes import build_node_module
from seedcode.neural_graph.schema import EdgeSpec, GraphSpec
from seedcode.neural_graph.validation import (
    MAX_GRAPH_PARAMETERS, topological_order, transformer_block_count, validate_graph_spec,
)


@dataclass
class CompiledGraph:
    spec: GraphSpec
    config: ModelConfig
    order: tuple[str, ...]
    incoming: dict[str, tuple[EdgeSpec, ...]]
    node_types: dict[str, str]
    modules: nn.ModuleDict

    def execute_hidden(self, x: torch.Tensor) -> torch.Tensor:
        values: dict[str, torch.Tensor] = {}
        for node_id in self.order:
            node_type = self.node_types[node_id]
            edges = self.incoming[node_id]
            if node_type == "input":
                values[node_id] = x
            elif node_type == "output":
                values[node_id] = values[edges[0].source]
            else:
                tensors = [values[edge.source] for edge in edges]
                if node_type == "sum":
                    values[node_id] = self.modules[node_id](tensors)
                else:
                    values[node_id] = self.modules[node_id](tensors[0])
        output_id = next(node_id for node_id, kind in self.node_types.items() if kind == "output")
        return values[output_id]


def compile_graph(spec: GraphSpec, *, max_parameters: int = MAX_GRAPH_PARAMETERS) -> CompiledGraph:
    spec = validate_graph_spec(spec, max_parameters=max_parameters)
    config_values = spec.config_dict()
    # Topology is authoritative; synchronize the wrapper config to the block count.
    config_values["num_layers"] = transformer_block_count(spec)
    config = ModelConfig(**config_values)
    order = topological_order(spec)
    incoming: dict[str, list[EdgeSpec]] = defaultdict(list)
    for edge in spec.edges:
        incoming[edge.target].append(edge)
    by_id = {node.id: node for node in spec.nodes}
    ordered_incoming = {}
    for node_id, node in by_id.items():
        edges = incoming.get(node_id, [])
        if node.type == "sum":
            edges = sorted(edges, key=lambda edge: int(edge.target_port[2:]))
        ordered_incoming[node_id] = tuple(edges)
    modules = nn.ModuleDict({
        node.id: build_node_module(node, config)
        for node in sorted(spec.nodes, key=lambda node: node.id)
    })
    return CompiledGraph(spec=spec, config=config, order=order,
                         incoming=ordered_incoming,
                         node_types={node.id: node.type for node in spec.nodes},
                         modules=modules)
