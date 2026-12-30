"""M4.1 function-preserving growth helpers, including no-graph conventional control."""
from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn

from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.morphism import state_dict_sha256
from seedcode.neural_graph.mutation import apply_morphism
from seedcode.neural_graph.persistence import preserve_rng_state


def conventional_grow_transformer(parent: TinyCodeModel, *, seed: int = 0):
    """Conventional no-graph function-preserving layer growth.

    Appends a zero-output-projection TransformerBlock to a new TinyCodeModel,
    copying every pre-existing exact-shaped parameter/buffer. Existing outputs
    are preserved at insertion; no GraphCodeModel/graph execution is used.
    """
    if not isinstance(parent, TinyCodeModel):
        raise TypeError("parent must be a TinyCodeModel")
    new_config = replace(parent.config, num_layers=parent.config.num_layers + 1)
    reference = next(parent.parameters())
    with preserve_rng_state():
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        child = TinyCodeModel(new_config).to(device=reference.device, dtype=reference.dtype)
        child.train(parent.training)
        with torch.no_grad():
            parent_state = parent.state_dict()
            child_state = child.state_dict()
            partial = {key: value for key, value in parent_state.items()
                       if key in child_state and child_state[key].shape == value.shape}
            child.load_state_dict(partial, strict=False)
            child.head.weight = child.tok_emb.weight
            new_block = child.blocks[-1]
            nn.init.zeros_(new_block.attn.proj.weight)
            nn.init.zeros_(new_block.attn.proj.bias)
            nn.init.zeros_(new_block.mlp[2].weight)
            nn.init.zeros_(new_block.mlp[2].bias)
    return child


def find_growth_edge(graph, *, source: str | None = None, target: str | None = None):
    matches = [
        edge for edge in graph.edges
        if (source is None or edge.source == source)
        and (target is None or edge.target == target)
    ]
    if not matches:
        raise ValueError("No matching edge available for growth")
    return sorted(matches, key=lambda edge: edge.id)[0]


def grow_graph_identity(parent_model, *, seed: int = 0):
    edge = find_growth_edge(parent_model.graph, source="input")
    return apply_morphism(parent_model, "insert_identity_block", edge.id, seed=seed)


def choose_targeted_adapter_edge(model, node_gradient_stats):
    """Choose an edge whose source node has highest diagnostic gradient activity."""
    graph = model.graph
    candidates = []
    for edge in graph.edges:
        score = float(node_gradient_stats.get(edge.source, 0.0))
        candidates.append((-score, edge.id, edge))
    if not candidates:
        raise ValueError("Graph has no edges for targeted adapter")
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def grow_graph_targeted_adapter(parent_model, node_gradient_stats, *, width: int,
                                seed: int = 0):
    edge = choose_targeted_adapter_edge(parent_model, node_gradient_stats)
    child, record = apply_morphism(
        parent_model, "add_residual_adapter", edge.id, width=width, seed=seed)
    return child, record, edge.id
