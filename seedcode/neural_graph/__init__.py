"""Adaptive neural graph package (M1: equivalent graph model)."""
from seedcode.neural_graph.model import GraphCodeModel
from seedcode.neural_graph.morphism import MorphismRecord, build_morphism_record, state_dict_sha256
from seedcode.neural_graph.mutation import (
    SUPPORTED_OPERATIONS, GrowthNotImplementedError, add_residual_adapter, apply_morphism,
    insert_identity_block, mutate_graph,
)
from seedcode.neural_graph.schema import (
    GRAPH_SCHEMA_VERSION, EdgeSpec, GraphSpec, NodeSpec, canonical_json, spec_sha256,
)
from seedcode.neural_graph.validation import (
    MAX_GRAPH_PARAMETERS, GraphValidationError, topological_order, transformer_block_count,
    validate_graph_spec,
)

__all__ = [
    "GraphCodeModel", "GraphSpec", "NodeSpec", "EdgeSpec", "GRAPH_SCHEMA_VERSION",
    "MAX_GRAPH_PARAMETERS", "GraphValidationError", "canonical_json", "spec_sha256",
    "topological_order", "transformer_block_count", "validate_graph_spec",
    "MorphismRecord", "build_morphism_record", "state_dict_sha256",
    "SUPPORTED_OPERATIONS", "GrowthNotImplementedError", "insert_identity_block",
    "add_residual_adapter", "apply_morphism", "mutate_graph",
]
