"""MeshConcept: distributed micro-model intelligence research (Phase 1).

Independent miniature neural networks that own their weights, communicate
through a standardized vector contract and execute inside deterministic DAGs.
Phase 1 implements M0 (independent primitives), M1 (model communication) and
M2 (compositional generalization) with mandatory baselines and a basic
knowledge-retention experiment.  Deferred milestones (learned routing, dynamic
allocation, NCM, full continual learning, large-scale sparse activation) are not
implemented.

This package intentionally does not depend on SeedCode's transformer
architecture, evolutionary engine or recursive self-improvement engine.
"""
from seedcode.meshconcept.config import (
    MeshConceptConfig, MeshTrainingConfig, MicroArchitectureConfig,
)
from seedcode.meshconcept.contracts import (
    CapabilitySpec, ContractViolationError, INPUT_CONTRACT, ModelRecord,
    OUTPUT_CONTRACT, VECTOR8_DIM, VECTOR8_SCHEMA_ID,
)
from seedcode.meshconcept.executor import ExecutionTrace, MeshExecutor
from seedcode.meshconcept.mesh import (
    ExecutionGraph, ExecutionLimits, GraphCycleError, GraphNode,
    GraphValidationError, Mesh, validate_graph,
)
from seedcode.meshconcept.message import ConceptMessage, make_message
from seedcode.meshconcept.model import MicroModel, build_micro_model
from seedcode.meshconcept.registry import (
    InMemoryRegistryStore, JsonRegistryStore, ModelRegistry,
)
from seedcode.meshconcept.router import OracleRouter, RouteDecision

__version__ = "0.1.0"

__all__ = [
    "__version__", "MeshConceptConfig", "MeshTrainingConfig", "MicroArchitectureConfig",
    "CapabilitySpec", "ContractViolationError", "INPUT_CONTRACT", "ModelRecord",
    "OUTPUT_CONTRACT", "VECTOR8_DIM", "VECTOR8_SCHEMA_ID",
    "ExecutionTrace", "MeshExecutor", "ExecutionGraph", "ExecutionLimits",
    "GraphCycleError", "GraphNode", "GraphValidationError", "Mesh", "validate_graph",
    "ConceptMessage", "make_message", "MicroModel", "build_micro_model",
    "InMemoryRegistryStore", "JsonRegistryStore", "ModelRegistry",
    "OracleRouter", "RouteDecision",
]
