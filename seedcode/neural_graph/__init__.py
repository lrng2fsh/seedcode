"""Adaptive neural graph package (M1 model, M2 growth, M3 persistence/intervals)."""
from seedcode.neural_graph.artifact_index import ArtifactIndex
from seedcode.neural_graph.budgets import (
    BudgetExceededError, ResourceBudget, ResourceMonitor, directory_size_mb,
    model_memory_mb, process_rss_mb,
)
from seedcode.neural_graph.interval_trainer import (
    TRAINER_CHECKPOINT_POINTER_SCHEMA_VERSION, TRAINER_CHECKPOINT_SCHEMA_VERSION,
    TRAINER_STATE_SCHEMA_VERSION, GlobalStepScheduler, GraphIntervalTrainer,
    GraphTrainingConfig, StructuralChangeError, fingerprint_batch_source,
    recover_trainer_checkpoint,
)
from seedcode.neural_graph.model import GraphCodeModel
from seedcode.neural_graph.morphism import (
    MorphismRecord, build_morphism_record, state_dict_sha256, tensor_sha256,
)
from seedcode.neural_graph.mutation import (
    SUPPORTED_OPERATIONS, GrowthNotImplementedError, add_residual_adapter, apply_morphism,
    apply_morphism_plan, apply_random_growth, insert_identity_block, mutate_graph,
)
from seedcode.neural_graph.optimizer_state import (
    OptimizerMigrationReport, create_adamw_optimizer, migrate_optimizer_state,
    optimizer_parameter_ids, optimizer_state_by_parameter_id, parameter_ids,
    rebuild_adamw_optimizer,
)
from seedcode.neural_graph.persistence import (
    ACTIVE_POINTER_SCHEMA_VERSION, ARTIFACT_SCHEMA_VERSION, CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION, TIED_WEIGHT_KEYS, ArtifactCorruptionError, ArtifactError,
    ArtifactIncompleteError, GraphArtifactStore, compute_manifest_sha256,
    detect_implementation_commit, load_artifact, load_graph_model, load_model_artifact,
    preserve_rng_state, read_manifest, save_graph_model, save_model_artifact,
    verify_artifact,
)
from seedcode.neural_graph.schema import (
    GRAPH_SCHEMA_VERSION, LEGACY_GRAPH_SCHEMA_VERSIONS, EdgeSpec, GraphMigrationError,
    GraphSpec, NodeSpec, canonical_json, legacy_graph_sha256, migrate_graph_dict,
    spec_sha256,
)
from seedcode.neural_graph.validation import (
    MAX_GRAPH_PARAMETERS, GraphValidationError, topological_order, transformer_block_count,
    validate_graph_spec,
)

__all__ = [
    "GraphCodeModel", "GraphSpec", "NodeSpec", "EdgeSpec", "GRAPH_SCHEMA_VERSION",
    "LEGACY_GRAPH_SCHEMA_VERSIONS", "GraphMigrationError", "legacy_graph_sha256",
    "migrate_graph_dict", "MAX_GRAPH_PARAMETERS", "GraphValidationError", "canonical_json",
    "spec_sha256", "topological_order", "transformer_block_count", "validate_graph_spec",
    "MorphismRecord", "build_morphism_record", "state_dict_sha256", "tensor_sha256",
    "SUPPORTED_OPERATIONS", "GrowthNotImplementedError", "insert_identity_block",
    "add_residual_adapter", "apply_morphism", "apply_morphism_plan",
    "apply_random_growth", "mutate_graph",
    "CHECKPOINT_SCHEMA_VERSION", "ARTIFACT_SCHEMA_VERSION", "MANIFEST_SCHEMA_VERSION",
    "ACTIVE_POINTER_SCHEMA_VERSION", "TIED_WEIGHT_KEYS", "ArtifactError",
    "ArtifactCorruptionError", "ArtifactIncompleteError", "GraphArtifactStore",
    "compute_manifest_sha256", "detect_implementation_commit", "load_artifact",
    "load_graph_model", "load_model_artifact", "preserve_rng_state", "read_manifest",
    "save_graph_model", "save_model_artifact", "verify_artifact", "ArtifactIndex",
    "OptimizerMigrationReport", "create_adamw_optimizer", "migrate_optimizer_state",
    "optimizer_parameter_ids", "optimizer_state_by_parameter_id", "parameter_ids",
    "rebuild_adamw_optimizer",
    "TRAINER_STATE_SCHEMA_VERSION", "TRAINER_CHECKPOINT_SCHEMA_VERSION",
    "TRAINER_CHECKPOINT_POINTER_SCHEMA_VERSION", "GlobalStepScheduler",
    "GraphTrainingConfig", "GraphIntervalTrainer", "StructuralChangeError",
    "fingerprint_batch_source", "recover_trainer_checkpoint",
    "BudgetExceededError", "ResourceBudget", "ResourceMonitor",
    "directory_size_mb", "model_memory_mb", "process_rss_mb",
]
