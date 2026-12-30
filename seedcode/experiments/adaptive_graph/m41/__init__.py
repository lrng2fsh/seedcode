"""M4.1 learning calibration and evidence-driven structural growth."""
from seedcode.experiments.adaptive_graph.m41.growth import (
    choose_targeted_adapter_edge, conventional_grow_transformer,
    grow_graph_identity, grow_graph_targeted_adapter,
)
from seedcode.experiments.adaptive_graph.m41.protocol import (
    M41_ARM_DEFINITIONS, M41_ARMS, M41_PROTOCOL_SCHEMA_VERSION, M41Protocol,
    compute_m41_protocol_sha256, create_m41_protocol, load_m41_protocol,
    save_m41_protocol,
)
from seedcode.experiments.adaptive_graph.m41.runner import (
    M41_REPORT_SCHEMA_VERSION, M41_RESULT_SCHEMA_VERSION, build_m41_report,
    create_m41_initial_model, evaluate_split_exact, evaluate_split_loss,
    greedy_answer, initialize_m41_workspace, load_m41_checkpoint,
    load_m41_workspace, run_m41_arm, run_m41_experiment, run_m41_workspace,
    save_m41_checkpoint, save_m41_report,
)
from seedcode.experiments.adaptive_graph.m41.tasks import (
    SPLIT_NAMES, TASK_FAMILIES, EncodedTask, M41Data, SyntheticTask,
    build_m41_data,
)

__all__ = [
    "TASK_FAMILIES", "SPLIT_NAMES", "SyntheticTask", "EncodedTask", "M41Data",
    "build_m41_data", "M41Protocol", "M41_ARMS", "M41_ARM_DEFINITIONS",
    "M41_PROTOCOL_SCHEMA_VERSION", "create_m41_protocol", "load_m41_protocol",
    "save_m41_protocol", "compute_m41_protocol_sha256",
    "conventional_grow_transformer", "grow_graph_identity",
    "grow_graph_targeted_adapter", "choose_targeted_adapter_edge",
    "run_m41_arm", "run_m41_experiment", "run_m41_workspace",
    "initialize_m41_workspace", "load_m41_workspace", "save_m41_checkpoint",
    "load_m41_checkpoint", "build_m41_report",
    "create_m41_initial_model", "evaluate_split_exact", "evaluate_split_loss",
    "greedy_answer", "save_m41_report", "M41_RESULT_SCHEMA_VERSION",
    "M41_REPORT_SCHEMA_VERSION",
]
