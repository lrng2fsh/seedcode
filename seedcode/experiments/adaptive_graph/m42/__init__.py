"""M4.2 fixed-architecture learnability and scaling investigation."""
from seedcode.experiments.adaptive_graph.m42.diagnostics import run_mechanical_diagnostics
from seedcode.experiments.adaptive_graph.m42.runner import (
    CAPACITY_CONFIGS, evaluate_encoded_examples, make_model, pilot_protocol_settings,
    run_capacity_stage, run_extended_training_stage, run_memorization_stage,
    select_encoded, train_fixed_run,
)
from seedcode.experiments.adaptive_graph.m42.solvers import SOLVERS, verify_solvers

__all__ = [
    "CAPACITY_CONFIGS", "SOLVERS", "verify_solvers", "run_mechanical_diagnostics",
    "pilot_protocol_settings", "select_encoded", "evaluate_encoded_examples",
    "make_model", "train_fixed_run", "run_memorization_stage",
    "run_extended_training_stage", "run_capacity_stage",
]
