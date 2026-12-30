"""M4.3 representation and rule-generalization investigation."""
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, M43TaskSet, baseline_predictions, build_task_set,
    generate_tasks, reference_sequence_reasoning, sequence_action_ir,
    solve_pattern, solve_sequence, verify_solvers,
)
from seedcode.experiments.adaptive_graph.m43.representations import (
    VIEWS, ActionGrammarView, DigitTokenNumericView, DirectAnswerView,
    PlaceValueNumericView, ReasoningView, V4PlanView,
)
from seedcode.experiments.adaptive_graph.m43.runner import (
    build_pilot_protocol, freeze_confirmation_protocol, run_development_pilots,
    train_view_pilot,
)

__all__ = [
    "M43Task", "M43TaskSet", "generate_tasks", "build_task_set",
    "verify_solvers", "solve_pattern", "solve_sequence",
    "reference_sequence_reasoning", "sequence_action_ir", "baseline_predictions",
    "VIEWS", "DirectAnswerView", "ReasoningView", "ActionGrammarView",
    "V4PlanView", "DigitTokenNumericView", "PlaceValueNumericView",
    "build_pilot_protocol", "train_view_pilot", "run_development_pilots",
    "freeze_confirmation_protocol",
]
