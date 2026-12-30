from seedcode.experiments.adaptive_graph.m43 import (
    VIEWS, build_task_set, freeze_confirmation_protocol,
    reference_sequence_reasoning, train_view_pilot, verify_solvers,
)
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    baseline_predictions, first_character_copy, last_value_copy,
)
from seedcode.experiments.adaptive_graph.m43.representations import _execute_generated
from seedcode.experiments.adaptive_graph.m43.runner import build_pilot_protocol, flatten_tasks


def _small_tasks():
    return build_task_set(
        {"train": 11, "development": 12, "audit": 13, "final": 14},
        {"pattern": 4, "sequence": 4})


def test_m43_solvers_verify_all_regimes_and_pattern_copy_fails():
    task_set = _small_tasks()
    report = verify_solvers(task_set.tasks)
    assert report["passed"] is True
    assert report["accuracy"] == 1.0
    pattern_tasks = [t for t in flatten_tasks(task_set.tasks["development"])
                     if t.family == "pattern_recognition"]
    assert pattern_tasks
    assert all(first_character_copy(t) != t.answer for t in pattern_tasks)
    assert all(last_value_copy(t) != t.answer for t in pattern_tasks)
    regimes = {t.regime for t in pattern_tasks}
    assert "unseen_symbol" in regimes and "adversarial_copy_fails" in regimes
    train_text = " ".join(t.prompt for t in flatten_tasks(task_set.tasks["train"])
                          if t.family == "pattern_recognition")
    assert not any(ch in train_text for ch in "ghijkl")
    unseen = [t for t in pattern_tasks if t.regime == "unseen_symbol"]
    assert any(any(ch in t.prompt for ch in "ghijkl") for t in unseen)


def test_m43_sequence_action_and_plan_references_execute_correctly():
    task_set = _small_tasks()
    seq_tasks = [t for t in flatten_tasks(task_set.tasks["development"])
                 if t.family == "sequence_prediction"]
    protocol = build_pilot_protocol()
    for view_name in ("C_v3_structured_actions", "D_v4_plan_skill_selection"):
        view = VIEWS[view_name](task_set.train_text)
        examples = view.encode_examples(seq_tasks, protocol.context_length)
        for example in examples:
            decoded = view._decoded(example, example.target)
            answer, mode = _execute_generated(example.prompt, decoded)
            assert answer == example.task.answer, (view_name, example.task, mode)


def test_m43_reasoning_and_numeric_reference_parsers():
    task_set = _small_tasks()
    seq_tasks = [t for t in flatten_tasks(task_set.tasks["development"])
                 if t.family == "sequence_prediction"]
    reasoning = VIEWS["B_supervised_reasoning"](task_set.train_text)
    for task in seq_tasks:
        parsed, mode = reasoning.decode_target(task, reference_sequence_reasoning(task))
        assert parsed == task.answer and mode == "parse_answer_field"
    for name in ("numeric_char", "numeric_digit", "numeric_place_value"):
        view = VIEWS[name](task_set.train_text)
        for task in seq_tasks:
            parsed, mode = view.decode_target(task, view.target(task))
            assert parsed == task.answer


def test_m43_shortcut_baselines_are_not_ground_truth():
    task_set = _small_tasks()
    train = flatten_tasks(task_set.tasks["train"])
    dev = flatten_tasks(task_set.tasks["development"])
    report = baseline_predictions(train, dev)
    for name in ("first_character_copy", "last_value_copy",
                 "majority_answer", "nearest_neighbor_memorization"):
        assert name in report
        assert report[name]["total"] == len(dev)
    assert report["first_character_copy"]["by_family"]["pattern_recognition"]["accuracy"] == 0.0


def test_m43_view_encoding_and_one_step_training_smoke():
    task_set = _small_tasks()
    protocol = build_pilot_protocol()
    result = train_view_pilot(protocol, task_set, "A_direct_answer",
                              steps=1, seed=1, device="cpu",
                              max_parameter_tokens=10**12)
    assert result["steps_completed"] == 1
    assert result["development"]["total"] > 0
    assert "neural_only_exact" in result["development"]
    assert "tool_assisted_accuracy" in result["development"]


def test_m43_confirmation_protocol_freezes_without_evaluation(tmp_path):
    payload = freeze_confirmation_protocol(tmp_path, "A_direct_answer")
    assert payload["solver_verification_passed"] is True
    assert payload["evaluation_plan"]["confirm_only_after_review"] is True
    assert (tmp_path / "confirmation_protocol.json").exists()
