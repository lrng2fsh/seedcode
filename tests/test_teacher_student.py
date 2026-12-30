import json

import pytest

from seedcode.teaching import PersistentStudent
from seedcode.teaching.student import AuditAccessError, BudgetError, StudentError


def _lesson(student, prompt="SEQ: 2 4 6 8 -> NEXT: ", answer="10", family="sequence_prediction"):
    return student.submit_lesson(family=family, prompt=prompt, answer=answer,
                                 verification="deterministic arithmetic solver verified")


def test_student_workspace_init_status_and_disabled_graph(tmp_path):
    student = PersistentStudent.initialize(tmp_path / "student", seed=7)
    status = student.status()
    assert status["active_branch"] == "main"
    assert status["capabilities"]["graph_growth"] is False
    assert status["capabilities"]["audit_final_access"] is False
    assert status["model_parameters"] > 100_000
    assert (tmp_path / "student" / "tokenizer.json").exists()
    with pytest.raises(NotImplementedError):
        student.propose_graph_growth()
    with pytest.raises(NotImplementedError):
        student.propose_pruning()
    with pytest.raises(NotImplementedError):
        student.propose_selective_freezing()
    with pytest.raises(AuditAccessError):
        student._evaluate_examples([], "audit")


def test_student_lessons_budgets_hypotheses_and_mastery(tmp_path):
    student = PersistentStudent.initialize(tmp_path / "student", seed=7)
    with pytest.raises(StudentError):
        student.submit_lesson(family="sequence_prediction", prompt="SEQ: 1 2 -> NEXT: ",
                              answer="3", verification="")
    lesson = _lesson(student)
    assert lesson["verification"]
    assert student.status()["lesson_count"] == 1
    with pytest.raises(BudgetError):
        student.record_hypothesis("unbudgeted claim")
    student.set_teacher_budget(max_wall_seconds=60, max_experiments=2)
    event = student.record_hypothesis("structured rules may generalize",
                                      expected_effect="higher dev accuracy")
    assert event["status"] == "unverified"
    student.record_hypothesis_outcome(event["hypothesis_id"], outcome="pending")
    profile = student.mastery_profile()
    assert profile["demonstrated"] == {}
    assert len(profile["unverified_claims"]) == 1
    eval_result = student.evaluate_lessons()
    assert eval_result["total"] == 1
    profile = student.mastery_profile()
    assert "sequence_prediction" in profile["demonstrated"]
    assert profile["unverified_claims"][0]["status"] == "unverified"
    with pytest.raises(StudentError):
        student.submit_lesson(family="sequence_prediction", prompt="SEQ: 1 -> NEXT: ",
                              answer="2", verification="proof",
                              lesson_id=lesson["lesson_id"])


def test_student_training_gradients_persistence_and_budgets(tmp_path):
    workspace = tmp_path / "student"
    student = PersistentStudent.initialize(workspace, seed=7)
    _lesson(student)
    _lesson(student, prompt="SEQ: 4 8 12 16 -> NEXT: ", answer="20")
    with pytest.raises(BudgetError):
        student.train(max_steps=0, max_parameter_tokens=1, max_wall_seconds=1)
    grad = student.inspect_gradients()
    assert grad["total_grad_norm"] > 0
    assert grad["missing_grads"] == []
    session = student.train(max_steps=2, max_parameter_tokens=10**12,
                            max_wall_seconds=30, batch_size=2)
    assert session["steps"] == 2
    assert len(session["losses"]) == 2
    assert session["checkpoint_version"] is not None
    assert (workspace / "checkpoints" / session["checkpoint_version"] / "optimizer.pt").exists()
    assert (workspace / "checkpoints" / session["checkpoint_version"] / "rng.pt").exists()
    assert len(student.learning_curves()) == 1
    lineage = student.lineage()
    assert lineage["parent_version"] is not None
    assert lineage["lesson_ids"]


def test_student_branch_restore_and_continued_optimizer_state(tmp_path):
    workspace = tmp_path / "student"
    student = PersistentStudent.initialize(workspace, seed=7)
    _lesson(student)
    first = student.train(max_steps=1, max_parameter_tokens=10**12, max_wall_seconds=30)
    main_head = student.status()["head"]
    student.branch("experiment")
    branch_session = student.train(max_steps=1, max_parameter_tokens=10**12,
                                   max_wall_seconds=30)
    assert student.status()["active_branch"] == "experiment"
    assert branch_session["started_from"] == main_head
    assert student.lineage(branch_session["checkpoint_version"])["parent_version"] == main_head
    restored = student.restore(main_head, branch="main")
    assert restored["head"] == main_head
    assert student.status()["active_branch"] == "main"
    continued = student.train(max_steps=1, max_parameter_tokens=10**12,
                              max_wall_seconds=30)
    assert continued["started_from"] == main_head
    assert continued["checkpoint_version"] != branch_session["checkpoint_version"]
