import json
import subprocess
import sys
from pathlib import Path

import pytest

from seedcode.teaching import PersistentStudent
from seedcode.teaching.evaluator import main as evaluator_main
from seedcode.teaching.student import AuditAccessError, BudgetError, StudentError


LESSON = ("sequence_prediction", "SEQ: 2 4 6 8 -> NEXT: ", "10")


def _student(path, seed=7):
    return PersistentStudent.initialize(path, seed=seed)


def _lesson(student, prompt="SEQ: 2 4 6 8 -> NEXT: ", answer="10",
            family="sequence_prediction"):
    return student.submit_lesson(family=family, prompt=prompt, answer=answer,
                                 teacher_note="teacher authored")


def _configure_budgets(student):
    student.set_student_budget(
        max_total_optimizer_updates=20,
        max_total_parameter_tokens=10**12,
        max_total_wall_seconds=120,
        max_total_input_tokens=10**8,
        max_disk_mb=1024,
        max_process_memory_mb=4096)
    student.set_teacher_budget(max_wall_seconds=120, max_experiments=10)


def test_student_workspace_init_status_and_disabled_graph(tmp_path):
    student = _student(tmp_path / "student")
    status = student.status()
    assert status["active_branch"] == "main"
    assert status["capabilities"]["graph_growth"] is False
    assert status["capabilities"]["audit_final_access"] is False
    assert status["model_parameters"] > 100_000
    assert status["mastery"]["training_memorization"] == {}
    assert status["mastery"]["development_performance"] == {}
    assert status["mastery"]["independent_mastery"] == {}
    with pytest.raises(NotImplementedError):
        student.propose_graph_growth()
    with pytest.raises(NotImplementedError):
        student.propose_pruning()
    with pytest.raises(NotImplementedError):
        student.propose_selective_freezing()
    with pytest.raises(AuditAccessError):
        student._evaluate_examples([], "audit")


def test_lessons_require_independent_verification(tmp_path):
    student = _student(tmp_path / "student")
    with pytest.raises(StudentError):
        student.submit_lesson(family="sequence_prediction",
                              prompt="SEQ: 2 4 6 8 -> NEXT: ",
                              answer="11", teacher_note="arbitrary claim")
    with pytest.raises(StudentError):
        student.submit_lesson(family="unsupported", prompt="x", answer="1",
                              teacher_note="not supported")
    lesson = _lesson(student)
    assert lesson["status"] == "independently_verified"
    assert lesson["verification"]["independent"] is True
    assert lesson["verification"]["method"].startswith("deterministic_solver:")
    # Additional supported families use independent deterministic solvers.
    arithmetic = student.submit_lesson(
        family="arithmetic", prompt="CALC: 6 * 7 = ", answer="42",
        teacher_note="arithmetic lesson")
    assert arithmetic["verification"]["predicted"] == "42"


def test_mastery_separates_memorization_development_and_independent(tmp_path):
    student = _student(tmp_path / "student")
    _lesson(student)
    lesson_eval = student.evaluate_lessons()
    assert lesson_eval["mastery_section"] == "training_memorization"
    profile = student.mastery_profile()
    assert "sequence_prediction" in profile["training_memorization"]
    assert profile["development_performance"] == {}
    assert profile["independent_mastery"] == {}
    dev_eval = student.evaluate_development()
    assert dev_eval["mastery_section"] == "development_performance"
    profile = student.mastery_profile()
    assert profile["development_performance"]["sequence_prediction"]["evidence_checkpoint"]
    assert profile["development_performance"]["sequence_prediction"]["branch"] == "main"
    assert profile["independent_mastery"] == {}


def test_fresh_development_tasks_and_evaluation_exclusion(tmp_path):
    student = _student(tmp_path / "student")
    first = student.evaluate_development()
    second = student.evaluate_development()
    assert first["diagnostic_seed"] != second["diagnostic_seed"]
    reserved = student.state["reserved_evaluation_prompts"]
    assert len(reserved) > 0
    # A prompt from a fresh development diagnostic cannot become a lesson.
    example_prompt = first["failures"][0]["prompt"] if first["failures"] else None
    if example_prompt:
        with pytest.raises(StudentError):
            student.submit_lesson(family="sequence_prediction", prompt=example_prompt,
                                  answer="1", teacher_note="leaked evaluation prompt")


def test_checkpoint_integrity_and_lineage_verification(tmp_path):
    student = _student(tmp_path / "student")
    head = student.status()["head"]
    assert student.verify_checkpoint(head)["version_id"] == head
    lineage_path = tmp_path / "student" / "checkpoints" / head / "lineage.json"
    lineage = json.loads(lineage_path.read_text())
    lineage["parent_version"] = "v999999"
    lineage_path.write_text(json.dumps(lineage))
    with pytest.raises(StudentError):
        student.verify_checkpoint(head)
    with pytest.raises(StudentError):
        student.restore(head)


def test_checkpoint_file_hash_tamper_is_rejected(tmp_path):
    student = _student(tmp_path / "student")
    head = student.status()["head"]
    model_path = tmp_path / "student" / "checkpoints" / head / "model.pt"
    model_path.write_bytes(model_path.read_bytes() + b"tampered")
    with pytest.raises(StudentError):
        student.verify_checkpoint(head)


def test_workspace_lock_and_transactional_checkpoint_cleanup(tmp_path, monkeypatch):
    student = _student(tmp_path / "student")
    _lesson(student)
    lock = tmp_path / "student" / ".workspace.lock"
    lock.write_text("other-writer")
    with pytest.raises(StudentError):
        student.save_checkpoint("should_fail")
    lock.unlink()
    import seedcode.teaching.student as student_module
    original_replace = student_module.os.replace
    def fail_replace(src, dst):
        raise OSError("simulated publish failure")
    monkeypatch.setattr(student_module.os, "replace", fail_replace)
    with pytest.raises(OSError):
        student.save_checkpoint("simulated_failure")
    monkeypatch.setattr(student_module.os, "replace", original_replace)
    checkpoints = tmp_path / "student" / "checkpoints"
    assert not list(checkpoints.glob(".staging-*"))
    # Original head remains loadable and unchanged after failed publication.
    assert student.status()["head"] == "v000001"


def test_projected_and_cumulative_student_budgets(tmp_path):
    student = _student(tmp_path / "student")
    _lesson(student)
    with pytest.raises(BudgetError):
        student.train(max_steps=1, max_parameter_tokens=10**12, max_wall_seconds=10)
    student.set_student_budget(
        max_total_optimizer_updates=2,
        max_total_parameter_tokens=10**12,
        max_total_wall_seconds=120,
        max_total_input_tokens=10**8,
        max_disk_mb=1024,
        max_process_memory_mb=4096)
    first = student.train(max_steps=1, max_parameter_tokens=10**12,
                          max_wall_seconds=30, batch_size=1)
    second = student.train(max_steps=1, max_parameter_tokens=10**12,
                           max_wall_seconds=30, batch_size=1)
    assert first["steps"] == 1 and second["steps"] == 1
    with pytest.raises(BudgetError):
        student.train(max_steps=1, max_parameter_tokens=10**12,
                      max_wall_seconds=30, batch_size=1)
    # Separate workspace: projected single update exceeds cumulative param budget.
    student2 = _student(tmp_path / "student2")
    _lesson(student2)
    student2.set_student_budget(
        max_total_optimizer_updates=10,
        max_total_parameter_tokens=1000.0,
        max_total_wall_seconds=120,
        max_total_input_tokens=10**8,
        max_disk_mb=1024,
        max_process_memory_mb=4096)
    with pytest.raises(BudgetError):
        student2.train(max_steps=1, max_parameter_tokens=10**12,
                       max_wall_seconds=30, batch_size=1)


def test_teacher_budget_cannot_reset_and_hypotheses_stay_unverified(tmp_path):
    student = _student(tmp_path / "student")
    with pytest.raises(BudgetError):
        student.record_hypothesis("unbudgeted claim")
    student.set_teacher_budget(max_wall_seconds=60, max_experiments=1)
    event = student.record_hypothesis("structured rules may generalize")
    with pytest.raises(StudentError):
        student.set_teacher_budget(max_wall_seconds=60, max_experiments=1)
    with pytest.raises(BudgetError):
        student.record_hypothesis("second over budget")
    result = student.record_hypothesis_outcome(event["hypothesis_id"], outcome="pending")
    assert result["hypothesis_id"] == event["hypothesis_id"]
    profile = student.mastery_profile()
    assert profile["unverified_claims"][0]["status"] == "outcome_recorded"
    assert "sequence_prediction" not in profile["independent_mastery"]


def test_branch_restore_optimizer_persistence_and_gradients(tmp_path):
    student = _student(tmp_path / "student")
    _lesson(student)
    _configure_budgets(student)
    grad = student.inspect_gradients()
    assert grad["total_grad_norm"] > 0
    assert grad["missing_grads"] == []
    first = student.train(max_steps=1, max_parameter_tokens=10**12,
                          max_wall_seconds=30, batch_size=1)
    main_head = student.status()["head"]
    student.branch("experiment")
    branch_session = student.train(max_steps=1, max_parameter_tokens=10**12,
                                   max_wall_seconds=30, batch_size=1)
    assert branch_session["started_from"] == main_head
    restore = student.restore(main_head, branch="main")
    assert restore["head"] == first["checkpoint_version"]
    assert student.status()["active_branch"] == "main"
    assert (tmp_path / "student" / "checkpoints" / main_head / "optimizer.pt").exists()
    assert (tmp_path / "student" / "checkpoints" / main_head / "rng.pt").exists()


def test_separate_evaluator_process_smoke(tmp_path):
    workspace = tmp_path / "student"
    student = _student(workspace)
    _lesson(student)
    protocol = {
        "schema_version": "teacher-guided-eval-protocol-v1",
        "suites": {
            "audit_probe": {
                "seed": 9091,
                "counts": {"pattern": 1, "sequence": 1},
                "arithmetic_seed": 9092,
                "arithmetic_count_per_difficulty": 1,
                "rule_composition_seed": 9093,
                "rule_composition_count_per_difficulty": 1,
            }
        },
    }
    protocol_path = tmp_path / "eval_protocol.json"
    output_path = tmp_path / "eval_output.json"
    protocol_path.write_text(json.dumps(protocol))
    evaluator_main(["--workspace", str(workspace),
                    "--protocol", str(protocol_path),
                    "--output", str(output_path),
                    "--device", "cpu"])
    result = json.loads(output_path.read_text())
    assert result["evaluated_checkpoint"] == student.status()["head"]
    assert result["evaluated_branch"] == "main"
    assert result["suites"]["audit_probe"]["total"] > 0
    assert result["tokenizer_sha256"] == student.status()["tokenizer_sha256"]


def test_normalized_prompt_overlap_is_rejected(tmp_path):
    from seedcode.teaching.integrity import audit_prompt_overlap, prompt_digest
    student = _student(tmp_path / "student")
    student.state["reserved_evaluation_prompts"].append(
        prompt_digest("SEQ: 1 2 3 -> NEXT: ", normalized=True))
    with pytest.raises(StudentError):
        student.submit_lesson(family="sequence_prediction",
                              prompt="  seq:   1 2 3 -> next:  ",
                              answer="4", teacher_note="normalized overlap")
    audit = audit_prompt_overlap({
        "train": ["SEQ: 1 2 3 -> NEXT: "],
        "development": ["  seq:   1 2 3 -> next:  "],
    })
    assert audit["passed"] is False
    assert audit["pairs"][0]["normalized_overlap_count"] == 1


def test_evaluator_stdin_isolation_and_retention_comparison(tmp_path):
    workspace = tmp_path / "student"
    student = _student(workspace)
    protocol = {
        "schema_version": "teacher-guided-eval-protocol-v1",
        "checkpoints": [student.status()["head"]],
        "baseline_checkpoint": student.status()["head"],
        "final_checkpoint": student.status()["head"],
        "suites": {
            "retention_probe": {
                "seed": 9191,
                "counts": {"pattern": 1, "sequence": 1},
                "arithmetic_seed": 9192,
                "arithmetic_count_per_difficulty": 1,
                "rule_composition_seed": 9193,
                "rule_composition_count_per_difficulty": 1,
            }
        },
    }
    completed = subprocess.run(
        [sys.executable, "-m", "seedcode.teaching.evaluator",
         "--workspace", str(workspace), "--protocol-stdin", "--device", "cpu"],
        input=json.dumps(protocol), text=True, capture_output=True, check=True)
    result = json.loads(completed.stdout)
    assert result["protocol_sha256"]
    assert "retention_vs_baseline" in result
    assert result["retention_vs_baseline"]["retention_probe"]["retention_delta"] == 0.0
    assert not (workspace / "eval_protocol.json").exists()
