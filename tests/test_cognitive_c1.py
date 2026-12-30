import json

from seedcode.cognitive.pattern_rules import (
    discover_pattern_rule, execute_periodic, execute_rule,
    execute_serialized_rule, rule_from_json, rule_storage_bytes,
    rule_to_json, teacher_periodic_rule,
)
from seedcode.cognitive.proof_of_concept import build_c1_suites, run_c1_poc


def test_rule_representation_has_variables_constraints_procedure_evidence():
    rule = teacher_periodic_rule()
    assert rule.variables
    assert rule.relationships and rule.constraints
    assert "periodic" in rule.procedure
    assert rule.evidence["independent_solver_checked"] is True
    assert rule_storage_bytes(rule) < 10_000
    assert execute_rule(rule, "bcabca")["prediction"] == "b"
    assert execute_periodic("abcab")["prediction"] == "c"
    assert execute_periodic("abcdef")["prediction"] is None
    assert execute_periodic("aabaa")["prediction"] is None
    assert execute_periodic("aabaa")["status"] == "ambiguous_conflicting_predictions"
    # Executable semantics survive JSON serialization/restoration.
    restored = rule_from_json(rule_to_json(rule))
    assert execute_serialized_rule(rule_to_json(rule), "bcabca")["prediction"] == "b"
    assert restored.semantics["engine"] == "periodic_constraint_search"


def test_discovery_selects_periodic_rule_and_uses_bounded_search():
    examples = [("abcab", "c"), ("bcabc", "a"), ("cabca", "b"),
                ("abcdabc", "d"), ("bcdebc", "d")]
    result = discover_pattern_rule(examples, max_period=8)
    assert result.rule.family == "periodic"
    assert result.rule.source == "automatically_discovered"
    assert result.candidates_evaluated > 0
    assert result.rule.evidence["family_scores"]["periodic"]["teaching_accuracy"] == 1.0
    prediction = execute_rule(result.rule, "mnpmnp")
    assert prediction["prediction"] == "m"


def test_c1_benchmark_is_solver_verified_and_non_copy():
    suites = build_c1_suites(seed=9501)
    assert {"teaching", "standard", "unfamiliar_symbols",
            "variable_lengths", "competing_rules",
            "adversarial_copy_fails", "no_solution", "ambiguous"} <= set(suites)
    for suite in ("unfamiliar_symbols", "adversarial_copy_fails"):
        assert suites[suite]
        for task in suites[suite]:
            assert task.expected not in (task.sequence[0], task.sequence[-1])
    assert suites["variable_lengths"]
    assert all(task.expected is None for task in suites["no_solution"])


def test_c1_poc_runs_and_c_meets_predeclared_thresholds(tmp_path):
    out = run_c1_poc(tmp_path / "poc", neural_workspace=None, seed=9501)
    assert out["solver_verification"]["passed"] is True
    assert out["c_passes_thresholds"] is True
    discovered = out["methods"]["C_automatically_discovered_rule"]
    teacher = out["methods"]["B_teacher_supplied_rule"]
    assert discovered["solvable_accuracy"] >= out["thresholds"]["overall_solvable_accuracy_min"]
    assert discovered["no_solution_abstention"] >= out["thresholds"]["no_solution_abstention_min"]
    assert teacher["solvable_accuracy"] == discovered["solvable_accuracy"] == 1.0
    assert discovered["discovery_candidates"] <= out["thresholds"]["discovery_candidates_max"]
    assert discovered["rule_storage_bytes"] <= out["thresholds"]["rule_storage_bytes_max"]
    assert out["methods"]["D_hybrid_neural_explicit"]["executed"] is False
    assert out["methods"]["A_weights_only_existing_student"] is None
    assert set(out["shortcut_baselines"]) == {"copy_first", "copy_last", "majority"}
    assert (tmp_path / "poc" / "c1_poc_results.json").exists()
    assert json.loads((tmp_path / "poc" / "discovered_rule.json").read_text())["source"] == "automatically_discovered"
