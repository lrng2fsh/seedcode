"""Dataset reproducibility, expression suites, numerical rules, protocol and training."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from seedcode.meshconcept.baselines.symbolic import SymbolicBaseline
from seedcode.meshconcept.config import MeshTrainingConfig
from seedcode.meshconcept.datasets import (
    COMPOSITION_TRAIN_TEMPLATES, PRIMITIVE_OPS, UNARY_OPS,
    build_primitive_datasets, evaluate_expression, expression_depth,
    generate_standard_suites, make_primitive_dataset, parse_expression,
    primitive_target, symbolic_value,
)
from seedcode.meshconcept.datasets.expressions import (
    UNSEEN_COMBINATION_TEMPLATES, UNSEEN_STRUCTURE_TEMPLATES,
    expression_to_string, suite_fingerprints,
)
from seedcode.meshconcept.evaluator import (
    compute_metrics, evaluate_primitive_model, round_half_away_from_zero,
)
from seedcode.meshconcept.experiments.protocol import (
    compute_fingerprints, load_protocol, protocol_mismatches,
    verify_protocol_fingerprints,
)
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.trainer import MicroModelTrainer

ROOT = Path(__file__).resolve().parents[2]


def test_rounding_rule_and_metrics():
    rounded = round_half_away_from_zero(np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.49]))
    assert rounded.tolist() == [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 3.0]
    metrics = compute_metrics([1.2, 2.49, -0.51, 5.0], [1.0, 2.5, -0.5, 4.0])
    assert metrics["count"] == 4
    # 2.49 rounds to 2 vs target 2.5 -> 3; 5.0 vs 4.0 differs; the other two match.
    assert metrics["exact_match_accuracy"] == pytest.approx(0.5)
    assert metrics["mae"] == pytest.approx((0.2 + 0.01 + 0.01 + 1.0) / 4)
    assert metrics["mse"] == pytest.approx((0.04 + 0.0001 + 0.0001 + 1.0) / 4)
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]))
    assert metrics["max_abs_error"] == pytest.approx(1.0)
    assert metrics["finite_predictions"] == 1.0
    symbolic = compute_metrics([3.0, -2.0], [3.0, -2.0])
    assert symbolic["exact_match_accuracy"] == 1.0
    assert symbolic["raw_exact_match_accuracy"] == 1.0


def test_primitive_dataset_generation_is_deterministic_and_disjoint():
    first = build_primitive_datasets(20261231, extrapolation_count=50)
    second = build_primitive_datasets(20261231, extrapolation_count=50)
    other = build_primitive_datasets(999, extrapolation_count=50)
    assert list(first) == list(PRIMITIVE_OPS)
    for op in PRIMITIVE_OPS:
        assert first[op].fingerprint == second[op].fingerprint
        assert torch.equal(first[op].train.x, second[op].train.x)
        assert torch.equal(first[op].test.y, second[op].test.y)
        assert np.array_equal(first[op].train.a, second[op].train.a)
        assert first[op].fingerprint != other[op].fingerprint
        dataset = first[op]
        for split in (dataset.train, dataset.val, dataset.test, dataset.extrapolation):
            assert split.x.shape[1] == 8 and split.y.shape[1] == 8
            assert torch.isfinite(split.x).all() and torch.isfinite(split.y).all()
            # Target vector contract: value in slot 0, zeros elsewhere.
            assert torch.count_nonzero(split.y[:, 1:]) == 0
            assert torch.allclose(split.y[:, 0].double(), torch.from_numpy(split.target).float().double())
        if op == "div":
            for split in (dataset.train, dataset.val, dataset.test, dataset.extrapolation):
                assert np.all(np.abs(split.b) >= 1)
        if op in UNARY_OPS:
            # Unary input contract: slot 1 is always zero, and used operand values do not leak.
            for split in (dataset.train, dataset.val, dataset.test):
                assert torch.count_nonzero(split.x[:, 1]) == 0
            train_values = set(dataset.train.a.tolist())
            val_values = set(dataset.val.a.tolist())
            test_values = set(dataset.test.a.tolist())
            assert not (train_values & val_values)
            assert not (train_values & test_values)
            assert not (val_values & test_values)
            assert all(abs(v) > 10 for v in set(dataset.extrapolation.a.tolist()))
        else:
            def pairs(split):
                return set(zip(split.a.tolist(), split.b.tolist()))
            train_pairs, val_pairs, test_pairs = pairs(dataset.train), pairs(dataset.val), pairs(dataset.test)
            assert not (train_pairs & val_pairs)
            assert not (train_pairs & test_pairs)
            assert not (val_pairs & test_pairs)
            assert all(p not in train_pairs for p in pairs(dataset.extrapolation))
            assert any(abs(a) > 10 or abs(b) > 10 for a, b in pairs(dataset.extrapolation))
        # Primitive targets match the symbolic baseline.
        assert SymbolicBaseline().evaluate_primitive_split(op, dataset.test)[
            "verifies_dataset_targets"]


def test_expression_parsing_and_symbolic_evaluation():
    expr = parse_expression("mul(add(a,b),sub(c,d))")
    assert expression_to_string(expr) == "mul(add(a,b),sub(c,d))"
    assert expression_depth(expr) == 2
    assert symbolic_value(expr, {"a": 1, "b": 2, "c": 5, "d": 1}) == 12.0
    values, valid = evaluate_expression(
        parse_expression("div(a,b)"), {"a": np.array([1.0, 2.0]), "b": np.array([0.25, 2.0])})
    assert valid.tolist() == [False, True]
    assert values[1] == 1.0
    assert np.isnan(values[0])
    with pytest.raises(ValueError):
        parse_expression("unknown(a,b)")
    with pytest.raises(ValueError):
        parse_expression("add(a)")
    with pytest.raises(ValueError):
        parse_expression("not an expression (")


def test_expression_suites_are_deterministic_and_symbolically_verified():
    first = generate_standard_suites(suite_seed=20261232)
    second = generate_standard_suites(suite_seed=20261232)
    different = generate_standard_suites(suite_seed=20261233)
    assert suite_fingerprints(first) == suite_fingerprints(second)
    assert suite_fingerprints(first) != suite_fingerprints(different)
    assert set(first) == {
        "comp_observed_combos", "comp_unseen_combos", "comp_unseen_structures",
        "comp_extrapolation", "depth_2", "depth_3", "depth_4", "retention_combined",
        "m1_add_mul", "m1_sub_abs", "m1_mul_gt", "m1_full_diamond",
    }
    symbolic = SymbolicBaseline()
    for name, suite in first.items():
        assert suite.count > 0
        assert symbolic.evaluate_expression_targets(suite) == 1.0
        result = symbolic.evaluate_suite(suite)
        assert result["metrics"]["exact_match_accuracy"] == 1.0
        assert result["metrics"]["mae"] == 0.0
        assert result["metrics"]["rmse"] == 0.0
        for case in suite.cases:
            for value in case.values.values():
                assert np.all(value == np.floor(value))  # integer operands
            assert np.isfinite(case.targets).all()
    # Depth metadata is accurate and depth suites have the expected depths.
    assert first["depth_2"].depths == [2]
    assert first["depth_3"].depths == [3]
    assert first["depth_4"].depths == [4]
    assert first["comp_observed_combos"].depths == [2]
    assert first["comp_unseen_structures"].depths == [3]
    assert first["comp_extrapolation"].metadata["range"] == "extrapolation"
    # Extrapolation rows have at least one leaf outside [-10, 10].
    for case in first["comp_extrapolation"].cases:
        outside = np.zeros(case.count, dtype=bool)
        for values in case.values.values():
            outside |= (values < -10) | (values > 10)
        assert outside.all()
    # Division guard holds in every suite row.
    for suite in first.values():
        for case in suite.cases:
            env = {k: v.astype(np.float64) for k, v in case.values.items()}
            _, valid = evaluate_expression(case.expression, env)
            assert valid.all()


def test_unseen_compositions_and_structures_are_excluded_from_composition_training():
    train_strings = {expression_to_string(expr) for _, expr in COMPOSITION_TRAIN_TEMPLATES}
    from seedcode.meshconcept.datasets.expressions import expression_ops
    train_opsets = {frozenset(expression_ops(expr)) for _, expr in COMPOSITION_TRAIN_TEMPLATES}
    unseen_combo_strings = {expression_to_string(expr) for _, expr in UNSEEN_COMBINATION_TEMPLATES}
    unseen_combo_opsets = {frozenset(expression_ops(expr))
                           for _, expr in UNSEEN_COMBINATION_TEMPLATES}
    unseen_structure_strings = {expression_to_string(expr)
                                for _, expr in UNSEEN_STRUCTURE_TEMPLATES}
    assert train_strings.isdisjoint(unseen_combo_strings)
    assert train_opsets.isdisjoint(unseen_combo_opsets)
    assert train_strings.isdisjoint(unseen_structure_strings)
    assert all(expression_depth(expr) >= 3 for _, expr in UNSEEN_STRUCTURE_TEMPLATES)
    assert all(expression_depth(expr) == 2 for _, expr in COMPOSITION_TRAIN_TEMPLATES)
    assert all(expression_depth(expr) == 2 for _, expr in UNSEEN_COMBINATION_TEMPLATES)
    # The trained templates in the suite are exactly the composition-training templates.
    suites = generate_standard_suites(suite_seed=20261232)
    observed_strings = {expression_to_string(case.expression)
                        for case in suites["comp_observed_combos"].cases}
    unseen_strings = {expression_to_string(case.expression)
                      for case in suites["comp_unseen_combos"].cases}
    assert observed_strings == train_strings
    assert unseen_strings == unseen_combo_strings


def test_protocol_file_is_frozen_and_fingerprints_verify():
    protocol = load_protocol(ROOT / "configs" / "meshconcept" / "protocol_v1.json")
    assert protocol.seeds == (42, 43, 44, 45, 46)
    assert protocol.steps == 1000
    assert protocol.created_before_formal_run is True
    dataset_fps, suite_fps = compute_fingerprints(protocol)
    assert dataset_fps == protocol.dataset_fingerprints
    assert suite_fps == protocol.suite_fingerprints
    verify_protocol_fingerprints(protocol)
    config = protocol.run_config(device="cpu")
    assert protocol_mismatches(protocol, config) == []
    changed = protocol.run_config(device="cpu")
    from dataclasses import replace
    assert protocol_mismatches(protocol, replace(changed, steps=10)) == ["steps"]
    # Editing a threshold without recomputing the hash is rejected.
    data = protocol.to_dict()
    data["thresholds"]["heldout_composition_exact_match_min"] = 0.0
    from seedcode.meshconcept.experiments.protocol import MeshProtocol
    with pytest.raises(ValueError):
        MeshProtocol.from_dict(data)


def test_micro_model_training_and_evaluation_metrics_are_reproducible():
    dataset = make_primitive_dataset("add", dataset_seed=20261231, extrapolation_count=40)
    config = MeshTrainingConfig(batch_size=32, steps=40, eval_every=20)
    model = build_micro_model(seed=42000)
    result = MicroModelTrainer(model, config, seed=42000).train(
        dataset.train.x, dataset.train.y, dataset.val.x, dataset.val.y)
    assert result.steps == 40
    assert result.examples_seen == 40 * 32
    assert result.best_val_loss == pytest.approx(result.final_val_loss)
    assert result.estimated_training_flops == pytest.approx(6 * 552 * 40 * 32)
    assert [entry["step"] for entry in result.history] == [20, 40]
    evaluation = evaluate_primitive_model(model, dataset)
    for section in ("train", "validation", "test", "extrapolation"):
        for key in ("mse", "rmse", "mae", "exact_match_accuracy", "count"):
            assert key in evaluation[section]
    assert evaluation["generalization_gap"] == pytest.approx(
        evaluation["test"]["exact_match_accuracy"]
        - evaluation["extrapolation"]["exact_match_accuracy"])
    assert evaluation["num_activations"] == 1
    # Training is reproducible from the same seed/state/data order.
    model_again = build_micro_model(seed=42000)
    result_again = MicroModelTrainer(model_again, config, seed=42000).train(
        dataset.train.x, dataset.train.y, dataset.val.x, dataset.val.y)
    assert result_again.state_sha256 == result.state_sha256
    assert [e["val_loss"] for e in result_again.history] == pytest.approx(
        [e["val_loss"] for e in result.history])


def test_meshconcept_does_not_import_transformer_evolution_or_rsi_modules():
    # Importing the whole research package must not pull in forbidden SeedCode modules.
    before = set(sys.modules)
    import seedcode.meshconcept.experiments.benchmark as benchmark_module  # noqa: F401
    import seedcode.meshconcept.experiments.retention as retention_module  # noqa: F401
    import seedcode.meshconcept.cli as cli_module  # noqa: F401
    loaded = {name for name in sys.modules if name not in before}
    forbidden_prefixes = (
        "seedcode.models.transformer", "seedcode.evolution", "seedcode.rsi",
        "seedcode.research", "seedcode.meta", "seedcode.neural_graph",
        "seedcode.experiments.adaptive_graph", "seedcode.training",
    )
    violations = sorted(name for name in loaded if name.startswith(forbidden_prefixes))
    assert violations == []
    source_root = ROOT / "seedcode" / "meshconcept"
    forbidden_tokens = (
        "seedcode.models.transformer", "seedcode.evolution", "seedcode.rsi",
        "seedcode.research", "seedcode.neural_graph", "TinyCodeModel",
    )
    for source_file in source_root.rglob("*.py"):
        text = source_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in text, f"{source_file} references forbidden dependency {token}"
