import pytest
import torch

from seedcode.experiments.adaptive_graph.m41 import create_m41_protocol, build_m41_data
from seedcode.experiments.adaptive_graph.m42 import (
    CAPACITY_CONFIGS, pilot_protocol_settings, run_mechanical_diagnostics,
    verify_solvers, train_fixed_run, select_encoded, make_model,
)
from seedcode.neural_graph.validation import estimate_parameter_count
from seedcode.neural_graph.schema import NodeSpec


def test_m42_reference_solvers_solve_all_generated_families():
    settings = pilot_protocol_settings(
        train_examples_per_level=4, development_examples_per_level=2,
        audit_examples_per_level=2, final_examples_per_level=2,
        max_difficulty=3, context_length=192, batch_size=2,
        max_steps=10, device="cpu")
    protocol = create_m41_protocol(**settings)
    data = build_m41_data(protocol)
    result = verify_solvers(data.tasks)
    assert result["accuracy"] == 1.0
    assert result["failures"] == []


def test_m42_mechanical_diagnostics_pass():
    settings = pilot_protocol_settings(
        train_examples_per_level=2, development_examples_per_level=1,
        audit_examples_per_level=1, final_examples_per_level=1,
        max_difficulty=1, context_length=192, batch_size=2,
        max_steps=4, device="cpu")
    protocol = create_m41_protocol(**settings)
    data = build_m41_data(protocol)
    report = run_mechanical_diagnostics(data, device="cpu")
    assert report["passed"] is True
    for check in report["checks"].values():
        assert check["passed"] is True


def test_m42_capacity_configs_under_cap():
    settings = pilot_protocol_settings(context_length=192, device="cpu")
    protocol = create_m41_protocol(**settings)
    data = build_m41_data(protocol)
    counts = {}
    for name, spec in CAPACITY_CONFIGS.items():
        cfg = {
            "vocab_size": data.tokenizer.vocab_size,
            "context_length": protocol.context_length,
            "hidden_size": spec["hidden_size"],
            "num_layers": spec["num_layers"],
            "num_heads": spec["num_heads"],
            "dropout": protocol.dropout,
            "activation": "gelu",
        }
        model = make_model(protocol, data, name, 1, "cpu")
        counts[name] = model.param_count()
        assert model.param_count() <= protocol.max_parameters
    assert counts["117k"] < counts["500k"] < counts["2m"] < counts["5m"]


def test_m42_tiny_training_and_evaluation_smoke(tmp_path):
    settings = pilot_protocol_settings(
        train_examples_per_level=2, development_examples_per_level=1,
        audit_examples_per_level=1, final_examples_per_level=1,
        max_difficulty=1, context_length=192, batch_size=2,
        max_steps=4, device="cpu")
    protocol = create_m41_protocol(**settings)
    data = build_m41_data(protocol)
    train = select_encoded(data, "train", ("pattern_recognition",), (1,))
    dev = select_encoded(data, "development", ("pattern_recognition",), (1,))
    result = train_fixed_run(
        protocol, data, train_examples=train, dev_examples=dev,
        steps=2, eval_steps=[1, 2], capacity="117k", seed=1,
        device="cpu", batch_size=2, checkpoint_dir=tmp_path, name="tiny")
    assert result["steps"] == 2
    assert result["checkpoint"] is not None
    assert result["costs"]["total"]["estimated_flops"] > 0
    assert result["costs"]["final_evaluation"]["processed_tokens"] > 0
    assert len(result["history"]) == 2
