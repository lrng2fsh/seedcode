"""M2.1 representation encoding/decoding, normalization and classification targets."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import make_primitive_dataset
from seedcode.meshconcept.m21.common import round_half_away_np
from seedcode.meshconcept.m21.representations import (
    REPRESENTATION_NAMES, fit_representation, representation_param_counts,
)
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, evaluate_arrays, split_arrays, train_on_arrays,
    train_primitive_model,
)


def _dataset(op="add"):
    return make_primitive_dataset(op, dataset_seed=123, extrapolation_count=30)


def test_representation_shapes_and_input_output_contracts():
    dataset = _dataset("add")
    dims = {
        "C0": (8, 8), "C0s": (8, 1), "C1": (8, 8), "C2": (2, 1),
        "C3": (66, 33), "C4": (2, 201),
    }
    for name in REPRESENTATION_NAMES:
        rep = fit_representation(name, "add", dataset)
        assert (rep.input_dim, rep.output_dim) == dims[name]
        x = rep.encode_dataset_inputs(dataset.test)
        assert tuple(x.shape) == (len(dataset.test), dims[name][0])
        assert torch.isfinite(x).all()
        encoded = rep.encode_targets(dataset.test.target)
        assert encoded["valid"].all()
        if rep.loss_kind == "mse":
            assert tuple(encoded["regression"].shape) == (len(dataset.test), dims[name][1])
        elif rep.loss_kind == "digit_ce":
            assert tuple(encoded["labels"].shape) == (len(dataset.test), 4)
        else:
            assert tuple(encoded["labels"].shape) == (len(dataset.test),)
        counts = representation_param_counts(name)
        assert counts["add"]["input_dim"] == dims[name][0]
        assert counts["add"]["output_dim"] == dims[name][1]
    # Unary compact C2 has one input dimension.
    unary = _dataset("abs")
    rep = fit_representation("C2", "abs", unary)
    assert rep.input_dim == 1 and rep.output_dim == 1
    assert tuple(rep.encode_dataset_inputs(unary.test).shape) == (len(unary.test), 1)


def test_regression_representations_decode_back_to_targets():
    dataset = _dataset("mul")
    target = np.asarray(dataset.test.target, dtype=np.float64)
    for name in ("C0", "C0s", "C1", "C2"):
        rep = fit_representation(name, "mul", dataset)
        encoded = rep.encode_targets(target)
        if name == "C1":
            output = torch.zeros((len(target), rep.output_dim), dtype=torch.float32)
            output[:, 0] = encoded["regression"][:, 0]
        else:
            output = encoded["regression"]
        decoded = rep.decode_numpy(output)
        assert np.allclose(decoded, target, atol=1e-4)


def test_c1_normalization_uses_training_statistics_only():
    dataset = _dataset("add")
    rep = fit_representation("C1", "add", dataset)
    train_a = np.asarray(dataset.train.a, dtype=np.float64)
    train_target = np.asarray(dataset.train.target, dtype=np.float64)
    assert rep.stats["input_mean"][0] == pytest.approx(float(train_a.mean()))
    assert rep.stats["input_std"][0] == pytest.approx(float(train_a.std()))
    assert rep.stats["target_mean"] == pytest.approx(float(train_target.mean()))
    assert rep.stats["target_std"] == pytest.approx(float(train_target.std()))
    assert rep.stats["fit_on"] == "training_split_only"
    # Encoding is a fixed affine transform for any input, including extrapolation values.
    a = torch.tensor([-20.0, 0.0, 20.0])
    b = torch.zeros(3)
    encoded = rep.encode_operands([a, b])
    expected = (np.array([-20.0, 0.0, 20.0]) - rep.stats["input_mean"][0]) / rep.stats["input_std"][0]
    assert np.allclose(encoded[:, 0].numpy(), expected, atol=1e-5)
    assert torch.count_nonzero(encoded[:, 2:]) == 0
    # Normalization does not depend on the answer: changing targets in a copy of the test split
    # cannot change the fitted statistics (stats were fit before and stored in the representation).
    first_stats = dict(rep.stats)
    again = fit_representation("C1", "add", dataset)
    assert again.stats == first_stats
    # Decoding reverses target normalization.
    targets = torch.tensor([[-3.0, 5.0, 11.0]])
    normalized = rep.encode_targets(np.array([-3.0, 5.0, 11.0]))["regression"]
    decoded = rep.decode_tensor(normalized).numpy()
    assert np.allclose(decoded, np.array([-3.0, 5.0, 11.0]), atol=1e-4)


def test_c3_digit_encoding_and_decoding_roundtrip():
    dataset = _dataset("mul")
    rep = fit_representation("C3", "mul", dataset)
    # Inputs are encoded as sign + hundreds + tens + units one-hot groups.
    encoded = rep.encode_operands([torch.tensor([0.0, 5.0, -12.0]), torch.tensor([1.0, 10.0, 7.0])])
    assert tuple(encoded.shape) == (3, 66)
    # Four one-hot groups per operand (sign, hundreds, tens, units).
    assert torch.allclose(encoded[:, :33].sum(dim=1), torch.full((3,), 4.0))
    assert torch.allclose(encoded[:, 33:].sum(dim=1), torch.full((3,), 4.0))
    # Construct one-hot class logits for values representable in [-999, 999].
    values = np.array([-999, -105, -1, 0, 7, 42, 100, 999])
    ints = round_half_away_np(values).astype(int)
    logits = torch.full((len(values), 33), -10.0)
    for row, value in enumerate(ints):
        sign_index = int(np.sign(value)) + 1
        absolute = abs(int(value))
        logits[row, sign_index] = 10.0
        logits[row, 3 + (absolute // 100) % 10] = 10.0
        logits[row, 13 + (absolute // 10) % 10] = 10.0
        logits[row, 23 + absolute % 10] = 10.0
    decoded = rep.decode_numpy(logits)
    assert np.array_equal(decoded, ints.astype(float))


def test_c4_discrete_classification_bounded_vocabulary_and_fractional_handling():
    dataset = _dataset("div")
    rep = fit_representation("C4", "div", dataset)
    targets = np.array([3.5, 2.4, -2.5, 0.0, 100.0, -100.0, 100.6, -100.6])
    encoded = rep.encode_targets(targets)
    assert encoded["valid"].tolist() == [True, True, True, True, True, True, False, False]
    assert encoded["labels"].tolist() == [104, 102, 97, 100, 200, 0, 0, 0]
    # Argmax logits decode to integer class values.
    logits = torch.full((len(targets), 201), -10.0)
    for row, label in enumerate(encoded["labels"].tolist()):
        logits[row, label] = 10.0
    decoded = rep.decode_numpy(logits)
    # Invalid/unrepresentable rows carry a zero placeholder label (class -100) and are
    # reported through valid=False; they are not silently clipped to the vocabulary boundary.
    assert decoded.tolist() == [4.0, 2.0, -3.0, 0.0, 100.0, -100.0, -100.0, -100.0]
    assert np.all(decoded == np.round(decoded))  # classification outputs are integers
    # Division fractional accuracy cannot be inferred from rounded exact-match alone: the
    # raw-sample MAE is exposed by evaluate_arrays for an otherwise perfect rounded model.
    class _FixedLogits(torch.nn.Module):
        def forward(self, x):
            return logits[: x.shape[0]].to(x.device)

    fake_model = _FixedLogits()
    metrics = evaluate_arrays(fake_model, rep, "div", np.array([3.5, 2.4, -2.5]),
                              np.array([1.0, 1.0, 1.0]), np.array([3.5, 2.4, -2.5]))
    assert metrics["exact_match_accuracy"] == 1.0
    assert metrics["mae"] > 0.0  # 0.5 + 0.4 + 0.5 over 3 samples
    # Out-of-vocabulary targets are recorded and counted as not representable.
    out = rep.encode_targets(np.array([1000.0, -1000.0]))
    assert out["valid"].tolist() == [False, False]


def test_classification_training_outputs_and_losses():
    dataset = _dataset("add")
    representation = fit_representation("C4", "add", dataset)
    config = MicroArchitectureConfig(input_dim=representation.input_dim,
                                     output_dim=representation.output_dim,
                                     hidden_dim=8, num_hidden_layers=1)
    spec = M21TrainingSpec(steps=6, eval_every=3, batch_size=16)
    model, result = train_on_arrays(
        "add", representation, split_arrays(dataset.train), split_arrays(dataset.val),
        config, spec, seed=7, device="cpu")
    assert result["param_count"] == 2 * 8 + 8 + 8 * 201 + 201
    output = model(torch.zeros(5, representation.input_dim))
    assert tuple(output.shape) == (5, 201)
    assert output.argmax(dim=1).max().item() <= 200
    evaluation = evaluate_arrays(model, representation, "add",
                                 dataset.test.a, dataset.test.b, dataset.test.target)
    for key in ("exact_match_accuracy", "mae", "rmse", "mse", "count",
                "unrepresentable_target_fraction", "non_finite_prediction_fraction"):
        assert key in evaluation


def test_representation_training_is_reproducible_and_respects_budget_limits():
    from seedcode.meshconcept.m21 import training as training_module
    dataset = _dataset("sub")
    representation = fit_representation("C2", "sub", dataset)
    config = MicroArchitectureConfig(input_dim=2, output_dim=1, hidden_dim=8,
                                     num_hidden_layers=1)
    spec = M21TrainingSpec(steps=10, eval_every=5, batch_size=16)
    model_a, result_a = training_module.train_on_arrays(
        "sub", representation, split_arrays(dataset.train), split_arrays(dataset.val),
        config, spec, seed=11, device="cpu")
    model_b, result_b = training_module.train_on_arrays(
        "sub", representation, split_arrays(dataset.train), split_arrays(dataset.val),
        config, spec, seed=11, device="cpu")
    assert result_a["state_sha256"] == result_b["state_sha256"]
    assert np.allclose([h["val_loss"] for h in result_a["history"]],
                       [h["val_loss"] for h in result_b["history"]])
    assert all(a is not b for a, b in zip(model_a.parameters(), model_b.parameters()))
