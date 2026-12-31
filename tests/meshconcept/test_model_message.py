"""Micro-model architecture, independent weight ownership and message contracts."""
from __future__ import annotations

import copy

import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig, MeshTrainingConfig
from seedcode.meshconcept.contracts import (
    ContractViolationError, INPUT_CONTRACT, UNARY_INPUT_CONTRACT, VECTOR8_DIM,
    VECTOR8_SCHEMA_ID,
)
from seedcode.meshconcept.datasets.arithmetic import make_primitive_dataset
from seedcode.meshconcept.message import (
    ConceptMessage, get_schema_contract, make_message, receive_as_input,
    send_vector_payload,
)
from seedcode.meshconcept.model import (
    MicroModel, architecture_parameter_count, build_micro_model,
)
from seedcode.meshconcept.trainer import MicroModelTrainer


def _state_copy(model: MicroModel) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_reference_architecture_has_552_parameters():
    config = MicroArchitectureConfig()
    assert architecture_parameter_count(config) == 552
    model = build_micro_model(config, seed=0)
    assert model.param_count() == 552
    assert model.architecture_dict() == {
        "input_dim": 8, "hidden_dim": 16, "output_dim": 8,
        "num_hidden_layers": 2, "activation": "relu",
    }


@pytest.mark.parametrize("config", [
    MicroArchitectureConfig(input_dim=4, hidden_dim=6, output_dim=3, num_hidden_layers=1),
    MicroArchitectureConfig(input_dim=8, hidden_dim=10, output_dim=8, num_hidden_layers=3),
    MicroArchitectureConfig(input_dim=2, hidden_dim=5, output_dim=1, num_hidden_layers=2,
                            activation="tanh"),
])
def test_configurable_architecture_dims_and_layers(config):
    model = build_micro_model(config, seed=3)
    assert model.param_count() == architecture_parameter_count(config)
    out = model(torch.zeros(7, config.input_dim))
    assert tuple(out.shape) == (7, config.output_dim)


def test_invalid_tensor_dimensions_raise():
    model = build_micro_model(seed=0)
    with pytest.raises(ContractViolationError):
        model(torch.zeros(4, 7))
    with pytest.raises(ContractViolationError):
        model(torch.zeros(2, 8, 1))
    with pytest.raises(ContractViolationError):
        INPUT_CONTRACT.assemble_input([torch.zeros(2, 1)], batch_size=2)  # wrong arity/rank
    with pytest.raises(ContractViolationError):
        INPUT_CONTRACT.validate_payload(torch.zeros(3))  # wrong dimension
    with pytest.raises(ContractViolationError):
        UNARY_INPUT_CONTRACT.validate_payload(torch.zeros(2, 7), allow_batch=True)


def test_independent_weight_ownership():
    a = build_micro_model(seed=11)
    b = build_micro_model(seed=12)
    params_a = list(a.parameters())
    params_b = list(b.parameters())
    assert len(params_a) == len(params_b) == 6
    for pa, pb in zip(params_a, params_b):
        assert pa is not pb
        assert pa.data_ptr() != pb.data_ptr()
    # Different seeds produce different initial weights, and tensors are not views of each other.
    assert not torch.equal(params_a[0], params_b[0])
    clone = a.clone_detached()
    assert all(pc is not pa for pc, pa in zip(clone.parameters(), a.parameters()))
    for name, tensor in a.state_dict().items():
        assert torch.equal(tensor, clone.state_dict()[name])


def test_independent_training_does_not_touch_other_model_weights():
    dataset = make_primitive_dataset("add", dataset_seed=7, extrapolation_count=20)
    model_a = build_micro_model(seed=5)
    model_b = build_micro_model(seed=5)
    assert all(torch.equal(x, y) for x, y in zip(model_a.state_dict().values(),
                                                 model_b.state_dict().values()))
    state_a_before = _state_copy(model_a)
    state_b_before = _state_copy(model_b)
    config = MeshTrainingConfig(batch_size=16, steps=30, eval_every=10)
    result = MicroModelTrainer(model_a, config, device="cpu", seed=5).train(
        dataset.train.x, dataset.train.y, dataset.val.x, dataset.val.y)
    assert result.steps == 30
    assert result.state_sha256 != ""
    changed = any(not torch.equal(state_a_before[k], v)
                  for k, v in model_a.state_dict().items())
    assert changed
    assert all(torch.equal(state_b_before[k], v)
               for k, v in model_b.state_dict().items())
    assert not torch.equal(next(model_a.parameters()), next(model_b.parameters()))


def test_independent_training_runs_for_two_different_operations():
    add_data = make_primitive_dataset("add", dataset_seed=9, extrapolation_count=10)
    sub_data = make_primitive_dataset("sub", dataset_seed=9, extrapolation_count=10)
    config = MeshTrainingConfig(batch_size=16, steps=20, eval_every=10)
    add_model = build_micro_model(seed=100)
    sub_model = build_micro_model(seed=101)
    add_result = MicroModelTrainer(add_model, config, seed=100).train(
        add_data.train.x, add_data.train.y, add_data.val.x, add_data.val.y)
    sub_result = MicroModelTrainer(sub_model, config, seed=101).train(
        sub_data.train.x, sub_data.train.y, sub_data.val.x, sub_data.val.y)
    assert add_result.state_sha256 != sub_result.state_sha256
    # Same configuration and seed reproduce identical trained state.
    repeat = build_micro_model(seed=100)
    repeat_result = MicroModelTrainer(repeat, config, seed=100).train(
        add_data.train.x, add_data.train.y, add_data.val.x, add_data.val.y)
    assert repeat_result.state_sha256 == add_result.state_sha256


def test_message_validation_and_optional_confidence():
    payload = torch.arange(VECTOR8_DIM, dtype=torch.float32)
    message = ConceptMessage(
        message_id="m1", source_model_id="primitive.add", payload=payload,
        schema_id=VECTOR8_SCHEMA_ID, confidence=None, trace_id="trace-1")
    assert message.confidence is None
    assert float(message.value) == 0.0
    assert get_schema_contract(message.schema_id).dimension == VECTOR8_DIM
    restored = ConceptMessage.from_dict(message.to_dict())
    assert restored.message_id == "m1" and restored.confidence is None
    assert torch.equal(restored.payload, payload)

    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(7), VECTOR8_SCHEMA_ID, None, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(2, 8), VECTOR8_SCHEMA_ID, None, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(8), "unknown.schema", None, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(8), VECTOR8_SCHEMA_ID, 1.5, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(8), VECTOR8_SCHEMA_ID, -0.1, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add",
                       torch.tensor([float("nan")] + [0.0] * 7), VECTOR8_SCHEMA_ID, None, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("", "primitive.add", torch.zeros(8), VECTOR8_SCHEMA_ID, None, "t")
    with pytest.raises(ContractViolationError):
        ConceptMessage("m2", "primitive.add", torch.zeros(8), VECTOR8_SCHEMA_ID, None, "")
    calibrated = make_message("primitive.add", payload, confidence=0.9, trace_id="t2")
    assert calibrated.confidence == 0.9


def test_message_becomes_consumer_input_vector():
    payload = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    message = send_vector_payload("primitive.sub", payload, trace_id="trace-x")
    consumer_input = receive_as_input(message, INPUT_CONTRACT, extra_operands=[torch.tensor([2.0])])
    assert tuple(consumer_input.shape) == (1, 8)
    assert float(consumer_input[0, 0]) == 3.0
    assert float(consumer_input[0, 1]) == 2.0
    assert float(consumer_input[0, 2:].abs().sum()) == 0.0
    # Unary consumer ignores a missing second operand.
    unary_input = receive_as_input(message, UNARY_INPUT_CONTRACT)
    assert float(unary_input[0, 0]) == 3.0 and float(unary_input[0, 1]) == 0.0
    with pytest.raises(ContractViolationError):
        receive_as_input(message, INPUT_CONTRACT)  # binary contract, only one operand
    wrong_schema = copy.copy(message)
    object.__setattr__(wrong_schema, "schema_id", "other.schema")
    with pytest.raises(ContractViolationError):
        receive_as_input(wrong_schema, INPUT_CONTRACT)
