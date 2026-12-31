"""Mesh graph validation, execution, messaging, limits and error handling."""
from __future__ import annotations

import json

import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.contracts import (
    ContractViolationError, INPUT_CONTRACT, ModelRecord, OUTPUT_CONTRACT,
    UNARY_INPUT_CONTRACT, VECTOR8_SCHEMA_ID,
)
from seedcode.meshconcept.executor import MeshExecutor
from seedcode.meshconcept.mesh import (
    ExecutionGraph, ExecutionLimits, GraphCycleError, GraphNode,
    GraphValidationError, Mesh, validate_graph,
)
from seedcode.meshconcept.message import ConceptMessage, receive_as_input
from seedcode.meshconcept.model import MicroModel, build_micro_model
from seedcode.meshconcept.persistence import (
    record_from_manifest, save_micro_model_checkpoint,
)
from seedcode.meshconcept.registry import InMemoryRegistryStore, ModelRegistry


def _make_registry(tmp_path, ops=("add", "sub", "mul", "abs")):
    registry = ModelRegistry(InMemoryRegistryStore())
    for index, op in enumerate(ops):
        unary = op in ("abs", "neg")
        model = build_micro_model(seed=100 + index)
        directory = tmp_path / op
        manifest = save_micro_model_checkpoint(
            model, directory, model_id=f"primitive.{op}", capabilities=[op], seed=100 + index,
            input_contract=UNARY_INPUT_CONTRACT if unary else INPUT_CONTRACT,
            output_contract=OUTPUT_CONTRACT)
        record = record_from_manifest(manifest, str(directory))
        registry.register(record)
    return registry


def _diamond_graph() -> ExecutionGraph:
    # Declared out of dependency order on purpose; mul depends on add and sub.
    return ExecutionGraph(
        graph_id="diamond",
        input_names=("a", "b", "c", "d"),
        nodes=(
            GraphNode("n_mul", "primitive.mul", ("n_add", "n_sub"), "mul"),
            GraphNode("n_add", "primitive.add", ("a", "b"), "add"),
            GraphNode("n_sub", "primitive.sub", ("c", "d"), "sub"),
        ),
        outputs={"result": "n_mul"},
        metadata={"expression": "(a+b)*(c-d)"},
    )


def test_graph_validation_topological_order_and_serialization(tmp_path):
    registry = _make_registry(tmp_path)
    graph = _diamond_graph()
    plan = validate_graph(graph, registry=registry)
    assert plan.order == ("n_add", "n_sub", "n_mul")
    assert plan.depth_by_node == {"n_add": 1, "n_sub": 1, "n_mul": 2}
    assert plan.graph_depth == 2
    assert plan.activated_model_ids == ("primitive.add", "primitive.sub", "primitive.mul")
    restored = ExecutionGraph.from_dict(graph.to_dict())
    assert restored == graph


def test_diamond_execution_records_trace_and_activates_only_relevant_models(tmp_path):
    registry = _make_registry(tmp_path)
    executor = MeshExecutor(registry, device="cpu")
    graph = _diamond_graph()
    a = torch.tensor([1.0, 2.0, -3.0, 4.0, 0.5])
    b = torch.tensor([0.5, -1.0, 1.0, 2.0, 0.25])
    c = torch.tensor([2.0, 0.0, -1.0, 5.0, 1.0])
    d = torch.tensor([1.0, 3.0, 2.0, -2.0, 0.5])
    trace = executor.execute(graph, {"a": a, "b": b, "c": c, "d": d}, trace_id="t-diamond")

    # Only the three referenced micro-models were loaded; abs stays inactive.
    assert trace.newly_loaded_model_ids == ["primitive.add", "primitive.sub", "primitive.mul"]
    assert trace.activated_model_ids == ["primitive.add", "primitive.sub", "primitive.mul"]
    assert registry.is_loaded("primitive.add")
    assert registry.is_loaded("primitive.mul")
    assert not registry.is_loaded("primitive.abs")
    assert registry.active_model_ids() == ["primitive.add", "primitive.mul", "primitive.sub"]
    assert trace.node_order == ["n_add", "n_sub", "n_mul"]
    assert trace.activated_model_counts == {
        "primitive.add": 1, "primitive.sub": 1, "primitive.mul": 1}
    assert trace.active_parameter_count == 3 * 552
    assert trace.activated_parameter_work == 3 * 552
    assert trace.unique_activated_models == 3 and trace.node_count == 3
    assert trace.graph_depth == 2 and trace.batch_size == 5 and trace.device == "cpu"
    assert trace.latency_ms >= 0.0
    assert set(trace.node_latency_ms) == {"n_add", "n_sub", "n_mul"}
    assert set(trace.intermediate_values) == {"n_add", "n_sub", "n_mul"}
    assert len(trace.outputs["result"]) == 5

    # Compare against direct sequential micro-model calls.
    def direct(op, left, right=None):
        record = registry.get(f"primitive.{op}")
        model = registry.get_loaded(f"primitive.{op}")
        operands = [left] if right is None else [left, right]
        vector = record.input_contract.assemble_input(operands, batch_size=len(left))
        return model(vector)[:, 0]

    add_out = direct("add", a, b)
    sub_out = direct("sub", c, d)
    mul_out = direct("mul", add_out, sub_out)
    assert torch.allclose(torch.tensor(trace.intermediate_values["n_add"]), add_out)
    assert torch.allclose(torch.tensor(trace.intermediate_values["n_sub"]), sub_out)
    assert torch.allclose(torch.tensor(trace.outputs["result"]), mul_out)
    json.dumps(trace.to_dict())  # trace must be JSON-serializable


def test_unary_model_communication_via_concept_message(tmp_path):
    registry = _make_registry(tmp_path, ops=("add", "abs"))
    executor = MeshExecutor(registry, device="cpu")
    graph = ExecutionGraph(
        graph_id="add_then_abs",
        input_names=("a", "b"),
        nodes=(
            GraphNode("n_add", "primitive.add", ("a", "b"), "add"),
            GraphNode("n_abs", "primitive.abs", ("n_add",), "abs"),
        ),
        outputs={"result": "n_abs"},
    )
    trace = executor.execute(graph, {"a": torch.tensor([-4.0]), "b": torch.tensor([1.5])},
                             trace_id="trace-add-abs", record_messages=True)
    assert trace.node_order == ["n_add", "n_abs"]
    assert trace.messages[0]["source_model_id"] == "primitive.add"
    assert trace.messages[0]["schema_id"] == VECTOR8_SCHEMA_ID
    assert trace.messages[0]["confidence"] is None
    first = ConceptMessage.from_dict(trace.messages[0])
    assert len(first.payload) == 8
    assert float(first.payload[0]) == pytest.approx(trace.intermediate_values["n_add"][0])
    # The producer's output payload becomes the consumer's validated input vector.
    consumer_input = receive_as_input(first, UNARY_INPUT_CONTRACT)
    abs_model = registry.get_loaded("primitive.abs")
    abs_model.eval()
    with torch.inference_mode():
        consumer_output = abs_model(consumer_input)[:, 0]
    assert float(consumer_output[0]) == pytest.approx(trace.intermediate_values["n_abs"][0])
    assert float(consumer_output[0]) == pytest.approx(float(trace.outputs["result"][0]))
    assert trace.messages[1]["source_model_id"] == "primitive.abs"
    assert trace.messages[1]["trace_id"] == "trace-add-abs"
    # Recording per-sample messages is rejected for batched execution.
    with pytest.raises(ContractViolationError):
        executor.execute(graph, {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0, 1.0])},
                         record_messages=True)


def test_cycle_detection(tmp_path):
    registry = _make_registry(tmp_path)
    cycle = ExecutionGraph(
        graph_id="cycle",
        input_names=("a",),
        nodes=(
            GraphNode("n1", "primitive.add", ("a", "n2")),
            GraphNode("n2", "primitive.sub", ("n1", "a")),
        ),
        outputs={"result": "n1"},
    )
    with pytest.raises(GraphCycleError):
        validate_graph(cycle, registry=registry)
    self_cycle = ExecutionGraph(
        graph_id="self",
        input_names=("a",),
        nodes=(GraphNode("n1", "primitive.add", ("a", "n1")),),
        outputs={"result": "n1"},
    )
    with pytest.raises(GraphCycleError):
        validate_graph(self_cycle, registry=registry)
    with pytest.raises(GraphCycleError):
        MeshExecutor(registry).execute(cycle, {"a": torch.tensor([1.0])})


def test_invalid_graphs_are_rejected(tmp_path):
    registry = _make_registry(tmp_path)
    base = _diamond_graph()
    # Unknown source reference.
    bad = ExecutionGraph("bad", base.input_names, (
        GraphNode("n_mul", "primitive.mul", ("n_add", "missing")),
        GraphNode("n_add", "primitive.add", ("a", "b")),
    ), {"result": "n_mul"})
    with pytest.raises(GraphValidationError):
        validate_graph(bad, registry=registry)
    # Duplicate node ids.
    duplicate = ExecutionGraph("dup", ("a", "b"), (
        GraphNode("n1", "primitive.add", ("a", "b")),
        GraphNode("n1", "primitive.add", ("a", "b")),
    ), {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(duplicate, registry=registry)
    # Node id colliding with external input name.
    collision = ExecutionGraph("collision", ("a", "b"), (
        GraphNode("a", "primitive.add", ("a", "b")),
    ), {"result": "a"})
    with pytest.raises(GraphValidationError):
        validate_graph(collision, registry=registry)
    # Output referencing an unknown node.
    bad_output = ExecutionGraph("out", ("a", "b"), (
        GraphNode("n1", "primitive.add", ("a", "b")),
    ), {"result": "n2"})
    with pytest.raises(GraphValidationError):
        validate_graph(bad_output, registry=registry)
    # Dead node that does not reach any output.
    unused = ExecutionGraph("unused", ("a", "b", "c", "d"), (
        GraphNode("n1", "primitive.add", ("a", "b")),
        GraphNode("n2", "primitive.sub", ("c", "d")),
    ), {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(unused, registry=registry)
    # Arity mismatch (binary add given one input).
    arity = ExecutionGraph("arity", ("a",), (
        GraphNode("n1", "primitive.add", ("a",)),
    ), {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(arity, registry=registry)
    # Capability mismatch and unknown model.
    wrong_capability = ExecutionGraph("cap", ("a", "b"), (
        GraphNode("n1", "primitive.add", ("a", "b"), capability="mul"),
    ), {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(wrong_capability, registry=registry)
    unknown_model = ExecutionGraph("unknown", ("a", "b"), (
        GraphNode("n1", "primitive.missing", ("a", "b")),
    ), {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(unknown_model, registry=registry)
    # Retired model cannot be used.
    registry.retire("primitive.add")
    with pytest.raises(GraphValidationError):
        validate_graph(base, registry=registry)
    # Empty inputs / outputs / nodes.
    empty_inputs = ExecutionGraph("x", (), (GraphNode("n1", "primitive.add", ("a", "b")),),
                                  {"result": "n1"})
    with pytest.raises(GraphValidationError):
        validate_graph(empty_inputs, registry=registry)
    with pytest.raises(GraphValidationError):
        validate_graph(ExecutionGraph("x", ("a", "b"), (), {"result": "n1"}), registry=registry)
    with pytest.raises(GraphValidationError):
        validate_graph(ExecutionGraph("x", ("a", "b"), (
            GraphNode("n1", "primitive.add", ("a", "b")),), {}), registry=registry)


def test_execution_limits_are_enforced(tmp_path):
    registry = _make_registry(tmp_path)
    graph = _diamond_graph()
    with pytest.raises(GraphValidationError):
        validate_graph(graph, registry=registry, limits=ExecutionLimits(max_nodes=2))
    with pytest.raises(GraphValidationError):
        validate_graph(graph, registry=registry, limits=ExecutionLimits(max_depth=1))
    with pytest.raises(GraphValidationError):
        validate_graph(graph, registry=registry, limits=ExecutionLimits(max_activated_models=2))
    with pytest.raises(GraphValidationError):
        validate_graph(graph, registry=registry, limits=ExecutionLimits(max_inputs=2))
    two_outputs = ExecutionGraph(
        graph_id="two", input_names=graph.input_names,
        nodes=(GraphNode("n_add", "primitive.add", ("a", "b"), "add"),
               GraphNode("n_sub", "primitive.sub", ("c", "d"), "sub")),
        outputs={"left": "n_add", "right": "n_sub"})
    with pytest.raises(GraphValidationError):
        validate_graph(two_outputs, registry=registry, limits=ExecutionLimits(max_outputs=1))
    # Multiple outputs execute and return both values.
    trace = MeshExecutor(registry).execute(
        two_outputs, {"a": torch.tensor([1.0]), "b": torch.tensor([2.0]),
                      "c": torch.tensor([5.0]), "d": torch.tensor([1.0])})
    assert set(trace.outputs) == {"left", "right"}
    # Executor uses its configured limits.
    limited = MeshExecutor(registry, limits=ExecutionLimits(max_nodes=2))
    with pytest.raises(GraphValidationError):
        limited.execute(graph, {"a": torch.tensor([1.0]), "b": torch.tensor([1.0]),
                                "c": torch.tensor([1.0]), "d": torch.tensor([1.0])})


def test_invalid_model_output_dimension_raises_contract_error(tmp_path):
    registry = ModelRegistry(InMemoryRegistryStore())
    wrong = MicroModel(MicroArchitectureConfig(input_dim=8, hidden_dim=8, output_dim=4))
    record = ModelRecord(
        model_id="wrong.output", version="1", architecture=wrong.architecture_dict(),
        input_contract=INPUT_CONTRACT, output_contract=OUTPUT_CONTRACT,
        capabilities=["add"], status="registered", checkpoint="dummy",
        param_count=wrong.param_count())
    registry.register(record)
    registry.load("wrong.output", device="cpu",
                  loader=lambda path, device="cpu": (wrong, {}))
    graph = ExecutionGraph("wrong", ("a", "b"), (
        GraphNode("n1", "wrong.output", ("a", "b")),), {"result": "n1"})
    with pytest.raises(ContractViolationError):
        MeshExecutor(registry).execute(graph, {"a": torch.tensor([1.0]),
                                               "b": torch.tensor([2.0])})
    # Wrong input dimension raises as well.
    wrong_input = MicroModel(MicroArchitectureConfig(input_dim=7, hidden_dim=8, output_dim=8))
    record2 = ModelRecord(
        model_id="wrong.input", version="1", architecture=wrong_input.architecture_dict(),
        input_contract=INPUT_CONTRACT, output_contract=OUTPUT_CONTRACT,
        capabilities=["add"], status="registered", checkpoint="dummy",
        param_count=wrong_input.param_count())
    registry2 = ModelRegistry(InMemoryRegistryStore())
    registry2.register(record2)
    registry2.load("wrong.input", device="cpu",
                   loader=lambda path, device="cpu": (wrong_input, {}))
    graph2 = ExecutionGraph("wrong2", ("a", "b"), (
        GraphNode("n1", "wrong.input", ("a", "b")),), {"result": "n1"})
    with pytest.raises(ContractViolationError):
        MeshExecutor(registry2).execute(graph2, {"a": torch.tensor([1.0]),
                                                 "b": torch.tensor([2.0])})


def test_missing_inputs_and_mesh_facade(tmp_path):
    registry = _make_registry(tmp_path, ops=("add",))
    mesh = Mesh(registry, device="cpu")
    graph = ExecutionGraph("add", ("a", "b"), (
        GraphNode("n1", "primitive.add", ("a", "b"), "add"),), {"result": "n1"})
    with pytest.raises(ContractViolationError):
        mesh.execute(graph, {"a": torch.tensor([1.0])})
    with pytest.raises(ContractViolationError):
        mesh.execute(graph, {"a": torch.tensor([1.0]), "b": torch.tensor([2.0]),
                             "extra": torch.tensor([0.0])})
    trace = mesh.execute(graph, {"a": 1.0, "b": 2.0})
    assert trace.batch_size == 1 and len(trace.outputs["result"]) == 1
    # Scalars broadcast against batched inputs.
    trace = mesh.execute(graph, {"a": 1.0, "b": torch.tensor([2.0, 3.0])})
    assert trace.batch_size == 2 and len(trace.outputs["result"]) == 2
    # Invalid external input shape is rejected.
    with pytest.raises(ContractViolationError):
        mesh.execute(graph, {"a": torch.zeros(2, 2), "b": torch.zeros(2)})
