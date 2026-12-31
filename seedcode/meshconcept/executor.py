"""Deterministic DAG execution engine for MeshConcept."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from seedcode.meshconcept.contracts import ContractViolationError
from seedcode.meshconcept.message import ConceptMessage, make_message
from seedcode.meshconcept.mesh import (
    ExecutionGraph, ExecutionLimits, ExecutionPlan, validate_graph,
)
from seedcode.meshconcept.registry import ModelRegistry


@dataclass
class ExecutionTrace:
    """Recorded execution evidence for one graph invocation."""

    trace_id: str
    graph_id: str
    node_order: list[str]
    activated_model_ids: list[str]
    newly_loaded_model_ids: list[str]
    activated_model_counts: dict[str, int]
    intermediate_values: dict[str, list[float]]
    outputs: dict[str, list[float]]
    messages: list[dict[str, Any]]
    latency_ms: float
    node_latency_ms: dict[str, float]
    model_latency_ms: dict[str, float]
    batch_size: int
    device: str
    graph_depth: int
    active_parameter_count: int
    activated_parameter_work: int
    node_count: int
    unique_activated_models: int
    record_intermediates: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "graph_id": self.graph_id,
            "node_order": list(self.node_order),
            "activated_model_ids": list(self.activated_model_ids),
            "newly_loaded_model_ids": list(self.newly_loaded_model_ids),
            "activated_model_counts": dict(self.activated_model_counts),
            "intermediate_values": dict(self.intermediate_values),
            "outputs": dict(self.outputs),
            "messages": [dict(message) for message in self.messages],
            "latency_ms": self.latency_ms,
            "node_latency_ms": dict(self.node_latency_ms),
            "model_latency_ms": dict(self.model_latency_ms),
            "batch_size": self.batch_size,
            "device": self.device,
            "graph_depth": self.graph_depth,
            "active_parameter_count": self.active_parameter_count,
            "activated_parameter_work": self.activated_parameter_work,
            "node_count": self.node_count,
            "unique_activated_models": self.unique_activated_models,
            "record_intermediates": self.record_intermediates,
        }


class MeshExecutor:
    """Executes validated DAGs in dependency order, lazily loading only relevant models."""

    def __init__(self, registry: ModelRegistry, *, device: str | torch.device = "cpu",
                 limits: ExecutionLimits | None = None):
        self.registry = registry
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        self.limits = limits or ExecutionLimits()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _convert_inputs(self, graph: ExecutionGraph, inputs: Mapping[str, Any]
                        ) -> tuple[dict[str, torch.Tensor], int]:
        if not isinstance(inputs, Mapping):
            raise ContractViolationError("inputs must be a mapping of input names to values")
        missing = [name for name in graph.input_names if name not in inputs]
        if missing:
            raise ContractViolationError(f"missing external inputs: {missing}")
        unknown = [name for name in inputs if name not in graph.input_names]
        if unknown:
            raise ContractViolationError(f"unknown external inputs: {unknown}")
        converted: dict[str, torch.Tensor] = {}
        for name in graph.input_names:
            value = inputs[name]
            if isinstance(value, torch.Tensor):
                tensor = value.detach().to(device=self.device)
            else:
                tensor = torch.as_tensor(np.asarray(value), device=self.device)
            if tensor.dtype == torch.bool or not (
                    tensor.is_floating_point() or tensor.dtype in (
                        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                raise ContractViolationError(f"input {name!r} has unsupported dtype {tensor.dtype}")
            tensor = tensor.to(dtype=torch.float32)
            if tensor.dim() == 0:
                tensor = tensor.reshape(1)
            elif tensor.dim() != 1:
                raise ContractViolationError(
                    f"input {name!r} must be scalar or rank 1, got shape {tuple(tensor.shape)}")
            if not torch.isfinite(tensor).all():
                raise ContractViolationError(f"input {name!r} contains non-finite values")
            converted[name] = tensor
        lengths = {int(tensor.shape[0]) for tensor in converted.values() if tensor.shape[0] != 1}
        if len(lengths) > 1:
            raise ContractViolationError("external input batch sizes differ")
        batch_size = next(iter(lengths)) if lengths else 1
        for name, tensor in converted.items():
            if tensor.shape[0] == 1 and batch_size != 1:
                converted[name] = tensor.expand(batch_size)
        return converted, batch_size

    def execute(self, graph: ExecutionGraph, inputs: Mapping[str, Any], *,
                trace_id: str | None = None, record_messages: bool = False,
                record_intermediates: bool = True) -> ExecutionTrace:
        plan: ExecutionPlan = validate_graph(graph, registry=self.registry, limits=self.limits)
        external, batch_size = self._convert_inputs(graph, inputs)
        if record_messages and batch_size != 1:
            raise ContractViolationError(
                "record_messages=True is only supported for single-sample execution")
        trace_id = trace_id or uuid.uuid4().hex

        previously_loaded = set(self.registry.active_model_ids())
        newly_loaded: list[str] = []
        for model_id in plan.activated_model_ids:
            if model_id not in previously_loaded:
                newly_loaded.append(model_id)
            # Lazy load activates only models that appear in this graph.
            self.registry.load(model_id, device=self.device)

        node_values: dict[str, torch.Tensor] = {}
        intermediate_values: dict[str, list[float]] = {}
        node_latency_ms: dict[str, float] = {}
        model_latency_ms: dict[str, float] = {mid: 0.0 for mid in plan.activated_model_ids}
        activated_counts: dict[str, int] = {mid: 0 for mid in plan.activated_model_ids}
        messages: list[dict[str, Any]] = []
        total_work = 0

        self._sync()
        start = time.perf_counter()
        with torch.inference_mode():
            for node_id in plan.order:
                node = plan.node_map[node_id]
                record = self.registry.get(node.model_id)
                model = self.registry.get_loaded(node.model_id)
                model.eval()
                operands = []
                for source in node.inputs:
                    if source in external:
                        operands.append(external[source])
                    else:
                        operands.append(node_values[source])
                vector = record.input_contract.assemble_input(
                    operands, batch_size=batch_size, device=self.device, dtype=torch.float32)
                self._sync()
                node_start = time.perf_counter()
                output = model(vector)
                self._sync()
                node_elapsed = (time.perf_counter() - node_start) * 1000.0
                if not isinstance(output, torch.Tensor):
                    raise ContractViolationError(
                        f"model {node.model_id!r} returned a non-tensor output")
                if output.dim() != 2 or output.shape[0] != batch_size:
                    raise ContractViolationError(
                        f"model {node.model_id!r} returned shape {tuple(output.shape)} for "
                        f"batch size {batch_size}")
                record.output_contract.validate_payload(output, allow_batch=True)
                scalar = output[:, record.output_contract.value_slot]
                node_values[node_id] = scalar
                node_latency_ms[node_id] = node_elapsed
                model_latency_ms[node.model_id] += node_elapsed
                activated_counts[node.model_id] += 1
                total_work += record.param_count
                if record_intermediates:
                    intermediate_values[node_id] = [float(v) for v in scalar.detach().cpu().tolist()]
                if record_messages:
                    payload = output[0].detach().cpu()
                    message: ConceptMessage = make_message(
                        node.model_id, payload, schema_id=record.output_contract.schema_id,
                        trace_id=trace_id, confidence=None)
                    messages.append({
                        "node_id": node_id,
                        "source_model_id": node.model_id,
                        "target_model_id": None,
                        **message.to_dict(),
                    })
        self._sync()
        latency_ms = (time.perf_counter() - start) * 1000.0

        outputs: dict[str, list[float]] = {}
        for output_name, ref in plan.output_refs.items():
            value = external[ref] if ref in external else node_values[ref]
            outputs[output_name] = [float(v) for v in value.detach().cpu().tolist()]

        activated_records = [self.registry.get(mid) for mid in plan.activated_model_ids]
        return ExecutionTrace(
            trace_id=trace_id,
            graph_id=graph.graph_id,
            node_order=list(plan.order),
            activated_model_ids=list(plan.activated_model_ids),
            newly_loaded_model_ids=newly_loaded,
            activated_model_counts=activated_counts,
            intermediate_values=intermediate_values,
            outputs=outputs,
            messages=messages,
            latency_ms=latency_ms,
            node_latency_ms=node_latency_ms,
            model_latency_ms=model_latency_ms,
            batch_size=batch_size,
            device=str(self.device),
            graph_depth=plan.graph_depth,
            active_parameter_count=sum(record.param_count for record in activated_records),
            activated_parameter_work=total_work,
            node_count=len(plan.order),
            unique_activated_models=len(plan.activated_model_ids),
            record_intermediates=record_intermediates,
        )
