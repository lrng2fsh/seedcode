"""Numerical evaluation metrics and suite evaluators for MeshConcept."""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.datasets.arithmetic import PrimitiveDataset, PrimitiveSplit
from seedcode.meshconcept.datasets.expressions import (
    ExpressionSuite, compile_expression_to_graph, evaluate_expression,
)
from seedcode.meshconcept.mesh import Mesh
from seedcode.meshconcept.model import MicroModel


def round_half_away_from_zero(values: np.ndarray | float) -> np.ndarray:
    """Defined integer rounding rule: nearest integer, ties away from zero."""
    array = np.asarray(values, dtype=np.float64)
    return np.sign(array) * np.floor(np.abs(array) + 0.5)


def compute_metrics(predictions: Sequence[float] | np.ndarray,
                    targets: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Compute loss/error/exact-match metrics under the defined rounding rule."""
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    tgt = np.asarray(targets, dtype=np.float64).reshape(-1)
    if pred.shape != tgt.shape:
        raise ValueError(f"prediction shape {pred.shape} != target shape {tgt.shape}")
    if pred.size == 0:
        raise ValueError("cannot evaluate empty predictions")
    errors = pred - tgt
    rounded_pred = round_half_away_from_zero(pred)
    rounded_tgt = round_half_away_from_zero(tgt)
    mse = float(np.mean(errors ** 2))
    return {
        "count": int(pred.size),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(errors))),
        "max_abs_error": float(np.max(np.abs(errors))),
        "exact_match_accuracy": float(np.mean(rounded_pred == rounded_tgt)),
        "raw_exact_match_accuracy": float(np.mean(np.abs(errors) <= 1e-5)),
        "finite_predictions": float(np.mean(np.isfinite(pred))),
        "mean_signed_error": float(np.mean(errors)),
    }


def aggregate_metrics(metric_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean of each numeric metric across a sequence of metric dictionaries."""
    if not metric_dicts:
        return {}
    keys = set.intersection(*(set(item) for item in metric_dicts))
    result: dict[str, Any] = {}
    for key in sorted(keys):
        values = [item[key] for item in metric_dicts]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in values):
            result[key] = float(np.mean(np.asarray(values, dtype=np.float64)))
    return result


@torch.inference_mode()
def predict_micro_model(model: MicroModel, x: torch.Tensor, *,
                        device: str | torch.device = "cpu",
                        batch_size: int = 4096) -> tuple[np.ndarray, dict[str, float]]:
    """Run a micro-model and return scalar-slot predictions plus output diagnostics."""
    model.eval()
    x = x.to(device=device, dtype=torch.float32)
    predictions: list[np.ndarray] = []
    non_value_max = 0.0
    non_value_sum = 0.0
    non_value_count = 0
    value_slot = 0
    for start in range(0, x.shape[0], batch_size):
        output = model(x[start:start + batch_size])
        predictions.append(output[:, value_slot].detach().cpu().numpy().astype(np.float64))
        if output.shape[1] > 1:
            rest = output[:, 1:].detach().cpu().numpy()
            non_value_max = max(non_value_max, float(np.max(np.abs(rest))))
            non_value_sum += float(np.sum(np.abs(rest)))
            non_value_count += int(rest.size)
    diagnostics = {
        "non_value_slots_max_abs": non_value_max,
        "non_value_slots_mean_abs": non_value_sum / max(non_value_count, 1),
    }
    return np.concatenate(predictions, axis=0), diagnostics


def evaluate_model_on_split(model: MicroModel, split: PrimitiveSplit, *,
                            device: str | torch.device = "cpu") -> dict[str, Any]:
    predictions, diagnostics = predict_micro_model(model, split.x, device=device)
    metrics = compute_metrics(predictions, split.target)
    metrics.update(diagnostics)
    return metrics


def evaluate_primitive_model(model: MicroModel, dataset: PrimitiveDataset, *,
                             device: str | torch.device = "cpu") -> dict[str, Any]:
    """Evaluate one micro-model on train/validation/test/extrapolation splits."""
    train_metrics = evaluate_model_on_split(model, dataset.train, device=device)
    val_metrics = evaluate_model_on_split(model, dataset.val, device=device)
    test_metrics = evaluate_model_on_split(model, dataset.test, device=device)
    extrap_metrics = evaluate_model_on_split(model, dataset.extrapolation, device=device)
    return {
        "op": dataset.op_name,
        "dataset_fingerprint": dataset.fingerprint,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "extrapolation": extrap_metrics,
        "generalization_gap": (test_metrics["exact_match_accuracy"]
                               - extrap_metrics["exact_match_accuracy"]),
        "num_activations": 1,
    }


@torch.inference_mode()
def measure_model_latency_ms(model: MicroModel, x: torch.Tensor, *,
                             device: str | torch.device = "cpu",
                             warmup: int = 5, repeats: int = 30) -> dict[str, float]:
    """Measure batched forward latency for a micro-model (batch = len(x))."""
    target = torch.device(device)
    model.eval()
    x = x.to(device=target, dtype=torch.float32)
    for _ in range(warmup):
        model(x)

    def sync() -> None:
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    sync()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return {
        "latency_ms_per_batch": elapsed_ms,
        "latency_ms_per_sample": elapsed_ms / max(int(x.shape[0]), 1),
        "batch_size": int(x.shape[0]),
        "repeats": repeats,
    }


def evaluate_suite(
    suite: ExpressionSuite,
    template_fn: Callable[[Any, int], np.ndarray | tuple[np.ndarray, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Evaluate a suite template-by-template with per-template error accounting."""
    per_template: list[dict[str, Any]] = []
    all_predictions: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_latency_ms = 0.0
    for index, case in enumerate(suite.cases):
        start = time.perf_counter()
        produced = template_fn(case, index)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if isinstance(produced, tuple):
            predictions, info = produced
        else:
            predictions, info = produced, {}
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        if predictions.size != case.count:
            raise ValueError(
                f"template produced {predictions.size} predictions for {case.count} cases")
        metrics = compute_metrics(predictions, case.targets)
        all_predictions.append(predictions)
        all_targets.append(case.targets)
        total_latency_ms += elapsed_ms
        per_template.append({
            "template_index": index,
            "expression": str(info.get("expression", "")) or None,
            "depth": case.depth,
            "node_count": case.node_count,
            "unique_models": case.unique_models,
            "ops": list(case.ops),
            "count": case.count,
            "metrics": metrics,
            "latency_ms": elapsed_ms,
            "info": dict(info),
        })

    overall = compute_metrics(np.concatenate(all_predictions), np.concatenate(all_targets))
    latency_by_depth: dict[str, float] = {}
    latency_by_models: dict[str, float] = {}
    for item in per_template:
        latency_by_depth[str(item["depth"])] = (
            latency_by_depth.get(str(item["depth"]), 0.0) + item["latency_ms"])
        latency_by_models[str(item["unique_models"])] = (
            latency_by_models.get(str(item["unique_models"]), 0.0) + item["latency_ms"])
    return {
        "suite": suite.name,
        "category": suite.category,
        "range": suite.metadata.get("range"),
        "suite_fingerprint": suite.fingerprint(),
        "count": suite.count,
        "metrics": overall,
        "per_template": per_template,
        "latency_ms_total": total_latency_ms,
        "latency_ms_per_template_execution": total_latency_ms / max(len(suite.cases), 1),
        "latency_ms_per_sample": total_latency_ms / max(suite.count, 1),
        "latency_by_depth": latency_by_depth,
        "latency_by_unique_models": latency_by_models,
    }


def evaluate_mesh_suite(mesh: Mesh, suite: ExpressionSuite, model_ids: Mapping[str, str], *,
                        trace_examples: int = 0, trace_id_prefix: str = "") -> dict[str, Any]:
    """Execute every suite template as an oracle-routed MeshConcept graph."""
    per_template_info: list[dict[str, Any]] = []

    def template_fn(case, index: int):
        graph = compile_expression_to_graph(
            case.expression, model_ids=model_ids,
            graph_id=f"{suite.name}:t{index}",
            input_names=case.input_names,
            metadata={"suite": suite.name, "depth": case.depth,
                      "node_count": case.node_count, "unique_models": case.unique_models,
                      "ops": list(case.ops)},
        )
        inputs = {name: torch.from_numpy(case.values[name]) for name in case.input_names}
        trace = mesh.executor.execute(graph, inputs, record_intermediates=False,
                                      record_messages=False)
        info = {
            "expression": graph.metadata.get("expression", ""),
            "graph_id": graph.graph_id,
            "activated_model_ids": trace.activated_model_ids,
            "newly_loaded_model_ids": trace.newly_loaded_model_ids,
            "node_count": trace.node_count,
            "unique_activated_models": trace.unique_activated_models,
            "graph_depth": trace.graph_depth,
            "active_parameter_count": trace.active_parameter_count,
            "activated_parameter_work": trace.activated_parameter_work,
            "execution_latency_ms": trace.latency_ms,
        }
        per_template_info.append(info)
        return np.asarray(trace.outputs["result"], dtype=np.float64), info

    result = evaluate_suite(suite, template_fn)
    for item, info in zip(result["per_template"], per_template_info):
        item["info"].update(info)
        item["activated_model_ids"] = info["activated_model_ids"]
        item["active_parameter_count"] = info["active_parameter_count"]
        item["activated_parameter_work"] = info["activated_parameter_work"]
        item["execution_latency_ms"] = info["execution_latency_ms"]

    example_traces: list[dict[str, Any]] = []
    if trace_examples > 0 and suite.cases:
        case = suite.cases[0]
        graph = compile_expression_to_graph(
            case.expression, model_ids=model_ids, graph_id=f"{suite.name}:trace",
            input_names=case.input_names,
            metadata={"suite": suite.name, "depth": case.depth})
        n_examples = min(trace_examples, case.count)
        for row in range(n_examples):
            inputs = {name: torch.tensor([float(case.values[name][row])])
                      for name in case.input_names}
            trace = mesh.executor.execute(
                graph, inputs,
                trace_id=f"{trace_id_prefix}{suite.name}:row{row}",
                record_intermediates=True, record_messages=True)
            example_traces.append({
                "suite": suite.name,
                "row": row,
                "expression": graph.metadata.get("expression"),
                "inputs": {name: float(case.values[name][row]) for name in case.input_names},
                "target": float(case.targets[row]),
                "prediction": float(trace.outputs["result"][0]),
                "trace": trace.to_dict(),
            })
    result["example_traces"] = example_traces
    result["kind"] = "mesh"
    return result


def evaluate_symbolic_suite(suite: ExpressionSuite, *,
                            min_abs_denominator: float = 0.5) -> dict[str, Any]:
    """Exact deterministic arithmetic execution (correctness reference, not learning)."""
    def template_fn(case, index: int):
        env = {name: case.values[name].astype(np.float64) for name in case.input_names}
        values, valid = evaluate_expression(case.expression, env,
                                            min_abs_denominator=min_abs_denominator)
        if not bool(valid.all()):
            raise RuntimeError("suite contains an invalid expression assignment")
        return values, {"expression": "", "symbolic": True}

    result = evaluate_suite(suite, template_fn)
    result["kind"] = "symbolic"
    return result


def summarize_group_metrics(suite_results: Sequence[Mapping[str, Any]], *,
                            group_key: str) -> dict[str, dict[str, Any]]:
    """Aggregate per-template metrics across suite results grouped by a template field."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for suite_result in suite_results:
        for item in suite_result.get("per_template", []):
            key = str(item.get(group_key))
            weighted = dict(item["metrics"])
            weighted["count"] = item["count"]
            grouped.setdefault(key, []).append(weighted)
    summary: dict[str, dict[str, Any]] = {}
    for key, items in sorted(grouped.items()):
        total = sum(item["count"] for item in items)
        summary[key] = {
            "count": total,
            "mean_exact_match_accuracy": sum(
                item["exact_match_accuracy"] * item["count"] for item in items) / max(total, 1),
            "mean_mae": sum(item["mae"] * item["count"] for item in items) / max(total, 1),
            "mean_rmse": sum(item["rmse"] * item["count"] for item in items) / max(total, 1),
        }
    return summary
