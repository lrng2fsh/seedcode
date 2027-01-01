"""Composition evaluation helpers for M2.1 representation-aware mesh models."""
from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np
import torch

from seedcode.meshconcept.datasets.expressions import (
    Call, Expr, Variable, expression_to_string,
)
from seedcode.meshconcept.evaluator import evaluate_suite, evaluate_symbolic_suite
from seedcode.meshconcept.m21.representations import PrimitiveRepresentation
from seedcode.meshconcept.model import MicroModel

COMPOSITION_SUITES = (
    "comp_observed_combos", "comp_unseen_combos", "comp_unseen_structures",
    "comp_extrapolation", "depth_2", "depth_3", "depth_4",
)


def evaluate_expression_torch(
    expr: Expr,
    env: Mapping[str, np.ndarray],
    models: Mapping[str, MicroModel],
    representations: Mapping[str, PrimitiveRepresentation],
    device: torch.device,
) -> torch.Tensor:
    """Evaluate an expression with decoded outputs passed between representation encoders."""
    def run(node: Expr) -> torch.Tensor:
        if isinstance(node, Variable):
            return torch.from_numpy(np.asarray(env[node.name], dtype=np.float32)).to(device)
        operands = [run(arg) for arg in node.args]
        representation = representations[node.op]
        x = representation.encode_operands(operands)
        model = models[node.op]
        model.eval()
        output = model(x.to(device))
        decoded = representation.decode_tensor(output)
        return decoded.to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        return run(expr).detach().cpu()


def evaluate_suite_with_mesh_models(
    suite: Any, models: Mapping[str, MicroModel],
    representations: Mapping[str, PrimitiveRepresentation],
    *, device: str | torch.device = "cpu",
) -> dict[str, Any]:
    target_device = torch.device(device)

    def template_fn(case, index: int):
        predictions = evaluate_expression_torch(case.expression, case.values, models,
                                                representations, target_device).numpy()
        unique = sorted(set(case.ops))
        active_params = sum(models[op].param_count() for op in unique)
        work = sum(models[op].param_count() for op in case.ops)
        return predictions, {
            "expression": expression_to_string(case.expression),
            "activated_model_ids": [f"primitive.{op}" for op in unique],
            "node_count": case.node_count,
            "unique_activated_models": len(unique),
            "graph_depth": case.depth,
            "active_parameter_count": int(active_params),
            "activated_parameter_work": int(work),
        }

    result = evaluate_suite(suite, template_fn)
    for item in result["per_template"]:
        info = item.get("info", {})
        item["activated_model_ids"] = info.get("activated_model_ids", [])
        item["active_parameter_count"] = info.get("active_parameter_count")
        item["activated_parameter_work"] = info.get("activated_parameter_work")
    result["kind"] = "mesh_m21"
    return result


def evaluate_condition_composition(
    suites: Mapping[str, Any], models: Mapping[str, MicroModel],
    representations: Mapping[str, PrimitiveRepresentation],
    *, device: str | torch.device = "cpu",
    suite_names: tuple[str, ...] = COMPOSITION_SUITES,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for name in suite_names:
        if name in suites:
            results[name] = evaluate_suite_with_mesh_models(
                suites[name], models, representations, device=device)
    primary = ("comp_observed_combos", "comp_unseen_combos", "comp_unseen_structures")
    heldout = [results[name]["metrics"]["exact_match_accuracy"] for name in primary
               if name in results]
    return {
        "suites": results,
        "summary": {
            "heldout_composition_exact_match": float(np.mean(heldout)) if heldout else None,
            "comp_observed_combos": results.get("comp_observed_combos", {}).get(
                "metrics", {}).get("exact_match_accuracy"),
            "comp_unseen_combos": results.get("comp_unseen_combos", {}).get(
                "metrics", {}).get("exact_match_accuracy"),
            "comp_unseen_structures": results.get("comp_unseen_structures", {}).get(
                "metrics", {}).get("exact_match_accuracy"),
            "comp_extrapolation": results.get("comp_extrapolation", {}).get(
                "metrics", {}).get("exact_match_accuracy"),
            "depth_2": results.get("depth_2", {}).get("metrics", {}).get(
                "exact_match_accuracy"),
            "depth_3": results.get("depth_3", {}).get("metrics", {}).get(
                "exact_match_accuracy"),
            "depth_4": results.get("depth_4", {}).get("metrics", {}).get(
                "exact_match_accuracy"),
        },
    }
