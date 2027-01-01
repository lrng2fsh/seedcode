"""Stage D: capacity, depth/activation and loss staged search + confirmation."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS, op_spec
from seedcode.meshconcept.m21.common import (
    DEV_DATASET_SEED, DEV_SUITE_SEED, ResourceTracker, analytic_param_count,
    build_evaluation_bundle, mean_std,
)
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.m21.training import M21TrainingSpec, train_primitive_model

PARAMETER_BUDGETS = (100, 250, 500, 1000, 2500, 5000, 10000)
LAYER_OPTIONS = (1, 2, 3)
ACTIVATION_OPTIONS = ("relu", "gelu", "silu")
LOSS_OPTIONS = ("mse", "mae", "huber")
SCREENING_REFERENCE_BUDGET = 1000
CAPACITY_SCREEN_STEPS = 400
CAPACITY_CONFIRM_STEPS = 1000
DEFAULT_RELIABILITY_THRESHOLDS: dict[str, Any] = {
    "add": {"min_exact_match": 0.99},
    "sub": {"min_exact_match": 0.99},
    "mul": {"min_exact_match": 0.95},
    "gt": {"min_exact_match": 0.99},
    "lt": {"min_exact_match": 0.99},
    "min": {"min_exact_match": 0.99},
    "max": {"min_exact_match": 0.99},
    "abs": {"min_exact_match": 0.99},
    "neg": {"min_exact_match": 0.99},
    "div": {"max_mae": 0.10, "max_rmse": 0.25},
}


def find_architecture_for_budget(input_dim: int, output_dim: int, layers: int,
                                 budget: int, activation: str) -> dict[str, Any]:
    """Search an integer hidden width minimizing relative parameter deviation."""
    if layers == 1:
        estimate = max(1, int(round(budget / max(input_dim + output_dim + 1, 1))))
        max_hidden = min(max(estimate * 3 + 20, 32), 6000)
    elif layers == 2:
        estimate = int(round(math.sqrt(budget)))
        max_hidden = min(max(estimate * 4 + 32, 64), 6000)
    else:
        estimate = int(round(budget ** (1.0 / 3.0)))
        max_hidden = min(max(estimate * 6 + 48, 128), 6000)
    best: tuple[float, int, int] | None = None  # (deviation, actual, hidden)
    for hidden in range(1, max_hidden + 1):
        actual = analytic_param_count(input_dim, output_dim, hidden, layers)
        deviation = abs(actual - budget) / max(budget, 1)
        if best is None or (deviation, actual) < (best[0], best[1]):
            best = (deviation, actual, hidden)
    assert best is not None
    deviation, actual, hidden = best
    return {
        "hidden_dim": int(hidden),
        "num_hidden_layers": int(layers),
        "activation": activation,
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "param_count": int(actual),
        "target_budget": int(budget),
        "relative_deviation": float((actual - budget) / max(budget, 1)),
    }


def _meets_reliability(metrics: Mapping[str, Any], op_name: str,
                       thresholds: Mapping[str, Any]) -> bool:
    rule = thresholds.get(op_name, {"min_exact_match": 0.99})
    if "min_exact_match" in rule and metrics["exact_match_accuracy"] < float(rule["min_exact_match"]):
        return False
    if "max_mae" in rule and metrics["mae"] > float(rule["max_mae"]):
        return False
    if "max_rmse" in rule and metrics["rmse"] > float(rule["max_rmse"]):
        return False
    return True


def _score_validation(metrics: Mapping[str, Any], op_name: str) -> float:
    # Higher is better: exact-match, except division where lower MAE is better.
    if op_name == "div":
        return -float(metrics["mae"])
    return float(metrics["exact_match_accuracy"])


def _train_config_run(bundle: Any, op_name: str, representation_name: str,
                      hidden_dim: int, layers: int, activation: str, loss_name: str, *,
                      steps: int, seed: int, device: torch.device, tracker: ResourceTracker,
                      patience: int = 0, min_steps: int = 0) -> dict[str, Any]:
    dataset = bundle.datasets[op_name]
    representation = fit_representation(representation_name, op_name, dataset)
    config = MicroArchitectureConfig(
        input_dim=representation.input_dim, output_dim=representation.output_dim,
        hidden_dim=int(hidden_dim), num_hidden_layers=int(layers), activation=activation)
    effective_loss = loss_name if representation.loss_kind == "mse" else "cross_entropy"
    spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                           loss=loss_name if representation.loss_kind == "mse" else "mse",
                           patience=patience, min_steps=min_steps)
    model, result, _ = train_primitive_model(
        dataset, op_name, representation_name, config, spec,
        seed=int(seed) * 1000 + PRIMITIVE_OPS.index(op_name), device=device, tracker=tracker)
    evaluation = result["evaluation"]
    return {
        "op": op_name,
        "representation": representation_name,
        "config": {
            "hidden_dim": int(hidden_dim), "num_hidden_layers": int(layers),
            "activation": activation, "loss": effective_loss,
            "input_dim": representation.input_dim, "output_dim": representation.output_dim,
        },
        "param_count": int(result["param_count"]),
        "validation": {
            "exact_match_accuracy": evaluation["validation"]["exact_match_accuracy"],
            "mae": evaluation["validation"]["mae"],
            "rmse": evaluation["validation"]["rmse"],
            "mse": evaluation["validation"]["mse"],
        },
        "test": {
            "exact_match_accuracy": evaluation["test"]["exact_match_accuracy"],
            "mae": evaluation["test"]["mae"],
            "rmse": evaluation["test"]["rmse"],
            "mse": evaluation["test"]["mse"],
        },
        "extrapolation": {
            "exact_match_accuracy": evaluation["extrapolation"]["exact_match_accuracy"],
            "mae": evaluation["extrapolation"]["mae"],
            "rmse": evaluation["extrapolation"]["rmse"],
        },
        "train_seconds": result["train_seconds"],
        "steps": result["steps"],
        "planned_steps": steps,
        "early_stopped": result["early_stopped"],
        "examples_seen": result["examples_seen"],
        "estimated_training_flops": result["estimated_training_flops"],
        "state_sha256": result["state_sha256"],
        "meets_reliability_threshold": False,  # filled by caller against validation metrics
    }


def run_capacity_screening(
    output_dir: str | Path, *, device: str | torch.device, tracker: ResourceTracker,
    representation_name: str, dataset_seed: int = DEV_DATASET_SEED,
    suite_seed: int = DEV_SUITE_SEED, seed: int = 42,
    steps: int = CAPACITY_SCREEN_STEPS,
    thresholds: Mapping[str, Any] = DEFAULT_RELIABILITY_THRESHOLDS,
    budgets: Sequence[int] = PARAMETER_BUDGETS,
    layers_options: Sequence[int] = LAYER_OPTIONS,
    activation_options: Sequence[str] = ACTIVATION_OPTIONS,
    loss_options: Sequence[str] = LOSS_OPTIONS,
) -> dict[str, Any]:
    target_device = torch.device(device)
    bundle = build_evaluation_bundle(dataset_seed, suite_seed)
    screen_spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                                  patience=2, min_steps=min(200, steps))
    # D1: parameter budget scan at layers=2, activation=relu, loss=mse.
    d1: list[dict[str, Any]] = []
    for budget in budgets:
        for op_name in PRIMITIVE_OPS:
            representation = fit_representation(representation_name, op_name,
                                                bundle.datasets[op_name])
            arch = find_architecture_for_budget(
                representation.input_dim, representation.output_dim, 2, int(budget), "relu")
            run = _train_config_run(
                bundle, op_name, representation_name, arch["hidden_dim"], 2, "relu",
                "mse", steps=steps, seed=seed, device=target_device, tracker=tracker,
                patience=2, min_steps=min(200, steps))
            run.update({"stage": "D1_capacity", "target_budget": int(budget),
                        "architecture_search": arch})
            run["meets_reliability_threshold"] = _meets_reliability(
                run["validation"], op_name, thresholds)
            d1.append(run)
    # D2: layers x activation at the reference budget (nearest ~1000 params), loss=mse.
    d2: list[dict[str, Any]] = []
    for layers in layers_options:
        for activation in activation_options:
            for op_name in PRIMITIVE_OPS:
                representation = fit_representation(representation_name, op_name,
                                                    bundle.datasets[op_name])
                arch = find_architecture_for_budget(
                    representation.input_dim, representation.output_dim, int(layers),
                    SCREENING_REFERENCE_BUDGET, activation)
                run = _train_config_run(
                    bundle, op_name, representation_name, arch["hidden_dim"], int(layers),
                    activation, "mse", steps=steps, seed=seed, device=target_device,
                    tracker=tracker, patience=2, min_steps=min(200, steps))
                run.update({"stage": "D2_layers_activations",
                            "target_budget": SCREENING_REFERENCE_BUDGET,
                            "architecture_search": arch})
                run["meets_reliability_threshold"] = _meets_reliability(
                    run["validation"], op_name, thresholds)
                d2.append(run)
    # Pick the globally best layer/activation pair by mean validation exact-match.
    pair_scores: dict[tuple[int, str], float] = {}
    for layers in layers_options:
        for activation in activation_options:
            runs = [r for r in d2 if r["config"]["num_hidden_layers"] == int(layers)
                    and r["config"]["activation"] == activation]
            pair_scores[(int(layers), activation)] = float(np.mean(
                [r["validation"]["exact_match_accuracy"] for r in runs]))
    best_pair = max(pair_scores, key=pair_scores.get)
    best_layers, best_activation = best_pair
    # D3: loss scan with the selected layer/activation pair at the reference budget.
    d3: list[dict[str, Any]] = []
    loss_sweep_applicable = True
    for op_name in PRIMITIVE_OPS:
        representation = fit_representation(representation_name, op_name,
                                            bundle.datasets[op_name])
        if representation.loss_kind != "mse":
            loss_sweep_applicable = False
            break
    if loss_sweep_applicable:
        for loss_name in loss_options:
            for op_name in PRIMITIVE_OPS:
                representation = fit_representation(representation_name, op_name,
                                                    bundle.datasets[op_name])
                arch = find_architecture_for_budget(
                    representation.input_dim, representation.output_dim, best_layers,
                    SCREENING_REFERENCE_BUDGET, best_activation)
                run = _train_config_run(
                    bundle, op_name, representation_name, arch["hidden_dim"], best_layers,
                    best_activation, loss_name, steps=steps, seed=seed,
                    device=target_device, tracker=tracker, patience=2,
                    min_steps=min(200, steps))
                run.update({"stage": "D3_losses",
                            "target_budget": SCREENING_REFERENCE_BUDGET,
                            "architecture_search": arch})
                run["meets_reliability_threshold"] = _meets_reliability(
                    run["validation"], op_name, thresholds)
                d3.append(run)
    else:
        # Classification representation: cross-entropy only; record explicit unavailability.
        for op_name in PRIMITIVE_OPS:
            representation = fit_representation(representation_name, op_name,
                                                bundle.datasets[op_name])
            arch = find_architecture_for_budget(
                representation.input_dim, representation.output_dim, best_layers,
                SCREENING_REFERENCE_BUDGET, best_activation)
            run = _train_config_run(
                bundle, op_name, representation_name, arch["hidden_dim"], best_layers,
                best_activation, "mse", steps=steps, seed=seed, device=target_device,
                tracker=tracker, patience=2, min_steps=min(200, steps))
            run.update({"stage": "D3_losses", "target_budget": SCREENING_REFERENCE_BUDGET,
                        "architecture_search": arch,
                        "loss_sweep_note": "classification representation uses cross-entropy; "
                                           "regression loss sweep not applicable"})
            run["meets_reliability_threshold"] = _meets_reliability(
                run["validation"], op_name, thresholds)
            d3.append(run)

    all_runs = d1 + d2 + d3
    selected: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        op_runs = [r for r in all_runs if r["op"] == op_name]
        passing = [r for r in op_runs if r["meets_reliability_threshold"]]
        if passing:
            # Smallest actual parameter count; ties by validation score then stage order.
            chosen = sorted(
                passing,
                key=lambda r: (r["param_count"], -_score_validation(r["validation"], op_name),
                               r["stage"]))[0]
            meets = True
        else:
            chosen = sorted(
                op_runs,
                key=lambda r: (-_score_validation(r["validation"], op_name), r["param_count"],
                               r["stage"]))[0]
            meets = False
        selected[op_name] = {
            "config": dict(chosen["config"]),
            "param_count": chosen["param_count"],
            "target_budget": chosen.get("target_budget"),
            "source_stage": chosen["stage"],
            "meets_reliability_threshold": bool(meets),
            "selection_metrics_validation": dict(chosen["validation"]),
            "selection_rule": "smallest actual parameter count meeting validation reliability "
                              "threshold; if none, best validation score",
        }
    return {
        "stage": "D_screening",
        "representation": representation_name,
        "dataset_seed": dataset_seed,
        "suite_seed": suite_seed,
        "dataset_fingerprint": bundle.fingerprint(),
        "seed": int(seed),
        "steps": steps,
        "batch_size": 256,
        "budgets": [int(b) for b in budgets],
        "layers_options": [int(x) for x in layers_options],
        "activation_options": list(activation_options),
        "loss_options": list(loss_options),
        "reliability_thresholds": dict(thresholds),
        "staged_search": {
            "D1_capacity": {"runs": len(d1)},
            "D2_layers_activations": {"runs": len(d2),
                                      "mean_validation_exact_by_pair": {
                                          f"L{layer}_{act}": score
                                          for (layer, act), score in pair_scores.items()},
                                      "selected_layers": int(best_layers),
                                      "selected_activation": best_activation},
            "D3_losses": {"runs": len(d3), "loss_sweep_applicable": bool(loss_sweep_applicable)},
        },
        "runs": all_runs,
        "selected_configs": selected,
    }


def run_capacity_confirmation(
    output_dir: str | Path, *, device: str | torch.device, tracker: ResourceTracker,
    protocol: Mapping[str, Any], dataset_pairs: Sequence[tuple[int, int]],
    seeds: Sequence[int], steps: int = CAPACITY_CONFIRM_STEPS,
) -> dict[str, Any]:
    target_device = torch.device(device)
    representation_name = protocol.get("selected_representation", "C0")
    selected = protocol["selected_capacity_configs"]
    records: list[dict[str, Any]] = []
    for dataset_seed, suite_seed in dataset_pairs:
        bundle = build_evaluation_bundle(dataset_seed, suite_seed)
        for seed in seeds:
            for op_name in PRIMITIVE_OPS:
                entry = selected[op_name]
                cfg = entry["config"]
                dataset = bundle.datasets[op_name]
                representation = fit_representation(representation_name, op_name, dataset)
                config = MicroArchitectureConfig(
                    input_dim=representation.input_dim, output_dim=representation.output_dim,
                    hidden_dim=int(cfg["hidden_dim"]),
                    num_hidden_layers=int(cfg["num_hidden_layers"]),
                    activation=cfg["activation"])
                loss_name = cfg.get("loss", "mse")
                if representation.loss_kind != "mse":
                    loss_name = "mse"  # ignored; CE used for classification
                spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                                       loss=loss_name if loss_name in ("mse", "mae", "huber") else "mse")
                model, result, _ = train_primitive_model(
                    dataset, op_name, representation_name, config, spec,
                    seed=int(seed) * 1000 + PRIMITIVE_OPS.index(op_name),
                    device=target_device, tracker=tracker)
                evaluation = result["evaluation"]
                records.append({
                    "op": op_name, "dataset_seed": dataset_seed, "suite_seed": suite_seed,
                    "model_seed": int(seed), "representation": representation_name,
                    "param_count": int(result["param_count"]),
                    "planned_target_budget": entry.get("target_budget"),
                    "config": result["model_config"],
                    "loss": loss_name,
                    "validation": {
                        "exact_match_accuracy": evaluation["validation"]["exact_match_accuracy"],
                        "mae": evaluation["validation"]["mae"],
                        "rmse": evaluation["validation"]["rmse"],
                        "mse": evaluation["validation"]["mse"],
                    },
                    "test": {
                        "exact_match_accuracy": evaluation["test"]["exact_match_accuracy"],
                        "mae": evaluation["test"]["mae"],
                        "rmse": evaluation["test"]["rmse"],
                        "mse": evaluation["test"]["mse"],
                    },
                    "extrapolation": {
                        "exact_match_accuracy": evaluation["extrapolation"]["exact_match_accuracy"],
                        "mae": evaluation["extrapolation"]["mae"],
                        "rmse": evaluation["extrapolation"]["rmse"],
                        "mse": evaluation["extrapolation"]["mse"],
                    },
                    "train_seconds": result["train_seconds"],
                    "examples_seen": result["examples_seen"],
                    "estimated_training_flops": result["estimated_training_flops"],
                    "state_sha256": result["state_sha256"],
                })
    aggregate: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        op_records = [r for r in records if r["op"] == op_name]
        aggregate[op_name] = {
            "param_count": int(op_records[0]["param_count"]),
            "config": op_records[0]["config"],
            "test_exact_match": {"mean": mean_std(
                [r["test"]["exact_match_accuracy"] for r in op_records])[0],
                "std": mean_std([r["test"]["exact_match_accuracy"] for r in op_records])[1]},
            "validation_exact_match": {"mean": mean_std(
                [r["validation"]["exact_match_accuracy"] for r in op_records])[0],
                "std": mean_std([r["validation"]["exact_match_accuracy"] for r in op_records])[1]},
            "test_mae": {"mean": mean_std([r["test"]["mae"] for r in op_records])[0],
                         "std": mean_std([r["test"]["mae"] for r in op_records])[1]},
            "test_rmse": {"mean": mean_std([r["test"]["rmse"] for r in op_records])[0],
                          "std": mean_std([r["test"]["rmse"] for r in op_records])[1]},
            "test_mse": {"mean": mean_std([r["test"]["mse"] for r in op_records])[0],
                         "std": mean_std([r["test"]["mse"] for r in op_records])[1]},
            "extrapolation_exact_match": {"mean": mean_std(
                [r["extrapolation"]["exact_match_accuracy"] for r in op_records])[0],
                "std": mean_std([r["extrapolation"]["exact_match_accuracy"] for r in op_records])[1]},
            "extrapolation_mae": {"mean": mean_std(
                [r["extrapolation"]["mae"] for r in op_records])[0],
                "std": mean_std([r["extrapolation"]["mae"] for r in op_records])[1]},
            "mean_train_seconds": mean_std([r["train_seconds"] for r in op_records])[0],
            "mean_estimated_training_flops": mean_std(
                [r["estimated_training_flops"] for r in op_records])[0],
            "runs": len(op_records),
        }
    return {
        "stage": "D_confirmation",
        "representation": representation_name,
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "steps": steps,
        "aggregate": aggregate,
        "runs": records,
    }
