"""Stage B: per-primitive failure diagnostics on the reproduced Phase 1 seed-42 models."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS, build_primitive_datasets, op_spec
from seedcode.meshconcept.evaluator import compute_metrics, predict_micro_model
from seedcode.meshconcept.m21.common import (
    DEV_DATASET_SEED, ResourceTracker, analytic_param_count, build_evaluation_bundle,
)
from seedcode.meshconcept.m21.plots import bar_chart, line_chart, scatter_chart
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, evaluate_representation_model, split_arrays, train_on_arrays,
)
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.persistence import load_micro_model_checkpoint

MAGNITUDE_BINS = ((0, 1), (2, 5), (6, 10), (11, 15), (16, 20))


def _bin_label(low: int, high: int) -> str:
    return f"{low}-{high}"


def _magnitude_bin(a: np.ndarray, b: np.ndarray, op_name: str) -> np.ndarray:
    if op_spec(op_name).arity == 1:
        magnitude = np.abs(a)
    else:
        magnitude = np.maximum(np.abs(a), np.abs(b))
    labels = np.full(len(magnitude), -1, dtype=np.int64)
    for index, (low, high) in enumerate(MAGNITUDE_BINS):
        mask = (magnitude >= low) & (magnitude <= high) & (labels < 0)
        labels[mask] = index
    return labels


def _sign_category(a: np.ndarray, b: np.ndarray, op_name: str) -> np.ndarray:
    if op_spec(op_name).arity == 1:
        return np.where(a < 0, "neg", np.where(a > 0, "pos", "zero"))
    a_sign = np.where(a < 0, "-", "+")
    b_sign = np.where(b < 0, "-", "+")
    return np.char.add(np.char.add(a_sign.astype(str), b_sign.astype(str)), "")


def _group_metrics(pred: np.ndarray, target: np.ndarray, groups: np.ndarray,
                   *, include_mae: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        if not bool(mask.any()):
            continue
        metrics = compute_metrics(pred[mask], target[mask])
        if include_mae:
            pass
        result[str(group)] = {
            "count": int(mask.sum()),
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mse": metrics["mse"],
            "exact_match_accuracy": metrics["exact_match_accuracy"],
            "bias": metrics["mean_signed_error"],
            "max_abs_error": metrics["max_abs_error"],
        }
    return result


def _split_prediction(split, pred: np.ndarray, op_name: str) -> dict[str, Any]:
    target = np.asarray(split.target, dtype=np.float64)
    magnitude_groups = _magnitude_bin(np.asarray(split.a), np.asarray(split.b), op_name)
    sign_groups = _sign_category(np.asarray(split.a), np.asarray(split.b), op_name)
    metrics = compute_metrics(pred, target)
    return {
        "metrics": metrics,
        "error_by_magnitude": _group_metrics(pred, target, magnitude_groups),
        "error_by_sign": _group_metrics(pred, target, sign_groups),
        "non_finite_fraction": float(np.mean(~np.isfinite(pred))),
        "bias": float(metrics["mean_signed_error"]),
        "max_abs_error": float(metrics["max_abs_error"]),
    }


def _diagnose_primitive(op_name: str, dataset: Any, model: torch.nn.Module, *,
                        history: list[dict[str, Any]],
                        device: str | torch.device = "cpu") -> dict[str, Any]:
    test_pred, test_diag = predict_micro_model(model, dataset.test.x, device=device)
    extrap_pred, extrap_diag = predict_micro_model(model, dataset.extrapolation.x,
                                                  device=device)
    train_pred, _ = predict_micro_model(model, dataset.train.x, device=device)
    val_pred, _ = predict_micro_model(model, dataset.val.x, device=device)
    test = _split_prediction(dataset.test, test_pred, op_name)
    extrap = _split_prediction(dataset.extrapolation, extrap_pred, op_name)
    train = _split_prediction(dataset.train, train_pred, op_name)
    val = _split_prediction(dataset.val, val_pred, op_name)
    train_mae = train["metrics"]["mae"]
    test_mae = test["metrics"]["mae"]
    extrap_mae = extrap["metrics"]["mae"]
    train_exact = train["metrics"]["exact_match_accuracy"]
    test_exact = test["metrics"]["exact_match_accuracy"]
    extrap_exact = extrap["metrics"]["exact_match_accuracy"]
    history_val = [entry["val_loss"] for entry in history]
    still_improving = len(history_val) >= 2 and history_val[-1] < history_val[-2] * 0.98
    suspected: list[str] = []
    if train_mae > 0.25 or train_exact < 0.9:
        suspected.append("underfitting_or_insufficient_capacity_or_optimization")
        if still_improving:
            suspected.append("still_improving_at_end_of_budget")
    if test_mae - train_mae > 0.15 and test_exact < train_exact - 0.05:
        suspected.append("in_domain_generalization_gap")
    if extrap_mae > max(test_mae * 1.5, test_mae + 0.2) or extrap_exact < test_exact - 0.2:
        suspected.append("numerical_representation_or_extrapolation_limitation")
    if not suspected:
        suspected.append("no_major_axis_flagged_within_this_diagnostic_budget")
    return {
        "op": op_name,
        "train": train,
        "validation": val,
        "test": test,
        "extrapolation": extrap,
        "generalization_gap": float(test_exact - extrap_exact),
        "bias_test": float(test["bias"]),
        "bias_extrapolation": float(extrap["bias"]),
        "max_abs_error_test": float(test["max_abs_error"]),
        "max_abs_error_extrapolation": float(extrap["max_abs_error"]),
        "non_finite_fraction_test": float(test["non_finite_fraction"]),
        "non_finite_fraction_extrapolation": float(extrap["non_finite_fraction"]),
        "learning_curve": history,
        "still_improving_at_end_of_budget": bool(still_improving),
        "output_slot_diagnostics": {
            "test_non_value_slots_max_abs": float(test_diag["non_value_slots_max_abs"]),
            "test_non_value_slots_mean_abs": float(test_diag["non_value_slots_mean_abs"]),
            "extrapolation_non_value_slots_max_abs": float(
                extrap_diag["non_value_slots_max_abs"]),
            "extrapolation_non_value_slots_mean_abs": float(
                extrap_diag["non_value_slots_mean_abs"]),
        },
        "suspected_causes": suspected,
    }


def _objective_ablation(dataset_bundle: Any, device: torch.device,
                        tracker: ResourceTracker, seed: int = 42,
                        steps: int = 1000) -> dict[str, Any]:
    """Compare C0 (8-in/8-out), C0s (8-in/1-out) and C2 (compact) on add/sub/mul."""
    spec = M21TrainingSpec(steps=int(steps), eval_every=max(1, min(100, int(steps))),
                           batch_size=256 if steps >= 100 else 16)
    results: dict[str, Any] = {}
    for op_name in ("add", "sub", "mul"):
        arity = op_spec(op_name).arity
        dataset = dataset_bundle.datasets[op_name]
        op_results: dict[str, Any] = {}
        for variant_index, rep_name in enumerate(("C0", "C0s", "C2")):
            representation = fit_representation(rep_name, op_name, dataset)
            config = MicroArchitectureConfig(
                input_dim=representation.input_dim, output_dim=representation.output_dim,
                hidden_dim=16, num_hidden_layers=2, activation="relu")
            model = build_micro_model(config, seed=seed * 100 + variant_index)
            model, result = train_on_arrays(
                op_name, representation, split_arrays(dataset.train),
                split_arrays(dataset.val), config, spec,
                seed=seed * 100 + variant_index, device=device, tracker=tracker)
            evaluation = evaluate_representation_model(model, representation, dataset, op_name,
                                                       device=device)
            op_results[rep_name] = {
                "representation": rep_name,
                "param_count": int(model.param_count()),
                "input_dim": representation.input_dim,
                "output_dim": representation.output_dim,
                "test_mae": evaluation["test"]["mae"],
                "test_rmse": evaluation["test"]["rmse"],
                "test_mse": evaluation["test"]["mse"],
                "test_exact_match": evaluation["test"]["exact_match_accuracy"],
                "validation_exact_match": evaluation["validation"]["exact_match_accuracy"],
                "extrapolation_mae": evaluation["extrapolation"]["mae"],
                "extrapolation_exact_match": evaluation["extrapolation"]["exact_match_accuracy"],
                "train_seconds": result["train_seconds"],
                "state_sha256": result["state_sha256"],
            }
        results[op_name] = op_results
    return {
        "description": "Controlled objective/interface ablation: C0 (8-in/8-out, MSE all slots), "
                       "C0s (8-in scalar raw output, MSE slot 0 only), C2 (compact arity-in scalar-out).",
        "steps": int(steps),
        "model_config": {"hidden_dim": 16, "num_hidden_layers": 2, "activation": "relu"},
        "results": results,
    }


def run_primitive_diagnostics(
    output_dir: str | Path, *, device: str | torch.device,
    tracker: ResourceTracker, checkpoint_root: str | Path | None = None,
    dataset_seed: int = DEV_DATASET_SEED, plot_dir: str | Path | None = None,
    ablation_steps: int = 1000,
) -> dict[str, Any]:
    """Diagnose the reproduced Phase 1 seed-42 mesh checkpoints."""
    output_dir = Path(output_dir)
    target_device = torch.device(device)
    checkpoint_root = Path(checkpoint_root) if checkpoint_root else (
        output_dir / "phase1_reproduction" / "models" / "seed42" / "mesh")
    if not checkpoint_root.exists():
        raise FileNotFoundError(
            f"Phase 1 seed-42 checkpoints not found at {checkpoint_root}; "
            "run the reproduction stage first")
    plot_dir = Path(plot_dir) if plot_dir else output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    datasets = build_primitive_datasets(
        dataset_seed, train_min=-10, train_max=10, train_fraction=0.6, val_fraction=0.15,
        extrapolation_count=500, extrapolation_min=-20, extrapolation_max=20)
    primitives: dict[str, Any] = {}
    plot_files: list[str] = []
    for op_name in PRIMITIVE_OPS:
        checkpoint_dir = checkpoint_root / op_name / "v1"
        model, manifest = load_micro_model_checkpoint(checkpoint_dir, device=target_device)
        history = list(manifest.get("training_history", []))
        diagnosis = _diagnose_primitive(op_name, datasets[op_name], model, history=history,
                                        device=target_device)
        arity = op_spec(op_name).arity
        diagnosis["interface_accounting"] = {
            "input_dim": 8,
            "used_operand_slots": arity,
            "unused_input_slots": 8 - arity,
            "output_dim": 8,
            "used_output_slots": 1,
            "unused_output_slots": 7,
            "unused_output_target_fraction": 7 / 8,
            "reference_params": int(model.param_count()),
            "compact_equivalent_params_h16_l2": analytic_param_count(arity, 1, 16, 2),
            "checkpoint_tensor_sha256": manifest.get("tensor_sha256"),
            "checkpoint_manifest_sha256": manifest.get("manifest_sha256"),
        }
        diagnosis["dataset_fingerprint"] = datasets[op_name].fingerprint
        primitives[op_name] = diagnosis
        # Plots for each primitive.
        if history:
            steps = [entry["step"] for entry in history]
            line_chart(
                plot_dir / f"learning_curve_{op_name}.svg",
                f"Phase 1 seed-42 {op_name}: learning curve", "step", "loss",
                [("train_loss", steps, [entry["train_loss"] for entry in history]),
                 ("val_loss", steps, [entry["val_loss"] for entry in history])],
                log_y=True)
            plot_files.append(f"learning_curve_{op_name}.svg")
        bin_labels = [_bin_label(low, high) for low, high in MAGNITUDE_BINS]
        test_bins = [diagnosis["test"]["error_by_magnitude"].get(label, {}).get("mae", 0.0)
                     for label in bin_labels]
        extrap_bins = [diagnosis["extrapolation"]["error_by_magnitude"].get(label, {}).get("mae", 0.0)
                       for label in bin_labels]
        bar_chart(plot_dir / f"error_by_magnitude_{op_name}.svg",
                  f"Phase 1 seed-42 {op_name}: MAE by operand magnitude", "MAE",
                  bin_labels, [("test", test_bins), ("extrapolation", extrap_bins)])
        plot_files.append(f"error_by_magnitude_{op_name}.svg")
        test_pred, _ = predict_micro_model(model, datasets[op_name].test.x,
                                           device=target_device)
        extrap_pred, _ = predict_micro_model(model, datasets[op_name].extrapolation.x,
                                             device=target_device)
        max_points = 500
        scatter_chart(plot_dir / f"prediction_vs_target_{op_name}.svg",
                      f"Phase 1 seed-42 {op_name}: prediction vs target",
                      "target", "prediction",
                      list(datasets[op_name].test.target[:max_points])
                      + list(datasets[op_name].extrapolation.target[:max_points]),
                      list(test_pred[:max_points]) + list(extrap_pred[:max_points]))
        plot_files.append(f"prediction_vs_target_{op_name}.svg")

    bar_chart(plot_dir / "primitive_exact_match.svg",
              "Phase 1 seed-42 primitives: in-domain vs extrapolation exact-match",
              "exact-match", list(PRIMITIVE_OPS),
              [("test", [primitives[op]["test"]["metrics"]["exact_match_accuracy"]
                         for op in PRIMITIVE_OPS]),
               ("extrapolation",
                [primitives[op]["extrapolation"]["metrics"]["exact_match_accuracy"]
                 for op in PRIMITIVE_OPS])])
    plot_files.append("primitive_exact_match.svg")

    ablation = _objective_ablation(
        build_evaluation_bundle(DEV_DATASET_SEED, 20261232), target_device, tracker, seed=42,
        steps=int(ablation_steps))

    return {
        "schema_version": "meshconcept-m21-diagnostics-v1",
        "stage": "B",
        "checkpoint_root": str(checkpoint_root),
        "dataset_seed": dataset_seed,
        "model_seed": 42,
        "device": str(target_device),
        "primitives": primitives,
        "objective_ablation": ablation,
        "plots": plot_files,
        "summary": {
            op: {
                "test_mae": primitives[op]["test"]["metrics"]["mae"],
                "test_rmse": primitives[op]["test"]["metrics"]["rmse"],
                "test_exact_match": primitives[op]["test"]["metrics"]["exact_match_accuracy"],
                "extrapolation_mae": primitives[op]["extrapolation"]["metrics"]["mae"],
                "extrapolation_exact_match": primitives[op]["extrapolation"]["metrics"][
                    "exact_match_accuracy"],
                "bias_test": primitives[op]["bias_test"],
                "max_abs_error_test": primitives[op]["max_abs_error_test"],
                "non_finite_fraction_test": primitives[op]["non_finite_fraction_test"],
                "suspected_causes": primitives[op]["suspected_causes"],
            }
            for op in PRIMITIVE_OPS
        },
    }
