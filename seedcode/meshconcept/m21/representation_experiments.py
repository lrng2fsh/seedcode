"""Stage C: representation screening (development) and confirmation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS
from seedcode.meshconcept.m21.common import (
    DEV_DATASET_SEED, DEV_SUITE_SEED, ResourceTracker, build_evaluation_bundle, mean_std,
)
from seedcode.meshconcept.m21.representations import (
    REPRESENTATION_DESCRIPTIONS, REPRESENTATION_NAMES,
)
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, train_primitive_model,
)
from seedcode.meshconcept.persistence import state_dict_sha256

REFERENCE_HIDDEN = 16
REFERENCE_LAYERS = 2
REFERENCE_ACTIVATION = "relu"
SCREENING_STEPS = 1000
CONFIRMATION_STEPS = 1000


def _model_config_for(rep: Any) -> MicroArchitectureConfig:
    return MicroArchitectureConfig(
        input_dim=rep.input_dim, output_dim=rep.output_dim, hidden_dim=REFERENCE_HIDDEN,
        num_hidden_layers=REFERENCE_LAYERS, activation=REFERENCE_ACTIVATION)


def _run_one(
    bundle: Any, op_name: str, rep_name: str, *, seed: int, device: torch.device,
    tracker: ResourceTracker, steps: int, op_index: int,
) -> dict[str, Any]:
    from seedcode.meshconcept.m21.representations import fit_representation

    dataset = bundle.datasets[op_name]
    representation = fit_representation(rep_name, op_name, dataset)
    config = _model_config_for(representation)
    spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                           loss="mse" if representation.loss_kind == "mse" else "mse")
    model, result, representation = train_primitive_model(
        dataset, op_name, rep_name, config, spec,
        seed=int(seed) * 1000 + op_index, device=device, tracker=tracker)
    evaluation = result["evaluation"]
    return {
        "op": op_name,
        "representation": rep_name,
        "param_count": int(result["param_count"]),
        "model_config": result["model_config"],
        "test_exact_match": evaluation["test"]["exact_match_accuracy"],
        "validation_exact_match": evaluation["validation"]["exact_match_accuracy"],
        "validation_mae": evaluation["validation"]["mae"],
        "test_mae": evaluation["test"]["mae"],
        "test_rmse": evaluation["test"]["rmse"],
        "test_mse": evaluation["test"]["mse"],
        "extrapolation_exact_match": evaluation["extrapolation"]["exact_match_accuracy"],
        "extrapolation_mae": evaluation["extrapolation"]["mae"],
        "test_unrepresentable_fraction": evaluation["test"]["unrepresentable_target_fraction"],
        "extrapolation_unrepresentable_fraction": evaluation["extrapolation"][
            "unrepresentable_target_fraction"],
        "test_non_finite_fraction": evaluation["test"]["non_finite_prediction_fraction"],
        "encode_decode_ms_per_sample": evaluation["test"]["encode_decode_ms_per_sample"],
        "test_count": evaluation["test"]["count"],
        "generalization_gap": evaluation["generalization_gap"],
        "train_seconds": result["train_seconds"],
        "estimated_training_flops": result["estimated_training_flops"],
        "steps": result["steps"],
        "early_stopped": result["early_stopped"],
        "best_val_loss": result["best_val_loss"],
        "final_train_loss": result["final_train_loss"],
        "state_sha256": result["state_sha256"],
        "history": result["history"],
        "representation_summary": representation.summary(),
    }


def _summarize_rep(primitives: Mapping[str, Any], rep_name: str) -> dict[str, Any]:
    ops = [primitives[op] for op in PRIMITIVE_OPS]
    return {
        "representation": rep_name,
        "description": REPRESENTATION_DESCRIPTIONS[rep_name],
        "mean_validation_exact_match": mean_std(
            [item["validation_exact_match"] for item in ops])[0],
        "mean_test_exact_match": mean_std([item["test_exact_match"] for item in ops])[0],
        "mean_validation_mae": mean_std([item["validation_mae"] for item in ops])[0],
        "mean_test_mae": mean_std([item["test_mae"] for item in ops])[0],
        "mean_test_rmse": mean_std([item["test_rmse"] for item in ops])[0],
        "add_sub_exact_match": mean_std(
            [primitives["add"]["test_exact_match"], primitives["sub"]["test_exact_match"]])[0],
        "mul_test_exact_match": primitives["mul"]["test_exact_match"],
        "comparisons_exact_match": mean_std(
            [primitives["gt"]["test_exact_match"], primitives["lt"]["test_exact_match"]])[0],
        "mean_extrapolation_exact_match": mean_std(
            [item["extrapolation_exact_match"] for item in ops])[0],
        "mean_extrapolation_mae": mean_std([item["extrapolation_mae"] for item in ops])[0],
        "mean_param_count": mean_std([float(item["param_count"]) for item in ops])[0],
        "mean_encode_decode_ms_per_sample": mean_std(
            [item["encode_decode_ms_per_sample"] for item in ops])[0],
        "total_train_seconds": float(sum(item["train_seconds"] for item in ops)),
        "total_estimated_flops": float(sum(item["estimated_training_flops"] for item in ops)),
        "mean_unrepresentable_fraction_test": mean_std(
            [item["test_unrepresentable_fraction"] for item in ops])[0],
    }


def run_representation_screening(
    output_dir: str | Path, *, device: str | torch.device,
    tracker: ResourceTracker, dataset_seed: int = DEV_DATASET_SEED,
    suite_seed: int = DEV_SUITE_SEED, seed: int = 42,
    steps: int = SCREENING_STEPS,
    representations: Sequence[str] = REPRESENTATION_NAMES,
) -> dict[str, Any]:
    target_device = torch.device(device)
    bundle = build_evaluation_bundle(dataset_seed, suite_seed)
    results: dict[str, Any] = {}
    for rep_name in representations:
        primitives: dict[str, Any] = {}
        for op_index, op_name in enumerate(PRIMITIVE_OPS):
            primitives[op_name] = _run_one(
                bundle, op_name, rep_name, seed=seed, device=target_device,
                tracker=tracker, steps=steps, op_index=op_index)
        results[rep_name] = {
            "primitives": primitives,
            "summary": _summarize_rep(primitives, rep_name),
        }
    ranking = sorted(
        representations,
        key=lambda name: (-(results[name]["summary"]["mean_validation_exact_match"] or 0.0),
                          name))
    return {
        "stage": "C_screening",
        "dataset_seed": dataset_seed,
        "suite_seed": suite_seed,
        "dataset_fingerprint": bundle.fingerprint(),
        "seed": int(seed),
        "steps": steps,
        "model_config": {"hidden_dim": REFERENCE_HIDDEN,
                         "num_hidden_layers": REFERENCE_LAYERS,
                         "activation": REFERENCE_ACTIVATION},
        "selection_rule": "highest mean validation exact-match across the 10 primitives "
                          "(ties broken by representation order in the protocol)",
        "validation_ranking": ranking,
        "selected_by_validation": ranking[0],
        "representations": results,
    }


def run_representation_confirmation(
    output_dir: str | Path, *, device: str | torch.device,
    tracker: ResourceTracker, protocol: Mapping[str, Any],
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    representations: Sequence[str] | None = None,
    steps: int = CONFIRMATION_STEPS,
) -> dict[str, Any]:
    """Confirm frozen representations on independent datasets and five model seeds."""
    target_device = torch.device(device)
    selected = protocol.get("selected_representation", "C0")
    reps = list(representations) if representations else sorted(set([selected, "C0"]))
    records: list[dict[str, Any]] = []
    for dataset_seed, suite_seed in dataset_pairs:
        bundle = build_evaluation_bundle(dataset_seed, suite_seed)
        for seed in seeds:
            for rep_name in reps:
                for op_index, op_name in enumerate(PRIMITIVE_OPS):
                    record = _run_one(
                        bundle, op_name, rep_name, seed=seed, device=target_device,
                        tracker=tracker, steps=steps, op_index=op_index)
                    record.update({"dataset_seed": dataset_seed, "suite_seed": suite_seed,
                                   "model_seed": int(seed)})
                    records.append(record)
    aggregate: dict[str, Any] = {}
    for rep_name in reps:
        per_op: dict[str, Any] = {}
        rep_records = [record for record in records if record["representation"] == rep_name]
        for op_name in PRIMITIVE_OPS:
            op_records = [record for record in rep_records if record["op"] == op_name]
            per_op[op_name] = {
                "param_count": int(op_records[0]["param_count"]),
                "test_exact_match": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["test_exact_match"] for r in op_records]))},
                "validation_exact_match": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["validation_exact_match"] for r in op_records]))},
                "test_mae": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["test_mae"] for r in op_records]))},
                "test_rmse": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["test_rmse"] for r in op_records]))},
                "extrapolation_exact_match": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["extrapolation_exact_match"] for r in op_records]))},
                "extrapolation_mae": {k: v for k, v in zip(
                    ("mean", "std"), mean_std([r["extrapolation_mae"] for r in op_records]))},
                "unrepresentable_fraction_test": mean_std(
                    [r["test_unrepresentable_fraction"] for r in op_records])[0],
                "unrepresentable_fraction_extrapolation": mean_std(
                    [r["extrapolation_unrepresentable_fraction"] for r in op_records])[0],
                "count": len(op_records),
            }
        summary = {
            "representation": rep_name,
            "mean_test_exact_match": mean_std(
                [r["test_exact_match"] for r in rep_records])[0],
            "mean_test_exact_match_std_across_runs": mean_std(
                [r["test_exact_match"] for r in rep_records])[1],
            "mean_validation_exact_match": mean_std(
                [r["validation_exact_match"] for r in rep_records])[0],
            "add_sub_exact_match": mean_std(
                [r["test_exact_match"] for r in rep_records if r["op"] in ("add", "sub")])[0],
            "mul_exact_match": mean_std(
                [r["test_exact_match"] for r in rep_records if r["op"] == "mul"])[0],
            "comparisons_exact_match": mean_std(
                [r["test_exact_match"] for r in rep_records if r["op"] in ("gt", "lt")])[0],
            "mean_extrapolation_exact_match": mean_std(
                [r["extrapolation_exact_match"] for r in rep_records])[0],
            "mean_test_mae": mean_std([r["test_mae"] for r in rep_records])[0],
            "mean_extrapolation_mae": mean_std(
                [r["extrapolation_mae"] for r in rep_records])[0],
            "mean_encode_decode_ms_per_sample": mean_std(
                [r["encode_decode_ms_per_sample"] for r in rep_records])[0],
            "total_train_seconds": float(sum(r["train_seconds"] for r in rep_records)),
            "runs": len(rep_records),
        }
        aggregate[rep_name] = {"per_op": per_op, "summary": summary}
    return {
        "stage": "C_confirmation",
        "selected_representation": selected,
        "confirm_representations": reps,
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "steps": steps,
        "aggregate": aggregate,
        "runs": records,
    }
