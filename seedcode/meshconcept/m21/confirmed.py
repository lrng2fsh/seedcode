"""Confirmed arithmetic mesh model training and Gate B composition evaluation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS
from seedcode.meshconcept.m21.common import (
    ResourceTracker, build_evaluation_bundle, mean_std, save_m21_checkpoint,
)
from seedcode.meshconcept.m21.composition import (
    COMPOSITION_SUITES, evaluate_condition_composition,
)
from seedcode.meshconcept.m21.domain import build_domain_assets
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, evaluate_representation_model, train_on_arrays,
    train_primitive_model,
)

CONFIRMED_STEPS = 1000


def _config_for(protocol: Mapping[str, Any], op_name: str, representation: Any
                ) -> tuple[MicroArchitectureConfig, str]:
    entry = protocol["selected_capacity_configs"][op_name]
    cfg = entry["config"]
    config = MicroArchitectureConfig(
        input_dim=representation.input_dim, output_dim=representation.output_dim,
        hidden_dim=int(cfg["hidden_dim"]), num_hidden_layers=int(cfg["num_hidden_layers"]),
        activation=cfg["activation"])
    loss_name = cfg.get("loss", "mse")
    if representation.loss_kind != "mse" or loss_name not in ("mse", "mae", "huber"):
        loss_name = "mse"
    return config, loss_name


def train_confirmed_models(
    output_dir: str | Path, *, bundle: Any, protocol: Mapping[str, Any],
    seed: int, device: str | torch.device, tracker: ResourceTracker,
    steps: int = CONFIRMED_STEPS, save_root: str | Path | None = None,
    domain_assets: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the frozen per-op mesh models for one (dataset, seed) confirmation run."""
    target_device = torch.device(device)
    representation_name = protocol["selected_representation"]
    domain_condition = protocol.get("selected_domain_condition", "E0")
    models: dict[str, Any] = {}
    representations: dict[str, Any] = {}
    per_op: dict[str, Any] = {}
    checkpoints: dict[str, Any] = {}
    for op_index, op_name in enumerate(PRIMITIVE_OPS):
        dataset = bundle.datasets[op_name]
        if domain_condition != "E0" and domain_assets is not None:
            pool = domain_assets["pools"][op_name][domain_condition]
            pseudo = SimpleNamespace(train=SimpleNamespace(
                a=pool["train"]["a"], b=pool["train"]["b"], target=pool["train"]["target"]))
            representation = fit_representation(representation_name, op_name, pseudo)
            config, loss_name = _config_for(protocol, op_name, representation)
            spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                                   loss=loss_name)
            model, result = train_on_arrays(
                op_name, representation, pool["train"], pool["val"], config, spec,
                seed=int(seed) * 1000 + op_index, device=target_device, tracker=tracker)
            evaluation = evaluate_representation_model(
                model, representation, dataset, op_name, device=target_device)
            result["evaluation"] = evaluation
        else:
            representation = fit_representation(representation_name, op_name, dataset)
            config, loss_name = _config_for(protocol, op_name, representation)
            spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                                   loss=loss_name)
            model, result, representation = train_primitive_model(
                dataset, op_name, representation_name, config, spec,
                seed=int(seed) * 1000 + op_index, device=target_device, tracker=tracker)
            evaluation = result["evaluation"]
        models[op_name] = model
        representations[op_name] = representation
        per_op[op_name] = {
            "param_count": int(result["param_count"]),
            "model_config": result["model_config"],
            "loss": loss_name,
            "train_seconds": result["train_seconds"],
            "estimated_training_flops": result["estimated_training_flops"],
            "state_sha256": result["state_sha256"],
            "train": {k: evaluation["train"][k] for k in (
                "mse", "rmse", "mae", "exact_match_accuracy")},
            "validation": {k: evaluation["validation"][k] for k in (
                "mse", "rmse", "mae", "exact_match_accuracy")},
            "test": {k: evaluation["test"][k] for k in (
                "mse", "rmse", "mae", "exact_match_accuracy",
                "encode_decode_ms_per_sample", "unrepresentable_target_fraction",
                "non_finite_prediction_fraction")},
            "extrapolation": {k: evaluation["extrapolation"][k] for k in (
                "mse", "rmse", "mae", "exact_match_accuracy",
                "unrepresentable_target_fraction")},
            "validation_exact_match": evaluation["validation"]["exact_match_accuracy"],
            "test_exact_match": evaluation["test"]["exact_match_accuracy"],
            "extrapolation_exact_match": evaluation["extrapolation"]["exact_match_accuracy"],
            "test_mae": evaluation["test"]["mae"],
            "test_rmse": evaluation["test"]["rmse"],
        }
        if save_root is not None:
            directory = Path(save_root) / f"seed{int(seed)}" / op_name / "v1"
            manifest = save_m21_checkpoint(
                directory, model.state_dict(),
                {"model_id": f"confirmed.{op_name}", "op": op_name,
                 "representation": representation_name,
                 "model_config": result["model_config"], "seed": int(seed),
                 "training_steps": int(result["steps"]),
                 "state_sha256": result["state_sha256"],
                 "capabilities": [op_name], "capability_source": "manual"},
                overwrite=True)
            checkpoints[op_name] = {
                "checkpoint_relative": f"seed{int(seed)}/{op_name}/v1",
                "manifest_sha256": manifest["manifest_sha256"],
                "tensor_sha256": manifest["tensor_sha256"],
            }
    return {"models": models, "representations": representations, "per_op": per_op,
            "checkpoints": checkpoints, "seed": int(seed),
            "dataset_seed": bundle.dataset_seed, "suite_seed": bundle.suite_seed}


def evaluate_gate_b_composition(
    run: Mapping[str, Any], suites: Mapping[str, Any], *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    return evaluate_condition_composition(
        suites, run["models"], run["representations"], device=device,
        suite_names=COMPOSITION_SUITES)


def run_gate_b_confirmation(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    device: str | torch.device, tracker: ResourceTracker,
    steps: int = CONFIRMED_STEPS,
    pretrained: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Train (or reuse) confirmed mesh models and evaluate Gate A/B primitive/composition."""
    target_device = torch.device(device)
    runs_out: dict[tuple[int, int], dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    first_run: dict[str, Any] | None = None
    domain_condition = protocol.get("selected_domain_condition", "E0")
    for dataset_seed, suite_seed in dataset_pairs:
        bundle = build_evaluation_bundle(dataset_seed, suite_seed)
        domain_assets = None
        if domain_condition != "E0":
            domain_assets = build_domain_assets(
                int(dataset_seed), int(suite_seed), protocol["selected_representation"])
        for seed in seeds:
            key = (dataset_seed, int(seed))
            if pretrained is not None and key in pretrained:
                run = pretrained[key]
            else:
                save_root = (Path(output_dir) / "models" / "confirmed_mesh" /
                             f"pair{dataset_seed}")
                run = train_confirmed_models(
                    output_dir, bundle=bundle, protocol=protocol, seed=int(seed),
                    device=target_device, tracker=tracker, steps=steps, save_root=save_root,
                    domain_assets=domain_assets)
            runs_out[key] = run
            composition = evaluate_gate_b_composition(run, bundle.suites, device=target_device)
            if first_run is None:
                first_run = {"run": run, "composition": composition,
                             "bundle": bundle, "seed": int(seed),
                             "dataset_seed": dataset_seed}
            records.append({
                "dataset_seed": dataset_seed, "suite_seed": suite_seed,
                "model_seed": int(seed), "per_op": run["per_op"],
                "composition": composition["summary"],
                "composition_suites": {
                    name: result["metrics"] for name, result in composition["suites"].items()},
                "checkpoints": run.get("checkpoints", {}),
            })
    aggregate: dict[str, Any] = {
        "per_op": {}, "composition": {}, "gate_b_heldout_composition": {},
    }
    for op_name in PRIMITIVE_OPS:
        op_records = [record["per_op"][op_name] for record in records]
        aggregate["per_op"][op_name] = {
            "param_count": int(op_records[0]["param_count"]),
            "avg_budget": int(op_records[0]["param_count"]),
            "validation_exact_match": {"mean": mean_std(
                [r["validation_exact_match"] for r in op_records])[0],
                "std": mean_std([r["validation_exact_match"] for r in op_records])[1]},
            "test_exact_match": {"mean": mean_std(
                [r["test_exact_match"] for r in op_records])[0],
                "std": mean_std([r["test_exact_match"] for r in op_records])[1]},
            "test_mae": {"mean": mean_std([r["test_mae"] for r in op_records])[0],
                         "std": mean_std([r["test_mae"] for r in op_records])[1]},
            "test_rmse": {"mean": mean_std([r["test_rmse"] for r in op_records])[0],
                          "std": mean_std([r["test_rmse"] for r in op_records])[1]},
            "test_mse": {"mean": mean_std([r["test"]["mse"] for r in op_records])[0],
                         "std": mean_std([r["test"]["mse"] for r in op_records])[1]},
            "extrapolation_exact_match": {"mean": mean_std(
                [r["extrapolation_exact_match"] for r in op_records])[0],
                "std": mean_std([r["extrapolation_exact_match"] for r in op_records])[1]},
            "extrapolation_mae": {"mean": mean_std(
                [r["extrapolation"]["mae"] for r in op_records])[0],
                "std": mean_std([r["extrapolation"]["mae"] for r in op_records])[1]},
            "mean_train_seconds": mean_std([r["train_seconds"] for r in op_records])[0],
            "mean_estimated_training_flops": mean_std(
                [r["estimated_training_flops"] for r in op_records])[0],
            "runs": len(op_records),
        }
    for suite_name in COMPOSITION_SUITES:
        suite_records = [record["composition_suites"][suite_name] for record in records
                         if suite_name in record["composition_suites"]]
        if not suite_records:
            continue
        aggregate["composition"][suite_name] = {
            "exact_match": {"mean": mean_std(
                [r["exact_match_accuracy"] for r in suite_records])[0],
                "std": mean_std([r["exact_match_accuracy"] for r in suite_records])[1]},
            "mae": {"mean": mean_std([r["mae"] for r in suite_records])[0],
                    "std": mean_std([r["mae"] for r in suite_records])[1]},
            "mse": {"mean": mean_std([r["mse"] for r in suite_records])[0],
                    "std": mean_std([r["mse"] for r in suite_records])[1]},
        }
    heldout_values = [record["composition"]["heldout_composition_exact_match"]
                      for record in records]
    aggregate["gate_b_heldout_composition"] = {
        "mean": mean_std(heldout_values)[0], "std": mean_std(heldout_values)[1],
        "runs": len(heldout_values),
    }
    aggregate["gate_a_primitive_metrics"] = {
        "add_sub_in_domain_exact_match": mean_std(
            [record["per_op"][op]["test_exact_match"]
             for record in records for op in ("add", "sub")])[0],
        "mul_in_domain_exact_match": mean_std(
            [record["per_op"]["mul"]["test_exact_match"] for record in records])[0],
        "comparisons_in_domain_exact_match": mean_std(
            [record["per_op"][op]["test_exact_match"]
             for record in records for op in ("gt", "lt")])[0],
        "div_in_domain_mae": mean_std(
            [record["per_op"]["div"]["test"]["mae"] for record in records])[0],
        "div_in_domain_rmse": mean_std(
            [record["per_op"]["div"]["test"]["rmse"] for record in records])[0],
        "div_in_domain_exact_match": mean_std(
            [record["per_op"]["div"]["test_exact_match"] for record in records])[0],
    }
    result = {
        "stage": "gate_b_confirmation",
        "representation": protocol["selected_representation"],
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "steps": steps,
        "aggregate": aggregate,
        "runs": records,
    }
    return result, runs_out
