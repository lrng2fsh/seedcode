"""Training and evaluation loops for the dense neural baselines (A and D)."""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.config import MeshTrainingConfig
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, PrimitiveDataset, PrimitiveSplit, op_spec,
)
from seedcode.meshconcept.datasets.expressions import (
    COMPOSITION_TRAIN_TEMPLATES, Expr, ExpressionSuite,
    evaluate_expression, sample_expression_assignment,
)
from seedcode.meshconcept.evaluator import compute_metrics, evaluate_suite
from seedcode.meshconcept.persistence import state_dict_sha256
from seedcode.core.runtime import get_device, set_seed


class _Pool:
    def __init__(self, x: torch.Tensor, y: torch.Tensor, op_ids: torch.Tensor):
        self.x = x
        self.y = y
        self.op_ids = op_ids

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def to(self, device: torch.device) -> "_Pool":
        return _Pool(self.x.to(device), self.y.to(device), self.op_ids.to(device))


def _op_index(op_name: str) -> int:
    return PRIMITIVE_OPS.index(op_name)


def _make_pool(datasets: Mapping[str, PrimitiveDataset], op_names: Sequence[str],
               split_name: str) -> _Pool:
    xs, ys, ids = [], [], []
    for op_name in op_names:
        split: PrimitiveSplit = getattr(datasets[op_name], split_name)
        xs.append(split.x)
        ys.append(split.y)
        ids.append(torch.full((split.x.shape[0],), _op_index(op_name), dtype=torch.long))
    return _Pool(torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ids, dim=0))


@torch.no_grad()
def _conditioned_mse(model, pool: _Pool, *, device: torch.device,
                     batch_size: int = 4096) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(pool), batch_size):
        xb = pool.x[start:start + batch_size].to(device)
        yb = pool.y[start:start + batch_size].to(device)
        ids = pool.op_ids[start:start + batch_size].to(device)
        output = model.forward_conditioned(ids, xb)
        total += float(F.mse_loss(output, yb, reduction="sum").item())
    return total / max(pool.y.numel(), 1)


def _make_optimizer(model, config: MeshTrainingConfig):
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                weight_decay=config.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                           weight_decay=config.weight_decay)


def _lr_at(config: MeshTrainingConfig, step: int, total_steps: int) -> float:
    if config.scheduler == "constant":
        return config.learning_rate
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _active_param_count(model) -> int:
    if hasattr(model, "active_parameter_count_per_call"):
        return int(model.active_parameter_count_per_call())
    return int(model.param_count())


def train_dense_primitive_stage(
    model,
    datasets: Mapping[str, PrimitiveDataset],
    *,
    op_names: Sequence[str],
    train_config: MeshTrainingConfig,
    seed: int,
    device: str | torch.device = "cpu",
    steps: int | None = None,
    replay_op_names: Sequence[str] | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    rng_salt: int = 0,
) -> dict[str, Any]:
    """Train a dense baseline on mixed primitive batches (optionally with replay)."""
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    total_steps = int(steps) if steps is not None else train_config.steps
    if total_steps < 1:
        raise ValueError("training requires at least one step")
    set_seed(int(seed))
    model.to(target_device)
    if initial_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in initial_state.items()},
                              strict=True)
    optimizer = _make_optimizer(model, train_config)
    new_train = _make_pool(datasets, op_names, "train").to(target_device)
    new_val = _make_pool(datasets, op_names, "val").to(target_device)
    replay_train = (_make_pool(datasets, replay_op_names, "train").to(target_device)
                    if replay_op_names else None)
    replay_val = (_make_pool(datasets, replay_op_names, "val").to(target_device)
                  if replay_op_names else None)
    eval_train = new_train
    eval_val = new_val
    if replay_train is not None:
        eval_train = _Pool(torch.cat([new_train.x, replay_train.x], 0),
                           torch.cat([new_train.y, replay_train.y], 0),
                           torch.cat([new_train.op_ids, replay_train.op_ids], 0))
        eval_val = _Pool(torch.cat([new_val.x, replay_val.x], 0),
                         torch.cat([new_val.y, replay_val.y], 0),
                         torch.cat([new_val.op_ids, replay_val.op_ids], 0))

    rng = np.random.default_rng([int(seed), 99991, int(rng_salt)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_loss = float("inf")
    model.train()
    _sync(target_device)
    start_time = time.perf_counter()
    for step in range(total_steps):
        lr = _lr_at(train_config, step, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        idx = rng.integers(0, len(new_train), size=train_config.batch_size)
        index_t = torch.from_numpy(idx).to(target_device)
        xb = new_train.x[index_t]
        yb = new_train.y[index_t]
        ids = new_train.op_ids[index_t]
        if replay_train is not None:
            ridx = rng.integers(0, len(replay_train), size=train_config.batch_size)
            ridx_t = torch.from_numpy(ridx).to(target_device)
            xb = torch.cat([xb, replay_train.x[ridx_t]], 0)
            yb = torch.cat([yb, replay_train.y[ridx_t]], 0)
            ids = torch.cat([ids, replay_train.op_ids[ridx_t]], 0)
        output = model.forward_conditioned(ids, xb)
        loss = F.mse_loss(output, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        completed = step + 1
        if completed % train_config.eval_every == 0 or completed == total_steps:
            val_loss = _conditioned_mse(model, new_val, device=target_device)
            model.train()
            history.append({
                "step": completed,
                "train_loss": last_loss,
                "val_loss": val_loss,
                "lr": lr,
            })
            if val_loss < best_val:
                best_val = val_loss
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
    _sync(target_device)
    elapsed = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()},
                              strict=True)
    final_train = _conditioned_mse(model, eval_train, device=target_device)
    final_val = _conditioned_mse(model, new_val, device=target_device)
    new_examples = total_steps * train_config.batch_size
    total_examples = new_examples * (2 if replay_train is not None else 1)
    active_params = _active_param_count(model)
    return {
        "stage": "primitives",
        "op_names": list(op_names),
        "replay_op_names": list(replay_op_names) if replay_op_names else [],
        "history": history,
        "best_val_loss": float(best_val),
        "final_train_loss": float(final_train),
        "final_val_loss": float(final_val),
        "steps": total_steps,
        "batch_size": train_config.batch_size,
        "new_examples_seen": new_examples,
        "examples_seen": total_examples,
        "train_seconds": float(elapsed),
        "param_count": int(model.param_count()),
        "active_param_count_per_call": active_params,
        "estimated_training_flops": float(6 * active_params * total_examples),
        "state_sha256": state_dict_sha256(model.state_dict()),
        "device": str(target_device),
        "optimizer": train_config.optimizer,
        "learning_rate": train_config.learning_rate,
        "weight_decay": train_config.weight_decay,
        "scheduler": train_config.scheduler,
        "seed": int(seed),
    }


def train_dense_composition_stage(
    model,
    *,
    train_config: MeshTrainingConfig,
    seed: int,
    device: str | torch.device = "cpu",
    steps: int | None = None,
    train_min: int = -10,
    train_max: int = 10,
    min_abs_denominator: float = 0.5,
    templates: Sequence[tuple[str, Expr]] = COMPOSITION_TRAIN_TEMPLATES,
    rng_salt: int = 0,
) -> dict[str, Any]:
    """Unrolled oracle-routed composition fine-tuning on the four training templates."""
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    total_steps = int(steps) if steps is not None else train_config.composition_steps
    model.to(target_device)
    if total_steps <= 0:
        return {
            "stage": "composition", "history": [], "steps": 0, "new_examples_seen": 0,
            "examples_seen": 0, "train_seconds": 0.0, "final_train_loss": None,
            "best_val_loss": None, "final_val_loss": None,
            "param_count": int(model.param_count()),
            "active_param_count_per_call": _active_param_count(model),
            "estimated_training_flops": 0.0,
            "state_sha256": state_dict_sha256(model.state_dict()),
            "device": str(target_device), "optimizer": train_config.optimizer,
            "learning_rate": train_config.learning_rate,
            "weight_decay": train_config.weight_decay,
            "scheduler": train_config.scheduler, "seed": int(seed),
        }
    set_seed(int(seed))
    optimizer = _make_optimizer(model, train_config)
    rng = np.random.default_rng([int(seed), 55555, int(rng_salt)])
    history: list[dict[str, Any]] = []
    last_loss = float("inf")
    model.train()
    _sync(target_device)
    start_time = time.perf_counter()
    for step in range(total_steps):
        lr = _lr_at(train_config, step, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        template_index = int(rng.integers(0, len(templates)))
        _name, expr = templates[template_index]
        values = sample_expression_assignment(
            expr, n=train_config.batch_size, rng=rng, low=train_min, high=train_max,
            min_abs_denominator=min_abs_denominator, train_low=train_min,
            train_high=train_max)
        env_np = {name: values[name].astype(np.float64) for name in values}
        targets, valid = evaluate_expression(expr, env_np,
                                             min_abs_denominator=min_abs_denominator)
        if not bool(valid.all()):
            raise RuntimeError("sampled an invalid composition training assignment")
        env_t = {name: torch.from_numpy(array.astype(np.float32)).to(target_device)
                 for name, array in values.items()}
        target_t = torch.from_numpy(targets.astype(np.float32)).to(target_device)
        prediction = _unroll_dense(expr, env_t, model)
        loss = F.mse_loss(prediction, target_t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
        completed = step + 1
        if completed % train_config.eval_every == 0 or completed == total_steps:
            history.append({"step": completed, "train_loss": last_loss, "lr": lr})
    _sync(target_device)
    elapsed = time.perf_counter() - start_time

    # Fixed held-in training sample for a comparable final training loss (no test data).
    eval_rng = np.random.default_rng([int(seed), 77777, int(rng_salt)])
    total_sq, total_count = 0.0, 0
    model.eval()
    with torch.no_grad():
        per_template = 512
        for _name, expr in templates:
            values = sample_expression_assignment(
                expr, n=per_template, rng=eval_rng, low=train_min, high=train_max,
                min_abs_denominator=min_abs_denominator, train_low=train_min,
                train_high=train_max)
            env_np = {name: values[name].astype(np.float64) for name in values}
            targets, valid = evaluate_expression(expr, env_np,
                                                 min_abs_denominator=min_abs_denominator)
            assert bool(valid.all())
            env_t = {name: torch.from_numpy(array.astype(np.float32)).to(target_device)
                     for name, array in values.items()}
            target_t = torch.from_numpy(targets.astype(np.float32)).to(target_device)
            prediction = _unroll_dense(expr, env_t, model)
            total_sq += float(torch.sum((prediction - target_t) ** 2).item())
            total_count += int(prediction.numel())
    examples = total_steps * train_config.batch_size
    active_params = _active_param_count(model)
    return {
        "stage": "composition",
        "history": history,
        "best_val_loss": None,
        "final_train_loss": total_sq / max(total_count, 1),
        "final_val_loss": None,
        "steps": total_steps,
        "batch_size": train_config.batch_size,
        "new_examples_seen": examples,
        "examples_seen": examples,
        "train_seconds": float(elapsed),
        "param_count": int(model.param_count()),
        "active_param_count_per_call": active_params,
        "estimated_training_flops": float(6 * active_params * examples),
        "state_sha256": state_dict_sha256(model.state_dict()),
        "device": str(target_device),
        "optimizer": train_config.optimizer,
        "learning_rate": train_config.learning_rate,
        "weight_decay": train_config.weight_decay,
        "scheduler": train_config.scheduler,
        "seed": int(seed),
    }


def _unroll_dense(expr: Expr, env: Mapping[str, torch.Tensor], model) -> torch.Tensor:
    from seedcode.meshconcept.baselines.monolithic import unroll_expression
    return unroll_expression(expr, env, model.call_op)


# ---------------------------------------------------------------------------
# Evaluation of dense baselines
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _dense_suite_predictions(model, env_np: Mapping[str, np.ndarray], expr: Expr,
                             device: torch.device) -> np.ndarray:
    model.eval()
    env_t = {name: torch.from_numpy(array.astype(np.float32)).to(device)
             for name, array in env_np.items()}
    prediction = _unroll_dense(expr, env_t, model)
    return prediction.detach().cpu().numpy().astype(np.float64)


def evaluate_dense_suite(model, suite: ExpressionSuite, *,
                         device: str | torch.device = "cpu") -> dict[str, Any]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)

    def template_fn(case, index: int):
        values = {name: case.values[name].astype(np.float64) for name in case.input_names}
        predictions = _dense_suite_predictions(model, values, case.expression, target_device)
        info = {
            "expression": "",
            "active_parameter_count": _active_param_count(model),
            "activated_parameter_work": _active_param_count(model) * case.node_count,
            "node_count": case.node_count,
            "unique_activated_models": case.unique_models,
            "graph_depth": case.depth,
        }
        return predictions, info

    result = evaluate_suite(suite, template_fn)
    for item in result["per_template"]:
        item["active_parameter_count"] = item["info"].get("active_parameter_count")
        item["activated_parameter_work"] = item["info"].get("activated_parameter_work")
    result["kind"] = getattr(model, "architecture_dict", lambda: {})().get("kind", "dense")
    result["example_traces"] = []
    return result


@torch.inference_mode()
def evaluate_dense_primitive_split(model, op_name: str, split: PrimitiveSplit, *,
                                   device: str | torch.device = "cpu") -> dict[str, Any]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    model.eval()
    x = split.x.to(target_device)
    op_ids = torch.full((x.shape[0],), _op_index(op_name), dtype=torch.long,
                        device=target_device)
    output = model.forward_conditioned(op_ids, x)
    predictions = output[:, 0].detach().cpu().numpy().astype(np.float64)
    metrics = compute_metrics(predictions, split.target)
    if output.shape[1] > 1:
        rest = output[:, 1:].detach().cpu().numpy()
        metrics["non_value_slots_max_abs"] = float(np.max(np.abs(rest)))
        metrics["non_value_slots_mean_abs"] = float(np.mean(np.abs(rest)))
    return metrics


def evaluate_dense_primitive_model(model, datasets: Mapping[str, PrimitiveDataset], *,
                                   op_names: Sequence[str] | None = None,
                                   device: str | torch.device = "cpu") -> dict[str, Any]:
    names = list(op_names) if op_names is not None else list(datasets)
    results: dict[str, Any] = {}
    for op_name in names:
        dataset = datasets[op_name]
        train = evaluate_dense_primitive_split(model, op_name, dataset.train, device=device)
        val = evaluate_dense_primitive_split(model, op_name, dataset.val, device=device)
        test = evaluate_dense_primitive_split(model, op_name, dataset.test, device=device)
        extrap = evaluate_dense_primitive_split(model, op_name, dataset.extrapolation,
                                                device=device)
        results[op_name] = {
            "op": op_name,
            "dataset_fingerprint": dataset.fingerprint,
            "train": train,
            "validation": val,
            "test": test,
            "extrapolation": extrap,
            "generalization_gap": test["exact_match_accuracy"] - extrap["exact_match_accuracy"],
            "num_activations": 1,
        }
    return results


@torch.inference_mode()
def measure_dense_latency_ms(model, op_name: str, x: torch.Tensor, *,
                             device: str | torch.device = "cpu",
                             warmup: int = 5, repeats: int = 30) -> dict[str, float]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    model.eval()
    x = x.to(target_device, dtype=torch.float32)
    op_ids = torch.full((x.shape[0],), _op_index(op_name), dtype=torch.long,
                        device=target_device)
    for _ in range(warmup):
        model.forward_conditioned(op_ids, x)
    _sync(target_device)
    start = time.perf_counter()
    for _ in range(repeats):
        model.forward_conditioned(op_ids, x)
    _sync(target_device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return {
        "latency_ms_per_batch": elapsed_ms,
        "latency_ms_per_sample": elapsed_ms / max(int(x.shape[0]), 1),
        "batch_size": int(x.shape[0]),
        "repeats": repeats,
    }
