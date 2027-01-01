"""Representation-aware primitive training/evaluation for M2.1."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.core.runtime import get_device, set_seed
from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import op_spec
from seedcode.meshconcept.evaluator import compute_metrics
from seedcode.meshconcept.m21.common import ResourceTracker
from seedcode.meshconcept.m21.representations import PrimitiveRepresentation, fit_representation
from seedcode.meshconcept.model import MicroModel, build_micro_model
from seedcode.meshconcept.persistence import state_dict_sha256


@dataclass(frozen=True)
class M21TrainingSpec:
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    steps: int = 1000
    eval_every: int = 100
    scheduler: str = "cosine"
    loss: str = "mse"  # regression losses: mse, mae, huber; classification uses CE
    huber_delta: float = 1.0
    patience: int = 0  # validation checks without improvement; 0 disables early stopping
    min_steps: int = 0

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "adam", "sgd"):
            raise ValueError("unsupported optimizer")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("unsupported scheduler")
        if self.loss not in ("mse", "mae", "huber"):
            raise ValueError("unsupported regression loss")
        for name in ("batch_size", "steps", "eval_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.patience < 0:
            raise ValueError("patience must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M21TrainingSpec":
        return cls(**dict(data))


def _optimizer(model: MicroModel, spec: M21TrainingSpec) -> torch.optim.Optimizer:
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=spec.learning_rate,
                                 weight_decay=spec.weight_decay)
    if spec.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=spec.learning_rate,
                                weight_decay=spec.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=spec.learning_rate,
                           weight_decay=spec.weight_decay)


def _lr(spec: M21TrainingSpec, step: int, total: int) -> float:
    if spec.scheduler == "constant":
        return spec.learning_rate
    progress = min(max(step / max(total, 1), 0.0), 1.0)
    return spec.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def _loss(output: torch.Tensor, encoded: Mapping[str, Any],
          representation: PrimitiveRepresentation, spec: M21TrainingSpec) -> torch.Tensor:
    kind = encoded["kind"]
    if kind == "mse":
        target = encoded["regression"]
        if spec.loss == "mse":
            return F.mse_loss(output, target)
        if spec.loss == "mae":
            return F.l1_loss(output, target)
        return F.huber_loss(output, target, delta=spec.huber_delta)
    if kind == "digit_ce":
        labels = encoded["labels"]
        losses = [
            F.cross_entropy(output[:, 0:3], labels[:, 0]),
            F.cross_entropy(output[:, 3:13], labels[:, 1]),
            F.cross_entropy(output[:, 13:23], labels[:, 2]),
            F.cross_entropy(output[:, 23:33], labels[:, 3]),
        ]
        return sum(losses) / 4.0
    if kind == "int_ce":
        return F.cross_entropy(output, encoded["labels"])
    raise ValueError(f"unknown encoded target kind: {kind}")


def encode_arrays(representation: PrimitiveRepresentation, op_name: str,
                  a: np.ndarray, b: np.ndarray, target: np.ndarray) -> dict[str, torch.Tensor]:
    a_t = torch.from_numpy(np.asarray(a, dtype=np.float32))
    if representation.arity == 1:
        x = representation.encode_operands([a_t])
    else:
        b_t = torch.from_numpy(np.asarray(b, dtype=np.float32))
        x = representation.encode_operands([a_t, b_t])
    encoded = representation.encode_targets(np.asarray(target, dtype=np.float64))
    result = {"x": x}
    result.update(encoded)
    return result


def split_arrays(split: Any) -> dict[str, np.ndarray]:
    return {"a": np.asarray(split.a), "b": np.asarray(split.b),
            "target": np.asarray(split.target, dtype=np.float64)}


def _to_device(encoded: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in encoded.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, np.ndarray):
            moved[key] = torch.from_numpy(value.astype(np.bool_)).to(device)
        else:
            moved[key] = value
    return moved


def _batch_targets(encoded: Mapping[str, Any], index: torch.Tensor,
                   kind: str) -> dict[str, Any]:
    batch: dict[str, Any] = {"kind": kind}
    if kind == "mse":
        batch["regression"] = encoded["regression"][index]
    elif kind == "digit_ce":
        batch["labels"] = encoded["labels"][index]
    else:
        batch["labels"] = encoded["labels"][index]
    return batch


@torch.no_grad()
def _full_loss(model: MicroModel, encoded: Mapping[str, Any],
               representation: PrimitiveRepresentation, spec: M21TrainingSpec,
               device: torch.device, batch_size: int = 4096) -> float:
    model.eval()
    n = int(encoded["x"].shape[0])
    total = 0.0
    count = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = encoded["x"][start:end].to(device)
        index = torch.arange(start, end, device=encoded["x"].device)
        valid = encoded["valid"][start:end]
        if bool(valid.all()):
            idx_local = torch.arange(end - start, device=device)
            batch = {"kind": encoded["kind"]}
            if encoded["kind"] == "mse":
                batch["regression"] = encoded["regression"][start:end].to(device)
            else:
                batch["labels"] = encoded["labels"][start:end].to(device)
            loss = _loss(model(xb), batch, representation, spec)
            total += float(loss.item()) * (end - start)
            count += end - start
        else:
            valid_idx = torch.nonzero(valid, as_tuple=True)[0]
            if valid_idx.numel() == 0:
                continue
            xb_valid = xb[valid_idx]
            batch = {"kind": encoded["kind"]}
            if encoded["kind"] == "mse":
                batch["regression"] = encoded["regression"][start:end].to(device)[valid_idx]
            else:
                batch["labels"] = encoded["labels"][start:end].to(device)[valid_idx]
            loss = _loss(model(xb_valid), batch, representation, spec)
            total += float(loss.item()) * int(valid_idx.numel())
            count += int(valid_idx.numel())
    return total / max(count, 1)


def train_on_arrays(
    op_name: str,
    representation: PrimitiveRepresentation,
    train_arrays: Mapping[str, np.ndarray],
    val_arrays: Mapping[str, np.ndarray],
    model_config: MicroArchitectureConfig,
    spec: M21TrainingSpec,
    *,
    seed: int,
    device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None,
    steps: int | None = None,
    model: MicroModel | None = None,
) -> tuple[MicroModel, dict[str, Any]]:
    """Train one primitive model from encoded arrays with validation-based selection."""
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    total_steps = int(steps) if steps is not None else int(spec.steps)
    if total_steps < 1:
        raise ValueError("training requires at least one step")
    set_seed(int(seed))
    if model is None:
        model = build_micro_model(model_config, seed=int(seed))
    model.to(target_device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    optimizer = _optimizer(model, spec)
    train_encoded = _to_device(encode_arrays(representation, op_name, train_arrays["a"],
                                             train_arrays["b"], train_arrays["target"]),
                               target_device)
    val_encoded = _to_device(encode_arrays(representation, op_name, val_arrays["a"],
                                           val_arrays["b"], val_arrays["target"]),
                             target_device)
    n_train = int(train_encoded["x"].shape[0])
    rng = np.random.default_rng([int(seed), 2027])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    checks_without_improvement = 0
    early_stopped = False
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    start = time.perf_counter()
    for step in range(total_steps):
        lr = _lr(spec, step, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = rng.integers(0, n_train, size=spec.batch_size)
        index_t = torch.from_numpy(indices).to(target_device)
        xb = train_encoded["x"][index_t]
        batch = _batch_targets(train_encoded, index_t, train_encoded["kind"])
        output = model(xb)
        loss = _loss(output, batch, representation, spec)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_train = float(loss.item())
        completed = step + 1
        if completed % spec.eval_every == 0 or completed == total_steps:
            val_loss = _full_loss(model, val_encoded, representation, spec, target_device)
            history.append({"step": completed, "train_loss": last_train,
                            "val_loss": val_loss, "lr": lr})
            model.train()
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
            if (spec.patience > 0 and completed >= spec.min_steps
                    and checks_without_improvement >= spec.patience):
                early_stopped = True
                break
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()}, strict=True)
    final_val = _full_loss(model, val_encoded, representation, spec, target_device)
    final_train = _full_loss(model, train_encoded, representation, spec, target_device)
    param_count = model.param_count()
    examples_seen = int(history[-1]["step"] if history else 0) * spec.batch_size
    flops = float(6 * param_count * examples_seen)
    if tracker is not None:
        tracker.record_training(steps=int(history[-1]["step"] if history else 0),
                                examples=examples_seen, flops=flops)
    result = {
        "op": op_name,
        "representation": representation.name,
        "model_config": model.architecture_dict(),
        "param_count": int(param_count),
        "history": history,
        "best_val_loss": float(best_val),
        "final_train_loss": float(final_train),
        "final_val_loss": float(final_val),
        "steps": int(history[-1]["step"] if history else 0),
        "planned_steps": total_steps,
        "early_stopped": bool(early_stopped),
        "batch_size": spec.batch_size,
        "examples_seen": examples_seen,
        "train_seconds": float(elapsed),
        "estimated_training_flops": flops,
        "state_sha256": state_dict_sha256(model.state_dict()),
        "seed": int(seed),
        "device": str(target_device),
        "optimizer": spec.optimizer,
        "learning_rate": spec.learning_rate,
        "weight_decay": spec.weight_decay,
        "scheduler": spec.scheduler,
        "loss": spec.loss,
    }
    return model, result


@torch.inference_mode()
def evaluate_arrays(
    model: MicroModel,
    representation: PrimitiveRepresentation,
    op_name: str,
    a: np.ndarray,
    b: np.ndarray,
    target: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    measure_cost: bool = False,
) -> dict[str, Any]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    model.eval()
    a_t = torch.from_numpy(np.asarray(a, dtype=np.float32)).to(target_device)
    b_t = torch.from_numpy(np.asarray(b, dtype=np.float32)).to(target_device)
    operand_tensors = [a_t] if representation.arity == 1 else [a_t, b_t]
    start = time.perf_counter()
    x = representation.encode_operands(operand_tensors)
    output = model(x)
    predictions = representation.decode_numpy(output)
    cost_ms = (time.perf_counter() - start) * 1000.0
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    encoded_targets = representation.encode_targets(np.asarray(target, dtype=np.float64))
    valid = np.asarray(encoded_targets["valid"], dtype=bool)
    metrics = compute_metrics(predictions, np.asarray(target, dtype=np.float64))
    metrics["non_finite_prediction_fraction"] = float(np.mean(~np.isfinite(predictions)))
    metrics["unrepresentable_target_fraction"] = float(np.mean(~valid))
    metrics["representable_count"] = int(np.sum(valid))
    if measure_cost:
        repeats = 3
        start = time.perf_counter()
        for _ in range(repeats):
            x = representation.encode_operands(operand_tensors)
            output = model(x)
            predictions = representation.decode_numpy(output)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        encode_decode_ms = (time.perf_counter() - start) * 1000.0 / repeats
        metrics["encode_decode_ms_per_sample"] = encode_decode_ms / max(len(predictions), 1)
        metrics["encode_decode_ms_per_batch"] = encode_decode_ms
        metrics["batch_size"] = int(len(predictions))
    return metrics


def evaluate_arrays_split(
    model: MicroModel,
    representation: PrimitiveRepresentation,
    op_name: str,
    split: Any,
    *,
    device: str | torch.device = "cpu",
    measure_cost: bool = False,
) -> dict[str, Any]:
    return evaluate_arrays(model, representation, op_name, split.a, split.b, split.target,
                           device=device, measure_cost=measure_cost)


def evaluate_representation_model(
    model: MicroModel,
    representation: PrimitiveRepresentation,
    dataset: Any,
    op_name: str,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    train = evaluate_arrays_split(model, representation, op_name, dataset.train, device=device)
    val = evaluate_arrays_split(model, representation, op_name, dataset.val, device=device)
    test = evaluate_arrays_split(model, representation, op_name, dataset.test, device=device,
                                 measure_cost=True)
    extrap = evaluate_arrays_split(model, representation, op_name, dataset.extrapolation,
                                   device=device)
    return {
        "op": op_name,
        "representation": representation.name,
        "param_count": model.param_count(),
        "dataset_fingerprint": dataset.fingerprint,
        "train": train,
        "validation": val,
        "test": test,
        "extrapolation": extrap,
        "generalization_gap": (test["exact_match_accuracy"]
                               - extrap["exact_match_accuracy"]),
        "num_activations": 1,
    }


def train_primitive_model(
    dataset: Any,
    op_name: str,
    representation_name: str,
    model_config: MicroArchitectureConfig,
    spec: M21TrainingSpec,
    *,
    seed: int,
    device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None,
    steps: int | None = None,
    model: MicroModel | None = None,
) -> tuple[MicroModel, dict[str, Any], PrimitiveRepresentation]:
    """Fit representation stats on train split only, train and evaluate one primitive."""
    representation = fit_representation(representation_name, op_name, dataset)
    train_arrays = split_arrays(dataset.train)
    val_arrays = split_arrays(dataset.val)
    model, result = train_on_arrays(
        op_name, representation, train_arrays, val_arrays, model_config, spec,
        seed=seed, device=device, tracker=tracker, steps=steps, model=model)
    evaluation = evaluate_representation_model(model, representation, dataset, op_name,
                                               device=device)
    result["evaluation"] = evaluation
    result["representation_summary"] = representation.summary()
    return model, result, representation
