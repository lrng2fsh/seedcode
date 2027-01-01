"""Candidate construction and training utilities with compute-to-mastery histories."""
from __future__ import annotations

import copy
import hashlib
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType,
)
from seedcode.meshconcept.m5.hybrid_concept import HybridConcept
from seedcode.meshconcept.m5.neural_concept import (
    NeuralConcept, encode_inputs, input_dim,
)
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept


def _target_array(rows: Sequence[Mapping[str, Any]], output_var: str, task_type: str,
                  categorical_values: Sequence[int]) -> np.ndarray:
    if task_type == "classification":
        values = list(categorical_values)
        return np.asarray([values.index(row.get(output_var, values[0]))
                           if row.get(output_var, values[0]) in values else 0
                           for row in rows], dtype=np.int64)
    return np.asarray([float(row.get(output_var, 0.0)) for row in rows],
                      dtype=np.float32)


def train_neural_candidate(
    *, rows: Sequence[Mapping[str, Any]], input_schema: Mapping[str, Any],
    output_schema: Mapping[str, Any], output_var: str,
    hidden_dim: int = 24, n_layers: int = 2, steps: int = 180,
    learning_rate: float = 0.03, seed: int = 42, device: str = "cpu",
    early_stopping_patience: int = 30, max_parameters: int = 100000,
    tracker=None, concept_id: str | None = None,
    sample_weight: np.ndarray | None = None,
    related_concept: NeuralConcept | None = None,
    selection_rows: Sequence[Mapping[str, Any]] | None = None,
    freeze_features: bool = False,
    freeze_prefix_layers: int = 0,
) -> tuple[NeuralConcept, dict[str, Any]]:
    started = time.perf_counter()
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    out_spec = output_schema.get(output_var, {})
    task_type = "classification" if out_spec.get("kind") == "categorical" else "regression"
    categorical_values = list(out_spec.get("values", [0, 1, 2, 3]))
    X_raw = np.asarray([encode_inputs(row, input_schema) for row in rows],
                       dtype=np.float32)
    x_mean = X_raw.mean(axis=0, keepdims=True) if len(X_raw) else np.zeros((1, input_dim(input_schema)), dtype=np.float32)
    x_std = X_raw.std(axis=0, keepdims=True) if len(X_raw) else np.ones((1, input_dim(input_schema)), dtype=np.float32)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    X = (X_raw - x_mean) / x_std
    y_raw = _target_array(rows, output_var, task_type, categorical_values)
    if task_type == "classification":
        target_device = torch.device(device if device == "cpu" or torch.cuda.is_available()
                                     else "cpu")
        model = nn.Sequential(
            *[layer for _ in range(max(1, n_layers))
              for layer in (nn.Linear(input_dim(input_schema) if _ == 0 else hidden_dim,
                                      hidden_dim), nn.Tanh())],
            nn.Linear(hidden_dim, len(categorical_values))).to(target_device)
    else:
        target_device = torch.device(device if device == "cpu" or torch.cuda.is_available()
                                     else "cpu")
        y_mean = y_raw.mean(keepdims=True); y_std = y_raw.std(keepdims=True)
        y_std = np.where(y_std < 1e-6, 1.0, y_std)
        yn = (y_raw - y_mean) / y_std
        model = nn.Sequential(
            *[layer for _ in range(max(1, n_layers))
              for layer in (nn.Linear(input_dim(input_schema) if _ == 0 else hidden_dim,
                                      hidden_dim), nn.Tanh())],
            nn.Linear(hidden_dim, 1)).to(target_device)
    params = int(sum(p.numel() for p in model.parameters()))
    if params > int(max_parameters):
        raise ValueError(f"neural candidate has {params} params > {max_parameters}")
    if tracker is not None:
        tracker.check_model(params)
    transfer = None
    if related_concept is not None:
        _check_transfer_compatibility(related_concept, input_schema, output_schema,
                                      output_var, task_type, categorical_values,
                                      hidden_dim, n_layers, x_mean, x_std,
                                      None if task_type == "classification" else y_mean,
                                      None if task_type == "classification" else y_std)
        source_hash = _state_hash(related_concept.model)
        model.load_state_dict(copy.deepcopy(related_concept.model.state_dict()))
        transfer = {"source_concept_id": related_concept.concept_id,
                    "source_checkpoint_sha256": source_hash,
                    "layers_copied": len(model.state_dict())}
    if freeze_features:
        if related_concept is None:
            raise ValueError("frozen-feature transfer requires a compatible source")
        linear_layers = [layer for layer in model if isinstance(layer, nn.Linear)]
        for layer in linear_layers[:-1]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    if int(freeze_prefix_layers) > 0:
        if related_concept is None:
            raise ValueError("partial-layer transfer requires a compatible source")
        linear_layers = [layer for layer in model if isinstance(layer, nn.Linear)]
        for layer in linear_layers[:int(freeze_prefix_layers)]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)
    # Initialization is complete before the optimizer is constructed.
    initial_hash = _state_hash(model)
    optim = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                             lr=float(learning_rate))
    if task_type == "classification":
        xt = torch.tensor(X, dtype=torch.float32, device=target_device)
        yt = torch.tensor(y_raw, dtype=torch.int64, device=target_device)
        loss_fn = nn.CrossEntropyLoss()
    else:
        xt = torch.tensor(X, dtype=torch.float32, device=target_device)
        yt = torch.tensor(yn.reshape(-1), dtype=torch.float32, device=target_device)
        loss_fn = nn.MSELoss()
    batch = min(32, max(1, len(X)))
    if not len(X):
        raise ValueError("training rows are required")
    eval_rows = list(selection_rows) if selection_rows is not None else list(rows)
    if not eval_rows:
        raise ValueError("selection rows are required")
    eval_x_raw = np.asarray([encode_inputs(row, input_schema) for row in eval_rows],
                            dtype=np.float32)
    eval_x = torch.tensor((eval_x_raw - x_mean) / x_std, dtype=torch.float32,
                          device=target_device)
    eval_y_raw = _target_array(eval_rows, output_var, task_type, categorical_values)
    eval_y = torch.tensor(eval_y_raw if task_type == "classification" else
                          ((eval_y_raw - y_mean) / y_std).reshape(-1),
                          dtype=torch.int64 if task_type == "classification" else torch.float32,
                          device=target_device)
    history: list[dict[str, Any]] = []
    best_loss = float("inf"); best_state = copy.deepcopy(model.state_dict()); best_step = 0
    patience_counter = 0
    train_started = time.perf_counter()
    model.train()
    for step in range(int(steps)):
        idx = torch.randint(0, len(X), (batch,), device=target_device) if len(X) > 1 \
            else torch.zeros(1, dtype=torch.long, device=target_device)
        pred = model(xt[idx]) if task_type == "classification" else \
            model(xt[idx]).reshape(-1)
        loss = loss_fn(pred, yt[idx])
        optim.zero_grad(); loss.backward(); optim.step()
        if step == 0 or (step + 1) % max(1, int(steps) // 12) == 0 or step == int(steps) - 1:
            model.eval()
            with torch.inference_mode():
                all_pred = model(eval_x) if task_type == "classification" else \
                    model(eval_x).reshape(-1)
                full_loss = float(loss_fn(all_pred, eval_y).item())
                if task_type == "classification":
                    acc = float((all_pred.argmax(dim=1) == eval_y).float().mean().item())
                else:
                    acc = float(max(0.0, 1.0 - float(torch.sqrt(torch.mean(
                        (all_pred - eval_y) ** 2)).item())))
            history.append({"step": step + 1, "loss": full_loss, "metric": acc,
                            "wall_seconds": float(time.perf_counter() - train_started)})
            model.train()
            if full_loss < best_loss - 1e-7:
                best_loss = full_loss; best_state = copy.deepcopy(model.state_dict()); best_step = step + 1
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= int(early_stopping_patience):
                    break
    model.load_state_dict(best_state); model.eval()
    if transfer is not None and _state_hash(related_concept.model) != transfer["source_checkpoint_sha256"]:
        raise RuntimeError("source checkpoint changed during target training")
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    train_seconds = time.perf_counter() - started
    if tracker is not None:
        tracker.record_training(steps=int(step + 1), examples=int((step + 1) * batch),
                                flops=float(6 * params * (step + 1) * batch), models=1)
    concept = NeuralConcept(
        input_schema=input_schema, output_schema=output_schema, output_var=output_var,
        task_type=task_type, categorical_values=categorical_values,
        hidden_dim=hidden_dim, n_layers=n_layers, seed=seed,
        input_mean=x_mean.astype(np.float32), input_std=x_std.astype(np.float32),
        output_mean=(None if task_type == "classification" else y_mean.astype(np.float32)),
        output_std=(None if task_type == "classification" else y_std.astype(np.float32)),
        model=model, concept_id=concept_id,
        metadata={"training_steps": step + 1, "params": params,
                  "initializer_sha256": initial_hash,
                  "checkpoint_sha256": _state_hash(model),
                  "transfer": transfer},
        computational_requirements={"parameters": params, "training_seconds": train_seconds},
    )
    info = {
        "task_type": task_type, "parameters": params, "training_steps": step + 1,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters()
                                        if p.requires_grad)),
        "examples_seen": int((step + 1) * batch), "training_seconds": float(train_seconds),
        "estimated_training_flops": float(6 * params * (step + 1) * batch),
        "selection_loss": float(best_loss), "selected_step": best_step,
        "initializer_sha256": initial_hash, "checkpoint_sha256": _state_hash(model),
        "transfer": transfer, "history": history, "device": str(target_device),
    }
    return concept, info


def build_symbolic_candidate(
    *, expression_kind: str, expression_spec: Mapping[str, Any],
    input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
    concept_id: str | None = None,
) -> tuple[SymbolicConcept, dict[str, Any]]:
    started = time.perf_counter()
    concept = SymbolicConcept(
        expression_kind=expression_kind,
        expression_spec=copy.deepcopy(dict(expression_spec)),
        input_schema=input_schema, output_schema=output_schema,
        concept_id=concept_id)
    return concept, {
        "training_seconds": float(time.perf_counter() - started),
        "training_steps": 0, "examples_seen": 0, "parameters": 0,
        "estimated_training_flops": 0.0, "history": [],
    }


def train_hybrid_candidate(
    *, symbolic_core: SymbolicConcept, rows: Sequence[Mapping[str, Any]],
    output_var: str, hidden_dim: int = 16, steps: int = 100, seed: int = 42,
    device: str = "cpu", tracker=None, concept_id: str | None = None,
) -> tuple[HybridConcept, dict[str, Any]]:
    started = time.perf_counter()
    out_spec = symbolic_core.output_schema.get(output_var, {})
    task_type = "classification" if out_spec.get("kind") == "categorical" else "regression"
    categorical_values = list(out_spec.get("values", [0, 1, 2, 3]))
    residual_rows = []
    if task_type == "regression":
        for row in rows:
            try:
                base = float(symbolic_core.predict(row)[output_var])
            except Exception:
                base = 0.0
            target = float(row.get(output_var, 0.0))
            new_row = dict(row)
            new_row[output_var] = target - base
            residual_rows.append(new_row)
    else:
        residual_rows = list(rows)
    residual_model, info = train_neural_candidate(
        rows=residual_rows, input_schema=symbolic_core.input_schema,
        output_schema=symbolic_core.output_schema, output_var=output_var,
        hidden_dim=hidden_dim, n_layers=1, steps=steps, seed=seed, device=device,
        tracker=tracker, concept_id=None)
    concept = HybridConcept(symbolic_core=symbolic_core, residual_model=residual_model,
                            concept_id=concept_id)
    return concept, {**info, "training_seconds": float(time.perf_counter() - started)}


def related_weight_initialization(target: NeuralConcept, related: NeuralConcept
                                  ) -> NeuralConcept:
    """Compatibility-checked copy; callers must invoke this before optimization."""
    if target.metadata.get("training_steps"):
        raise ValueError("cannot initialize an already trained candidate")
    _check_transfer_compatibility(related, target.input_schema, target.output_schema,
                                  target.output_var, target.task_type,
                                  target.categorical_values, target.hidden_dim,
                                  target.n_layers, target.input_mean, target.input_std,
                                  target.output_mean, target.output_std)
    new_model = copy.deepcopy(target.model)
    source_state = related.model.state_dict()
    target_state = new_model.state_dict()
    copied = 0
    for key, value in target_state.items():
        if key in source_state and source_state[key].shape == value.shape:
            target_state[key] = source_state[key].clone(); copied += 1
    new_model.load_state_dict(target_state)
    new_model.eval()
    concept = NeuralConcept(
        input_schema=target.input_schema, output_schema=target.output_schema,
        output_var=target.output_var, task_type=target.task_type,
        categorical_values=target.categorical_values, hidden_dim=target.hidden_dim,
        n_layers=target.n_layers, seed=target.seed, input_mean=target.input_mean,
        input_std=target.input_std, output_mean=target.output_mean,
        output_std=target.output_std, model=new_model,
        metadata={**target.metadata, "related_init_from": related.concept_id,
                  "related_layers_copied": copied})
    return concept


def _state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _check_transfer_compatibility(source: NeuralConcept, input_schema, output_schema,
                                  output_var, task_type, categorical_values, hidden_dim,
                                  n_layers, x_mean, x_std, y_mean, y_std) -> None:
    if list(source.input_schema.items()) != list(input_schema.items()):
        raise ValueError("transfer input feature order or semantics differ")
    if source.output_schema != output_schema or source.output_var != output_var:
        raise ValueError("transfer output representation differs")
    if source.task_type != task_type or source.categorical_values != list(categorical_values):
        raise ValueError("transfer task or class encoding differs")
    if source.hidden_dim != hidden_dim or source.n_layers != n_layers:
        raise ValueError("transfer architecture differs")
    for old, new in ((source.input_mean, x_mean), (source.input_std, x_std),
                     (source.output_mean, y_mean), (source.output_std, y_std)):
        if (old is None) != (new is None) or (old is not None and
                not np.array_equal(np.asarray(old).reshape(-1), np.asarray(new).reshape(-1))):
            raise ValueError("transfer normalization differs")
