"""Stable parameter IDs and AdamW optimizer-state migration for graph growth (M3).

At an interval boundary the optimizer is rebuilt for the new model.  For every
unchanged stable parameter ID with matching shape and dtype, AdamW moments
(``exp_avg``, ``exp_avg_sq``, ``step`` and optional AMSGrad state) are copied to
the rebuilt optimizer.  New parameters and parameters whose shape/dtype changed
start with fresh (empty) optimizer state, exactly as a newly constructed AdamW
optimizer does.  ``reset=True`` is the explicit matched-control mode: no state
is copied for any parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class OptimizerMigrationReport:
    mode: str
    migrated_parameter_ids: tuple[str, ...] = ()
    fresh_parameter_ids: tuple[str, ...] = ()
    mismatched_parameter_ids: tuple[str, ...] = ()
    dropped_parameter_ids: tuple[str, ...] = ()

    def __post_init__(self):
        for field in ("migrated_parameter_ids", "fresh_parameter_ids",
                      "mismatched_parameter_ids", "dropped_parameter_ids"):
            object.__setattr__(self, field, tuple(sorted(getattr(self, field))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "migrated_parameter_ids": list(self.migrated_parameter_ids),
            "fresh_parameter_ids": list(self.fresh_parameter_ids),
            "mismatched_parameter_ids": list(self.mismatched_parameter_ids),
            "dropped_parameter_ids": list(self.dropped_parameter_ids),
        }


def parameter_ids(model) -> tuple[str, ...]:
    """Stable parameter IDs (sorted named_parameters keys, tied duplicates omitted)."""
    return tuple(sorted(name for name, _ in model.named_parameters()))


def _model_param_map(model) -> dict[int, str]:
    names: dict[int, str] = {}
    for name, param in model.named_parameters():
        if id(param) in names:
            raise ValueError("Model exposes duplicate parameter objects under multiple IDs")
        names[id(param)] = name
    return names


def optimizer_parameter_ids(model, optimizer) -> tuple[str, ...]:
    """Parameter IDs in optimizer iteration order (must all belong to model)."""
    names_by_object = _model_param_map(model)
    ids: list[str] = []
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = names_by_object.get(id(param))
            if name is None:
                raise ValueError("Optimizer parameter does not belong to the supplied model")
            ids.append(name)
    if len(ids) != len(set(ids)):
        raise ValueError("Optimizer contains duplicate parameter IDs")
    return tuple(ids)


def _copy_state_value(value: Any, new_param: torch.Tensor) -> Any:
    if torch.is_tensor(value):
        cloned = value.detach().clone()
        # Accumulator tensors follow the new parameter device; scalar step state
        # keeps its layout (PyTorch keeps non-capturable AdamW step scalars on CPU).
        if cloned.dim() > 0 and cloned.device != new_param.device:
            cloned = cloned.to(new_param.device)
        return cloned
    if isinstance(value, dict):
        return {key: _copy_state_value(item, new_param) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_state_value(item, new_param) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_state_value(item, new_param) for item in value)
    return value


def migrate_optimizer_state(old_optimizer, new_optimizer, old_model, new_model, *,
                            reset: bool = False) -> OptimizerMigrationReport:
    """Copy matching AdamW state into a rebuilt optimizer.

    Parameters are matched only by stable parameter ID (name) and only migrated
    when shape and dtype also match.  No state is copied when ``reset=True``.
    """
    old_ids = optimizer_parameter_ids(old_model, old_optimizer)
    new_ids = optimizer_parameter_ids(new_model, new_optimizer)
    old_params = {name: param for name, param in old_model.named_parameters()}
    new_params = {name: param for name, param in new_model.named_parameters()}
    dropped = sorted(set(old_ids) - set(new_ids))

    if reset:
        new_optimizer.state.clear()
        return OptimizerMigrationReport(
            mode="reset",
            fresh_parameter_ids=tuple(new_ids),
            dropped_parameter_ids=tuple(dropped),
        )

    migrated: list[str] = []
    fresh: list[str] = []
    mismatched: list[str] = []
    for name in new_ids:
        new_param = new_params[name]
        old_param = old_params.get(name)
        old_state = old_optimizer.state.get(old_param) if old_param is not None else None
        if old_param is None or not old_state:
            fresh.append(name)
            continue
        if old_param.shape != new_param.shape or old_param.dtype != new_param.dtype:
            mismatched.append(name)
            continue
        new_optimizer.state[new_param] = {
            key: _copy_state_value(value, new_param)
            for key, value in old_state.items()
        }
        migrated.append(name)
    return OptimizerMigrationReport(
        mode="migrate",
        migrated_parameter_ids=tuple(migrated),
        fresh_parameter_ids=tuple(fresh),
        mismatched_parameter_ids=tuple(mismatched),
        dropped_parameter_ids=tuple(dropped),
    )


def create_adamw_optimizer(model, **kwargs) -> torch.optim.AdamW:
    """Build AdamW with parameters in stable sorted-ID order."""
    named = sorted(model.named_parameters(), key=lambda pair: pair[0])
    if not named:
        raise ValueError("Model has no trainable parameters")
    return torch.optim.AdamW([param for _, param in named], **kwargs)


def _adamw_hyperparameters(optimizer) -> dict[str, Any]:
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("Optimizer rebuild expects an AdamW optimizer")
    if len(optimizer.param_groups) != 1:
        raise ValueError("Optimizer rebuild expects a single parameter group")
    group = optimizer.param_groups[0]
    allowed = {"lr", "betas", "eps", "weight_decay", "amsgrad", "maximize",
               "foreach", "capturable", "differentiable", "fused"}
    hyper = {key: value for key, value in group.items() if key in allowed}
    return hyper


def rebuild_adamw_optimizer(old_model, old_optimizer, new_model, *,
                            reset: bool = False, **overrides) -> tuple[torch.optim.AdamW, OptimizerMigrationReport]:
    """Rebuild AdamW for ``new_model`` from ``old_optimizer``'s hyperparameters.

    Returns ``(new_optimizer, report)``.  ``reset=True`` rebuilds without
    migrating any moments (matched control).
    """
    hyper = _adamw_hyperparameters(old_optimizer)
    hyper.update(overrides)
    new_optimizer = create_adamw_optimizer(new_model, **hyper)
    report = migrate_optimizer_state(
        old_optimizer, new_optimizer, old_model, new_model, reset=reset)
    return new_optimizer, report


def optimizer_state_by_parameter_id(model, optimizer) -> dict[str, dict[str, Any]]:
    """CPU-cloned optimizer state keyed by stable parameter ID (for inspection/tests)."""
    ids = optimizer_parameter_ids(model, optimizer)
    params = [
        param for group in optimizer.param_groups for param in group["params"]
    ]
    result: dict[str, dict[str, Any]] = {}
    for name, param in zip(ids, params):
        state = optimizer.state.get(param)
        if not state:
            continue
        entry: dict[str, Any] = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                entry[key] = value.detach().cpu().clone()
            else:
                entry[key] = value
        result[name] = entry
    return result
