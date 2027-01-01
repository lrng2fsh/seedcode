"""M2.1 numerical representations C0-C4 (plus C0s diagnostic control).

All representations provide explicit encoding/decoding in both directions so
that decoding costs can be charged and composed inference never sees encoder
artifacts of a different representation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.datasets.arithmetic import op_spec
from seedcode.meshconcept.m21.common import round_half_away_np

REPRESENTATION_NAMES = ("C0", "C0s", "C1", "C2", "C3", "C4")
REPRESENTATION_DESCRIPTIONS = {
    "C0": "Original 8-dimensional raw vector input/output, MSE on all 8 slots (Phase 1 control).",
    "C0s": "Diagnostic control: original 8-dimensional raw input, scalar raw output (MSE on slot 0 only).",
    "C1": "Normalized scalar: 8-vector interface with fixed train-only input/target standardization; decoded between models.",
    "C2": "Compact: raw arity-dimensional operand input (2 or 1), one scalar output.",
    "C3": "Digit-based classification: sign/hundreds/tens/units one-hot inputs (33 per operand), 4 digit CE heads (values up to +/-999).",
    "C4": "Discrete integer classification: compact raw inputs, classification over [-100, 100] (201 classes). Fractional/out-of-range targets are rounded/bounded and reported separately.",
}


@dataclass(frozen=True)
class PrimitiveRepresentation:
    name: str
    op_name: str
    arity: int
    input_dim: int
    output_dim: int
    loss_kind: str
    stats: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- encoding
    def _normalize_inputs(self, operands: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        normalized: list[torch.Tensor] = []
        for index, operand in enumerate(operands):
            mean = float(self.stats["input_mean"][index])
            std = float(self.stats["input_std"][index])
            normalized.append((operand - mean) / std)
        return normalized

    def encode_operands(self, operands: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(operands) != self.arity:
            raise ValueError(f"{self.name} for {self.op_name} requires {self.arity} operands")
        tensors = [operand if isinstance(operand, torch.Tensor)
                   else torch.as_tensor(operand) for operand in operands]
        for tensor in tensors:
            if tensor.dim() != 1:
                raise ValueError("operands must be rank-1 tensors")
        device = tensors[0].device
        float_operands = [tensor.to(dtype=torch.float32) for tensor in tensors]
        n = int(float_operands[0].shape[0])
        if self.name in ("C0", "C0s"):
            vector = torch.zeros((n, 8), dtype=torch.float32, device=device)
            for index, tensor in enumerate(float_operands):
                vector[:, index] = tensor
            return vector
        if self.name == "C1":
            vector = torch.zeros((n, 8), dtype=torch.float32, device=device)
            for index, tensor in enumerate(self._normalize_inputs(float_operands)):
                vector[:, index] = tensor.to(dtype=torch.float32)
            return vector
        if self.name in ("C2", "C4"):
            return torch.stack(float_operands, dim=1).to(dtype=torch.float32)
        if self.name == "C3":
            encoded = [self._encode_digits(tensor) for tensor in float_operands]
            return torch.cat(encoded, dim=1).to(dtype=torch.float32)
        raise ValueError(f"unknown representation: {self.name}")

    @staticmethod
    def _encode_digits(values: torch.Tensor) -> torch.Tensor:
        rounded = torch.sign(values) * torch.floor(torch.abs(values) + 0.5)
        rounded = torch.clamp(rounded, -999.0, 999.0).to(torch.long)
        sign = (rounded > 0).to(torch.long) - (rounded < 0).to(torch.long)
        sign_index = sign + 1
        absolute = torch.abs(rounded)
        hundreds = (absolute // 100) % 10
        tens = (absolute // 10) % 10
        units = absolute % 10
        parts = [
            F.one_hot(sign_index, num_classes=3),
            F.one_hot(hundreds, num_classes=10),
            F.one_hot(tens, num_classes=10),
            F.one_hot(units, num_classes=10),
        ]
        return torch.cat(parts, dim=1)

    def encode_dataset_inputs(self, split: Any) -> torch.Tensor:
        a = torch.from_numpy(np.asarray(split.a, dtype=np.float32))
        if self.arity == 1:
            return self.encode_operands([a])
        b = torch.from_numpy(np.asarray(split.b, dtype=np.float32))
        return self.encode_operands([a, b])

    def encode_targets(self, targets: np.ndarray) -> dict[str, Any]:
        target = np.asarray(targets, dtype=np.float64).reshape(-1)
        n = target.shape[0]
        if self.loss_kind == "mse":
            if self.name in ("C0", "C1"):
                vector = np.zeros((n, 8), dtype=np.float32)
                if self.name == "C1":
                    vector[:, 0] = ((target - float(self.stats["target_mean"]))
                                    / float(self.stats["target_std"])).astype(np.float32)
                else:
                    vector[:, 0] = target.astype(np.float32)
            else:
                vector = target.astype(np.float32).reshape(n, 1)
            return {"kind": "mse", "regression": torch.from_numpy(vector),
                    "valid": np.ones(n, dtype=bool)}
        rounded = round_half_away_np(target)
        if self.loss_kind == "digit_ce":
            valid = np.abs(rounded) <= 999
            ints = np.where(valid, rounded, 0.0).astype(np.int64)
            labels = np.zeros((n, 4), dtype=np.int64)
            labels[:, 0] = np.sign(ints) + 1
            absolute = np.abs(ints)
            labels[:, 1] = (absolute // 100) % 10
            labels[:, 2] = (absolute // 10) % 10
            labels[:, 3] = absolute % 10
            return {"kind": "digit_ce", "labels": torch.from_numpy(labels), "valid": valid}
        if self.loss_kind == "int_ce":
            valid = (rounded >= -100) & (rounded <= 100)
            labels = np.where(valid, rounded + 100.0, 0.0).astype(np.int64)
            return {"kind": "int_ce", "labels": torch.from_numpy(labels), "valid": valid}
        raise ValueError(f"unknown loss kind: {self.loss_kind}")

    # ------------------------------------------------------------- decoding
    def decode_tensor(self, output: torch.Tensor) -> torch.Tensor:
        if output.dim() != 2 or output.shape[1] != self.output_dim:
            raise ValueError(
                f"expected output shape [N, {self.output_dim}], got {tuple(output.shape)}")
        if self.loss_kind == "mse":
            value = output[:, 0]
            if self.name == "C1":
                value = value * float(self.stats["target_std"]) + float(self.stats["target_mean"])
            return value
        if self.loss_kind == "digit_ce":
            sign_index = torch.argmax(output[:, 0:3], dim=1)
            sign = (sign_index - 1).to(torch.float64)
            hundreds = torch.argmax(output[:, 3:13], dim=1).to(torch.float64)
            tens = torch.argmax(output[:, 13:23], dim=1).to(torch.float64)
            units = torch.argmax(output[:, 23:33], dim=1).to(torch.float64)
            return (sign * (100.0 * hundreds + 10.0 * tens + units)).to(torch.float32)
        if self.loss_kind == "int_ce":
            index = torch.argmax(output, dim=1).to(torch.float64)
            return (index - 100.0).to(torch.float32)
        raise ValueError(f"unknown loss kind: {self.loss_kind}")

    def decode_numpy(self, output: torch.Tensor) -> np.ndarray:
        return self.decode_tensor(output).detach().cpu().numpy().astype(np.float64)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op_name,
            "arity": self.arity,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "loss_kind": self.loss_kind,
            "stats": dict(self.stats),
            "description": REPRESENTATION_DESCRIPTIONS[self.name],
        }


def fit_representation(name: str, op_name: str, dataset: Any) -> PrimitiveRepresentation:
    """Fit fixed train-only statistics and return the representation for one primitive."""
    if name not in REPRESENTATION_NAMES:
        raise ValueError(f"unknown representation: {name}")
    arity = op_spec(op_name).arity
    train = dataset.train
    stats: dict[str, Any] = {}
    if name == "C0" or name == "C0s":
        input_dim, output_dim, loss_kind = 8, (8 if name == "C0" else 1), "mse"
    elif name == "C1":
        input_dim, output_dim, loss_kind = 8, 8, "mse"
        a = np.asarray(train.a, dtype=np.float64)
        means = [float(np.mean(a))]
        stds = [float(np.std(a)) if np.std(a) > 1e-8 else 1.0]
        if arity == 2:
            b = np.asarray(train.b, dtype=np.float64)
            means.append(float(np.mean(b)))
            stds.append(float(np.std(b)) if np.std(b) > 1e-8 else 1.0)
        target = np.asarray(train.target, dtype=np.float64)
        stats = {
            "input_mean": means, "input_std": stds,
            "target_mean": float(np.mean(target)),
            "target_std": float(np.std(target)) if np.std(target) > 1e-8 else 1.0,
            "fit_on": "training_split_only",
        }
    elif name == "C2":
        input_dim, output_dim, loss_kind = arity, 1, "mse"
    elif name == "C3":
        input_dim, output_dim, loss_kind = 33 * arity, 33, "digit_ce"
        stats = {"vocabulary": "sign x 000..999 (4 digit groups)",
                 "fractional_handling": "targets rounded half away from zero before digit encoding"}
    elif name == "C4":
        input_dim, output_dim, loss_kind = arity, 201, "int_ce"
        stats = {"vocabulary": "integers [-100, 100]", "classes": 201,
                 "fractional_handling": "targets rounded half away from zero before classification"}
    else:  # pragma: no cover
        raise ValueError(name)
    return PrimitiveRepresentation(name=name, op_name=op_name, arity=arity,
                                   input_dim=input_dim, output_dim=output_dim,
                                   loss_kind=loss_kind, stats=stats)


def representation_param_counts(name: str) -> dict[str, Any]:
    """Return per-op input/output dims under a representation name."""
    result: dict[str, Any] = {}
    for op_name in ("add", "sub", "mul", "div", "min", "max", "gt", "lt", "abs", "neg"):
        arity = op_spec(op_name).arity
        if name in ("C0", "C1"):
            dims = (8, 8)
        elif name == "C0s":
            dims = (8, 1)
        elif name == "C2":
            dims = (arity, 1)
        elif name == "C3":
            dims = (33 * arity, 33)
        elif name == "C4":
            dims = (arity, 201)
        else:
            raise ValueError(name)
        result[op_name] = {"input_dim": dims[0], "output_dim": dims[1], "arity": arity}
    return result
