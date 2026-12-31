"""Synthetic numerical datasets for the ten Phase 1 primitive capabilities."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch

from seedcode.meshconcept.contracts import CapabilitySpec, VECTOR8_DIM, VECTOR8_SCHEMA_ID

UNARY_OPS = ("abs", "neg")
PRIMITIVE_OPS = ("add", "sub", "mul", "div", "min", "max", "gt", "lt", "abs", "neg")

# Primitive division requires integer denominators with |b| >= 1.  Generated
# expressions use a stricter fractional guard (see expressions.py).
MIN_PRIMITIVE_DENOMINATOR = 1.0


@dataclass(frozen=True)
class OpSpec:
    name: str
    symbol: str
    arity: int
    description: str
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    used_operands: tuple[str, ...]


def _gt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a > b).astype(np.float64)


def _lt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a < b).astype(np.float64)


OP_SPECS: dict[str, OpSpec] = {
    "add": OpSpec("add", "+", 2, "a + b", lambda a, b: a + b, ("a", "b")),
    "sub": OpSpec("sub", "-", 2, "a - b", lambda a, b: a - b, ("a", "b")),
    "mul": OpSpec("mul", "*", 2, "a * b", lambda a, b: a * b, ("a", "b")),
    "div": OpSpec("div", "/", 2, "a / b for |b| >= 1", lambda a, b: a / b, ("a", "b")),
    "min": OpSpec("min", "min", 2, "min(a, b)", lambda a, b: np.minimum(a, b), ("a", "b")),
    "max": OpSpec("max", "max", 2, "max(a, b)", lambda a, b: np.maximum(a, b), ("a", "b")),
    "gt": OpSpec("gt", ">", 2, "1 if a > b else 0", _gt, ("a", "b")),
    "lt": OpSpec("lt", "<", 2, "1 if a < b else 0", _lt, ("a", "b")),
    "abs": OpSpec("abs", "abs", 1, "|a|", lambda a, b: np.abs(a), ("a",)),
    "neg": OpSpec("neg", "neg", 1, "-a", lambda a, b: -a, ("a",)),
}


def op_spec(name: str) -> OpSpec:
    if name not in OP_SPECS:
        raise KeyError(f"unknown primitive operation: {name!r}")
    return OP_SPECS[name]


def primitive_target(name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    spec = op_spec(name)
    return np.asarray(spec.fn(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)),
                      dtype=np.float64)


def primitive_capability(name: str) -> CapabilitySpec:
    spec = op_spec(name)
    return CapabilitySpec(
        name=spec.name,
        arity=spec.arity,
        description=f"Manually assigned numerical capability: {spec.description}",
        input_contract_id=VECTOR8_SCHEMA_ID,
        output_contract_id=VECTOR8_SCHEMA_ID,
        capability_source="manual",
    )


def _split_fingerprint(x: torch.Tensor, y: torch.Tensor, target: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    digest.update(y.detach().cpu().contiguous().numpy().tobytes())
    digest.update(np.ascontiguousarray(target, dtype=np.float64).tobytes())
    return digest.hexdigest()


@dataclass
class PrimitiveSplit:
    x: torch.Tensor
    y: torch.Tensor
    a: np.ndarray
    b: np.ndarray
    target: np.ndarray
    fingerprint: str

    def __len__(self) -> int:
        return int(self.x.shape[0])


@dataclass
class PrimitiveDataset:
    op_name: str
    train: PrimitiveSplit
    val: PrimitiveSplit
    test: PrimitiveSplit
    extrapolation: PrimitiveSplit
    fingerprint: str


def _make_split(op_name: str, a: np.ndarray, b: np.ndarray) -> PrimitiveSplit:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    target = primitive_target(op_name, a.astype(np.float64), b.astype(np.float64))
    x = np.zeros((len(a), VECTOR8_DIM), dtype=np.float32)
    x[:, 0] = a.astype(np.float32)
    if op_spec(op_name).arity == 2:
        # Unary models use the arity-1 input contract (slot 1 is always zero).
        x[:, 1] = b.astype(np.float32)
    y = np.zeros((len(a), VECTOR8_DIM), dtype=np.float32)
    y[:, 0] = target.astype(np.float32)
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    return PrimitiveSplit(x=x_t, y=y_t, a=a, b=b, target=target,
                          fingerprint=_split_fingerprint(x_t, y_t, target))


def _full_valid_pairs(op_name: str, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.arange(low, high + 1, dtype=np.int64)
    aa, bb = np.meshgrid(values, values, indexing="ij")
    a = aa.reshape(-1)
    b = bb.reshape(-1)
    if op_name == "div":
        valid = np.abs(b) >= MIN_PRIMITIVE_DENOMINATOR
        a, b = a[valid], b[valid]
    return a, b


def make_primitive_dataset(
    op_name: str,
    *,
    dataset_seed: int = 20261231,
    train_min: int = -10,
    train_max: int = 10,
    train_fraction: float = 0.6,
    val_fraction: float = 0.15,
    extrapolation_count: int = 500,
    extrapolation_min: int = -20,
    extrapolation_max: int = 20,
) -> PrimitiveDataset:
    """Deterministically build train/validation/test/extrapolation splits for one op.

    Partitioning happens over the complete valid in-domain pair grid, so no
    in-domain test pair can appear in training.  Extrapolation pairs have at
    least one *used* operand outside the training range.
    """
    spec = op_spec(op_name)
    op_index = PRIMITIVE_OPS.index(op_name)
    rng = np.random.default_rng([int(dataset_seed), op_index])
    if spec.arity == 1:
        # Partition by the used operand value so no operand value leaks across splits.
        used_values = np.arange(train_min, train_max + 1, dtype=np.int64)
        rng.shuffle(used_values)
        n_values = len(used_values)
        n_train_values = max(1, int(round(n_values * train_fraction)))
        n_val_values = max(1, int(round(n_values * val_fraction)))
        other_values = np.arange(train_min, train_max + 1, dtype=np.int64)
        groups = (
            used_values[:n_train_values],
            used_values[n_train_values:n_train_values + n_val_values],
            used_values[n_train_values + n_val_values:],
        )
        splits = []
        for group in groups:
            split_a = np.repeat(group, len(other_values))
            split_b = np.tile(other_values, len(group))
            splits.append((split_a, split_b))
        (train_a, train_b), (val_a, val_b), (test_a, test_b) = splits
    else:
        a, b = _full_valid_pairs(op_name, train_min, train_max)
        order = rng.permutation(len(a))
        a, b = a[order], b[order]
        n_total = len(a)
        n_train = int(n_total * train_fraction)
        n_val = int(n_total * val_fraction)
        train_a, train_b = a[:n_train], b[:n_train]
        val_a, val_b = a[n_train:n_train + n_val], b[n_train:n_train + n_val]
        test_a, test_b = a[n_train + n_val:], b[n_train + n_val:]
    train = _make_split(op_name, train_a, train_b)
    val = _make_split(op_name, val_a, val_b)
    test = _make_split(op_name, test_a, test_b)

    # Extrapolation pool: all pairs in the wider range with a used operand outside train range.
    wide_a, wide_b = _full_valid_pairs(op_name, extrapolation_min, extrapolation_max)
    outside = np.zeros(len(wide_a), dtype=bool)
    if "a" in spec.used_operands:
        outside |= (wide_a < train_min) | (wide_a > train_max)
    if "b" in spec.used_operands:
        outside |= (wide_b < train_min) | (wide_b > train_max)
    pool_a, pool_b = wide_a[outside], wide_b[outside]
    extrap_rng = np.random.default_rng([int(dataset_seed), op_index, 777])
    n_extrap = min(int(extrapolation_count), len(pool_a))
    chosen = extrap_rng.choice(len(pool_a), size=n_extrap, replace=False)
    extrapolation = _make_split(op_name, pool_a[chosen], pool_b[chosen])

    digest = hashlib.sha256()
    digest.update(op_name.encode("utf-8"))
    for label, split in (("train", train), ("val", val), ("test", test),
                         ("extrapolation", extrapolation)):
        digest.update(f"|{label}:{split.fingerprint}".encode("utf-8"))
    return PrimitiveDataset(
        op_name=op_name, train=train, val=val, test=test,
        extrapolation=extrapolation, fingerprint=digest.hexdigest(),
    )


def make_extrapolation_split(op_name: str, **kwargs: Any) -> PrimitiveSplit:
    return make_primitive_dataset(op_name, **kwargs).extrapolation


def build_primitive_datasets(dataset_seed: int = 20261231, **kwargs: Any
                             ) -> dict[str, PrimitiveDataset]:
    return {op: make_primitive_dataset(op, dataset_seed=dataset_seed, **kwargs)
            for op in PRIMITIVE_OPS}


def primitive_dataset_fingerprints(datasets: Mapping[str, PrimitiveDataset]) -> dict[str, str]:
    return {op: datasets[op].fingerprint for op in PRIMITIVE_OPS}
