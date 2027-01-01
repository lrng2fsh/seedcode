"""Shared utilities for MeshConcept M2.1 (budgets, checkpoints, stage resume)."""
from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MeshTrainingConfig, MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, build_primitive_datasets,
)
from seedcode.meshconcept.datasets.expressions import generate_standard_suites
from seedcode.meshconcept.persistence import (
    atomic_write_json, canonical_json, sha256_bytes, sha256_file, state_dict_sha256,
)

M21_SEEDS = (42, 43, 44, 45, 46)
DEV_DATASET_SEED = 20261231
DEV_SUITE_SEED = 20261232
CONFIRMATION_DATASET_SEEDS = (20270101, 20270111)
M21_SCHEMA_VERSION = "meshconcept-m21-v1"

DEFAULT_MODEL_CONFIG = MicroArchitectureConfig()
DEFAULT_TRAINING_CONFIG = MeshTrainingConfig()


class BudgetExceededError(RuntimeError):
    """Raised when a configured M2.1 resource limit would be exceeded."""


@dataclass
class ResourceBudget:
    max_hours: float = 8.0
    max_parameters_per_model: int = 20_000
    max_gpu_memory_mb: float | None = None
    max_stage_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_hours <= 0:
            raise ValueError("max_hours must be positive")
        if self.max_parameters_per_model < 1:
            raise ValueError("max_parameters_per_model must be positive")
        if self.max_gpu_memory_mb is not None and self.max_gpu_memory_mb <= 0:
            raise ValueError("max_gpu_memory_mb must be positive or None")

    @property
    def max_seconds_total(self) -> float:
        return float(self.max_hours) * 3600.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cuda_peak_mb(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    return (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0),
            torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0))


class ResourceTracker:
    """Tracks wall-clock/GPU/CPU usage and enforces the aggregate M2.1 budget."""

    def __init__(self, budget: ResourceBudget, device: torch.device,
                 state_path: str | Path | None = None):
        self.budget = budget
        self.device = torch.device(device)
        self.state_path = Path(state_path) if state_path else None
        self.start_time = time.perf_counter()
        self.stages: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        if self.state_path and self.state_path.exists():
            try:
                previous = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.stages = list(previous.get("stages", []))
            except Exception:
                self.stages = []
        self._process = None
        try:
            import psutil
            self._process = psutil.Process()
        except Exception:
            self._process = None

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.start_time

    def check(self) -> None:
        if self.elapsed_seconds() > self.budget.max_seconds_total:
            raise BudgetExceededError(
                f"M2.1 aggregate budget exceeded: {self.elapsed_seconds():.1f}s > "
                f"{self.budget.max_seconds_total:.1f}s ({self.budget.max_hours}h)")
        if (self._current is not None and self.budget.max_stage_seconds is not None
                and time.perf_counter() - self._current["_start"] > self.budget.max_stage_seconds):
            raise BudgetExceededError(
                f"stage budget exceeded for {self._current['name']}: "
                f"limit {self.budget.max_stage_seconds}s")
        if self.device.type == "cuda" and torch.cuda.is_available() and \
                self.budget.max_gpu_memory_mb is not None:
            allocated = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
            if allocated > self.budget.max_gpu_memory_mb:
                raise BudgetExceededError(
                    f"GPU memory {allocated:.1f} MB exceeds configured limit "
                    f"{self.budget.max_gpu_memory_mb} MB")

    def check_model(self, param_count: int) -> None:
        if int(param_count) > self.budget.max_parameters_per_model:
            raise BudgetExceededError(
                f"model has {param_count} parameters, above configured maximum "
                f"{self.budget.max_parameters_per_model}")
        self.check()

    def _rss_mb(self) -> float | None:
        if self._process is None:
            return None
        try:
            return self._process.memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            return None

    @contextmanager
    def stage(self, name: str) -> Iterator[dict[str, Any]]:
        self.check()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        entry: dict[str, Any] = {
            "name": name,
            "wall_seconds": 0.0,
            "peak_gpu_memory_allocated_mb": None,
            "peak_gpu_memory_reserved_mb": None,
            "peak_cpu_rss_mb": None,
            "training_runs": 0,
            "training_steps": 0,
            "training_examples": 0,
            "estimated_training_flops": 0.0,
            "evaluation_calls": 0,
            "models_trained": 0,
        }
        entry["_start"] = time.perf_counter()
        self._current = entry
        try:
            yield entry
        finally:
            elapsed = time.perf_counter() - entry.pop("_start")
            entry["wall_seconds"] = float(elapsed)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
                allocated, reserved = _cuda_peak_mb(self.device)
                entry["peak_gpu_memory_allocated_mb"] = allocated
                entry["peak_gpu_memory_reserved_mb"] = reserved
            entry["peak_cpu_rss_mb"] = self._rss_mb()
            self.stages.append(entry)
            self._current = None
            self._persist()

    def record_training(self, *, steps: int, examples: int, flops: float,
                        models: int = 1) -> None:
        if self._current is not None:
            self._current["training_runs"] += 1
            self._current["training_steps"] += int(steps)
            self._current["training_examples"] += int(examples)
            self._current["estimated_training_flops"] += float(flops)
            self._current["models_trained"] += int(models)

    def record_evaluation(self, calls: int = 1) -> None:
        if self._current is not None:
            self._current["evaluation_calls"] += int(calls)
        self.check()

    def _persist(self) -> None:
        if self.state_path is not None:
            atomic_write_json(self.state_path, self.summary())

    def summary(self) -> dict[str, Any]:
        total_wall = float(sum(stage["wall_seconds"] for stage in self.stages))
        total_steps = int(sum(stage["training_steps"] for stage in self.stages))
        total_examples = int(sum(stage["training_examples"] for stage in self.stages))
        total_flops = float(sum(stage["estimated_training_flops"] for stage in self.stages))
        gpu_peak = [stage["peak_gpu_memory_allocated_mb"] for stage in self.stages
                    if stage.get("peak_gpu_memory_allocated_mb") is not None]
        return {
            "schema_version": "meshconcept-m21-resource-usage-v1",
            "budget": self.budget.to_dict(),
            "elapsed_seconds_including_overhead": float(self.elapsed_seconds()),
            "stages": [dict(stage) for stage in self.stages],
            "totals": {
                "wall_seconds": total_wall,
                "gpu_hours": total_wall / 3600.0 if self.device.type == "cuda" else 0.0,
                "training_steps": total_steps,
                "training_examples": total_examples,
                "estimated_training_flops": total_flops,
                "evaluation_calls": int(sum(s["evaluation_calls"] for s in self.stages)),
                "peak_gpu_memory_allocated_mb": max(gpu_peak) if gpu_peak else None,
                "device": str(self.device),
            },
            "cuda_peak_memory_available": bool(
                self.device.type == "cuda" and torch.cuda.is_available()),
        }


# ---------------------------------------------------------------------------
# JSON / stage cache helpers
# ---------------------------------------------------------------------------

def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    atomic_write_json(path, value)


def fingerprint_mapping(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def stage_key(payload: Any) -> str:
    return fingerprint_mapping(payload)


class StageCache:
    """Resumable stage cache keyed by a caller-supplied configuration fingerprint."""

    def __init__(self, output_dir: str | Path, *, force: bool = False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output_dir / "stage_state.json"
        self.force = bool(force)
        self.state: dict[str, Any] = {}
        if self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                self.state = {}

    def is_complete(self, stage: str, artifact: str, key: str) -> bool:
        if self.force:
            return False
        entry = self.state.get(stage)
        return bool(entry and entry.get("key") == key and entry.get("artifact") == artifact
                    and (self.output_dir / artifact).exists())

    def mark(self, stage: str, artifact: str, key: str, extra: Mapping[str, Any] | None = None) -> None:
        self.state[stage] = {"key": key, "artifact": artifact, "extra": dict(extra or {})}
        write_json(self.state_path, self.state)


# ---------------------------------------------------------------------------
# M2.1 checkpoints
# ---------------------------------------------------------------------------

M21_CHECKPOINT_SCHEMA = "meshconcept-m21-checkpoint-v1"


def save_m21_checkpoint(directory: str | Path, state_dict: Mapping[str, torch.Tensor],
                        metadata: Mapping[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    directory = Path(directory)
    if (directory / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"M2.1 checkpoint exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous().clone()
             for name, tensor in sorted(state_dict.items())}
    tensor_sha = state_dict_sha256(state)
    weights_path = directory / "state.pt"
    torch.save(state, weights_path)
    manifest = {
        "schema_version": M21_CHECKPOINT_SCHEMA,
        "metadata": json.loads(canonical_json(dict(metadata))),
        "tensor_sha256": tensor_sha,
        "weights_file": "state.pt",
        "weights_sha256": sha256_file(weights_path),
    }
    manifest["manifest_sha256"] = sha256_bytes(canonical_json(manifest).encode("utf-8"))
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_m21_checkpoint(directory: str | Path, *, map_location: str = "cpu"
                        ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema_version") != M21_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported M2.1 checkpoint schema")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if sha256_bytes(canonical_json(payload).encode("utf-8")) != manifest["manifest_sha256"]:
        raise ValueError("M2.1 checkpoint manifest hash mismatch")
    weights_path = directory / manifest["weights_file"]
    if sha256_file(weights_path) != manifest["weights_sha256"]:
        raise ValueError("M2.1 checkpoint weights file hash mismatch")
    state = torch.load(weights_path, map_location=map_location, weights_only=True)
    if state_dict_sha256(state) != manifest["tensor_sha256"]:
        raise ValueError("M2.1 checkpoint tensor hash mismatch")
    return state, manifest


# ---------------------------------------------------------------------------
# Dataset bundle helpers
# ---------------------------------------------------------------------------

@dataclass
class EvaluationBundle:
    dataset_seed: int
    suite_seed: int
    datasets: dict[str, Any]
    suites: dict[str, Any]

    def fingerprint(self) -> str:
        payload = {
            "dataset_seed": self.dataset_seed,
            "suite_seed": self.suite_seed,
            "datasets": {op: self.datasets[op].fingerprint for op in PRIMITIVE_OPS},
            "suites": {name: self.suites[name].fingerprint() for name in sorted(self.suites)},
        }
        return fingerprint_mapping(payload)


def build_evaluation_bundle(dataset_seed: int, suite_seed: int,
                            *, extrapolation_count: int = 500) -> EvaluationBundle:
    datasets = build_primitive_datasets(
        dataset_seed, train_min=-10, train_max=10, train_fraction=0.6, val_fraction=0.15,
        extrapolation_count=extrapolation_count, extrapolation_min=-20, extrapolation_max=20)
    suites = generate_standard_suites(suite_seed=suite_seed)
    return EvaluationBundle(dataset_seed=dataset_seed, suite_seed=suite_seed,
                            datasets=datasets, suites=suites)


def confirmation_pairs() -> tuple[tuple[int, int], ...]:
    """(dataset_seed, suite_seed) pairs for independent confirmation."""
    return tuple((seed, seed + 1) for seed in CONFIRMATION_DATASET_SEEDS)


def development_pair() -> tuple[int, int]:
    return DEV_DATASET_SEED, DEV_SUITE_SEED


def model_architecture_dict(input_dim: int, output_dim: int, hidden_dim: int,
                            num_hidden_layers: int, activation: str) -> dict[str, Any]:
    return {
        "input_dim": int(input_dim), "output_dim": int(output_dim),
        "hidden_dim": int(hidden_dim), "num_hidden_layers": int(num_hidden_layers),
        "activation": activation,
    }


def analytic_param_count(input_dim: int, output_dim: int, hidden_dim: int,
                         num_hidden_layers: int) -> int:
    total = 0
    current = int(input_dim)
    for _ in range(int(num_hidden_layers)):
        total += current * int(hidden_dim) + int(hidden_dim)
        current = int(hidden_dim)
    total += current * int(output_dim) + int(output_dim)
    return total


def round_half_away_np(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.sign(array) * np.floor(np.abs(array) + 0.5)


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None and not (
        isinstance(v, float) and math.isnan(v))]
    if not clean:
        return None, None
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean, std
