"""Configurable resource budgets for graph training and benchmarking (M3/M4)."""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

MIB = 1024 * 1024


class BudgetExceededError(RuntimeError):
    """Raised when a configured wall, disk, memory or compute budget is exceeded."""

    def __init__(self, kind: str, limit: float, observed: float, message: str | None = None):
        self.kind = kind
        self.limit = limit
        self.observed = observed
        super().__init__(message or f"{kind} budget exceeded: observed={observed:.6g} > limit={limit:.6g}")


def _optional_positive(value, name: str, *, integer: bool = False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number or None")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer or None")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


@dataclass(frozen=True)
class ResourceBudget:
    """Optional budget limits. None disables a limit."""

    max_wall_seconds: float | None = None
    max_disk_mb: float | None = None
    max_memory_mb: float | None = None
    max_tokens: int | None = None
    max_parameter_tokens: float | None = None
    max_estimated_flops: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "max_wall_seconds",
                           _optional_positive(self.max_wall_seconds, "max_wall_seconds"))
        object.__setattr__(self, "max_disk_mb",
                           _optional_positive(self.max_disk_mb, "max_disk_mb"))
        object.__setattr__(self, "max_memory_mb",
                           _optional_positive(self.max_memory_mb, "max_memory_mb"))
        object.__setattr__(self, "max_tokens",
                           _optional_positive(self.max_tokens, "max_tokens", integer=True))
        object.__setattr__(self, "max_parameter_tokens",
                           _optional_positive(self.max_parameter_tokens, "max_parameter_tokens"))
        object.__setattr__(self, "max_estimated_flops",
                           _optional_positive(self.max_estimated_flops, "max_estimated_flops"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_wall_seconds": self.max_wall_seconds,
            "max_disk_mb": self.max_disk_mb,
            "max_memory_mb": self.max_memory_mb,
            "max_tokens": self.max_tokens,
            "max_parameter_tokens": self.max_parameter_tokens,
            "max_estimated_flops": self.max_estimated_flops,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ResourceBudget":
        data = dict(data or {})
        allowed = {"max_wall_seconds", "max_disk_mb", "max_memory_mb",
                   "max_tokens", "max_parameter_tokens", "max_estimated_flops"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown budget keys: {sorted(unknown)}")
        return cls(**data)


def process_rss_mb() -> float | None:
    """Best-effort current process resident memory in MiB."""
    try:
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            process = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / MIB
            return None
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return rss / MIB
        return rss / 1024.0
    except Exception:
        return None


def directory_size_mb(path: str | Path) -> float:
    path = Path(path)
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / MIB
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total / MIB


def model_memory_mb(model) -> float:
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        total += tensor.numel() * tensor.element_size()
    return total / MIB


def model_attention_info(model) -> tuple[int, int, int]:
    """Return (parameter_count, transformer_block_layers, hidden_size) for FLOP proxies."""
    config = getattr(model, "config", None)
    if hasattr(model, "param_count"):
        params = int(model.param_count())
    else:
        params = sum(p.numel() for p in model.parameters())
    node_types = getattr(model, "_node_types", None)
    if isinstance(node_types, dict):
        layers = sum(kind == "transformer_block" for kind in node_types.values())
    else:
        layers = int(getattr(config, "num_layers", 0))
    hidden = int(getattr(config, "hidden_size", 0))
    return params, layers, hidden


def forward_flops_proxy(model, processed_tokens: int,
                        context_pair_units: float) -> float:
    """Attention-aware forward proxy: 2*N*T + 4*L*H*sum(B*T^2)."""
    params, layers, hidden = model_attention_info(model)
    return (2.0 * params * float(processed_tokens)
            + 4.0 * layers * hidden * float(context_pair_units))


def training_flops_proxy(model, input_tokens: int,
                         context_pair_units: float = 0.0) -> float:
    """Attention-aware training proxy: 6*N*T + 12*L*H*sum(B*T^2)."""
    params, layers, hidden = model_attention_info(model)
    return (6.0 * params * float(input_tokens)
            + 12.0 * layers * hidden * float(context_pair_units))


class ResourceMonitor:
    """Tracks elapsed time, compute, memory and disk usage against a budget."""

    def __init__(self, budget: ResourceBudget | None = None, *, clock=None):
        self.budget = budget or ResourceBudget()
        self._clock = clock or (lambda: time.perf_counter())
        self._start = self._clock()
        self._elapsed_offset = 0.0
        self.tokens = 0
        self.context_pair_units = 0.0
        self.parameter_tokens = 0.0
        self.estimated_flops = 0.0
        self.peak_memory_mb = 0.0
        self.peak_device_memory_mb = 0.0
        self.peak_disk_mb = 0.0

    def elapsed_seconds(self) -> float:
        return max(0.0, self._elapsed_offset + (self._clock() - self._start))

    def current_device_memory_mb(self, device=None) -> float:
        if not torch.cuda.is_available():
            return 0.0
        try:
            if device is not None and getattr(device, "type", str(device)) == "cuda":
                return torch.cuda.memory_allocated(device) / MIB
            return torch.cuda.memory_allocated() / MIB
        except Exception:
            return 0.0

    def peak_device_mb(self, device=None) -> float:
        if not torch.cuda.is_available():
            return 0.0
        try:
            if device is not None and getattr(device, "type", str(device)) == "cuda":
                return torch.cuda.max_memory_allocated(device) / MIB
            return torch.cuda.max_memory_allocated() / MIB
        except Exception:
            return 0.0

    def current_memory_mb(self, model=None, device=None) -> float:
        values = []
        rss = process_rss_mb()
        if rss is not None:
            values.append(rss)
        if device is not None and getattr(device, "type", str(device)) == "cuda":
            values.append(self.current_device_memory_mb(device))
        if model is not None:
            values.append(model_memory_mb(model))
        return max(values) if values else 0.0

    def record_step(self, model, input_tokens: int, context_pair_units: float = 0.0) -> None:
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens < 0:
            raise ValueError("input_tokens must be a non-negative integer")
        if context_pair_units < 0:
            raise ValueError("context_pair_units must be non-negative")
        params, _layers, _hidden = model_attention_info(model)
        self.tokens += input_tokens
        self.context_pair_units += float(context_pair_units)
        self.parameter_tokens += float(params) * float(input_tokens)
        # Attention-aware training proxy: 6*N*T + 12*L*H*sum(B*T^2).
        self.estimated_flops += training_flops_proxy(
            model, input_tokens, context_pair_units)

    def disk_usage_mb(self, paths: Iterable[str | Path]) -> float:
        total = sum(directory_size_mb(path) for path in paths)
        self.peak_disk_mb = max(self.peak_disk_mb, total)
        return total

    def check(self, *, model=None, paths: Iterable[str | Path] = (), device=None,
              extra_disk_mb: float = 0.0) -> None:
        b = self.budget
        if b.max_wall_seconds is not None:
            elapsed = self.elapsed_seconds()
            if elapsed > b.max_wall_seconds:
                raise BudgetExceededError("wall_time", b.max_wall_seconds, elapsed)
        if b.max_disk_mb is not None:
            used = self.disk_usage_mb(paths) + extra_disk_mb
            if used > b.max_disk_mb:
                raise BudgetExceededError("disk", b.max_disk_mb, used)
        memory = self.current_memory_mb(model, device)
        if device is not None and getattr(device, "type", str(device)) == "cuda":
            device_peak = self.peak_device_mb(device)
            self.peak_device_memory_mb = max(self.peak_device_memory_mb, device_peak)
            memory = max(memory, device_peak)
        self.peak_memory_mb = max(self.peak_memory_mb, memory)
        if b.max_memory_mb is not None and memory > b.max_memory_mb:
            raise BudgetExceededError("memory", b.max_memory_mb, memory)
        if b.max_tokens is not None and self.tokens > b.max_tokens:
            raise BudgetExceededError("tokens", b.max_tokens, self.tokens)
        if b.max_parameter_tokens is not None and self.parameter_tokens > b.max_parameter_tokens:
            raise BudgetExceededError("parameter_tokens", b.max_parameter_tokens,
                                      self.parameter_tokens)
        if b.max_estimated_flops is not None and self.estimated_flops > b.max_estimated_flops:
            raise BudgetExceededError("estimated_flops", b.max_estimated_flops, self.estimated_flops)

    def snapshot(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": self.elapsed_seconds(),
            "tokens": self.tokens,
            "context_pair_units": self.context_pair_units,
            "parameter_tokens": self.parameter_tokens,
            "estimated_flops": self.estimated_flops,
            "peak_memory_mb": self.peak_memory_mb,
            "peak_device_memory_mb": self.peak_device_memory_mb,
            "peak_disk_mb": self.peak_disk_mb,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": self.elapsed_seconds(),
            "tokens": self.tokens,
            "context_pair_units": self.context_pair_units,
            "parameter_tokens": self.parameter_tokens,
            "estimated_flops": self.estimated_flops,
            "peak_memory_mb": self.peak_memory_mb,
            "peak_device_memory_mb": self.peak_device_memory_mb,
            "peak_disk_mb": self.peak_disk_mb,
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        self._elapsed_offset = float(state.get("elapsed_seconds", 0.0))
        self._start = self._clock()
        self.tokens = int(state.get("tokens", 0))
        self.context_pair_units = float(state.get("context_pair_units", 0.0))
        self.parameter_tokens = float(state.get("parameter_tokens", 0.0))
        self.estimated_flops = float(state.get("estimated_flops", 0.0))
        self.peak_memory_mb = float(state.get("peak_memory_mb", 0.0))
        self.peak_device_memory_mb = float(state.get("peak_device_memory_mb", 0.0))
        self.peak_disk_mb = float(state.get("peak_disk_mb", 0.0))
