"""Measured resource accounting and budget enforcement for M5.2."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .statistical_analysis import describe_numeric, aggregate_paired


class BudgetExceeded(RuntimeError):
    pass


class BudgetTracker:
    """Track wall-clock and CUDA-synchronised elapsed time against protocol budgets."""

    def __init__(self, protocol: Mapping[str, Any], device: str,
                 state_path: str | Path | None = None):
        budgets = protocol.get("budgets", {})
        self.max_gpu_hours = float(budgets.get("additional_gpu_hours_max", 8.0))
        self.max_wall_hours = float(budgets.get("research_wall_hours_max", 24.0))
        self.device = str(device)
        self.started = time.perf_counter()
        self.cuda_seconds = 0.0
        self.stage_seconds: dict[str, dict[str, Any]] = {}
        self.state_path = Path(state_path) if state_path else None
        self._stage_start: dict[str, tuple[float, float]] = {}

    @property
    def wall_seconds(self) -> float:
        return time.perf_counter() - self.started

    @property
    def wall_hours(self) -> float:
        return self.wall_seconds / 3600.0

    @property
    def gpu_hours(self) -> float:
        return self.cuda_seconds / 3600.0

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

    def start_stage(self, name: str) -> None:
        self._sync()
        self._stage_start[name] = (time.perf_counter(), self.wall_seconds)

    def end_stage(self, name: str) -> dict[str, Any]:
        started, _ = self._stage_start.pop(name, (time.perf_counter(), 0.0))
        self._sync()
        elapsed = time.perf_counter() - started
        gpu_elapsed = elapsed if self.device.startswith("cuda") else 0.0
        self.cuda_seconds += gpu_elapsed
        info = {
            "wall_seconds": float(elapsed),
            "gpu_hours_estimate": float(gpu_elapsed / 3600.0),
            "cumulative_wall_seconds": float(self.wall_seconds),
            "cumulative_gpu_hours_estimate": float(self.gpu_hours),
        }
        self.stage_seconds[name] = info
        self._write_state()
        self.check(name)
        return info

    def check(self, context: str = "") -> None:
        if self.wall_hours > self.max_wall_hours:
            raise BudgetExceeded(
                f"wall budget exceeded after {context}: {self.wall_hours:.3f}h > "
                f"{self.max_wall_hours}h")
        if self.gpu_hours > self.max_gpu_hours:
            raise BudgetExceeded(
                f"GPU budget exceeded after {context}: {self.gpu_hours:.3f}h > "
                f"{self.max_gpu_hours}h")

    def _write_state(self) -> None:
        if not self.state_path:
            return
        import json
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "meshconcept-m52-budget-v1",
            "device": self.device,
            "wall_seconds": self.wall_seconds,
            "wall_hours": self.wall_hours,
            "wall_budget_hours": self.max_wall_hours,
            "gpu_hours_estimate": self.gpu_hours,
            "gpu_budget_hours": self.max_gpu_hours,
            "stages": self.stage_seconds,
        }
        self.state_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        self._write_state()
        return {
            "schema_version": "meshconcept-m52-budget-v1",
            "device": self.device,
            "wall_seconds_elapsed": float(self.wall_seconds),
            "wall_hours_elapsed": float(self.wall_hours),
            "wall_budget_hours": self.max_wall_hours,
            "gpu_hours_estimate": float(self.gpu_hours),
            "gpu_budget_hours": self.max_gpu_hours,
            "within_budget": bool(self.wall_hours <= self.max_wall_hours and
                                  self.gpu_hours <= self.max_gpu_hours),
            "stages": dict(self.stage_seconds),
        }


def summarize_resource_matrix(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate measured cold/warm resources by architecture, family and scenario."""
    by_arch: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        arch = str(row.get("architecture"))
        mode = "cold" if row.get("cold_start") is True else (
            "warm" if row.get("cold_start") is False else "unknown")
        by_arch.setdefault(arch, {"cold": [], "warm": [], "unknown": []})[mode].append(row)
    summary: dict[str, Any] = {"by_architecture": {}, "rows": len(rows)}
    numeric_fields = (
        "acquisition_seconds", "reuse_seconds", "wall_seconds", "training_seconds",
        "inference_seconds", "peak_cpu_bytes", "peak_gpu_bytes", "storage_bytes",
        "active_parameters", "total_parameters", "external_queries",
        "optimizer_updates", "estimated_flops",
    )
    for arch, modes in sorted(by_arch.items()):
        entry: dict[str, Any] = {}
        for mode in ("cold", "warm"):
            items = modes[mode]
            metrics = {}
            for field in numeric_fields:
                vals = [float(r[field]) for r in items
                        if isinstance(r.get(field), (int, float)) and
                        not isinstance(r.get(field), bool) and
                        math.isfinite(float(r[field]))]
                metrics[field] = describe_numeric(vals)
            accs = [float(r.get("accuracy")) for r in items
                    if isinstance(r.get("accuracy"), (int, float)) and
                    not isinstance(r.get("accuracy"), bool)]
            metrics["accuracy"] = describe_numeric(accs)
            metrics["n"] = len(items)
            entry[mode] = metrics
        entry["unknown_rows"] = len(modes["unknown"])
        summary["by_architecture"][arch] = entry
    by_family: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        fam = str(row.get("benchmark_family"))
        arch = str(row.get("architecture"))
        mode = "cold" if row.get("cold_start") is True else "warm"
        bucket = by_family.setdefault(fam, {}).setdefault(arch, {"cold": [], "warm": []})
        bucket[mode].append(row)
    family_summary: dict[str, Any] = {}
    for fam, arms in sorted(by_family.items()):
        family_summary[fam] = {}
        for arch, modes in sorted(arms.items()):
            family_summary[fam][arch] = {
                "cold_n": len(modes["cold"]),
                "warm_n": len(modes["warm"]),
                "cold_acquisition_seconds": describe_numeric(
                    [float(r["acquisition_seconds"]) for r in modes["cold"]
                     if isinstance(r.get("acquisition_seconds"), (int, float))]),
                "warm_reuse_seconds": describe_numeric(
                    [float(r["reuse_seconds"]) for r in modes["warm"]
                     if isinstance(r.get("reuse_seconds"), (int, float))]),
                "accuracy": describe_numeric(
                    [float(r["accuracy"]) for r in modes["warm"] + modes["cold"]
                     if isinstance(r.get("accuracy"), (int, float))]),
            }
    summary["by_family"] = family_summary
    summary["paired_warm_accuracy"] = aggregate_paired(
        [r for r in rows if r.get("cold_start") is False],
        architecture_key="architecture", scenario_key="scenario", seed_key="seed",
        metric_key="accuracy") if rows else {}
    return summary
