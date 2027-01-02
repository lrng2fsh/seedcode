"""Staged neural acquisition with early stopping, progressive capacity and CPU/GPU timing."""
from __future__ import annotations

import time
from typing import Any, Mapping

from seedcode.meshconcept.m52.baseline_registry import _train_neural
from seedcode.meshconcept.m52.experiment_utils import accuracy_from


def _validation_accuracy(public: Mapping[str, Any], concept) -> float:
    rows = list(public.get("validation_rows") or public.get("dev_rows") or [])
    if not rows:
        return 0.0
    preds = []
    for row in rows:
        p = concept.predict(row) if hasattr(concept, "predict") else concept(row)
        if isinstance(p, Mapping):
            p = p.get("y")
        preds.append(p)
    truth = [r["y"] for r in rows]
    return float(accuracy_from(preds, truth, str(public["kind"]),
                               float(public.get("tolerance", 0.05))))


def train_staged_neural(public: Mapping[str, Any], *, stage: str, seed: int,
                        device: str = "cpu", budget_steps: int = 260,
                        hidden_dim: int = 32,
                        related_concept=None, freeze_prefix_layers: int = 0,
                        target: float = 0.90) -> dict[str, Any]:
    """Run one bounded neural stage. Records actual updates/examples/time and failure."""
    if stage == "small":
        steps = min(60, max(30, budget_steps // 4))
        width = min(12, max(6, hidden_dim // 2))
    elif stage == "large":
        steps = min(int(budget_steps), 280)
        width = min(int(hidden_dim), 40)
    else:
        raise ValueError(f"unknown neural stage: {stage}")
    selected_step = 0
    started = time.perf_counter()
    try:
        concept, info, seconds = _train_neural(
            public, seed=int(seed), device=device, steps=int(steps),
            hidden_dim=int(width), related_concept=related_concept,
            freeze_prefix_layers=int(freeze_prefix_layers),
            selection_rows=public.get("validation_rows") or public.get("dev_rows"))
        accuracy = _validation_accuracy(public, concept)
        examples = int(info.get("examples_seen", len(public.get("train_rows") or [])))
        updates = int(info.get("training_steps", steps))
        selected_step = int(info.get("selected_step", updates))
        error = None
    except Exception as exc:
        concept = None
        accuracy = 0.0
        examples = 0
        updates = 0
        seconds = time.perf_counter() - started
        error = f"{type(exc).__name__}: {exc}"
    return {
        "stage": stage, "concept": concept, "validation_accuracy": float(accuracy),
        "training_seconds": float(seconds), "optimizer_updates": int(updates),
        "training_examples": int(examples), "selected_step": int(selected_step),
        "hidden_dim": int(width), "steps_requested": int(steps),
        "device": str(device), "error": error,
        "met_target": bool(concept is not None and accuracy >= float(target)),
    }


def compare_cpu_gpu_tiny_model(public: Mapping[str, Any], *, seed: int = 42,
                               device_available: bool = True) -> dict[str, Any]:
    """Empirically compare CPU vs CUDA for tiny neural model training."""
    import torch
    results = {}
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            results[device] = {"available": False}
            continue
        if device == "cuda":
            torch.cuda.synchronize()
        result = train_staged_neural(public, stage="small", seed=int(seed),
                                     device=device, budget_steps=80, hidden_dim=16)
        if device == "cuda":
            torch.cuda.synchronize()
        results[device] = {"available": True,
                           "training_seconds": result["training_seconds"],
                           "optimizer_updates": result["optimizer_updates"],
                           "validation_accuracy": result["validation_accuracy"],
                           "error": result["error"]}
    if results.get("cpu", {}).get("available") and results.get("cuda", {}).get("available"):
        results["gpu_slower_for_tiny_model"] = bool(
            results["cuda"]["training_seconds"] > results["cpu"]["training_seconds"])
    return results
