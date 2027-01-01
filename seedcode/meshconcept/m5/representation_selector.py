"""Evidence-driven representation selection with MDL/Pareto analysis."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m5.concept_interface import BaseConcept, RepresentationType


def canonical_probes(input_schema: Mapping[str, Any], n: int = 32, seed: int = 5507
                     ) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    names = list(input_schema.keys())
    probes: list[dict[str, Any]] = []
    if not names:
        return [{} for _ in range(max(1, n))]
    # corner + random probes
    for corner in range(min(4, n)):
        row = {}
        for j, name in enumerate(names):
            spec = input_schema[name]
            if spec.get("kind") == "categorical":
                values = list(spec.get("values", [0, 1, 2, 3]))
                row[name] = values[0 if (corner + j) % 2 == 0 else -1]
            else:
                lo = spec.get("lower", -2.0); hi = spec.get("upper", 2.0)
                row[name] = float(lo if lo is not None else -2.0) if (
                    corner + j) % 2 == 0 else float(hi if hi is not None else 2.0)
        probes.append(row)
    while len(probes) < n:
        row = {}
        for name in names:
            spec = input_schema[name]
            if spec.get("kind") == "categorical":
                values = list(spec.get("values", [0, 1, 2, 3]))
                row[name] = int(values[int(rng.integers(0, len(values)))])
            else:
                lo = spec.get("lower"); hi = spec.get("upper")
                lo = -2.0 if lo is None else float(lo)
                hi = 2.0 if hi is None else float(hi)
                row[name] = float(rng.uniform(lo, hi))
        probes.append(row)
    return probes[:n]


def evaluate_concept_on_rows(concept: BaseConcept, rows: Sequence[Mapping[str, Any]],
                             output_var: str | None = None,
                             *, registry=None, tolerance: float | None = None
                             ) -> dict[str, Any]:
    out_var = str(output_var or concept.output_vars[0])
    categorical = concept.output_schema.get(out_var, {}).get("kind") == "categorical"
    preds = []; truth = []
    started = time.perf_counter()
    correct = 0; abs_errors = []; sq_errors = []; latent = []
    for row in rows:
        if out_var not in row:
            continue
        try:
            prediction = concept.predict(row, registry=registry) \
                if hasattr(concept, "children") else concept.predict(row)
            value = prediction.get(out_var)
        except Exception:
            value = None
        actual = row[out_var]
        preds.append(value); truth.append(actual)
        if categorical:
            ok = value == actual
            correct += int(ok); abs_errors.append(0.0 if ok else 1.0)
        else:
            try:
                err = abs(float(value) - float(actual))
            except Exception:
                err = float("inf")
            abs_errors.append(err); sq_errors.append(err * err)
    elapsed_ms = 1000.0 * (time.perf_counter() - started)
    n = max(1, len(preds))
    if categorical:
        accuracy = correct / n
        rmse = math.sqrt(sum(e * e for e in abs_errors) / n)
        tol = 0.0 if tolerance is None else float(tolerance)
        success = accuracy >= 0.95
    else:
        rmse = float(math.sqrt(sum(sq_errors) / n)) if sq_errors else float("inf")
        scale = max(1.0, float(np.std([float(t) for t in truth]))) if truth else 1.0
        accuracy = float(max(0.0, 1.0 - rmse / scale))
        tol = 0.05 if tolerance is None else float(tolerance)
        success = bool(np.isfinite(rmse) and rmse <= max(tol, 0.03 * scale))
    return {
        "output_var": out_var, "n": len(preds), "categorical": categorical,
        "accuracy": float(accuracy), "rmse": float(rmse),
        "mae": float(np.mean(abs_errors)) if abs_errors else 0.0,
        "max_abs_error": float(np.max(abs_errors)) if abs_errors else 0.0,
        "success": bool(success), "inference_time_ms": elapsed_ms,
        "predictions": preds, "truth": truth,
    }


@dataclass
class SelectionCandidate:
    name: str
    representation_type: str
    concept: BaseConcept
    validation_accuracy: float
    validation_rmse: float
    selection_success: bool
    complexity: float
    parameters: int
    storage_bytes: int
    training_cost_seconds: float
    inference_latency_ms: float
    uncertainty: float
    compositional_compatibility: float
    transfer_potential: float
    training_history: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "representation_type": self.representation_type,
            "validation_accuracy": float(self.validation_accuracy),
            "validation_rmse": float(self.validation_rmse),
            "selection_success": bool(self.selection_success),
            "complexity": float(self.complexity), "parameters": int(self.parameters),
            "storage_bytes": int(self.storage_bytes),
            "training_cost_seconds": float(self.training_cost_seconds),
            "inference_latency_ms": float(self.inference_latency_ms),
            "uncertainty": float(self.uncertainty),
            "compositional_compatibility": float(self.compositional_compatibility),
            "transfer_potential": float(self.transfer_potential),
            "training_history": list(self.training_history),
            "extra": dict(self.extra),
        }


def make_selection_candidate(
    *, name: str, concept: BaseConcept, validation_metrics: Mapping[str, Any],
    complexity: float, parameters: int, storage_bytes: int,
    training_cost_seconds: float, training_history: Sequence[Mapping[str, Any]] = (),
    uncertainty: float = 0.0, extra: Mapping[str, Any] | None = None
) -> SelectionCandidate:
    rep = concept.representation_type
    compatibility = {
        RepresentationType.SYMBOLIC.value: 1.0,
        RepresentationType.COMPOSITIONAL.value: 0.95,
        RepresentationType.HYBRID.value: 0.8,
        RepresentationType.NEURAL.value: 0.7,
    }.get(rep, 0.7)
    transfer = {
        RepresentationType.SYMBOLIC.value: 1.0,
        RepresentationType.COMPOSITIONAL.value: 0.9,
        RepresentationType.HYBRID.value: 0.75,
        RepresentationType.NEURAL.value: 0.65,
    }.get(rep, 0.7)
    return SelectionCandidate(
        name=str(name), representation_type=str(rep), concept=concept,
        validation_accuracy=float(validation_metrics.get("accuracy", 0.0)),
        validation_rmse=float(validation_metrics.get("rmse", float("inf"))),
        selection_success=bool(validation_metrics.get("success", False)),
        complexity=float(complexity), parameters=int(parameters),
        storage_bytes=int(storage_bytes),
        training_cost_seconds=float(training_cost_seconds),
        inference_latency_ms=float(validation_metrics.get("inference_time_ms", 0.0)),
        uncertainty=float(uncertainty), compositional_compatibility=float(compatibility),
        transfer_potential=float(transfer),
        training_history=[dict(h) for h in training_history],
        extra=dict(extra or {}))


def mdl_score(candidate: SelectionCandidate) -> float:
    # Lower is simpler.  Accuracy/error dominate, then parameters/storage/training,
    # then latency/uncertainty/compatibility; symbolic receives a small simplicity
    # prior only when accuracy is already equivalent.
    error = max(0.0, 1.0 - candidate.validation_accuracy) if candidate.representation_type \
        not in (RepresentationType.NEURAL.value, RepresentationType.HYBRID.value) else \
        max(0.0, 1.0 - candidate.validation_accuracy)
    complexity_term = 0.002 * math.log1p(candidate.complexity + candidate.parameters) + \
        0.0002 * math.log1p(candidate.storage_bytes) + \
        0.08 * math.log1p(candidate.training_cost_seconds)
    latency_term = 0.01 * math.log1p(candidate.inference_latency_ms)
    return float(error + complexity_term + latency_term +
                 0.01 * candidate.uncertainty)


def select_representation(candidates: Sequence[SelectionCandidate], *,
                          accuracy_tolerance: float = 0.02,
                          prefer_symbolic: bool = True) -> dict[str, Any]:
    if not candidates:
        raise ValueError("no representation candidates")
    # Determine primary best by validation accuracy (and success), then error.
    best_acc = max(c.validation_accuracy for c in candidates)
    eligible = [c for c in candidates
                if c.validation_accuracy >= best_acc - float(accuracy_tolerance)]
    # Pareto front on accuracy vs MDL cost (non-dominated).
    pareto = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            if other.validation_accuracy >= cand.validation_accuracy and \
                    mdl_score(other) <= mdl_score(cand) and \
                    (other.validation_accuracy > cand.validation_accuracy or
                     mdl_score(other) < mdl_score(cand)):
                dominated = True; break
        if not dominated:
            pareto.append(cand)
    if prefer_symbolic:
        symbolic = [c for c in eligible
                    if c.representation_type == RepresentationType.SYMBOLIC.value]
        if symbolic:
            chosen = min(symbolic, key=mdl_score)
        else:
            chosen = min(eligible, key=mdl_score)
    else:
        chosen = min(eligible, key=mdl_score)
    return {
        "selected_name": chosen.name,
        "selected_representation": chosen.representation_type,
        "selected_concept": chosen.concept,
        "selection_rule": "accuracy within 2 percentage points of best validation; "
                          "then MDL/Pareto cost with preference for symbolic when "
                          "capability is equivalent; otherwise neural/hybrid if "
                          "symbolic is inadequate or more expensive",
        "best_validation_accuracy": float(best_acc),
        "selected_validation_accuracy": float(chosen.validation_accuracy),
        "selected_validation_rmse": float(chosen.validation_rmse),
        "candidates": [c.to_dict() for c in candidates],
        "pareto_front": [c.name for c in pareto],
        "eligible_candidates": [c.name for c in eligible],
        "mdl_scores": {c.name: mdl_score(c) for c in candidates},
        "selection_margin": float(best_acc - chosen.validation_accuracy),
    }
