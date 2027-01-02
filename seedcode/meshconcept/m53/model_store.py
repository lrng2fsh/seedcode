"""Serialization/loading of M5.3 concept model artifacts."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .threshold_discovery import ThresholdModel
from seedcode.meshconcept.m5.neural_concept import NeuralConcept
from seedcode.meshconcept.m52.baseline_registry import (
    _EnsembleModel, _HybridModel, _ModularModel, _SymbolicModel,
)


def _save_neural_preserving_order(concept: NeuralConcept, directory: Path) -> list[Path]:
    """Save NeuralConcept and preserve input-schema key order for weight alignment."""
    concept.save(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = manifest.get("input_schema") or {}
    ordered = {}
    for name in concept.input_schema:
        if name in schema:
            ordered[name] = schema[name]
    for name, spec in schema.items():
        if name not in ordered:
            ordered[name] = spec
    manifest["input_schema"] = ordered
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n",
                             encoding="utf-8")
    return [p for p in directory.rglob("*") if p.is_file()]


class ConditionedModel:
    """Monolithic neural model with appended task-conditioning descriptors."""
    def __init__(self, concept: NeuralConcept, condition_name: str | Sequence[str],
                 condition_values: Sequence[float], base_input_names: Sequence[str]):
        self.concept = concept
        if isinstance(condition_name, str):
            self.condition_names = [condition_name]
        else:
            self.condition_names = [str(x) for x in condition_name]
        self.condition_name = self.condition_names[0] if len(
            self.condition_names) == 1 else self.condition_names
        self.condition_values = list(condition_values)
        self.base_input_names = list(base_input_names)
        self.kind = "continuous" if condition_values and not all(
            float(v).is_integer() for v in condition_values) else "categorical"
        self.params = int(getattr(concept, "params", 0))

    def _augment(self, row: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(row)
        for name, value in zip(self.condition_names, self.condition_values):
            out[name] = float(value)
        return out

    def predict(self, row: Mapping[str, Any]) -> Any:
        out = self.concept.predict(self._augment(row))
        return out.get("y") if isinstance(out, Mapping) else out


def save_model_files(model: Any, directory: str | Path, *, public: Mapping[str, Any],
                     expression: str = "", model_family: str = "") -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    if isinstance(model, ThresholdModel):
        p = directory / "model.json"
        p.write_text(json.dumps(model.to_dict(), indent=2, sort_keys=True,
                                default=str) + "\n", encoding="utf-8")
        files.append(p)
    elif isinstance(model, _SymbolicModel):
        p = directory / "model.json"
        p.write_text(json.dumps(model.to_dict(), indent=2, sort_keys=True,
                                default=str) + "\n", encoding="utf-8")
        files.append(p)
    elif isinstance(model, _HybridModel):
        meta = {"architecture": "hybrid_residual",
                "symbolic": model.symbolic.to_dict() if hasattr(model.symbolic, "to_dict")
                else None}
        p = directory / "model.json"
        p.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n",
                     encoding="utf-8")
        files.append(p)
        neural_dir = directory / "neural"
        files.extend(_save_neural_preserving_order(model.neural, neural_dir))
    elif isinstance(model, _EnsembleModel):
        meta = {"architecture": "ensemble", "kind": model.kind,
                "n_models": len(model.concepts)}
        p = directory / "model.json"
        p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files.append(p)
        for index, concept in enumerate(model.concepts):
            sub = directory / f"neural_{index}"
            files.extend(_save_neural_preserving_order(concept, sub))
    elif isinstance(model, _ModularModel):
        meta = {"architecture": "modular", "kind": model.kind,
                "route_feature": model.route_feature, "threshold": model.threshold}
        p = directory / "model.json"
        p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files.append(p)
        for index, concept in enumerate(model.concepts):
            sub = directory / f"expert_{index}"
            files.extend(_save_neural_preserving_order(concept, sub))
    elif isinstance(model, ConditionedModel):
        meta = {"architecture": "conditioned_monolithic", "kind": model.kind,
                "condition_name": model.condition_name,
                "condition_values": model.condition_values,
                "base_input_names": model.base_input_names}
        p = directory / "model.json"
        p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files.append(p)
        sub = directory / "neural"
        files.extend(_save_neural_preserving_order(model.concept, sub))
    elif isinstance(model, NeuralConcept):
        sub = directory / "neural"
        p = directory / "model.json"
        p.write_text(json.dumps({"architecture": "neural", "kind": public.get("kind"),
                                 "expression": expression,
                                 "model_family": model_family},
                                indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files.append(p)
        files.extend(_save_neural_preserving_order(model, sub))
    else:
        p = directory / "model.json"
        p.write_text(json.dumps({"architecture": model_family or "unknown",
                                 "expression": expression,
                                 "kind": public.get("kind")},
                                indent=2, sort_keys=True, default=str) + "\n",
                     encoding="utf-8")
        files.append(p)
    return files


def _public_augmented(public: Mapping[str, Any], condition_name: str,
                      condition_values: Sequence[float]) -> dict[str, Any]:
    out = copy.deepcopy(dict(public))
    names = list(out["input_names"]) + [condition_name]
    schema = copy.deepcopy(out["input_schema"])
    for name, value in zip(out.get("input_names", []), condition_values):
        schema[name] = {"kind": "continuous" if not float(value).is_integer()
                        else "categorical", "lower": -10.0, "upper": 10.0}
    schema[condition_name] = {"kind": "continuous", "lower": -10.0, "upper": 10.0}
    out["input_names"] = names
    out["input_schema"] = schema
    for split in ("train_rows", "dev_rows", "validation_rows"):
        rows = []
        for row in out.get(split) or []:
            new = dict(row)
            for base_name, value in zip(names[:-1], condition_values):
                new[base_name] = float(value)
            new[condition_name] = 1.0
            rows.append(new)
        out[split] = rows
    out["test_inputs"] = []
    for row in public.get("test_inputs") or []:
        new = dict(row)
        for base_name, value in zip(names[:-1], condition_values):
            new[base_name] = float(value)
        new[condition_name] = 1.0
        out["test_inputs"].append(new)
    return out


def load_model_files(directory: str | Path, public: Mapping[str, Any],
                     device: str = "cpu") -> Any:
    directory = Path(directory)
    payload = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    architecture = payload.get("architecture")
    kind = str(public.get("kind", payload.get("kind", "categorical")))
    tolerance = float(public.get("tolerance", 0.05))
    if architecture == "threshold_piecewise_model" or (
            "tree" in payload and payload.get("architecture") != "hybrid_residual"):
        return ThresholdModel(payload["tree"], kind=payload.get("kind", kind),
                              input_names=payload.get("input_names", public["input_names"]),
                              tolerance=payload.get("tolerance", tolerance),
                              info=payload.get("info", {}))
    if architecture == "hybrid_residual":
        sym_payload = payload.get("symbolic")
        sym = _SymbolicModel(sym_payload.get("hypothesis") if sym_payload else None,
                             fallback=(sym_payload or {}).get("fallback", 0.0),
                             kind=(sym_payload or {}).get("kind", kind))
        neural = NeuralConcept.load(directory / "neural", device=device)
        return _HybridModel(sym, neural, kind, residual=True, use_symbolic=True)
    if architecture == "ensemble":
        concepts = []
        for i in range(int(payload.get("n_models", 0))):
            sub = directory / f"neural_{i}"
            if sub.exists():
                concepts.append(NeuralConcept.load(sub, device=device))
        return _EnsembleModel(concepts, payload.get("kind", kind), mode="independent")
    if architecture == "modular":
        concepts = []
        for sub in sorted(directory.glob("expert_*")):
            if sub.is_dir():
                concepts.append(NeuralConcept.load(sub, device=device))
        return _ModularModel(concepts, payload.get("kind", kind),
                             payload["route_feature"], float(payload["threshold"]))
    if architecture == "conditioned_monolithic":
        concept = NeuralConcept.load(directory / "neural", device=device)
        return ConditionedModel(concept, payload["condition_name"],
                                payload["condition_values"],
                                payload["base_input_names"])
    if (directory / "neural").exists():
        return NeuralConcept.load(directory / "neural", device=device)
    if "hypothesis" in payload or architecture == "symbolic":
        return _SymbolicModel(payload.get("hypothesis"),
                              fallback=payload.get("fallback", 0.0),
                              kind=payload.get("kind", kind))
    raise ValueError(f"cannot load model artifact architecture={architecture!r}")
