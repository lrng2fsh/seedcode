"""Hybrid concept: symbolic core plus small learned neural residual/correction."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType, compute_artifact_sha256,
)
from seedcode.meshconcept.m5.neural_concept import (
    NeuralConcept, encode_inputs, input_dim,
)
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from seedcode.meshconcept.persistence import atomic_write_json


class HybridConcept(BaseConcept):
    representation_type = RepresentationType.HYBRID.value

    def __init__(self, *, symbolic_core: SymbolicConcept,
                 residual_model: NeuralConcept, **kwargs: Any):
        super().__init__(input_schema=symbolic_core.input_schema,
                         output_schema=symbolic_core.output_schema,
                         concept_id=kwargs.pop("concept_id", None),
                         variable_roles=kwargs.pop("variable_roles",
                                                   symbolic_core.variable_roles),
                         dependencies=kwargs.pop("dependencies", symbolic_core.dependencies),
                         metadata=kwargs.pop("metadata", {}))
        self.symbolic_core = symbolic_core
        self.residual_model = residual_model
        self.output_var = symbolic_core.output_vars[0]
        self.task_type = residual_model.task_type
        self.metadata.update({"hybrid_kind": "symbolic_plus_neural_residual",
                              "symbolic_core": symbolic_core.manifest_fields()})

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        base = self.symbolic_core.predict(inputs)
        residual = self.residual_model.predict(inputs)
        if self.task_type == "classification":
            # One-hot symbolic prior plus learned logit correction (if residual is a
            # classifier over outputs); use learned residual prediction when it is
            # confident, otherwise fall back to symbolic core.
            core_val = base[self.output_var]
            res_val = residual[self.residual_model.output_var]
            raw = self.residual_model.predict_proba_raw(inputs)
            probs = np.exp(raw - np.max(raw)); probs = probs / max(1e-9, float(probs.sum()))
            idx = int(np.argmax(probs))
            if float(probs[idx]) >= 0.5:
                return {self.output_var: int(self.residual_model.categorical_values[idx])}
            return {self.output_var: core_val}
        base_val = float(base[self.output_var])
        # residual model predicts residual in original output units
        return {self.output_var: base_val + float(residual[self.residual_model.output_var])}

    def manifest_fields(self) -> dict[str, Any]:
        data = super().manifest_fields()
        data.update({"symbolic_core": self.symbolic_core.manifest_fields(),
                     "residual_manifest": self.residual_model.manifest_fields(),
                     "hybrid_kind": "symbolic_plus_neural_residual"})
        return data

    def save(self, directory: str | Path) -> dict[str, Any]:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        sym_info = self.symbolic_core.save(directory / "symbolic")
        res_info = self.residual_model.save(directory / "residual")
        manifest = {
            **super().manifest_fields(),
            "symbolic_core": sym_info["manifest"],
            "residual_manifest": res_info["manifest"],
            "residual_artifact": res_info["artifact_path"],
            "symbolic_artifact": sym_info["artifact_path"],
        }
        atomic_write_json(directory / "manifest.json", manifest)
        sha = compute_artifact_sha256(directory)
        return {"artifact_path": str(directory), "artifact_sha256": sha,
                "manifest": manifest}

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu", registry=None):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        sym = SymbolicConcept.load(directory / "symbolic", device=device)
        res = NeuralConcept.load(directory / "residual", device=device)
        return cls(symbolic_core=sym, residual_model=res,
                   concept_id=manifest.get("concept_id"),
                   metadata=manifest.get("metadata", {}))

    def computational_profile(self) -> dict[str, Any]:
        return {"parameters": self.residual_model.params, "storage_bytes": 0,
                "inference_time_ms": self.inference_latency_ms(),
                "requires_symbolic_core": True}
