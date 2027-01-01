"""Small independently weighted neural concept (classification or regression)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType, compute_artifact_sha256,
)
from seedcode.meshconcept.persistence import atomic_write_json


def encode_inputs(inputs: Mapping[str, Any], input_schema: Mapping[str, Any]) -> np.ndarray:
    vals: list[float] = []
    for name in input_schema:
        spec = input_schema[name]
        v = inputs.get(name, 0)
        if spec.get("kind") == "categorical":
            values = list(spec.get("values", [0, 1, 2, 3]))
            onehot = [0.0] * len(values)
            try:
                onehot[values.index(v)] = 1.0
            except ValueError:
                pass
            vals.extend(onehot)
        else:
            vals.append(float(v))
    return np.asarray(vals, dtype=np.float32)


def input_dim(input_schema: Mapping[str, Any]) -> int:
    total = 0
    for spec in input_schema.values():
        if spec.get("kind") == "categorical":
            total += len(spec.get("values", [0, 1, 2, 3]))
        else:
            total += 1
    return total


class NeuralConcept(BaseConcept):
    representation_type = RepresentationType.NEURAL.value

    def __init__(self, *, input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
                 output_var: str, task_type: str, categorical_values: list[int] | None = None,
                 hidden_dim: int = 32, n_layers: int = 2, seed: int = 42,
                 input_mean: np.ndarray | None = None, input_std: np.ndarray | None = None,
                 output_mean: np.ndarray | None = None, output_std: np.ndarray | None = None,
                 model: nn.Module | None = None, **kwargs: Any):
        super().__init__(input_schema=input_schema, output_schema=output_schema, **kwargs)
        self.output_var = str(output_var)
        self.task_type = str(task_type)
        self.categorical_values = list(categorical_values or [0, 1, 2, 3])
        self.hidden_dim = int(hidden_dim); self.n_layers = int(n_layers)
        self.seed = int(seed)
        self.input_mean = input_mean if input_mean is not None else np.zeros(
            input_dim(input_schema), dtype=np.float32)
        self.input_std = input_std if input_std is not None else np.ones(
            input_dim(input_schema), dtype=np.float32)
        self.output_mean = output_mean
        self.output_std = output_std
        self.model = model if model is not None else self._build_model()
        self.model.eval()
        self.params = int(sum(p.numel() for p in self.model.parameters()))
        self.metadata.update({"task_type": self.task_type, "hidden_dim": self.hidden_dim,
                              "n_layers": self.n_layers, "seed": self.seed,
                              "parameters": self.params})

    def _build_model(self) -> nn.Module:
        d_in = input_dim(self.input_schema)
        layers: list[nn.Module] = []
        last = d_in
        for _ in range(max(1, self.n_layers)):
            layers.append(nn.Linear(last, self.hidden_dim)); layers.append(nn.Tanh())
            last = self.hidden_dim
        d_out = len(self.categorical_values) if self.task_type == "classification" else 1
        layers.append(nn.Linear(last, d_out))
        torch.manual_seed(self.seed)
        return nn.Sequential(*layers)

    def _load_for_predict(self, device: str = "cpu"):
        if device is not None:
            self.model.to(torch.device(device))
        self.model.eval()

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        x = (encode_inputs(inputs, self.input_schema)[None, :] - self.input_mean) / \
            np.where(self.input_std < 1e-8, 1.0, self.input_std)
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            out = self.model(torch.tensor(x, dtype=torch.float32,
                                          device=device)).cpu().numpy()[0]
        if self.task_type == "classification":
            idx = int(np.argmax(out))
            return {self.output_var: int(self.categorical_values[idx])}
        value = float(out[0])
        if self.output_mean is not None and self.output_std is not None:
            value = value * float(self.output_std[0]) + float(self.output_mean[0])
        return {self.output_var: value}

    def predict_proba_raw(self, inputs: Mapping[str, Any]) -> np.ndarray:
        x = (encode_inputs(inputs, self.input_schema)[None, :] - self.input_mean) / \
            np.where(self.input_std < 1e-8, 1.0, self.input_std)
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            return self.model(torch.tensor(x, dtype=torch.float32,
                                           device=device)).cpu().numpy()[0]

    def manifest_fields(self) -> dict[str, Any]:
        data = super().manifest_fields()
        data.update({
            "output_var": self.output_var, "task_type": self.task_type,
            "categorical_values": self.categorical_values, "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers, "seed": self.seed,
            "input_mean": self.input_mean.tolist(), "input_std": self.input_std.tolist(),
            "output_mean": None if self.output_mean is None else self.output_mean.tolist(),
            "output_std": None if self.output_std is None else self.output_std.tolist(),
            "parameters": self.params,
        })
        return data

    def save(self, directory: str | Path) -> dict[str, Any]:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest_fields()
        atomic_write_json(directory / "manifest.json", manifest)
        torch.save(self.model.state_dict(), directory / "weights.pt")
        sha = compute_artifact_sha256(directory)
        return {"artifact_path": str(directory), "artifact_sha256": sha,
                "manifest": manifest}

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu", registry=None):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        metadata = manifest.get("metadata", {})
        obj = cls(
            input_schema=manifest["input_schema"], output_schema=manifest["output_schema"],
            output_var=manifest["output_var"], task_type=manifest["task_type"],
            categorical_values=manifest.get("categorical_values"),
            hidden_dim=manifest.get("hidden_dim", 32), n_layers=manifest.get("n_layers", 2),
            seed=manifest.get("seed", 42),
            input_mean=np.asarray(manifest.get("input_mean"), dtype=np.float32),
            input_std=np.asarray(manifest.get("input_std"), dtype=np.float32),
            output_mean=(None if manifest.get("output_mean") is None else np.asarray(
                manifest["output_mean"], dtype=np.float32)),
            output_std=(None if manifest.get("output_std") is None else np.asarray(
                manifest["output_std"], dtype=np.float32)),
            concept_id=manifest.get("concept_id"), metadata=metadata,
            variable_roles=manifest.get("variable_roles"),
            dependencies=manifest.get("dependencies", []),
        )
        state = torch.load(directory / "weights.pt", map_location=torch.device(device),
                           weights_only=True)
        obj.model.load_state_dict(state)
        obj.model.to(torch.device(device)); obj.model.eval()
        return obj

    def computational_profile(self) -> dict[str, Any]:
        return {"parameters": self.params, "inference_time_ms": self.inference_latency_ms(),
                "hidden_dim": self.hidden_dim, "n_layers": self.n_layers}
