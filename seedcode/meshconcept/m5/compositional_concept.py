"""Compositional concept DAG built from existing executable concepts."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType, compute_artifact_sha256,
)
from seedcode.meshconcept.persistence import atomic_write_json


class CompositionalConcept(BaseConcept):
    representation_type = RepresentationType.COMPOSITIONAL.value

    def __init__(self, *, children: Mapping[str, BaseConcept],
                 steps: Sequence[Mapping[str, Any]], output_var: str,
                 input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
                 **kwargs: Any):
        child_ids = sorted(str(k) for k in children.keys())
        super().__init__(input_schema=input_schema, output_schema=output_schema,
                         dependencies=kwargs.pop("dependencies", child_ids), **kwargs)
        self.children = dict(children)
        self.steps = copy.deepcopy([dict(s) for s in steps])
        self.output_var = str(output_var)
        self.metadata.update({"composition_steps": len(self.steps),
                              "child_concepts": child_ids})

    def _resolve(self, ref: str, env: dict[str, Any], inputs: Mapping[str, Any],
                 registry=None) -> Any:
        if ref.startswith("var:"):
            return inputs[ref.split(":", 1)[1]]
        if ref.startswith("node:"):
            parts = ref.split(":")
            node_output = env[parts[1]]
            if len(parts) > 2:
                return node_output.get(parts[2])
            if isinstance(node_output, Mapping):
                if len(node_output) == 1:
                    return next(iter(node_output.values()))
                return node_output
            return node_output
        raise ValueError(f"unknown composition reference: {ref}")

    def predict(self, inputs: Mapping[str, Any], *, registry=None) -> dict[str, Any]:
        env: dict[str, Any] = {}
        for step in self.steps:
            child_id = str(step["concept"])
            child = self.children.get(child_id)
            if child is None and registry is not None:
                child = registry.get_concept(child_id)
            if child is None:
                raise KeyError(f"missing child concept: {child_id}")
            child_inputs = {arg_name: self._resolve(ref, env, inputs, registry)
                            for arg_name, ref in (step.get("inputs") or {}).items()}
            out = child.predict(child_inputs)
            env[str(step["id"])] = out
        final_ref = str(self.metadata.get("output_ref", ""))
        if final_ref.startswith("node:"):
            parts = final_ref.split(":")
            value_map = env[parts[1]]
            if len(parts) > 2 and isinstance(value_map, Mapping):
                return {self.output_var: value_map.get(
                    parts[2], next(iter(value_map.values())))}
            if isinstance(value_map, Mapping):
                return {self.output_var: value_map.get(
                    self.output_var, next(iter(value_map.values())))}
            return {self.output_var: value_map}
        if final_ref.startswith("var:"):
            return {self.output_var: inputs[final_ref.split(":", 1)[1]]}
        # Default: last node output
        last = env[str(self.steps[-1]["id"])] if self.steps else {}
        return {self.output_var: last.get(self.output_var,
                                          next(iter(last.values())) if last else None)}

    def manifest_fields(self) -> dict[str, Any]:
        data = super().manifest_fields()
        data.update({"steps": copy.deepcopy(self.steps),
                     "output_var": self.output_var,
                     "children": {k: v.manifest_fields() for k, v in self.children.items()},
                     "output_ref": self.metadata.get("output_ref", "")})
        return data

    def save(self, directory: str | Path) -> dict[str, Any]:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        child_paths = {}
        for cid, child in self.children.items():
            info = child.save(directory / "children" / cid)
            child_paths[cid] = info["artifact_path"]
        manifest = {**super().manifest_fields(),
                    "steps": copy.deepcopy(self.steps), "output_var": self.output_var,
                    "children": {k: v.manifest_fields() for k, v in self.children.items()},
                    "child_artifacts": child_paths,
                    "output_ref": self.metadata.get("output_ref", "")}
        atomic_write_json(directory / "manifest.json", manifest)
        sha = compute_artifact_sha256(directory)
        return {"artifact_path": str(directory), "artifact_sha256": sha,
                "manifest": manifest}

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu", registry=None):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        children: dict[str, BaseConcept] = {}
        for cid in manifest.get("children", {}).keys():
            child_path = directory / "children" / cid
            child = _load_child(child_path, device=device, registry=registry)
            if child is not None:
                children[cid] = child
        if not children and registry is not None:
            for cid in manifest.get("dependencies", []):
                try:
                    children[cid] = registry.get_concept(cid)
                except Exception:
                    pass
        return cls(children=children, steps=manifest.get("steps", []),
                   output_var=manifest.get("output_var"),
                   input_schema=manifest["input_schema"],
                   output_schema=manifest["output_schema"],
                   concept_id=manifest.get("concept_id"),
                   metadata=manifest.get("metadata", {}))

    def computational_profile(self) -> dict[str, Any]:
        return {"dependencies": list(self.children.keys()),
                "inference_time_ms": self.inference_latency_ms(),
                "storage_bytes": 0, "parameters": 0}


def _load_child(directory: Path, *, device="cpu", registry=None):
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rep = manifest.get("representation_type")
    if rep == RepresentationType.SYMBOLIC.value:
        from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
        return SymbolicConcept.load(directory, device=device)
    if rep == RepresentationType.NEURAL.value:
        from seedcode.meshconcept.m5.neural_concept import NeuralConcept
        return NeuralConcept.load(directory, device=device)
    if rep == RepresentationType.HYBRID.value:
        from seedcode.meshconcept.m5.hybrid_concept import HybridConcept
        return HybridConcept.load(directory, device=device)
    if rep == RepresentationType.COMPOSITIONAL.value:
        return CompositionalConcept.load(directory, device=device, registry=registry)
    return None
