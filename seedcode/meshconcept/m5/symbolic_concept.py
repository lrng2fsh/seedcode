"""Symbolic concept: executable expressions / M4 hypotheses with JSON persistence."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, RepresentationType, compute_artifact_sha256,
)
from seedcode.meshconcept.persistence import atomic_write_json


class SymbolicConcept(BaseConcept):
    representation_type = RepresentationType.SYMBOLIC.value

    def __init__(self, *, expression_kind: str, expression_spec: Mapping[str, Any],
                 input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
                 **kwargs: Any):
        super().__init__(input_schema=input_schema, output_schema=output_schema, **kwargs)
        self.expression_kind = str(expression_kind)
        self.expression_spec = copy.deepcopy(dict(expression_spec))
        self.metadata.setdefault("expression_kind", self.expression_kind)
        self.metadata.setdefault("expression_spec", self.expression_spec)
        if self.expression_kind == "m4_hypothesis":
            self._hypothesis = Hypothesis(spec=copy.deepcopy(self.expression_spec))
        else:
            self._hypothesis = None

    @property
    def output_var(self) -> str:
        if self.expression_kind == "m4_hypothesis":
            return self._hypothesis.output
        if self.expression_kind == "m5_expression":
            return str(self.expression_spec.get("output", self.output_vars[0]))
        return self.output_vars[0]

    def expression_text(self) -> str:
        if self.expression_kind == "m4_hypothesis" and self._hypothesis is not None:
            return self._hypothesis.expression()
        if self.expression_kind == "m5_expression":
            from seedcode.meshconcept.m5.hypothesis_expansion import expression_text
            expr = self.expression_spec.get("expression", self.expression_spec)
            return expression_text(expr)
        if self.expression_kind == "linear":
            return f"linear(intercept={self.expression_spec.get('intercept')},weights={self.expression_spec.get('weights')})"
        if self.expression_kind == "constant":
            return f"constant({self.expression_spec.get('value')})"
        return str(self.expression_spec)

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        if self.expression_kind == "m4_hypothesis" and self._hypothesis is not None:
            value = self._hypothesis.predict_mapping(inputs)
            return {self._hypothesis.output: value}
        if self.expression_kind == "m5_expression":
            from seedcode.meshconcept.m5.hypothesis_expansion import evaluate_expression
            expr = self.expression_spec.get("expression", self.expression_spec)
            value = evaluate_expression(expr, inputs)
            return {self.output_var: value}
        if self.expression_kind == "constant":
            return {self.output_var: self.expression_spec.get("value")}
        if self.expression_kind == "linear":
            return {self.output_var: float(self.expression_spec.get("intercept", 0.0)) +
                    sum(float(c) * float(inputs.get(k, 0.0))
                        for k, c in (self.expression_spec.get("weights") or {}).items())}
        raise ValueError(f"unknown symbolic expression kind: {self.expression_kind}")

    def manifest_fields(self) -> dict[str, Any]:
        data = super().manifest_fields()
        data.update({"expression_kind": self.expression_kind,
                     "expression_spec": copy.deepcopy(self.expression_spec)})
        return data

    def save(self, directory: str | Path) -> dict[str, Any]:
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest_fields()
        atomic_write_json(directory / "manifest.json", manifest)
        sha = compute_artifact_sha256(directory / "manifest.json")
        return {"artifact_path": str(directory), "artifact_sha256": sha,
                "manifest": manifest}

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu", registry=None):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        kwargs = {k: manifest.pop(k) for k in ("concept_id", "variable_roles",
                                               "dependencies") if k in manifest}
        metadata = manifest.get("metadata", {})
        return cls(expression_kind=manifest["expression_kind"],
                   expression_spec=manifest["expression_spec"],
                   input_schema=manifest["input_schema"],
                   output_schema=manifest["output_schema"], metadata=metadata, **kwargs)
