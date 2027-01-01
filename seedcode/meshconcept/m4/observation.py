"""Generic public observations and action-space metadata for M4 environments."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from seedcode.meshconcept.persistence import canonical_json


@dataclass
class Observation:
    """One externally observed environment outcome.

    The agent-facing representation contains only public variable values and the
    intervention that was applied.  ``source`` is always ``external`` for observations
    returned by an environment; simulated/imputed outcomes are represented separately by
    :class:`~seedcode.meshconcept.m4.internal_simulation.SimulatedPrediction`.
    """

    observation_id: str
    variables: dict[str, Any]
    intervention: dict[str, Any] = field(default_factory=dict)
    source: str = "external"
    step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "variables": dict(self.variables),
            "intervention": dict(self.intervention),
            "source": self.source,
            "step": int(self.step),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Observation":
        return cls(
            observation_id=str(data["observation_id"]),
            variables=dict(data["variables"]),
            intervention=dict(data.get("intervention", {})),
            source=str(data.get("source", "external")),
            step=int(data.get("step", 0)),
            metadata=dict(data.get("metadata", {})),
        )

    def fingerprint(self) -> str:
        payload = {"variables": self.variables, "intervention": self.intervention,
                   "step": self.step}
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass
class EnvironmentDescription:
    """Public environment schema returned by :meth:`IsolatedEnvironmentClient.describe`."""

    environment: str
    schema: str
    variables: list[dict[str, Any]]
    inputs: list[str]
    outputs: list[str]
    manipulable: list[str]
    max_experiments: int
    initial_observations: int
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnvironmentDescription":
        return cls(
            environment=str(data["environment"]),
            schema=str(data["schema"]),
            variables=[dict(v) for v in data["variables"]],
            inputs=[str(v) for v in data.get("inputs", [])],
            outputs=[str(v) for v in data.get("outputs", [])],
            manipulable=[str(v) for v in data.get("manipulable", [])],
            max_experiments=int(data["max_experiments"]),
            initial_observations=int(data.get("initial_observations", 0)),
            extra=dict(data.get("extra", {})),
        )

    def variable_names(self) -> list[str]:
        return [str(v["name"]) for v in self.variables]

    def variable(self, name: str) -> dict[str, Any]:
        for item in self.variables:
            if str(item["name"]) == name:
                return item
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment, "schema": self.schema,
            "variables": self.variables, "inputs": self.inputs, "outputs": self.outputs,
            "manipulable": self.manipulable, "max_experiments": self.max_experiments,
            "initial_observations": self.initial_observations, "extra": dict(self.extra),
        }


@dataclass
class SimulatedPrediction:
    """An internal model prediction; never counted as independent external evidence."""

    hypothesis_id: str
    action: dict[str, Any]
    values: dict[str, Any]
    source: str = "internal"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"hypothesis_id": self.hypothesis_id, "action": dict(self.action),
                "values": dict(self.values), "source": self.source,
                "metadata": dict(self.metadata)}
