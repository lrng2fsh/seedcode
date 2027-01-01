"""External evidence store and internal/external provenance separation."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from seedcode.meshconcept.m21.common import atomic_write_json, read_json
from seedcode.meshconcept.m4.observation import Observation, SimulatedPrediction


class EvidenceError(ValueError):
    """Raised when a non-external prediction is treated as independent evidence."""


@dataclass
class EvidenceUpdate:
    update_id: str
    event: str
    hypothesis_ids: list[str] = field(default_factory=list)
    observation_ids: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceStore:
    """Append-only external observations plus separately stored internal predictions.

    The store enforces provenance: only observations whose ``source`` is ``external`` can
    enter the evidence pool and can be used to accept or reject hypotheses.  Simulated
    predictions are kept in a separate list for planning/explanation only.
    """

    def __init__(self) -> None:
        self._observations: list[Observation] = []
        self._ids: set[str] = set()
        self._internal_predictions: list[SimulatedPrediction] = []
        self._updates: list[EvidenceUpdate] = []

    def add_observation(self, observation: Observation) -> Observation:
        if not isinstance(observation, Observation):
            raise EvidenceError("evidence must be an Observation")
        if observation.source != "external":
            raise EvidenceError(
                "only externally observed outcomes may enter the evidence pool; "
                f"got source={observation.source!r}")
        if observation.observation_id in self._ids:
            return observation
        self._ids.add(observation.observation_id)
        self._observations.append(observation)
        return observation

    def add_observations(self, observations: Iterable[Observation]) -> None:
        for observation in observations:
            self.add_observation(observation)

    def add_internal_prediction(self, prediction: SimulatedPrediction) -> None:
        if prediction.source != "internal":
            raise EvidenceError("internal prediction must carry source='internal'")
        self._internal_predictions.append(prediction)

    def record_update(self, event: str, *, hypothesis_ids: Iterable[str] = (),
                      observation_ids: Iterable[str] = (),
                      detail: Mapping[str, Any] | None = None) -> EvidenceUpdate:
        update = EvidenceUpdate(
            update_id=f"evu{len(self._updates) + 1}",
            event=str(event),
            hypothesis_ids=[str(v) for v in hypothesis_ids],
            observation_ids=[str(v) for v in observation_ids],
            detail=dict(detail or {}),
        )
        self._updates.append(update)
        return update

    @property
    def observations(self) -> list[Observation]:
        return list(self._observations)

    @property
    def internal_predictions(self) -> list[SimulatedPrediction]:
        return list(self._internal_predictions)

    @property
    def updates(self) -> list[EvidenceUpdate]:
        return list(self._updates)

    def __len__(self) -> int:
        return len(self._observations)

    def observation(self, observation_id: str) -> Observation:
        for item in self._observations:
            if item.observation_id == observation_id:
                return item
        raise KeyError(observation_id)

    def for_target(self, target: str) -> list[Observation]:
        """External observations in which ``target`` was not directly intervened."""
        return [o for o in self._observations if target not in o.intervention]

    def external_count(self) -> int:
        return len(self._observations)

    def internal_count(self) -> int:
        return len(self._internal_predictions)

    def summary(self) -> dict[str, Any]:
        return {
            "external_observations": len(self._observations),
            "internal_predictions_separate": len(self._internal_predictions),
            "evidence_updates": len(self._updates),
            "provenance_rule": "Only source='external' observations enter validation "
                               "evidence; internal predictions are never independent evidence.",
            "observation_ids": [o.observation_id for o in self._observations],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations": [o.to_dict() for o in self._observations],
            "internal_predictions": [p.to_dict() for p in self._internal_predictions],
            "updates": [u.to_dict() for u in self._updates],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvidenceStore":
        store = cls()
        for item in data.get("observations", []):
            obs = Observation.from_dict(item)
            if obs.source != "external":
                raise EvidenceError("serialized evidence contains non-external observation")
            store.add_observation(obs)
        for item in data.get("internal_predictions", []):
            pred = SimulatedPrediction(**item)
            pred.source = str(pred.source)
            if pred.source != "internal":
                raise EvidenceError("serialized internal prediction has wrong provenance")
            store._internal_predictions.append(pred)
        for item in data.get("updates", []):
            store._updates.append(EvidenceUpdate(**item))
        return store

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceStore":
        return cls.from_dict(read_json(path))
