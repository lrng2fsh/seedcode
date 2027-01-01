"""Unified heterogeneous concept interface and lifecycle records for M5."""
from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.persistence import canonical_json


class RepresentationType(str, Enum):
    SYMBOLIC = "SYMBOLIC"
    NEURAL = "NEURAL"
    HYBRID = "HYBRID"
    COMPOSITIONAL = "COMPOSITIONAL"


class LifecycleStatus(str, Enum):
    DISCOVERED = "DISCOVERED"
    CANDIDATE = "CANDIDATE"
    TRAINING = "TRAINING"
    VALIDATING = "VALIDATING"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    REVISED = "REVISED"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    DEPRECATED = "DEPRECATED"
    QUARANTINED = "QUARANTINED"
    SUPERSEDED = "SUPERSEDED"


ACTIVE_STATUSES = {LifecycleStatus.ACTIVE.value}
USABLE_STATUSES = {LifecycleStatus.ACTIVE.value, LifecycleStatus.APPROVED.value}


def generate_concept_id(prefix: str = "mc") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class ConceptRecord:
    """Complete registry metadata for a heterogeneous knowledge unit."""
    concept_id: str
    version: int = 1
    representation_type: str = RepresentationType.SYMBOLIC.value
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    variable_roles: dict[str, Any] = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)
    applicability_conditions: dict[str, Any] = field(default_factory=dict)
    environmental_context: dict[str, Any] = field(default_factory=dict)
    training_evidence: list[dict[str, Any]] = field(default_factory=list)
    validation_evidence: list[dict[str, Any]] = field(default_factory=list)
    competence: dict[str, Any] = field(default_factory=dict)
    uncertainty: dict[str, Any] = field(default_factory=dict)
    computational_requirements: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    related_concepts: list[str] = field(default_factory=list)
    lifecycle_status: str = LifecycleStatus.DISCOVERED.value
    representation_config: dict[str, Any] = field(default_factory=dict)
    artifact_path: str = ""
    artifact_sha256: str = ""
    behavior_signature: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConceptRecord":
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: copy.deepcopy(v) for k, v in dict(data).items() if k in fields})

    def update_status(self, status: str | LifecycleStatus, reason: str = "",
                      evidence: Mapping[str, Any] | None = None) -> None:
        status_val = status.value if isinstance(status, LifecycleStatus) else str(status)
        old = self.lifecycle_status
        self.lifecycle_status = status_val
        self.updated_at = time.time()
        self.history.append({
            "at": self.updated_at, "from": old, "to": status_val,
            "reason": str(reason), "evidence": copy.deepcopy(dict(evidence or {})),
        })

    def record_dict_update(self, **updates: Any) -> None:
        for key, value in updates.items():
            if hasattr(self, key):
                setattr(self, key, copy.deepcopy(value))
        self.updated_at = time.time()


class BaseConcept:
    """Common executable interface for symbolic/neural/hybrid/compositional concepts."""
    representation_type: str = RepresentationType.SYMBOLIC.value

    def __init__(self, *, input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
                 concept_id: str | None = None,
                 variable_roles: Mapping[str, Any] | None = None,
                 dependencies: Sequence[str] = (),
                 metadata: Mapping[str, Any] | None = None,
                 **kwargs: Any):
        self.computational_requirements = copy.deepcopy(dict(kwargs.get(
            "computational_requirements", {}) or {}))
        self.concept_id = concept_id or generate_concept_id(
            self.representation_type[:3].lower())
        self.input_schema = copy.deepcopy(dict(input_schema))
        self.output_schema = copy.deepcopy(dict(output_schema))
        self.output_vars = list(self.output_schema.keys())
        self.variable_roles = copy.deepcopy(dict(variable_roles or {}))
        self.dependencies = [str(d) for d in dependencies]
        self.metadata = copy.deepcopy(dict(metadata or {}))
        self.loaded = True

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def validate_inputs(self, inputs: Mapping[str, Any]) -> bool:
        for name, spec in self.input_schema.items():
            if name not in inputs:
                return False
            val = inputs[name]
            if spec.get("kind") == "categorical":
                values = spec.get("values", [0, 1, 2, 3])
                if isinstance(val, bool) or val not in values:
                    return False
            elif spec.get("kind") == "continuous":
                try:
                    v = float(val)
                except Exception:
                    return False
                lo, hi = spec.get("lower"), spec.get("upper")
                if lo is not None and v < float(lo) - 1e-9:
                    return False
                if hi is not None and v > float(hi) + 1e-9:
                    return False
        return True

    def predict_batch(self, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [self.predict(row) for row in rows]

    def behavior_signature(self, probes: Sequence[Mapping[str, Any]] | None = None,
                           n_probes: int = 32) -> str:
        from seedcode.meshconcept.m5.representation_selector import canonical_probes
        chosen = list(probes or canonical_probes(self.input_schema, n=n_probes))
        values = []
        for row in chosen:
            try:
                pred = self.predict(row)
                values.append([pred.get(k) for k in self.output_vars])
            except Exception:
                values.append([None])
        return hashlib.sha256(canonical_json(values).encode("utf-8")).hexdigest()

    def manifest_fields(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id, "representation_type": self.representation_type,
            "input_schema": copy.deepcopy(self.input_schema),
            "output_schema": copy.deepcopy(self.output_schema),
            "variable_roles": copy.deepcopy(self.variable_roles),
            "dependencies": list(self.dependencies),
            "metadata": copy.deepcopy(self.metadata),
        }

    def save(self, directory: str | Path) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "cpu",
             registry=None) -> "BaseConcept":
        raise NotImplementedError

    def computational_profile(self) -> dict[str, Any]:
        return {"inference_time_ms": self.inference_latency_ms(),
                "parameters": 0, "storage_bytes": 0}

    def inference_latency_ms(self, n: int = 8) -> float:
        from seedcode.meshconcept.m5.representation_selector import canonical_probes
        probes = canonical_probes(self.input_schema, n=n)
        if not probes:
            return 0.0
        start = time.perf_counter()
        for _ in range(max(1, n)):
            for row in probes[:min(len(probes), 4)]:
                try:
                    self.predict(row)
                except Exception:
                    pass
        return 1000.0 * (time.perf_counter() - start) / max(1, n * 4)


def compute_artifact_sha256(path: str | Path) -> str:
    path = Path(path)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    if path.exists():
        for item in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(item.relative_to(path)).replace("\\", "/").encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def schema_from_environment(environment: str, variable_names: Sequence[str]) -> tuple[dict, dict]:
    names = list(variable_names)
    if environment in ("categorical", "m5_compositional"):
        schema = {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}
        return schema, schema
    if environment == "numerical":
        schema = {}
        for n in names:
            if n.startswith("x"):
                schema[n] = {"kind": "continuous", "lower": -2.0, "upper": 2.0}
            else:
                schema[n] = {"kind": "continuous", "lower": None, "upper": None}
        return schema, schema
    if environment == "physics":
        schema = {}
        for n in names:
            if n == "x0":
                schema[n] = {"kind": "continuous", "lower": -12.0, "upper": 12.0}
            elif n == "x1":
                schema[n] = {"kind": "continuous", "lower": -6.0, "upper": 6.0}
            else:
                schema[n] = {"kind": "continuous", "lower": None, "upper": None}
        return schema, schema
    return {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}, \
           {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}
