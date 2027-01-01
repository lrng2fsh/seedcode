"""Context-aware scientific memory separating general, contextual, episodic, hypothetical and
rejected knowledge to prevent negative transfer observed in M4."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m21.common import atomic_write_json, read_json
from seedcode.meshconcept.m4.evidence import EvidenceError, EvidenceStore
from seedcode.meshconcept.m4.observation import Observation, EnvironmentDescription


class MemoryType(str, Enum):
    GENERAL = "GENERAL"
    CONTEXT_SPECIFIC = "CONTEXT_SPECIFIC"
    EPISODIC = "EPISODIC"
    HYPOTHETICAL = "HYPOTHETICAL"
    REJECTED = "REJECTED"


def extract_context(description: EnvironmentDescription,
                    observations: Sequence[Observation],
                    *, variables: Sequence[str] | None = None) -> dict[str, Any]:
    """Public, hidden-free context signature used for compatibility assessment."""
    names = list(variables or description.variable_names())
    var_schema = {}
    for name in names:
        try:
            spec = description.variable(name)
            var_schema[name] = {"kind": spec.get("kind"),
                                "values": spec.get("values"),
                                "lower": spec.get("lower"), "upper": spec.get("upper")}
        except Exception:
            var_schema[name] = {"kind": "unknown"}
    stats: dict[str, Any] = {}
    for name in names:
        vals = [o.variables[name] for o in observations if name in o.variables]
        if not vals:
            continue
        if var_schema[name].get("kind") == "categorical":
            counts = {}
            for v in vals:
                key = str(v); counts[key] = counts.get(key, 0) + 1
            total = max(1, len(vals))
            stats[name] = {"kind": "categorical",
                           "distribution": {k: v / total for k, v in sorted(counts.items())},
                           "n": len(vals)}
        else:
            arr = np.asarray([float(v) for v in vals], dtype=np.float64)
            stats[name] = {"kind": "continuous", "mean": float(arr.mean()),
                           "std": float(arr.std()), "min": float(arr.min()),
                           "max": float(arr.max()), "n": len(vals)}
    # Public observational dependence structure (pairwise association) derived only
    # from externally observed variables; it never inspects hidden scenario specs.
    pairs: dict[str, float] = {}
    arrays: dict[str, np.ndarray] = {}
    for name in names:
        vals = [o.variables[name] for o in observations if name in o.variables]
        if len(vals) < 3:
            continue
        if var_schema[name].get("kind") == "categorical":
            arrays[name] = np.asarray([int(v) for v in vals], dtype=np.int64)
        else:
            arrays[name] = np.asarray([float(v) for v in vals], dtype=np.float64)
    def _nmi(x: np.ndarray, y: np.ndarray) -> float:
        ux, ix = np.unique(x, return_inverse=True)
        uy, iy = np.unique(y, return_inverse=True)
        joint = np.zeros((len(ux), len(uy)), dtype=np.float64)
        np.add.at(joint, (ix, iy), 1.0)
        joint /= max(1.0, float(joint.sum()))
        px = joint.sum(axis=1); py = joint.sum(axis=0)
        def _ent(p):
            p = p[p > 0]
            return float(-(p * np.log2(p)).sum()) if len(p) else 0.0
        hx, hy = _ent(px), _ent(py)
        denom = min(hx, hy)
        if denom <= 1e-9:
            return 0.0
        nz = joint > 0
        mi = float((joint[nz] * np.log2(joint[nz] /
                                        (px[:, None] @ py[None, :])[nz])).sum())
        return float(max(0.0, min(1.0, mi / denom)))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = arrays.get(a), arrays.get(b)
            if x is None or y is None or len(x) != len(y):
                continue
            if var_schema[a].get("kind") == "categorical" and \
                    var_schema[b].get("kind") == "categorical":
                value = _nmi(x, y)
            elif var_schema[a].get("kind") != "categorical" and \
                    var_schema[b].get("kind") != "categorical":
                sx, sy = float(np.std(x)), float(np.std(y))
                if sx <= 1e-9 or sy <= 1e-9:
                    value = 0.0
                else:
                    value = abs(float(np.mean((x - x.mean()) * (y - y.mean())) /
                                      (sx * sy)))
            else:
                continue
            pairs[f"{a}|{b}"] = value
    signature = {
        "environment": description.environment, "schema": description.schema,
        "variable_names": names, "variable_schema": var_schema,
        "stats": stats, "dependencies": pairs, "observations": len(observations),
        "intervention_fraction": (
            float(sum(1 for o in observations if o.intervention)) /
            max(1, len(observations))),
    }
    return signature


def context_similarity(source: Mapping[str, Any], target: Mapping[str, Any],
                       *, threshold: float = 0.72) -> dict[str, Any]:
    src = source or {}; tgt = target or {}
    if src.get("schema") != tgt.get("schema"):
        return {"compatible": False, "score": 0.0, "reason": "schema_mismatch"}
    src_vars = list(src.get("variable_names", []))
    tgt_vars = list(tgt.get("variable_names", []))
    if sorted(src_vars) != sorted(tgt_vars):
        return {"compatible": False, "score": 0.0, "reason": "variable_schema_mismatch"}
    similarities = []
    for name in tgt_vars:
        s = (src.get("stats") or {}).get(name)
        t = (tgt.get("stats") or {}).get(name)
        if not s or not t:
            continue
        if s.get("kind") == "categorical" and t.get("kind") == "categorical":
            keys = set(s.get("distribution", {})) | set(t.get("distribution", {}))
            tv = 0.5 * sum(abs(float(s["distribution"].get(k, 0)) -
                               float(t["distribution"].get(k, 0))) for k in keys)
            similarities.append(max(0.0, 1.0 - tv))
        elif s.get("kind") == "continuous" and t.get("kind") == "continuous":
            scale = max(1e-6, abs(float(s.get("std", 0.0))) + abs(float(t.get("std", 0.0))))
            diff = abs(float(s.get("mean", 0.0)) - float(t.get("mean", 0.0))) / scale
            similarities.append(float(np.exp(-diff)))
    marginal_score = float(np.mean(similarities)) if similarities else None
    src_dep = src.get("dependencies") or {}
    tgt_dep = tgt.get("dependencies") or {}
    dependency_score = None
    if src_dep and tgt_dep:
        def _top(dep: Mapping[str, Any], k: int = 3) -> list[tuple[str, float]]:
            items = sorted(((str(key), float(val)) for key, val in dep.items()),
                           key=lambda kv: (-kv[1], kv[0]))[:k]
            if not items:
                return []
            top_val = max(items[0][1], 1e-9)
            return [(key, max(0.0, val) / top_val) for key, val in items
                    if float(val) > 1e-9]
        src_top = _top(src_dep); tgt_top = _top(tgt_dep)
        if src_top and tgt_top:
            src_map = dict(src_top); tgt_map = dict(tgt_top)
            common = set(src_map) & set(tgt_map)
            union = set(src_map) | set(tgt_map)
            jaccard = (sum(min(src_map[k], tgt_map[k]) for k in common) /
                       max(1e-9, sum(max(src_map.get(k, 0.0), tgt_map.get(k, 0.0))
                                     for k in union)))
            top1_match = src_top[0][0] == tgt_top[0][0]
            # A shared strongest public dependence pair is strong evidence of context
            # compatibility; otherwise only residual overlap counts.
            dependency_score = float(min(1.0, (0.75 if top1_match else 0.0) +
                                         0.25 * jaccard))
    if dependency_score is not None and marginal_score is not None:
        # Prefer observed dependence structure because marginal distributions can be
        # nearly identical across very different scenarios (e.g. uniform categorical
        # inputs) while relation structure differs.
        score = 0.35 * marginal_score + 0.65 * dependency_score
        score_reason_parts = {"marginal": marginal_score,
                              "dependence": dependency_score}
    elif dependency_score is not None:
        score = dependency_score
        score_reason_parts = {"marginal": None, "dependence": dependency_score}
    else:
        score = float(marginal_score or 0.0)
        score_reason_parts = {"marginal": marginal_score,
                              "dependence": None}
    compatible = score >= float(threshold)
    reason = "compatible" if compatible else "distribution_or_context_shift"
    return {"compatible": bool(compatible), "score": score, "reason": reason,
            "variable_overlap": True, "components": score_reason_parts}


@dataclass
class ContextRecord:
    record_id: str
    memory_type: str
    environment: str
    schema: str
    hypothesis_spec: dict[str, Any] | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    applicability_conditions: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    lifecycle_status: str = "PROPOSED"
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    supports: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextRecord":
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: copy.deepcopy(v) for k, v in dict(data).items() if k in fields})


class ContextAwareMemory:
    SCHEMA_VERSION = "meshconcept-m5-context-memory-v1"

    def __init__(self, path: str | Path | None = None, *,
                 compatibility_threshold: float = 0.72,
                 observation_compatibility_threshold: float = 0.93):
        self.path = Path(path) if path is not None else None
        self.compatibility_threshold = float(compatibility_threshold)
        self.observation_compatibility_threshold = float(
            observation_compatibility_threshold)
        self.records: dict[str, ContextRecord] = {}
        self._record_seq = 0
        self.audit_trail: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            self.load()

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            return
        atomic_write_json(target, {
            "schema_version": self.SCHEMA_VERSION, "record_seq": self._record_seq,
            "records": {k: v.to_dict() for k, v in self.records.items()},
            "audit_trail": self.audit_trail,
        })

    def load(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None or not target.exists():
            return
        data = read_json(target)
        if data.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported M5 context-memory schema")
        self.records = {str(k): ContextRecord.from_dict(v)
                        for k, v in (data.get("records") or {}).items()}
        self._record_seq = int(data.get("record_seq", len(self.records)))
        self.audit_trail = list(data.get("audit_trail", []))

    def _next_id(self) -> str:
        self._record_seq += 1
        return f"m5ctx{self._record_seq:05d}"

    def store_hypothesis(self, *, environment: str, schema: str,
                         hypothesis_spec: Mapping[str, Any], context: Mapping[str, Any],
                         memory_type: str = MemoryType.GENERAL.value,
                         applicability: Mapping[str, Any] | None = None,
                         provenance: Mapping[str, Any] | None = None,
                         lifecycle_status: str = "VALIDATED") -> ContextRecord:
        r = ContextRecord(
            record_id=self._next_id(), memory_type=str(memory_type),
            environment=str(environment), schema=str(schema),
            hypothesis_spec=copy.deepcopy(dict(hypothesis_spec)),
            context=copy.deepcopy(dict(context)),
            applicability_conditions=copy.deepcopy(dict(applicability or {})),
            provenance=copy.deepcopy(dict(provenance or {})),
            lifecycle_status=str(lifecycle_status))
        self.records[r.record_id] = r
        self.audit_trail.append({"action": "store_hypothesis", "record_id": r.record_id,
                                 "memory_type": r.memory_type,
                                 "at": time.time()})
        self.save(); return r

    def store_observations(self, *, environment: str, schema: str,
                           observations: Sequence[Observation],
                           context: Mapping[str, Any],
                           memory_type: str = MemoryType.EPISODIC.value,
                           provenance: Mapping[str, Any] | None = None,
                           context_specific: bool = True
                           ) -> ContextRecord:
        # External-only evidence invariant is reused from M4 EvidenceStore.
        store = EvidenceStore()
        for obs in observations:
            if obs.source != "external":
                raise EvidenceError("context memory accepts external observations only")
            store.add_observation(obs)
        r = ContextRecord(
            record_id=self._next_id(), memory_type=str(memory_type),
            environment=str(environment), schema=str(schema),
            observations=[o.to_dict() for o in observations],
            context=copy.deepcopy(dict(context)),
            provenance=copy.deepcopy(dict(provenance or {})),
            lifecycle_status="VALIDATED",
            applicability_conditions={"context_specific": bool(context_specific)})
        self.records[r.record_id] = r
        self.audit_trail.append({"action": "store_observations",
                                 "record_id": r.record_id,
                                 "memory_type": r.memory_type,
                                 "observations": len(observations), "at": time.time()})
        self.save(); return r

    def record_rejection(self, *, environment: str, schema: str,
                         hypothesis_spec: Mapping[str, Any], context: Mapping[str, Any],
                         reason: str, evidence: Mapping[str, Any] | None = None
                         ) -> ContextRecord:
        r = ContextRecord(
            record_id=self._next_id(),
            memory_type=MemoryType.REJECTED.value,
            environment=str(environment), schema=str(schema),
            hypothesis_spec=copy.deepcopy(dict(hypothesis_spec)),
            context=copy.deepcopy(dict(context)),
            lifecycle_status="REJECTED",
            contradictions=[{"at": time.time(), "reason": str(reason),
                             "evidence": copy.deepcopy(dict(evidence or {}))}])
        self.records[r.record_id] = r
        self.audit_trail.append({"action": "record_rejection", "record_id": r.record_id,
                                 "reason": str(reason), "at": time.time()})
        self.save(); return r

    def record_contradiction(self, record_id: str, *, reason: str,
                             evidence: Mapping[str, Any] | None = None) -> ContextRecord:
        record = self.records[record_id]
        record.contradictions.append({"at": time.time(), "reason": str(reason),
                                      "evidence": copy.deepcopy(dict(evidence or {}))})
        record.lifecycle_status = "REVISED"
        record.updated_at = time.time()
        self.audit_trail.append({"action": "contradiction", "record_id": record_id,
                                 "reason": str(reason), "at": time.time()})
        self.save(); return record

    def assess_compatibility(self, record: ContextRecord,
                             query_context: Mapping[str, Any]
                             ) -> dict[str, Any]:
        threshold = self.compatibility_threshold
        if record.memory_type in (MemoryType.CONTEXT_SPECIFIC.value,
                                  MemoryType.EPISODIC.value):
            threshold = max(threshold, self.observation_compatibility_threshold)
        sim = context_similarity(record.context, query_context,
                                 threshold=threshold)
        if record.memory_type == MemoryType.GENERAL.value or \
                record.memory_type == MemoryType.HYPOTHETICAL.value:
            # General executable knowledge is reusable across compatible schemas AND
            # compatible public context/dependence structure.
            schema_ok = (record.schema == query_context.get("schema") and
                         sorted(record.context.get("variable_names", [])) ==
                         sorted(query_context.get("variable_names", [])))
            conditions = record.applicability_conditions or {}
            condition_ok = True
            for key, expected in conditions.items():
                if key in query_context and query_context[key] != expected:
                    condition_ok = False; break
            compatible = bool(schema_ok and condition_ok and sim["compatible"])
            return {"compatible": compatible, "score": sim["score"],
                    "reason": "general_schema_compatible" if compatible else
                    ("context_shift" if schema_ok and condition_ok else sim["reason"]),
                    "components": sim.get("components", {})}
        if record.memory_type == MemoryType.REJECTED.value:
            return {"compatible": False, "score": sim["score"],
                    "reason": "rejected_knowledge"}
        # Episodic/context-specific observations require distribution compatibility.
        return sim

    def retrieve_hypotheses(self, *, query_context: Mapping[str, Any],
                            include_hypothetical: bool = False
                            ) -> list[tuple[ContextRecord, dict[str, Any]]]:
        out = []
        for record in self.records.values():
            if record.memory_type == MemoryType.REJECTED.value:
                continue
            if record.memory_type == MemoryType.HYPOTHETICAL.value and \
                    not include_hypothetical:
                continue
            if record.hypothesis_spec is None:
                continue
            compat = self.assess_compatibility(record, query_context)
            if compat["compatible"]:
                out.append((record, copy.deepcopy(record.hypothesis_spec)))
        return out

    def retrieve_observations(self, *, query_context: Mapping[str, Any],
                              unfiltered: bool = False,
                              max_records: int = 20) -> tuple[list[Observation], list[dict]]:
        observations: list[Observation] = []
        decisions: list[dict] = []
        for record in self.records.values():
            if not record.observations:
                continue
            compat = ({"compatible": True, "score": 1.0,
                       "reason": "unfiltered_memory_requested"}
                      if unfiltered else self.assess_compatibility(record, query_context))
            decisions.append({"record_id": record.record_id,
                              "memory_type": record.memory_type,
                              "compatible": bool(compat["compatible"]),
                              "score": float(compat["score"]),
                              "reason": compat["reason"]})
            if compat["compatible"] and len(observations) < max_records:
                for item in record.observations:
                    obs = Observation.from_dict(item)
                    if obs.source != "external":
                        continue
                    observations.append(obs)
                    if len(observations) >= max_records:
                        break
        return observations, decisions

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for record in self.records.values():
            counts[record.memory_type] = counts.get(record.memory_type, 0) + 1
        return {
            "total_records": len(self.records),
            "type_counts": counts,
            "contradictions_recorded": int(sum(len(r.contradictions)
                                               for r in self.records.values())),
            "rejected_preserved": int(counts.get(MemoryType.REJECTED.value, 0)),
            "audit_events": len(self.audit_trail),
        }
