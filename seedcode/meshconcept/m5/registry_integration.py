"""Persistent heterogeneous concept registry supporting symbolic/neural/hybrid/compositional
concepts, lifecycle metadata, lazy loading, duplicate detection and snapshots."""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m21.common import atomic_write_json, read_json
from seedcode.meshconcept.m5.concept_interface import (
    ACTIVE_STATUSES, BaseConcept, ConceptRecord, LifecycleStatus, RepresentationType,
    USABLE_STATUSES, compute_artifact_sha256, generate_concept_id,
)
from seedcode.meshconcept.m5.compositional_concept import CompositionalConcept
from seedcode.meshconcept.m5.hybrid_concept import HybridConcept
from seedcode.meshconcept.m5.neural_concept import NeuralConcept
from seedcode.meshconcept.m5.representation_selector import (
    canonical_probes, evaluate_concept_on_rows,
)
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept


def load_concept_artifact(record: ConceptRecord, *, device: str = "cpu", registry=None
                          ) -> BaseConcept:
    path = Path(record.artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"concept artifact not found: {path}")
    rep = record.representation_type
    if rep == RepresentationType.SYMBOLIC.value:
        return SymbolicConcept.load(path, device=device)
    if rep == RepresentationType.NEURAL.value:
        return NeuralConcept.load(path, device=device)
    if rep == RepresentationType.HYBRID.value:
        return HybridConcept.load(path, device=device)
    if rep == RepresentationType.COMPOSITIONAL.value:
        return CompositionalConcept.load(path, device=device, registry=registry)
    raise ValueError(f"unknown representation type: {rep}")


class UnifiedConceptRegistry:
    SCHEMA_VERSION = "meshconcept-m5-registry-v1"

    def __init__(self, root: str | Path, *, device: str = "cpu"):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.device = str(device)
        self.path = self.root / "registry.json"
        self.records: dict[str, ConceptRecord] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self._loaded: dict[str, BaseConcept] = {}
        self._load_cache: dict[str, ConceptRecord] = {}
        self.registration_events: list[dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        data = read_json(self.path)
        if data.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported M5 registry schema")
        self.records = {str(k): ConceptRecord.from_dict(v)
                        for k, v in (data.get("records") or {}).items()}
        self.snapshots = copy.deepcopy(data.get("snapshots", {}))
        self.registration_events = list(data.get("registration_events", []))

    def save(self) -> None:
        atomic_write_json(self.path, {
            "schema_version": self.SCHEMA_VERSION,
            "records": {k: v.to_dict() for k, v in self.records.items()},
            "snapshots": copy.deepcopy(self.snapshots),
            "registration_events": list(self.registration_events),
        })

    # ------------------------------------------------------------------ create/register
    def make_record(self, concept: BaseConcept, *, lifecycle_status: str = "CANDIDATE",
                    variable_roles: Mapping[str, Any] | None = None,
                    applicability_conditions: Mapping[str, Any] | None = None,
                    environmental_context: Mapping[str, Any] | None = None,
                    training_evidence: Sequence[Mapping[str, Any]] = (),
                    validation_evidence: Sequence[Mapping[str, Any]] = (),
                    competence: Mapping[str, Any] | None = None,
                    uncertainty: Mapping[str, Any] | None = None,
                    computational_requirements: Mapping[str, Any] | None = None,
                    provenance: Mapping[str, Any] | None = None,
                    related_concepts: Sequence[str] = (),
                    version: int = 1,
                    concept_id: str | None = None) -> ConceptRecord:
        cid = concept_id or concept.concept_id or generate_concept_id()
        concept.concept_id = cid
        comp = dict(computational_requirements or {})
        if not comp:
            try:
                comp = concept.computational_profile()
            except Exception:
                comp = {}
        return ConceptRecord(
            concept_id=cid, version=int(version),
            representation_type=concept.representation_type,
            input_schema=copy.deepcopy(concept.input_schema),
            output_schema=copy.deepcopy(concept.output_schema),
            variable_roles=copy.deepcopy(dict(variable_roles or concept.variable_roles)),
            dependencies=list(concept.dependencies),
            applicability_conditions=copy.deepcopy(dict(applicability_conditions or {})),
            environmental_context=copy.deepcopy(dict(environmental_context or {})),
            training_evidence=[dict(x) for x in training_evidence],
            validation_evidence=[dict(x) for x in validation_evidence],
            competence=copy.deepcopy(dict(competence or {})),
            uncertainty=copy.deepcopy(dict(uncertainty or {})),
            computational_requirements=comp,
            provenance=copy.deepcopy(dict(provenance or {})),
            related_concepts=[str(x) for x in related_concepts],
            lifecycle_status=str(lifecycle_status),
            representation_config={
                "expression_kind": getattr(concept, "expression_kind", None),
                "task_type": getattr(concept, "task_type", None),
                "hidden_dim": getattr(concept, "hidden_dim", None),
            },
            history=[{"at": time.time(), "from": None, "to": str(lifecycle_status),
                      "reason": "created"}] if str(lifecycle_status) == "DISCOVERED"
            else [])

    def register(self, concept: BaseConcept, record: ConceptRecord | None = None, *,
                 lifecycle_status: str | None = None, store_artifact: bool = True
                 ) -> ConceptRecord:
        rec = record or self.make_record(concept)
        if not rec.concept_id:
            rec.concept_id = concept.concept_id or generate_concept_id()
        concept.concept_id = rec.concept_id
        if lifecycle_status is not None:
            rec.update_status(lifecycle_status, reason="registration")
        elif rec.lifecycle_status == "CANDIDATE":
            rec.update_status("ACTIVE", reason="registered")
        if store_artifact:
            if not rec.artifact_path:
                art_dir = self.root / "concepts" / rec.concept_id / f"v{rec.version}"
                info = concept.save(art_dir)
                rec.artifact_path = str(art_dir)
                rec.artifact_sha256 = str(info.get("artifact_sha256", ""))
            else:
                rec.artifact_sha256 = compute_artifact_sha256(rec.artifact_path)
        rec.behavior_signature = concept.behavior_signature()
        rec.updated_at = time.time()
        self.records[rec.concept_id] = rec
        self._loaded[rec.concept_id] = concept
        self._load_cache[rec.concept_id] = rec
        self.registration_events.append({
            "at": time.time(), "concept_id": rec.concept_id, "version": rec.version,
            "representation_type": rec.representation_type,
            "status": rec.lifecycle_status, "artifact_sha256": rec.artifact_sha256,
        })
        self.save()
        return rec

    def update_record(self, record: ConceptRecord, *, new_concept: BaseConcept | None = None
                      ) -> ConceptRecord:
        if new_concept is not None:
            art_dir = self.root / "concepts" / record.concept_id / f"v{record.version}"
            info = new_concept.save(art_dir)
            record.artifact_path = str(art_dir)
            record.artifact_sha256 = str(info.get("artifact_sha256", ""))
            record.behavior_signature = new_concept.behavior_signature()
            self._loaded[record.concept_id] = new_concept
        record.updated_at = time.time()
        self.records[record.concept_id] = record
        self.save()
        return record

    def set_status(self, concept_id: str, status: str | LifecycleStatus, *,
                   reason: str = "", evidence: Mapping[str, Any] | None = None
                   ) -> ConceptRecord:
        rec = self.records[concept_id]
        rec.update_status(status, reason=reason, evidence=evidence)
        self.save()
        return rec

    # ------------------------------------------------------------------ access / lazy load
    def get_record(self, concept_id: str) -> ConceptRecord:
        if concept_id not in self.records:
            raise KeyError(concept_id)
        return self.records[concept_id]

    def get_concept(self, concept_id: str, *, device: str | None = None) -> BaseConcept:
        rec = self.get_record(concept_id)
        if rec.lifecycle_status in (LifecycleStatus.QUARANTINED.value,
                                    LifecycleStatus.REJECTED.value,
                                    LifecycleStatus.DEPRECATED.value):
            raise RuntimeError(f"concept {concept_id} is not usable: {rec.lifecycle_status}")
        if concept_id in self._loaded and device is None:
            return self._loaded[concept_id]
        concept = load_concept_artifact(rec, device=device or self.device, registry=self)
        self._loaded[concept_id] = concept
        return concept

    def load_concept_any_status(self, concept_id: str, *, device: str | None = None
                                ) -> BaseConcept:
        rec = self.get_record(concept_id)
        if concept_id in self._loaded and device is None:
            return self._loaded[concept_id]
        concept = load_concept_artifact(rec, device=device or self.device, registry=self)
        self._loaded[concept_id] = concept
        return concept

    def records_list(self, *, status: str | None = None, usable_only: bool = False
                     ) -> list[ConceptRecord]:
        out = []
        for rec in self.records.values():
            if status is not None and rec.lifecycle_status != status:
                continue
            if usable_only and rec.lifecycle_status not in USABLE_STATUSES:
                continue
            out.append(rec)
        return sorted(out, key=lambda r: (r.created_at, r.concept_id))

    def active_records(self) -> list[ConceptRecord]:
        return [r for r in self.records.values()
                if r.lifecycle_status == LifecycleStatus.ACTIVE.value]

    def loaded_count(self) -> int:
        return len(self._loaded)

    def clear_loaded_cache(self) -> None:
        self._loaded.clear()

    # ------------------------------------------------------------------ duplicate detection
    def find_duplicate(self, concept: BaseConcept, *, output_var: str | None = None,
                       probes: Sequence[Mapping[str, Any]] | None = None,
                       accuracy_tolerance: float = 0.02) -> dict[str, Any]:
        out_var = str(output_var or concept.output_vars[0])
        probe_actions = list(probes or canonical_probes(concept.input_schema, n=32))
        new_rows = []
        for action in probe_actions:
            try:
                pred = concept.predict(action)
                row = dict(action); row[out_var] = pred.get(out_var)
                new_rows.append(row)
            except Exception:
                continue
        if not new_rows:
            return {"duplicate": False, "existing_id": None, "reason": "no_probes"}
        best = None
        for rec in self.records.values():
            if rec.lifecycle_status not in USABLE_STATUSES:
                continue
            if rec.output_schema.keys() != concept.output_schema.keys():
                continue
            if sorted(rec.input_schema.keys()) != sorted(concept.input_schema.keys()):
                continue
            if rec.representation_type == RepresentationType.COMPOSITIONAL.value and \
                    rec.dependencies:
                pass
            try:
                existing = self.get_concept(rec.concept_id)
            except Exception:
                continue
            metrics = evaluate_concept_on_rows(existing, new_rows, output_var=out_var)
            if metrics["success"] and metrics["accuracy"] >= 1.0 - accuracy_tolerance:
                score = metrics["accuracy"]
                if best is None or score > best[0]:
                    best = (score, rec.concept_id, metrics)
            elif metrics["n"] > 0 and not metrics["categorical"] and \
                    metrics["rmse"] <= max(0.05, 0.03 * metrics["rmse"] + 0.05):
                if best is None:
                    best = (1.0 / (1.0 + metrics["rmse"]), rec.concept_id, metrics)
        if best is not None:
            return {"duplicate": True, "existing_id": best[1], "score": float(best[0]),
                    "metrics": {"accuracy": best[2]["accuracy"], "rmse": best[2]["rmse"]},
                    "reason": "behaviorally_equivalent_active_concept"}
        return {"duplicate": False, "existing_id": None, "reason": "no_equivalent_concept"}

    # ------------------------------------------------------------------ snapshots / rollback
    def snapshot(self, label: str) -> dict[str, Any]:
        snap = {"label": str(label), "at": time.time(),
                "records": {k: v.to_dict() for k, v in self.records.items()}}
        self.snapshots[str(label)] = snap
        self.save()
        return snap

    def restore_snapshot(self, label: str, *, preserve_records: Sequence[str] = ()
                         ) -> dict[str, Any]:
        if label not in self.snapshots:
            raise KeyError(f"unknown snapshot: {label}")
        snap = self.snapshots[label]
        preserved = {cid: self.records[cid].to_dict() for cid in preserve_records
                     if cid in self.records}
        self.records = {str(k): ConceptRecord.from_dict(v)
                        for k, v in (snap.get("records") or {}).items()}
        for cid, data in preserved.items():
            self.records[cid] = ConceptRecord.from_dict(data)
        self._loaded.clear()
        self.save()
        self.registration_events.append({"at": time.time(), "action": "restore_snapshot",
                                         "snapshot": label,
                                         "preserved": list(preserve_records)})
        self.save()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        rep_counts: dict[str, int] = {}
        for rec in self.records.values():
            counts[rec.lifecycle_status] = counts.get(rec.lifecycle_status, 0) + 1
            rep_counts[rec.representation_type] = rep_counts.get(
                rec.representation_type, 0) + 1
        storage = 0
        for rec in self.records.values():
            if rec.artifact_path and Path(rec.artifact_path).exists():
                p = Path(rec.artifact_path)
                storage += sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) \
                    if p.is_dir() else p.stat().st_size
        return {
            "total_concepts": len(self.records),
            "active_concepts": len([r for r in self.records.values()
                                    if r.lifecycle_status == "ACTIVE"]),
            "lifecycle_counts": counts, "representation_counts": rep_counts,
            "storage_bytes": int(storage), "loaded_concepts": self.loaded_count(),
            "snapshots": sorted(self.snapshots.keys()),
            "registration_events": len(self.registration_events),
        }
