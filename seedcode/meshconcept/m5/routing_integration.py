"""Routing descriptors and unified retrieval for newly acquired heterogeneous concepts.

Extends M3 routing to newly acquired concepts through automatically generated
descriptors (no manual concept-to-task mapping).  M3 frozen reference concepts can be
bridged into the same descriptor index via :class:`M3RouterBridge`.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, ConceptRecord, LifecycleStatus, RepresentationType, USABLE_STATUSES,
)
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.representation_selector import canonical_probes


@dataclass
class RoutingDescriptor:
    concept_id: str
    representation_type: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    variable_roles: dict[str, Any]
    applicability_conditions: dict[str, Any]
    environmental_context: dict[str, Any]
    dependencies: list[str]
    behavior_signature: str
    embedding: list[float]
    capability_tags: list[str]
    descriptor_build_seconds: float = 0.0
    lifecycle_status: str = "ACTIVE"

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)


class UnifiedRouter:
    def __init__(self, registry: UnifiedConceptRegistry, *, embedding_dim: int = 32):
        self.registry = registry
        self.embedding_dim = int(embedding_dim)
        self.descriptors: dict[str, RoutingDescriptor] = {}
        self._behavior_cache: dict[str, list[dict[str, Any]]] = {}
        self.index_build_seconds = 0.0
        self.total_route_seconds = 0.0
        self.route_calls = 0
        self.registration_costs: list[dict[str, Any]] = []
        self.quarantined_seen: list[str] = []

    def _embedding_for(self, record: ConceptRecord, behavior_rows: list[dict[str, Any]],
                       tags: list[str]) -> list[float]:
        # Deterministic embedding from hashed schema/behavior/capability features; acts as
        # a lightweight learned/descriptor embedding usable by nearest-neighbour retrieval.
        text = "|".join(sorted(tags) + [record.representation_type,
                                        ",".join(sorted(record.input_schema.keys())),
                                        ",".join(sorted(record.output_schema.keys())),
                                        record.behavior_signature])
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        dim = self.embedding_dim
        vals = []
        for i in range(dim):
            b = digest[i % len(digest)] / 255.0
            vals.append(float(b * 2.0 - 1.0))
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]

    def build_descriptor(self, record: ConceptRecord) -> RoutingDescriptor:
        started = time.perf_counter()
        concept = None
        try:
            concept = self.registry.load_concept_any_status(record.concept_id)
        except Exception:
            concept = None
        probes = canonical_probes(record.input_schema, n=16)
        behavior_rows = []
        if concept is not None:
            for probe in probes:
                try:
                    pred = concept.predict(probe)
                    behavior_rows.append({"input": dict(probe), "output": dict(pred)})
                except Exception:
                    pass
        tags = [record.representation_type]
        for role in record.variable_roles.values():
            if isinstance(role, str):
                tags.append(role)
        tags.extend(sorted(record.input_schema.keys()))
        tags.extend(sorted(record.output_schema.keys()))
        if record.dependencies:
            tags.append("dependency:" + ",".join(sorted(record.dependencies)))
        sig = record.behavior_signature or hashlib.sha256(
            str(behavior_rows).encode("utf-8")).hexdigest()
        descriptor = RoutingDescriptor(
            concept_id=record.concept_id,
            representation_type=record.representation_type,
            input_schema=copy.deepcopy(record.input_schema),
            output_schema=copy.deepcopy(record.output_schema),
            variable_roles=copy.deepcopy(record.variable_roles),
            applicability_conditions=copy.deepcopy(record.applicability_conditions),
            environmental_context=copy.deepcopy(record.environmental_context),
            dependencies=list(record.dependencies), behavior_signature=sig,
            embedding=self._embedding_for(record, behavior_rows, tags),
            capability_tags=sorted(set(str(t) for t in tags)),
            descriptor_build_seconds=float(time.perf_counter() - started),
            lifecycle_status=record.lifecycle_status)
        self._behavior_cache[record.concept_id] = behavior_rows
        return descriptor

    def register(self, record_or_id: ConceptRecord | str) -> RoutingDescriptor:
        record = self.registry.get_record(record_or_id) if isinstance(record_or_id, str) \
            else record_or_id
        started = time.perf_counter()
        descriptor = self.build_descriptor(record)
        self.descriptors[record.concept_id] = descriptor
        elapsed = time.perf_counter() - started
        self.index_build_seconds += elapsed
        self.registration_costs.append({
            "concept_id": record.concept_id, "total_seconds": float(elapsed),
            "descriptor_seconds": float(descriptor.descriptor_build_seconds),
            "embedding_seconds": 0.0, "index_update_seconds": float(
                max(0.0, elapsed - descriptor.descriptor_build_seconds)),
            "lazy_loaded": record.concept_id in self.registry._loaded,
        })
        return descriptor

    def rebuild_index(self, *, usable_only: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        self.descriptors.clear()
        count = 0
        for rec in self.registry.records_list():
            if usable_only and rec.lifecycle_status not in USABLE_STATUSES:
                continue
            self.register(rec); count += 1
        self.index_build_seconds += time.perf_counter() - started
        return {"indexed": count, "total_seconds": float(time.perf_counter() - started)}

    def refresh_status(self) -> None:
        for cid, desc in list(self.descriptors.items()):
            rec = self.registry.get_record(cid)
            desc.lifecycle_status = rec.lifecycle_status
            if rec.lifecycle_status in (LifecycleStatus.QUARANTINED.value,
                                        LifecycleStatus.REJECTED.value,
                                        LifecycleStatus.DEPRECATED.value):
                self.quarantined_seen.append(cid)

    def _applicability_ok(self, desc: RoutingDescriptor, query: Mapping[str, Any]) -> bool:
        expected = desc.applicability_conditions or {}
        context = query.get("context") or {}
        for key, value in expected.items():
            if key == "context_specific":
                continue
            if key in context and context[key] != value:
                return False
            if key in query and query[key] != value:
                return False
        # Optional context similarity check if context signature supplied.
        if query.get("context_signature") and desc.environmental_context:
            from seedcode.meshconcept.m5.context_memory import context_similarity
            sim = context_similarity(desc.environmental_context,
                                     query["context_signature"])
            if not sim["compatible"]:
                # Applicability mismatch only if context explicitly required, otherwise
                # score penalty; general concepts remain usable across compatible schema.
                if query.get("require_context_match", False):
                    return False
        return True

    def _schema_fit(self, desc: RoutingDescriptor, query: Mapping[str, Any]) -> float:
        target = query.get("target_output")
        inputs = list(query.get("input_variables") or [])
        out_names = list(desc.output_schema.keys())
        in_names = list(desc.input_schema.keys())
        if target is not None:
            if str(target) not in out_names:
                return -1.0
            out_score = 1.0
        else:
            out_score = 0.5
        if inputs:
            if set(inputs) == set(in_names):
                in_score = 1.0
            elif set(inputs).issubset(set(in_names)):
                in_score = 0.75
            elif set(inputs).issuperset(set(in_names)) and \
                    query.get("allow_extra_inputs", False):
                in_score = 0.6
            else:
                return -1.0
        else:
            in_score = 0.5
        return 0.5 * out_score + 0.5 * in_score

    def _example_fit(self, cid: str, query: Mapping[str, Any]) -> float | None:
        examples = query.get("example_observations")
        if not examples:
            return None
        concept = self.registry.get_concept(cid)
        target = query.get("target_output") or next(iter(concept.output_schema.keys()))
        correct = 0; total = 0
        for row in examples:
            if target not in row:
                continue
            total += 1
            try:
                pred = concept.predict(row).get(target)
            except Exception:
                pred = None
            actual = row[target]
            if concept.output_schema.get(target, {}).get("kind") == "categorical":
                correct += int(pred == actual)
            else:
                try:
                    correct += int(abs(float(pred) - float(actual)) <= 0.1)
                except Exception:
                    pass
        return correct / total if total else None

    def route(self, query: Mapping[str, Any], *, top_k: int = 3,
              use_embedding: bool = True) -> dict[str, Any]:
        started = time.perf_counter(); self.route_calls += 1
        self.refresh_status()
        target = query.get("target_output")
        input_vars = list(query.get("input_variables") or [])
        query_text = "|".join(sorted(str(t) for t in input_vars) +
                              [str(target or ""), *sorted(query.get("capability_tags") or [])])
        digest = hashlib.sha256(query_text.encode("utf-8")).digest()
        qemb = np.asarray([(digest[i % len(digest)] / 255.0) * 2.0 - 1.0
                           for i in range(self.embedding_dim)], dtype=np.float64)
        if np.linalg.norm(qemb) > 0:
            qemb = qemb / np.linalg.norm(qemb)
        scored = []
        seen_semantics = {}
        for cid, desc in self.descriptors.items():
            rec = self.registry.get_record(cid)
            if rec.lifecycle_status not in USABLE_STATUSES:
                continue
            if not self._applicability_ok(desc, query):
                continue
            schema_score = self._schema_fit(desc, query)
            if schema_score < 0:
                continue
            example_score = self._example_fit(cid, query)
            emb_score = float(np.dot(qemb, np.asarray(desc.embedding))) if use_embedding \
                else 0.0
            applicability_score = 1.0
            score = (1.5 * schema_score + 0.7 * (example_score if example_score is not None else 0.0)
                     + 0.25 * emb_score + 0.25 * applicability_score)
            # Deduplicate identical behavioral descriptors: prefer active, older concept.
            bucket_key = (desc.behavior_signature, tuple(sorted(desc.output_schema.keys())),
                          tuple(sorted(desc.input_schema.keys())))
            duplicate_of = None
            if bucket_key in seen_semantics:
                prev_score, prev_cid = seen_semantics[bucket_key]
                if prev_score >= score:
                    duplicate_of = prev_cid
                else:
                    scored = [item for item in scored if item[1] != prev_cid]
            if duplicate_of is None:
                scored.append((float(score), cid, {
                    "schema_score": schema_score,
                    "example_fit": example_score,
                    "embedding_similarity": emb_score,
                    "behavior_score": example_score,
                    "representation_type": desc.representation_type,
                    "descriptor_source": "auto_generated",
                }))
                seen_semantics[bucket_key] = (score, cid)
        scored.sort(key=lambda item: item[0], reverse=True)
        ambiguous = False
        if len(scored) >= 2 and len(input_vars) == 0 and not query.get(
                "example_observations"):
            ambiguous = abs(scored[0][0] - scored[1][0]) < 1e-9
        route_time = time.perf_counter() - started
        self.total_route_seconds += route_time
        return {
            "query": copy.deepcopy(dict(query)),
            "selected_concept_id": scored[0][1] if scored else None,
            "selected_score": scored[0][0] if scored else None,
            "candidates": [{"concept_id": cid, "score": score, **meta}
                           for score, cid, meta in scored[:max(1, int(top_k))]],
            "ambiguous": bool(ambiguous),
            "status": "ROUTED" if scored else "NO_KNOWN_CONCEPT",
            "route_seconds": float(route_time),
            "quarantined_excluded": sorted(set(self.quarantined_seen)),
            "manual_task_mapping_used": False,
        }

    def execute(self, query: Mapping[str, Any], inputs: Mapping[str, Any]
                ) -> dict[str, Any]:
        routed = self.route(query)
        cid = routed.get("selected_concept_id")
        if cid is None:
            return {"status": "UNKNOWN_CONCEPT", "route": routed, "prediction": None}
        concept = self.registry.get_concept(cid)
        target = query.get("target_output") or next(iter(concept.output_schema.keys()))
        try:
            pred = concept.predict(inputs, registry=self.registry) \
                if hasattr(concept, "children") else concept.predict(inputs)
            return {"status": "EXECUTED", "concept_id": cid, "route": routed,
                    "prediction": pred.get(target)}
        except Exception as exc:
            return {"status": "EXECUTION_ERROR", "concept_id": cid, "route": routed,
                    "prediction": None, "error": str(exc)}

    def integration_cost_summary(self) -> dict[str, Any]:
        build = float(sum(c.get("descriptor_seconds", 0.0)
                          for c in self.registration_costs))
        index = float(sum(c.get("index_update_seconds", 0.0)
                          for c in self.registration_costs))
        return {
            "descriptor_build_seconds": build,
            "embedding_seconds": 0.0,
            "index_update_seconds": index,
            "registration_total_seconds": float(
                sum(c.get("total_seconds", 0.0) for c in self.registration_costs)),
            "index_build_seconds": float(self.index_build_seconds),
            "route_calls": int(self.route_calls),
            "route_total_seconds": float(self.total_route_seconds),
            "mean_route_ms": float(1000.0 * self.total_route_seconds /
                                   max(1, self.route_calls)),
            "note": "Descriptor construction/embedding/index/registration costs are "
                    "measured even when the router itself is not retrained.",
        }


class M3RouterBridge:
    """Adapter making newly acquired M5 concepts consumable by M3-style task routing.

    The bridge accepts M3-like ``(initial, goal, concept_view)`` queries and uses the
    descriptor router to retrieve active M5 concepts whose output/target schema matches
    the changed variable; it does not receive a manually supplied concept-to-task map.
    """
    def __init__(self, router: UnifiedRouter, *, variable_names: Sequence[str] | None = None):
        self.router = router
        self.variable_names = list(variable_names or [])

    def score_m5_for_m3_task(self, initial: Mapping[str, Any], goal: Mapping[str, Any],
                             output_var: str, input_variables: Sequence[str]) -> dict[str, Any]:
        query = {"target_output": output_var, "input_variables": list(input_variables),
                 "capability_tags": ["m3_bridge"]}
        routed = self.router.route(query)
        return {"routed": routed, "status": routed["status"],
                "concept_id": routed.get("selected_concept_id")}
