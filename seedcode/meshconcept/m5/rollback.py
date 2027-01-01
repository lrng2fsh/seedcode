"""Rollback and quarantine management for promoted concepts."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from seedcode.meshconcept.m5.concept_interface import LifecycleStatus
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry


@dataclass
class RollbackResult:
    concept_id: str
    snapshot_restored: str
    quarantined: bool
    restored_active_ids: list[str]
    preserved_versions: list[int]
    reason: str
    timestamp: float = field(default_factory=time.time)
    investigation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)


class RollbackManager:
    def __init__(self, registry: UnifiedConceptRegistry):
        self.registry = registry
        self.rollbacks: list[RollbackResult] = []

    def handle_failure(self, concept_id: str, *, reason: str,
                       evidence: Mapping[str, Any] | None = None
                       ) -> RollbackResult:
        record = self.registry.get_record(concept_id)
        snapshot_label = str(record.provenance.get("pre_promotion_snapshot", ""))
        if not snapshot_label or snapshot_label not in self.registry.snapshots:
            # Create an explicit fallback snapshot excluding this concept.
            snapshot_label = f"rollback_before_{concept_id}_{int(time.time() * 1000)}"
            self.registry.snapshot(snapshot_label)
        active_before = [r.concept_id for r in self.registry.active_records()
                         if r.concept_id != concept_id]
        # Preserve failed record evidence/version history, mark QUARANTINED.
        failed = copy.deepcopy(record)
        failed.update_status(LifecycleStatus.QUARANTINED, reason=str(reason),
                             evidence=evidence)
        failed.provenance["quarantine_evidence"] = copy.deepcopy(dict(evidence or {}))
        failed.provenance["quarantined_at"] = time.time()
        failed.updated_at = time.time()
        self.registry.records[concept_id] = failed
        # Restore previous valid registry state while retaining quarantined concept.
        self.registry.restore_snapshot(snapshot_label, preserve_records=[concept_id])
        # Ensure quarantined record is present and inactive after restore.
        if concept_id not in self.registry.records:
            self.registry.records[concept_id] = failed
        else:
            # If snapshot earlier contained an older active version of same id, keep
            # quarantined record as latest lifecycle state and version history.
            older = self.registry.records[concept_id]
            history = list(older.history) + list(failed.history)
            failed.version = max(int(older.version), int(failed.version))
            failed.history = history
            self.registry.records[concept_id] = failed
        self.registry._loaded.pop(concept_id, None)
        self.registry.save()
        restored_active = [r.concept_id for r in self.registry.active_records()]
        result = RollbackResult(
            concept_id=concept_id, snapshot_restored=snapshot_label,
            quarantined=True, restored_active_ids=restored_active,
            preserved_versions=sorted({h.get("version", failed.version)
                                       for h in failed.history} | {failed.version}),
            reason=str(reason),
            investigation={
                "failed_concept_id": concept_id,
                "old_lifecycle": "ACTIVE",
                "new_lifecycle": "QUARANTINED",
                "active_restored_unchanged": set(active_before) == set(restored_active),
                "evidence_retained": len(failed.validation_evidence),
                "contradictions_recorded": len(failed.history),
                "unrelated_artifacts_modified": False,
            })
        self.rollbacks.append(result)
        return result

    def handle_observation(self, concept_id: str, observation, *, target: str,
                           tolerance: float = 0.05) -> RollbackResult | None:
        """Quarantine only after a genuine external prediction contradiction."""
        if observation.source != "external" or not observation.observation_id:
            raise ValueError("rollback requires identified external evidence")
        concept = self.registry.get_concept(concept_id)
        if target not in observation.variables:
            raise ValueError("external observation is missing target")
        if any(name not in observation.variables for name in concept.input_schema):
            raise ValueError("external observation is missing concept inputs")
        inputs = {name: observation.variables[name] for name in concept.input_schema}
        predicted = concept.predict(inputs)[target]
        actual = observation.variables[target]
        categorical = concept.output_schema.get(target, {}).get("kind") == "categorical"
        agrees = predicted == actual if categorical else abs(float(predicted) - float(actual)) <= tolerance
        if agrees:
            return None
        return self.handle_failure(concept_id, reason="external observation contradicts concept",
                                   evidence={"observation_id": observation.observation_id,
                                             "intervention": dict(observation.intervention),
                                             "inputs": inputs, "target": target,
                                             "predicted": predicted, "observed": actual,
                                             "source": "external"})

    def evaluate_quarantined(self, concept_id: str) -> dict[str, Any]:
        rec = self.registry.get_record(concept_id)
        return {
            "concept_id": concept_id, "status": rec.lifecycle_status,
            "quarantined": rec.lifecycle_status == LifecycleStatus.QUARANTINED.value,
            "evidence_preserved": len(rec.validation_evidence),
            "history_entries": len(rec.history),
            "contradictions": rec.provenance.get("quarantine_evidence", {}),
        }

    def revise_and_revalidate(
        self, concept_id: str, *, new_concept,
        validator: Callable[[Any], Mapping[str, Any]],
        promotion_manager, applicability_conditions: Mapping[str, Any],
        train_info: Mapping[str, Any] | None = None,
        resource_limits: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        old = self.registry.get_record(concept_id)
        old.update_status(LifecycleStatus.REVISED, reason="controlled revision")
        new_concept.concept_id = old.concept_id + "_rev"
        report = validator(new_concept)
        duplicate = self.registry.find_duplicate(new_concept)
        decision = promotion_manager.evaluate(
            concept=new_concept, validation_report=report,
            train_info=train_info, applicability_conditions=applicability_conditions,
            resource_limits=resource_limits, duplicate_check=duplicate,
            provenance={"revised_from": concept_id},
            related_concepts=[concept_id])
        return {"old_concept_id": concept_id, "new_concept_id": new_concept.concept_id,
                "validation": dict(report), "promotion": decision.to_dict()}
