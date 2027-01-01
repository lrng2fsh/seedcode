"""Controlled concept validation, promotion, duplicate prevention and lifecycle management."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, LifecycleStatus, RepresentationType,
)
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry


@dataclass
class PromotionDecision:
    promoted: bool
    status: str
    reason: str
    concept_id: str | None = None
    existing_concept_id: str | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)


class PromotionManager:
    def __init__(self, registry: UnifiedConceptRegistry, *,
                 accuracy_threshold_categorical: float = 0.90,
                 accuracy_threshold_numeric: float = 0.85,
                 max_uncertainty: float = 0.35,
                 require_applicability: bool = True):
        self.registry = registry
        self.accuracy_threshold_categorical = float(accuracy_threshold_categorical)
        self.accuracy_threshold_numeric = float(accuracy_threshold_numeric)
        self.max_uncertainty = float(max_uncertainty)
        self.require_applicability = bool(require_applicability)
        self.decisions: list[PromotionDecision] = []

    def evaluate(self, *, concept: BaseConcept, validation_report: Mapping[str, Any],
                 train_info: Mapping[str, Any] | None = None,
                 applicability_conditions: Mapping[str, Any] | None = None,
                 resource_limits: Mapping[str, Any] | None = None,
                 existing_capability_report: Mapping[str, Any] | None = None,
                 duplicate_check: Mapping[str, Any] | None = None,
                 uncertainty: float | None = None,
                 candidate_lifecycle: str = "CANDIDATE",
                 provenance: Mapping[str, Any] | None = None,
                 training_evidence: Sequence[Mapping[str, Any]] = (),
                 environmental_context: Mapping[str, Any] | None = None,
                 variable_roles: Mapping[str, Any] | None = None,
                 related_concepts: Sequence[str] = (),
                 register: bool = True) -> PromotionDecision:
        out_spec = next(iter(concept.output_schema.values())) if concept.output_schema else {}
        categorical = out_spec.get("kind") == "categorical"
        threshold = self.accuracy_threshold_categorical if categorical else \
            self.accuracy_threshold_numeric
        acc = float(validation_report.get("accuracy", 0.0))
        rmse = float(validation_report.get("rmse", 0.0))
        independent = bool(validation_report.get("checks", {}).get(
            "independent_external_evidence", validation_report.get("fresh_environment_instance", False)))
        fresh = bool(validation_report.get("fresh_environment_instance", False))
        schema_ok = bool(concept.input_schema and concept.output_schema and
                         validation_report.get("checks", {}).get("schema_valid", True))
        applicability = dict(applicability_conditions or {})
        applicability_ok = bool(applicability) or not self.require_applicability
        uncer = float(uncertainty if uncertainty is not None else
                      1.0 - float(validation_report.get("accuracy", 0.0)))
        uncertainty_ok = uncer <= self.max_uncertainty
        limits = dict(resource_limits or {})
        params = int((train_info or {}).get("parameters", 0))
        resource_ok = params <= int(limits.get("max_model_params", 100000))
        regression = dict(existing_capability_report or {})
        no_regression = float(regression.get("degradation", 0.0)) <= 0.02
        passed_perf = bool(validation_report.get("passed", False)) and (
            acc >= threshold if categorical else
            (rmse <= float(validation_report.get("tolerance", 0.05)) * 1.5 or acc >= threshold))
        dup = dict(duplicate_check or {})
        duplicate = bool(dup.get("duplicate", False))
        known_sufficient = bool((existing_capability_report or {}).get(
            "existing_capability_sufficient", False))
        checks = {
            "independent_external_evidence": independent,
            "fresh_environment_instance": fresh,
            "heldout_predictive_performance": passed_perf,
            "relevant_intervention_generalization": bool(validation_report.get(
                "checks", {}).get("heldout_performance", passed_perf)),
            "valid_input_output_schema": schema_ok,
            "known_applicability_conditions": applicability_ok,
            "acceptable_uncertainty": uncertainty_ok,
            "resource_compliance": resource_ok,
            "no_material_existing_regression": no_regression,
            "no_duplicate": not duplicate,
            "no_existing_capability_sufficient": not known_sufficient,
        }
        evidence = {
            "validation": copy.deepcopy(dict(validation_report)),
            "train_info": copy.deepcopy(dict(train_info or {})),
            "duplicate_check": copy.deepcopy(dup),
            "existing_capability_report": copy.deepcopy(regression),
            "uncertainty": uncer,
        }
        if known_sufficient:
            decision = PromotionDecision(
                promoted=False, status="INCONCLUSIVE",
                reason="existing capability already sufficient; unnecessary creation avoided",
                existing_concept_id=(existing_capability_report or {}).get("concept_id"),
                checks=checks, evidence=evidence)
            self.decisions.append(decision)
            return decision
        if duplicate:
            decision = PromotionDecision(
                promoted=False, status="REJECTED",
                reason="duplicate of active concept; reuse existing instead",
                existing_concept_id=dup.get("existing_id"), checks=checks,
                evidence=evidence)
            self.decisions.append(decision)
            return decision
        if not all(checks.values()):
            failed = [k for k, v in checks.items() if not v]
            status = "INCONCLUSIVE" if (not independent or not fresh) else "REJECTED"
            decision = PromotionDecision(
                promoted=False, status=status,
                reason="promotion failed checks: " + ", ".join(failed),
                checks=checks, evidence=evidence)
            self.decisions.append(decision)
            return decision
        if not register:
            decision = PromotionDecision(promoted=True, status="APPROVED",
                                         reason="independent validation passed",
                                         checks=checks, evidence=evidence)
            self.decisions.append(decision)
            return decision
        # Snapshot pre-promotion state for rollback.
        snapshot_label = f"pre_promotion_{concept.concept_id}_{int(time.time() * 1000)}"
        self.registry.snapshot(snapshot_label)
        record = self.registry.make_record(
            concept, lifecycle_status="CANDIDATE",
            variable_roles=variable_roles, applicability_conditions=applicability,
            environmental_context=environmental_context,
            training_evidence=[*training_evidence, dict(train_info or {})],
            validation_evidence=[dict(validation_report)],
            competence={"validation_accuracy": acc, "validation_rmse": rmse},
            uncertainty={"validation_uncertainty": uncer},
            provenance={**dict(provenance or {}), "pre_promotion_snapshot": snapshot_label},
            related_concepts=related_concepts, version=1)
        record.update_status("APPROVED", reason="all promotion checks passed",
                             evidence=evidence)
        record.update_status("ACTIVE", reason="promoted by automatic gate")
        self.registry.register(concept, record, lifecycle_status="ACTIVE",
                               store_artifact=True)
        decision = PromotionDecision(
            promoted=True, status="ACTIVE", reason="independent validation passed; "
            "promoted to ACTIVE", concept_id=record.concept_id, checks=checks,
            evidence=evidence)
        self.decisions.append(decision)
        return decision
