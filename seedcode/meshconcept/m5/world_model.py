"""Preliminary expandable world model using acquired registry concepts.

Explicitly distinguishes observed, predicted, hypothetical, validated, uncertain and
unknown transitions.  Internal simulation is never admitted as independent evidence.
"""
from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.concept_interface import LifecycleStatus
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.routing_integration import UnifiedRouter


class TransitionStatus(str, Enum):
    OBSERVED = "OBSERVED"
    PREDICTED = "PREDICTED"
    HYPOTHETICAL = "HYPOTHETICAL"
    VALIDATED = "VALIDATED"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN = "UNKNOWN"


@dataclass
class StateRecord:
    kind: str
    values: dict[str, Any]
    transition_status: str
    source: str
    concept_id: str | None = None
    uncertainty: float = 0.0
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)


class ExpandableWorldModel:
    def __init__(self, registry: UnifiedConceptRegistry, router: UnifiedRouter):
        self.registry = registry
        self.router = router
        self.observed_states: list[StateRecord] = []
        self.predicted_states: list[StateRecord] = []
        self.hypothetical_states: list[StateRecord] = []
        self.validated_states: list[StateRecord] = []
        self.uncertain_states: list[StateRecord] = []
        self.unknown_transitions: list[StateRecord] = []
        self.external_evidence_records: list[dict[str, Any]] = []
        self.prediction_failures: list[dict[str, Any]] = []

    def observe(self, values: Mapping[str, Any], *, observation_id: str = "",
                source: str = "external") -> StateRecord:
        if source != "external":
            raise ValueError("world model observations must have external source")
        rec = StateRecord(kind="observed", values=copy.deepcopy(dict(values)),
                          transition_status=TransitionStatus.OBSERVED.value,
                          source="external", evidence_ids=[observation_id] if observation_id else [])
        self.observed_states.append(rec)
        self.external_evidence_records.append({"observation_id": observation_id,
                                               "source": "external",
                                               "values": copy.deepcopy(dict(values))})
        return rec

    def evaluate_observed_transition(self, initial: Mapping[str, Any],
                                     external_observation: Observation,
                                     *, target: str,
                                     input_variables: Sequence[str] | None = None,
                                     registry=None) -> dict[str, Any]:
        """Independent verification of an internal prediction against an external outcome."""
        reg = registry or self.registry
        query = {"target_output": target,
                 "input_variables": list(input_variables or
                                         [k for k in initial.keys() if k != target]),
                 "example_observations": [dict(initial)] if target in initial else [],
                 "capability_tags": ["world_model_transition"]}
        routed = self.router.route(query)
        if routed.get("selected_concept_id") is None:
            rec = StateRecord(kind="unknown", values=dict(external_observation.variables),
                              transition_status=TransitionStatus.UNKNOWN.value,
                              source="internal", uncertainty=1.0,
                              metadata={"reason": "no_known_concept"})
            self.unknown_transitions.append(rec)
            return {"status": "UNKNOWN", "prediction": None, "verified": False,
                    "route": routed, "transition": rec.to_dict()}
        cid = routed["selected_concept_id"]
        try:
            concept = self.registry.get_concept(cid)
            pred = concept.predict(external_observation.variables)
            predicted_value = pred.get(target)
            observed_value = external_observation.variables.get(target)
            categorical = concept.output_schema.get(target, {}).get("kind") == "categorical"
            correct = (predicted_value == observed_value) if categorical else (
                abs(float(predicted_value) - float(observed_value)) <= 0.1)
            pred_rec = StateRecord(
                kind="predicted", values={**{k: external_observation.variables[k]
                                             for k in external_observation.variables
                                             if k != target}, target: predicted_value},
                transition_status=TransitionStatus.PREDICTED.value, source="internal",
                concept_id=cid, uncertainty=0.05 if correct else 0.5,
                metadata={"internal_only": True, "not_independent_evidence": True})
            self.predicted_states.append(pred_rec)
            if correct:
                val_rec = StateRecord(
                    kind="validated", values=dict(external_observation.variables),
                    transition_status=TransitionStatus.VALIDATED.value,
                    source="external", concept_id=cid,
                    evidence_ids=[external_observation.observation_id],
                    metadata={"verified_against": "external_observation"})
                self.validated_states.append(val_rec)
                return {"status": "VALIDATED", "prediction": predicted_value,
                        "observed": observed_value, "concept_id": cid,
                        "verified": True, "route": routed,
                        "transition": val_rec.to_dict()}
            failure = {"concept_id": cid, "prediction": predicted_value,
                       "observed": observed_value, "target": target,
                       "observation_id": external_observation.observation_id,
                       "failure": "prediction_mismatch"}
            self.prediction_failures.append(failure)
            unc = StateRecord(
                kind="uncertain", values=dict(external_observation.variables),
                transition_status=TransitionStatus.UNCERTAIN.value,
                source="internal", concept_id=cid, uncertainty=0.8,
                metadata={"failure": failure, "gap_detected": True})
            self.uncertain_states.append(unc)
            return {"status": "PREDICTION_FAILURE", "prediction": predicted_value,
                    "observed": observed_value, "concept_id": cid,
                    "verified": False, "failure": failure, "route": routed,
                    "transition": unc.to_dict()}
        except Exception as exc:
            rec = StateRecord(kind="uncertain", values=dict(external_observation.variables),
                              transition_status=TransitionStatus.UNCERTAIN.value,
                              source="internal", concept_id=cid, uncertainty=0.9,
                              metadata={"error": str(exc)})
            self.uncertain_states.append(rec)
            return {"status": "UNCERTAIN", "prediction": None, "verified": False,
                    "error": str(exc), "route": routed}

    def apply_concept(self, state: Mapping[str, Any], concept_id: str, *,
                      hypothetical: bool = False) -> StateRecord:
        try:
            rec = self.registry.get_record(concept_id)
        except Exception:
            state_rec = StateRecord(kind="unknown", values=dict(state),
                                    transition_status=TransitionStatus.UNKNOWN.value,
                                    source="internal", uncertainty=1.0,
                                    metadata={"missing_concept": concept_id})
            self.unknown_transitions.append(state_rec)
            return state_rec
        if rec.lifecycle_status != LifecycleStatus.ACTIVE.value:
            state_rec = StateRecord(kind="unknown", values=dict(state),
                                    transition_status=TransitionStatus.UNKNOWN.value,
                                    source="internal", uncertainty=1.0,
                                    metadata={"inactive_concept": concept_id,
                                              "status": rec.lifecycle_status})
            self.unknown_transitions.append(state_rec)
            return state_rec
        try:
            concept = self.registry.get_concept(concept_id)
            pred = concept.predict(state, registry=self.registry) \
                if hasattr(concept, "children") else concept.predict(state)
        except Exception as exc:
            state_rec = StateRecord(
                kind="unknown", values=dict(state),
                transition_status=TransitionStatus.UNKNOWN.value,
                source="internal", uncertainty=1.0,
                metadata={"inapplicable_or_execution_error": str(exc),
                          "concept_id": concept_id})
            self.unknown_transitions.append(state_rec)
            return state_rec
        merged = dict(state); merged.update(pred)
        status = TransitionStatus.HYPOTHETICAL.value if hypothetical \
            else TransitionStatus.PREDICTED.value
        rec_state = StateRecord(kind="hypothetical" if hypothetical else "predicted",
                                values=merged, transition_status=status,
                                source="internal", concept_id=concept_id,
                                uncertainty=0.05,
                                metadata={"internal_only": True,
                                          "not_independent_evidence": True})
        (self.hypothetical_states if hypothetical else self.predicted_states).append(rec_state)
        return rec_state

    def simulate_trajectory(self, initial_state: Mapping[str, Any],
                            concept_sequence: Sequence[str], *,
                            hypothetical: bool = False) -> dict[str, Any]:
        current = StateRecord(kind="hypothetical" if hypothetical else "predicted",
                              values=dict(initial_state),
                              transition_status=(TransitionStatus.HYPOTHETICAL.value
                                                 if hypothetical else
                                                 TransitionStatus.PREDICTED.value),
                              source="internal", uncertainty=0.05)
        trajectory = [current.to_dict()]
        statuses = [current.transition_status]
        for cid in concept_sequence:
            current = self.apply_concept(current.values, cid,
                                         hypothetical=hypothetical)
            trajectory.append(current.to_dict()); statuses.append(current.transition_status)
            if current.transition_status == TransitionStatus.UNKNOWN.value:
                break
        return {"trajectory": trajectory, "statuses": statuses,
                "unknown_encountered": TransitionStatus.UNKNOWN.value in statuses,
                "source": "internal", "independent_evidence": False}

    def counterfactual(self, initial_state: Mapping[str, Any],
                       interventions: Mapping[str, Any],
                       concept_sequence: Sequence[str]) -> dict[str, Any]:
        state = dict(initial_state); state.update(interventions)
        sim = self.simulate_trajectory(state, concept_sequence, hypothetical=True)
        sim["interventions"] = copy.deepcopy(dict(interventions))
        sim["counterfactual"] = True
        return sim

    def plan(self, initial_state: Mapping[str, Any], goal: Mapping[str, Any],
             available_concept_ids: Sequence[str], *, max_depth: int = 3,
             beam_width: int = 24) -> dict[str, Any]:
        """Bounded internal planning using only acquired active concepts."""
        active = [cid for cid in available_concept_ids
                  if cid in self.registry.records and
                  self.registry.records[cid].lifecycle_status ==
                  LifecycleStatus.ACTIVE.value]
        started = time.perf_counter()
        frontier = [([], dict(initial_state))]
        expansions = 0
        for depth in range(int(max_depth)):
            new_frontier = []
            for seq, state in frontier:
                for cid in active:
                    if expansions >= int(beam_width) * max(1, int(max_depth)):
                        break
                    rec = self.apply_concept(state, cid)
                    expansions += 1
                    if rec.transition_status == TransitionStatus.UNKNOWN.value:
                        continue
                    new_state = rec.values
                    new_seq = seq + [cid]
                    if all(new_state.get(k) == v for k, v in goal.items()):
                        return {"success": True, "plan": new_seq,
                                "predicted_goal_state": new_state,
                                "expansions": expansions,
                                "planning_seconds": time.perf_counter() - started,
                                "source": "internal",
                                "verified_externally": False}
                    new_frontier.append((new_seq, new_state))
            frontier = new_frontier[-max(1, int(beam_width)):]
            if not frontier:
                break
        return {"success": False, "plan": [], "predicted_goal_state": None,
                "expansions": expansions,
                "planning_seconds": time.perf_counter() - started,
                "source": "internal", "verified_externally": False}

    def summarize(self) -> dict[str, Any]:
        return {
            "observed_states": len(self.observed_states),
            "predicted_states": len(self.predicted_states),
            "hypothetical_states": len(self.hypothetical_states),
            "validated_states": len(self.validated_states),
            "uncertain_states": len(self.uncertain_states),
            "unknown_transitions": len(self.unknown_transitions),
            "prediction_failures": len(self.prediction_failures),
            "internal_predictions_never_evidence": True,
            "external_evidence_records": len(self.external_evidence_records),
        }
