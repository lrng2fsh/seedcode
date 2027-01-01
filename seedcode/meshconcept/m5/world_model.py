"""Preliminary expandable world model using acquired registry concepts.

Explicitly distinguishes observed, predicted, hypothetical, validated, uncertain and
unknown transitions.  Internal simulation is never admitted as independent evidence.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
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
        # Canonical serialized values are immutable after commitment.
        self.prediction_commitments: dict[str, str] = {}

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
        """Legacy unsafe API: the outcome is already available at prediction time."""
        raise RuntimeError("commit with predict_transition before external execution; then call verify_transition")

    def predict_transition(self, initial: Mapping[str, Any], *, target: str,
                           input_variables: Sequence[str], initial_observation_id: str,
                           action: Mapping[str, Any]) -> dict[str, Any]:
        """Commit a prediction using only explicitly permitted pre-event fields."""
        allowed = list(input_variables)
        if not allowed or len(set(allowed)) != len(allowed) or target in allowed:
            raise ValueError("invalid prediction input contract")
        if any(key not in initial for key in allowed):
            raise ValueError("missing pre-event input variable")
        inputs = {key: copy.deepcopy(initial[key]) for key in allowed}
        query = {"target_output": target, "input_variables": allowed,
                 "example_observations": [],
                 "capability_tags": ["world_model_transition"]}
        routed = self.router.route(query)
        cid = routed.get("selected_concept_id")
        if cid is None:
            return {"status": "UNKNOWN", "verified": False, "route": routed}
        concept = self.registry.get_concept(cid)
        if set(concept.input_schema) != set(allowed):
            raise ValueError("routed concept requires different input fields")
        predicted = concept.predict(inputs)[target]
        if hasattr(concept, "model"):
            from seedcode.meshconcept.m5.candidate_training import _state_hash
            checkpoint_hash = _state_hash(concept.model)
        else:
            checkpoint_hash = hashlib.sha256(json.dumps(
                concept.manifest_fields(), sort_keys=True, default=str).encode()).hexdigest()
        sequence = len(self.prediction_commitments) + 1
        record = {"prediction_id": f"prediction-{sequence}",
                  "initial_observation_id": initial_observation_id,
                  "model_hash": hashlib.sha256(json.dumps(concept.manifest_fields(),
                      sort_keys=True, default=str).encode()).hexdigest(),
                  "checkpoint_hash": checkpoint_hash,
                  "permitted_input_variables": allowed, "inputs": inputs,
                  "action": copy.deepcopy(dict(action)), "target": target,
                  "predicted_outcome": copy.deepcopy(predicted),
                  "uncertainty": None, "sequence_number": sequence,
                  "concept_id": cid}
        commitment = hashlib.sha256(json.dumps(record, sort_keys=True,
                                  default=str).encode()).hexdigest()
        record["commitment_sha256"] = commitment
        self.prediction_commitments[record["prediction_id"]] = json.dumps(
            record, sort_keys=True, default=str)
        self.predicted_states.append(StateRecord(kind="predicted",
            values={**inputs, target: predicted},
            transition_status=TransitionStatus.PREDICTED.value,
            source="internal", concept_id=cid,
            metadata={"prediction_id": record["prediction_id"],
                      "commitment_sha256": commitment}))
        return copy.deepcopy(record)

    def verify_transition(self, prediction_id: str,
                          external_observation: Observation) -> dict[str, Any]:
        """Compare a stored prediction; never invoke the model during verification."""
        if prediction_id not in self.prediction_commitments:
            raise ValueError("unknown prediction commitment")
        record = json.loads(self.prediction_commitments[prediction_id])
        sealed = {k: v for k, v in record.items() if k != "commitment_sha256"}
        if hashlib.sha256(json.dumps(sealed, sort_keys=True,
                       default=str).encode()).hexdigest() != record["commitment_sha256"]:
            raise ValueError("prediction commitment was altered")
        if external_observation.source != "external":
            raise ValueError("verification requires an external observation")
        target = record["target"]
        if target not in external_observation.variables:
            raise ValueError("external outcome is missing target")
        observed = external_observation.variables[target]
        predicted = record["predicted_outcome"]
        concept = self.registry.get_concept(record["concept_id"])
        categorical = concept.output_schema.get(target, {}).get("kind") == "categorical"
        correct = predicted == observed if categorical else abs(float(predicted) - float(observed)) <= 0.1
        result = {"status": "VALIDATED" if correct else "PREDICTION_FAILURE",
                  "prediction": predicted, "observed": observed,
                  "prediction_id": prediction_id,
                  "commitment_sha256": record["commitment_sha256"],
                  "observation_id": external_observation.observation_id,
                  "concept_id": record["concept_id"], "verified": bool(correct)}
        if correct:
            self.validated_states.append(StateRecord(kind="validated",
                values=copy.deepcopy(dict(external_observation.variables)),
                transition_status=TransitionStatus.VALIDATED.value,
                source="external", concept_id=record["concept_id"],
                evidence_ids=[external_observation.observation_id],
                metadata={"prediction_id": prediction_id}))
        else:
            self.prediction_failures.append(copy.deepcopy(result))
        return result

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
