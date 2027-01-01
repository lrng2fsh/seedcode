"""M3 preliminary world-model interface.

Explicitly separates external observations, internal predictions, proposed actions, actual
outcomes, uncertainty and verification evidence. The internal world model never validates its
own predictions as ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m22.world import N_VARIABLES, apply_concept
from seedcode.meshconcept.m3 import planner as PLAN
from seedcode.meshconcept.m3 import verification as VER
from seedcode.meshconcept.m3.registry import ConceptRegistry


@dataclass
class Observation:
    state: np.ndarray
    observable_mask: list[bool] = field(default_factory=lambda: [True] * N_VARIABLES)
    source: str = "external_environment"

    def to_dict(self) -> dict[str, Any]:
        return {"state": np.asarray(self.state, dtype=np.int64).tolist(),
                "observable_mask": list(self.observable_mask), "source": self.source}


@dataclass
class Prediction:
    predicted_state: np.ndarray
    action_concept_index: int
    internal: bool = True
    uncertainty: dict[str, Any] = field(default_factory=dict)
    source: str = "internal_concept_model"

    def to_dict(self) -> dict[str, Any]:
        return {"predicted_state": np.asarray(self.predicted_state, dtype=np.int64).tolist(),
                "action_concept_index": int(self.action_concept_index),
                "internal": True, "uncertainty": dict(self.uncertainty),
                "source": self.source}


@dataclass
class CandidateConcepts:
    indices: list[int]
    scores: list[float]
    candidate_count: int
    retrieval_overhead_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {"indices": list(self.indices), "scores": list(self.scores),
                "candidate_count": int(self.candidate_count),
                "retrieval_overhead_ms": float(self.retrieval_overhead_ms)}


@dataclass
class Plan:
    concept_indices: list[int]
    max_depth: int
    search_budget: int
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {"concept_indices": list(self.concept_indices), "max_depth": self.max_depth,
                "search_budget": self.search_budget, "mode": self.mode}


class MeshConceptWorldInterface:
    """Interface for future interactive integration; uses the M3 frozen registry/planner."""

    def __init__(self, registry: ConceptRegistry, *, primary_router: Any,
                 planner_config: Mapping[str, Any] | None = None,
                 gap_detector: Any | None = None, device="cpu"):
        self.registry = registry
        self.primary_router = primary_router
        self.planner_config = dict(planner_config or {
            "mode": "goal_conditioned_beam", "beam_width": 8, "action_k": 4,
            "expansion_budget": 300})
        self.gap_detector = gap_detector
        self.device = torch.device(device)
        self.external_observations: list[dict[str, Any]] = []
        self.internal_predictions: list[dict[str, Any]] = []
        self.actual_outcomes: list[dict[str, Any]] = []
        self.verification_evidence: list[dict[str, Any]] = []

    def observe(self, state: np.ndarray, *, observable_mask: Sequence[bool] | None = None,
                source: str = "external_environment") -> Observation:
        obs = Observation(state=np.asarray(state, dtype=np.int64).copy(),
                          observable_mask=list(observable_mask or [True] * N_VARIABLES),
                          source=source)
        self.external_observations.append(obs.to_dict())
        return obs

    def retrieve_concepts(self, query: Mapping[str, Any]) -> CandidateConcepts:
        import time
        started = time.perf_counter()
        initial = np.asarray(query["initial"], dtype=np.int64)
        goal = np.asarray(query["goal"], dtype=np.int64)
        scores, cands = self.primary_router.score(
            self.registry, initial[None, :] if initial.ndim == 1 else initial,
            goal[None, :] if goal.ndim == 1 else goal, device=self.device)
        elapsed = (time.perf_counter() - started) * 1000.0
        row = scores[0] if scores.ndim == 2 else scores
        order = np.argsort(-row)
        cand = cands[0] if cands and isinstance(cands[0], list) else list(range(len(row)))
        return CandidateConcepts(indices=[int(i) for i in order[:max(1, len(cand))]],
                                 scores=[float(row[i]) for i in order[:max(1, len(cand))]],
                                 candidate_count=int(len(cand)),
                                 retrieval_overhead_ms=float(elapsed))

    def predict(self, state: np.ndarray, action: int, *,
                uncertainty: Mapping[str, Any] | None = None) -> Prediction:
        cid = self.registry.ids()[int(action)]
        meta = self.registry.metadata[cid]
        t = int(meta.target_role); s = int(meta.source_role)
        import torch.nn.functional as F
        from seedcode.meshconcept.m22.world import VOCAB_SIZE
        st = np.asarray(state, dtype=np.int64)
        x = torch.cat([F.one_hot(torch.tensor([int(st[t])]), VOCAB_SIZE),
                       F.one_hot(torch.tensor([int(st[s])]), VOCAB_SIZE)], dim=1
                      ).float().to(self.device)
        model = self.registry.load_model(cid, self.device)
        with torch.inference_mode():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        pred_val = int(probs.argmax())
        nxt = st.copy(); nxt[t] = pred_val
        pred = Prediction(predicted_state=nxt, action_concept_index=int(action),
                          uncertainty={"class_probabilities": probs.tolist(),
                                       "max_probability": float(probs.max()),
                                       "provided": dict(uncertainty or {})})
        self.internal_predictions.append(pred.to_dict())
        return pred

    def plan(self, state: np.ndarray, goal: np.ndarray, constraints: Mapping[str, Any] | None = None
             ) -> Plan:
        constraints = dict(constraints or {})
        result = PLAN.plan_batch(
            self.registry, np.asarray(state, dtype=np.int64)[None, :],
            np.asarray(goal, dtype=np.int64)[None, :],
            mode=constraints.get("mode", self.planner_config["mode"]),
            beam_width=int(constraints.get("beam_width", self.planner_config["beam_width"])),
            action_k=int(constraints.get("action_k", self.planner_config["action_k"])),
            max_depth=int(constraints.get("max_depth", 10)),
            expansion_budget=int(constraints.get("expansion_budget",
                                                 self.planner_config["expansion_budget"])),
            device=self.device, compatibility_model=getattr(
                self.primary_router, "compatibility_model", None),
            embedding_router=getattr(self.primary_router, "embedding_router", None))
        plan = Plan(concept_indices=list(result["plans"][0]),
                    max_depth=int(constraints.get("max_depth", 10)),
                    search_budget=int(constraints.get("expansion_budget",
                                                      self.planner_config["expansion_budget"])),
                    mode=str(result["mode"]))
        return plan

    def execute_prediction(self, plan: Plan, initial_state: np.ndarray) -> list[dict[str, Any]]:
        states = [np.asarray(initial_state, dtype=np.int64).copy()]
        trajectory = [{"step": 0, "state": states[0].tolist(), "source": "initial_observation"}]
        for step, action in enumerate(plan.concept_indices, start=1):
            pred = self.predict(states[-1], action)
            states.append(pred.predicted_state.copy())
            trajectory.append({"step": step, "state": pred.predicted_state.tolist(),
                               "action": int(action), "source": "internal_prediction"})
        return trajectory

    def verify(self, prediction: Prediction | np.ndarray, observation: Observation | np.ndarray,
               *, observable_mask: Sequence[bool] | None = None) -> VER.VerificationResult:
        pred_state = (prediction.predicted_state if isinstance(prediction, Prediction)
                      else np.asarray(prediction, dtype=np.int64))
        if isinstance(observation, Observation):
            obs_state = observation.state
            mask = observable_mask if observable_mask is not None else observation.observable_mask
        else:
            obs_state = np.asarray(observation, dtype=np.int64); mask = observable_mask
        result = VER.verify_against_observation(pred_state, obs_state, observable_mask=mask)
        self.verification_evidence.append(result.to_dict())
        self.actual_outcomes.append({"state": obs_state.tolist(), "source": "external"})
        return result

    def detect_knowledge_gap(self, evidence: Mapping[str, Any]) -> dict[str, Any]:
        if self.gap_detector is None:
            return {"status": "INSUFFICIENT_EVIDENCE",
                    "reason": "gap detector not configured", "evidence": dict(evidence)}
        features = evidence.get("features", {})
        return {"status": "PRELIMINARY", "evidence": dict(features)}


__all__ = ["Observation", "Prediction", "CandidateConcepts", "Plan",
           "MeshConceptWorldInterface"]
