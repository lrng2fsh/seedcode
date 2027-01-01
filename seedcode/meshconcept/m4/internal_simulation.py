"""Internal simulation of hypotheses for planning and explanation.

Simulation results are explicitly tagged ``internal``.  They may guide experiment
selection and produce predictions, but they are never admitted to the external evidence
store or used as independent validation.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.observation import SimulatedPrediction


class InternalSimulator:
    def __init__(self, hypothesis: Hypothesis):
        self.hypothesis = hypothesis
        self.simulation_count = 0
        self.history: list[SimulatedPrediction] = []

    def simulate(self, action: Mapping[str, Any]) -> SimulatedPrediction:
        values = self.hypothesis.predict_mapping(dict(action), target=self.hypothesis.output)
        self.simulation_count += 1
        prediction = SimulatedPrediction(
            hypothesis_id=self.hypothesis.hypothesis_id,
            action=dict(action),
            values={self.hypothesis.output: values},
            source="internal",
            metadata={"simulator": "deterministic_hypothesis_execution",
                      "not_evidence": True},
        )
        self.history.append(prediction)
        return prediction

    def simulate_many(self, actions: Sequence[Mapping[str, Any]]) -> list[SimulatedPrediction]:
        return [self.simulate(action) for action in actions]

    def expected_disagreement(self, other: "InternalSimulator",
                              actions: Sequence[Mapping[str, Any]]) -> float:
        if not actions:
            return 0.0
        differences = 0.0
        for action in actions:
            a = self.simulate(action).values.get(self.hypothesis.output)
            b = other.simulate(action).values.get(other.hypothesis.output)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if abs(float(a) - float(b)) > 1e-9:
                    differences += 1.0
            elif a != b:
                differences += 1.0
        return differences / len(actions)
