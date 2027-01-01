"""CPU regressions for M5.1 prediction and transfer boundaries."""
import copy

import pytest

from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.candidate_training import _state_hash, train_neural_candidate
from seedcode.meshconcept.m5.world_model import ExpandableWorldModel
from seedcode.meshconcept.m5.report import _ci


def test_transfer_precedes_optimization_and_rejects_semantic_mismatch():
    schema = {"x": {"kind": "continuous"}}
    output = {"y": {"kind": "continuous"}}
    rows = [{"x": float(i), "y": float(2*i+1)} for i in range(10)]
    kwargs = dict(rows=rows, input_schema=schema, output_schema=output,
                  output_var="y", steps=8)
    source, _ = train_neural_candidate(**kwargs, seed=3)
    source_hash = _state_hash(source.model)
    target, info = train_neural_candidate(**kwargs, seed=9,
        related_concept=source, selection_rows=rows[::2])
    assert info["initializer_sha256"] == source_hash
    assert info["checkpoint_sha256"] == _state_hash(target.model)
    assert info["checkpoint_sha256"] != source_hash
    assert _state_hash(source.model) == source_hash
    assert info["selected_step"] in [h["step"] for h in info["history"]]
    assert target.metadata["checkpoint_sha256"] == info["checkpoint_sha256"]
    with pytest.raises(ValueError, match="feature order or semantics"):
        train_neural_candidate(**{**kwargs, "input_schema": {"z": {"kind": "continuous"}}},
                               related_concept=source)
    with pytest.raises(ValueError, match="normalization"):
        train_neural_candidate(**{**kwargs, "rows": rows[1:]}, related_concept=source)


class SpyConcept:
    input_schema = {"x": {"kind": "continuous"}}
    output_schema = {"y": {"kind": "continuous"}}

    def __init__(self):
        self.calls = []

    def predict(self, inputs):
        self.calls.append(copy.deepcopy(inputs))
        return {"y": inputs["x"] + 1}

    def manifest_fields(self):
        return {"schema": "spy"}


class Registry:
    def __init__(self, concept):
        self.concept = concept

    def get_concept(self, cid):
        assert cid == "spy"
        return self.concept


class Router:
    def route(self, query):
        return {"selected_concept_id": "spy"}


def test_prediction_commitment_excludes_future_fields_and_verifier_never_predicts():
    spy = SpyConcept()
    world = ExpandableWorldModel(Registry(spy), Router())
    record = world.predict_transition(
        {"x": 2, "y": 999, "target_alias": 999, "future_state": 999,
         "hidden_intermediate": 999}, target="y", input_variables=["x"],
        initial_observation_id="before", action={"set_x": 2})
    assert spy.calls == [{"x": 2}]
    assert record["predicted_outcome"] == 3
    assert record["inputs"] == {"x": 2}
    obs = Observation(observation_id="after", variables={"x": 2, "y": -7,
                      "hidden_intermediate": 999}, source="external")
    assert world.verify_transition(record["prediction_id"], obs)["verified"] is False
    assert spy.calls == [{"x": 2}]
    assert '"predicted_outcome": 3' in world.prediction_commitments[record["prediction_id"]]
    with pytest.raises(ValueError, match="missing pre-event"):
        world.predict_transition({}, target="y", input_variables=["x"],
                                 initial_observation_id="before", action={})
    with pytest.raises(ValueError, match="invalid prediction"):
        world.predict_transition({"x": 2, "y": 3}, target="y", input_variables=["x", "y"],
                                 initial_observation_id="before", action={})
    with pytest.raises(RuntimeError):
        world.evaluate_observed_transition({"x": 2}, obs, target="y")


def test_binary_success_interval_is_not_certain_for_finite_all_successes():
    interval = _ci([True] * 10)
    assert interval["ci95"][0] < 1.0
    assert interval["ci95"][1] == pytest.approx(1.0)
