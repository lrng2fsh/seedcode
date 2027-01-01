"""Executable reproductions against the uncorrected M5 source."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import torch

from seedcode.meshconcept.m5.candidate_training import (
    related_weight_initialization, train_neural_candidate,
)
from seedcode.meshconcept.m5 import experiments, report, world_model


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def reproduce() -> dict:
    schema = {"x": {"kind": "continuous"}}
    output = {"y": {"kind": "continuous"}}
    rows = [{"x": float(i), "y": float(i * 2 + 1)} for i in range(8)]
    source, _ = train_neural_candidate(rows=rows, input_schema=schema,
        output_schema=output, output_var="y", steps=3, seed=1)
    trained, history = train_neural_candidate(rows=rows, input_schema=schema,
        output_schema=output, output_var="y", steps=3, seed=2)
    source_before = state_hash(source.model)
    trained_before = state_hash(trained.model)
    overwritten = related_weight_initialization(trained, source)
    source_after = state_hash(source.model)
    a = {"source_unchanged": source_before == source_after,
         "trained_hash_before_copy": trained_before,
         "returned_hash_after_copy": state_hash(overwritten.model),
         "returned_equals_source": state_hash(overwritten.model) == source_before,
         "training_steps_recorded": history["training_steps"]}
    b_source = inspect.getsource(world_model.ExpandableWorldModel.evaluate_observed_transition)
    c_source = inspect.getsource(experiments)
    d_source = inspect.getsource(report)
    return {"defect_a": a,
            "defect_b": {"predict_receives_post_event_variables":
                         "concept.predict(external_observation.variables)" in b_source},
            "defect_c": {"external_plan_check_uses_internal_prediction":
                         'plan.get("predicted_goal_state", {}).get(c2["target"]) == goal_value' in c_source},
            "defect_d": {"arbitrary_cost_proxy_in_pass_path":
                         "complete_downstream_cost = float(len(baseline_cases) * 3 * 0.05)" in c_source and
                         'adv.get("cumulative_cost_advantage")' in d_source}}


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2))
