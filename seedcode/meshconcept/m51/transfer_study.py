"""Development-only matched-step neural transfer comparison."""
from __future__ import annotations

import json
import math
from pathlib import Path

from seedcode.meshconcept.m5.candidate_training import (
    _state_hash, train_neural_candidate,
)


def _rmse(concept, rows):
    errors = [float(concept.predict({"x": r["x"]})["y"] - r["y"]) ** 2
              for r in rows]
    return math.sqrt(sum(errors) / len(errors))


def run(seeds=(1101, 1102, 1103, 1104, 1105), *, steps=100, device="cpu"):
    schema = {"x": {"kind": "continuous"}}
    output = {"y": {"kind": "continuous"}}
    xs = [float(x) / 8.0 for x in range(-8, 9, 2)]
    ys = [x ** 3 for x in xs]
    related_y = ys[:]
    for i in range(0, len(ys) - 1, 2):
        related_y[i], related_y[i + 1] = related_y[i + 1], related_y[i]
    train = [{"x": x, "y": y} for x, y in zip(xs, ys)]
    related_rows = [{"x": x, "y": y} for x, y in zip(xs, related_y)]
    unrelated_rows = [{"x": x, "y": -y} for x, y in zip(xs, ys)]
    selection = [{"x": x / 8.0, "y": (x / 8.0) ** 3}
                 for x in range(-7, 8, 2)]
    final = [{"x": x / 8.0, "y": (x / 8.0) ** 3}
             for x in (-12, -10, 10, 12)]
    results = []
    for seed in seeds:
        common = dict(input_schema=schema, output_schema=output,
                      output_var="y", steps=steps, seed=seed, device=device,
                      early_stopping_patience=steps + 1)
        related, related_info = train_neural_candidate(rows=related_rows, **common)
        unrelated, unrelated_info = train_neural_candidate(rows=unrelated_rows, **common)
        related_hash = _state_hash(related.model)
        unrelated_hash = _state_hash(unrelated.model)
        for arm in ("scratch", "related", "unrelated", "frozen_feature"):
            source = related if arm in ("related", "frozen_feature") else (
                unrelated if arm == "unrelated" else None)
            model, info = train_neural_candidate(
                rows=train, selection_rows=selection,
                related_concept=source, freeze_features=arm == "frozen_feature",
                **common)
            results.append({"seed": seed, "arm": arm,
                            "optimizer_updates": info["training_steps"],
                            "training_examples": info["examples_seen"],
                            "target_training_seconds": info["training_seconds"],
                            "source_training_seconds": (
                                related_info["training_seconds"] if source is related else
                                unrelated_info["training_seconds"] if source is unrelated else 0.0),
                            "source_checkpoint_unchanged": (
                                _state_hash(related.model) == related_hash and
                                _state_hash(unrelated.model) == unrelated_hash),
                            "trainable_parameters": info["trainable_parameters"],
                            "development_rmse": _rmse(model, selection),
                            "final_extrapolation_rmse": _rmse(model, final),
                            "selected_step": info["selected_step"],
                            "checkpoint_sha256": info["checkpoint_sha256"]})
    return {"study_type": "development_smoke_not_confirmation",
            "task": "single synthetic cubic family with paired seeds",
            "source_budget_included_separately": True,
            "selection_and_final_inputs_disjoint": True,
            "rows": results}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
