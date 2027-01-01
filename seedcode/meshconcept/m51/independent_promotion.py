"""Post-promotion correctness checks on fresh external observations."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def score_external_rows(concept, rows: Sequence[Mapping[str, Any]], *, target: str,
                        tolerance: float = 0.05) -> dict[str, Any]:
    inputs = tuple(concept.input_schema)
    categorical = concept.output_schema.get(target, {}).get("kind") == "categorical"
    evaluations = []
    seen = set()
    for row in rows:
        if target not in row or any(name not in row for name in inputs):
            continue
        key = tuple((name, row[name]) for name in inputs)
        if key in seen:
            continue
        seen.add(key)
        permitted = {name: row[name] for name in inputs}
        try:
            predicted = concept.predict(permitted)[target]
            actual = row[target]
            correct = predicted == actual if categorical else (
                math.isfinite(float(predicted)) and
                abs(float(predicted) - float(actual)) <= tolerance)
        except Exception:
            predicted = None; actual = row[target]; correct = False
        evaluations.append({"inputs": permitted, "prediction": predicted,
                            "observed": actual, "correct": bool(correct)})
    accuracy = sum(r["correct"] for r in evaluations) / len(evaluations) \
        if evaluations else None
    return {"n_unique": len(evaluations), "accuracy": accuracy,
            "all_correct": bool(evaluations) and all(r["correct"] for r in evaluations),
            "rows": evaluations}
