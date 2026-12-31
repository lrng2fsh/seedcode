"""Baseline C: exact deterministic symbolic arithmetic (correctness reference only).

This is not a learned system and must never be presented as learned
intelligence.  It is used to verify dataset targets and as a computational
control.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from seedcode.meshconcept.datasets.arithmetic import (
    PrimitiveSplit, primitive_target,
)
from seedcode.meshconcept.datasets.expressions import (
    ExpressionSuite, evaluate_expression,
)
from seedcode.meshconcept.evaluator import compute_metrics, evaluate_symbolic_suite


class SymbolicBaseline:
    name = "symbolic"
    learned = False

    def evaluate_primitive_split(self, op_name: str, split: PrimitiveSplit) -> dict[str, Any]:
        predictions = primitive_target(op_name, split.a, split.b)
        metrics = compute_metrics(predictions, split.target)
        metrics["verifies_dataset_targets"] = bool(
            np.array_equal(predictions, split.target))
        return metrics

    def evaluate_suite(self, suite: ExpressionSuite, *,
                       min_abs_denominator: float = 0.5) -> dict[str, Any]:
        return evaluate_symbolic_suite(suite, min_abs_denominator=min_abs_denominator)

    @staticmethod
    def evaluate_expression_targets(suite: ExpressionSuite, *,
                                    min_abs_denominator: float = 0.5) -> float:
        """Fraction of suite rows where independent symbolic evaluation matches stored targets."""
        matches = 0
        total = 0
        for case in suite.cases:
            env = {name: case.values[name].astype(np.float64) for name in case.input_names}
            values, valid = evaluate_expression(case.expression, env,
                                                min_abs_denominator=min_abs_denominator)
            matches += int(np.sum(valid & np.isclose(values, case.targets, atol=1e-9, rtol=0)))
            total += case.count
        return matches / max(total, 1)
