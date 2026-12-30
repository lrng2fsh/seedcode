"""Bounded explicit-rule learning for C1 pattern abstraction.

Rules contain variables, relations, constraints, a reusable procedure and
supporting evidence. Discovery searches a small bounded family of candidate
rule schemas; it never hardcodes per-example answers.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Sequence

MAX_PERIOD = 16
SHORTCUT_FAMILIES = ("copy_first", "copy_last", "majority")


@dataclass
class PatternRule:
    name: str
    family: str
    variables: dict[str, str]
    relationships: list[str]
    constraints: list[str]
    procedure: str
    source: str
    evidence: dict[str, Any]
    semantics: dict[str, Any] = None

    def __post_init__(self):
        if self.semantics is None:
            self.semantics = {
                "engine": "periodic_constraint_search" if self.family == "periodic" else "shortcut",
                "family": self.family,
                "max_period": MAX_PERIOD,
            }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TeacherSuppliedRule:
    rule: PatternRule


@dataclass
class DiscoveryResult:
    rule: PatternRule
    candidate_family_scores: dict[str, dict[str, Any]]
    candidates_evaluated: int
    wall_seconds: float


def rule_to_json(rule: PatternRule) -> str:
    return json.dumps(rule.to_dict(), sort_keys=True, separators=(",", ":"))


def rule_storage_bytes(rule: PatternRule) -> int:
    return len(rule_to_json(rule).encode("utf-8"))


def _periodic_candidates(sequence: Sequence[str], max_period: int = MAX_PERIOD):
    n = len(sequence)
    upper = min(max_period, max(1, n - 1))
    tested = 0
    candidates = []
    for period in range(1, upper + 1):
        tested += 1
        if all(sequence[i] == sequence[i - period] for i in range(period, n)):
            support = n - period
            candidates.append({
                "period": period,
                "support": support,
                "next": sequence[n - period],
                "description_length": period + 1,
            })
    return candidates, tested


def execute_periodic(sequence: Sequence[str], max_period: int = MAX_PERIOD) -> dict[str, Any]:
    """Execute the explicit periodic rule with bounded constrained search."""
    candidates, tested = _periodic_candidates(sequence, max_period)
    if not candidates:
        return {"prediction": None, "status": "abstain", "tested_hypotheses": tested,
                "admissible_candidates": 0, "selected_period": None,
                "competing_predictions": []}
    competing = sorted({item["next"] for item in candidates})
    if len(competing) > 1:
        return {
            "prediction": None,
            "status": "ambiguous_conflicting_predictions",
            "tested_hypotheses": tested,
            "admissible_candidates": len(candidates),
            "selected_period": None,
            "competing_predictions": competing,
            "competing_candidates": candidates,
        }
    selected = min(candidates, key=lambda item: (item["period"], item["description_length"]))
    return {
        "prediction": selected["next"],
        "status": "executed",
        "tested_hypotheses": tested,
        "admissible_candidates": len(candidates),
        "selected_period": selected["period"],
        "competing_predictions": competing,
        "selected_candidate": selected,
    }


def teacher_periodic_rule(evidence: dict[str, Any] | None = None) -> PatternRule:
    return PatternRule(
        name="periodic_abstraction_teacher_v1",
        family="periodic",
        variables={"sequence": "list[symbol]", "P": "period symbols", "p": "integer period"},
        relationships=[
            "forall i >= p: sequence[i] == sequence[i - p]",
            "next_symbol = sequence[len(sequence) mod p]",
        ],
        constraints=["1 <= p <= min(max_period, len(sequence)-1)",
                     "at least one observed repetition supports p",
                     "prefer smallest p when multiple periods fit"],
        procedure="bounded periodic constraint search -> repeat base period -> next symbol",
        source="teacher_supplied",
        evidence=evidence or {"method": "teacher supplied abstract schema", "independent_solver_checked": True},
    )


def _download_shortcut(family: str, sequence: Sequence[str]) -> str | None:
    if not sequence:
        return None
    if family == "copy_first":
        return sequence[0]
    if family == "copy_last":
        return sequence[-1]
    if family == "majority":
        counts: dict[str, int] = {}
        for symbol in sequence:
            counts[symbol] = counts.get(symbol, 0) + 1
        return min(counts, key=lambda symbol: (-counts[symbol], symbol))
    raise ValueError(f"Unknown shortcut family: {family}")


def _predict_family(family: str, sequence: Sequence[str], max_period: int) -> dict[str, Any]:
    if family == "periodic":
        return execute_periodic(sequence, max_period=max_period)
    return {"prediction": _download_shortcut(family, sequence),
            "status": "executed", "tested_hypotheses": 1}


def discover_pattern_rule(examples: list[tuple[str, str]], *,
                          max_period: int = MAX_PERIOD,
                          verification_examples: list[tuple[str, str]] | None = None) -> DiscoveryResult:
    """Discover a reusable pattern rule from a bounded family of schemas.

    Teaching examples are supervised (prompt sequence + next symbol). Candidate
    families are only: periodic constrained search and three deterministic
    copy shortcuts. Verification examples are used to reject overfit schemas.
    """
    start = time.perf_counter()
    families = ("periodic", *SHORTCUT_FAMILIES)
    family_scores: dict[str, dict[str, Any]] = {}
    candidates_evaluated = 0
    verification_examples = verification_examples or examples
    for family in families:
        correct = 0
        for sequence, expected in examples:
            prediction = _predict_family(family, sequence, max_period)
            candidates_evaluated += int(prediction.get("tested_hypotheses", 1))
            correct += int(prediction["prediction"] == expected)
        verification_correct = 0
        for sequence, expected in verification_examples:
            prediction = _predict_family(family, sequence, max_period)
            candidates_evaluated += int(prediction.get("tested_hypotheses", 1))
            verification_correct += int(prediction["prediction"] == expected)
        family_scores[family] = {
            "teaching_accuracy": correct / len(examples) if examples else 0.0,
            "verification_accuracy": verification_correct / len(verification_examples)
            if verification_examples else 0.0,
            "description_length": 8 if family == "periodic" else 1,
            "correct": correct, "verification_correct": verification_correct,
        }
    # Require verification performance first, then prefer compact correct schemas.
    best = max(families, key=lambda family: (
        family_scores[family]["verification_accuracy"],
        family_scores[family]["teaching_accuracy"],
        -family_scores[family]["description_length"],
        1 if family == "periodic" else 0,
    ))
    if best == "periodic":
        rule = teacher_periodic_rule({
            "method": "bounded schema discovery",
            "candidate_families": list(families),
            "family_scores": family_scores,
            "teaching_examples": len(examples),
            "verification_examples": len(verification_examples),
            "candidates_evaluated": candidates_evaluated,
            "search_space": f"period 1..{max_period} plus 3 copy shortcuts",
        })
        rule.source = "automatically_discovered"
        rule.name = "periodic_abstraction_discovered_v1"
    else:
        rule = PatternRule(
            name=f"discovered_{best}_v1", family=best,
            variables={"sequence": "list[symbol]"},
            relationships=[f"next_symbol = {best}(sequence)"],
            constraints=["no periodic period within bound passed verification"],
            procedure=best,
            source="automatically_discovered",
            evidence={"family_scores": family_scores,
                      "candidates_evaluated": candidates_evaluated},
        )
    return DiscoveryResult(
        rule=rule,
        candidate_family_scores=family_scores,
        candidates_evaluated=candidates_evaluated,
        wall_seconds=time.perf_counter() - start,
    )


def rule_from_json(payload: str | dict[str, Any]) -> PatternRule:
    data = json.loads(payload) if isinstance(payload, str) else payload
    return PatternRule(**data)


def execute_serialized_rule(payload: str | dict[str, Any],
                             sequence: Sequence[str]) -> dict[str, Any]:
    """Restore executable rule semantics from JSON and run the same engine."""
    return execute_rule(rule_from_json(payload), sequence)


def execute_rule(rule: PatternRule | dict[str, Any], sequence: Sequence[str]) -> dict[str, Any]:
    if isinstance(rule, dict):
        rule = rule_from_json(rule)
    if rule.family == "periodic":
        semantics = rule.semantics or {}
        return execute_periodic(sequence, max_period=int(semantics.get("max_period", MAX_PERIOD)))
    if rule.family in SHORTCUT_FAMILIES:
        return {"prediction": _download_shortcut(rule.family, sequence),
                "status": "executed", "tested_hypotheses": 1,
                "admissible_candidates": 1, "selected_period": None,
                "competing_predictions": []}
    raise ValueError(f"Unsupported rule family: {rule.family}")
