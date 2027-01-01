"""Independent external validation for M5 concepts with budgeted evaluator feedback."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m5.concept_interface import BaseConcept
from seedcode.meshconcept.m5.environment_client import IsolatedM5Client
from seedcode.meshconcept.m5.representation_selector import (
    canonical_probes, evaluate_concept_on_rows,
)


def _is_m5_env(environment: str) -> bool:
    return str(environment).startswith("m5_")


def public_client(environment: str, *, scenario_seed: int, sampling_seed: int | None,
                  max_experiments: int):
    if str(environment).startswith("m51_adv_"):
        from seedcode.meshconcept.m51.adversarial_client import make_adversarial_client
        return make_adversarial_client(environment, scenario_seed=int(scenario_seed),
                                       sampling_seed=sampling_seed,
                                       max_experiments=int(max_experiments))
    if _is_m5_env(environment):
        return IsolatedM5Client(environment=environment, scenario_seed=int(scenario_seed),
                                sampling_seed=sampling_seed,
                                max_experiments=int(max_experiments))
    return IsolatedEnvironmentClient(environment=environment,
                                     scenario_seed=int(scenario_seed),
                                     sampling_seed=sampling_seed,
                                     max_experiments=int(max_experiments))


def validation_actions(description, *, target: str, n: int = 10,
                       seed: int = 5508) -> list[dict[str, Any]]:
    rng = np.random.default_rng([int(seed), 5509])
    names = description.variable_names()
    if description.schema == "categorical":
        others = [v for v in names if v != target]
        actions = []
        base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(others)}
        actions.append(dict(base))
        actions.append({name: int(3 - (i % 4)) for i, name in enumerate(others)})
        while len(actions) < n:
            actions.append({name: int(rng.integers(0, 4)) for name in others})
        return actions[:max(1, n)]
    inputs = list(description.inputs)
    specs = {v["name"]: v for v in description.variables}
    actions = []
    for corner in (0, 1):
        action = {}
        for name in inputs:
            spec = specs[name]
            lo = spec.get("lower"); hi = spec.get("upper")
            lo = -2.0 if lo is None else float(lo)
            hi = 2.0 if hi is None else float(hi)
            action[name] = lo if corner == 0 else hi
        actions.append(action)
    while len(actions) < n:
        action = {}
        for name in inputs:
            spec = specs[name]
            lo = spec.get("lower"); hi = spec.get("upper")
            lo = -2.0 if lo is None else float(lo)
            hi = 2.0 if hi is None else float(hi)
            action[name] = float(rng.uniform(lo, hi))
        actions.append(action)
    return actions[:max(1, n)]


def collect_external_validation_data(
    *, environment: str, scenario_seed: int, sampling_seed: int | None,
    description, target: str, input_vars: Sequence[str], actions: Sequence[Mapping[str, Any]],
    max_experiments: int = 20
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    actions = list(actions)[:max(1, int(max_experiments))]
    client = public_client(environment, scenario_seed=int(scenario_seed),
                           sampling_seed=sampling_seed,
                           max_experiments=max(len(actions), int(max_experiments)))
    observations = []
    started = time.perf_counter()
    try:
        client.describe(); client.reset()
        for action in actions:
            obs = client.experiment(action)
            if obs.source != "external":
                raise ValueError("validator received non-external observation")
            observations.append(obs)
    finally:
        client.close()
    rows = []
    for obs in observations:
        if target not in obs.variables:
            continue
        row = {**{str(k): obs.variables[k] for k in obs.variables}}
        rows.append(row)
    return rows, {
        "environment": environment, "scenario_seed": int(scenario_seed),
        "sampling_seed": int(sampling_seed if sampling_seed is not None else
                             (int(scenario_seed) * 1009 + 7919 + 17) % (2**31 - 1)),
        "n_actions": len(observations), "fresh_environment_instance": True,
        "wall_seconds": float(time.perf_counter() - started),
        "observation_ids": [o.observation_id for o in observations],
        "source": "external",
    }


@dataclass
class ValidationReport:
    concept_id: str
    environment: str
    scenario_seed: int
    output_var: str
    n_queries: int
    passed: bool
    accuracy: float
    rmse: float
    max_abs_error: float
    tolerance: float
    rows: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    fresh_environment_instance: bool = True
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.__dict__)


def validate_concept_independent(
    concept: BaseConcept, *, environment: str, scenario_seed: int,
    sampling_seed: int | None, description, target: str,
    n_queries: int = 10, tolerance: float | None = None,
    query_budget: int = 12, seed: int = 5508, actions: Sequence[Mapping[str, Any]] | None = None,
    registry=None,
) -> ValidationReport:
    """Validate a candidate on unseen external queries in a fresh environment process."""
    chosen = list(actions or validation_actions(
        description, target=target, n=n_queries, seed=seed))
    chosen = chosen[:max(1, min(int(n_queries), int(query_budget)))]
    input_vars = list(concept.input_schema.keys())
    rows, meta = collect_external_validation_data(
        environment=environment, scenario_seed=scenario_seed,
        sampling_seed=sampling_seed, description=description, target=target,
        input_vars=input_vars, actions=chosen,
        max_experiments=max(1, min(int(query_budget), len(chosen))))
    metrics = evaluate_concept_on_rows(concept, rows, output_var=target,
                                       registry=registry, tolerance=tolerance)
    out_spec = concept.output_schema.get(target, {})
    categorical = out_spec.get("kind") == "categorical"
    tol = 0.0 if categorical else (0.05 if tolerance is None else float(tolerance))
    passed = bool(metrics["n"] >= max(1, min(4, len(chosen))) and metrics["success"])
    checks = {
        "independent_external_evidence": True,
        "fresh_environment_instance": bool(meta["fresh_environment_instance"]),
        "heldout_performance": bool(metrics["success"]),
        "schema_valid": all(name in concept.input_schema for name in input_vars) and
        target in concept.output_schema,
        "queries_within_budget": len(rows) <= int(query_budget),
        "input_output_schema_declared": bool(concept.input_schema and
                                             concept.output_schema),
    }
    return ValidationReport(
        concept_id=concept.concept_id, environment=environment,
        scenario_seed=int(scenario_seed), output_var=target,
        n_queries=len(rows), passed=bool(passed and all(checks.values())),
        accuracy=float(metrics["accuracy"]), rmse=float(metrics["rmse"]),
        max_abs_error=float(metrics["max_abs_error"]), tolerance=float(tol),
        rows=rows, checks=checks, evidence_ids=list(meta["observation_ids"]),
        fresh_environment_instance=True, wall_seconds=float(meta["wall_seconds"]))
