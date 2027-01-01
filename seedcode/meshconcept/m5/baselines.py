"""Strong conventional baselines for M5 including M4 rediscovery without persistence."""
from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.investigator import Investigator
from seedcode.meshconcept.m5.acquisition_loop import make_public_client
from seedcode.meshconcept.m5.candidate_training import train_neural_candidate
from seedcode.meshconcept.m5.representation_selector import evaluate_concept_on_rows


def m4_rediscovery_without_acquisition(
    *, environment: str, scenario_seed: int, protocol: Mapping[str, Any],
    n_downstream_tasks: int = 3, max_experiments: int | None = None
) -> dict[str, Any]:
    """M4 discovery engine without permanent concept acquisition: rediscover from
    scratch for every downstream task; no registry persistence."""
    started = time.perf_counter()
    env_cfg = protocol.get("environment_config", {}).get(environment, {})
    budget = int(max_experiments or env_cfg.get("max_experiments",
                                                240 if environment == "categorical"
                                                else 200))
    total_experiments = 0; successes = 0; task_costs = []
    for task_idx in range(int(n_downstream_tasks)):
        client = IsolatedEnvironmentClient(environment=environment,
                                           scenario_seed=int(scenario_seed),
                                           sampling_seed=int((int(scenario_seed) *
                                                              1009 + 17 + task_idx * 37) %
                                                             (2**31 - 1)),
                                           max_experiments=budget)
        try:
            inv = Investigator(policy="adaptive", max_experiments=budget,
                               validation_experiments=6)
            res = inv.investigate(client)
        finally:
            client.close()
        exp = int(res.get("total_experiments", 0))
        total_experiments += exp
        success = bool(res.get("status") == "VALIDATED" and
                       res.get("discovered_relations"))
        successes += int(success)
        task_costs.append({"task": task_idx, "experiments": exp,
                           "status": res.get("status"), "success": success,
                           "wall_seconds": float(res.get("wall_seconds", 0.0))})
    return {
        "baseline": "m4_discovery_without_permanent_acquisition",
        "n_downstream_tasks": int(n_downstream_tasks),
        "downstream_success_rate": successes / max(1, int(n_downstream_tasks)),
        "total_experiments": int(total_experiments),
        "task_costs": task_costs,
        "concept_created": False,
        "wall_seconds": float(time.perf_counter() - started),
        "note": "Each downstream task reruns discovery from scratch; no concept is "
                "registered or retrieved.",
    }


def monolithic_neural_baseline(*, rows: Sequence[Mapping[str, Any]],
                               input_schema: Mapping[str, Any],
                               output_schema: Mapping[str, Any], target: str,
                               test_rows: Sequence[Mapping[str, Any]],
                               steps: int = 140, hidden_dim: int = 32,
                               device: str = "cpu", seed: int = 42
                               ) -> dict[str, Any]:
    started = time.perf_counter()
    concept, info = train_neural_candidate(
        rows=rows, input_schema=input_schema, output_schema=output_schema,
        output_var=target, hidden_dim=hidden_dim, n_layers=2, steps=steps,
        seed=seed, device=device)
    metrics = evaluate_concept_on_rows(concept, test_rows, output_var=target)
    return {
        "baseline": "conventional_monolithic_neural_predictor",
        "accuracy": float(metrics["accuracy"]), "rmse": float(metrics["rmse"]),
        "success": bool(metrics["success"]),
        "parameters": int(info.get("parameters", 0)),
        "training_steps": int(info.get("training_steps", 0)),
        "training_examples": int(info.get("examples_seen", 0)),
        "training_seconds": float(info.get("training_seconds", 0.0)),
        "wall_seconds": float(time.perf_counter() - started),
        "storage_bytes": int(4 * int(info.get("parameters", 0)) * 2),
    }


def symbolic_cache_baseline_from_trace(trace: Mapping[str, Any],
                                       validation_rows: Sequence[Mapping[str, Any]]
                                       ) -> dict[str, Any]:
    """Evaluate the symbolic representation only (persistent expression cache) from a
    factory result; no automatic representation selection."""
    objects = trace.get("_candidate_objects", {}) or {}
    sym = objects.get("symbolic")
    if sym is None:
        return {"baseline": "symbolic_discovery_with_persistent_expression_cache",
                "success": False, "accuracy": 0.0, "reason": "no_symbolic_expression"}
    target = str(trace.get("discovered_relationship", {}).get("target"))
    metrics = evaluate_concept_on_rows(sym, validation_rows, output_var=target)
    info = (trace.get("training_history", {}) or {}).get("symbolic", {})
    return {
        "baseline": "symbolic_discovery_with_persistent_expression_cache",
        "success": bool(metrics["success"]), "accuracy": float(metrics["accuracy"]),
        "rmse": float(metrics["rmse"]), "training_seconds":
            float(info.get("training_seconds", 0.0)), "parameters": 0,
        "storage_bytes": len(str(getattr(sym, "expression_spec", {}))),
    }


def fixed_representation_evaluation(trace: Mapping[str, Any],
                                    validation_rows: Sequence[Mapping[str, Any]]
                                    ) -> dict[str, Any]:
    objects = trace.get("_candidate_objects", {}) or {}
    target = str(trace.get("discovered_relationship", {}).get("target"))
    out = {}
    for name, concept in objects.items():
        if name not in ("symbolic", "neural", "hybrid", "compositional"):
            continue
        try:
            metrics = evaluate_concept_on_rows(concept, validation_rows,
                                               output_var=target)
            out[name] = {
                "representation_type": concept.representation_type,
                "accuracy": float(metrics["accuracy"]),
                "rmse": float(metrics["rmse"]),
                "success": bool(metrics["success"]),
            }
        except Exception as exc:
            out[name] = {"success": False, "error": str(exc), "accuracy": 0.0}
    selected_name = trace.get("_selected_name")
    if selected_name in objects:
        metrics = evaluate_concept_on_rows(objects[selected_name], validation_rows,
                                           output_var=target)
        out["automatic_selection"] = {
            "representation_type": objects[selected_name].representation_type,
            "selected_name": selected_name,
            "accuracy": float(metrics["accuracy"]),
            "rmse": float(metrics["rmse"]),
            "success": bool(metrics["success"]),
        }
    return out
