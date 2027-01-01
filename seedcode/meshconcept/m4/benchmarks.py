"""M4 benchmark construction, scoring, selection-policy tests and diagnosis cases.

Benchmark/evaluator code may inspect hidden ground truth through the oracle, but never
passes hidden data into agent objects.  Agent-facing modules never import this module.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.environments import oracle
from seedcode.meshconcept.m4.environments.isolation import (
    IsolatedEnvironmentClient, VariableRelabelingClient,
)
from seedcode.meshconcept.m4.experiment_designer import (
    POLICIES, posterior_weights, select_action,
)
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.hypothesis_language import CATEGORICAL_PRIMITIVES
from seedcode.meshconcept.m4.investigator import Investigator

CATEGORICAL_ABSTAIN_PROFILES = ("outside_language", "unidentifiable", "changing")
CATEGORICAL_IDENTIFIABLE_PROFILES = (
    "in_language_atomic", "in_language_conjunction", "in_language_switch",
    "composition", "multiple_in_language", "misleading",
)
NUMERICAL_ABSTAIN_PROFILES = ("outside_language", "unidentifiable", "changing")
NUMERICAL_IDENTIFIABLE_PROFILES = (
    "linear", "quadratic", "threshold_relu", "interaction", "saturation",
    "conditional_linear", "misleading",
)
PHYSICS_PROFILES = ("physics",)


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0, "values": []}
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        "n": len(clean), "values": [float(v) for v in clean],
    }


def relation_f1(truth_vars: Sequence[str], discovered_vars: Sequence[str]) -> dict[str, float]:
    t = set(str(v) for v in truth_vars)
    d = set(str(v) for v in discovered_vars)
    tp = len(t & d); fp = len(d - t); fn = len(t - d)
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if not t else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else (1.0 if not t and not d else 0.0))
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tp": tp, "fp": fp, "fn": fn}


def _categorical_validation_grid(names: Sequence[str], target: str, *, seed: int,
                                 n_random: int = 64) -> list[dict[str, int]]:
    others = [str(v) for v in names if str(v) != str(target)]
    actions: list[dict[str, int]] = []
    seen: set[tuple[int, ...]] = set()
    base = [int((i * 3 + 1) % 4) for i in range(len(others))]

    def add(vals: list[int]) -> None:
        key = tuple(vals)
        if key in seen:
            return
        seen.add(key)
        actions.append({name: int(vals[i]) for i, name in enumerate(others)})

    for ia in range(len(others)):
        for ib in range(ia + 1, len(others)):
            for va in range(4):
                for vb in range(4):
                    vals = list(base)
                    vals[ia] = va; vals[ib] = vb
                    add(vals)
    rng = np.random.default_rng([int(seed), 7711])
    for _ in range(int(n_random)):
        add([int(rng.integers(0, 4)) for _ in others])
    return actions


def _continuous_validation_inputs(description, *, seed: int, n_random: int = 160
                                  ) -> list[dict[str, float]]:
    specs = {v["name"]: v for v in description.variables}
    input_names = list(description.inputs)
    bounds = []
    for name in input_names:
        lo, hi = specs[name].get("lower"), specs[name].get("upper")
        bounds.append((float(lo if lo is not None else -2.0),
                       float(hi if hi is not None else 2.0)))
    rows: list[dict[str, float]] = []
    if input_names:
        for corner in (0, 1):
            rows.append({name: (bounds[i][0] if corner == 0 else bounds[i][1])
                         for i, name in enumerate(input_names)})
        rows.append({name: float(np.clip(0.0, bounds[i][0], bounds[i][1]))
                     for i, name in enumerate(input_names)})
    rng = np.random.default_rng([int(seed), 7712])
    for _ in range(int(n_random)):
        rows.append({name: float(rng.uniform(bounds[i][0], bounds[i][1]))
                     for i, name in enumerate(input_names)})
    return rows


def _categorical_truth_equivalent(hypothesis: Hypothesis, environment: str, seed: int,
                                  target: str, names: Sequence[str]) -> dict[str, Any]:
    actions = _categorical_validation_grid(names, target, seed=seed)
    mapping = {name: np.asarray([a[name] for a in actions], dtype=np.int64)
               for name in names if name != target}
    preds = hypothesis.predict_batch(mapping)
    truth = oracle.true_values(environment, seed, target, actions)
    truth_arr = np.asarray(truth, dtype=np.int64)
    mismatches = int(np.sum(preds != truth_arr))
    return {"equivalent": bool(mismatches == 0), "n_validation_points": len(actions),
            "mismatches": mismatches}


def _continuous_truth_equivalent(hypothesis: Hypothesis, environment: str, seed: int,
                                 output: str, description,
                                 tolerance: float = 0.05) -> dict[str, Any]:
    rows = _continuous_validation_inputs(description, seed=seed)
    mapping = {name: np.asarray([row[name] for row in rows], dtype=np.float64)
               for name in description.inputs}
    preds = hypothesis.predict_batch(mapping)
    truth = np.asarray(oracle.true_values(environment, seed, output, rows),
                       dtype=np.float64)
    errors = np.abs(preds - truth)
    return {"equivalent": bool(np.all(errors <= tolerance)),
            "max_abs_error": float(np.max(errors)) if len(errors) else 0.0,
            "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else 0.0,
            "n_validation_points": len(rows)}


def score_result(result: Mapping[str, Any], environment: str, seed: int, *,
                 name_map_to_original: Mapping[str, str] | None = None,
                 tolerance: float = 0.05) -> dict[str, Any]:
    """Score an agent result against hidden ground truth via the evaluator oracle."""
    truth = oracle.ground_truth(environment, seed)
    profile = str(truth.get("profile"))
    identifiable = bool(truth.get("identifiable", True))
    status = str(result.get("status"))
    discovered_models = [Hypothesis.from_dict(item)
                         for item in result.get("discovered_relations", [])]
    if name_map_to_original:
        discovered_models = [h.permute_variables(name_map_to_original)
                             for h in discovered_models]
    discovered_count = len(discovered_models)
    validation_passed = bool(result.get("validation_passed", False))
    common: dict[str, Any] = {
        "environment": environment, "seed": int(seed), "profile": profile,
        "identifiable": identifiable, "status": status,
        "status_boundary": ("NO_RELATIONSHIP" if profile == "no_relation" else
                            "ABSTAIN" if profile in CATEGORICAL_ABSTAIN_PROFILES or
                            profile in NUMERICAL_ABSTAIN_PROFILES else
                            "DISCOVERY"),
        "discovered_count": discovered_count,
        "validation_passed": validation_passed,
        "experiments_used": int(result.get("experiments_used", 0)),
        "validation_experiments": int(result.get("validation_experiments", 0)),
        "total_experiments": int(result.get("total_experiments", 0)),
        "total_queries_including_initial": int(result.get(
            "total_queries_including_initial", 0)),
        "initial_observations": int(result.get("initial_observations", 0)),
        "wall_seconds": float(result.get("wall_seconds", 0.0)),
        "policy": result.get("policy"),
        "trace_has_required_fields": bool(isinstance(result.get("trace"), Mapping) and
                                          all(k in result["trace"] for k in (
                                              "initial_observation", "existing_prediction",
                                              "prediction_failure", "competing_hypotheses",
                                              "selected_experiment", "observed_result",
                                              "evidence_update", "rejected_explanations",
                                              "final_discovered_relationship",
                                              "independent_validation"))),
    }
    if profile == "no_relation":
        success = bool(status == "NO_RELATIONSHIP" and discovered_count == 0 and
                       validation_passed)
        false_validation = bool(discovered_count > 0 or status == "VALIDATED")
        return {**common, "discovery_success": success, "abstention_correct": success,
                "abstention_expected": False, "no_relation_correct": success,
                "false_validation": false_validation, "false_discovery": bool(
                    discovered_count > 0), "relevant_variable_f1": 1.0,
                "relation_matches": [], "recommended_abstention": None}
    if profile in CATEGORICAL_ABSTAIN_PROFILES or profile in NUMERICAL_ABSTAIN_PROFILES:
        if profile == "outside_language":
            expected_abstain = ("OUTSIDE_HYPOTHESIS_LANGUAGE" in status or
                                "SEARCH_EXHAUSTED" in status)
        elif profile == "unidentifiable":
            expected_abstain = "UNIDENTIFIABLE" in status
        else:
            expected_abstain = ("CHANGING_CONDITIONS" in status or
                                "UNIDENTIFIABLE" in status)
        false_validation = bool(discovered_count > 0 or status == "VALIDATED")
        success = bool(expected_abstain and discovered_count == 0 and not false_validation)
        return {**common, "discovery_success": success, "abstention_correct": bool(
            expected_abstain), "abstention_expected": True, "no_relation_correct": False,
                "false_validation": false_validation, "false_discovery": bool(
                    discovered_count > 0), "relevant_variable_f1": None,
                "relation_matches": [], "recommended_abstention": profile,
                "search_exhaustion_distinguished": bool(
                    profile == "outside_language" and
                    ("OUTSIDE_HYPOTHESIS_LANGUAGE" in status or
                     "SEARCH_EXHAUSTED" in status))}
    # Identifiable in-language (categorical / numerical / physics).
    truth_relations = list(truth.get("relations", []))
    truth_by_output: dict[str, list[dict[str, Any]]] = {}
    for rel in truth_relations:
        truth_by_output.setdefault(str(rel["output"]), []).append(rel)
    discovered_by_output: dict[str, list[Hypothesis]] = {}
    for hyp in discovered_models:
        discovered_by_output.setdefault(hyp.output, []).append(hyp)
    relation_matches: list[dict[str, Any]] = []
    all_equivalent = True
    all_present = True
    outputs_match = set(discovered_by_output.keys()) == set(truth_by_output.keys())
    truth_var_union: list[str] = []
    discovered_var_union: list[str] = []
    for output, rels in truth_by_output.items():
        truth_rel = rels[0]
        truth_inputs = [str(v) for v in truth_rel.get("input_vars", [])]
        truth_var_union.extend(truth_inputs)
        found = discovered_by_output.get(output, [])
        if len(found) != 1:
            all_present = False
            all_equivalent = False
            relation_matches.append({
                "output": output, "present": False, "equivalent": False,
                "truth": copy.deepcopy(truth_rel),
                "discovered": [h.to_dict() for h in found],
                "truth_input_vars": truth_inputs,
            })
            continue
        hyp = found[0]
        discovered_var_union.extend(hyp.input_vars)
        if environment == "categorical":
            equiv = _categorical_truth_equivalent(
                hyp, environment, seed, output, [f"v{i}" for i in range(8)])
        else:
            description = _build_public_description(environment)
            equiv = _continuous_truth_equivalent(hyp, environment, seed, output,
                                                 description, tolerance=tolerance)
        var_f1 = relation_f1(truth_inputs, hyp.input_vars)
        relation_matches.append({
            "output": output, "present": True, **equiv,
            "truth": copy.deepcopy(truth_rel),
            "discovered": hyp.to_dict(include_metadata=False),
            "truth_input_vars": truth_inputs,
            "discovered_input_vars": hyp.input_vars,
            "variable_f1": var_f1,
        })
        all_equivalent = all_equivalent and bool(equiv.get("equivalent"))
        all_present = all_present and bool(equiv.get("equivalent"))
    # Extra discovered relations not matching any truth output make validation false.
    if not outputs_match:
        all_equivalent = False
    micro = relation_f1(truth_var_union, discovered_var_union)
    success = bool(status == "VALIDATED" and validation_passed and outputs_match and
                   all_present and all_equivalent)
    false_validation = bool(
        (status in ("VALIDATED", "PARTIAL") and discovered_count > 0 and
         not all_equivalent) or
        (status == "VALIDATED" and not success))
    physics_metrics = None
    if environment == "physics" and discovered_models:
        hyp = discovered_models[0]
        hidden = truth.get("hidden_parameters", {})
        params = hyp.spec.get("params", {}) or {}
        if hyp.template == "physics_friction" and hidden:
            m_true = float(hidden.get("mass", 0.0))
            f_true = float(hidden.get("friction_force_product", 0.0))
            m_est = float(params.get("m", 0.0))
            f_est = float(params.get("f", 0.0))
            physics_metrics = {
                "template_is_physics": True,
                "mass_relative_error": abs(m_est - m_true) / max(abs(m_true), 1e-9),
                "friction_product_relative_error": abs(f_est - f_true) / max(abs(f_true),
                                                                             1e-9),
                "mass_identified": bool(abs(m_est - m_true) / max(abs(m_true), 1e-9) < 0.05),
                "friction_product_identified": bool(
                    abs(f_est - f_true) / max(abs(f_true), 1e-9) < 0.05),
                "mu_g_equivalence_class_reported": bool(
                    "equivalence" in str(hyp.metadata).lower()),
            }
        else:
            physics_metrics = {"template_is_physics": False}
    return {**common, "discovery_success": success, "abstention_correct": False,
            "abstention_expected": False, "no_relation_correct": False,
            "false_validation": false_validation,
            "false_discovery": bool(not success and discovered_count > 0 and
                                    status in ("VALIDATED", "PARTIAL")),
            "relevant_variable_f1": float(micro["f1"]),
            "relevant_variable_metrics": micro,
            "relation_matches": relation_matches,
            "outputs_match": bool(outputs_match),
            "physics_metrics": physics_metrics,
            "recommended_abstention": None}


def _build_public_description(environment: str):
    from seedcode.meshconcept.m4.observation import EnvironmentDescription
    if environment == "categorical":
        names = [f"v{i}" for i in range(8)]
        return EnvironmentDescription(
            environment="categorical", schema="categorical",
            variables=[{"name": n, "kind": "categorical", "values": [0, 1, 2, 3],
                        "manipulable": True} for n in names],
            inputs=[], outputs=[], manipulable=names, max_experiments=0,
            initial_observations=0)
    if environment == "numerical":
        inputs = [f"x{i}" for i in range(6)]
        outputs = ["y0", "y1"]
        return EnvironmentDescription(
            environment="numerical", schema="continuous",
            variables=([{"name": n, "kind": "continuous", "lower": -2.0, "upper": 2.0,
                         "manipulable": True} for n in inputs] +
                       [{"name": n, "kind": "continuous", "lower": None, "upper": None,
                         "manipulable": False} for n in outputs]),
            inputs=inputs, outputs=outputs, manipulable=inputs, max_experiments=0,
            initial_observations=0)
    if environment == "physics":
        inputs = ["x0", "x1"]
        return EnvironmentDescription(
            environment="physics", schema="continuous",
            variables=([{"name": "x0", "kind": "continuous", "lower": -12.0,
                         "upper": 12.0, "manipulable": True},
                        {"name": "x1", "kind": "continuous", "lower": -6.0,
                         "upper": 6.0, "manipulable": True},
                        {"name": "y0", "kind": "continuous", "lower": None,
                         "upper": None, "manipulable": False}]),
            inputs=inputs, outputs=["y0"], manipulable=inputs, max_experiments=0,
            initial_observations=0)
    raise ValueError(environment)


# ---------------------------------------------------------------------------
# Experiment selection policy comparison (Stage C / Gate D evidence)
# ---------------------------------------------------------------------------

def _random_categorical_hypothesis(rng: np.random.Generator, output: str = "v6",
                                   inputs: Sequence[str] | None = None) -> Hypothesis:
    names = list(inputs or [f"v{i}" for i in range(6)])
    template = str(rng.choice(["atomic", "conjunction_gated", "switch"]))
    target = "v6"
    if template == "atomic":
        parent = str(names[int(rng.integers(0, len(names)))])
        prim = dict(CATEGORICAL_PRIMITIVES[int(rng.integers(0, len(
            CATEGORICAL_PRIMITIVES)))])
        spec = {"kind": "categorical", "template": "atomic", "output": target,
                "input_vars": [parent], "primitive": prim}
    elif template == "conjunction_gated":
        pair = rng.choice(names, size=2, replace=False).tolist()
        i, j = str(pair[0]), str(pair[1])
        prim = dict(CATEGORICAL_PRIMITIVES[int(rng.integers(0, len(
            CATEGORICAL_PRIMITIVES)))])
        spec = {"kind": "categorical", "template": "conjunction_gated",
                "output": target, "input_vars": [i, j],
                "gate_thresholds": {i: int(rng.integers(1, 4)),
                                    j: int(rng.integers(1, 4))},
                "primitive": prim, "fallback": "identity_on_first"}
    else:
        pair = rng.choice(names, size=2, replace=False).tolist()
        fvar, cvar = str(pair[0]), str(pair[1])
        a = dict(CATEGORICAL_PRIMITIVES[int(rng.integers(0, len(
            CATEGORICAL_PRIMITIVES)))])
        b = dict(CATEGORICAL_PRIMITIVES[int(rng.integers(0, len(
            CATEGORICAL_PRIMITIVES)))])
        spec = {"kind": "categorical", "template": "switch", "output": target,
                "input_vars": [fvar, cvar], "function_var": fvar,
                "context_var": cvar, "threshold": int(rng.integers(1, 4)),
                "if_primitive": a, "else_primitive": b}
    return Hypothesis(spec=spec)


def _action_predictions(hypotheses: Sequence[Hypothesis],
                        actions: Sequence[Mapping[str, Any]]) -> np.ndarray:
    matrix = np.zeros((len(hypotheses), len(actions)), dtype=np.int64)
    mapping = {name: np.asarray([a.get(name, 0) for a in actions], dtype=np.int64)
               for name in ("v0", "v1", "v2", "v3", "v4", "v5")}
    for idx, hyp in enumerate(hypotheses):
        matrix[idx] = hyp.predict_batch(mapping)
    return matrix


def run_experiment_selection_comparison(*, n_tasks: int = 12, budget: int = 20,
                                        seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 7701])
    input_names = [f"v{i}" for i in range(6)]
    task_specs: list[dict[str, Any]] = []
    for task_idx in range(int(n_tasks)):
        true_h = _random_categorical_hypothesis(rng)
        candidates = [true_h]
        seen = {true_h.canonical_key()}
        attempts = 0
        while len(candidates) < 8 and attempts < 200:
            attempts += 1
            h = _random_categorical_hypothesis(rng)
            key = h.canonical_key()
            if key in seen:
                continue
            # Require some observational overlap not trivially distinct from true on all
            # random points; this creates a genuine information-gathering challenge.
            seen.add(key); candidates.append(h)
        # Random action pool for experiment selection (full assignments to public inputs).
        actions = []
        seen_actions = set()
        for _ in range(220):
            action = {name: int(rng.integers(0, 4)) for name in input_names}
            key = tuple(action[n] for n in input_names)
            if key in seen_actions:
                continue
            seen_actions.add(key); actions.append(action)
        # Evaluation pool spans every pair combination (language max 2 parents).
        eval_actions = []
        eval_seen = set()
        base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(input_names)}
        for ia in range(len(input_names)):
            for ib in range(ia + 1, len(input_names)):
                for va in range(4):
                    for vb in range(4):
                        action = dict(base)
                        action[input_names[ia]] = va; action[input_names[ib]] = vb
                        key = tuple(action[n] for n in input_names)
                        if key not in eval_seen:
                            eval_seen.add(key); eval_actions.append(action)
        eval_matrix = _action_predictions(candidates, eval_actions)
        task_specs.append({
            "task_id": f"task{task_idx}", "true": true_h, "candidates": candidates,
            "actions": actions, "eval_matrix": eval_matrix,
            "true_eval_row": eval_matrix[0],
        })
    results: dict[str, Any] = {}
    curves: dict[str, list[float]] = {}
    for policy in POLICIES:
        policy_rng = np.random.default_rng([int(seed), 7702])
        steps_list: list[int] = []; success_list: list[float] = []
        redundant_list: list[int] = []; prediction_counts: list[int] = []
        wall_list: list[float] = []
        entropy_after: list[float] = []
        solved_by_step = np.zeros(int(budget) + 1, dtype=np.float64)
        for task in task_specs:
            candidates = list(task["candidates"])
            eval_matrix = task["eval_matrix"]
            true_h = task["true"]
            history: list[dict[str, Any]] = []
            available = list(task["actions"])
            steps = 0; redundant = 0; prediction_count = 0
            started = time.perf_counter()
            while steps < int(budget):
                # Remaining hypotheses have identical predictions on evaluation pool?
                rows = [eval_matrix[i] for i in range(len(candidates))]
                unique_behaviours = {row.tobytes() for row in rows}
                if len(unique_behaviours) <= 1:
                    break
                choose_from = [a for a in available
                               if all(_key(a) != _key(h)
                                      for h in history)] or available
                weights = posterior_weights(candidates, complexity_penalty=0.2)
                selection = select_action(
                    choose_from, candidates, policy, history_actions=history,
                    weights=weights, variable_names=input_names, rng=policy_rng)
                action = selection.action
                entropy_before = _prediction_entropy(candidates, action, weights)
                y_true = int(true_h.predict_mapping(action))
                prediction_count += len(candidates)
                new_candidates = [h for h in candidates
                                  if int(h.predict_mapping(action)) == y_true]
                entropy_after_val = _prediction_entropy(
                    new_candidates, action, posterior_weights(new_candidates,
                                                              complexity_penalty=0.2)) \
                    if new_candidates else 0.0
                if len(new_candidates) == len(candidates) or (
                        history and _key(action) in {_key(h) for h in history}):
                    redundant += 1
                candidates = new_candidates if new_candidates else candidates
                history.append(action)
                steps += 1
            rows = [eval_matrix[i] for i in range(len(candidates))]
            final_unique = {row.tobytes() for row in rows}
            success = bool(len(final_unique) == 1 and
                           next(iter(final_unique)) == task["true_eval_row"].tobytes())
            steps_list.append(steps); success_list.append(float(success))
            redundant_list.append(redundant); prediction_counts.append(prediction_count)
            wall_list.append(time.perf_counter() - started)
            if candidates:
                entropy_after.append(float(_posterior_entropy(
                    posterior_weights(candidates, complexity_penalty=0.2))))
            for t in range(steps, int(budget) + 1):
                solved_by_step[t] += float(success)
        curves[policy] = [float(v / max(1, len(task_specs)))
                          for v in solved_by_step.tolist()]
        results[policy] = {
            "experiments": _mean_std(steps_list),
            "success_rate": _mean_std(success_list),
            "redundant_actions": _mean_std(redundant_list),
            "predictions_evaluated": _mean_std(prediction_counts),
            "wall_seconds": _mean_std(wall_list),
            "final_posterior_entropy": _mean_std(entropy_after),
            "solved_by_step": curves[policy],
        }
    adaptive_steps = results.get("adaptive", {}).get("experiments", {}).get("mean")
    random_steps = results.get("random", {}).get("experiments", {}).get("mean")
    comparison = {
        "n_tasks": int(n_tasks), "budget": int(budget), "seed": int(seed),
        "policies": results, "efficiency_curves": curves,
        "adaptive_vs_random_experiment_reduction": (
            float(1.0 - adaptive_steps / random_steps)
            if adaptive_steps is not None and random_steps not in (None, 0) else None),
    }
    return comparison


def _key(action: Mapping[str, Any]) -> str:
    return ",".join(f"{k}:{action[k]}" for k in sorted(action))


def _prediction_entropy(hypotheses: Sequence[Hypothesis], action: Mapping[str, Any],
                        weights: np.ndarray) -> float:
    if not hypotheses:
        return 0.0
    groups: dict[int, float] = {}
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(w.sum()))
    for h, weight in zip(hypotheses, w):
        y = int(h.predict_mapping(action))
        groups[y] = groups.get(y, 0.0) + float(weight)
    return float(-sum(p * math.log(max(p, 1e-12)) for p in groups.values()))


def _posterior_entropy(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(w.sum()))
    return float(-sum(float(p) * math.log(max(float(p), 1e-12))
                      for p in w if p > 1e-12))


# ---------------------------------------------------------------------------
# Failure-diagnosis benchmark cases (Gate B)
# ---------------------------------------------------------------------------

def build_diagnosis_brief(environment: str, seed: int, case_kind: str
                          ) -> dict[str, Any]:
    """Build an existing-knowledge prior for a controlled diagnosis case."""
    truth = oracle.ground_truth(environment, seed)
    profile = str(truth["profile"])
    relations = list(truth.get("relations", []))
    prior_spec: dict[str, Any] | None = None
    if case_kind == "known_solvable":
        if environment == "categorical":
            target = str(relations[0]["output"])
            spec = copy.deepcopy(relations[0])
            prior_spec = spec
        else:
            target = str(relations[0]["output"])
            prior_spec = copy.deepcopy(relations[0])
    else:
        if environment == "categorical":
            target = str(relations[0]["output"])
            actual_inputs = set(str(v) for v in relations[0].get("input_vars", []))
            others = [f"v{i}" for i in range(8) if f"v{i}" != target and
                      f"v{i}" not in actual_inputs]
            wrong = others[0] if others else [f"v{i}" for i in range(8)
                                              if f"v{i}" != target][0]
            prior_spec = {"kind": "categorical", "template": "atomic",
                          "output": target, "input_vars": [wrong],
                          "primitive": {"name": "const", "c": 0}}
        else:
            target = str(relations[0]["output"])
            prior_spec = {"kind": "numeric", "template": "constant",
                          "output": target, "input_vars": [],
                          "params": {"a": 0.0}}
        # Ensure the mismatch prior is genuinely different from the truth.
        if prior_spec == relations[0]:
            prior_spec = None
    return {
        "environment": environment, "seed": int(seed), "profile": profile,
        "case_kind": case_kind, "target": target if relations else None,
        "prior_spec": prior_spec,
        "expected_diagnosis": {
            "known_solvable": "EXPLAINED",
            "genuine_unexplained": "GENUINE_UNEXPLAINED",
            "outside_language": "SEARCH_EXHAUSTED",
            "unidentifiable": "UNIDENTIFIABLE",
        }.get(case_kind, "INCONCLUSIVE"),
    }


def classify_diagnosis(result: Mapping[str, Any], prior_spec: Mapping[str, Any] | None
                       ) -> str:
    trace = result.get("trace", {}) or {}
    existing = trace.get("existing_prediction", {}) or {}
    predictions = existing.get("prior_predictions", []) or []
    prior_consistent = False
    for item in predictions:
        spec = item.get("spec")
        if prior_spec is not None and spec == dict(prior_spec):
            prior_consistent = bool(item.get("fully_consistent", False) or
                                    float(item.get("accuracy", 0.0)) >= 0.999)
            break
    if prior_spec is None:
        prior_consistent = False
    if prior_consistent:
        return "EXPLAINED"
    status = str(result.get("status", ""))
    if status == "VALIDATED" and result.get("discovered_relations"):
        return "GENUINE_UNEXPLAINED"
    if "OUTSIDE_HYPOTHESIS_LANGUAGE" in status or "SEARCH_EXHAUSTED" in status:
        return "SEARCH_EXHAUSTED"
    if "UNIDENTIFIABLE" in status:
        return "UNIDENTIFIABLE"
    if "CHANGING" in status:
        return "CHANGING_CONDITIONS"
    if status == "NO_RELATIONSHIP":
        return "INSUFFICIENT_EVIDENCE"
    return "INCONCLUSIVE"


def compute_diagnosis_metrics(case_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = 0
    known = 0; known_flag = 0
    search_total = search_correct = 0
    labels_breakdown: dict[str, int] = {}
    for case in case_results:
        actual = str(case["expected_diagnosis"])
        predicted = str(case["predicted_diagnosis"])
        labels_breakdown[f"{actual}->{predicted}"] = labels_breakdown.get(
            f"{actual}->{predicted}", 0) + 1
        positive_pred = predicted == "GENUINE_UNEXPLAINED"
        positive_actual = actual == "GENUINE_UNEXPLAINED"
        if positive_actual and positive_pred:
            tp += 1
        elif positive_pred and not positive_actual:
            fp += 1
        elif positive_actual and not positive_pred:
            fn += 1
        if actual == "EXPLAINED":
            known += 1
            known_flag += int(positive_pred)
        if actual in ("GENUINE_UNEXPLAINED", "SEARCH_EXHAUSTED"):
            search_total += 1
            search_correct += int(actual == predicted)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "genuine_precision": float(precision), "genuine_recall": float(recall),
        "false_discovery_rate_on_solvable_known": float(known_flag / known)
        if known else None,
        "search_exhaustion_vs_missing_knowledge_accuracy": float(
            search_correct / search_total) if search_total else None,
        "n_cases": len(case_results),
        "labels_breakdown": labels_breakdown,
    }


def run_permutation_robustness_scenario(
    *, environment: str, seed: int, policy: str = "adaptive",
    max_experiments: int = 240, validation_experiments: int = 6,
    permutation_seed: int = 13,
) -> dict[str, Any]:
    inner = IsolatedEnvironmentClient(environment=environment, scenario_seed=int(seed),
                                      max_experiments=int(max_experiments))
    try:
        desc = inner.describe()
        names = desc.variable_names()
        rng = np.random.default_rng([int(seed), int(permutation_seed)])
        permuted = list(names)
        rng.shuffle(permuted)
        mapping = {orig: new for orig, new in zip(names, permuted)}
        inverse = {new: orig for orig, new in mapping.items()}
        wrapper = VariableRelabelingClient(inner, mapping)
        investigator = Investigator(
            policy=policy, max_experiments=max_experiments,
            validation_experiments=validation_experiments)
        result = investigator.investigate(wrapper)
        score = score_result(result, environment, seed,
                             name_map_to_original=inverse)
        return {"result": result, "score": score, "permutation_mapping": mapping,
                "permutation_seed": int(permutation_seed)}
    finally:
        inner.close()
