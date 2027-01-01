"""Dependency, role and invariant analysis over discovered executable hypotheses."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.hypotheses import Hypothesis, are_behaviorally_equivalent
from seedcode.meshconcept.m4.observation import Observation


def relation_relevant_vars(hypothesis: Hypothesis) -> list[str]:
    return list(dict.fromkeys(hypothesis.input_vars))


def relation_edges(hypothesis: Hypothesis) -> list[dict[str, Any]]:
    return [{"source": source, "target": hypothesis.output,
             "directed": True, "template": hypothesis.template,
             "kind": "intervention-supported functional dependence"}
            for source in relation_relevant_vars(hypothesis)]


def relation_interaction_info(hypothesis: Hypothesis) -> dict[str, Any]:
    template = hypothesis.template
    conditional = template in ("switch", "conjunction_gated", "conditional_linear")
    interaction = template in ("conjunction_gated", "switch", "interaction",
                               "conditional_linear")
    info: dict[str, Any] = {
        "template": template,
        "interaction": bool(interaction),
        "conditional": bool(conditional),
        "condition_vars": [],
    }
    if template == "switch":
        info["condition_vars"] = [str(hypothesis.spec.get("context_var"))]
    elif template == "conjunction_gated":
        info["condition_vars"] = list(hypothesis.spec.get("gate_thresholds", {}).keys())
    elif template == "conditional_linear":
        info["condition_vars"] = [str(hypothesis.spec.get("context_var"))]
    return info


def build_dependency_report(
    *, relations: Sequence[Hypothesis], all_variables: Sequence[str],
    observations: Sequence[Observation] = (), status: str = "",
    target_candidates: Sequence[str] | None = None,
    assumed_direction_notes: str = "",
) -> dict[str, Any]:
    all_vars = [str(v) for v in all_variables]
    targets = [str(v) for v in (target_candidates if target_candidates is not None
                                else all_vars)]
    by_target: dict[str, list[Hypothesis]] = {}
    for h in relations:
        by_target.setdefault(h.output, []).append(h)
    relevant: dict[str, list[str]] = {}
    irrelevant: dict[str, list[str]] = {}
    interactions: list[dict[str, Any]] = []
    conditionals: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for target in targets:
        hyps = by_target.get(target, [])
        rel = sorted({v for h in hyps for v in relation_relevant_vars(h)})
        relevant[target] = rel
        irrelevant[target] = [v for v in all_vars if v != target and v not in rel]
        for h in hyps:
            edges.extend(relation_edges(h))
            info = relation_interaction_info(h)
            if info["interaction"]:
                interactions.append({"output": target, "hypothesis_id": h.hypothesis_id,
                                     **info})
            if info["conditional"]:
                conditionals.append({"output": target,
                                     "hypothesis_id": h.hypothesis_id, **info})
    # Multi-intervention consistency: verify predictions on external observations with
    # two or more simultaneous interventions, where target was left un-intervened.
    multi_checks = 0
    multi_correct = 0
    for obs in observations:
        if len(obs.intervention) < 2:
            continue
        for h in relations:
            if h.output in obs.intervention:
                continue
            if h.output not in obs.variables:
                continue
            predicted = h.predict_mapping(obs.variables)
            observed = obs.variables[h.output]
            multi_checks += 1
            if h.kind == "categorical":
                multi_correct += int(predicted == observed)
            else:
                multi_correct += int(abs(float(predicted) - float(observed)) <= 0.03)
    return {
        "relevant_variables": relevant,
        "irrelevant_variables": irrelevant,
        "directed_edges": edges,
        "interactions": interactions,
        "conditional_dependencies": conditionals,
        "distinct_condition_vars": sorted({
            str(v) for item in conditionals for v in item.get("condition_vars", [])}),
        "multi_intervention_checks": int(multi_checks),
        "multi_intervention_accuracy": (
            float(multi_correct / multi_checks) if multi_checks else None),
        "status": str(status),
        "manual_task_specific_roles_supplied": False,
        "direction_evidence": "interventions on candidate variables are used by the "
                              "investigator to test whether changing one variable changes "
                              "another; no hidden role labels are read.",
        "assumed_direction_notes": assumed_direction_notes,
    }


def permutation_invariance_check(hypothesis: Hypothesis, all_variables: Sequence[str],
                                 rng: np.random.Generator | None = None,
                                 n_actions: int = 24,
                                 categorical_domain: Sequence[int] = (0, 1, 2, 3),
                                 continuous_bounds: tuple[float, float] = (-2.0, 2.0)
                                 ) -> dict[str, Any]:
    """Check semantic equivariance of a discovered hypothesis under variable relabeling."""
    rng = rng or np.random.default_rng(123)
    names = list(all_variables)
    import json
    permuted = list(names)
    rng.shuffle(permuted)
    mapping = {old: new for old, new in zip(names, permuted)}
    inverse = {new: old for old, new in mapping.items()}
    renamed_hyp = hypothesis.permute_variables(mapping)
    mismatches = 0
    for _ in range(int(n_actions)):
        original_action: dict[str, Any] = {}
        for name in names:
            if hypothesis.kind == "categorical":
                original_action[name] = int(rng.choice(list(categorical_domain)))
            else:
                original_action[name] = float(rng.uniform(*continuous_bounds))
        renamed_action = {mapping[k]: v for k, v in original_action.items()}
        # Only variables used by hypothesis matter to predict_mapping; action supplies all.
        pred_original = hypothesis.predict_mapping(original_action)
        pred_renamed = renamed_hyp.predict_mapping(renamed_action)
        if hypothesis.kind == "categorical":
            if pred_original != pred_renamed:
                mismatches += 1
        else:
            if abs(float(pred_original) - float(pred_renamed)) > 1e-9:
                mismatches += 1
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "permutation_mapping": mapping,
        "renamed_hypothesis_id": renamed_hyp.hypothesis_id,
        "n_actions": int(n_actions),
        "mismatches": int(mismatches),
        "invariant": bool(mismatches == 0),
    }


def variable_permutation_equivariance(
    relations: Sequence[Hypothesis], all_variables: Sequence[str],
    rng: np.random.Generator | None = None, n_actions: int = 24
) -> dict[str, Any]:
    checks = [permutation_invariance_check(h, all_variables, rng=rng,
                                           n_actions=n_actions) for h in relations]
    return {
        "all_invariant": bool(all(c["invariant"] for c in checks)) if checks else False,
        "checks": checks,
    }
