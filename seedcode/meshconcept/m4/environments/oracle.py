"""Evaluator/benchmark oracle for hidden scenarios.

This is the only harness-facing module that builds hidden worlds in-process.  It is kept
strictly separate from the agent-facing investigator/baselines: hidden specs or ground
truth are never passed into agent objects.  Agent modules must not import this module.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence

from seedcode.meshconcept.m4.environments.categorical import CategoricalWorld
from seedcode.meshconcept.m4.environments.hidden_specs import (
    hidden_spec_fingerprint, make_hidden_spec,
)
from seedcode.meshconcept.m4.environments.numerical import NumericalWorld
from seedcode.meshconcept.m4.environments.physics import PhysicsWorld


def build_hidden_world(environment: str, seed: int, *,
                       sampling_seed: int | None = None,
                       max_experiments: int = 100000):
    spec = make_hidden_spec(str(environment), int(seed))
    sampling = int(sampling_seed if sampling_seed is not None else seed)
    if environment == "categorical":
        return CategoricalWorld(spec, sampling_seed=sampling,
                                max_experiments=max_experiments)
    if environment == "numerical":
        return NumericalWorld(spec, sampling_seed=sampling,
                              max_experiments=max_experiments)
    if environment == "physics":
        return PhysicsWorld(spec, sampling_seed=sampling,
                            max_experiments=max_experiments)
    raise ValueError(f"unknown environment: {environment}")


def ground_truth(environment: str, seed: int) -> dict[str, Any]:
    world = build_hidden_world(environment, seed)
    truth = world.ground_truth()
    truth["spec_fingerprint"] = hidden_spec_fingerprint(make_hidden_spec(environment, seed))
    return truth


def scenario_profile(environment: str, seed: int) -> str:
    return str(make_hidden_spec(environment, int(seed)).get("profile", "unknown"))


def scenario_has_relation_in_language(environment: str, seed: int) -> bool:
    spec = make_hidden_spec(environment, int(seed))
    profile = str(spec.get("profile"))
    if environment == "categorical":
        return profile in ("in_language_atomic", "in_language_conjunction",
                           "in_language_switch", "composition",
                           "multiple_in_language", "misleading")
    if environment == "numerical":
        return profile in ("linear", "quadratic", "threshold_relu", "interaction",
                           "saturation", "conditional_linear", "misleading")
    return profile == "physics"


def find_seeds(environment: str, profile: str | Sequence[str] | None, count: int,
               start: int, *, step: int = 1, exclude: Iterable[int] = ()) -> list[int]:
    wanted = {profile} if isinstance(profile, str) else (
        set(profile) if profile is not None else None)
    excluded = {int(s) for s in exclude}
    found: list[int] = []
    seed = int(start)
    attempts = 0
    while len(found) < int(count):
        attempts += 1
        if attempts > 200000:
            raise RuntimeError(f"could not find {count} seeds for {environment}/{profile}")
        if seed not in excluded:
            actual = scenario_profile(environment, seed)
            if wanted is None or actual in wanted:
                found.append(seed)
        seed += int(step)
    return found


def true_values(environment: str, seed: int, target: str,
                rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    world = build_hidden_world(environment, seed)
    return world.true_values(target, list(rows))


def structure_key(environment: str, seed: int) -> dict[str, Any]:
    """Evaluator-side structural description used to build related/unrelated transfer pairs."""
    spec = make_hidden_spec(environment, int(seed))
    profile = str(spec.get("profile"))
    key: dict[str, Any] = {"environment": environment, "profile": profile}
    rels = list(spec.get("relations", []))
    if environment == "categorical":
        key["relations"] = []
        for rel in rels:
            template = str(rel.get("template") or rel.get("kind"))
            ivars = [str(v) for v in rel.get("input_vars", [])]
            entry: dict[str, Any] = {"output": str(rel["output"]), "template": template,
                                     "input_vars": ivars}
            if template == "switch":
                entry["function_var"] = str(rel.get("function_var"))
                entry["context_var"] = str(rel.get("context_var"))
            if rel.get("expression_id"):
                entry["expression_id"] = str(rel["expression_id"])
            key["relations"].append(entry)
    elif environment == "numerical":
        key["relations"] = []
        for rel in rels:
            template = str(rel.get("template") or rel.get("kind"))
            entry = {"output": str(rel["output"]), "template": template,
                     "input_vars": [str(v) for v in rel.get("input_vars", [])]}
            if rel.get("function_var") is not None:
                entry["function_var"] = str(rel["function_var"])
                entry["context_var"] = str(rel["context_var"])
            key["relations"].append(entry)
    else:
        key["physics"] = True
    return key


def same_structure(environment: str, seed_a: int, seed_b: int) -> bool:
    return structure_key(environment, seed_a) == structure_key(environment, seed_b)


def find_structurally_related_seeds(environment: str, source_seed: int, count: int,
                                    start: int, *, require_different_parameters: bool = True,
                                    exclude: Iterable[int] = ()) -> list[int]:
    """Find seeds with the same relation template/parents as ``source_seed`` but different
    hidden parameters (for parameter-shift transfer tasks)."""
    source_spec = make_hidden_spec(environment, int(source_seed))
    source_key = structure_key(environment, int(source_seed))
    excluded = {int(s) for s in exclude} | {int(source_seed)}
    found: list[int] = []
    seed = int(start)
    attempts = 0
    while len(found) < int(count):
        attempts += 1
        if attempts > 300000:
            raise RuntimeError("could not find structurally related seeds")
        if seed not in excluded and structure_key(environment, seed) == source_key:
            spec = make_hidden_spec(environment, int(seed))
            if require_different_parameters:
                if _parameter_signature(spec) != _parameter_signature(source_spec):
                    found.append(seed)
            else:
                found.append(seed)
        seed += 1
    return found


def _parameter_signature(spec: Mapping[str, Any]) -> str:
    rels = spec.get("relations", [])
    return json.dumps(rels, sort_keys=True, default=str)


def find_unrelated_seeds(environment: str, source_seed: int, count: int, start: int,
                         *, exclude: Iterable[int] = ()) -> list[int]:
    source_key = structure_key(environment, int(source_seed))
    source_profile = scenario_profile(environment, int(source_seed))
    excluded = {int(s) for s in exclude} | {int(source_seed)}
    candidates_profiles = {
        "categorical": ["in_language_atomic", "in_language_conjunction",
                        "in_language_switch"],
        "numerical": ["linear", "quadratic", "threshold_relu", "interaction",
                      "saturation", "conditional_linear"],
    }.get(environment, [])
    found: list[int] = []
    seed = int(start)
    attempts = 0
    while len(found) < int(count):
        attempts += 1
        if attempts > 300000:
            raise RuntimeError("could not find unrelated seeds")
        if seed not in excluded and scenario_profile(environment, seed) in candidates_profiles:
            if structure_key(environment, seed) != source_key and \
                    _parameter_signature(make_hidden_spec(environment, seed)) != \
                    _parameter_signature(make_hidden_spec(environment, source_seed)):
                found.append(seed)
        seed += 1
    return found


def independent_sampling_seed(seed: int, instance_index: int = 1) -> int:
    return int((int(seed) * 1009 + int(instance_index) * 7919 + 17) % (2**31 - 1))


def scenario_fingerprint(environment: str, seed: int) -> str:
    spec = make_hidden_spec(environment, int(seed))
    return hidden_spec_fingerprint(spec)


def seed_manifest(environment: str, seeds: Sequence[int]) -> list[dict[str, Any]]:
    manifest = []
    for seed in seeds:
        spec = make_hidden_spec(environment, int(seed))
        manifest.append({
            "environment": environment, "seed": int(seed),
            "profile": str(spec.get("profile")),
            "spec_fingerprint": hidden_spec_fingerprint(spec),
            "identifiable": bool(spec.get("identifiable", True)),
            "public_to_agent": {"scenario_seed": int(seed)},
        })
    return manifest
