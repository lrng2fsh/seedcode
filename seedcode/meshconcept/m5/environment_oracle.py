"""Evaluator/oracle for M5 compositional environments (never imported by agent)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m5.environment_worker import (
    CompositionalWorld, expression_catalog, make_hidden_spec,
)


def build_hidden_world(seed: int, *, sampling_seed: int | None = None,
                       max_experiments: int = 240) -> CompositionalWorld:
    return CompositionalWorld(make_hidden_spec(int(seed)),
                              sampling_seed=int(sampling_seed if sampling_seed is not None
                                                else seed),
                              max_experiments=max_experiments)


def ground_truth(seed: int) -> dict[str, Any]:
    return build_hidden_world(int(seed)).ground_truth()


def scenario_profile(seed: int) -> str:
    return str(make_hidden_spec(int(seed))["profile"])


def find_seeds(profile: str | Sequence[str] | None, count: int, start: int,
               *, exclude: Sequence[int] = ()) -> list[int]:
    wanted = None if profile is None else ({profile} if isinstance(profile, str)
                                           else set(profile))
    excluded = {int(s) for s in exclude}
    found = []
    seed = int(start)
    while len(found) < int(count):
        prof = scenario_profile(seed)
        if seed not in excluded and (wanted is None or prof in wanted):
            found.append(seed)
        seed += 1
        if seed - start > 500000:
            raise RuntimeError("could not find M5 compositional seeds")
    return found


def true_values(seed: int, target: str, rows: Sequence[Mapping[str, int]]) -> list[int]:
    return build_hidden_world(int(seed)).true_values(target, list(rows))


def scenario_fingerprint(seed: int) -> str:
    spec = make_hidden_spec(int(seed))
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def seed_manifest(seeds: Sequence[int]) -> list[dict[str, Any]]:
    out = []
    for s in seeds:
        spec = make_hidden_spec(int(s))
        out.append({"environment": "m5_compositional", "seed": int(s),
                    "profile": spec["profile"],
                    "spec_fingerprint": scenario_fingerprint(int(s))})
    return out
