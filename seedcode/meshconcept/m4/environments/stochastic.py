"""Stochastic/uncertain hidden-world helpers (evaluator/worker side only).

Used by hidden scenario construction for measurement-noise, latent-context and
unidentifiable variants.  Agent-facing code never imports this module.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def noisy_categorical(values: np.ndarray, rng: np.random.Generator,
                      noise_prob: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64).copy()
    if noise_prob <= 0:
        return arr
    mask = rng.random(arr.shape) < float(noise_prob)
    if mask.any():
        arr[mask] = (arr[mask] + rng.integers(1, 4, size=int(mask.sum()))) % 4
    return arr


def latent_categorical_choice(rng: np.random.Generator,
                              relation_sets: list[list[dict[str, Any]]]
                              ) -> list[dict[str, Any]]:
    if not relation_sets:
        return []
    return list(relation_sets[int(rng.integers(0, len(relation_sets)))])


def stochastic_profile_summary(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "noise_prob": float(spec.get("observation_noise_prob", 0.0)),
        "noise_std": float(spec.get("observation_noise_std", 0.0)),
        "latent_relation_sets": len(spec.get("latent_relation_sets", []) or []),
    }
