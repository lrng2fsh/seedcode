"""M2.3 world extensions: expanded diagnostic splits, depth suites, rollouts and support
diagnostics on top of the preserved M2.2 categorical concept world.

The M2.2 world itself is never modified. New evaluation pools are disjoint from all base
splits and from training-coverage pools; confirmation OOD states/labels are never used to
construct training data.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m22 import world as W
from seedcode.meshconcept.m22.world import (
    CATALOG, ConceptSequenceSuite, ConceptSpec, N_VARIABLES, STATE_DIM, VARIABLES,
    VOCAB_SIZE, apply_concept, apply_concept_sequence, catalog_concepts, encode_states,
    make_state_splits, observable_input_dim,
)

M23_DEV_DATASET_SEED = 20290101
M23_AUDIT_DATASET_SEED = 20290111
M23_CONFIRMATION_DATASET_SEEDS = (20290121, 20290131)
M23_EXTRA_POOL_SIZES = {"boundary": 400, "structural": 400, "extrapolation": 400}
M23_TRAIN_POOL_SIZE = 3000


def _rows_set(states: np.ndarray) -> set[tuple[int, ...]]:
    return {tuple(int(v) for v in row) for row in np.asarray(states).tolist()}


def _sample_unique_mask(n: int, condition, rng: np.random.Generator,
                        seen: set[tuple[int, ...]]) -> np.ndarray:
    collected: list[np.ndarray] = []
    total = 0
    attempts = 0
    while total < n:
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("could not sample unique M2.3 states")
        candidate = rng.integers(0, VOCAB_SIZE, size=(max(n * 4, 512), N_VARIABLES),
                                 dtype=np.int64)
        mask = condition(candidate)
        rows: list[list[int]] = []
        for row in candidate[mask].tolist():
            key = tuple(int(v) for v in row)
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            if len(rows) >= n - total:
                break
        if rows:
            collected.append(np.asarray(rows, dtype=np.int64))
            total += len(rows)
    return np.concatenate(collected, axis=0)[:n]


@dataclass
class M23StateSplits:
    dataset_seed: int
    base: W.StateSplits
    boundary: np.ndarray
    structural: np.ndarray
    extrapolation: np.ndarray
    train_stratified: np.ndarray
    train_boundary_mixture: np.ndarray

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(f"m23:{self.dataset_seed}|".encode())
        digest.update(self.base.fingerprint().encode())
        for name in ("boundary", "structural", "extrapolation", "train_stratified",
                     "train_boundary_mixture"):
            array = np.ascontiguousarray(getattr(self, name), dtype=np.int64)
            digest.update(f"|{name}|{array.shape}|".encode())
            digest.update(array.tobytes())
        return digest.hexdigest()

    def evaluation_states(self) -> dict[str, np.ndarray]:
        return {
            "train_standard": self.base.train,
            "validation": self.base.validation,
            "test_id": self.base.test,
            "unseen_initial_pool": self.base.unseen_initial_pool,
            "ood_test": self.base.ood_test,
            "boundary": self.boundary,
            "structural": self.structural,
            "extrapolation": self.extrapolation,
        }

    def all_evaluation_rows(self) -> set[tuple[int, ...]]:
        rows: set[tuple[int, ...]] = set()
        for name in ("validation", "test", "ood_test", "unseen_initial_pool"):
            rows |= _rows_set(getattr(self.base, name))
        for name in ("boundary", "structural", "extrapolation"):
            rows |= _rows_set(getattr(self, name))
        return rows


def make_m23_state_splits(dataset_seed: int) -> M23StateSplits:
    base = make_state_splits(int(dataset_seed))
    rng = np.random.default_rng([int(dataset_seed), 2301])
    seen = _rows_set(np.concatenate([
        base.train, base.validation, base.test, base.ood_test, base.unseen_initial_pool]))
    boundary = _sample_unique_mask(
        M23_EXTRA_POOL_SIZES["boundary"],
        lambda x: (x == 3).sum(axis=1) == 2, rng, seen)
    structural = _sample_unique_mask(
        M23_EXTRA_POOL_SIZES["structural"],
        lambda x: (x <= 2).all(axis=1), rng, seen)
    extrapolation = _sample_unique_mask(
        M23_EXTRA_POOL_SIZES["extrapolation"],
        lambda x: (x == 3).sum(axis=1) >= 5, rng, seen)
    per_level = M23_TRAIN_POOL_SIZE // 3
    strat_parts = [
        _sample_unique_mask(per_level, lambda x: (x == 3).sum(axis=1) == 0, rng, seen),
        _sample_unique_mask(per_level, lambda x: (x == 3).sum(axis=1) == 1, rng, seen),
        _sample_unique_mask(per_level, lambda x: (x == 3).sum(axis=1) == 2, rng, seen),
    ]
    train_stratified = np.concatenate(strat_parts, axis=0)
    strat_rows = _rows_set(train_stratified)
    seen |= strat_rows
    boundary_train = _sample_unique_mask(
        M23_TRAIN_POOL_SIZE // 2, lambda x: (x == 3).sum(axis=1) == 2, rng, seen)
    train_boundary_mixture = np.concatenate(
        [base.train[: M23_TRAIN_POOL_SIZE // 2], boundary_train], axis=0)
    return M23StateSplits(
        dataset_seed=int(dataset_seed), base=base, boundary=boundary,
        structural=structural, extrapolation=extrapolation,
        train_stratified=train_stratified,
        train_boundary_mixture=train_boundary_mixture)


def get_training_states(splits: M23StateSplits, coverage: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Training-only state pool for a pre-specified coverage condition."""
    if coverage == "standard":
        return splits.base.train, {"coverage": coverage, "source": "M2.2 standard ID train"}
    if coverage == "stratified":
        return splits.train_stratified, {"coverage": coverage,
                                         "source": "stratified k=0,1,2 boundary counts"}
    if coverage == "boundary_mixture":
        return splits.train_boundary_mixture, {
            "coverage": coverage,
            "source": "50% M2.2 ID train + 50% boundary k=2 states"}
    raise ValueError(f"unknown coverage condition: {coverage}")


def generate_rollout_states(
    concepts: Sequence[ConceptSpec], initial_states: np.ndarray, *,
    length: int = 5, max_states: int = 6000, seed: int = 0,
    exclude_states: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate training-only intermediate states by exact rule rollouts from training
    initial states. Evaluation streams supplied in ``exclude_states`` are removed."""
    started = time.perf_counter()
    initial = np.asarray(initial_states, dtype=np.int64)
    concept_map = {int(s.index): s for s in concepts}
    indices = [int(s.index) for s in concepts]
    rng = np.random.default_rng([int(seed), 2320, int(length)])
    sequences = rng.choice(np.asarray(indices, dtype=np.int64),
                           size=(len(initial), int(length)))
    trajectory = apply_concept_sequence(concept_map, initial, sequences)
    rows = trajectory[:, 1:, :].reshape(-1, N_VARIABLES)
    seen: set[tuple[int, ...]] = set()
    excluded: set[tuple[int, ...]] = set()
    for block in (exclude_states or []):
        excluded |= _rows_set(block)
    kept: list[list[int]] = []
    excluded_overlap = 0
    for row in rows.tolist():
        key = tuple(int(v) for v in row)
        if key in excluded:
            excluded_overlap += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        kept.append([int(v) for v in row])
        if len(kept) >= int(max_states):
            break
    states = np.asarray(kept, dtype=np.int64) if kept else np.zeros((0, N_VARIABLES), dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(f"rollout|{seed}|{length}|{len(initial)}|".encode())
    digest.update(np.ascontiguousarray(initial, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(sequences, dtype=np.int64).tobytes())
    meta = {
        "rollout_seed": int(seed), "length": int(length),
        "initial_training_states": int(len(initial)),
        "generated_rows": int(len(rows)), "kept_unique_states": int(len(states)),
        "excluded_evaluation_overlap_rows": int(excluded_overlap),
        "max_states": int(max_states),
        "fingerprint": digest.hexdigest(),
        "generation_seconds": float(time.perf_counter() - started),
        "generated_with": "exact rule transitions from training initial states only; "
                          "no evaluation states or model answers used",
    }
    return states, meta


def role_substituted_states(concept: ConceptSpec, states: np.ndarray) -> np.ndarray:
    """Swap the values at the concept's target and source variable positions."""
    swapped = np.asarray(states, dtype=np.int64).copy()
    t, s = int(concept.target_var), int(concept.source_var)
    temp = swapped[:, t].copy()
    swapped[:, t] = swapped[:, s]
    swapped[:, s] = temp
    return swapped


def state_support_summary(train_states: np.ndarray, eval_states: np.ndarray, *,
                          reference_limit: int = 600, seed: int = 0) -> dict[str, Any]:
    train = np.asarray(train_states, dtype=np.int64)
    evaluation = np.asarray(eval_states, dtype=np.int64)
    train_rows = _rows_set(train)
    eval_keys = [tuple(int(v) for v in row) for row in evaluation.tolist()]
    exact_overlap = float(np.mean([key in train_rows for key in eval_keys])) if eval_keys else 0.0
    train_k = (train == 3).sum(axis=1)
    eval_k = (evaluation == 3).sum(axis=1)
    train_levels = {int(v) for v in np.unique(train_k)}
    k_covered = float(np.mean([int(k) in train_levels for k in eval_k])) if len(eval_k) else 0.0
    rng = np.random.default_rng([int(seed), 2330])
    ref = train if len(train) <= reference_limit else train[
        rng.choice(len(train), size=reference_limit, replace=False)]
    subset = evaluation if len(evaluation) <= 400 else evaluation[
        rng.choice(len(evaluation), size=400, replace=False)]
    # Minimum Hamming distance to a deterministic subset of training states.
    distances = []
    for row in subset:
        distances.append(int(np.min(np.sum(ref != row[None, :], axis=1))))
    return {
        "train_state_count": int(len(train)),
        "eval_state_count": int(len(evaluation)),
        "exact_state_overlap_fraction": exact_overlap,
        "train_boundary_count_levels": sorted(train_levels),
        "eval_boundary_count_levels": sorted({int(v) for v in np.unique(eval_k)}),
        "eval_boundary_level_covered_fraction": k_covered,
        "train_mean_boundary_count": float(np.mean(train_k)) if len(train_k) else None,
        "eval_mean_boundary_count": float(np.mean(eval_k)) if len(eval_k) else None,
        "eval_min_hamming_to_train_subset_mean": float(np.mean(distances)) if distances else None,
        "classification_note": (
            "exact_state_overlap_fraction=0 and eval_boundary_level_covered_fraction=0 means "
            "the evaluation regime lies outside training support (extrapolation/coverage gap); "
            "k-level coverage indicates distribution coverage rather than extrapolation."
            if exact_overlap == 0.0 else
            "Non-zero exact overlap indicates shared states; report as coverage/interpolation."),
    }


def _stable_id(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def generate_m23_suites(concepts: Sequence[ConceptSpec], splits: M23StateSplits,
                        *, dataset_seed: int) -> dict[str, ConceptSequenceSuite]:
    suites = W.generate_standard_suites(concepts, splits.base,
                                        dataset_seed=int(dataset_seed))
    observed = W._default_observed_pairs(concepts)
    additions = (
        ("seq1_heldout", 1, 300, splits.base.test, None),
        ("seq20_heldout", 20, 200, splits.base.test, None),
        ("boundary_initial_states", 5, 300, splits.boundary, None),
        ("structural_initial_states", 5, 300, splits.structural, None),
        ("extrapolation_initial_states", 5, 300, splits.extrapolation, None),
    )
    for name, length, count, pool, unseen in additions:
        rng = np.random.default_rng([int(dataset_seed), 2311, _stable_id(name)])
        suites[name] = W.make_sequence_suite(
            name, concepts, length=length, count=count, initial_states=pool,
            rng=rng, unseen_pairs=unseen,
            metadata={"dataset_seed": int(dataset_seed),
                      "regime": _suite_regime(name),
                      "unseen_initial_pool": name == "unseen_initial_states"})
    return suites


def _suite_regime(name: str) -> str:
    return {
        "seq1_heldout": "in_distribution",
        "seq5_heldout": "in_distribution",
        "seq10_heldout": "in_distribution",
        "seq15_heldout": "in_distribution",
        "seq20_heldout": "in_distribution_long",
        "unseen_combinations": "recombination",
        "unseen_initial_states": "unseen_initial",
        "ood_initial_states": "ood_initial",
        "boundary_initial_states": "boundary_initial",
        "structural_initial_states": "structural_shift",
        "extrapolation_initial_states": "extrapolation",
    }.get(name, "other")


def concept_dataset_fingerprint(concepts: Sequence[ConceptSpec], splits: M23StateSplits,
                                suites: Mapping[str, ConceptSequenceSuite]) -> str:
    payload = {
        "concepts": [spec.to_dict() for spec in concepts],
        "splits": splits.fingerprint(),
        "suites": {name: suite.fingerprint() for name, suite in sorted(suites.items())},
    }
    import json
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8")).hexdigest()


__all__ = [
    "M23_DEV_DATASET_SEED", "M23_AUDIT_DATASET_SEED",
    "M23_CONFIRMATION_DATASET_SEEDS", "M23StateSplits", "make_m23_state_splits",
    "get_training_states", "generate_rollout_states", "role_substituted_states",
    "state_support_summary", "generate_m23_suites", "concept_dataset_fingerprint",
    "CATALOG", "ConceptSpec", "ConceptSequenceSuite", "N_VARIABLES", "STATE_DIM",
    "VARIABLES", "VOCAB_SIZE", "apply_concept", "apply_concept_sequence",
    "catalog_concepts", "encode_states", "observable_input_dim", "W",
]
