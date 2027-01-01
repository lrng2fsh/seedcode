"""M2.2 synthetic categorical concept world.

Eight observable variables, each with four unordered categorical values.  A concept is a
deterministic (or optionally stochastic/context-dependent) local transition that updates one
target variable as a function of a source variable, a comparison threshold and a rule type
(``boost``, ``reduce``, ``set``).  All variables are observable and manually labelled; there
are no hidden simulator variables and this is not an implementation of published NCM.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

VARIABLES = tuple(f"var_{i}" for i in range(8))
N_VARIABLES = len(VARIABLES)
VOCAB_SIZE = 4
STATE_DIM = N_VARIABLES * VOCAB_SIZE  # 32 one-hot input dimensions
RULE_TYPES = ("boost", "reduce", "set")
THRESHOLDS = (1, 2, 3)


@dataclass(frozen=True)
class ConceptSpec:
    index: int
    name: str
    target_var: int
    source_var: int
    rule: str
    threshold: int
    family_key: str
    # Optional context-dependence (Environment E): condition also requires
    # state[context_var] >= context_min.
    context_var: int | None = None
    context_min: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index), "name": self.name,
            "target_var": int(self.target_var), "source_var": int(self.source_var),
            "rule": self.rule, "threshold": int(self.threshold),
            "family_key": self.family_key, "context_var": self.context_var,
            "context_min": int(self.context_min),
        }


def _make_concept(target_var: int, source_var: int, rule: str, threshold: int,
                  index: int = 0) -> ConceptSpec:
    if target_var == source_var:
        raise ValueError("source_var must differ from target_var")
    if rule not in RULE_TYPES or threshold not in THRESHOLDS:
        raise ValueError("invalid rule or threshold")
    family = f"t{target_var}_s{source_var}_{rule}"
    return ConceptSpec(index=int(index), name=f"{family}_th{int(threshold)}",
                       target_var=int(target_var), source_var=int(source_var),
                       rule=rule, threshold=int(threshold), family_key=family)


def build_catalog() -> list[ConceptSpec]:
    """Canonical 504-concept catalog ordered for diversity at small concept counts."""
    catalog: list[ConceptSpec] = []
    for threshold in THRESHOLDS:
        for offset in range(1, N_VARIABLES):
            for target in range(N_VARIABLES):
                source = (target + offset) % N_VARIABLES
                for rule in RULE_TYPES:
                    catalog.append(_make_concept(target, source, rule, threshold,
                                                 index=len(catalog)))
    return catalog


CATALOG: list[ConceptSpec] = build_catalog()


def catalog_concepts(n_concepts: int) -> list[ConceptSpec]:
    if not 1 <= int(n_concepts) <= len(CATALOG):
        raise ValueError(f"n_concepts must be in [1, {len(CATALOG)}]")
    return [replace(spec, index=i) for i, spec in enumerate(CATALOG[:int(n_concepts)])]


def _family_concepts(count: int, threshold: int, *, exclude_families: set[str] | None = None,
                     shift: int = 0, threshold_offset: int = 0) -> list[ConceptSpec]:
    """Deterministically select unique (target, source, rule) families."""
    exclude = set(exclude_families or ())
    selected: list[ConceptSpec] = []
    used: set[str] = set()
    attempt = 0
    while len(selected) < count:
        i = len(selected) * 3 + attempt
        target = (i + shift) % N_VARIABLES
        rule = RULE_TYPES[(i + shift) % len(RULE_TYPES)]
        offset = 1 + ((i // 3 + shift) % (N_VARIABLES - 1))
        source = (target + offset) % N_VARIABLES
        family = f"t{target}_s{source}_{rule}"
        attempt += 1
        if family in used or family in exclude:
            if attempt > 10000:
                raise RuntimeError("could not construct concept family set")
            continue
        concept_threshold = threshold + threshold_offset
        if concept_threshold not in THRESHOLDS:
            concept_threshold = THRESHOLDS[(THRESHOLDS.index(threshold) + threshold_offset)
                                           % len(THRESHOLDS)]
        selected.append(_make_concept(target, source, rule, concept_threshold,
                                      index=len(selected)))
        used.add(family)
    return selected


def base_concept_set(count: int = 10, *, threshold: int = 1) -> list[ConceptSpec]:
    return _family_concepts(count, threshold)


def related_concept_set(base: Sequence[ConceptSpec], *, threshold: int = 2
                        ) -> list[ConceptSpec]:
    related: list[ConceptSpec] = []
    for i, spec in enumerate(base):
        related.append(_make_concept(spec.target_var, spec.source_var, spec.rule,
                                     threshold, index=i))
    return related


def unrelated_concept_set(base: Sequence[ConceptSpec], *, count: int | None = None,
                          threshold: int = 2) -> list[ConceptSpec]:
    old_families = {spec.family_key for spec in base}
    n = len(base) if count is None else count
    return _family_concepts(n, threshold, exclude_families=old_families, shift=3)


def reindex(concepts: Sequence[ConceptSpec]) -> list[ConceptSpec]:
    return [replace(spec, index=i) for i, spec in enumerate(concepts)]


def apply_concept(concept: ConceptSpec, states: np.ndarray, *,
                  noise_prob: float = 0.0,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Return the next target-variable class values for class-index states [N, 8]."""
    states = np.asarray(states, dtype=np.int64)
    target = states[:, concept.target_var]
    source = states[:, concept.source_var]
    condition = source >= concept.threshold
    if concept.context_var is not None:
        condition &= states[:, concept.context_var] >= concept.context_min
    if concept.rule == "boost":
        moved = (target + 1) % VOCAB_SIZE
    elif concept.rule == "reduce":
        moved = (target - 1) % VOCAB_SIZE
    else:
        moved = source
    result = np.where(condition, moved, target).astype(np.int64)
    if noise_prob > 0.0:
        if rng is None:
            raise ValueError("rng is required for stochastic transitions")
        noisy = rng.random(len(result)) < noise_prob
        if noisy.any():
            # Replace with a uniformly chosen incorrect class (aleatoric noise; ceiling 1-eps).
            offsets = rng.integers(1, VOCAB_SIZE, size=int(noisy.sum()))
            result[noisy] = (result[noisy] + offsets) % VOCAB_SIZE
    return result


def apply_concept_sequence(concept_map: Mapping[int, ConceptSpec], states: np.ndarray,
                           concept_indices: np.ndarray) -> np.ndarray:
    """Apply a class-index concept sequence [L] or [N, L] to states [N, 8] -> trajectory."""
    concept_indices = np.asarray(concept_indices, dtype=np.int64)
    states = np.asarray(states, dtype=np.int64)
    if concept_indices.ndim == 1:
        trajectory = np.zeros((len(states), len(concept_indices) + 1, N_VARIABLES),
                              dtype=np.int64)
        trajectory[:, 0] = states
        current = states.copy()
        for step, concept_index in enumerate(concept_indices):
            spec = concept_map[int(concept_index)]
            current = current.copy()
            current[:, spec.target_var] = apply_concept(spec, current)
            trajectory[:, step + 1] = current
        return trajectory
    n, length = concept_indices.shape
    trajectory = np.zeros((n, length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    current = states.copy()
    for step in range(length):
        for concept_index in np.unique(concept_indices[:, step]):
            rows = np.where(concept_indices[:, step] == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            current[rows, spec.target_var] = apply_concept(spec, current[rows])
        trajectory[:, step + 1] = current
    return trajectory


def encode_states(states: np.ndarray, *, observable_mask: Sequence[bool] | None = None,
                  device: torch.device | str = "cpu") -> torch.Tensor:
    """Concatenated one-hot encoding of class-index states [N, 8] -> [N, visible*4]."""
    states_arr = np.asarray(states, dtype=np.int64)
    if states_arr.ndim == 1:
        states_arr = states_arr.reshape(1, -1)
    mask = list(observable_mask) if observable_mask is not None else [True] * N_VARIABLES
    parts = []
    for var_index in range(N_VARIABLES):
        if not mask[var_index]:
            continue
        column = states_arr[:, var_index]
        if bool(((column < 0) | (column >= VOCAB_SIZE)).any()):
            raise ValueError("state class index out of range")
        parts.append(F.one_hot(torch.from_numpy(column), num_classes=VOCAB_SIZE))
    return torch.cat(parts, dim=1).to(dtype=torch.float32, device=device)


def observable_input_dim(observable_mask: Sequence[bool] | None = None) -> int:
    if observable_mask is None:
        return STATE_DIM
    return sum(VOCAB_SIZE for visible in observable_mask if visible)


# ---------------------------------------------------------------------------
# State distributions (in-distribution, OOD, held-out splits)
# ---------------------------------------------------------------------------

def _is_ood(states: np.ndarray) -> np.ndarray:
    # OOD: at least three variables have the boundary value 3.  ID training/test states have
    # at most one variable equal to 3, so ID and OOD pools are disjoint.
    return (np.asarray(states) == 3).sum(axis=1) >= 3


def _is_id(states: np.ndarray) -> np.ndarray:
    return (np.asarray(states) == 3).sum(axis=1) <= 1


def sample_states(n: int, rng: np.random.Generator, *, kind: str = "id") -> np.ndarray:
    """Sample class-index states [n, 8] from ID (<=1 var == 3) or OOD (>=3 vars == 3)."""
    if kind not in ("id", "ood", "uniform"):
        raise ValueError("kind must be id, ood or uniform")
    collected: list[np.ndarray] = []
    total = 0
    while total < n:
        batch = max(n * 2, 64)
        candidate = rng.integers(0, VOCAB_SIZE, size=(batch, N_VARIABLES)).astype(np.int64)
        if kind == "id":
            candidate = candidate[_is_id(candidate)]
        elif kind == "ood":
            candidate = candidate[_is_ood(candidate)]
        if len(candidate):
            collected.append(candidate)
            total += len(candidate)
    return np.concatenate(collected, axis=0)[:n].astype(np.int64)


@dataclass
class StateSplits:
    dataset_seed: int
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    ood_test: np.ndarray
    unseen_initial_pool: np.ndarray

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name in ("train", "validation", "test", "ood_test", "unseen_initial_pool"):
            array = np.ascontiguousarray(getattr(self, name), dtype=np.int64)
            digest.update(f"{name}|{array.shape}|".encode())
            digest.update(array.tobytes())
        return digest.hexdigest()


def make_state_splits(dataset_seed: int, *, n_train: int = 3000, n_val: int = 600,
                      n_test: int = 1200, n_ood: int = 500, n_unseen: int = 400
                      ) -> StateSplits:
    rng = np.random.default_rng([int(dataset_seed), 2201])
    # Keep every split disjoint from all earlier splits (deduplicate by row key,
    # including duplicate rows within a sampled batch).
    seen: set[tuple[int, ...]] = set()

    def sample_unique(n: int, kind: str) -> np.ndarray:
        collected: list[np.ndarray] = []
        total = 0
        attempts = 0
        while total < n:
            attempts += 1
            if attempts > 5000:
                raise RuntimeError("could not sample unique states")
            candidate = sample_states(max(n - total, n) * 2, rng, kind=kind)
            rows: list[list[int]] = []
            for row in candidate.tolist():
                key = tuple(row)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
            if rows:
                collected.append(np.asarray(rows, dtype=np.int64))
                total += len(rows)
        return np.concatenate(collected, axis=0)[:n]

    train = sample_unique(n_train, "id")
    validation = sample_unique(n_val, "id")
    test = sample_unique(n_test, "id")
    ood_test = sample_unique(n_ood, "ood")
    unseen_pool = sample_unique(n_unseen, "id")
    return StateSplits(dataset_seed=int(dataset_seed), train=train, validation=validation,
                       test=test, ood_test=ood_test, unseen_initial_pool=unseen_pool)


# ---------------------------------------------------------------------------
# Sequence suites
# ---------------------------------------------------------------------------

@dataclass
class ConceptSequenceSuite:
    name: str
    concepts: np.ndarray           # [N, length] concept indices
    initial_states: np.ndarray     # [N, 8] class-index states
    trajectory: np.ndarray         # [N, length+1, 8] exact class-index trajectory
    depth: int
    metadata: dict[str, Any]

    @property
    def count(self) -> int:
        return int(self.concepts.shape[0])

    @property
    def length(self) -> int:
        return int(self.concepts.shape[1])

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.name.encode())
        for array in (self.concepts, self.initial_states, self.trajectory):
            contiguous = np.ascontiguousarray(array, dtype=np.int64)
            digest.update(f"|{contiguous.shape}|".encode())
            digest.update(contiguous.tobytes())
        return digest.hexdigest()

    def to_manifest(self) -> dict[str, Any]:
        return {"name": self.name, "count": self.count, "length": self.length,
                "depth": int(self.depth), "fingerprint": self.fingerprint(),
                **dict(self.metadata)}


def make_sequence_suite(name: str, concept_specs: Sequence[ConceptSpec], *,
                        length: int, count: int, initial_states: np.ndarray,
                        rng: np.random.Generator, restrict_concept_indices:
                        Sequence[int] | None = None, unseen_pairs: set[tuple[int, int]]
                        | None = None, require_both: tuple[set[int], set[int]] | None = None,
                        metadata: Mapping[str, Any] | None = None
                        ) -> ConceptSequenceSuite:
    concept_map = {spec.index: spec for spec in concept_specs}
    pool = list(restrict_concept_indices) if restrict_concept_indices is not None else [
        spec.index for spec in concept_specs]
    if not pool:
        raise ValueError("empty concept pool")
    if len(initial_states) < 1:
        raise ValueError("no initial states")
    collected: list[np.ndarray] = []
    total = 0
    attempts = 0
    while total < count:
        attempts += 1
        if attempts > 10000:
            raise RuntimeError(f"could not sample sequences for suite {name}")
        candidate = rng.choice(np.asarray(pool, dtype=np.int64), size=(max(count, 32), length))
        keep = np.ones(len(candidate), dtype=bool)
        if unseen_pairs is not None:
            for step in range(length - 1):
                pairs = list(zip(candidate[:, step].tolist(),
                                 candidate[:, step + 1].tolist()))
                for row, pair in enumerate(pairs):
                    if pair in unseen_pairs:
                        keep[row] = False
        if require_both is not None:
            set_a, set_b = require_both
            for row, seq in enumerate(candidate.tolist()):
                values = set(seq)
                if not (values & set_a and values & set_b):
                    keep[row] = False
        accepted = candidate[keep]
        if len(accepted):
            collected.append(accepted)
            total += len(accepted)
    concept_matrix = np.concatenate(collected, axis=0)[:count]
    indices = rng.integers(0, len(initial_states), size=count)
    initial = np.asarray(initial_states, dtype=np.int64)[indices]
    trajectory = apply_concept_sequence(concept_map, initial, concept_matrix)
    return ConceptSequenceSuite(
        name=name, concepts=concept_matrix.astype(np.int64), initial_states=initial,
        trajectory=trajectory, depth=int(length),
        metadata={"dataset_seed": None, "length": int(length),
                  **dict(metadata or {})})


def generate_standard_suites(concepts: Sequence[ConceptSpec], splits: StateSplits, *,
                             dataset_seed: int, observed_pairs: set[tuple[int, int]] | None = None,
                             include_mixed: tuple[set[int], set[int]] | None = None
                             ) -> dict[str, ConceptSequenceSuite]:
    """Generate deterministic evaluation sequence suites for the M2.2 concept world."""
    rng_seed = [int(dataset_seed), 2210]
    all_indices = [spec.index for spec in concepts]
    # Disjoint initial-state pools: test pool for held-out suites, unseen pool for a dedicated
    # unseen-initial-state suite; OOD pool for distribution shift.
    test_split = rng_seed
    rng = np.random.default_rng(test_split)
    perm = rng.permutation(len(splits.test))
    pool_a = splits.test[perm[: max(len(perm) // 2, 1)]]
    pool_b = splits.test[perm[max(len(perm) // 2, 1):]]
    if observed_pairs is None:
        observed_pairs = _default_observed_pairs(concepts)
    suites: dict[str, ConceptSequenceSuite] = {}
    cfg = (("seq5_heldout", 5, 300, pool_a, None, None),
           ("seq10_heldout", 10, 300, pool_a, None, None),
           ("seq15_heldout", 15, 200, pool_b, None, None),
           ("unseen_combinations", 5, 300, pool_b, observed_pairs, None),
           ("unseen_initial_states", 5, 300, splits.unseen_initial_pool, None, None),
           ("ood_initial_states", 5, 300, splits.ood_test, None, None))
    for name, length, count, initial_pool, unseen, both in cfg:
        suite_rng = np.random.default_rng([int(dataset_seed), 2211, _stable_suite_id(name)])
        suites[name] = make_sequence_suite(
            name, concepts, length=length, count=count, initial_states=initial_pool,
            rng=suite_rng, unseen_pairs=unseen, require_both=both,
            metadata={"dataset_seed": int(dataset_seed), "distribution":
                      "ood" if name == "ood_initial_states" else "in_distribution",
                      "unseen_initial_pool": name in ("unseen_initial_states",)})
    if include_mixed is not None:
        suite_rng = np.random.default_rng([int(dataset_seed), 2211, _stable_suite_id(
            "mixed_old_new")])
        suites["mixed_old_new"] = make_sequence_suite(
            "mixed_old_new", concepts, length=6, count=300, initial_states=splits.test,
            rng=suite_rng, require_both=include_mixed,
            metadata={"dataset_seed": int(dataset_seed), "distribution": "in_distribution"})
    return suites


def _stable_suite_id(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def _default_observed_pairs(concepts: Sequence[ConceptSpec]) -> set[tuple[int, int]]:
    indices = [spec.index for spec in concepts]
    if len(indices) < 2:
        return set()
    pairs: set[tuple[int, int]] = set()
    for i in range(len(indices)):
        pairs.add((indices[i], indices[(i + 1) % len(indices)]))
        pairs.add((indices[i], indices[(i + 2) % len(indices)]))
    return pairs


# ---------------------------------------------------------------------------
# Complexity variants (Environment E)
# ---------------------------------------------------------------------------

def context_dependent_concepts(base: Sequence[ConceptSpec], *, context_offset: int = 2,
                               context_min: int = 1) -> list[ConceptSpec]:
    """Each concept's condition additionally depends on another observable variable."""
    result: list[ConceptSpec] = []
    for spec in base:
        context_var = (spec.source_var + context_offset) % N_VARIABLES
        if context_var == spec.target_var:
            context_var = (context_var + 1) % N_VARIABLES
        result.append(replace(spec, context_var=context_var, context_min=context_min))
    return reindex(result)


def partial_observable_mask(observable_vars: Sequence[int]) -> list[bool]:
    observable = set(int(v) for v in observable_vars)
    return [i in observable for i in range(N_VARIABLES)]


def bayes_partial_observable_accuracy(concept: ConceptSpec, states: np.ndarray,
                                      hidden_vars: Sequence[int]) -> tuple[float, np.ndarray]:
    """Optimal accuracy and predictor given observed variables only (ties -> lowest class)."""
    states = np.asarray(states, dtype=np.int64)
    hidden = [int(v) for v in hidden_vars]
    observed = [v for v in range(N_VARIABLES) if v not in hidden]
    combinations = np.array(list(itertools.product(range(VOCAB_SIZE), repeat=len(hidden))),
                            dtype=np.int64)
    # Group observed rows; find the majority target class over hidden completions.
    counts: dict[tuple[int, ...], np.ndarray] = {}
    for observed_row in states[:, observed]:
        counts.setdefault(tuple(observed_row.tolist()), np.zeros(VOCAB_SIZE, dtype=np.int64))
    for observed_key in counts:
        expanded = np.zeros((len(combinations), N_VARIABLES), dtype=np.int64)
        expanded[:, observed] = np.asarray(observed_key, dtype=np.int64)
        if hidden:
            expanded[:, hidden] = combinations
        target = apply_concept(concept, expanded)
        counts[observed_key] = np.bincount(target, minlength=VOCAB_SIZE)
    predictions = np.zeros(len(states), dtype=np.int64)
    for i, row in enumerate(states):
        counts_row = counts[tuple(row[observed].tolist())]
        predictions[i] = int(np.argmax(counts_row))  # np.argmax tie -> lowest class
    accuracy = float(np.mean(predictions == apply_concept(concept, states)))
    return accuracy, predictions


def concept_dataset_fingerprint(concepts: Sequence[ConceptSpec], splits: StateSplits,
                                suites: Mapping[str, ConceptSequenceSuite]) -> str:
    payload = {
        "concepts": [spec.to_dict() for spec in concepts],
        "splits": splits.fingerprint(),
        "suites": {name: suite.fingerprint() for name, suite in sorted(suites.items())},
    }
    import json
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8")).hexdigest()
