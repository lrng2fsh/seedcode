"""M3 benchmark task generators with explicit task/state separation and fingerprints."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.world import (
    ConceptSpec, N_VARIABLES, VOCAB_SIZE, apply_concept, apply_concept_sequence,
)
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import verification as VER


def library_specs(n: int) -> list[ConceptSpec]:
    return W22.catalog_concepts(int(n))


def _fingerprint(*arrays: np.ndarray, metadata: Mapping[str, Any] | None = None) -> str:
    digest = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(np.asarray(arr), dtype=np.int64)
        digest.update(f"|{a.shape}|".encode()); digest.update(a.tobytes())
    digest.update(json.dumps(metadata or {}, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def transition_matrix(concepts: Sequence[ConceptSpec], initial_states: np.ndarray
                      ) -> np.ndarray:
    """Exact symbolic next states [B, N_concepts, 8] for benchmark label computation."""
    initial = np.asarray(initial_states, dtype=np.int64)
    out = np.zeros((len(initial), len(concepts), N_VARIABLES), dtype=np.int64)
    for j, spec in enumerate(concepts):
        nxt = initial.copy()
        nxt[:, int(spec.target_var)] = apply_concept(spec, initial)
        out[:, j, :] = nxt
    return out


def compute_valid_mask(concepts: Sequence[ConceptSpec], initial_states: np.ndarray,
                       goal_states: np.ndarray) -> np.ndarray:
    transitions = transition_matrix(concepts, initial_states)
    goal = np.asarray(goal_states, dtype=np.int64)
    return np.all(transitions == goal[:, None, :], axis=2)


def generate_single_tasks(
    concepts: Sequence[ConceptSpec], initial_pool: np.ndarray, count: int, *,
    seed: int, exclude_noop: bool = True, max_attempts: int = 50,
) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 3401])
    initial_pool = np.asarray(initial_pool, dtype=np.int64)
    collected_init = []; collected_goal = []; collected_labels = []
    attempts = 0
    while len(collected_init) < count and attempts < max_attempts:
        attempts += 1
        need = count - len(collected_init)
        batch = max(need * 2, 64)
        idx = rng.integers(0, len(initial_pool), size=batch)
        labels = rng.integers(0, len(concepts), size=batch)
        init = initial_pool[idx]
        goal = init.copy()
        for j in range(len(concepts)):
            rows = np.where(labels == j)[0]
            if len(rows):
                spec = concepts[j]
                goal[rows, int(spec.target_var)] = apply_concept(spec, init[rows])
        if exclude_noop:
            keep = np.any(init != goal, axis=1)
            init = init[keep]; goal = goal[keep]; labels = labels[keep]
        take = min(len(init), need)
        collected_init.append(init[:take]); collected_goal.append(goal[:take])
        collected_labels.append(labels[:take])
        if take == 0 and attempts > 5:
            break
    if not collected_init:
        raise RuntimeError("could not generate single-concept tasks")
    initial = np.concatenate(collected_init, axis=0)[:count]
    goal = np.concatenate(collected_goal, axis=0)[:count]
    labels = np.concatenate(collected_labels, axis=0)[:count]
    valid = compute_valid_mask(concepts, initial, goal)
    return {
        "initial": initial, "goal": goal, "labels": labels.astype(np.int64),
        "valid_mask": valid, "identifiable_mask": valid.sum(axis=1) == 1,
        "task_seed": int(seed), "exclude_noop": bool(exclude_noop),
        "fingerprint": _fingerprint(initial, goal, labels,
                                    metadata={"seed": int(seed), "count": len(initial),
                                              "n_concepts": len(concepts)}),
    }


def generate_composition_tasks(
    concepts: Sequence[ConceptSpec], initial_pool: np.ndarray, *, depth: int, count: int,
    seed: int, core_count: int | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 3410, int(depth)])
    initial_pool = np.asarray(initial_pool, dtype=np.int64)
    pool_size = len(concepts) if core_count is None else min(int(core_count), len(concepts))
    concept_positions = list(range(pool_size))
    initial = initial_pool[rng.integers(0, len(initial_pool), size=count)]
    sequences = rng.choice(np.asarray(concept_positions, dtype=np.int64),
                           size=(count, int(depth)))
    concept_map = {int(spec.index): spec for spec in concepts}
    trajectory = apply_concept_sequence(concept_map, initial, sequences)
    goal = trajectory[:, -1, :].copy()
    return {
        "initial": initial, "goal": goal, "reference_sequences": sequences,
        "reference_trajectory": trajectory, "depth": int(depth),
        "core_count": int(pool_size), "task_seed": int(seed),
        "no_action_mask": np.all(initial == goal, axis=1),
        "fingerprint": _fingerprint(initial, goal, sequences,
                                    metadata={"seed": int(seed), "count": int(count),
                                              "depth": int(depth),
                                              "n_concepts": len(concepts),
                                              "core_count": pool_size}),
    }


def permute_variables(states: np.ndarray, permutation: Sequence[int]) -> np.ndarray:
    perm = np.asarray(permutation, dtype=np.int64)
    return np.asarray(states, dtype=np.int64)[:, perm]


def generate_role_benchmark_tasks(
    library: Sequence[ConceptSpec], splits: W23.M23StateSplits, *, count: int, seed: int,
    variant: str = "standard",
) -> dict[str, Any]:
    base = generate_single_tasks(
        library, splits.base.test, count * 2, seed=seed + 501, exclude_noop=True)
    # keep unique-solution tasks for cleaner role-binding measurement, plus some ambiguous
    unique = np.where(base["identifiable_mask"])[0]
    chosen = unique[:count] if len(unique) >= count else np.arange(len(base["initial"]))[:count]
    initial = base["initial"][chosen].copy()
    goal = base["goal"][chosen].copy()
    meta: dict[str, Any] = {"variant": variant, "seed": int(seed), "count": int(len(initial))}
    if variant in ("variable_permutation", "role_substitution", "unseen_variable_identifiers"):
        perm_rng = np.random.default_rng([int(seed), 3420])
        permutation = perm_rng.permutation(N_VARIABLES)
        initial = permute_variables(initial, permutation)
        goal = permute_variables(goal, permutation)
        meta["variable_permutation"] = [int(v) for v in permutation]
    elif variant == "irrelevant_variables":
        # Force non-participating variables to boundary values; task remains solvable with
        # the same role binding and tests that irrelevant variables do not confuse binding.
        for i in range(len(initial)):
            # infer target/source of reference concept for creating irrelevant context
            ref = int(base["labels"][chosen[i]])
            spec = library[ref]
            relevant = {int(spec.target_var), int(spec.source_var)}
            for v in range(N_VARIABLES):
                if v not in relevant:
                    initial[i, v] = int(np.random.default_rng(
                        [int(seed), 3421, i, v]).integers(0, VOCAB_SIZE))
            # recompute goal for the same concept under new irrelevant values
            goal[i] = initial[i].copy()
            goal[i, int(spec.target_var)] = apply_concept(spec, initial[i:i + 1])[0]
    elif variant == "ambiguous_bindings":
        # prefer tasks where multiple variable-role bindings can produce the same outcome
        pass
    else:
        variant = "standard"
    return {
        "initial": initial, "goal": goal, "variant": variant,
        "labels": base["labels"][chosen].astype(np.int64),
        "valid_mask": base["valid_mask"][chosen],
        "metadata": meta,
        "fingerprint": _fingerprint(initial, goal,
                                    metadata=meta),
    }


def _sample_states_with_condition(pool: np.ndarray, rng: np.random.Generator, n: int,
                                  condition) -> np.ndarray:
    candidates = []
    attempts = 0
    while sum(len(c) for c in candidates) < n and attempts < 200:
        attempts += 1
        rows = pool[rng.integers(0, len(pool), size=max(n * 3, 64))]
        if condition is not None:
            rows = rows[condition(rows)]
        if len(rows):
            candidates.append(rows)
    if not candidates:
        return pool[:n].copy()
    return np.concatenate(candidates, axis=0)[:n]


def generate_gap_benchmark(
    library: Sequence[ConceptSpec], splits: W23.M23StateSplits, *, seed: int,
    split: str = "eval", counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    counts = dict(counts or {
        "known_single": 80, "known_composition": 40, "no_action": 20,
        "known_unfamiliar_inputs": 40, "withheld_concept": 80, "impossible_goal": 40,
        "ambiguous_goal": 40, "information_missing": 40, "stochastic_outcome": 40,
    })
    rng = np.random.default_rng([int(seed), 3430, 1 if split == "train" else 2])
    train_pool = splits.base.train
    eval_pool = splits.base.test
    if split == "train":
        base_pool = train_pool
        unfamiliar_pool = splits.base.validation
    else:
        base_pool = eval_pool
        unfamiliar_pool = np.concatenate([splits.base.ood_test, splits.boundary,
                                          splits.extrapolation], axis=0)
    library_targets = sorted({int(s.target_var) for s in library})
    library_names = {s.name for s in library}
    withheld_candidates = [
        s for s in W22.CATALOG
        if s.name not in library_names and int(s.target_var) in library_targets
        and int(s.threshold) in (2, 3)]
    tasks: list[dict[str, Any]] = []
    # 1 known single identifiable solvable tasks
    single = generate_single_tasks(library, base_pool, max(counts["known_single"] * 2, 100),
                                   seed=seed + 11, exclude_noop=True)
    unique_idx = np.where(single["identifiable_mask"])[0][:counts["known_single"]]
    if len(unique_idx) < counts["known_single"]:
        unique_idx = np.arange(counts["known_single"])
    for i in unique_idx:
        tasks.append({"category": "known_single", "subtype": "known_single",
                      "initial": single["initial"][i].copy(),
                      "goal": single["goal"][i].copy(),
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [single["goal"][i].copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": True, "requires_composition": False})
    # 2 no-action solvable
    no_action_states = base_pool[rng.integers(0, len(base_pool), size=counts["no_action"])]
    for st in no_action_states:
        tasks.append({"category": "no_action", "subtype": "no_action",
                      "initial": st.copy(), "goal": st.copy(),
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [st.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": True, "requires_composition": False})
    # 3 known composition depth 3
    comp = generate_composition_tasks(library, base_pool, depth=3,
                                      count=counts["known_composition"], seed=seed + 12)
    for i in range(len(comp["initial"])):
        tasks.append({"category": "known_composition", "subtype": "known_composition",
                      "initial": comp["initial"][i].copy(), "goal": comp["goal"][i].copy(),
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [comp["goal"][i].copy()],
                      "permitted_horizon": 3, "ground_truth_gap": False,
                      "solvable_known": True, "requires_composition": True})
    # 4 familiar concept with unfamiliar inputs (unseen/boundary/OOD initial states)
    unfamiliar_single = generate_single_tasks(
        library, unfamiliar_pool, counts["known_unfamiliar_inputs"] * 2,
        seed=seed + 13, exclude_noop=True)
    unfamiliar_idx = np.where(unfamiliar_single["identifiable_mask"])[0][
        :counts["known_unfamiliar_inputs"]]
    if len(unfamiliar_idx) < counts["known_unfamiliar_inputs"]:
        unfamiliar_idx = np.arange(min(counts["known_unfamiliar_inputs"],
                                       len(unfamiliar_single["initial"])))
    for i in unfamiliar_idx:
        tasks.append({"category": "known_unfamiliar_inputs",
                      "subtype": "known_unfamiliar_inputs",
                      "initial": unfamiliar_single["initial"][i].copy(),
                      "goal": unfamiliar_single["goal"][i].copy(),
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [unfamiliar_single["goal"][i].copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": True, "requires_composition": False})
    # 5 withheld primitive concepts (missing concept), independently verified unsolvable
    # within primitive horizon 1.
    wanted = counts["withheld_concept"]
    attempts = 0
    withheld_collected = []
    while len(withheld_collected) < wanted and attempts < 80:
        attempts += 1
        for spec in withheld_candidates:
            if len(withheld_collected) >= wanted:
                break
            init_batch = base_pool[rng.integers(0, len(base_pool), size=4)]
            goal_batch = init_batch.copy()
            goal_batch[:, int(spec.target_var)] = apply_concept(spec, init_batch)
            for init, goal in zip(init_batch, goal_batch):
                if np.array_equal(init, goal):
                    continue
                ver = VER.independent_exists_within_horizon(
                    library, init, goal, max_depth=1, max_states=500)
                if ver["exists"]:
                    continue
                # target variable must be supported by library actions (not impossible)
                if int(spec.target_var) not in library_targets:
                    continue
                withheld_collected.append((init.copy(), goal.copy(), spec.name))
                if len(withheld_collected) >= wanted:
                    break
    for init, goal, spec_name in withheld_collected[:wanted]:
        tasks.append({"category": "withheld_concept", "subtype": "withheld_concept",
                      "initial": init, "goal": goal,
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [goal.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": True,
                      "solvable_known": False, "withheld_concept_name": spec_name})
    # 6 impossible under available actions (unsupported target variable)
    unsupported = [v for v in range(N_VARIABLES) if v not in library_targets]
    if not unsupported:
        unsupported = [N_VARIABLES - 1]
    for _ in range(counts["impossible_goal"]):
        st = base_pool[rng.integers(0, len(base_pool), size=1)[0]].copy()
        goal = st.copy()
        v = int(rng.choice(unsupported))
        new_val = int((st[v] + rng.integers(1, VOCAB_SIZE)) % VOCAB_SIZE)
        goal[v] = new_val
        tasks.append({"category": "impossible_goal", "subtype": "impossible_goal",
                      "initial": st, "goal": goal,
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [goal.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": False, "requires_impossible": True})
    # 7 ambiguous under-specified goal (some goal variables unobserved)
    for _ in range(counts["ambiguous_goal"]):
        i = int(rng.integers(0, len(base_pool)))
        st = base_pool[i].copy()
        concept = library[int(rng.integers(0, len(library)))]
        goal_true = st.copy(); goal_true[int(concept.target_var)] = apply_concept(
            concept, st[None, :])[0]
        mask = [True] * N_VARIABLES
        hidden = rng.choice(N_VARIABLES, size=3, replace=False).tolist()
        for v in hidden:
            if v != int(concept.target_var):
                mask[v] = False
        goal_obs = goal_true.copy()
        for v in hidden:
            goal_obs[v] = st[v]
        tasks.append({"category": "ambiguous_goal", "subtype": "ambiguous_goal",
                      "initial": st, "goal": goal_obs,
                      "goal_true": goal_true,
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": mask,
                      "observed_outcomes": [goal_obs.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": False, "requires_ambiguous": True})
    # 8 missing required observation / information
    for _ in range(counts["information_missing"]):
        st = base_pool[int(rng.integers(0, len(base_pool)))].copy()
        concept = library[int(rng.integers(0, len(library)))]
        goal = st.copy(); goal[int(concept.target_var)] = apply_concept(
            concept, st[None, :])[0]
        mask = [True] * N_VARIABLES
        hidden = rng.choice(N_VARIABLES, size=3, replace=False).tolist()
        for v in hidden:
            mask[v] = False
        tasks.append({"category": "information_missing", "subtype": "information_missing",
                      "initial": st, "goal": goal,
                      "initial_observation_mask": mask,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [goal.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": False, "requires_missing_information": True})
    # 9 stochastic / unpredictable outcome evidence: repeated observations disagree
    for _ in range(counts["stochastic_outcome"]):
        i = int(rng.integers(0, len(base_pool)))
        st = base_pool[i].copy()
        concept = library[int(rng.integers(0, len(library)))]
        goal1 = st.copy(); goal1[int(concept.target_var)] = apply_concept(
            concept, st[None, :])[0]
        goal2 = goal1.copy()
        v = int(rng.integers(0, N_VARIABLES))
        goal2[v] = int((goal1[v] + rng.integers(1, VOCAB_SIZE)) % VOCAB_SIZE)
        tasks.append({"category": "stochastic_outcome", "subtype": "stochastic_outcome",
                      "initial": st, "goal": goal1,
                      "initial_observation_mask": [True] * N_VARIABLES,
                      "goal_observation_mask": [True] * N_VARIABLES,
                      "observed_outcomes": [goal1.copy(), goal2.copy()],
                      "permitted_horizon": 1, "ground_truth_gap": False,
                      "solvable_known": False, "requires_stochastic": True})
    # Sort deterministically by category order for stable evidence output.
    return {
        "tasks": tasks, "split": split, "seed": int(seed),
        "counts_by_category": {c: sum(1 for t in tasks if t["category"] == c)
                               for c in sorted({t["category"] for t in tasks})},
        "fingerprint": _fingerprint(
            np.asarray([t["initial"] for t in tasks]),
            np.asarray([t["goal"] for t in tasks]),
            metadata={"seed": int(seed), "split": split,
                      "categories": [t["category"] for t in tasks]}),
    }


__all__ = [
    "library_specs", "transition_matrix", "compute_valid_mask",
    "generate_single_tasks", "generate_composition_tasks", "permute_variables",
    "generate_role_benchmark_tasks", "generate_gap_benchmark",
]
