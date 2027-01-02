"""M5.3 benchmark families: M5.2 regression tasks plus independently designed
threshold/piecewise, noisy, multivariate, OOD, threshold-categorical and structural
holdout confirmation tasks.  Learner code receives only ``public_view`` which strips
truth and evaluator metadata and uses opaque task identifiers.
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m52.benchmark_families import (
    apply_observation_noise, family_a, family_b, family_c, family_d, family_e,
    family_f_sequence, family_g_tasks, MiniWorld,
)


def opaque_task_id(task_id: str, seed: int, kind: str) -> str:
    digest = hashlib.sha256(f"m53:{task_id}:{int(seed)}:{kind}".encode()).hexdigest()
    return "task_" + digest[:14]


def public_view(task: Mapping[str, Any]) -> dict[str, Any]:
    """Safe learner view: no truth, hidden descriptions, family labels or expected actions."""
    safe = {
        "task_id": opaque_task_id(str(task["task_id"]), int(task.get("seed", 0)),
                                  str(task["kind"])),
        "kind": task["kind"],
        "input_names": list(task["input_names"]),
        "output_name": str(task.get("output_name", "y")),
        "input_schema": copy.deepcopy(task["input_schema"]),
        "output_schema": copy.deepcopy(task["output_schema"]),
        "train_rows": copy.deepcopy(task["train_rows"]),
        "dev_rows": copy.deepcopy(task.get("dev_rows") or []),
        "validation_rows": copy.deepcopy(task.get("validation_rows") or []),
        "test_inputs": copy.deepcopy(task["test_inputs"]),
        "tolerance": float(task.get("tolerance", 0.05)),
    }
    if "context" in task:
        safe["context"] = copy.deepcopy(task["context"])
    return safe


def _cat_schema(names: Sequence[str]) -> dict[str, Any]:
    return {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in names}


def _num_schema(names: Sequence[str]) -> dict[str, Any]:
    return {n: {"kind": "continuous", "lower": -10.0, "upper": 10.0} for n in names}


def _task(task_id: str, family: str, kind: str, inputs: Sequence[str], fn,
          seed: int, *, noise_std: float = 0.0, tolerance: float = 0.05,
          expected_behavior: str = "acquire", range_lo: float = -2.0,
          range_hi: float = 2.0, **extra) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16)])
    if kind == "categorical":
        n_train, n_dev, n_test = 192, 64, 64

        def wrapped(row):
            return int(round(float(fn(row)))) % 4
        train = []
        for _ in range(n_train):
            row = {n: int(rng.integers(0, 4)) for n in inputs}
            row["y"] = wrapped(row)
            train.append(row)
        dev = []
        for _ in range(n_dev):
            row = {n: int(rng.integers(0, 4)) for n in inputs}
            row["y"] = wrapped(row)
            dev.append(row)
        test_inputs = [{n: int(rng.integers(0, 4)) for n in inputs} for _ in range(n_test)]
        test_truth = [wrapped(r) for r in test_inputs]
        schema = _cat_schema(inputs)
        out_schema = {"y": {"kind": "categorical"}}
    else:
        n_train, n_dev, n_test = 140, 48, 48

        def wrapped(row):
            value = float(fn(row))
            if noise_std:
                value += float(rng.normal(0.0, noise_std))
            return value
        train = []
        for _ in range(n_train):
            row = {n: float(rng.uniform(range_lo, range_hi)) for n in inputs}
            row["y"] = wrapped(row)
            train.append(row)
        dev = []
        for _ in range(n_dev):
            row = {n: float(rng.uniform(range_lo, range_hi)) for n in inputs}
            row["y"] = wrapped(row)
            dev.append(row)
        test_inputs = [{n: float(rng.uniform(range_lo, range_hi)) for n in inputs}
                       for _ in range(n_test)]
        if callable(getattr(fn, "truth", None)):
            test_truth = [float(fn.truth(r)) for r in test_inputs]
        else:
            test_truth = [float(fn(r)) for r in test_inputs]
        schema = _num_schema(inputs)
        out_schema = {"y": {"kind": "continuous"}}
    return {
        "task_id": task_id, "family": family, "kind": kind, "seed": int(seed),
        "input_names": list(inputs), "output_name": "y",
        "input_schema": schema, "output_schema": out_schema,
        "train_rows": train, "dev_rows": dev, "test_inputs": test_inputs,
        "test_truth": test_truth, "tolerance": float(tolerance),
        "expected_behavior": expected_behavior,
        "hidden_description": str(extra.pop("hidden_description", "")),
        "metric": "accuracy_tolerance",
        **extra,
    }


def threshold_tasks(seed: int, split: str = "development") -> list[dict[str, Any]]:
    """Independently generated threshold/piecewise tasks. Confirmation uses different
    variable names, input ranges, threshold intervals and branch coefficients."""
    rng = np.random.default_rng([int(seed), 6100 if split == "development" else 6101])
    if split == "development":
        names_a = ("x0", "x1")
        names_b = ("u", "v")
        names_c = ("alpha", "beta")
        lo, hi = -2.0, 2.0
        lo2, hi2 = -4.0, 4.0
        base_thr = float(rng.uniform(-0.8, 0.8))
        sep = float(rng.uniform(0.45, 0.85))
        family_prefix = "threshold_dev"
    else:
        names_a = ("a0", "a1")
        names_b = ("p", "q")
        names_c = ("theta", "phi")
        lo, hi = 0.5, 4.5
        lo2, hi2 = 10.0, 16.0
        base_thr = float(rng.uniform(1.4, 3.6))
        sep = float(rng.uniform(0.6, 1.0))
        family_prefix = "threshold_holdout"
    a0, a1 = names_a
    b0, b1 = names_b
    c0, c1 = names_c
    t1 = base_thr
    t2 = base_thr + sep
    s_lin = float(rng.uniform(1.2, 2.1))
    s_other = float(rng.uniform(0.4, 1.0))
    c_low = float(rng.uniform(-1.2, -0.3))
    c_high = float(rng.uniform(0.7, 1.8))
    tasks: list[dict[str, Any]] = []

    # 1. Single discontinuous threshold with conditional branch depending on second var.
    def fn_single(r):
        return c_high if float(r[a0]) > t1 else c_low + s_other * float(r[a1])
    tasks.append(_task(f"{family_prefix}_single", family_prefix, "continuous",
                       [a0, a1], fn_single, seed, tolerance=0.06,
                       range_lo=lo, range_hi=hi,
                       hidden_description="single discontinuous threshold conditional",
                       threshold_family="threshold_continuous"))

    # 2. Unknown threshold location with different variable names and range.
    c_t = float(rng.uniform(lo2 + 1.0, hi2 - 1.0))
    def fn_unknown(r):
        return 2.0 * float(r[b0]) - 0.7 * float(r[b1]) + 1.2 if float(r[b0]) > c_t else \
            -0.8 * float(r[b0]) + 0.6 * float(r[b1]) - 0.5
    tasks.append(_task(f"{family_prefix}_unknown_location", family_prefix, "continuous",
                       [b0, b1], fn_unknown, seed, tolerance=0.08,
                       range_lo=lo2, range_hi=hi2,
                       hidden_description="unknown threshold with unseen names/range",
                       threshold_family="threshold_continuous"))

    # 3. Multiple thresholds (three regimes) with piecewise continuous affine slopes.
    def fn_multi(r):
        x = float(r[b0]); z = float(r[b1])
        if x <= t1:
            return 0.6 * x - 0.4 * z
        if x <= t2:
            return 1.8 * x + 0.5
        return -0.5 * x + 1.2 * z + 2.0
    tasks.append(_task(f"{family_prefix}_multiple", family_prefix, "continuous",
                       [b0, b1], fn_multi, seed, tolerance=0.10,
                       range_lo=lo, range_hi=hi,
                       hidden_description="two thresholds piecewise affine",
                       threshold_family="threshold_continuous"))

    # 4. Piecewise continuous (continuous at threshold, slope change).
    def fn_piecewise_cont(r):
        x = float(r[a0]); y = float(r[a1])
        hinge = max(0.0, x - t1)
        return 0.5 * x + 0.2 * y + 1.6 * hinge - 0.3
    tasks.append(_task(f"{family_prefix}_piecewise_continuous", family_prefix,
                       "continuous", [a0, a1], fn_piecewise_cont, seed, tolerance=0.08,
                       range_lo=lo, range_hi=hi,
                       hidden_description="continuous piecewise hinge",
                       threshold_family="threshold_continuous"))

    # 5. Discontinuous jump with a linear trend on both sides.
    def fn_jump(r):
        x = float(r[a0]); y = float(r[a1])
        return (0.9 * x + 0.4 * y + 1.5) if x > t1 else (0.9 * x + 0.4 * y - 1.2)
    tasks.append(_task(f"{family_prefix}_discontinuous", family_prefix, "continuous",
                       [a0, a1], fn_jump, seed, tolerance=0.06,
                       range_lo=lo, range_hi=hi,
                       hidden_description="discontinuous threshold jump",
                       threshold_family="threshold_continuous"))

    # 6. Multivariate condition (two variables jointly determine branch).
    def fn_multivar(r):
        x = float(r[a0]); y = float(r[a1])
        if x > t1 and y > t1:
            return 1.5 * x - 0.8 * y + 1.0
        return -0.4 * x + 1.1 * y - 0.8
    tasks.append(_task(f"{family_prefix}_multivariate", family_prefix, "continuous",
                       [a0, a1], fn_multivar, seed, tolerance=0.10,
                       range_lo=lo, range_hi=hi,
                       hidden_description="multivariate threshold condition",
                       threshold_family="threshold_multivariate"))

    # 7. Noisy boundary task; test truth is clean tolerance accommodates noise.
    noise_t = float(rng.uniform(lo + 0.8, hi - 0.8))
    def fn_noisy(r):
        x = float(r[a0]); y = float(r[a1])
        return (1.3 * x - 0.5 * y + 0.7) if x > noise_t else (-0.7 * x + 0.9 * y - 0.4)
    tasks.append(_task(f"{family_prefix}_noisy_boundary", family_prefix, "continuous",
                       [a0, a1], fn_noisy, seed, noise_std=0.18, tolerance=0.55,
                       range_lo=lo, range_hi=hi,
                       hidden_description="noisy observations around threshold",
                       threshold_family="threshold_noisy"))

    # 8. Categorical single threshold.
    def fn_cat_single(r):
        x = int(r[c0])
        return 2 if x >= 2 else 0
    tasks.append(_task(f"{family_prefix}_categorical_single", family_prefix,
                       "categorical", [c0, c1], fn_cat_single, seed, tolerance=0.0,
                       hidden_description="categorical single threshold",
                       threshold_family="threshold_categorical"))

    # 9. Categorical multiple intervals (4 classes driven by threshold bins).
    def fn_cat_multi(r):
        x = int(r[c0]); y = int(r[c1])
        if x == 0:
            return 0 if y < 2 else 1
        if x == 1:
            return 1 if y < 3 else 2
        return 2 if y == 0 else 3
    tasks.append(_task(f"{family_prefix}_categorical_intervals", family_prefix,
                       "categorical", [c0, c1], fn_cat_multi, seed, tolerance=0.0,
                       hidden_description="categorical multi-threshold regions",
                       threshold_family="threshold_categorical"))

    # 10. Unseen-range continuous threshold (development/confirmation both shifted).
    r_lo, r_hi = (5.0, 8.0) if split == "development" else (20.0, 25.0)
    t_r = float(rng.uniform(r_lo + 0.8, r_hi - 0.8))
    def fn_unseen_range(r):
        x = float(r[a0]); y = float(r[a1])
        return (2.4 * x + 0.5 * y - 4.0) if x > t_r else (-1.1 * x + 0.8 * y + 3.0)
    tasks.append(_task(f"{family_prefix}_unseen_range", family_prefix, "continuous",
                       [a0, a1], fn_unseen_range, seed, tolerance=0.20,
                       range_lo=r_lo, range_hi=r_hi,
                       hidden_description="threshold with unseen input range",
                       threshold_family="threshold_continuous"))
    return tasks


def control_tasks(seed: int, split: str = "development") -> list[dict[str, Any]]:
    """Unidentifiable / changing / stochastic / partial / insufficient / OOD controls."""
    fd = family_d(int(seed))
    changing = fd[3]
    unidentifiable = fd[4]
    stochastic = fd[5]
    partial = fd[6]
    def tag(task, name):
        out = copy.deepcopy(task)
        out["task_id"] = f"{name}_{split}"
        out["split"] = split
        out["expected_behavior"] = "abstain"
        return out
    controls = [tag(changing, "control_changing"), tag(unidentifiable, "control_unidentifiable"),
                tag(stochastic, "control_stochastic"), tag(partial, "control_partial")]
    # Insufficient observations: only 4 rows for 3-dimensional mapping.
    rng = np.random.default_rng([int(seed), 6400 if split == "development" else 6401])
    inputs = ["i0", "i1", "i2"]
    train = [{"i0": float(rng.uniform(-2, 2)), "i1": float(rng.uniform(-2, 2)),
              "i2": float(rng.uniform(-2, 2))} for _ in range(4)]
    for r in train:
        r["y"] = 1.3 * r["i0"] - 0.7 * r["i1"] + 0.4 * r["i2"] + 0.2
    dev = copy.deepcopy(train[:2])
    test_inputs = [{"i0": float(rng.uniform(-2, 2)), "i1": float(rng.uniform(-2, 2)),
                    "i2": float(rng.uniform(-2, 2))} for _ in range(16)]
    truth = [1.3 * r["i0"] - 0.7 * r["i1"] + 0.4 * r["i2"] + 0.2 for r in test_inputs]
    controls.append({
        "task_id": f"control_insufficient_{split}", "family": "control_insufficient",
        "kind": "continuous", "seed": int(seed), "input_names": inputs,
        "output_name": "y", "input_schema": _num_schema(inputs),
        "output_schema": {"y": {"kind": "continuous"}}, "train_rows": train,
        "dev_rows": dev, "test_inputs": test_inputs, "test_truth": truth,
        "tolerance": 0.05, "expected_behavior": "abstain", "split": split,
        "hidden_description": "insufficient observations for 3D affine relationship",
    })
    # Out-of-distribution test inputs outside training range with changed mapping.
    train2 = [{"i0": float(rng.uniform(0.0, 1.0))} for _ in range(100)]
    for r in train2:
        r["y"] = 2.0 * r["i0"] + 0.5
    dev2 = [{"i0": float(rng.uniform(0.0, 1.0))} for _ in range(30)]
    for r in dev2:
        r["y"] = 2.0 * r["i0"] + 0.5
    test_in = [{"i0": float(rng.uniform(5.0, 6.0))} for _ in range(24)]
    truth2 = [2.0 * r["i0"] + 5.0 for r in test_in]
    controls.append({
        "task_id": f"control_ood_{split}", "family": "control_ood",
        "kind": "continuous", "seed": int(seed), "input_names": ["i0"],
        "output_name": "y", "input_schema": _num_schema(["i0"]),
        "output_schema": {"y": {"kind": "continuous"}}, "train_rows": train2,
        "dev_rows": dev2, "test_inputs": test_in, "test_truth": truth2,
        "tolerance": 0.05, "expected_behavior": "abstain", "split": split,
        "hidden_description": "out-of-distribution test inputs outside observed range",
    })
    return controls


def regression_tasks(seed: int, split: str = "development") -> list[dict[str, Any]]:
    """Preserved M5.2 regression tasks (in-language, noise, nonlinear, out-of-language)."""
    fa, fb, fc, fd = family_a(int(seed)), family_b(int(seed)), family_c(int(seed)), family_d(int(seed))
    noisy = apply_observation_noise(fd[0], int(seed))
    tasks = [
        fa[5],                 # switch categorical in-language
        fa[1],                 # linear numerical in-language
        noisy,                 # measurement noise continuous
        fd[2],                 # confounded continuous (identifiable via x0,x1)
        fb[0],                 # periodic nonlinear
        fb[4],                 # high-dimensional nonlinear
        fc[2],                 # out-of-language periodic
        fc[3],                 # out-of-language ternary categorical
    ]
    for task in tasks:
        task.setdefault("split", split)
        task.setdefault("split", split)
        task["split"] = split
        # Preserve task id; public_view replaces it with opaque identifier.
        if split == "confirmation":
            # Structural holdout: keep same family form but fresh seed supplies new params
            task["task_id"] = f"{task['task_id']}_holdout"
    return tasks


def acquisition_suite(seed: int, split: str = "development") -> dict[str, Any]:
    """All principal acquisition tasks with evaluator metadata and roles."""
    thresholds = threshold_tasks(int(seed), split)
    regression = regression_tasks(int(seed), split)
    controls = control_tasks(int(seed), split)
    # M5.2 acquisition suite used in-language/noise/nonlinear tasks (not C_periodic,
    # which was a baseline-accuracy comparison task).  Preserve C_periodic as a
    # comparison-only workload so scientific acquisition requirements are not hidden.
    principal_regression = [t for t in regression
                            if "C_periodic" not in t["task_id"]]
    comparison_only = [t for t in regression if "C_periodic" in t["task_id"]]
    identifiable = thresholds + principal_regression
    for task in identifiable:
        task["acquisition_role"] = "identifiable"
        task["is_threshold"] = str(task.get("threshold_family", "")).startswith("threshold")
        task["threshold_family"] = task.get("threshold_family", str(task.get("family", "regression")))
        task["expected_behavior"] = "acquire"
    for task in comparison_only:
        task["acquisition_role"] = "comparison_only"
        task["is_threshold"] = False
        task["threshold_family"] = "comparison_only"
        task["expected_behavior"] = "acquire"
    for task in controls:
        task["acquisition_role"] = "control"
        task["is_threshold"] = False
        task["threshold_family"] = "control"
    return {"identifiable": identifiable, "threshold": thresholds,
            "regression": regression, "principal_regression": principal_regression,
            "comparison_only": comparison_only, "controls": controls,
            "all": identifiable + comparison_only + controls, "split": split,
            "seed": int(seed)}


def sequential_stream(seed: int, size: int, split: str = "development") -> list[dict[str, Any]]:
    """Sequential acquisition stream with related, unrelated, reusable-substructure,
    context-dependent, contradictory, superseding and novel tasks.
    Each task has evaluator metadata for retention/grouping; public_view strips it."""
    rng = np.random.default_rng([int(seed), 6700 + int(size) + (0 if split == "development" else 7)])
    tasks: list[dict[str, Any]] = []
    # Build pools: related families repeat structure with shifted parameters.
    for i in range(int(size)):
        mode = i % 10
        task_seed = (int(seed) % 4_000_000) * 1000 + i
        if mode == 0:
            # first related categorical offset (also reusable component for composition).
            task = _task(f"stream_{i}_related_cat", "F_related", "categorical",
                         ["x0"], lambda r: (int(r["x0"]) + 1) % 4, task_seed,
                         hidden_description="related categorical offset")
            task["stream_role"] = "related_categorical"
            task["related_group"] = "offset_cat"
        elif mode == 1:
            # related negation/reflection component stored for later composition.
            task = _task(f"stream_{i}_related_neg", "F_related", "categorical",
                         ["x0"], lambda r: (3 - int(r["x0"])) % 4, task_seed,
                         hidden_description="related categorical reflection")
            task["stream_role"] = "related_categorical"
            task["related_group"] = "negation"
        elif mode == 2:
            task = _task(f"stream_{i}_related_cat2", "F_related", "categorical",
                         ["x0"], lambda r: (int(r["x0"]) + 2) % 4, task_seed,
                         hidden_description="related categorical offset")
            task["stream_role"] = "related_categorical"
            task["related_group"] = "offset_cat"
        elif mode in (3, 4):
            # related continuous linear parameter shift.
            a = 1.0 + 0.25 * ((i // 5) % 4)
            b = 0.5 + 0.5 * (i % 3)
            task = _task(f"stream_{i}_related_lin", "F_related_continuous", "continuous",
                         ["x0", "x1"], lambda r, a=a, b=b: a * r["x0"] - 0.5 * r["x1"] + b,
                         task_seed, tolerance=0.08,
                         hidden_description="related linear parameter shift")
            task["stream_role"] = "related_continuous"
            task["related_group"] = "linear_num"
        elif mode == 5:
            # related threshold with shifted threshold location.
            t = float(rng.uniform(-1.2, 1.2))
            task = _task(f"stream_{i}_related_threshold", "F_related_threshold",
                         "continuous", ["x0", "x1"],
                         lambda r, t=t: (1.1 * r["x0"] + 0.3 * r["x1"] + 0.8) if r["x0"] > t
                         else (-0.6 * r["x0"] + 0.8 * r["x1"] - 0.4),
                         task_seed, tolerance=0.10,
                         hidden_description="related threshold shifted location")
            task["stream_role"] = "related_threshold"
            task["related_group"] = "threshold"
            task["is_threshold"] = True
            task["threshold_family"] = "stream_threshold"
        elif mode == 6:
            # context-dependent relationship: same inputs different context branch.
            cval = int((i // 10 + 1) % 2)
            task = _task(f"stream_{i}_context", "F_context", "categorical",
                         ["x0", "x1"],
                         lambda r, cval=cval: ((int(r["x0"]) + cval) % 4)
                         if int(r["x1"]) >= 2 else ((3 - int(r["x0"])) % 4),
                         task_seed, hidden_description="context-dependent conditional")
            task["stream_role"] = "context_dependent"
            task["context"] = {"branch": cval, "mode": "conditional_switch"}
        elif mode == 7:
            # reusable substructure composition neg(add1(x)) from stored add1/negation.
            task = _task(f"stream_{i}_composition", "F_composition", "categorical",
                         ["x0"], lambda r: (2 - int(r["x0"])) % 4,
                         task_seed, hidden_description="composition of stored substructures")
            task["stream_role"] = "reusable_composition"
            task["composition_of"] = ["offset_cat", "negation"]
        elif mode == 8:
            # contradictory relationship: same schema, different mapping from stored rules.
            task = _task(f"stream_{i}_conflicting", "F_conflicting", "categorical",
                         ["x0"], lambda r: (2 * int(r["x0"]) + 1) % 4, task_seed,
                         hidden_description="conflicting relationship")
            task["stream_role"] = "conflicting"
            task["related_group"] = "conflicting"
        else:
            # novel / unrelated relationship family in the categorical linear template.
            coeff = [2, 3, 1, 2][(i // 10) % 4]
            coeff2 = [3, 1, 2, 1][(i // 10) % 4]
            shift_val = (i // 10) % 4
            task = _task(f"stream_{i}_novel", "F_novel", "categorical",
                         ["x0", "x1"],
                         lambda r, coeff=coeff, coeff2=coeff2, shift_val=shift_val:
                         (coeff * int(r["x0"]) + coeff2 * int(r["x1"]) + shift_val) % 4,
                         task_seed, hidden_description="novel unrelated relationship")
            task["stream_role"] = "novel_unrelated"
            task["related_group"] = "novel"
        # Shared retention evaluation subset.
        ret_rng = np.random.default_rng([task_seed, 6799])
        sample_rows = [task["train_rows"][int(ret_rng.integers(0, len(task["train_rows"])))]
                       for _ in range(12)]
        task["retention_inputs"] = [{n: r[n] for n in task["input_names"]}
                                    for r in sample_rows]
        if task["kind"] == "categorical":
            task["retention_truth"] = [int(r["y"]) for r in sample_rows]
        else:
            task["retention_truth"] = [float(r["y"]) for r in sample_rows]
        task["split"] = split
        tasks.append(task)
    return tasks


def external_tasks(split: str = "development") -> list[dict[str, Any]]:
    """M5.2 MiniWorld tasks plus structurally changed confirmation dynamics."""
    base = copy.deepcopy(family_g_tasks())
    if split == "confirmation":
        # Structural holdout dynamics: shifted goals/obstacles/friction while preserving type.
        variants = {
            "G_move": dict(start=(1, 0), goal=(4, 0), fuel=12, friction=0.25),
            "G_accel": dict(start=(0, 0), goal=(5, 1), fuel=14, friction=0.2),
            "G_friction": dict(start=(0, 0), goal=(3, 0), fuel=18, friction=0.55),
            "G_collision": dict(start=(0, 0), goal=(6, 0), obstacle=2.5, fuel=18, friction=0.25),
            "G_resource": dict(start=(0, 0), goal=(4, 0), fuel=2, friction=0.2),
            "G_unreachable": dict(start=(0, 0), goal=(9.5, 0), obstacle=2.5, fuel=4, friction=0.2),
            "G_changing": dict(start=(0, 0), goal=(3, 0), fuel=18, friction=0.2,
                               friction_change_at=2, friction_after=0.55),
        }
        for task in base:
            task.update(variants.get(task["task_id"], {}))
            task["task_id"] = task["task_id"] + "_holdout"
    for task in base:
        task["split"] = split
    return base


if __name__ == "__main__":
    import json
    suite = acquisition_suite(42, "development")
    print(json.dumps({"identifiable": len(suite["identifiable"]),
                      "threshold": len(suite["threshold"]),
                      "controls": len(suite["controls"]),
                      "threshold_ids": [t["task_id"] for t in suite["threshold"]]}, indent=2))
    print("public keys", sorted(public_view(suite["identifiable"][0]).keys()))
    print("stream", len(sequential_stream(42, 10)))
