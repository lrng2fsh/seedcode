"""Stage E: intermediate-domain compatibility experiments (E0, E1, E2)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import (
    MIN_PRIMITIVE_DENOMINATOR, PRIMITIVE_OPS, op_spec, primitive_target,
)
from seedcode.meshconcept.datasets.expressions import (
    COMPOSITION_TRAIN_TEMPLATES, Variable, Call, evaluate_expression,
)
from seedcode.meshconcept.m21.common import (
    DEV_DATASET_SEED, DEV_SUITE_SEED, ResourceTracker, build_evaluation_bundle, mean_std,
)
from seedcode.meshconcept.m21.composition import (
    COMPOSITION_SUITES, evaluate_condition_composition,
)
from seedcode.meshconcept.m21.representations import (
    PrimitiveRepresentation, fit_representation,
)
from seedcode.meshconcept.m21.training import (
    M21TrainingSpec, evaluate_arrays, train_on_arrays,
)
from seedcode.meshconcept.evaluator import compute_metrics
from seedcode.meshconcept.model import build_micro_model

DEV_DOMAIN_STEPS = 1000
CONFIRM_DOMAIN_STEPS = 1000
LEAF_CATEGORIES = ("in_domain_leaf", "wide_heldout_leaf", "far_extrapolation_leaf",
                   "fractional_leaf")
INTERMEDIATE_CATEGORIES = ("in_domain_intermediate", "out_of_domain_intermediate",
                           "fractional_intermediate")


def _key_pair(a: float, b: float, arity: int) -> Any:
    if arity == 1:
        return round(float(a), 6)
    return (round(float(a), 6), round(float(b), 6))


def _pairs_pool(op_name: str, low: int, high: int, *, require_used_outside: tuple[int, int] | None,
                rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.arange(low, high + 1, dtype=np.int64)
    aa, bb = np.meshgrid(values, values, indexing="ij")
    a = aa.reshape(-1)
    b = bb.reshape(-1)
    if op_name == "div":
        valid = np.abs(b) >= MIN_PRIMITIVE_DENOMINATOR
        a, b = a[valid], b[valid]
    spec = op_spec(op_name)
    if require_used_outside is not None:
        t_low, t_high = require_used_outside
        outside = np.zeros(len(a), dtype=bool)
        if "a" in spec.used_operands:
            outside |= (a < t_low) | (a > t_high)
        if "b" in spec.used_operands:
            outside |= (b < t_low) | (b > t_high)
        a, b = a[outside], b[outside]
    if len(a) == 0:
        raise RuntimeError(f"empty pool for {op_name}")
    if count <= len(a):
        chosen = rng.choice(len(a), size=count, replace=False)
        a, b = a[chosen], b[chosen]
    else:
        chosen = rng.choice(len(a), size=count, replace=True)
        a, b = a[chosen], b[chosen]
    return a.astype(np.int64), b.astype(np.int64)


def _arrays_dict(op_name: str, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    target = primitive_target(op_name, np.asarray(a, dtype=np.float64),
                              np.asarray(b, dtype=np.float64))
    if op_spec(op_name).arity == 1:
        b = np.zeros_like(a)
    return {"a": np.asarray(a, dtype=np.float64), "b": np.asarray(b, dtype=np.float64),
            "target": np.asarray(target, dtype=np.float64)}


def _make_wide_heldout(op_name: str, dataset_seed: int) -> dict[str, np.ndarray]:
    op_index = PRIMITIVE_OPS.index(op_name)
    rng = np.random.default_rng([int(dataset_seed), op_index, 9001])
    arity = op_spec(op_name).arity
    if arity == 2:
        a, b = _pairs_pool(op_name, -20, 20, require_used_outside=(-10, 10),
                           rng=rng, count=500)
    else:
        outside = np.array([v for v in range(-20, 21) if abs(v) > 10], dtype=np.int64)
        chosen_a = rng.choice(outside, size=8, replace=False)
        bvals = np.arange(-20, 21, dtype=np.int64)
        a = np.repeat(chosen_a, len(bvals))
        b = np.tile(bvals, len(chosen_a))
    return _arrays_dict(op_name, a, b)


def _make_far_extrapolation(op_name: str, dataset_seed: int) -> dict[str, np.ndarray]:
    op_index = PRIMITIVE_OPS.index(op_name)
    rng = np.random.default_rng([int(dataset_seed), op_index, 9003])
    arity = op_spec(op_name).arity
    if arity == 2:
        a, b = _pairs_pool(op_name, -30, 30, require_used_outside=(-20, 20),
                           rng=rng, count=500)
    else:
        far_values = np.array([v for v in range(-30, 31) if abs(v) > 20], dtype=np.int64)
        chosen_a = rng.choice(far_values, size=8, replace=False)
        bvals = np.arange(-30, 31, dtype=np.int64)
        a = np.repeat(chosen_a, len(bvals))
        b = np.tile(bvals, len(chosen_a))
    return _arrays_dict(op_name, a, b)


def _make_fractional_eval(op_name: str, dataset_seed: int, count: int = 500
                          ) -> dict[str, np.ndarray]:
    op_index = PRIMITIVE_OPS.index(op_name)
    rng = np.random.default_rng([int(dataset_seed), op_index, 9005])
    arity = op_spec(op_name).arity
    accepted_a: list[np.ndarray] = []
    accepted_b: list[np.ndarray] = []
    collected = 0
    attempts = 0
    while collected < count:
        attempts += 1
        if attempts > 5000:
            raise RuntimeError(f"could not sample fractional eval for {op_name}")
        batch = 256
        qa = rng.integers(2, 7, size=batch)
        pa = rng.integers(-10, 11, size=batch) * 2 + 1  # odd numerator -> non-integer
        a = pa.astype(np.float64) / qa
        a = np.clip(a, -10.0, 10.0)
        if arity == 2:
            qb = rng.integers(2, 7, size=batch)
            pb = rng.integers(-10, 11, size=batch) * 2 + 1
            b = np.clip(pb.astype(np.float64) / qb, -10.0, 10.0)
            # ensure both fractional
            frac_a = np.abs(a - np.round(a)) > 1e-6
            frac_b = np.abs(b - np.round(b)) > 1e-6
            valid = frac_a & frac_b
            if op_name == "div":
                valid &= np.abs(b) >= 0.5
        else:
            b = np.zeros(batch, dtype=np.float64)
            valid = np.abs(a - np.round(a)) > 1e-6
        if bool(valid.any()):
            take = min(int(valid.sum()), count - collected)
            accepted_a.append(a[valid][:take])
            accepted_b.append(b[valid][:take])
            collected += take
    return _arrays_dict(op_name, np.concatenate(accepted_a), np.concatenate(accepted_b))


def _collect_expression_node_examples(
    suites: Mapping[str, Any], *, max_per_pool: int = 500,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Collect exact single-op operand/target pools from held-out evaluation expressions."""
    raw: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {
        op: {category: [] for category in INTERMEDIATE_CATEGORIES} for op in PRIMITIVE_OPS}

    def add(op_name: str, a: np.ndarray, b: np.ndarray, valid: np.ndarray, target: np.ndarray):
        spec = op_spec(op_name)
        if not bool(valid.any()):
            return
        a_v = np.asarray(a, dtype=np.float64)[valid]
        b_v = (np.asarray(b, dtype=np.float64)[valid] if spec.arity == 2
               else np.zeros(len(a_v), dtype=np.float64))
        t_v = np.asarray(target, dtype=np.float64)[valid]
        fractional = (np.abs(a_v - np.round(a_v)) > 1e-9)
        if spec.arity == 2:
            fractional = fractional | (np.abs(b_v - np.round(b_v)) > 1e-9)
        out_of_domain = (np.abs(a_v) > 10.0 + 1e-9)
        if spec.arity == 2:
            out_of_domain = out_of_domain | (np.abs(b_v) > 10.0 + 1e-9)
        category = np.where(fractional, "fractional_intermediate",
                            np.where(out_of_domain, "out_of_domain_intermediate",
                                     "in_domain_intermediate"))
        for label in INTERMEDIATE_CATEGORIES:
            mask = category == label
            if bool(mask.any()):
                raw[op_name][label].append((a_v[mask], b_v[mask], t_v[mask]))

    def walk(node, env):
        if isinstance(node, Variable):
            values = env[node.name]
            return values, np.isfinite(values)
        evaluated = [walk(arg, env) for arg in node.args]
        if len(evaluated) == 1:
            (values, valid) = evaluated[0]
            out = np.asarray(op_spec(node.op).fn(values, np.zeros_like(values)), dtype=np.float64)
            valid_out = valid & np.isfinite(out)
            add(node.op, values, np.zeros_like(values), valid_out, out)
            return out, valid_out
        (left, left_valid), (right, right_valid) = evaluated
        valid = left_valid & right_valid
        if node.op == "div":
            safe = np.abs(right) >= 0.5
            out = np.full(np.broadcast(left, right).shape, np.nan, dtype=np.float64)
            np.divide(left, right, out=out, where=safe & np.isfinite(right))
            valid_out = valid & safe & np.isfinite(out)
        else:
            out = np.asarray(op_spec(node.op).fn(left, right), dtype=np.float64)
            valid_out = valid & np.isfinite(out)
        add(node.op, left, right, valid_out, out)
        return out, valid_out

    for suite in suites.values():
        for case in suite.cases:
            env = {name: case.values[name].astype(np.float64) for name in case.input_names}
            walk(case.expression, env)
    pools: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for op_name in PRIMITIVE_OPS:
        pools[op_name] = {}
        for category in INTERMEDIATE_CATEGORIES:
            entries = raw[op_name][category]
            if not entries:
                pools[op_name][category] = {"a": np.zeros(0), "b": np.zeros(0),
                                            "target": np.zeros(0)}
                continue
            a = np.concatenate([item[0] for item in entries])
            b = np.concatenate([item[1] for item in entries])
            t = np.concatenate([item[2] for item in entries])
            if len(a) > max_per_pool:
                stable = int(hashlib.sha256(
                    f"{op_name}:{category}".encode("utf-8")).hexdigest()[:8], 16)
                rng = np.random.default_rng(stable)
                chosen = rng.choice(len(a), size=max_per_pool, replace=False)
                a, b, t = a[chosen], b[chosen], t[chosen]
            pools[op_name][category] = {"a": a, "b": b, "target": t}
    return pools


def _exclusion_sets(assets: Mapping[str, Any], op_name: str) -> tuple[set[Any], set[float]]:
    arity = op_spec(op_name).arity
    pairs: set[Any] = set()
    values: set[float] = set()
    leaf_sets = assets["leaf_eval"][op_name]
    for category in LEAF_CATEGORIES:
        arrays = leaf_sets[category]
        for a, b in zip(arrays["a"], arrays["b"]):
            if arity == 1:
                values.add(round(float(a), 6))
            else:
                pairs.add(_key_pair(a, b, 2))
    # Note: intermediate-evaluation pools are derived from held-out expressions.  They are
    # used only for diagnostic evaluation; training pools are not filtered against them
    # because incidental equality of a scalar intermediate value is not exposure to a
    # held-out expression or leaf test operand.
    return pairs, values


def _filter_rows(op_name: str, arrays: Mapping[str, np.ndarray],
                 pairs: set[Any], values: set[float]) -> np.ndarray:
    arity = op_spec(op_name).arity
    mask = np.ones(len(arrays["a"]), dtype=bool)
    for index, (a, b) in enumerate(zip(arrays["a"], arrays["b"])):
        if arity == 1:
            mask[index] = round(float(a), 6) not in values
        else:
            mask[index] = _key_pair(a, b, 2) not in pairs
    return mask


def _collect_supplementary(
    op_name: str, train_a: np.ndarray, train_b: np.ndarray,
    *, seed: int, assignments_per_template: int, exclude_pairs: set[Any],
    exclude_values: set[float], min_abs_denominator: float,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([int(seed), PRIMITIVE_OPS.index(op_name), 9111])
    a_spec = op_spec(op_name)
    collected_a: list[np.ndarray] = []
    collected_b: list[np.ndarray] = []
    collected_t: list[np.ndarray] = []
    for _name, expr in COMPOSITION_TRAIN_TEMPLATES:
        n = assignments_per_template
        env = {
            "a": rng.choice(train_a, size=n).astype(np.float64),
            "b": rng.choice(train_b, size=n).astype(np.float64),
            "c": rng.choice(train_a, size=n).astype(np.float64),
            "d": rng.choice(train_b, size=n).astype(np.float64),
        }
        node_entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        def walk(node):
            if isinstance(node, Variable):
                values = env[node.name]
                return values, np.isfinite(values)
            evaluated = [walk(arg) for arg in node.args]
            if len(evaluated) == 1:
                values, valid = evaluated[0]
                out = np.asarray(op_spec(node.op).fn(values, np.zeros_like(values)),
                                 dtype=np.float64)
                valid_out = valid & np.isfinite(out)
                if node.op == op_name:
                    node_entries.append((values, np.zeros_like(values), out))
                return out, valid_out
            (left, left_valid), (right, right_valid) = evaluated
            valid = left_valid & right_valid
            if node.op == "div":
                safe = np.abs(right) >= min_abs_denominator
                out = np.full(np.broadcast(left, right).shape, np.nan, dtype=np.float64)
                np.divide(left, right, out=out, where=safe & np.isfinite(right))
                valid_out = valid & safe & np.isfinite(out)
            else:
                out = np.asarray(op_spec(node.op).fn(left, right), dtype=np.float64)
                valid_out = valid & np.isfinite(out)
            if node.op == op_name:
                node_entries.append((left, right, out))
            return out, valid_out

        # Determine valid rows at the root; node entries already contain all rows,
        # validity of upstream nodes is enforced by finite-value filtering below.
        walk(expr)
        for left, right, out in node_entries:
            if a_spec.arity == 1:
                mask = np.isfinite(left) & np.isfinite(out)
                candidate_a = left
                candidate_b = np.zeros_like(left)
            else:
                mask = np.isfinite(left) & np.isfinite(right) & np.isfinite(out)
                if op_name == "div":
                    mask &= np.abs(right) >= min_abs_denominator
                candidate_a, candidate_b = left, right
            if not bool(mask.any()):
                continue
            rows_a = candidate_a[mask]
            rows_b = candidate_b[mask]
            rows_t = out[mask]
            if a_spec.arity == 1:
                keep = np.array([round(float(v), 6) not in exclude_values for v in rows_a],
                                dtype=bool)
            else:
                keep = np.array([_key_pair(x, y, 2) not in exclude_pairs
                                 for x, y in zip(rows_a, rows_b)], dtype=bool)
            if bool(keep.any()):
                collected_a.append(rows_a[keep])
                collected_b.append(rows_b[keep])
                collected_t.append(rows_t[keep])
    if not collected_a:
        return {"a": np.zeros(0, dtype=np.float64), "b": np.zeros(0, dtype=np.float64),
                "target": np.zeros(0, dtype=np.float64)}
    a = np.concatenate(collected_a)
    b = np.concatenate(collected_b)
    t = np.concatenate(collected_t)
    # Deterministic shuffle then cap.
    order = rng.permutation(len(a))
    cap = 1500
    order = order[:cap]
    return {"a": a[order], "b": b[order], "target": t[order]}


def _concat_arrays(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([np.asarray(part[key], dtype=np.float64) for part in parts])
            for key in ("a", "b", "target")}


def build_domain_assets(dataset_seed: int, suite_seed: int,
                        representation_name: str) -> dict[str, Any]:
    bundle = build_evaluation_bundle(dataset_seed, suite_seed)
    leaf_eval: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    intermediate_eval = _collect_expression_node_examples(bundle.suites)
    for op_name in PRIMITIVE_OPS:
        dataset = bundle.datasets[op_name]
        leaf_eval[op_name] = {
            "in_domain_leaf": _arrays_dict(op_name, dataset.test.a, dataset.test.b),
            "wide_heldout_leaf": _make_wide_heldout(op_name, dataset_seed),
            "far_extrapolation_leaf": _make_far_extrapolation(op_name, dataset_seed),
            "fractional_leaf": _make_fractional_eval(op_name, dataset_seed),
        }
    assets: dict[str, Any] = {
        "dataset_seed": dataset_seed, "suite_seed": suite_seed,
        "dataset_fingerprint": bundle.fingerprint(),
        "bundle": bundle, "leaf_eval": leaf_eval, "intermediate_eval": intermediate_eval,
    }
    # Build the E1/E2 training pools once per dataset pair.
    pools: dict[str, dict[str, Any]] = {}
    for op_name in PRIMITIVE_OPS:
        dataset = bundle.datasets[op_name]
        arity = op_spec(op_name).arity
        exclusion_pairs, exclusion_values = _exclusion_sets(assets, op_name)
        train = dataset.train
        base_train = {"a": np.asarray(train.a, dtype=np.float64),
                      "b": np.asarray(train.b, dtype=np.float64),
                      "target": np.asarray(train.target, dtype=np.float64)}
        val = dataset.val
        base_val = {"a": np.asarray(val.a, dtype=np.float64),
                    "b": np.asarray(val.b, dtype=np.float64),
                    "target": np.asarray(val.target, dtype=np.float64)}
        op_index = PRIMITIVE_OPS.index(op_name)
        # E1: expanded integer domain [-20, 20], excluding all leaf evaluation pairs/values.
        rng = np.random.default_rng([int(dataset_seed), op_index, 9010])
        values = np.arange(-20, 21, dtype=np.int64)
        aa, bb = np.meshgrid(values, values, indexing="ij")
        flat_a, flat_b = aa.reshape(-1), bb.reshape(-1)
        if op_name == "div":
            valid = np.abs(flat_b) >= MIN_PRIMITIVE_DENOMINATOR
            flat_a, flat_b = flat_a[valid], flat_b[valid]
        keep = np.ones(len(flat_a), dtype=bool)
        for index, (x, y) in enumerate(zip(flat_a, flat_b)):
            if arity == 1:
                keep[index] = round(float(x), 6) not in exclusion_values
            else:
                keep[index] = _key_pair(x, y, 2) not in exclusion_pairs
        flat_a, flat_b = flat_a[keep], flat_b[keep]
        order = rng.permutation(len(flat_a))
        flat_a, flat_b = flat_a[order], flat_b[order]
        n_train = int(len(flat_a) * 0.70)
        n_val = int(len(flat_a) * 0.15)
        e1_train = _arrays_dict(op_name, flat_a[:n_train], flat_b[:n_train])
        e1_val = _arrays_dict(op_name, flat_a[n_train:n_train + n_val],
                              flat_b[n_train:n_train + n_val])
        # E2: base E0 train/val + training-only composition intermediates.
        rep_pseudo = fit_representation(representation_name, op_name, dataset)
        supp_train = _collect_supplementary(
            op_name, base_train["a"], base_train["b"],
            seed=dataset_seed + op_index * 17 + 1,
            assignments_per_template=1200, exclude_pairs=exclusion_pairs,
            exclude_values=exclusion_values, min_abs_denominator=0.5)
        supp_val = _collect_supplementary(
            op_name, base_val["a"], base_val["b"],
            seed=dataset_seed + op_index * 17 + 2,
            assignments_per_template=400, exclude_pairs=exclusion_pairs,
            exclude_values=exclusion_values, min_abs_denominator=0.5)
        # Filter classification-vocabulary-invalid targets for E2 supplementary rows.
        def filter_valid(part: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
            if len(part["a"]) == 0:
                return {k: np.asarray(v, dtype=np.float64) for k, v in part.items()}
            validity = rep_pseudo.encode_targets(part["target"])["valid"]
            return {k: np.asarray(v, dtype=np.float64)[validity] for k, v in part.items()}

        supp_train = filter_valid(supp_train)
        supp_val = filter_valid(supp_val)
        e2_train = _concat_arrays([base_train, supp_train])
        e2_val = _concat_arrays([base_val, supp_val])
        pools[op_name] = {
            "E0": {"train": base_train, "val": base_val,
                   "supplementary_train_count": 0, "supplementary_val_count": 0},
            "E1": {"train": e1_train, "val": e1_val,
                   "supplementary_train_count": 0, "supplementary_val_count": 0},
            "E2": {"train": e2_train, "val": e2_val,
                   "supplementary_train_count": int(len(supp_train["a"])),
                   "supplementary_val_count": int(len(supp_val["a"]))},
        }
    assets["pools"] = pools
    assets["leakage_checks"] = _leakage_checks(assets, representation_name)
    return assets


def _leakage_checks(assets: Mapping[str, Any], representation_name: str) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for condition in ("E0", "E1", "E2"):
        overlaps = {}
        for op_name in PRIMITIVE_OPS:
            arity = op_spec(op_name).arity
            train = assets["pools"][op_name][condition]["train"]
            leaf_sets = assets["leaf_eval"][op_name]
            if arity == 1:
                train_values = {round(float(v), 6) for v in train["a"]}
                counts = {}
                for category in LEAF_CATEGORIES:
                    counts[category] = len(
                        train_values & {round(float(v), 6)
                                        for v in leaf_sets[category]["a"]})
            else:
                train_pairs = {_key_pair(x, y, 2) for x, y in zip(train["a"], train["b"])}
                counts = {}
                for category in LEAF_CATEGORIES:
                    counts[category] = len(
                        train_pairs & {_key_pair(x, y, 2)
                                       for x, y in zip(leaf_sets[category]["a"],
                                                       leaf_sets[category]["b"])})
            overlaps[op_name] = counts
        checks[condition] = {
            "leaf_eval_overlaps": overlaps,
            "total_overlaps": int(sum(sum(counts.values()) for counts in overlaps.values())),
        }
    return checks


def _config_for_op(protocol_like: Mapping[str, Any] | None, op_name: str,
                   representation: PrimitiveRepresentation) -> tuple[int, int, str, str]:
    if protocol_like and protocol_like.get("selected_capacity_configs"):
        entry = protocol_like["selected_capacity_configs"].get(op_name)
        if entry:
            config = entry["config"]
            return (int(config["hidden_dim"]), int(config["num_hidden_layers"]),
                    config["activation"], config.get("loss", "mse"))
    return 16, 2, "relu", "mse"


def _train_condition_models(
    assets: Mapping[str, Any], condition: str, representation_name: str,
    protocol_like: Mapping[str, Any] | None, *, seed: int, device: torch.device,
    tracker: ResourceTracker, steps: int,
) -> dict[str, Any]:
    models: dict[str, Any] = {}
    representations: dict[str, PrimitiveRepresentation] = {}
    results: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        pool = assets["pools"][op_name][condition]
        dataset = assets["bundle"].datasets[op_name]
        pseudo = SimpleNamespace(train=SimpleNamespace(
            a=pool["train"]["a"], b=pool["train"]["b"], target=pool["train"]["target"]))
        representation = fit_representation(representation_name, op_name, pseudo)
        hidden, layers, activation, loss_name = _config_for_op(
            protocol_like, op_name, representation)
        config = MicroArchitectureConfig(
            input_dim=representation.input_dim, output_dim=representation.output_dim,
            hidden_dim=hidden, num_hidden_layers=layers, activation=activation)
        effective_loss = loss_name if representation.loss_kind == "mse" else "mse"
        spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256,
                               loss=effective_loss if effective_loss in (
                                   "mse", "mae", "huber") else "mse")
        model, result = train_on_arrays(
            op_name, representation, pool["train"], pool["val"], config, spec,
            seed=int(seed) * 1000 + PRIMITIVE_OPS.index(op_name),
            device=device, tracker=tracker)
        models[op_name] = model
        representations[op_name] = representation
        # Leaf evaluations.
        leaf_metrics = {}
        for category in LEAF_CATEGORIES:
            arrays = assets["leaf_eval"][op_name][category]
            leaf_metrics[category] = evaluate_arrays(
                model, representation, op_name, arrays["a"], arrays["b"], arrays["target"],
                device=device, measure_cost=(category == "in_domain_leaf"))
        intermediate_metrics = {}
        for category in INTERMEDIATE_CATEGORIES:
            arrays = assets["intermediate_eval"][op_name][category]
            if len(arrays["a"]) == 0:
                intermediate_metrics[category] = {"count": 0, "available": False}
                continue
            metrics = evaluate_arrays(
                model, representation, op_name, arrays["a"], arrays["b"], arrays["target"],
                device=device)
            metrics["available"] = True
            intermediate_metrics[category] = metrics
        results[op_name] = {
            "param_count": int(result["param_count"]),
            "model_config": result["model_config"],
            "train_examples": int(len(pool["train"]["a"])),
            "val_examples": int(len(pool["val"]["a"])),
            "supplementary_train_count": pool["supplementary_train_count"],
            "supplementary_val_count": pool["supplementary_val_count"],
            "train_seconds": result["train_seconds"],
            "steps": result["steps"],
            "examples_seen": result["examples_seen"],
            "estimated_training_flops": result["estimated_training_flops"],
            "final_train_loss": result["final_train_loss"],
            "final_val_loss": result["final_val_loss"],
            "state_sha256": result["state_sha256"],
            "leaf": leaf_metrics,
            "intermediate": intermediate_metrics,
        }
    composition = evaluate_condition_composition(
        assets["bundle"].suites, models, representations, device=device)
    return {"primitives": results, "composition": composition}


def _aggregate_condition_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-op leaf/intermediate and composition metrics across seed/dataset runs."""
    per_op: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        op_runs = [run["primitives"][op_name] for run in runs]
        leaf: dict[str, Any] = {}
        for category in LEAF_CATEGORIES:
            leaf[category] = {
                "exact_match": {"mean": mean_std(
                    [r["leaf"][category]["exact_match_accuracy"] for r in op_runs])[0],
                    "std": mean_std([r["leaf"][category]["exact_match_accuracy"] for r in op_runs])[1]},
                "mae": {"mean": mean_std([r["leaf"][category]["mae"] for r in op_runs])[0],
                        "std": mean_std([r["leaf"][category]["mae"] for r in op_runs])[1]},
                "rmse": {"mean": mean_std([r["leaf"][category]["rmse"] for r in op_runs])[0],
                         "std": mean_std([r["leaf"][category]["rmse"] for r in op_runs])[1]},
                "count": int(op_runs[0]["leaf"][category]["count"]),
            }
        intermediate: dict[str, Any] = {}
        for category in INTERMEDIATE_CATEGORIES:
            available = [r["intermediate"][category] for r in op_runs
                         if r["intermediate"][category].get("available")]
            if not available:
                intermediate[category] = {"available": False}
                continue
            intermediate[category] = {
                "available": True,
                "exact_match": {"mean": mean_std(
                    [m["exact_match_accuracy"] for m in available])[0],
                    "std": mean_std([m["exact_match_accuracy"] for m in available])[1]},
                "mae": {"mean": mean_std([m["mae"] for m in available])[0],
                        "std": mean_std([m["mae"] for m in available])[1]},
                "count": int(available[0]["count"]),
            }
        per_op[op_name] = {
            "param_count": int(op_runs[0]["param_count"]),
            "leaf": leaf,
            "intermediate": intermediate,
            "runs": len(op_runs),
        }
    suite_names = sorted({name for run in runs for name in run["composition"]["suites"]})
    composition: dict[str, Any] = {}
    for name in suite_names:
        values = [run["composition"]["suites"][name]["metrics"]["exact_match_accuracy"]
                  for run in runs]
        maes = [run["composition"]["suites"][name]["metrics"]["mae"] for run in runs]
        composition[name] = {
            "exact_match": {"mean": mean_std(values)[0], "std": mean_std(values)[1]},
            "mae": {"mean": mean_std(maes)[0], "std": mean_std(maes)[1]},
            "runs": len(values),
        }
    heldout = [run["composition"]["summary"]["heldout_composition_exact_match"] for run in runs]
    return {
        "per_op": per_op,
        "composition": composition,
        "summary": {
            "heldout_composition_exact_match": {"mean": mean_std(heldout)[0],
                                                "std": mean_std(heldout)[1]},
            "comp_observed_combos": composition.get("comp_observed_combos"),
            "comp_unseen_combos": composition.get("comp_unseen_combos"),
            "comp_unseen_structures": composition.get("comp_unseen_structures"),
            "comp_extrapolation": composition.get("comp_extrapolation"),
            "depth_2": composition.get("depth_2"),
            "depth_3": composition.get("depth_3"),
            "depth_4": composition.get("depth_4"),
            "mean_far_extrapolation_exact_match": mean_std(
                [run["primitives"][op]["leaf"]["far_extrapolation_leaf"]["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS])[0],
            "mean_wide_heldout_exact_match": mean_std(
                [run["primitives"][op]["leaf"]["wide_heldout_leaf"]["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS])[0],
            "mean_fractional_leaf_exact_match": mean_std(
                [run["primitives"][op]["leaf"]["fractional_leaf"]["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS])[0],
            "mean_fractional_leaf_mae": mean_std(
                [run["primitives"][op]["leaf"]["fractional_leaf"]["mae"]
                 for run in runs for op in PRIMITIVE_OPS])[0],
            "mean_out_of_domain_intermediate_exact_match": mean_std(
                [run["primitives"][op]["intermediate"]["out_of_domain_intermediate"]
                 ["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS
                 if run["primitives"][op]["intermediate"]["out_of_domain_intermediate"]
                 .get("available")])[0],
            "mean_in_domain_intermediate_exact_match": mean_std(
                [run["primitives"][op]["intermediate"]["in_domain_intermediate"]
                 ["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS
                 if run["primitives"][op]["intermediate"]["in_domain_intermediate"]
                 .get("available")])[0],
            "mean_fractional_intermediate_exact_match": mean_std(
                [run["primitives"][op]["intermediate"]["fractional_intermediate"]
                 ["exact_match_accuracy"]
                 for run in runs for op in PRIMITIVE_OPS
                 if run["primitives"][op]["intermediate"]["fractional_intermediate"]
                 .get("available")])[0],
        },
    }


def _domain_summary_value(summary: Mapping[str, Any], key: str) -> float | None:
    if key not in summary:
        return None
    value = summary[key]
    if isinstance(value, Mapping):
        if "mean" in value:
            return value.get("mean")
        nested = value.get("exact_match")
        if isinstance(nested, Mapping):
            return nested.get("mean")
        return None
    return float(value) if isinstance(value, (int, float)) else None


def compute_domain_comparisons(conditions_results: Mapping[str, Any],
                               conditions: Sequence[str] = ("E0", "E1", "E2")
                               ) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    if "E0" not in conditions_results:
        return comparisons
    baseline = conditions_results["E0"]["aggregate"]["summary"]
    for condition in conditions:
        if condition == "E0" or condition not in conditions_results:
            continue
        candidate = conditions_results[condition]["aggregate"]["summary"]
        comparison: dict[str, Any] = {}
        for key in ("heldout_composition_exact_match", "comp_observed_combos",
                    "comp_unseen_combos", "comp_unseen_structures",
                    "comp_extrapolation", "depth_2", "depth_3", "depth_4",
                    "mean_far_extrapolation_exact_match",
                    "mean_wide_heldout_exact_match",
                    "mean_fractional_leaf_exact_match",
                    "mean_out_of_domain_intermediate_exact_match",
                    "mean_in_domain_intermediate_exact_match",
                    "mean_fractional_intermediate_exact_match"):
            base_value = _domain_summary_value(baseline, key)
            cand_value = _domain_summary_value(candidate, key)
            comparison[key] = {
                "baseline_E0_mean": base_value, "condition_mean": cand_value,
                "improvement": (None if base_value is None or cand_value is None
                                else float(cand_value - base_value)),
            }
        comparisons[f"{condition}_vs_E0"] = comparison
    return comparisons


def refresh_domain_comparisons(result: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute derived comparisons from stored condition results (bug-fix helper)."""
    updated = dict(result)
    conditions = list(updated.get("conditions", ["E0", "E1", "E2"]))
    updated["comparisons"] = compute_domain_comparisons(
        updated.get("conditions_results", {}), conditions)
    return updated


def run_domain_experiment(
    output_dir: str | Path, *, device: str | torch.device, tracker: ResourceTracker,
    representation_name: str, protocol_like: Mapping[str, Any] | None,
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    steps: int = CONFIRM_DOMAIN_STEPS, conditions: Sequence[str] = ("E0", "E1", "E2"),
) -> dict[str, Any]:
    target_device = torch.device(device)
    all_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        condition: {} for condition in conditions}
    pool_summaries: list[dict[str, Any]] = []
    leakage_summary: dict[str, Any] = {}
    for dataset_seed, suite_seed in dataset_pairs:
        assets = build_domain_assets(dataset_seed, suite_seed, representation_name)
        pool_summaries.append({
            "dataset_seed": dataset_seed, "suite_seed": suite_seed,
            "dataset_fingerprint": assets["dataset_fingerprint"],
            "pools": {
                condition: {
                    op: {
                        "train_examples": int(len(assets["pools"][op][condition]["train"]["a"])),
                        "val_examples": int(len(assets["pools"][op][condition]["val"]["a"])),
                        "supplementary_train_count": assets["pools"][op][condition][
                            "supplementary_train_count"],
                    } for op in PRIMITIVE_OPS
                } for condition in conditions
            },
            "leakage_checks": assets["leakage_checks"],
        })
        leakage_summary[str(dataset_seed)] = assets["leakage_checks"]
        for seed in seeds:
            for condition in conditions:
                result = _train_condition_models(
                    assets, condition, representation_name, protocol_like,
                    seed=seed, device=target_device, tracker=tracker, steps=steps)
                result.update({"dataset_seed": dataset_seed, "suite_seed": suite_seed,
                               "model_seed": int(seed), "condition": condition})
                all_runs[condition].setdefault(str(dataset_seed), []).append(result)
    aggregated: dict[str, Any] = {}
    for condition in conditions:
        runs = [run for dataset_runs in all_runs[condition].values() for run in dataset_runs]
        aggregated[condition] = {
            "aggregate": _aggregate_condition_runs(runs),
            "runs": runs,
        }
    comparisons = compute_domain_comparisons(aggregated, conditions)
    return {
        "stage": "E_domain",
        "representation": representation_name,
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "steps": steps,
        "conditions": list(conditions),
        "pool_summaries": pool_summaries,
        "leakage_checks": leakage_summary,
        "conditions_results": aggregated,
        "comparisons": comparisons,
    }
