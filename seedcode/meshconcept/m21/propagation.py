"""Stage F: error propagation diagnostics (F0-F5) and depth curves."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, op_spec, primitive_target,
)
from seedcode.meshconcept.datasets.expressions import (
    Call, Variable, ExpressionCase, ExpressionSuite, evaluate_expression,
    expression_depth, expression_node_count, expression_ops, expression_to_string,
    expression_variables, sample_expression_assignment,
)
from seedcode.meshconcept.evaluator import compute_metrics
from seedcode.meshconcept.m21.common import (
    ResourceTracker, build_evaluation_bundle, mean_std,
)
from seedcode.meshconcept.m21.confirmed import train_confirmed_models

PROPAGATION_DEPTHS = (1, 2, 3, 4, 5, 8, 10)
PROPAGATION_ROWS_PER_TEMPLATE = 25
NOISE_LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5)


def _chain_expression(ops: Sequence[str]) -> Any:
    variables = ("a", "b", "c", "d")
    expr: Any = Variable(variables[0])
    next_var = 1
    for op in ops:
        if op_spec(op).arity == 1:
            expr = Call(op, (expr,))
        else:
            expr = Call(op, (expr, Variable(variables[next_var % len(variables)])))
            next_var += 1
    return expr


def generate_depth_suites(*, seed: int = 20270301, rows_per_template: int = 25
                          ) -> dict[str, ExpressionSuite]:
    suites: dict[str, ExpressionSuite] = {}
    ops_cycle = ("add", "sub", "mul", "min", "max", "abs", "neg", "gt", "lt", "div")
    for depth in PROPAGATION_DEPTHS:
        cases: list[ExpressionCase] = []
        if depth == 1:
            templates = []
            for op_name in PRIMITIVE_OPS:
                spec = op_spec(op_name)
                if spec.arity == 1:
                    expr = Call(op_name, (Variable("a"),))
                else:
                    expr = Call(op_name, (Variable("a"), Variable("b")))
                templates.append((op_name, expr))
        else:
            templates = []
            for template_index in range(4):
                sequence = [ops_cycle[(template_index * 3 + i * 2) % len(ops_cycle)]
                            for i in range(depth)]
                templates.append((f"template_{template_index}",
                                  _chain_expression(sequence)))
        for template_index, (template_name, expr) in enumerate(templates):
            rng = np.random.default_rng([int(seed), int(depth), template_index])
            values = sample_expression_assignment(
                expr, n=rows_per_template, rng=rng, low=-10, high=10,
                min_abs_denominator=0.5, train_low=-10, train_high=10)
            names = expression_variables(expr)
            env = {name: values[name].astype(np.float64) for name in names}
            targets, valid = evaluate_expression(expr, env, min_abs_denominator=0.5)
            if not bool(valid.all()) or not bool(np.isfinite(targets).all()):
                raise RuntimeError(f"invalid propagation case for depth {depth}")
            cases.append(ExpressionCase(
                expression=expr, input_names=names, values=values, targets=targets,
                depth=expression_depth(expr), node_count=expression_node_count(expr),
                ops=expression_ops(expr)))
        name = f"prop_depth_{depth}"
        suites[name] = ExpressionSuite(
            name=name, category="propagation_depth",
            description=f"Depth-{depth} in-domain propagation suite ({len(cases)} templates).",
            cases=cases,
            metadata={"depth": int(depth), "seed": int(seed),
                      "rows_per_template": int(rows_per_template),
                      "templates": [expression_to_string(c.expression) for c in cases]})
    return suites


def _round_torch(values: torch.Tensor) -> torch.Tensor:
    return torch.sign(values) * torch.floor(torch.abs(values) + 0.5)


def _symbolic_call(op_name: str, operands: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(operands) == 1:
        left = operands[0]
        if op_name == "abs":
            return torch.abs(left)
        if op_name == "neg":
            return -left
        raise ValueError(f"unsupported unary symbolic op: {op_name}")
    left, right = operands[0], operands[1]
    if op_name == "add":
        return left + right
    if op_name == "sub":
        return left - right
    if op_name == "mul":
        return left * right
    if op_name == "div":
        return left / right
    if op_name == "min":
        return torch.minimum(left, right)
    if op_name == "max":
        return torch.maximum(left, right)
    if op_name == "gt":
        return (left > right).to(torch.float64)
    if op_name == "lt":
        return (left < right).to(torch.float64)
    raise ValueError(f"unsupported binary symbolic op: {op_name}")


def _learned_call(op_name: str, operands: Sequence[torch.Tensor],
                  models: Mapping[str, Any], representations: Mapping[str, Any]) -> torch.Tensor:
    representation = representations[op_name]
    model = models[op_name]
    model.eval()
    x = representation.encode_operands([tensor.to(torch.float32) for tensor in operands])
    with torch.inference_mode():
        output = model(x)
    return representation.decode_tensor(output).to(torch.float64)


def _run_case(case: ExpressionCase, models: Mapping[str, Any],
              representations: Mapping[str, Any], *, mode: str, target_op: str | None,
              device: torch.device, noise_std: float, rng: np.random.Generator | None
              ) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    env = {name: torch.tensor(np.asarray(case.values[name], dtype=np.float64),
                              dtype=torch.float64, device=device)
           for name in case.input_names}
    node_stats: dict[str, dict[str, float]] = {}

    def record(op_name: str, learned: torch.Tensor, exact: torch.Tensor) -> None:
        difference = (learned - exact).abs()
        correct = (_round_torch(learned) == _round_torch(exact)).to(torch.float64)
        entry = node_stats.setdefault(op_name, {
            "count": 0, "abs_sum": 0.0, "exact_sum": 0.0, "max_abs": 0.0})
        entry["count"] += int(difference.numel())
        entry["abs_sum"] += float(difference.sum().item())
        entry["exact_sum"] += float(correct.sum().item())
        if difference.numel():
            entry["max_abs"] = max(entry["max_abs"], float(difference.max().item()))

    def walk(node: Any, is_root: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(node, Variable):
            return env[node.name], env[node.name]
        children = [walk(arg, False) for arg in node.args]
        child_values = [value for value, _ in children]
        child_exact = [exact for _, exact in children]
        exact = _symbolic_call(node.op, child_exact).to(torch.float64)
        if mode == "F0":
            value = _learned_call(node.op, child_values, models, representations)
            record(node.op, value, exact)
        elif mode == "F1":
            value = _learned_call(node.op, child_exact, models, representations)
            record(node.op, value, exact)
        elif mode == "F2":
            if node.op == target_op:
                value = _learned_call(node.op, child_values, models, representations)
            else:
                value = _symbolic_call(node.op, child_values).to(torch.float64)
        elif mode == "F3":
            if node.op == target_op:
                value = _symbolic_call(node.op, child_values).to(torch.float64)
            else:
                value = _learned_call(node.op, child_values, models, representations)
        elif mode == "F4":
            value = exact
        elif mode == "F5":
            value = _symbolic_call(node.op, child_values).to(torch.float64)
            if not is_root and noise_std > 0:
                assert rng is not None
                noise = rng.normal(0.0, noise_std, size=int(value.numel())).reshape(
                    tuple(value.shape))
                value = value + torch.from_numpy(noise).to(device=device, dtype=torch.float64)
        else:
            raise ValueError(f"unknown propagation mode: {mode}")
        return value, exact

    value, _exact = walk(case.expression, True)
    return value.detach().cpu().numpy().astype(np.float64), node_stats


def _evaluate_suite(suite: ExpressionSuite, models: Mapping[str, Any],
                    representations: Mapping[str, Any], *, mode: str,
                    target_op: str | None = None, device: torch.device,
                    noise_std: float = 0.0, noise_seed: int = 0) -> dict[str, Any]:
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    per_template: list[dict[str, Any]] = []
    node_totals: dict[str, dict[str, float]] = {}
    for index, case in enumerate(suite.cases):
        rng = (np.random.default_rng([int(noise_seed), index])
               if mode == "F5" else None)
        prediction, node_stats = _run_case(
            case, models, representations, mode=mode, target_op=target_op, device=device,
            noise_std=noise_std, rng=rng)
        predictions.append(prediction)
        targets.append(case.targets)
        metrics = compute_metrics(prediction, case.targets)
        per_template.append({
            "expression": expression_to_string(case.expression),
            "node_count": case.node_count,
            "unique_models": case.unique_models,
            "count": case.count,
            "metrics": metrics,
        })
        for op_name, stats in node_stats.items():
            total = node_totals.setdefault(op_name, {
                "count": 0, "abs_sum": 0.0, "exact_sum": 0.0, "max_abs": 0.0})
            total["count"] += stats["count"]
            total["abs_sum"] += stats["abs_sum"]
            total["exact_sum"] += stats["exact_sum"]
            total["max_abs"] = max(total["max_abs"], stats["max_abs"])
    overall = compute_metrics(np.concatenate(predictions), np.concatenate(targets))
    node_summary = {
        op_name: {
            "count": int(stats["count"]),
            "mae": stats["abs_sum"] / max(stats["count"], 1),
            "exact_match": stats["exact_sum"] / max(stats["count"], 1),
            "max_abs_error": stats["max_abs"],
        }
        for op_name, stats in sorted(node_totals.items())
    }
    return {"metrics": overall, "per_template": per_template, "node_stats": node_summary}


def evaluate_depth_family(suites: Mapping[str, ExpressionSuite],
                          models: Mapping[str, Any], representations: Mapping[str, Any], *,
                          mode: str, device: torch.device, target_op: str | None = None,
                          noise_std: float = 0.0, noise_seed: int = 0) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for depth in PROPAGATION_DEPTHS:
        name = f"prop_depth_{depth}"
        result = _evaluate_suite(suites[name], models, representations, mode=mode,
                                 target_op=target_op, device=device, noise_std=noise_std,
                                 noise_seed=noise_seed)
        result["depth"] = depth
        results[str(depth)] = result
    return results


def _combine_node_stats(node_stats: Sequence[Mapping[str, Mapping[str, float]]]
                        ) -> dict[str, Any]:
    totals: dict[str, dict[str, float]] = {}
    for stats_map in node_stats:
        for op_name, stats in stats_map.items():
            total = totals.setdefault(op_name, {
                "count": 0, "abs_sum": 0.0, "exact_sum": 0.0, "max_abs": 0.0})
            total["count"] += stats["count"]
            total["abs_sum"] += stats["mae"] * stats["count"]
            total["exact_sum"] += stats["exact_match"] * stats["count"]
            total["max_abs"] = max(total["max_abs"], stats["max_abs_error"])
    return {
        op_name: {
            "count": int(total["count"]),
            "mae": total["abs_sum"] / max(total["count"], 1),
            "exact_match": total["exact_sum"] / max(total["count"], 1),
            "max_abs_error": total["max_abs"],
        } for op_name, total in sorted(totals.items())
    }


def aggregate_depth_runs(per_run: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of {depth: suite_result} mappings across runs."""
    depths: dict[str, Any] = {}
    for depth in PROPAGATION_DEPTHS:
        key = str(depth)
        exact = [run[key]["metrics"]["exact_match_accuracy"] for run in per_run]
        mae = [run[key]["metrics"]["mae"] for run in per_run]
        depths[key] = {
            "exact_match": {"mean": mean_std(exact)[0], "std": mean_std(exact)[1]},
            "mae": {"mean": mean_std(mae)[0], "std": mean_std(mae)[1]},
            "node_stats": _combine_node_stats([run[key]["node_stats"] for run in per_run]),
            "runs": len(per_run),
        }
    return depths


def _overall_node_stats(depths: Mapping[str, Any]) -> dict[str, Any]:
    return _combine_node_stats([depths[str(depth)]["node_stats"] for depth in PROPAGATION_DEPTHS
                                if str(depth) in depths])


def _mean_depth_exact(depths: Mapping[str, Any]) -> float | None:
    values = [depths[str(depth)]["exact_match"]["mean"] for depth in PROPAGATION_DEPTHS
              if str(depth) in depths and depths[str(depth)]["exact_match"]["mean"] is not None]
    return float(np.mean(values)) if values else None


def single_op_noise_sensitivity(bundle: Any, *, noise_levels: Sequence[float] = NOISE_LEVELS,
                                seed: int = 20270305) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for op_index, op_name in enumerate(PRIMITIVE_OPS):
        dataset = bundle.datasets[op_name]
        a = np.concatenate([np.asarray(dataset.test.a, dtype=np.float64),
                            np.asarray(dataset.extrapolation.a, dtype=np.float64)])
        b = np.concatenate([np.asarray(dataset.test.b, dtype=np.float64),
                            np.asarray(dataset.extrapolation.b, dtype=np.float64)])
        exact = primitive_target(op_name, a, b)
        arity = op_spec(op_name).arity
        op_results: dict[str, Any] = {}
        for level_index, level in enumerate(noise_levels):
            rng = np.random.default_rng([int(seed), op_index, level_index])
            noisy_a = a + rng.normal(0.0, float(level), size=len(a))
            noisy_b = (b + rng.normal(0.0, float(level), size=len(b)) if arity == 2
                       else np.zeros_like(a))
            if op_name == "div":
                # Keep denominators away from zero so noise measures amplification, not poles.
                safe = np.abs(noisy_b) >= 0.5
            else:
                safe = np.ones(len(a), dtype=bool)
            noisy_out = primitive_target(op_name, noisy_a, noisy_b)
            error = np.abs(noisy_out - exact)[safe]
            expected_perturbation = float(level) * math_sqrt(arity)
            rounded_exact = np.sign(exact[safe]) * np.floor(np.abs(exact[safe]) + 0.5)
            rounded_noisy = np.sign(noisy_out[safe]) * np.floor(np.abs(noisy_out[safe]) + 0.5)
            op_results[str(level)] = {
                "count": int(safe.sum()),
                "mean_abs_output_error": float(np.mean(error)),
                "median_abs_output_error": float(np.median(error)),
                "max_abs_output_error": float(np.max(error)),
                "amplification_ratio": float(np.mean(error) / max(expected_perturbation, 1e-12)),
                "rounded_exact_match_after_noise": float(np.mean(rounded_exact == rounded_noisy)),
                "expected_input_perturbation": expected_perturbation,
            }
        results[op_name] = op_results
    return results


def math_sqrt(value: int) -> float:
    return float(value) ** 0.5


def run_propagation_test(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    device: str | torch.device, tracker: ResourceTracker,
    steps: int = 1000, propagation_seed_offset: int = 777,
    pretrained: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    attribution_seed: int = 42,
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    target_device = torch.device(device)
    output_dir = Path(output_dir)
    if int(attribution_seed) not in [int(seed) for seed in seeds]:
        attribution_seed = int(seeds[0])
    runs_out: dict[tuple[int, int], dict[str, Any]] = {}
    f0_runs: dict[str, list[dict[str, Any]]] = {}
    f1_runs: dict[str, list[dict[str, Any]]] = {}
    f4_runs: dict[str, list[dict[str, Any]]] = {}
    f0_compact: list[dict[str, Any]] = []
    f1_compact: list[dict[str, Any]] = []
    f2_by_op: dict[str, dict[str, list[dict[str, Any]]]] = {
        op: {} for op in PRIMITIVE_OPS}
    f3_by_op: dict[str, dict[str, list[dict[str, Any]]]] = {
        op: {} for op in PRIMITIVE_OPS}
    noise_depth_results: dict[str, Any] | None = None
    single_op_noise: dict[str, Any] | None = None
    suite_fingerprints: dict[str, str] = {}
    depth_noise_pair: list[int] | None = None
    for pair_index, (dataset_seed, suite_seed) in enumerate(dataset_pairs):
        bundle = build_evaluation_bundle(dataset_seed, suite_seed)
        depth_suites = generate_depth_suites(
            seed=int(suite_seed) + int(propagation_seed_offset))
        suite_fingerprints[str(dataset_seed)] = {
            "seed": int(suite_seed) + int(propagation_seed_offset),
            "fingerprints": {name: suite.fingerprint()
                             for name, suite in depth_suites.items()},
        }
        for seed in seeds:
            key = (dataset_seed, int(seed))
            if pretrained is not None and key in pretrained:
                run = pretrained[key]
            else:
                save_root = output_dir / "models" / "confirmed_mesh" / f"pair{dataset_seed}"
                run = train_confirmed_models(
                    output_dir, bundle=bundle, protocol=protocol, seed=int(seed),
                    device=target_device, tracker=tracker, steps=steps, save_root=save_root)
            runs_out[key] = run
            f0 = evaluate_depth_family(depth_suites, run["models"], run["representations"],
                                       mode="F0", device=target_device)
            f1 = evaluate_depth_family(depth_suites, run["models"], run["representations"],
                                       mode="F1", device=target_device)
            f4 = evaluate_depth_family(depth_suites, {}, {}, mode="F4", device=target_device)
            for depth in PROPAGATION_DEPTHS:
                f0_runs.setdefault(str(depth), []).append(f0[str(depth)])
                f1_runs.setdefault(str(depth), []).append(f1[str(depth)])
                f4_runs.setdefault(str(depth), []).append(f4[str(depth)])
            f0_compact.append({
                "dataset_seed": dataset_seed, "model_seed": int(seed),
                "depths": {str(d): {"exact_match": f0[str(d)]["metrics"]["exact_match_accuracy"],
                                    "mae": f0[str(d)]["metrics"]["mae"]}
                           for d in PROPAGATION_DEPTHS}})
            f1_compact.append({
                "dataset_seed": dataset_seed, "model_seed": int(seed),
                "depths": {str(d): {"exact_match": f1[str(d)]["metrics"]["exact_match_accuracy"],
                                    "mae": f1[str(d)]["metrics"]["mae"]}
                           for d in PROPAGATION_DEPTHS}})
            if int(seed) == int(attribution_seed):
                for target_op in PRIMITIVE_OPS:
                    f2 = evaluate_depth_family(
                        depth_suites, run["models"], run["representations"], mode="F2",
                        target_op=target_op, device=target_device)
                    f3 = evaluate_depth_family(
                        depth_suites, run["models"], run["representations"], mode="F3",
                        target_op=target_op, device=target_device)
                    for depth in PROPAGATION_DEPTHS:
                        f2_by_op[target_op].setdefault(str(depth), []).append(f2[str(depth)])
                        f3_by_op[target_op].setdefault(str(depth), []).append(f3[str(depth)])
        if pair_index == 0:
            depth_noise_pair = [dataset_seed, suite_seed]
            single_op_noise = single_op_noise_sensitivity(bundle)
            noise_depth_results = {}
            for level in NOISE_LEVELS:
                noise_depth_results[str(level)] = evaluate_depth_family(
                    depth_suites, {}, {}, mode="F5", device=target_device,
                    noise_std=float(level), noise_seed=20270309)

    def aggregate_depth_suite(runs_by_depth: Mapping[str, list[dict[str, Any]]]) -> dict[str, Any]:
        depths: dict[str, Any] = {}
        for depth in PROPAGATION_DEPTHS:
            key = str(depth)
            exact = [item["metrics"]["exact_match_accuracy"] for item in runs_by_depth[key]]
            mae = [item["metrics"]["mae"] for item in runs_by_depth[key]]
            depths[key] = {
                "exact_match": {"mean": mean_std(exact)[0], "std": mean_std(exact)[1]},
                "mae": {"mean": mean_std(mae)[0], "std": mean_std(mae)[1]},
                "node_stats": _combine_node_stats([item["node_stats"] for item in runs_by_depth[key]]),
                "runs": len(exact),
            }
        return depths

    f0_agg = aggregate_depth_suite(f0_runs)
    f1_agg = aggregate_depth_suite(f1_runs)
    f4_agg = aggregate_depth_suite(f4_runs)
    f2_agg: dict[str, Any] = {}
    f3_agg: dict[str, Any] = {}
    for target_op in PRIMITIVE_OPS:
        f2_agg[target_op] = aggregate_depth_suite(f2_by_op[target_op])
        f3_agg[target_op] = aggregate_depth_suite(f3_by_op[target_op])
    f0_node_overall = _overall_node_stats(f0_agg)
    f1_node_overall = _overall_node_stats(f1_agg)
    f3_improvements = {
        op: (_mean_depth_exact(f3_agg[op]) or 0.0) - (_mean_depth_exact(f0_agg) or 0.0)
        for op in PRIMITIVE_OPS}
    f2_accuracies = {op: _mean_depth_exact(f2_agg[op]) for op in PRIMITIVE_OPS}
    node_error_delta = {
        op: float(f0_node_overall.get(op, {}).get("mae", 0.0)
                  - f1_node_overall.get(op, {}).get("mae", 0.0))
        for op in PRIMITIVE_OPS}
    attribution = {
        "f0_mean_depth_exact": _mean_depth_exact(f0_agg),
        "f1_mean_depth_exact": _mean_depth_exact(f1_agg),
        "f4_mean_depth_exact": _mean_depth_exact(f4_agg),
        "f2_single_learned_mean_depth_exact": f2_accuracies,
        "f3_fix_improvement_mean_depth_exact": f3_improvements,
        "ranking_by_fixing_symbolic_benefit": sorted(
            PRIMITIVE_OPS, key=lambda op: -f3_improvements[op]),
        "ranking_by_single_learned_accuracy": sorted(
            PRIMITIVE_OPS, key=lambda op: -(f2_accuracies[op] or 0.0)),
        "node_mae_f0": {op: f0_node_overall.get(op, {}).get("mae") for op in PRIMITIVE_OPS},
        "node_mae_f1_perfect_inputs": {
            op: f1_node_overall.get(op, {}).get("mae") for op in PRIMITIVE_OPS},
        "node_error_removed_by_perfect_inputs": node_error_delta,
        "ranking_by_node_error": sorted(
            PRIMITIVE_OPS, key=lambda op: -(f0_node_overall.get(op, {}).get("mae", 0.0))),
        "node_exact_match_f0": {
            op: f0_node_overall.get(op, {}).get("exact_match") for op in PRIMITIVE_OPS},
        "node_exact_match_f1_perfect_inputs": {
            op: f1_node_overall.get(op, {}).get("exact_match") for op in PRIMITIVE_OPS},
    }
    result = {
        "stage": "F_propagation",
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "attribution_seed": int(attribution_seed),
        "steps": steps,
        "depths": list(PROPAGATION_DEPTHS),
        "suite_fingerprints": suite_fingerprints,
        "F0_fully_learned": {"aggregate_by_depth": f0_agg, "overall_node_stats": f0_node_overall,
                             "per_run": f0_compact},
        "F1_perfect_intermediate_inputs": {
            "aggregate_by_depth": f1_agg, "overall_node_stats": f1_node_overall,
            "per_run": f1_compact},
        "F2_single_learned_operation": {"by_target_op": f2_agg},
        "F3_single_symbolic_operation": {"by_target_op": f3_agg},
        "F4_fully_symbolic": {"aggregate_by_depth": f4_agg},
        "F5_controlled_noise": {
            "noise_levels": list(NOISE_LEVELS),
            "single_op_sensitivity": single_op_noise,
            "depth_error_growth": noise_depth_results,
            "depth_noise_reference_dataset": depth_noise_pair,
        },
        "failure_attribution": attribution,
    }
    return result, runs_out
