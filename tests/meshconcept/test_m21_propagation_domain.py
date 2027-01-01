"""M2.1 propagation controls (F1-F5), domain conditions, budgets and resume cache."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, make_primitive_dataset, op_spec,
)
from seedcode.meshconcept.m21.common import (
    ResourceBudget, ResourceTracker, StageCache, build_evaluation_bundle, write_json,
)
from seedcode.meshconcept.m21.domain import build_domain_assets
from seedcode.meshconcept.m21.propagation import (
    _evaluate_suite, evaluate_depth_family, generate_depth_suites,
    single_op_noise_sensitivity,
)
from seedcode.meshconcept.m21.representations import fit_representation
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.m21.common import BudgetExceededError


def _tiny_models_and_reps():
    models, reps, datasets = {}, {}, {}
    for index, op_name in enumerate(PRIMITIVE_OPS):
        dataset = make_primitive_dataset(op_name, dataset_seed=5, extrapolation_count=10)
        datasets[op_name] = dataset
        representation = fit_representation("C2", op_name, dataset)
        config = MicroArchitectureConfig(
            input_dim=representation.input_dim, output_dim=representation.output_dim,
            hidden_dim=4, num_hidden_layers=1)
        model = build_micro_model(config, seed=100 + index)
        model.eval()
        models[op_name] = model
        reps[op_name] = representation
    return models, reps, datasets


def _single_template_suite(depth_suite, ops: set[str]):
    from seedcode.meshconcept.datasets.expressions import ExpressionSuite
    case = next(case for case in depth_suite.cases if set(case.ops) == ops)
    return ExpressionSuite(name="single_template", category="test",
                           description="single template", cases=[case])


def test_f4_symbolic_reference_and_intervention_isolation():
    models, reps, _ = _tiny_models_and_reps()
    suites = generate_depth_suites(seed=3, rows_per_template=4)
    add_suite = _single_template_suite(suites["prop_depth_1"], {"add"})
    device = torch.device("cpu")

    f4 = _evaluate_suite(add_suite, {}, {}, mode="F4", device=device)
    assert f4["metrics"]["exact_match_accuracy"] == 1.0
    assert f4["metrics"]["mae"] == 0.0
    # Replacing the only learned operation with symbolic execution yields exact results.
    f3 = _evaluate_suite(add_suite, models, reps, mode="F3", target_op="add", device=device)
    assert f3["metrics"]["exact_match_accuracy"] == 1.0
    # A single-symbolic intervention on an operation that does not occur leaves all learned
    # ops in place; a single-learned intervention on an absent operation is fully symbolic.
    f2_absent = _evaluate_suite(add_suite, models, reps, mode="F2", target_op="mul",
                                device=device)
    assert f2_absent["metrics"]["exact_match_accuracy"] == 1.0
    f3_absent = _evaluate_suite(add_suite, models, reps, mode="F3", target_op="mul",
                                device=device)
    f0 = _evaluate_suite(add_suite, models, reps, mode="F0", device=device)
    assert f3_absent["metrics"]["exact_match_accuracy"] == f0["metrics"]["exact_match_accuracy"]
    # For a single-node expression, perfect inputs are the leaves themselves: F1 == F0.
    f1 = _evaluate_suite(add_suite, models, reps, mode="F1", device=device)
    assert f1["metrics"]["exact_match_accuracy"] == f0["metrics"]["exact_match_accuracy"]
    assert f1["metrics"]["mae"] == pytest.approx(f0["metrics"]["mae"])
    assert set(f0["node_stats"]) == {"add"}
    assert set(f1["node_stats"]) == {"add"}
    # F2 on the present operation equals F0 when there is no upstream error to carry.
    f2_present = _evaluate_suite(add_suite, models, reps, mode="F2", target_op="add",
                                 device=device)
    assert f2_present["metrics"]["mae"] == pytest.approx(f0["metrics"]["mae"])
    # Depth family covers all required depths.
    family = evaluate_depth_family(suites, {}, {}, mode="F4", device=device)
    assert set(family) == {"1", "2", "3", "4", "5", "8", "10"}
    for depth in ("1", "2", "3", "4", "5", "8", "10"):
        assert family[depth]["metrics"]["exact_match_accuracy"] == 1.0
    # F0/F1/F2/F3 node error attribution executes on a multi-node depth suite.
    depth2 = evaluate_depth_family({"prop_depth_2": suites["prop_depth_2"]} | {
        name: suite for name, suite in suites.items() if name != "prop_depth_2"},
        {}, {}, mode="F4", device=device)
    assert len(depth2) == 7


def test_f5_controlled_noise_injection_and_amplification():
    models, reps, datasets = _tiny_models_and_reps()
    suites = generate_depth_suites(seed=4, rows_per_template=6)
    device = torch.device("cpu")
    depth2 = suites["prop_depth_2"]
    clean = _evaluate_suite(depth2, {}, {}, mode="F5", device=device, noise_std=0.0,
                            noise_seed=11)
    noisy = _evaluate_suite(depth2, {}, {}, mode="F5", device=device, noise_std=0.1,
                            noise_seed=11)
    assert clean["metrics"]["mae"] == 0.0
    assert clean["metrics"]["exact_match_accuracy"] == 1.0
    assert noisy["metrics"]["mae"] > 0.0
    assert noisy["metrics"]["exact_match_accuracy"] < 1.0
    assert "metrics" in noisy and "per_template" in noisy
    # Depth-1 has no non-root intermediate value, so injected noise cannot change the answer.
    depth1_clean = _evaluate_suite(suites["prop_depth_1"], {}, {}, mode="F5", device=device,
                                   noise_std=0.0, noise_seed=11)
    depth1_noisy = _evaluate_suite(suites["prop_depth_1"], {}, {}, mode="F5", device=device,
                                   noise_std=0.25, noise_seed=11)
    assert depth1_noisy["metrics"]["mae"] == depth1_clean["metrics"]["mae"] == 0.0
    # Single-op amplification depends on the operation.
    bundle = SimpleNamespace(datasets=datasets)
    sensitivity = single_op_noise_sensitivity(bundle, noise_levels=(0.05, 0.1))
    assert set(sensitivity) == set(PRIMITIVE_OPS)
    for op_name in PRIMITIVE_OPS:
        assert "0.1" in sensitivity[op_name]
        assert sensitivity[op_name]["0.1"]["amplification_ratio"] > 0.0
        assert sensitivity[op_name]["0.1"]["mean_abs_output_error"] >= 0.0
    assert sensitivity["mul"]["0.1"]["amplification_ratio"] > 1.0
    assert sensitivity["mul"]["0.1"]["amplification_ratio"] > sensitivity["neg"]["0.1"][
        "amplification_ratio"]


def test_domain_assets_cover_fractional_and_out_of_domain_intermediates_without_leakage():
    assets = build_domain_assets(20261231, 20261232, "C2")
    for condition in ("E0", "E1", "E2"):
        assert assets["leakage_checks"][condition]["total_overlaps"] == 0
    pools = assets["pools"]
    # E0 and E1 are integer pools; E1 includes expanded-range operands.
    for op_name in PRIMITIVE_OPS:
        e0 = pools[op_name]["E0"]["train"]
        e1_pool = pools[op_name]["E1"]
        e1 = e1_pool["train"]
        assert len(e1["a"]) > 0 and len(e1_pool["val"]["a"]) > 0
        assert np.all(np.asarray(e0["a"]) == np.round(e0["a"]))
        assert np.all(np.asarray(e1["a"]) == np.round(e1["a"]))
        assert len(pools[op_name]["E2"]["train"]["a"]) >= len(e0["a"])
    assert np.any(np.abs(pools["add"]["E1"]["train"]["a"]) > 10)
    assert np.any(np.abs(pools["abs"]["E1"]["train"]["a"]) > 10)
    # E2 add includes fractional operands from training-only composition intermediates.
    add_e2 = pools["add"]["E2"]["train"]
    fractional_mask = np.abs(np.asarray(add_e2["a"]) - np.round(add_e2["a"])) > 1e-9
    fractional_mask |= np.abs(np.asarray(add_e2["b"]) - np.round(add_e2["b"])) > 1e-9
    assert fractional_mask.any()
    assert pools["add"]["E2"]["supplementary_train_count"] > 0
    # gt/lt do not occur in the training-only templates, hence no supplementary E2 examples.
    assert pools["gt"]["E2"]["supplementary_train_count"] == 0
    assert pools["lt"]["E2"]["supplementary_train_count"] == 0
    # Intermediate evaluation pools separate the required categories.
    add_intermediate = assets["intermediate_eval"]["add"]
    assert len(add_intermediate["in_domain_intermediate"]["a"]) > 0
    out_of_domain = add_intermediate["out_of_domain_intermediate"]
    assert len(out_of_domain["a"]) > 0
    assert np.any((np.abs(out_of_domain["a"]) > 10) | (np.abs(out_of_domain["b"]) > 10))
    fractional = add_intermediate["fractional_intermediate"]
    assert len(fractional["a"]) > 0
    frac_a = np.abs(fractional["a"] - np.round(fractional["a"])) > 1e-9
    frac_b = np.abs(fractional["b"] - np.round(fractional["b"])) > 1e-9
    assert (frac_a | frac_b).all()
    # Fractional leaf evaluation pool exists for all primitives.
    for op_name in PRIMITIVE_OPS:
        leaf = assets["leaf_eval"][op_name]["fractional_leaf"]
        assert len(leaf["a"]) == 500
        assert np.any(np.abs(leaf["a"] - np.round(leaf["a"])) > 1e-9)
    # Records include all required evaluation categories.
    assert set(assets["leaf_eval"]["mul"]) == {
        "in_domain_leaf", "wide_heldout_leaf", "far_extrapolation_leaf", "fractional_leaf"}
    assert set(assets["intermediate_eval"]["mul"]) == {
        "in_domain_intermediate", "out_of_domain_intermediate", "fractional_intermediate"}


def test_resource_budget_enforcement_and_stage_cache_resume(tmp_path):
    tiny = ResourceTracker(ResourceBudget(max_hours=1e-9), torch.device("cpu"))
    with pytest.raises(BudgetExceededError):
        tiny.check()
    limited = ResourceTracker(ResourceBudget(max_hours=1.0, max_parameters_per_model=10),
                              torch.device("cpu"))
    limited.check_model(10)
    with pytest.raises(BudgetExceededError):
        limited.check_model(11)
    stage_limited = ResourceTracker(
        ResourceBudget(max_hours=1.0, max_stage_seconds=1e-9), torch.device("cpu"))
    with pytest.raises(BudgetExceededError):
        with stage_limited.stage("tiny"):
            time.sleep(0.002)
            stage_limited.check()
    # Stage cache resume semantics.
    cache = StageCache(tmp_path)
    artifact = tmp_path / "stages" / "demo.json"
    write_json(artifact, {"ok": True})
    assert not cache.is_complete("demo", "stages/demo.json", "key-a")
    cache.mark("demo", "stages/demo.json", "key-a")
    assert cache.is_complete("demo", "stages/demo.json", "key-a")
    assert not cache.is_complete("demo", "stages/demo.json", "key-b")
    assert not StageCache(tmp_path, force=True).is_complete(
        "demo", "stages/demo.json", "key-a")
    # A reloaded cache resumes from disk.
    reloaded = StageCache(tmp_path)
    assert reloaded.is_complete("demo", "stages/demo.json", "key-a")
    artifact.unlink()
    assert not reloaded.is_complete("demo", "stages/demo.json", "key-a")
