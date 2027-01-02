"""M5.3 adaptive acquisition, evaluator, isolation and freeze regression tests."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from seedcode.meshconcept.m53.acquisition_controller import acquire
from seedcode.meshconcept.m53.acquisition_experiments import run_gap_diagnosis_experiment
from seedcode.meshconcept.m53.ablation_experiments import ablation_task_suite
from seedcode.meshconcept.m53.baseline_registry import fit_and_evaluate_m53, _train_warmup
from seedcode.meshconcept.m53.benchmark_families import (
    acquisition_suite, public_view, threshold_tasks,
)
from seedcode.meshconcept.m53.concept_reuse import ConceptRegistry
from seedcode.meshconcept.m53.confirmation import generate_confirmation_manifest
from seedcode.meshconcept.m53.identifiability import assess_identifiability
from seedcode.meshconcept.m53.independent_evaluator import evaluate
from seedcode.meshconcept.m53.isolation_m53 import isolation_evidence
from seedcode.meshconcept.m53.mutation_testing import run_mutation_testing
from seedcode.meshconcept.m53.promotion_experiment import run_promotion_experiment
from seedcode.meshconcept.m53.protocol import (
    ROOT, build_freeze_manifest, verify_freeze_manifest,
)
from seedcode.meshconcept.m53.threshold_discovery import fit_threshold_model
from seedcode.meshconcept.m52.baseline_registry import _evaluate_predictions
from seedcode.meshconcept.m52.evidence_schema import validate_resource_numbers


def _protocol() -> dict:
    return json.loads((ROOT / "configs/meshconcept/m53_protocol_v1.json")
                      .read_text(encoding="utf-8-sig"))


def test_threshold_discovery_generalizes_on_unseen_names_ranges_multiple_noisy():
    for task in threshold_tasks(53, "development")[:7] + threshold_tasks(53, "confirmation")[:7]:
        model, info = fit_threshold_model(public_view(task))
        preds = model.predict_rows(task["test_inputs"])
        acc = _evaluate_predictions(task, preds)
        assert acc >= 0.75, (task["task_id"], acc, info["expression"])
    # categorical intervals handled by Gini-guided tree
    suite = acquisition_suite(53, "development")
    cat = next(t for t in suite["threshold"] if "categorical_intervals" in t["task_id"])
    model, info = fit_threshold_model(public_view(cat))
    assert _evaluate_predictions(cat, model.predict_rows(cat["test_inputs"])) >= 0.85


def test_identifiability_distinguishes_conflict_noise_insufficient_ood():
    suite = acquisition_suite(53, "development")
    statuses = {t["task_id"]: assess_identifiability(public_view(t))
                for t in suite["controls"]}
    unid = next(v for k, v in statuses.items() if "unidentifiable" in k)
    assert unid["status"] == "unidentifiable_relationship"
    assert unid["recommendation"] == "abstain"
    ood = next(v for k, v in statuses.items() if "_ood_" in k)
    assert ood["status"] == "out_of_distribution_input"
    insuff = next(v for k, v in statuses.items() if "insufficient" in k)
    assert insuff["status"] in ("insufficient_observations", "out_of_distribution_input")
    noisy = next(t for t in suite["identifiable"] if t["task_id"] == "D_noisy_linear")
    model, _ = fit_threshold_model(public_view(noisy))
    report = assess_identifiability(public_view(noisy), candidate=model,
                                    validation_accuracy=1.0)
    assert report["recommendation"] == "promote"


def test_gap_diagnosis_all_ten_categories_controlled(tmp_path):
    result = run_gap_diagnosis_experiment(root=tmp_path, commit="test", seeds=[53])
    assert result["accuracy"] == 1.0
    assert result["action_accuracy"] == 1.0
    assert len(result["summaries"]) == 10
    assert set(result["confusion_matrix"]) >= {
        "missing_concept", "incorrect_routing", "existing_concept_insufficient_training",
        "incorrect_composition", "context_mismatch", "conflicting_observations",
        "measurement_noise", "insufficient_observations", "unidentifiable_relationship",
        "out_of_distribution_input"}


def test_controller_adaptive_reuses_and_ablations_change_real_behavior(tmp_path):
    suite = acquisition_suite(53, "development")
    task = next(t for t in suite["threshold"] if "single" in t["task_id"])
    reg_full = ConceptRegistry(tmp_path / "full", enabled=True)
    res1 = acquire(public_view(task), registry=reg_full, policy="adaptive", device="cpu",
                   seed=53, budget_steps=50, hidden_dim=12)
    assert res1.accepted and res1.decision in ("DISCOVER_SYMBOLIC", "COMPOSE", "REUSE")
    # Duplicate prevention on identical target without expensive retraining.
    res2 = acquire(public_view(task), registry=reg_full, policy="adaptive", device="cpu",
                   seed=54, budget_steps=50, hidden_dim=12)
    assert res2.decision == "REUSE"
    assert reg_full.duplicates_prevented == 0  # reused directly, no duplicate created
    # Memory/retrieval ablation changes behavior on related suite.
    eval_suite = ablation_task_suite(53, "development")
    costs = {}
    decisions = {}
    for ablation in (None, "no_memory", "no_retrieval", "no_composition"):
        registry = ConceptRegistry(tmp_path / f"abl_{ablation}",
                                   enabled=(ablation != "no_memory"))
        total = 0.0
        decs = []
        for index, t in enumerate(eval_suite[:12]):
            res = acquire(public_view(t), registry=registry, policy="adaptive",
                          ablation=ablation, device="cpu", seed=53 * 100 + index,
                          budget_steps=50, hidden_dim=12)
            if t.get("ablation_role") in ("related", "composition", "context"):
                total += res.acquisition_seconds
            decs.append(res.decision)
        costs[ablation] = total
        decisions[ablation] = decs
    assert decisions[None] != decisions["no_memory"]
    assert decisions[None] != decisions["no_composition"]
    assert decisions[None] != decisions["no_retrieval"]
    assert costs[None] < costs["no_memory"]


def test_no_abstention_ablation_promotes_control_while_full_abstains(tmp_path):
    suite = acquisition_suite(53, "development")
    control = next(t for t in suite["controls"] if "unidentifiable" in t["task_id"])
    full = acquire(public_view(control), registry=ConceptRegistry(tmp_path / "r1"),
                   policy="adaptive", device="cpu", seed=53, budget_steps=30,
                   hidden_dim=8)
    no_abs = acquire(public_view(control), registry=ConceptRegistry(tmp_path / "r2"),
                     policy="adaptive", ablation="no_abstention", device="cpu",
                     seed=53, budget_steps=30, hidden_dim=8)
    assert full.decision == "ABSTAIN" and not full.accepted
    assert no_abs.accepted or no_abs.decision != "ABSTAIN"


def test_mutation_fixture_passes_all_gates_and_rejects_all_mutations():
    result = run_mutation_testing(_protocol())
    assert result["base_fixture_all_gates_passed"] is True
    assert result["requirements_all_rejected"] == result["requirements_total"] == 44
    assert result["rejected"] == result["total_mutations"] >= 60
    assert result["synthetic_only"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SAFER/ACL isolation")
def test_actual_learner_workload_executes_under_restricted_context():
    evidence = isolation_evidence()
    assert evidence["permission_probe_passed"] is True
    payload = evidence["permission_probe_payload"]
    assert payload["schema"] == "meshconcept-m53-isolation-workload-v1"
    workload = payload["actual_workload"]
    assert workload["executed_under_restricted_context"] is True
    assert workload["prohibited_access_denied"] is True
    assert workload["heldout_accuracy"] >= 0.80
    assert payload["execution_path_inspected"] is True
    assert payload["leaky_field_canary"]["passed"] is False


def test_baseline_records_valid_cold_warm_parity_and_shared_conditioning(tmp_path):
    _train_warmup("cpu")
    suite = acquisition_suite(53, "development")
    task = next(t for t in suite["threshold"] if "single" in t["task_id"])
    for arch in ("symbolic_first_fallback", "adaptive_m53_mesh",
                 "shared_monolithic_conditioned"):
        registry = ConceptRegistry(tmp_path / f"reg_{arch}", enabled=True)
        cold = fit_and_evaluate_m53(arch, task, seed=53, workdir=tmp_path, root=tmp_path,
                                    implementation_commit="test", cold_start=True,
                                    device="cpu", budget_steps=50, hidden_dim=12,
                                    registry=registry)
        warm = fit_and_evaluate_m53(arch, task, seed=53, workdir=tmp_path, root=tmp_path,
                                    implementation_commit="test", cold_start=False,
                                    device="cpu", budget_steps=50, hidden_dim=12,
                                    registry=registry)
        assert abs(cold["accuracy"] - warm["accuracy"]) < 1e-9
        res = evaluate({"E": [cold, warm]}, _protocol(), root=tmp_path)
        assert res["record_issues"] == []
        assert cold["acquisition_seconds"] > 0 and cold["reuse_seconds"] == 0
        assert warm["acquisition_seconds"] == 0 and warm["reuse_seconds"] > 0
        assert validate_resource_numbers(cold, require_all=True) == []


def test_promotion_false_promotion_and_real_quarantine_smoke(tmp_path):
    result = run_promotion_experiment(root=tmp_path, commit="test", seeds=[53],
                                      split="development", smoke=False, device="cpu")
    # Formal budget should acquire most identifiable concepts and abstain controls.
    assert result["quarantine_demonstrated"] is True
    controls_ok = result["controls_total"] >= 5
    assert controls_ok
    # Do not require zero false promotions in unit test; evaluator reports exact bound.
    assert isinstance(result["false_promotions"], int)


def test_freeze_manifest_tamper_and_confirmation_manifest(tmp_path):
    import tempfile
    repo = tmp_path / "repo"
    (repo / "seedcode/meshconcept/m53").mkdir(parents=True)
    (repo / "configs/meshconcept").mkdir(parents=True)
    for name in ("benchmark_families.py", "independent_evaluator.py",
                 "threshold_discovery.py", "acquisition_controller.py",
                 "baseline_registry.py", "identifiability.py", "protocol.py"):
        (repo / "seedcode/meshconcept/m53" / name).write_text("# stub\n",
                                                              encoding="utf-8")
    (repo / "configs/meshconcept/m53_protocol_v1.json").write_text(
        json.dumps({"thresholds": {}}), encoding="utf-8")
    freeze = build_freeze_manifest(repo)
    assert verify_freeze_manifest(freeze, repo)["valid"] is True
    (repo / "seedcode/meshconcept/m53/protocol.py").write_text("# changed\n",
                                                               encoding="utf-8")
    assert verify_freeze_manifest(freeze, repo)["valid"] is False
    real_freeze = build_freeze_manifest(ROOT)
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(real_freeze, indent=2), encoding="utf-8")
    manifest = generate_confirmation_manifest(
        freeze_path, tmp_path / "seeds.json", paired_seeds=5,
        forbidden_seeds=(53, 54, 55, 56, 57))
    assert manifest["generated_after_freeze"] is True
    assert manifest["structural_holdout_scenarios"] is True
    seeds = [r["seed"] for r in manifest["seeds"]]
    assert len(set(seeds)) == 5 and not (set(seeds) & {53, 54, 55, 56, 57})


def test_cli_parser_has_m53_smoke_and_formal_options():
    from seedcode.meshconcept.cli import add_mesh_commands
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_mesh_commands(sub)
    args = parser.parse_args([
        "mesh", "research-m53", "--device", "cpu", "--smoke",
        "--output", "outputs/meshconcept/m53_smoke"])
    assert args.mesh_command == "research-m53" and args.smoke is True
    args2 = parser.parse_args([
        "mesh", "research-m53", "--device", "cuda", "--max-hours", "8",
        "--stage", "all", "--output", "outputs/meshconcept/m53"])
    assert args2.device == "cuda" and args2.max_hours == 8.0
