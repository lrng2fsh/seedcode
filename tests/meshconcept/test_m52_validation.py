"""M5.2 evaluator integrity, isolation, experiments, freeze and CLI regression tests."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from seedcode.meshconcept.m52.acquisition_experiments import run_acquisition_experiments
from seedcode.meshconcept.m52.baseline_registry import fit_and_evaluate
from seedcode.meshconcept.m52.benchmark_families import family_a
from seedcode.meshconcept.m52.composition_experiments import run_composition_experiments
from seedcode.meshconcept.m52.confirmation import (
    generate_confirmation_manifest, run_confirmation,
)
from seedcode.meshconcept.m52.continual_learning import run_continual_experiments
from seedcode.meshconcept.m52.evidence_integrity import AppendOnlyLedger
from seedcode.meshconcept.m52.evidence_schema import validate_resource_numbers
from seedcode.meshconcept.m52.external_verification import MiniWorldClient
from seedcode.meshconcept.m52.historical_reproduction import run_historical_reproduction
from seedcode.meshconcept.m52.independent_evaluator import evaluate
from seedcode.meshconcept.m52.isolation import isolation_evidence
from seedcode.meshconcept.m52.mutation_testing import run_mutation_testing
from seedcode.meshconcept.m52.promotion_experiment import run_promotion_experiments
from seedcode.meshconcept.m52.protocol import (
    ROOT, build_freeze_manifest, sha256_file, verify_freeze_manifest,
)
from seedcode.meshconcept.m52.research import reproduce_evaluator_defects, run
from seedcode.meshconcept.m52.transfer_experiments import run_transfer_experiments


def _protocol() -> dict:
    return json.loads((ROOT / "configs/meshconcept/m52_protocol_v1.json")
                      .read_text(encoding="utf-8-sig"))


def test_m51_defects_reproduced_and_m52_rejects_malformed_evidence():
    protocol = _protocol()
    defects = reproduce_evaluator_defects(protocol)
    assert defects["old_m51_results"]
    assert any(defects["old_m51_results"].values())
    # Empty raw evidence must fail every strict gate.
    result = evaluate({}, protocol, root=ROOT)
    assert not any(result["gate_status"].values())
    assert result["decision"] == "INCONCLUSIVE_OR_REJECTED"


def test_mutation_matrix_base_passes_all_gates_and_all_negatives_rejected():
    result = run_mutation_testing(_protocol())
    assert result["base_fixture_all_gates_passed"] is True
    assert result["base_gate_status"] and all(result["base_gate_status"].values())
    assert result["requirements_covered"] == result["requirements_total"] == 28
    assert result["requirements_all_rejected"] == result["requirements_total"]
    assert result["rejected"] == result["total_mutations"] >= 60
    assert result["synthetic_only"] is True


def test_resource_validation_rejects_bool_nan_negative_units_and_zero_without_reason():
    base = {
        "external_queries": 1, "training_seconds": 0.2, "reuse_seconds": 0.0,
        "acquisition_seconds": 0.1, "wall_seconds": 0.5,
        "resource_units": {"external_queries": "count",
                           "training_seconds": "seconds",
                           "reuse_seconds": "seconds",
                           "acquisition_seconds": "seconds",
                           "wall_seconds": "seconds"},
        "zero_value_justification": {"reuse_seconds": "cold run"},
        "cold_start": True,
    }
    assert validate_resource_numbers(base, require_all=False) == []
    for field, value in (("external_queries", True), ("training_seconds", float("nan")),
                         ("training_seconds", -1.0), ("external_queries", 1.5)):
        broken = copy.deepcopy(base); broken[field] = value
        assert validate_resource_numbers(broken)
    broken = copy.deepcopy(base); broken["resource_units"]["external_queries"] = "seconds"
    assert any("unit" in x for x in validate_resource_numbers(broken))
    broken = copy.deepcopy(base); broken["zero_value_justification"] = {}
    assert any("justif" in x for x in validate_resource_numbers(
        broken, require_all=True))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SAFER/ACL isolation")
def test_isolation_probe_denies_all_protected_categories():
    evidence = isolation_evidence()
    assert evidence["permission_probe_passed"] is True
    payload = evidence["permission_probe_payload"]
    assert payload["schema"] == "meshconcept-m52-permission-probe-v1"
    learner = {x["category"]: x for x in payload["learner"]["probe_results"]}
    assert len(learner) == 7
    assert all(x["read_ok"] is False and "denied" in x["error"].lower()
               for x in learner.values())
    assert payload["learner"]["public_read_ok"] is True
    assert payload["learner"]["public_write_ok"] is True
    assert payload["permitted_field_canary"]["passed"] is True
    assert payload["leaky_field_canary"]["passed"] is False


def test_baseline_record_validates_and_cold_warm_are_separate(tmp_path):
    task = family_a(1)[1]
    protocol = _protocol()
    cold = fit_and_evaluate("mesh_full", task, seed=42, workdir=tmp_path,
                            root=tmp_path, implementation_commit="test",
                            cold_start=True, budget_steps=6, hidden_dim=4)
    warm = fit_and_evaluate("mesh_full", task, seed=42, workdir=tmp_path,
                            root=tmp_path, implementation_commit="test",
                            cold_start=False, budget_steps=6, hidden_dim=4)
    assert cold["acquisition_seconds"] > 0 and cold["reuse_seconds"] == 0
    assert warm["acquisition_seconds"] == 0 and warm["reuse_seconds"] > 0
    result = evaluate({"E": [cold, warm]}, protocol, root=tmp_path)
    assert result["record_issues"] == []
    assert result["gate_checks"]["E"]["complete"] is False  # only one baseline
    # mesh_no_memory warm reacquires; it must not overwrite cold artifacts.
    nm_cold = fit_and_evaluate("mesh_no_memory", task, seed=42, workdir=tmp_path,
                               root=tmp_path, implementation_commit="test",
                               cold_start=True, budget_steps=4, hidden_dim=4)
    nm_warm = fit_and_evaluate("mesh_no_memory", task, seed=42, workdir=tmp_path,
                               root=tmp_path, implementation_commit="test",
                               cold_start=False, budget_steps=4, hidden_dim=4)
    nm_eval = evaluate({"E": [nm_cold, nm_warm]}, protocol, root=tmp_path)
    assert nm_eval["record_issues"] == []
    ledger = AppendOnlyLedger(tmp_path / "evidence_ledger.jsonl")
    assert ledger.verify()["valid"] is True


def test_acquisition_records_valid_and_abstention_controls(tmp_path):
    result = run_acquisition_experiments(
        root=tmp_path, commit="test", seeds=[42], smoke=True, device="cpu")
    protocol = _protocol()
    evaluation = evaluate({"C": result["rows"]}, protocol, root=tmp_path)
    assert evaluation["record_issues"] == []
    assert evaluation["gate_checks"]["C"]["categorical_accuracy"] == 1.0
    assert evaluation["gate_checks"]["C"]["control_rows_abstained"] >= 1
    ids = [r["record_id"] for r in result["rows"]]
    assert len(ids) == len(set(ids))


def test_transfer_has_eight_arms_and_preserves_source_checkpoint(tmp_path):
    result = run_transfer_experiments(
        root=tmp_path, commit="test", seeds=[42], smoke=True, device="cpu")
    protocol = _protocol()
    evaluation = evaluate({"H": result["rows"]}, protocol, root=tmp_path)
    assert evaluation["record_issues"] == []
    arms = {r["architecture"] for r in result["rows"]}
    assert arms == {"scratch", "related_init", "unrelated_init", "frozen_feature",
                    "partial_layer", "distillation_replay", "symbolic_reuse",
                    "compositional_reuse"}
    assert all(r.get("source_checkpoint_unchanged") is True for r in result["rows"])
    assert all(r.get("historical_checkpoint") for r in result["rows"])


def test_continual_and_composition_smoke_records_pass_strict_gates(tmp_path):
    protocol = _protocol()
    continual = run_continual_experiments(
        root=tmp_path / "continual", commit="test", seeds=[42], smoke=True,
        device="cpu")
    f_eval = evaluate({"F": continual["rows"]}, protocol, root=tmp_path / "continual")
    assert f_eval["record_issues"] == []
    assert f_eval["gate_checks"]["F"]["satisfied"] is True
    assert len(continual["rows"]) % 25 == 0
    composition = run_composition_experiments(
        root=tmp_path / "composition", commit="test", seeds=[42], smoke=True,
        device="cpu")
    g_eval = evaluate({"G": composition["rows"]}, protocol,
                      root=tmp_path / "composition")
    assert g_eval["record_issues"] == []
    assert g_eval["gate_checks"]["G"]["satisfied"] is True
    assert g_eval["gate_checks"]["G"]["unseen_inputs_disjoint"] is True
    depths = {r.get("depth") for r in composition["rows"]
              if r["benchmark_family"] == "E_depth"}
    assert depths == {1, 3, 5, 10, 20}


def test_external_worker_protocol_and_invalid_action_rejected():
    from seedcode.meshconcept.m52.benchmark_families import family_g_tasks
    task = family_g_tasks()[0]
    client = MiniWorldClient(task)
    try:
        obs = client.reset()
        assert "x" in obs and "fuel" in obs
        next_obs = client.step("accelerate")
        assert next_obs["step"] == obs["step"] + 1
        with pytest.raises(ValueError):
            client.step("teleport")
    finally:
        client.close()


def test_promotion_experiment_independent_false_promotion_and_real_rollback(tmp_path):
    result = run_promotion_experiments(
        root=tmp_path, commit="test", seeds=[42])
    evaluation = evaluate({"J": result["rows"]}, _protocol(), root=tmp_path)
    assert evaluation["record_issues"] == []
    gate = evaluation["gate_checks"]["J"]
    assert gate["satisfied"] is True
    assert gate["promoted"] >= 1
    assert gate["false_promotion_rate"] == 0.0
    assert gate["quarantine_demonstrated"] is True


def test_historical_reproduction_smoke_derives_verified_and_qualified(tmp_path):
    result = run_historical_reproduction(
        root=tmp_path, commit="test", seeds=[42], smoke=True, device="cpu")
    evaluation = evaluate({"K": result["rows"]}, _protocol(), root=tmp_path)
    assert result["errors"] == []
    assert evaluation["record_issues"] == []
    assert evaluation["gate_checks"]["K"]["satisfied"] is True
    milestones = {r["milestone"] for r in evaluation["gate_checks"]["K"]["records"]}
    assert {"M2.3", "M3", "M4", "M5"} <= milestones


def test_freeze_manifest_detects_tampering_and_confirmation_manifest_is_post_freeze(
        tmp_path):
    # Minimal repository copy for freeze verification.
    repo = tmp_path / "repo"
    (repo / "seedcode/meshconcept/m52").mkdir(parents=True)
    (repo / "configs/meshconcept").mkdir(parents=True)
    (repo / "seedcode/meshconcept/sample.py").write_text("x = 1\n", encoding="utf-8")
    for name in ("benchmark_families.py", "independent_evaluator.py",
                 "baseline_registry.py", "statistical_analysis.py"):
        (repo / "seedcode/meshconcept/m52" / name).write_text(
            f"# {name}\n", encoding="utf-8")
    (repo / "configs/meshconcept/m52_protocol_v1.json").write_text(
        json.dumps({"thresholds": {}}), encoding="utf-8")
    freeze = build_freeze_manifest(repo)
    check = verify_freeze_manifest(freeze, repo)
    assert check["valid"] is True
    (repo / "seedcode/meshconcept/sample.py").write_text("x = 2\n", encoding="utf-8")
    assert verify_freeze_manifest(freeze, repo)["valid"] is False
    # Actual repository freeze can generate post-freeze manifest and reject tampering.
    real_freeze = build_freeze_manifest(ROOT)
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(real_freeze, indent=2), encoding="utf-8")
    manifest = generate_confirmation_manifest(
        freeze_path, tmp_path / "seeds.json", paired_seeds=5,
        forbidden_seeds=(42, 43, 44, 45, 46))
    assert manifest["generated_after_freeze"] is True
    assert manifest["paired_seeds"] == 5
    seeds = [row["seed"] for row in manifest["seeds"]]
    assert len(set(seeds)) == 5
    assert not (set(seeds) & {42, 43, 44, 45, 46})
    stored = dict(manifest); digest = stored.pop("manifest_sha256")
    import hashlib
    payload = json.dumps(stored, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode()).hexdigest() == digest
    tampered = dict(manifest); tampered["seeds"] = list(reversed(manifest["seeds"]))
    stored2 = dict(tampered); stored2.pop("manifest_sha256")
    assert hashlib.sha256(json.dumps(stored2, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest() != digest


def test_research_resume_cache_and_stage_outputs(tmp_path):
    out = tmp_path / "run"
    first = run(out, stage="B", device="cpu", smoke=False, seeds=[42],
                max_hours=8.0)
    assert first["cache_hit"] is False
    assert first["stage_outcomes"]["B"]["status"] == "PASSED"
    assert (out / "raw_evidence.json").exists()
    assert (out / "independent_gate_results.json").exists()
    assert (out / "report.md").exists()
    assert first["ledger_verification"]["valid"] is True
    second = run(out, stage="B", device="cpu", smoke=False, seeds=[42],
                 max_hours=8.0)
    assert second["cache_hit"] is True
    assert second["gate_status"] == first["gate_status"]


def test_cli_parser_has_m52_smoke_and_formal_options():
    import argparse
    from seedcode.meshconcept.cli import add_mesh_commands
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_mesh_commands(sub)
    args = parser.parse_args([
        "mesh", "research-m52", "--device", "cpu", "--smoke",
        "--output", "outputs/meshconcept/m52_smoke"])
    assert args.mesh_command == "research-m52"
    assert args.smoke is True and args.device == "cpu"
    args2 = parser.parse_args([
        "mesh", "research-m52", "--device", "cuda", "--max-hours", "8",
        "--stage", "all", "--output", "outputs/meshconcept/m52"])
    assert args2.device == "cuda" and args2.max_hours == 8.0
