"""M2.1 end-to-end smoke orchestration, artifacts, resume, CSV and CLI error handling."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import torch

from seedcode.meshconcept.m21.research import run_research_m21

REQUIRED_ARTIFACTS = (
    "protocol.json", "environment.json", "phase1_reproduction.json",
    "primitive_diagnostics.json", "representation_results.json", "capacity_results.json",
    "domain_results.json", "propagation_results.json", "concept_results.json",
    "retention_results.json", "baseline_comparison.json", "confirmation_results.json",
    "resource_usage.json", "dataset_manifest.json", "results.csv", "report.md",
)


def test_research_m21_smoke_exercises_all_paths_generates_artifacts_and_resumes(tmp_path):
    output = tmp_path / "m21_smoke"
    first = run_research_m21(
        output, device="cpu", max_hours=1.0, smoke=True, force=False, verbose=False)
    assert first["decision"] == "SMOKE_ONLY"
    assert first["formal_protocol_run"] is False
    for name in REQUIRED_ARTIFACTS:
        assert (output / name).is_file(), f"missing M2.1 artifact {name}"
    assert (output / "models").is_dir() and any((output / "models").rglob("manifest.json"))
    assert (output / "plots").is_dir() and any((output / "plots").glob("*.svg"))
    assert (output / "traces").is_dir() and any((output / "traces").glob("*.json"))
    # Required artifact contents.
    confirmation = json.loads((output / "confirmation_results.json").read_text(encoding="utf-8"))
    assert confirmation["decision"] == "SMOKE_ONLY"
    assert "gate_a_primitive_reliability" in confirmation
    assert "gate_b_composition" in confirmation
    assert "gate_c_concept_reliability" in confirmation
    assert "gate_d_architectural_advantage" in confirmation
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["protocol_id"] == "meshconcept-m21-smoke"
    assert len(protocol["selected_capacity_configs"]) == 10
    for name in ("representation_results.json", "capacity_results.json", "domain_results.json"):
        payload = json.loads((output / name).read_text(encoding="utf-8"))
        assert "screening" in payload and "confirmation" in payload
    domain = json.loads((output / "domain_results.json").read_text(encoding="utf-8"))
    for condition in ("E0", "E1", "E2"):
        assert condition in domain["screening"]["conditions_results"]
        assert condition in domain["confirmation"]["conditions_results"]
        assert domain["confirmation"]["leakage_checks"]["20261231"][condition][
            "total_overlaps"] == 0
    propagation = json.loads((output / "propagation_results.json").read_text(encoding="utf-8"))
    for key in ("F0_fully_learned", "F1_perfect_intermediate_inputs",
                "F2_single_learned_operation", "F3_single_symbolic_operation",
                "F4_fully_symbolic", "F5_controlled_noise", "failure_attribution"):
        assert key in propagation
    concept = json.loads((output / "concept_results.json").read_text(encoding="utf-8"))
    retention = json.loads((output / "retention_results.json").read_text(encoding="utf-8"))
    for arm in ("mesh", "monolithic", "modular", "symbolic"):
        assert arm in concept["aggregate"]["sequences"]
    for arm in ("mesh", "monolithic_sequential", "monolithic_replay",
                "modular_frozen_experts"):
        assert arm in retention["concept_retention"]["aggregate"]
    assert retention["concept_retention"]["aggregate"]["mesh"][
        "frozen_checkpoints_unchanged_all_runs"] is True
    # Concept retention in smoke is intentionally tiny; checkpoint integrity must still hold.
    resource = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource["totals"]["wall_seconds"] > 0.0
    assert resource["budget"]["max_hours"] == 1.0
    assert resource["totals"]["training_steps"] > 0
    # Report contains the required research questions and decision.
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in ("Final decision", "Stage A", "Stage B", "Stage C", "Stage D",
                    "Stage E", "Stage F", "Stage G",
                    "Answers to the ten research questions"):
        assert heading in report
    assert "SMOKE_ONLY" in report
    # CSV is parseable and non-empty.
    with open(output / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and set(rows[0]) == {"run", "arm", "group", "metric", "value"}
    assert any(row["group"].startswith("concept.sequence") for row in rows)
    # Resume: second invocation uses cached stages, appends no duplicate resource stages and
    # reproduces the same resource totals.
    stage_state_before = json.loads((output / "stage_state.json").read_text(encoding="utf-8"))
    second = run_research_m21(
        output, device="cpu", max_hours=1.0, smoke=True, force=False, verbose=False)
    assert second["decision"] == "SMOKE_ONLY"
    resource_after = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource_after["totals"]["wall_seconds"] == pytest.approx(
        resource["totals"]["wall_seconds"])
    assert resource_after["totals"]["training_steps"] == resource["totals"]["training_steps"]
    stage_state_after = json.loads((output / "stage_state.json").read_text(encoding="utf-8"))
    assert set(stage_state_before) <= set(stage_state_after)
    assert stage_state_before.keys() == stage_state_after.keys()


def test_research_m21_cli_cuda_unavailable_is_clear_error(tmp_path, monkeypatch, capsys):
    from seedcode.api.cli import main
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "m21_cuda_error"
    monkeypatch.setattr(sys, "argv", [
        "seedcode", "mesh", "research-m21", "--device", "cuda", "--max-hours", "1",
        "--output", str(output), "--smoke"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert int(excinfo.value.code or 0) == 2
    captured = capsys.readouterr()
    assert "CUDA requested but unavailable" in captured.err
    assert not (output / "confirmation_results.json").exists()
