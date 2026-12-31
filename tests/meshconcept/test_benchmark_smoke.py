"""Benchmark artifact generation, CLI commands, CPU execution and CUDA smoke tests."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import torch

from seedcode.meshconcept.config import MeshConceptConfig, MeshTrainingConfig
from seedcode.meshconcept.contracts import INPUT_CONTRACT, OUTPUT_CONTRACT
from seedcode.meshconcept.datasets.arithmetic import make_primitive_dataset
from seedcode.meshconcept.experiments.benchmark import run_benchmark
from seedcode.meshconcept.experiments.protocol import load_protocol
from seedcode.meshconcept.executor import MeshExecutor
from seedcode.meshconcept.mesh import ExecutionGraph, GraphNode
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.persistence import (
    record_from_manifest, save_micro_model_checkpoint, verify_checkpoint,
)
from seedcode.meshconcept.registry import InMemoryRegistryStore, ModelRegistry
from seedcode.meshconcept.trainer import MicroModelTrainer

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "configs" / "meshconcept" / "protocol_v1.json"


def _tiny_smoke_config(**overrides) -> MeshConceptConfig:
    payload = dict(
        name="meshconcept-test-smoke", seeds=(42,), device="cpu", steps=4,
        composition_steps=1, batch_size=16, eval_every=2,
        matched_examples_multiplier=1,
    )
    payload.update(overrides)
    return MeshConceptConfig(**payload)


def _run_cli(monkeypatch, capsys, argv: list[str]):
    from seedcode.api.cli import main
    monkeypatch.setattr(sys, "argv", ["seedcode", *argv])
    try:
        main()
    except SystemExit as exc:
        captured = capsys.readouterr()
        return int(exc.code or 0), captured.out, captured.err
    captured = capsys.readouterr()
    return 0, captured.out, captured.err


def test_benchmark_smoke_generates_required_artifacts(tmp_path):
    protocol = load_protocol(PROTOCOL_PATH)
    config = _tiny_smoke_config()
    output = tmp_path / "benchmark"
    result = run_benchmark(output, config=config, protocol=protocol)

    assert result["formal_protocol_run"] is False
    assert result["protocol_sha256"] == protocol.protocol_sha256
    assert result["decision"]["recommendation"] == "not_a_formal_run"
    assert "steps" in result["decision"]["mismatches"]
    for name in ("config.json", "environment.json", "dataset_manifest.json", "protocol.json",
                 "metrics.json", "results.csv", "report.md"):
        assert (output / name).is_file(), f"missing artifact {name}"
    assert (output / "models").is_dir()
    assert any((output / "models").rglob("manifest.json"))
    traces_path = output / "execution_traces" / "seed42_m1.json"
    assert traces_path.is_file()
    trace_payload = json.loads(traces_path.read_text(encoding="utf-8"))
    assert len(trace_payload["traces"]) == 8  # four M1 suites, two examples each
    for item in trace_payload["traces"]:
        trace = item["trace"]
        assert trace["activated_model_ids"]
        assert trace["intermediate_values"]
        assert trace["messages"], "M1 traces must include ConceptMessage records"
        for message in trace["messages"]:
            assert message["schema_id"] == "mesh.vector8.scalar.v1"
            assert len(message["payload"]) == 8
            assert message["confidence"] is None
            assert message["trace_id"]
        assert trace["latency_ms"] >= 0.0

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["schema_version"] == "meshconcept-metrics-v1"
    assert metrics["formal_protocol_run"] is False
    assert metrics["protocol_sha256"] == protocol.protocol_sha256
    for arm in ("mesh", "monolithic", "monolithic_no_composition", "modular",
                "modular_no_composition", "monolithic_matched_examples",
                "modular_matched_examples"):
        assert arm in metrics["arms"]
        assert metrics["arms"][arm]["mean"]["total_parameters"] > 0
    assert metrics["arms"]["mesh"]["mean"]["total_parameters"] == 5520
    assert metrics["arms"]["mesh"]["mean"]["active_parameters_per_call"] == 552
    assert metrics["arms"]["monolithic"]["mean"]["total_parameters"] == 5588
    assert metrics["arms"]["modular"]["mean"]["total_parameters"] == 5496
    assert metrics["arms"]["modular"]["mean"]["active_parameters_per_call"] == 924
    assert metrics["symbolic_reference"]["primitive_test_exact_match"] == 1.0
    assert metrics["symbolic_reference"]["heldout_composition_exact_match"] == 1.0
    # Mesh retention integrity and system-level evidence.
    mesh_retention = metrics["per_seed"]["42"]["retention"]["arms"]["mesh"]
    assert mesh_retention["frozen_checkpoints_unchanged"] is True
    assert mesh_retention["isolated_performance_unchanged"] is True
    assert mesh_retention["isolated_degradation_max_abs"] == 0.0
    assert mesh_retention["routing_compatible"] is True
    assert mesh_retention["interface_compatible"] is True
    assert mesh_retention["old_checkpoint_hashes"]["before"] == \
        mesh_retention["old_checkpoint_hashes"]["after"]
    assert mesh_retention["parameters"]["before"] == 5 * 552
    assert mesh_retention["parameters"]["growth"] == 5 * 552
    assert mesh_retention["parameters"]["after"] == 10 * 552
    assert mesh_retention["retention_combined"]["count"] == 300
    assert mesh_retention["training_cost"]["new_stage"]["total_steps"] == 5 * config.steps
    # Every third-party checkpoint verifies; old capability checkpoints unchanged.
    ret = metrics["per_seed"]["42"]["retention"]["arms"]
    for arm in ("monolithic_sequential", "monolithic_replay",
                "monolithic_sequential_matched_examples", "monolithic_replay_matched_examples"):
        assert arm in ret
        assert ret[arm]["old_checkpoint_hashes"]["stage1_checkpoint_files_unchanged"] is True
    # Sparse activation evidence for main mesh arm.
    sparse = metrics["per_seed"]["42"]["arms"]["mesh"]["sparse_activation_evidence"]
    assert sparse["first_suite"] == "comp_observed_combos"
    from seedcode.meshconcept.datasets.expressions import generate_standard_suites
    first_suite_ops = {
        op for case in generate_standard_suites(suite_seed=protocol.suite_seed)[
            sparse["first_suite"]].cases for op in case.ops}
    expected_models = sorted(f"primitive.{op}" for op in first_suite_ops)
    # Executor lazy-loads exactly the models used by the first suite, not all ten.
    assert sparse["newly_loaded_model_ids"] == expected_models
    assert len(sparse["newly_loaded_model_ids"]) < 10
    assert sparse["total_registered_models"] == 10
    # Dataset/suite manifest symbolic verification.
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["symbolic_verification"]["primitive_targets_all_verified"] is True
    assert manifest["symbolic_verification"]["min_suite_match_fraction"] == 1.0
    assert manifest["suite_fingerprints"] == protocol.suite_fingerprints
    assert manifest["trace_files"] == ["execution_traces/seed42_m1.json"]

    # Report contains all required sections and is derived from measured values.
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in ("Research hypothesis", "Experimental methodology",
                    "Baseline configurations", "Results", "Statistical variability",
                    "Observed failures", "Limitations", "Reproduction instructions",
                    "Conclusions supported by evidence", "Recommendation"):
        assert heading in report, f"missing report section: {heading}"
    assert "not_a_formal_run" in report

    # results.csv is parseable and has per-seed and aggregate rows.
    with open(output / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and set(rows[0]) == {"seed", "arm", "group", "metric", "value"}
    assert any(row["arm"] == "mesh" and row["group"] == "retention" for row in rows)
    assert any(row["seed"] == "aggregate" for row in rows)

    # Checkpoints on disk verify.
    for manifest_file in (output / "models" / "seed42" / "mesh").rglob("manifest.json"):
        verified = verify_checkpoint(manifest_file.parent)
        assert verified["model_id"].startswith("primitive.")

    # Report regeneration from recorded metrics reproduces the report.
    from seedcode.meshconcept.cli import cmd_mesh_report
    import argparse
    report_path = output / "report_regenerated.md"
    code = cmd_mesh_report(argparse.Namespace(workspace=str(output), output=str(report_path)))
    assert code == 0
    assert report_path.read_text(encoding="utf-8") == report

    # Re-running without overwrite refuses to clobber existing results.
    with pytest.raises(FileExistsError):
        run_benchmark(output, config=config, protocol=protocol, overwrite=False)


def test_cli_init_train_evaluate_inspect_on_cpu(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "mesh-workspace"
    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "init", "--output", str(workspace), "--device", "cpu"])
    assert code == 0, err
    assert (workspace / "config.json").is_file()
    assert (workspace / "protocol.json").is_file()
    assert json.loads(out)["protocol_id"] == "meshconcept-phase1-v1"

    # Train with the smoke configuration (2 steps per model on CPU).
    smoke_config_path = tmp_path / "smoke.json"
    json.dump({"name": "cli-smoke", "seeds": [42], "steps": 2, "composition_steps": 1,
               "batch_size": 8, "eval_every": 2, "matched_examples_multiplier": 1},
              smoke_config_path.open("w", encoding="utf-8"))
    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "train", "--output", str(workspace), "--config", str(smoke_config_path),
        "--seeds", "42", "--steps", "2", "--device", "cpu"])
    assert code == 0, err
    train_summary = json.loads((workspace / "train_summary.json").read_text(encoding="utf-8"))
    assert set(train_summary["seeds"]["42"]) == {
        "add", "sub", "mul", "div", "min", "max", "gt", "lt", "abs", "neg"}
    assert (workspace / "registry_seed42.json").is_file()
    for op in ("add", "abs"):
        manifest = verify_checkpoint(workspace / "models" / "seed42" / "mesh" / op / "v1")
        assert manifest["capabilities"] == [op]
    # Re-training without overwrite fails clearly.
    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "train", "--output", str(workspace), "--config", str(smoke_config_path),
        "--seeds", "42", "--steps", "2", "--device", "cpu"])
    assert code == 1 and "already has checkpoints" in err

    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "evaluate", "--workspace", str(workspace), "--seed", "42", "--device", "cpu"])
    assert code == 0, err
    evaluate_output = json.loads(out)
    assert evaluate_output["seed"] == 42
    assert (workspace / "evaluation_seed42.json").is_file()

    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "inspect", "--workspace", str(workspace), "--seed", "42"])
    assert code == 0, err
    inspected = json.loads(out)
    assert len(inspected["models"]) == 10
    assert inspected["parameter_accounting"]["total_parameters"] == 5520
    assert inspected["parameter_accounting"]["active_parameters"] == 0
    assert all(model["checkpoint_verification"] == "verified" for model in inspected["models"])
    add_model = next(model for model in inspected["models"] if model["model_id"] == "primitive.add")
    assert add_model["capabilities"] == ["add"]
    assert add_model["capability_source"] == "manual"
    assert add_model["lifecycle_active"] is False and add_model["status"] == "unloaded"

    # Workspace inspection without --seed summarizes registries.
    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "inspect", "--workspace", str(workspace)])
    assert code == 0, err
    summary = json.loads(out)
    assert "registry_seed42.json" in summary["registries"]


def test_cli_benchmark_cuda_unavailable_is_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "should-not-exist"
    code, out, err = _run_cli(monkeypatch, capsys, [
        "mesh", "benchmark", "--device", "cuda", "--output", str(output),
        "--seeds", "42", "--steps", "2"])
    assert code == 2
    assert "CUDA requested but unavailable" in err
    assert not output.exists(), "no silent CPU fallback and no partial artifacts"
    # Protocol defaults without an override are treated as a formal-protocol request path too.
    from seedcode.core.runtime import get_device
    with pytest.raises(RuntimeError, match="CUDA requested but unavailable"):
        get_device("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_execution_and_training_smoke_when_available(tmp_path):
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    registry_cpu = ModelRegistry(InMemoryRegistryStore())
    registry_cuda = ModelRegistry(InMemoryRegistryStore())
    for index, op in enumerate(("add", "mul")):
        model = build_micro_model(seed=500 + index)
        directory = tmp_path / op
        manifest = save_micro_model_checkpoint(
            model, directory, model_id=f"primitive.{op}", capabilities=[op], seed=500 + index,
            input_contract=INPUT_CONTRACT, output_contract=OUTPUT_CONTRACT)
        record = record_from_manifest(manifest, str(directory))
        registry_cpu.register(record)
        registry_cuda.register(record)
    graph = ExecutionGraph(
        graph_id="cuda_graph", input_names=("a", "b", "c"),
        nodes=(
            GraphNode("n_add", "primitive.add", ("a", "b"), "add"),
            GraphNode("n_mul", "primitive.mul", ("n_add", "c"), "mul"),
        ),
        outputs={"result": "n_mul"},
    )
    inputs = {"a": torch.tensor([1.5, -2.0, 3.25]), "b": torch.tensor([0.5, 4.0, -1.25]),
              "c": torch.tensor([2.0, 0.25, 3.0])}
    trace_cpu = MeshExecutor(registry_cpu, device="cpu").execute(graph, inputs)
    trace_cuda = MeshExecutor(registry_cuda, device="cuda").execute(
        graph, {k: v.to(device) for k, v in inputs.items()})
    assert trace_cuda.device.startswith("cuda")
    assert "primitive.add" in trace_cuda.activated_model_ids
    cpu_values = torch.tensor(trace_cpu.outputs["result"])
    cuda_values = torch.tensor(trace_cuda.outputs["result"])
    assert torch.allclose(cpu_values, cuda_values, atol=1e-4, rtol=1e-4)

    dataset = make_primitive_dataset("add", dataset_seed=20261231, extrapolation_count=20)
    config = MeshTrainingConfig(batch_size=16, steps=5, eval_every=5)
    model_cuda = build_micro_model(seed=321)
    result = MicroModelTrainer(model_cuda, config, device="cuda", seed=321).train(
        dataset.train.x, dataset.train.y, dataset.val.x, dataset.val.y)
    assert result.steps == 5 and result.device.startswith("cuda")
    assert result.state_sha256 and result.final_train_loss == result.final_train_loss
    assert torch.isfinite(torch.tensor(result.final_train_loss))
