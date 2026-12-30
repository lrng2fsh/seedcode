import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.experiments.adaptive_graph import (
    ARMS, build_report, create_protocol, initialize_experiment, load_protocol,
    resume_experiment, run_experiment, save_protocol,
)
from seedcode.experiments.adaptive_graph import benchmark as benchmark_module
from seedcode.experiments.adaptive_graph.arms import (
    TransformerArmTrainer, create_initial_model, growth_schedule_for_arm,
    load_checkpoint_model,
)
from seedcode.experiments.adaptive_graph.data import (
    SPLIT_ORDER, build_batch_source, build_dataset_bundle, tokenizer_fingerprint,
)
from seedcode.experiments.adaptive_graph.evaluation import suite_fingerprints, suite_tasks
from seedcode.experiments.adaptive_graph.protocol import ARM_DEFINITIONS
from seedcode.neural_graph import (
    ArtifactCorruptionError, ArtifactIncompleteError, BudgetExceededError,
    GraphArtifactStore, GraphCodeModel, GraphValidationError, ResourceBudget,
    compute_manifest_sha256, state_dict_sha256,
)
from seedcode.neural_graph import persistence as persistence_module
from seedcode.models.transformer import TinyCodeModel


def smoke_settings(seeds=(42,)):
    return dict(
        seeds=tuple(seeds),
        max_steps=2,
        interval_steps=1,
        eval_every=1,
        context_length=64,
        batch_size=2,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        growth_blocks=1,
        learning_rate=0.01,
        train_doc_count=16,
        validation_doc_count=6,
        development_doc_count=4,
        audit_doc_count=4,
        final_doc_count=6,
        functional_variants=1,
        functional_max_tokens=4,
        composition_count=4,
        deep_count=4,
        development_suite_seed=111,
        audit_suite_seed=222,
        final_suite_seed=333,
        device="cpu",
    )


def test_m4_protocol_freeze_data_fingerprints_and_disjoint_splits(tmp_path):
    protocol = create_protocol(**smoke_settings(seeds=(42, 43)))
    assert protocol.protocol_sha256 == protocol.to_dict()["protocol_sha256"]
    assert len(protocol.protocol_sha256) == 64
    assert protocol.audit_suite_seed != protocol.development_suite_seed
    assert protocol.final_suite_seed not in (protocol.development_suite_seed,
                                             protocol.audit_suite_seed)
    assert protocol.growth_template
    bundle = build_dataset_bundle(protocol, verify=True)
    assert bundle.fingerprints == protocol.data_fingerprints_dict()
    assert set(bundle.fingerprints) == {
        "dataset", "tokenizer", "split", "batch_source_42", "batch_source_43"}
    assert bundle.tokenizer.char2idx == CharTokenizer.from_text(
        "\n\n".join(bundle.raw_docs["train"])).char2idx
    train_chars = set("\n\n".join(bundle.raw_docs["train"]))
    assert set(bundle.tokenizer.char2idx) <= train_chars
    # Splits are deduplicated and disjoint before tokenization/windowing.
    all_docs = set()
    for split in SPLIT_ORDER:
        docs = bundle.raw_docs[split]
        assert len(docs) == len(set(docs))
        assert not (all_docs & set(docs))
        all_docs.update(docs)
        windows = bundle.splits[split]
        assert windows["x"].shape == windows["y"].shape
        assert windows["x"].shape[1] == protocol.context_length
        assert windows["window_count"] == len(windows["x"]) == len(windows["y"])
    assert bundle.splits["train"]["doc_count"] == protocol.train_doc_count + 1
    # Evaluation prompts are covered by the training-only tokenizer.
    for name in suite_fingerprints(protocol):
        for task in suite_tasks(protocol, name):
            ids = bundle.tokenizer.encode(task.prompt)
            assert bundle.tokenizer.unk_id not in ids
    # Batch source is deterministic, paired by seed and fingerprinted.
    source_a = build_batch_source(bundle, protocol, 42)
    source_b = build_batch_source(bundle, protocol, 42)
    source_other = build_batch_source(bundle, protocol, 43)
    assert source_a.fingerprint_sha256() == source_b.fingerprint_sha256()
    assert source_a.fingerprint_sha256() == bundle.fingerprints["batch_source_42"]
    assert source_a.fingerprint_sha256() != source_other.fingerprint_sha256()
    for step in range(protocol.max_steps):
        x1, y1 = source_a(step)
        x2, y2 = source_b(step)
        assert torch.equal(x1, x2) and torch.equal(y1, y2)
    # Protocol serialization round trip and immutable hash rejection.
    path = tmp_path / "protocol.json"
    save_protocol(protocol, path)
    loaded = load_protocol(path)
    assert loaded == protocol and loaded.protocol_sha256 == protocol.protocol_sha256
    data = json.loads(path.read_text(encoding="utf-8"))
    data["max_steps"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_protocol(path)
    with pytest.raises(ValueError):
        create_protocol(**{**smoke_settings(), "growth_blocks": 2,
                           "max_steps": 2, "interval_steps": 1})
    with pytest.raises(ValueError):
        create_protocol(**{**smoke_settings(), "max_parameters": 5_000_001})


def test_m4_six_arms_pairing_and_growth_schedules(tmp_path):
    protocol = create_protocol(**smoke_settings(seeds=(42,)))
    bundle = build_dataset_bundle(protocol, verify=True)
    device = torch.device("cpu")
    models = {
        arm: create_initial_model(arm, protocol, bundle.tokenizer, 42, device)
        for arm in ARMS
    }
    assert isinstance(models["A"], TinyCodeModel)
    assert isinstance(models["B"], TinyCodeModel)
    assert isinstance(models["C"], TinyCodeModel)
    for arm in ("D", "E", "F"):
        assert isinstance(models[arm], GraphCodeModel)
    assert models["A"].config.num_layers == protocol.num_layers
    assert models["B"].config.num_layers == protocol.num_layers + protocol.growth_blocks
    assert models["C"].config.num_layers == protocol.num_layers
    assert models["D"].config.num_layers == protocol.num_layers
    assert models["E"].config.num_layers == protocol.num_layers
    assert models["F"].config.num_layers == protocol.num_layers + protocol.growth_blocks
    # Paired initial weights where applicable; repeated construction is deterministic.
    reference_models = {
        arm: create_initial_model(arm, protocol, bundle.tokenizer, 42, device)
        for arm in ARMS
    }
    for arm in ARMS:
        assert state_dict_sha256(models[arm]) == state_dict_sha256(reference_models[arm])
    assert state_dict_sha256(models["A"]) == state_dict_sha256(models["C"])
    assert state_dict_sha256(models["D"]) == state_dict_sha256(models["E"])
    # D initial graph matches a fresh conversion of A tiny model.
    d_reference = GraphCodeModel.from_transformer(models["A"])
    assert state_dict_sha256(models["D"]) == state_dict_sha256(d_reference)
    f_reference = GraphCodeModel.from_transformer(models["B"])
    assert state_dict_sha256(models["F"]) == state_dict_sha256(f_reference)
    assert models["B"].head.weight is models["B"].tok_emb.weight
    assert models["F"].head.weight is models["F"].tok_emb.weight
    # Distinct paired initial families: A/C/D/E vs B/F.
    assert state_dict_sha256(models["A"]) != state_dict_sha256(models["B"])
    schedule_d = growth_schedule_for_arm("D", protocol, 42)
    schedule_e = growth_schedule_for_arm("E", protocol, 42)
    assert schedule_d == growth_schedule_for_arm("D", protocol, 42)
    assert set(schedule_d) == set(schedule_e) == {b for b, _ in protocol.growth_template}
    assert all(op["initialization"] == "preserving"
               for ops in schedule_d.values() for op in ops)
    assert all(op["initialization"] == "random"
               for ops in schedule_e.values() for op in ops)
    assert growth_schedule_for_arm("F", protocol, 42) == {}
    assert growth_schedule_for_arm("C", protocol, 42) == {}
    # Model capacity matches the final growth schedule.
    final_models = {
        "A": models["A"].param_count(),
        "B": models["B"].param_count(),
        "D_expected": models["D"].param_count()
        + sum(12 * protocol.hidden_size ** 2 + 13 * protocol.hidden_size
              for _ in range(protocol.growth_blocks)),
    }
    assert final_models["D_expected"] == final_models["B"] == models["F"].param_count()


def test_m4_benchmark_run_all_arms_report_and_resume(tmp_path):
    workspace = tmp_path / "cpu_benchmark"
    settings = smoke_settings(seeds=(42, 43))
    init = initialize_experiment(workspace, **settings)
    protocol = load_protocol(workspace)
    bundle = build_dataset_bundle(protocol, verify=True)
    protocol_bytes = (workspace / "protocol.json").read_bytes()
    tokenizer_bytes = (workspace / "tokenizer.json").read_bytes()
    result = run_experiment(workspace, device="cpu")
    assert result["training_complete"] and result["evaluated"]
    assert (workspace / "protocol.json").read_bytes() == protocol_bytes
    assert (workspace / "tokenizer.json").read_bytes() == tokenizer_bytes
    assert init["protocol_sha256"] == protocol.protocol_sha256
    assert (workspace / "training_frozen.json").exists()
    freeze = json.loads((workspace / "training_frozen.json").read_text(encoding="utf-8"))
    assert freeze["protocol_sha256"] == protocol.protocol_sha256
    assert compute_manifest_sha256(freeze) == freeze["manifest_sha256"]
    assert len(freeze["results"]) == len(protocol.seeds) * len(ARMS)
    assert (workspace / "report.json").exists() and (workspace / "results.json").exists()
    report = json.loads((workspace / "report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == "adaptive-neural-graph-m4-report-v1"
    assert report["protocol_sha256"] == protocol.protocol_sha256
    assert set(report["arms"]) == set(ARMS)
    for key in ("per_seed", "learning_curves", "parameter_growth", "memory_usage",
                "functional_accuracy", "paired_baseline_comparisons", "matched_tokens",
                "matched_compute", "aggregate", "screening_gate", "cost_accounting"):
        assert key in report
    assert len(report["results"]) == 12
    assert set(report["per_seed"]) == {"42", "43"}
    for seed in ("42", "43"):
        assert set(report["per_seed"][seed]) == set(ARMS)
        for arm in ARMS:
            metrics = report["per_seed"][seed][arm]
            assert metrics["final_params"] >= metrics["initial_params"]
            assert metrics["costs"]["wall_seconds"] >= 0
            assert metrics["costs"]["parameter_tokens"] > 0
            assert metrics["costs"]["estimated_flops"] > 0
            assert metrics["costs"]["search_candidates"] == 0
            assert metrics["costs"]["rejected_trials"] == 0
            assert "audit_functional" in metrics["functional_accuracy"]
            assert "audit_functional" in metrics["retention"]
            assert metrics["peak_device_memory_mb"] >= 0
            assert metrics["peak_process_memory_mb"] >= 0
            assert metrics["peak_disk_mb"] >= 0
            assert len(report["learning_curves"][seed][arm]) == protocol.max_steps + 1
    for seed in ("42", "43"):
        # Paired data order/token budget across arms.
        steps = [[entry["step"] for entry in report["learning_curves"][seed][arm]]
                 for arm in ARMS]
        tokens = [[entry["tokens"] for entry in report["learning_curves"][seed][arm]]
                  for arm in ARMS]
        assert all(step_list == steps[0] for step_list in steps)
        assert all(token_list == tokens[0] for token_list in tokens)
        # Initial weights paired: A/C/D/E share base initial loss, B/F share large.
        base_loss = report["per_seed"][seed]["A"]["initial_validation_loss"]
        large_loss = report["per_seed"][seed]["B"]["initial_validation_loss"]
        for arm in ("A", "C", "D", "E"):
            assert report["per_seed"][seed][arm]["initial_validation_loss"] == pytest.approx(base_loss)
        for arm in ("B", "F"):
            assert report["per_seed"][seed][arm]["initial_validation_loss"] == pytest.approx(large_loss)
        # Growth arms match final B/F capacity; fixed arms stay fixed.
        assert report["per_seed"][seed]["D"]["final_params"] == \
            report["per_seed"][seed]["B"]["final_params"]
        assert report["per_seed"][seed]["E"]["final_params"] == \
            report["per_seed"][seed]["B"]["final_params"]
        assert report["per_seed"][seed]["F"]["initial_params"] == \
            report["per_seed"][seed]["F"]["final_params"]
        assert report["per_seed"][seed]["A"]["initial_params"] == \
            report["per_seed"][seed]["A"]["final_params"]
        assert len(report["parameter_growth"][seed]["D"]["events"]) >= 1
    # Check mutation record semantics in growth events.
    d_result = next(r for r in report["results"]
                    if r["seed"] == 42 and r["arm"] == "D")
    e_result = next(r for r in report["results"]
                    if r["seed"] == 42 and r["arm"] == "E")
    c_result = next(r for r in report["results"]
                    if r["seed"] == 42 and r["arm"] == "C")
    d_growth = next(event for event in d_result["mutation_events"]
                    if event.get("growth_records"))
    e_growth = next(event for event in e_result["mutation_events"]
                    if event.get("growth_records"))
    c_growth = next(event for event in c_result["mutation_events"]
                    if event.get("operation") == "config_add_layer")
    assert d_growth["growth_records"][0]["scope"] == "model"
    assert d_growth["growth_records"][0]["weight_preserving_initialization"] is True
    assert e_growth["growth_records"][0]["weight_preserving_initialization"] is False
    assert c_growth["inherited_count"] > 0
    # Artifact-store boundary persistence is wired into graph training.
    d_store = GraphArtifactStore(
        workspace / "runs" / "seed-42" / "arm-D" / "boundary_store")
    assert d_store.active_version() is not None
    assert len(d_store.verify_lineage(d_store.active_version())) >= 3
    for result_row in report["results"]:
        assert result_row["evaluated"] is True
        assert result_row["evaluation"]["functional_accuracy"]["primary_suite"] == "audit_functional"
        assert "final_untouched_test" in result_row["evaluation"]
    # Paired comparisons and both matched bases are present.
    assert "all_arms_vs_B" in report["matched_tokens"]["paired_comparisons"]
    assert "D_vs_each_baseline" in report["paired_baseline_comparisons"]["matched_tokens"]
    assert report["matched_compute"]["per_seed"]
    assert report["matched_compute"]["paired_comparisons_D_vs_each_baseline"]
    assert set(report["matched_tokens"]["per_seed_metrics"]) == {"42", "43"}
    assert isinstance(report["screening_gate"]["qualified"], bool)
    assert report["screening_gate"]["comparison_arm"] == "D"
    assert report["screening_gate"]["strongest_matched_baseline_arm"] in ("A", "B", "C", "E", "F")

    # Partial workspace stops cleanly before audit evaluation, then resume completes.
    partial = tmp_path / "partial_benchmark"
    initialize_experiment(partial, **smoke_settings(seeds=(42,)))
    partial_protocol = load_protocol(partial)
    partial_bundle = build_dataset_bundle(partial_protocol, verify=True)
    stopped = run_experiment(partial, device="cpu", stop_after_training_arms=2)
    assert stopped["training_complete"] is False and stopped["evaluated"] is False
    assert not (partial / "training_frozen.json").exists()
    with pytest.raises(ArtifactIncompleteError):
        benchmark_module._evaluate_workspace(
            partial, partial_protocol, partial_bundle, torch.device("cpu"))
    resumed = resume_experiment(partial, device="cpu")
    assert resumed["training_complete"] and resumed["evaluated"]
    assert (partial / "report.json").exists()
    partial_report = json.loads((partial / "report.json").read_text(encoding="utf-8"))
    assert len(partial_report["per_seed"]["42"]) == 6
    # Tampered protocol or tokenizer is rejected on resume.
    protocol_path = partial / "protocol.json"
    original_protocol = protocol_path.read_text(encoding="utf-8")
    data = json.loads(original_protocol)
    data["max_steps"] = 999
    protocol_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        resume_experiment(partial, device="cpu")
    protocol_path.write_text(original_protocol, encoding="utf-8")
    tokenizer_path = partial / "tokenizer.json"
    original_tokenizer = tokenizer_path.read_text(encoding="utf-8")
    vocab = json.loads(original_tokenizer)
    vocab.pop(next(iter(vocab)))
    tokenizer_path.write_text(json.dumps(vocab), encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        resume_experiment(partial, device="cpu")
    tokenizer_path.write_text(original_tokenizer, encoding="utf-8")


def test_m4_workspace_budget_enforced(tmp_path):
    workspace = tmp_path / "budget_benchmark"
    settings = smoke_settings(seeds=(42,))
    settings["budget"] = ResourceBudget(max_parameter_tokens=1_600_000)
    initialize_experiment(workspace, **settings)
    with pytest.raises(BudgetExceededError) as excinfo:
        run_experiment(workspace, device="cpu")
    assert excinfo.value.kind == "parameter_tokens"
    assert not (workspace / "report.json").exists()
    budget_state = json.loads(
        (workspace / "budget_state.json").read_text(encoding="utf-8"))
    assert budget_state["parameter_tokens"] > 0
    assert budget_state["schema_version"] == "adaptive-neural-graph-m4-budget-state-v1"


def test_m4_cli_commands_are_available():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "seedcode.api.cli", "--help"],
        cwd=str(root), capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0
    for command in ("graph-init", "graph-run", "graph-resume", "graph-report"):
        assert command in completed.stdout
