import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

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
from seedcode.experiments.adaptive_graph.evaluation import (
    _greedy_generator, _summary_from_tasks, evaluate_corpus_split,
    suite_fingerprints, suite_tasks,
)
from seedcode.experiments.adaptive_graph.protocol import ARM_DEFINITIONS
from seedcode.neural_graph import (
    ArtifactCorruptionError, ArtifactIncompleteError, BudgetExceededError,
    GraphArtifactStore, GraphCodeModel, GraphValidationError, ResourceBudget,
    compute_manifest_sha256, state_dict_sha256,
)
from seedcode.neural_graph.budgets import forward_flops_proxy
from seedcode.neural_graph import persistence as persistence_module
from seedcode.models.transformer import TinyCodeModel


class _DummyEvalModel(nn.Module):
    def __init__(self, context_length=8, hidden_size=4, num_layers=2):
        super().__init__()
        self.config = SimpleNamespace(
            context_length=context_length, hidden_size=hidden_size,
            num_layers=num_layers)
        self.weight = nn.Parameter(torch.zeros(5))

    def forward(self, x):
        batch, length = x.shape
        logits = torch.zeros(batch, length, 3, device=x.device)
        logits[..., 1] = 10.0  # token id 1 is "a" in the tiny test tokenizer
        return logits, None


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
                "functional_accuracy", "functional_prompt_coverage", "unsupported_tasks",
                "paired_baseline_comparisons", "per_seed_paired_differences",
                "matched_tokens", "matched_compute", "aggregate", "screening_gate",
                "cost_accounting"):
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
            assert set(metrics["retention_defined"]) == {
                "development_functional", "audit_functional", "audit_composition",
                "audit_depth_three", "final_functional"}
            assert set(metrics["functional_prompt_coverage"]) == set(
                metrics["retention_defined"])
            assert set(metrics["unsupported_tasks"]) == set(metrics["retention_defined"])
            for suite in metrics["functional_prompt_coverage"]:
                coverage = metrics["functional_prompt_coverage"][suite]
                assert 0.0 <= coverage <= 1.0
                unsupported = metrics["unsupported_tasks"][suite]
                assert unsupported["count"] == len(unsupported["task_ids"])
                if unsupported["count"] == 0:
                    assert coverage == 1.0
                else:
                    assert 0.0 <= coverage < 1.0
                    assert all(isinstance(task_id, str) for task_id in unsupported["task_ids"])
            assert len(report["learning_curves"][seed][arm]) == protocol.max_steps + 1
    assert report["functional_prompt_coverage"]["42"]["A"]["audit_functional"] == 1.0
    assert report["unsupported_tasks"]["42"]["A"]["audit_functional"] == {
        "count": 0, "task_ids": []}
    assert any(
        report["unsupported_tasks"]["42"]["A"][suite]["count"] > 0
        for suite in ("audit_composition", "audit_depth_three"))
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
    # Paired comparisons, uncertainty and both matched bases are present.
    assert "all_arms_vs_B" in report["matched_tokens"]["paired_comparisons"]
    assert "D_vs_each_baseline" in report["paired_baseline_comparisons"]["matched_tokens"]
    assert "D_efficiency_vs_each_baseline" in report["matched_tokens"]["paired_comparisons"]
    assert "D_retention_vs_each_baseline" in report["matched_tokens"]["paired_comparisons"]
    assert report["matched_compute"]["per_seed"]
    assert report["matched_compute"]["paired_comparisons_D_vs_each_baseline"]
    assert report["matched_compute"]["max_compute_mismatch_tolerance"] == \
        protocol.matched_compute_max_mismatch_fraction
    assert report["matched_compute"]["threshold_fractions_of_min_arm_final_compute"] == \
        list(protocol.matched_compute_fractions)
    assert report["matched_compute"]["checkpoint_interval_eval_every"] == protocol.eval_every
    assert "mismatch_definition" in report["matched_compute"]
    for seed_metrics in report["matched_compute"]["per_seed"].values():
        for label, points in seed_metrics["points"].items():
            mismatch_info = seed_metrics["threshold_mismatches"][label]
            mismatches = [point["compute_mismatch_fraction"] for point in points.values()]
            assert mismatch_info["max_compute_mismatch_fraction"] == pytest.approx(max(mismatches))
            assert mismatch_info["max_compute_mismatch_tolerance"] == \
                protocol.matched_compute_max_mismatch_fraction
            assert mismatch_info["within_tolerance"] == (
                max(mismatches) <= protocol.matched_compute_max_mismatch_fraction + 1e-12)
            for point in points.values():
                assert "compute_mismatch_parameter_tokens" in point
                assert point["compute_mismatch_fraction"] >= 0
                assert point["within_tolerance"] == (
                    point["compute_mismatch_fraction"]
                    <= protocol.matched_compute_max_mismatch_fraction + 1e-12)
        assert seed_metrics["final_parameter_tokens_by_arm"]
    assert report["matched_compute"]["all_seeds_thresholds_within_tolerance"] == all(
        info["within_tolerance"]
        for seed_metrics in report["matched_compute"]["per_seed"].values()
        for info in seed_metrics["threshold_mismatches"].values())
    assert set(report["matched_tokens"]["per_seed_metrics"]) == {"42", "43"}
    for comparison in report["matched_tokens"]["paired_comparisons"]["D_vs_each_baseline"].values():
        assert set(comparison["per_seed"]) <= {"42", "43"}
        for key in ("std_gain", "standard_error_gain", "ci95_approx_normal",
                    "min_gain", "max_gain", "uncertainty_note"):
            assert key in comparison
        for seed_key, row in comparison["per_seed"].items():
            assert row["difference"] == pytest.approx(row["compare"] - row["baseline"])
    assert set(report["per_seed_paired_differences"]) == {
        "vs_strongest_accuracy_baseline", "vs_strongest_efficiency_baseline"}
    for section in report["per_seed_paired_differences"].values():
        for metric in ("final_validation_loss", "learning_efficiency",
                       "audit_pass_at_1", "audit_retention", "total_estimated_flops"):
            assert metric in section
            assert "per_seed" in section[metric]
            assert section[metric]["uncertainty_note"]
    # Arm C labeling and strongest accuracy/efficiency baselines.
    assert "conventional" in ARM_DEFINITIONS["C"]["name"]
    assert "NOT full SeedCode population evolution" in ARM_DEFINITIONS["C"]["description"]
    assert report["arms"]["C"] == ARM_DEFINITIONS["C"]
    gate = report["screening_gate"]
    baselines = [arm for arm in ARMS if arm != "D"]
    expected_accuracy_baseline = min(
        baselines, key=lambda arm: (
            report["aggregate"][arm]["mean_final_validation_loss"], arm))
    expected_efficiency_baseline = min(
        baselines, key=lambda arm: (
            -report["aggregate"][arm]["mean_learning_efficiency"], arm))
    assert gate["strongest_accuracy_baseline_arm"] == expected_accuracy_baseline
    assert gate["strongest_efficiency_baseline_arm"] == expected_efficiency_baseline
    assert gate["criteria"]["relative_improvement_detail"]["baseline_arm"] == \
        expected_efficiency_baseline
    assert gate["criteria"]["positive_paired_gain_detail"]["baseline_arm"] == \
        expected_efficiency_baseline
    assert gate["criteria"]["retention_detail"]["baseline_arm"] == expected_accuracy_baseline
    assert isinstance(gate["qualified"], bool)
    assert gate["comparison_arm"] == "D"
    assert gate["strongest_matched_baseline_arm"] == expected_accuracy_baseline
    # Undefined retention must never satisfy the knowledge-retention claim.
    undefined_retention = any(
        report["per_seed"][seed][arm]["retention"]["audit_functional"] is None
        for seed in ("42", "43") for arm in ARMS)
    if undefined_retention:
        assert gate["criteria"]["retention_no_regression"] is False
        assert "undefined" in gate["criteria"]["retention_detail"].get("reason", "")

    # Cost accounting consistency: every category and total reconciles exactly.
    for result_row in report["results"]:
        costs = result_row["costs"]
        training = costs["training"]
        selection = costs["checkpoint_selection"]
        saving = costs["checkpoint_saving"]
        evaluation = costs["evaluation"]
        search = costs["search"]
        total = costs["total"]
        assert total["wall_seconds"] == pytest.approx(
            training["wall_seconds"] + selection["wall_seconds"]
            + saving["wall_seconds"] + evaluation["wall_seconds"]
            + search["search_wall_seconds"], abs=1e-9, rel=1e-9)
        assert total["estimated_flops"] == pytest.approx(
            training["estimated_flops"] + selection["estimated_flops"]
            + evaluation["estimated_flops"] + search["search_estimated_flops"],
            rel=1e-9, abs=1e-9)
        assert total["tokens_charged"] == (
            training["input_tokens"] + selection["processed_tokens"]
            + evaluation["generated_tokens"] + evaluation["processed_tokens"])
        assert total["training_input_tokens"] == training["input_tokens"]
        assert total["selection_processed_tokens"] == selection["processed_tokens"]
        assert total["evaluation_generated_tokens"] == evaluation["generated_tokens"]
        assert total["evaluation_processed_tokens"] == evaluation["processed_tokens"]
        assert total["parameter_tokens"] == training["parameter_tokens"]
        assert evaluation["processed_tokens"] >= evaluation["generated_tokens"] > 0
        assert evaluation["context_pair_units"] > 0
        assert evaluation["forward_calls"] >= evaluation["generated_tokens"]
        assert evaluation["estimated_flops"] > 0
        assert saving["checkpoint_count"] == len(result_row["history"])
        assert selection["wall_seconds"] > 0
        assert selection["processed_tokens"] > 0
        assert selection["target_tokens"] > 0
        assert selection["context_pair_units"] > 0
    budget_usage = report["workspace_budget_usage"]
    assert budget_usage["tokens"] == sum(
        result_row["costs"]["total"]["tokens_charged"]
        for result_row in report["results"])
    assert budget_usage["parameter_tokens"] == pytest.approx(sum(
        result_row["costs"]["total"]["parameter_tokens"]
        for result_row in report["results"]))
    assert budget_usage["estimated_flops"] == pytest.approx(sum(
        result_row["costs"]["total"]["estimated_flops"]
        for result_row in report["results"]), rel=1e-9, abs=1e-6)
    assert budget_usage["wall_seconds"] == pytest.approx(sum(
        result_row["costs"]["total"]["wall_seconds"]
        for result_row in report["results"]), rel=1e-9, abs=1e-6)

    # Partial workspace stops cleanly before audit evaluation, then resume completes.
    partial = tmp_path / "partial_benchmark"
    partial_settings = smoke_settings(seeds=(42,))
    partial_settings["matched_compute_fractions"] = (1.0,)
    partial_settings["matched_compute_max_mismatch_fraction"] = 0.60
    initialize_experiment(partial, **partial_settings)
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
    assert partial_report["protocol"]["matched_compute_fractions"] == [1.0]
    assert partial_report["matched_compute"]["max_compute_mismatch_tolerance"] == 0.60
    assert partial_report["matched_compute"]["all_seeds_thresholds_within_tolerance"] is True
    assert partial_report["matched_compute"]["thresholds_within_tolerance"]["1.00"] is True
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


def test_m4_autoregressive_eval_processed_tokens_and_attention_flops():
    model = _DummyEvalModel(context_length=8, hidden_size=4, num_layers=2)
    tokenizer = CharTokenizer.from_text("a\n")
    generate, stats = _greedy_generator(model, tokenizer, max_tokens=3)
    completion = generate("aaaa")
    assert completion == "aaa"
    assert stats["calls"] == 1
    assert stats["generated_tokens"] == 3
    assert stats["processed_tokens"] == 4 + 5 + 6
    assert stats["processed_tokens"] != stats["generated_tokens"]
    assert stats["context_pair_units"] == 4 * 4 + 5 * 5 + 6 * 6
    assert stats["forward_calls"] == 3
    assert stats["unsupported_prompts"] == 0
    expected = 2 * 5 * 15 + 4 * 2 * 4 * 77
    assert forward_flops_proxy(model, 15, 77) == expected
    assert generate("aaaaaaaaa") is None
    assert stats["calls"] == 2 and stats["unsupported_prompts"] == 1
    assert stats["processed_tokens"] == 15 and stats["generated_tokens"] == 3

    x = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]])
    y = x.clone()
    corpus = evaluate_corpus_split(model, x, y)
    assert corpus["target_tokens"] == 8
    assert corpus["processed_tokens"] == 8
    assert corpus["context_pair_units"] == 2 * 4 * 4
    assert corpus["forward_calls"] == 1
    assert corpus["estimated_flops"] == pytest.approx(2 * 5 * 8 + 4 * 2 * 4 * 32)


def test_m4_retention_undefined_and_unsupported_task_reporting():
    model = _DummyEvalModel()
    stats = {
        "calls": 3, "generated_tokens": 4, "processed_tokens": 12,
        "context_pair_units": 30, "forward_calls": 4, "unsupported_prompts": 1,
    }
    unsupported_row = {
        "id": "t3", "skill": "arithmetic", "passed": False, "syntax_valid": False,
        "cases_passed": 0, "cases_total": 1, "status": "unsupported_prompt",
    }
    failed_rows = [
        {"id": "t1", "skill": "arithmetic", "passed": False, "syntax_valid": False,
         "cases_passed": 0, "cases_total": 1, "status": "wrong_answer"},
        {"id": "t2", "skill": "arithmetic", "passed": False, "syntax_valid": False,
         "cases_passed": 0, "cases_total": 1, "status": "wrong_answer"},
        unsupported_row,
    ]
    summary = _summary_from_tasks(failed_rows, "suite", [], stats, model)
    assert summary["retention"] is None
    assert summary["retention_defined"] is False
    assert summary["reference_solved"] == 0
    assert summary["selected_solved"] == 0
    assert summary["unsupported_task_count"] == 1
    assert summary["unsupported_task_ids"] == ["t3"]
    assert summary["prompt_coverage"] == pytest.approx(2 / 3)
    assert summary["processed_tokens"] == 12
    assert summary["estimated_flops"] == forward_flops_proxy(model, 12, 30)

    passing_rows = [
        {**failed_rows[0], "passed": True, "cases_passed": 1, "status": "pass"},
        failed_rows[1],
    ]
    summary_undefined = _summary_from_tasks(passing_rows, "suite", [], stats, model)
    assert summary_undefined["retention"] is None
    assert summary_undefined["retention_defined"] is False
    assert summary_undefined["reference_solved"] == 0
    assert summary_undefined["selected_solved"] == 1

    summary_lost = _summary_from_tasks(failed_rows, "suite", ["t1"], stats, model)
    assert summary_lost["retention"] == 0.0
    assert summary_lost["retention_defined"] is True
    assert summary_lost["reference_solved"] == 1

    summary_kept = _summary_from_tasks(passing_rows, "suite", ["t1"], stats, model)
    assert summary_kept["retention"] == 1.0
    assert summary_kept["retention_defined"] is True


def test_m4_protocol_matched_compute_tolerance_and_point_selection():
    protocol = create_protocol(**smoke_settings(seeds=(42,)))
    assert protocol.matched_compute_max_mismatch_fraction == 0.10
    assert protocol.matched_compute_fractions == (0.2, 0.4, 0.6, 0.8, 1.0)
    custom = create_protocol(**{
        **smoke_settings(seeds=(42,)),
        "matched_compute_fractions": (0.5, 1.0),
        "matched_compute_max_mismatch_fraction": 0.05,
    })
    assert custom.matched_compute_fractions == (0.5, 1.0)
    assert custom.matched_compute_max_mismatch_fraction == 0.05
    with pytest.raises(ValueError):
        create_protocol(**{**smoke_settings(), "matched_compute_fractions": (0.0, 1.0)})
    with pytest.raises(ValueError):
        create_protocol(**{**smoke_settings(), "matched_compute_fractions": (0.5, 0.5)})
    with pytest.raises(ValueError):
        create_protocol(
            **{**smoke_settings(), "matched_compute_max_mismatch_fraction": 1.5})
    history = [
        {"step": 0, "parameter_tokens": 0.0},
        {"step": 1, "parameter_tokens": 100.0},
        {"step": 2, "parameter_tokens": 200.0},
    ]
    assert benchmark_module._nearest_compute_point(history, 90.0)["step"] == 1
    assert benchmark_module._nearest_compute_point(history, 10.0)["step"] == 0
    assert benchmark_module._nearest_compute_point(history, 150.0)["step"] == 1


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
