import json
from pathlib import Path

import pytest
import torch

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41 import (
    M41_ARMS, TASK_FAMILIES, build_m41_data, build_m41_report,
    choose_targeted_adapter_edge, conventional_grow_transformer,
    create_m41_protocol, create_m41_initial_model, evaluate_split_exact,
    grow_graph_identity, grow_graph_targeted_adapter, initialize_m41_workspace,
    run_m41_arm, run_m41_experiment, run_m41_workspace, save_m41_protocol,
    load_m41_protocol,
)
from seedcode.experiments.adaptive_graph.m41 import runner as m41_runner
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import GraphCodeModel
from seedcode.neural_graph.budgets import ResourceBudget
from seedcode.neural_graph.morphism import state_dict_sha256
from seedcode.training.trainer import set_seed


def tiny_protocol_settings(**overrides):
    settings = dict(
        seeds=(5,),
        max_difficulty=1,
        train_examples_per_level=2,
        development_examples_per_level=1,
        audit_examples_per_level=1,
        final_examples_per_level=1,
        data_seed=9101,
        development_seed=9102,
        audit_seed=9103,
        final_seed=9104,
        context_length=128,
        batch_size=2,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        max_steps=2,
        eval_every=1,
        mastery_threshold=0.80,
        retention_floor=0.50,
        plateau_patience=1,
        plateau_min_improvement=0.01,
        scheduled_growth_steps=(1,),
        adapter_width=4,
        max_growth_events=1,
        functional_max_tokens=4,
        budget=ResourceBudget(
            max_parameter_tokens=50_000_000,
            max_estimated_flops=500_000_000,
            max_wall_seconds=120.0),
        device="cpu",
    )
    settings.update(overrides)
    return settings


def test_m41_tasks_families_disjoint_splits_and_tokenizer():
    protocol = create_m41_protocol(**tiny_protocol_settings())
    data = build_m41_data(protocol)
    assert set(data.tasks) == {"train", "development", "audit", "final"}
    assert len(data.tokenizer.char2idx) > 10
    seen_prompts = set()
    for split in ("train", "development", "audit", "final"):
        assert set(data.tasks[split]) == set(TASK_FAMILIES)
        for family in TASK_FAMILIES:
            assert 1 in data.tasks[split][family]
            for task in data.tasks[split][family][1]:
                assert task.prompt not in seen_prompts
                seen_prompts.add(task.prompt)
                assert data.tokenizer.unk_id not in data.tokenizer.encode(
                    task.prompt + task.answer)
                encoded = data.encoded[split][family][1][0]
                assert encoded.x.shape == (protocol.context_length,)
                assert encoded.y.shape == (protocol.context_length,)
                assert (encoded.y[:encoded.answer_start - 1] == -100).all()
                assert (encoded.y[encoded.answer_start - 1] != -100).any()
    # Repeat construction is deterministic.
    data2 = build_m41_data(protocol)
    assert data.dataset_sha256 == data2.dataset_sha256
    assert data.split_sha256 == data2.split_sha256
    assert data.tokenizer_sha256 == data2.tokenizer_sha256


def test_m41_protocol_freeze_and_tamper(tmp_path):
    protocol = create_m41_protocol(**tiny_protocol_settings())
    assert len(protocol.protocol_sha256) == 64
    path = tmp_path / "m41_protocol.json"
    save_m41_protocol(protocol, path)
    loaded = load_m41_protocol(path)
    assert loaded == protocol
    data = json.loads(path.read_text(encoding="utf-8"))
    data["max_steps"] = 99
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_m41_protocol(path)
    with pytest.raises(ValueError):
        create_m41_protocol(**tiny_protocol_settings(
            data_seed=9102, development_seed=9102))
    with pytest.raises(ValueError):
        create_m41_protocol(**tiny_protocol_settings(
            scheduled_growth_steps=(0,)))


def test_m41_progressive_curriculum_mastery_and_diagnostics(monkeypatch):
    protocol = create_m41_protocol(**{
        **tiny_protocol_settings(),
        "max_difficulty": 2,
        "max_steps": 4,
        "eval_every": 1,
        "scheduled_growth_steps": (2,),
    })
    data = build_m41_data(protocol)

    def fake_exact(model, tokenizer, data_obj, split, proto, **kwargs):
        levels = kwargs.get("active_levels") or {
            family: proto.max_difficulty for family in TASK_FAMILIES}
        accuracy = {
            family: {level: 0.9 for level in range(1, levels[family] + 1)}
            for family in TASK_FAMILIES
        }
        counts = {
            family: {
                level: {"total": 1, "correct": 1,
                        "categories": {"correct": 1},
                        "average_edit_distance": 0.0}
                for level in range(1, levels[family] + 1)
            } for family in TASK_FAMILIES
        }
        return {"overall_accuracy": 0.9, "correct": 1, "total": 1,
                "accuracy_by_family_level": accuracy,
                "counts_by_family_level": counts,
                "failure_examples": [], "generated_tokens": 0,
                "processed_tokens": 0}

    def fake_loss(model, encoded_by_family, device=None):
        return {"loss": 0.1, "token_accuracy": 0.9, "target_tokens": 10}

    monkeypatch.setattr(m41_runner, "evaluate_split_exact", fake_exact)
    monkeypatch.setattr(m41_runner, "evaluate_split_loss", fake_loss)
    result = run_m41_arm(protocol, data, 5, "fixed_arch", "cpu")
    assert len(result["mastery_events"]) == len(TASK_FAMILIES) * 2
    assert len(result["progression_events"]) == len(TASK_FAMILIES)
    for family in TASK_FAMILIES:
        assert result["compute_to_mastery"][family]["1"] is not None
        assert result["compute_to_mastery"][family]["2"] is not None
    assert result["retention"]["audit"] == 1.0
    assert all(result["retention"][split] is not None
               for split in ("development", "audit", "final"))
    # Diagnostics fields exist at each history checkpoint.
    for entry in result["history"]:
        assert "gradient_stats" in entry
        assert entry["gradient_stats"]["nonfinite_count"] == 0
        assert "development_accuracy_by_family_level" in entry
        assert "development_counts" in entry
    assert result["generalization_gaps"]["train_minus_development_accuracy"] == pytest.approx(0.0)
    assert result["parameter_efficiency"]["mastered_family_levels"] == 10


def test_m41_growth_policies_and_conventional_parity():
    protocol = create_m41_protocol(**tiny_protocol_settings())
    data = build_m41_data(protocol)
    set_seed(7)
    cfg = ModelConfig(vocab_size=data.tokenizer.vocab_size, context_length=protocol.context_length,
                      hidden_size=protocol.hidden_size, num_layers=protocol.num_layers,
                      num_heads=protocol.num_heads, dropout=0.0)
    tiny = TinyCodeModel(cfg)
    x = torch.randint(0, data.tokenizer.vocab_size, (2, 16))
    tiny.eval()
    with torch.no_grad():
        base_logits, _ = tiny(x)

    conventional = conventional_grow_transformer(tiny, seed=13)
    assert isinstance(conventional, TinyCodeModel)
    assert not hasattr(conventional, "graph")
    assert len(conventional.blocks) == len(tiny.blocks) + 1
    assert conventional.param_count() > tiny.param_count()
    new_block = conventional.blocks[-1]
    assert torch.count_nonzero(new_block.attn.proj.weight) == 0
    assert torch.count_nonzero(new_block.mlp[2].weight) == 0
    conventional.eval()
    with torch.no_grad():
        grown_logits, _ = conventional(x)
    assert torch.allclose(grown_logits, base_logits, atol=1e-6, rtol=1e-5)
    assert conventional.head.weight is conventional.tok_emb.weight
    for key, tensor in tiny.state_dict().items():
        assert torch.equal(conventional.state_dict()[key], tensor)

    graph = GraphCodeModel.from_transformer(tiny)
    graph_child, record = grow_graph_identity(graph, seed=13)
    graph_child.eval()
    with torch.no_grad():
        graph_logits, _ = graph_child(x)
    assert torch.allclose(graph_logits, base_logits, atol=1e-6, rtol=1e-5)
    assert graph_child.param_count() == conventional.param_count()
    assert graph_child.head.weight is graph_child.tok_emb.weight
    assert state_dict_sha256(graph) == state_dict_sha256(
        GraphCodeModel.from_transformer(tiny))

    # Targeted adapter chooses the edge after the highest-gradient node.
    stats = {}
    for node_id in graph.node_modules:
        stats[node_id] = 10.0 if node_id == "block_0" else 1.0
    edge = choose_targeted_adapter_edge(graph, stats)
    assert edge.source == "block_0"
    targeted, adapter_record, chosen_edge = grow_graph_targeted_adapter(
        graph, stats, width=4, seed=3)
    assert chosen_edge == edge.id
    assert adapter_record.operation == "add_residual_adapter"
    assert targeted.param_count() > graph.param_count()


def test_m41_smoke_all_arms_cpu_and_budget_stop():
    protocol = create_m41_protocol(**tiny_protocol_settings())
    report = run_m41_experiment(protocol, device="cpu")
    assert len(report["results"]) == 6 * len(protocol.seeds)
    assert set(report["aggregate"]) == set(M41_ARMS)
    assert set(report["comparisons"]) == {
        "optimizer_migration_effect_fixed_migration_vs_fixed_arch",
        "structural_growth_effect_scheduled_graph_vs_fixed_migration",
        "graph_representation_effect_scheduled_graph_vs_conventional",
        "plateau_growth_vs_fixed_migration",
        "targeted_adapter_vs_fixed_migration",
    }
    for arm in M41_ARMS:
        result = next(r for r in report["results"] if r["arm"] == arm and r["seed"] == 5)
        assert result["schema_version"] == "adaptive-neural-graph-m4.1-result-v1"
        if arm == "fixed_arch":
            assert result["model_type"] == "transformer"
            assert result["final_params"] == result["history"][0]["params"]
        if arm == "fixed_migration":
            assert result["model_type"] == "transformer"
            assert any(e["operation"] == "optimizer_rebuild_migrate"
                       for e in result["growth_events"])
            assert result["final_params"] == result["history"][0]["params"]
        if arm == "scheduled_graph":
            assert result["model_type"] == "graph"
            assert result["final_params"] > result["history"][0]["params"]
            assert any(e["operation"] == "insert_identity_block"
                       for e in result["growth_events"])
        if arm in ("plateau_graph", "targeted_adapter_graph"):
            assert result["model_type"] == "graph"
        if arm == "scheduled_conventional":
            assert result["model_type"] == "transformer"
            assert result["final_params"] > result["history"][0]["params"]
            assert any(e["operation"] == "conventional_insert_identity_block"
                       for e in result["growth_events"])
        assert all(entry["gradient_stats"]["nonfinite_count"] == 0
                   for entry in result["history"])
        assert "development_final" in result and "audit_final" in result and "final_final" in result
    assert "conclusion" in report["calibration"]
    # Budget stop occurs before max_steps.
    budget_protocol = create_m41_protocol(**{
        **tiny_protocol_settings(),
        "max_steps": 10,
        "eval_every": 1,
        "scheduled_growth_steps": (2,),
        "budget": ResourceBudget(
            max_parameter_tokens=100_000,
            max_estimated_flops=500_000_000,
            max_wall_seconds=120.0),
    })
    budget_data = build_m41_data(budget_protocol)
    stopped = run_m41_arm(budget_protocol, budget_data, 5, "fixed_arch", "cpu")
    assert stopped["stop_reason"] == "budget"
    assert stopped["steps"] < budget_protocol.max_steps
    assert stopped["costs"]["parameter_tokens"] >= 100_000


def test_m41_plateau_and_targeted_growth_trigger(monkeypatch):
    protocol = create_m41_protocol(**{
        **tiny_protocol_settings(),
        "plateau_patience": 1,
        "max_steps": 3,
        "eval_every": 1,
        "scheduled_growth_steps": (1,),
        "max_growth_events": 1,
    })
    data = build_m41_data(protocol)

    def fake_exact(model, tokenizer, data_obj, split, proto, **kwargs):
        levels = kwargs.get("active_levels") or {
            family: proto.max_difficulty for family in TASK_FAMILIES}
        accuracy = {
            family: {level: 0.0 for level in range(1, levels[family] + 1)}
            for family in TASK_FAMILIES
        }
        counts = {
            family: {
                level: {"total": 1, "correct": 0,
                        "categories": {"wrong_value": 1},
                        "average_edit_distance": 1.0}
                for level in range(1, levels[family] + 1)
            } for family in TASK_FAMILIES
        }
        return {"overall_accuracy": 0.0, "correct": 0, "total": 1,
                "accuracy_by_family_level": accuracy,
                "counts_by_family_level": counts,
                "failure_examples": [], "generated_tokens": 0,
                "processed_tokens": 0}

    def fake_loss(model, encoded_by_family, device=None):
        return {"loss": 4.0, "token_accuracy": 0.0, "target_tokens": 10}

    monkeypatch.setattr(m41_runner, "evaluate_split_exact", fake_exact)
    monkeypatch.setattr(m41_runner, "evaluate_split_loss", fake_loss)
    plateau = run_m41_arm(protocol, data, 5, "plateau_graph", "cpu")
    assert any(e["operation"] == "insert_identity_block"
               and e["reason"] == "plateau" for e in plateau["growth_events"])
    targeted = run_m41_arm(protocol, data, 5, "targeted_adapter_graph", "cpu")
    assert any(e["operation"] == "add_residual_adapter"
               and e["reason"] == "plateau" for e in targeted["growth_events"])
    assert targeted["growth_events"][0]["parameter_delta"] > 0
    assert plateau["mastery_events"] == {}
    assert plateau["retention"]["audit"] is None


def test_m41_workspace_freezes_before_audit_and_reconciles_costs(tmp_path, monkeypatch):
    workspace = tmp_path / "m41_workspace"
    protocol = create_m41_protocol(**tiny_protocol_settings())
    init = initialize_m41_workspace(workspace, **tiny_protocol_settings())
    assert init["protocol_sha256"] == protocol.protocol_sha256
    assert (workspace / "protocol.json").exists()
    assert (workspace / "tokenizer.json").exists()
    assert not (workspace / "runs").exists()
    original_final_eval = m41_runner._final_evaluate_model
    seen_frozen = []

    def wrapped_final_eval(model, data, proto, device):
        seen_frozen.append((workspace / "training_frozen.json").exists())
        return original_final_eval(model, data, proto, device)

    monkeypatch.setattr(m41_runner, "_final_evaluate_model", wrapped_final_eval)
    report = run_m41_workspace(workspace, device="cpu")
    assert seen_frozen and all(seen_frozen)
    frozen = json.loads((workspace / "training_frozen.json").read_text(encoding="utf-8"))
    assert frozen["protocol_sha256"] == protocol.protocol_sha256
    assert frozen["frozen_before_audit"] is True
    assert len(frozen["runs"]) == len(protocol.seeds) * len(M41_ARMS)
    assert (workspace / "report.json").exists() and (workspace / "results.json").exists()
    assert len(report["results"]) == len(protocol.seeds) * len(M41_ARMS)
    for result in report["results"]:
        assert result["finalized"] is True
        assert result["checkpoint"] is not None
        checkpoint_path = Path(result["checkpoint"]["path"])
        assert checkpoint_path.exists()
        costs = result["costs"]
        total = costs["total"]
        assert total["wall_seconds"] == pytest.approx(
            costs["training"]["wall_seconds"]
            + costs["selection_evaluation"]["wall_seconds"]
            + costs["final_evaluation"]["wall_seconds"], rel=1e-9, abs=1e-9)
        assert total["estimated_flops"] == pytest.approx(
            costs["training"]["estimated_flops"]
            + costs["selection_evaluation"]["estimated_flops"]
            + costs["final_evaluation"]["estimated_flops"], rel=1e-9, abs=1e-6)
        assert costs["selection_evaluation"]["processed_tokens"] > 0
        assert costs["final_evaluation"]["processed_tokens"] > 0
        assert costs["final_evaluation"]["estimated_flops"] > 0
        assert total["parameter_tokens"] == costs["training"]["parameter_tokens"]
        assert total["input_tokens"] == costs["training"]["input_tokens"]
        assert result["development_final"]["overall_accuracy"] is not None
        assert result["audit_final"]["overall_accuracy"] is not None
        assert result["final_final"]["overall_accuracy"] is not None
        assert result["generalization_gaps"]
        assert result["parameter_efficiency"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_m41_smoke_all_arms_cuda():
    protocol = create_m41_protocol(**tiny_protocol_settings(device="cuda"))
    report = run_m41_experiment(protocol, device="cuda")
    assert len(report["results"]) == len(M41_ARMS)
    result = next(r for r in report["results"] if r["arm"] == "scheduled_graph")
    assert result["costs"]["peak_device_memory_mb"] >= 0
