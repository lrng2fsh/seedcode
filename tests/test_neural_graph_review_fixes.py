import json
import shutil

import pytest
import torch

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import (
    ArtifactCorruptionError, ArtifactError, ArtifactIncompleteError,
    BudgetExceededError, GraphArtifactStore, GraphCodeModel, GraphIntervalTrainer,
    GraphTrainingConfig, GraphValidationError, ResourceBudget, ResourceMonitor,
    apply_morphism, apply_morphism_plan, apply_random_growth, insert_identity_block,
    load_artifact, state_dict_sha256,
)
from seedcode.neural_graph import interval_trainer as interval_module
from seedcode.neural_graph import persistence as persistence_module


def make_parent(seed=2001):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=32, context_length=12, hidden_size=16, num_layers=2,
                      num_heads=2, dropout=0.0)
    return TinyCodeModel(cfg)


def make_batches(seed=2002, B=2, T=6, V=32):
    torch.manual_seed(seed)
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))
    return [(x, y), (y, x)]


def first_edge(model_or_graph, *, source=None, target=None):
    graph = model_or_graph.graph if hasattr(model_or_graph, "graph") else model_or_graph
    matches = [edge for edge in graph.edges
               if (source is None or edge.source == source)
               and (target is None or edge.target == target)]
    assert matches
    return matches[0]


def optimizer_snapshot(trainer):
    state = trainer.optimizer.state_dict()
    return {
        "param_groups": json.loads(json.dumps([
            {key: value for key, value in group.items() if key != "params"}
            for group in state["param_groups"]
        ])),
        "state": {
            int(index): {
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in entry.items()
            }
            for index, entry in state["state"].items()
        },
    }


def assert_optimizer_equal(before, after):
    assert before["state"].keys() == after["state"].keys()
    for index in before["state"]:
        for key, value in before["state"][index].items():
            other = after["state"][index][key]
            if torch.is_tensor(value):
                assert torch.equal(value, other)
            else:
                assert value == other
    assert len(before["param_groups"]) == len(after["param_groups"])
    for left, right in zip(before["param_groups"], after["param_groups"]):
        assert left == right


def test_transactional_multi_op_failure_preserves_trainer_and_artifact_state(tmp_path):
    parent = make_parent()
    model = GraphCodeModel.from_transformer(parent)
    batches = make_batches()
    edge = first_edge(model, source="input")
    schedule = {2: (
        {"operation": "insert_identity_block", "edge_id": edge.id, "seed": 11},
        {"operation": "insert_identity_block", "edge_id": "missing_edge", "seed": 12},
    )}
    config = GraphTrainingConfig(
        total_steps=4, interval_steps=2, seed=9, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split", growth_schedule=schedule)
    store = GraphArtifactStore(tmp_path / "store")
    trainer = GraphIntervalTrainer(model, batches, config, artifact_store=store)
    trainer.train(1)
    trainer._step()  # reach boundary 2 without triggering boundary handling
    initial_versions = store.list_versions()
    initial_active = store.active_version()
    before_model = trainer.model
    before_hash = state_dict_sha256(trainer.model)
    before_optimizer = optimizer_snapshot(trainer)
    before_records = list(trainer.growth_records)
    before_history = list(trainer.boundary_history)
    before_boundaries = set(trainer.processed_boundaries)
    before_losses = list(trainer.losses)
    before_lr = list(trainer.lr_history)
    before_rng = torch.get_rng_state().clone()

    with pytest.raises(GraphValidationError):
        trainer._maybe_handle_boundary()

    assert trainer.model is before_model
    assert state_dict_sha256(trainer.model) == before_hash
    assert_optimizer_equal(before_optimizer, optimizer_snapshot(trainer))
    assert trainer.growth_records == before_records
    assert trainer.boundary_history == before_history
    assert trainer.processed_boundaries == before_boundaries
    assert trainer.global_step == 2 and trainer.data_position == 2
    assert trainer.losses == before_losses
    assert trainer.lr_history == before_lr
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert store.active_version() == initial_active
    assert store.list_versions() == initial_versions
    assert trainer.model.config.num_layers == 2

    # Standalone multi-operation plan is also transactional on parent.
    plan = [
        {"operation": "insert_identity_block", "edge_id": edge.id, "seed": 1},
        {"operation": "insert_identity_block", "edge_id": "missing_edge", "seed": 2},
    ]
    with pytest.raises(GraphValidationError):
        apply_morphism_plan(model, plan)
    assert state_dict_sha256(model) == before_hash


def test_checkpoint_fingerprints_persisted_and_verified(tmp_path):
    model = GraphCodeModel.from_transformer(make_parent(seed=2003))
    batches = make_batches(seed=2004)
    config = GraphTrainingConfig(
        total_steps=2, interval_steps=1, seed=4, tokenizer_sha256="tok-fp",
        dataset_sha256="dataset-fp", split_sha256="split-fp")
    trainer = GraphIntervalTrainer(model, batches, config)
    trainer.train(1)
    checkpoint = tmp_path / "checkpoint"
    manifest = trainer.save_checkpoint(checkpoint)
    expected_fps = {
        "dataset": "dataset-fp", "tokenizer": "tok-fp", "split": "split-fp",
        "batch_source": trainer.fingerprints()["batch_source"],
    }
    assert manifest["fingerprints"] == expected_fps
    loaded = GraphIntervalTrainer.load_checkpoint(
        checkpoint, batches, device="cpu", expected_fingerprints=expected_fps)
    assert loaded.fingerprints() == expected_fps
    assert loaded.global_step == 1

    # Different batch-source contents are rejected.
    changed_batches = [(batches[0][0], batches[0][1] + 1), batches[1]]
    with pytest.raises(ValueError, match="fingerprint"):
        GraphIntervalTrainer.load_checkpoint(checkpoint, changed_batches, device="cpu")

    # Each persisted external fingerprint must match on resume.
    for key in ("dataset", "tokenizer", "split", "batch_source"):
        bad = dict(expected_fps)
        bad[key] = "wrong-" + key
        with pytest.raises(ValueError, match="fingerprint"):
            GraphIntervalTrainer.load_checkpoint(
                checkpoint, batches, device="cpu", expected_fingerprints=bad)

    # Tampered config/fingerprint consistency is rejected before loading.
    state_path = checkpoint / "versions" / manifest["checkpoint_version_id"] / "trainer_state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    state["fingerprints"]["dataset"] = "tampered"
    tampered_state = tmp_path / "tampered_state.pt"
    torch.save(state, tampered_state)
    with pytest.raises(ValueError, match="fingerprint"):
        loaded.load_state_dict(state)


def test_checkpoint_crash_recovery_immutable_versions_atomic_pointer(tmp_path, monkeypatch):
    model = GraphCodeModel.from_transformer(make_parent(seed=2005))
    batches = make_batches(seed=2006)
    config = GraphTrainingConfig(
        total_steps=4, interval_steps=2, seed=6, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split")
    trainer = GraphIntervalTrainer(model, batches, config)
    root = tmp_path / "trainer_ckpt"
    trainer.train(1)
    m1 = trainer.save_checkpoint(root)
    assert (root / "active.json").exists()
    v1_state_path = root / "versions" / m1["checkpoint_version_id"] / "trainer_state.pt"
    v1_bytes = v1_state_path.read_bytes()
    trainer.train(1)  # reaches boundary 2 and processes it
    m2 = trainer.save_checkpoint(root)
    assert m2["checkpoint_version_id"] != m1["checkpoint_version_id"]
    assert trainer.load_checkpoint(root, batches, device="cpu").global_step == 2
    # Previous immutable version is untouched.
    assert v1_state_path.read_bytes() == v1_bytes

    # Simulate crash after version publish but before active pointer update.
    trainer.train(1)
    original_pointer_writer = interval_module._write_checkpoint_pointer
    monkeypatch.setattr(interval_module, "_write_checkpoint_pointer",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError, match="crash"):
        trainer.save_checkpoint(root)
    # Active pointer still points at m2 (step 2), even though step-3 version exists.
    active_loaded = GraphIntervalTrainer.load_checkpoint(root, batches, device="cpu")
    assert active_loaded.global_step == 2
    monkeypatch.setattr(interval_module, "_write_checkpoint_pointer", original_pointer_writer)
    recovered = interval_module.recover_trainer_checkpoint(root)
    assert recovered["global_step"] == 3
    restored = GraphIntervalTrainer.load_checkpoint(root, batches, device="cpu")
    assert restored.global_step == 3

    # Missing or corrupt pointer requires explicit recovery.
    (root / "active.json").unlink()
    with pytest.raises(ArtifactIncompleteError):
        GraphIntervalTrainer.load_checkpoint(root, batches, device="cpu")
    recovered_again = GraphIntervalTrainer.load_checkpoint(
        root, batches, device="cpu", recover=True)
    assert recovered_again.global_step == 3
    (root / "active.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        GraphIntervalTrainer.load_checkpoint(root, batches, device="cpu")
    recovered_corrupt = GraphIntervalTrainer.load_checkpoint(
        root, batches, device="cpu", recover=True)
    assert recovered_corrupt.global_step == 3

    # Interrupted file write never promotes a version or changes pointer.
    trainer.train(1)
    active_before = json.loads((root / "active.json").read_text(encoding="utf-8"))
    versions_before = sorted(p.name for p in (root / "versions").iterdir())
    monkeypatch.setattr(
        persistence_module, "_save_safetensors_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("disk interruption")))
    with pytest.raises(RuntimeError, match="disk interruption"):
        trainer.save_checkpoint(root)
    assert json.loads((root / "active.json").read_text(encoding="utf-8")) == active_before
    assert sorted(p.name for p in (root / "versions").iterdir()) == versions_before


def test_artifact_lineage_verifies_parent_manifest_graph_and_tensor_hashes(tmp_path):
    model1 = GraphCodeModel.from_transformer(make_parent(seed=2007))
    store = GraphArtifactStore(tmp_path / "store")
    manifest1 = store.commit(model1, tokenizer_sha256="tok", seed=1,
                             implementation_commit="test", version_id="v1")
    model2, record2 = insert_identity_block(model1, first_edge(model1).id, seed=3)
    manifest2 = store.commit(model2, tokenizer_sha256="tok", seed=2,
                             mutation=record2, implementation_commit="test",
                             version_id="v2")
    assert manifest2["parent_version"] == "v1"
    chain = store.verify_lineage("v2")
    assert [item["version_id"] for item in chain] == ["v1", "v2"]
    assert store.verify("v2")["manifest_sha256"] == manifest2["manifest_sha256"]
    assert store.load("v2")[1]["manifest_sha256"] == manifest2["manifest_sha256"]

    # Bad parent overrides or mutation parent hashes are rejected at commit time.
    model3, record3 = insert_identity_block(model2, first_edge(model2, target="output").id, seed=4)
    with pytest.raises(ArtifactError, match="Parent"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="v2",
                     parent_graph_sha256="bad", implementation_commit="test")
    with pytest.raises(ArtifactError, match="Parent"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="v2",
                     parent_checkpoint_sha256="bad", implementation_commit="test")
    with pytest.raises(ArtifactError, match="Parent"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="v2",
                     parent_manifest_sha256="bad", implementation_commit="test")
    bad_record = record3.to_dict()
    bad_record["parent_graph_sha256"] = "bad"
    with pytest.raises(ArtifactError, match="Mutation parent graph"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="v2",
                     mutation=bad_record, implementation_commit="test")
    bad_tensor_record = record3.to_dict()
    bad_tensor_record["parent_checkpoint_sha256"] = "bad"
    with pytest.raises(ArtifactError, match="Mutation parent tensor"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="v2",
                     mutation=bad_tensor_record, implementation_commit="test")
    with pytest.raises(ArtifactIncompleteError):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version="missing",
                     implementation_commit="test")
    with pytest.raises(ArtifactError, match="Root"):
        store.commit(model3, tokenizer_sha256="tok", seed=3, parent_version=None,
                     parent_graph_sha256="bad", implementation_commit="test")

    # Tampering with ancestor tensor content is caught throughout the lineage.
    weights_path = store.version_path("v1") / "weights.safetensors"
    data = bytearray(weights_path.read_bytes())
    data[-1] ^= 0xFF
    weights_path.write_bytes(bytes(data))
    with pytest.raises(ArtifactCorruptionError):
        store.verify_lineage("v2")
    with pytest.raises(ArtifactCorruptionError):
        store.load("v2")
    with pytest.raises(ArtifactCorruptionError):
        store.load()  # active is v2

    # Tampering with a parent hash link in the child manifest is also caught.
    store2 = GraphArtifactStore(tmp_path / "store2")
    store2.commit(model1, tokenizer_sha256="tok", seed=1,
                  implementation_commit="test", version_id="v1")
    store2.commit(model2, tokenizer_sha256="tok", seed=2, mutation=record2,
                  implementation_commit="test", version_id="v2")
    v2_manifest_path = store2.version_path("v2") / "manifest.json"
    manifest = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
    manifest["parent_checkpoint_sha256"] = "f" * 64
    from seedcode.neural_graph import compute_manifest_sha256
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    v2_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    store2._write_pointer(manifest)
    with pytest.raises(ArtifactCorruptionError):
        store2.verify_lineage("v2")


def test_training_boundary_persistence_integrates_artifact_store(tmp_path):
    model = GraphCodeModel.from_transformer(make_parent(seed=2008))
    batches = make_batches(seed=2009)
    edge1 = first_edge(model, source="input")
    edge2 = first_edge(model, target="output")
    schedule = {
        2: ({"operation": "insert_identity_block", "edge_id": edge1.id, "seed": 21},),
        4: ({"operation": "add_residual_adapter", "edge_id": edge2.id,
             "width": 4, "seed": 22},),
    }
    config = GraphTrainingConfig(
        total_steps=5, interval_steps=2, seed=10, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split", growth_schedule=schedule)
    store = GraphArtifactStore(tmp_path / "store")
    trainer = GraphIntervalTrainer(model, batches, config, artifact_store=store)
    initial_active = store.active_version()
    assert initial_active is not None
    assert store.verify_lineage(initial_active)[-1]["graph_sha256"] == model.graph.sha256
    assert store.verify_lineage(initial_active)[-1]["tensor_sha256"] == state_dict_sha256(model)

    trainer.train(2)
    entry2 = trainer.boundary_history[-1]
    assert entry2["boundary"] == 2
    assert len(entry2["artifact_versions"]) == 1  # grown child; parent pre-snapshot precedes it
    assert store.active_version() == entry2["artifact_version"]
    active_model, active_manifest = store.load()
    assert state_dict_sha256(active_model) == state_dict_sha256(trainer.model)
    assert active_manifest["graph_sha256"] == trainer.model.graph.sha256
    assert active_manifest["tensor_sha256"] == state_dict_sha256(trainer.model)
    assert active_manifest["mutation"]["scope"] == "model"
    assert active_manifest["mutation"]["weight_preserving_initialization"] is True
    chain = store.verify_lineage(store.active_version())
    assert len(chain) == 3  # initial -> pre-boundary snapshot -> grown child
    assert [item["parent_version"] for item in chain] == [None, initial_active, chain[1]["version_id"]]
    child_before_boundary4 = store.active_version()

    trainer.train(3)  # reaches boundary 4 and final step 5
    assert trainer.global_step == 5
    assert len(trainer.boundary_history) == 2
    chain2 = store.verify_lineage(store.active_version())
    assert len(chain2) == 5
    loaded, manifest = store.load()
    assert state_dict_sha256(loaded) == trainer.boundary_history[-1]["model_state_sha256"]
    assert manifest["graph_sha256"] == trainer.boundary_history[-1]["model_graph_sha256"]
    # Rollback to the earlier boundary snapshot remains available and verified.
    rolled = store.activate(child_before_boundary4)
    assert rolled["version_id"] == child_before_boundary4
    assert store.load()[0].config.num_layers == 3


def test_deterministic_manual_and_scheduled_boundary_mutations():
    parent = make_parent(seed=2010)
    base = GraphCodeModel.from_transformer(parent)
    batches = make_batches(seed=2011)
    edge_input = first_edge(base, source="input")
    edge_output = first_edge(base, target="output")
    schedule = {2: ({"operation": "insert_identity_block",
                     "edge_id": edge_input.id, "seed": 31},)}
    config = GraphTrainingConfig(
        total_steps=6, interval_steps=2, seed=12, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split", growth_schedule=schedule)

    # Manual call before automatic boundary processing: scheduled runs first,
    # then manual, in one transaction; scheduled growth is not skipped.
    trainer = GraphIntervalTrainer(
        GraphCodeModel.from_transformer(parent), batches, config)
    trainer._step()
    trainer._step()
    assert trainer.global_step == 2
    entry = trainer.apply_structural_change(
        "add_residual_adapter", edge_id=edge_output.id, width=4, seed=32)
    ops = [record["operation"] for record in entry["growth_records"]]
    assert ops == ["insert_identity_block", "add_residual_adapter"]
    assert trainer.processed_boundaries == {2}
    records_after_manual = len(trainer.growth_records)
    assert records_after_manual == 2
    trainer.train()
    assert trainer.global_step == 6
    assert len(trainer.growth_records) == 2  # no duplicate scheduled growth
    assert [record.operation for record in trainer.growth_records] == ops

    # Manual call after automatic scheduled processing does not repeat scheduled.
    trainer2 = GraphIntervalTrainer(
        GraphCodeModel.from_transformer(parent), batches, config)
    trainer2.train(2)
    assert trainer2.processed_boundaries == {2}
    assert len(trainer2.growth_records) == 1
    assert trainer2.growth_records[0].operation == "insert_identity_block"
    entry2 = trainer2.apply_structural_change(
        "add_residual_adapter", edge_id=edge_output.id, width=4, seed=32)
    assert [record["operation"] for record in entry2["growth_records"]] == [
        "add_residual_adapter"]
    assert trainer2.processed_boundaries == {2}
    trainer2.train()
    assert trainer2.global_step == 6
    assert [record.operation for record in trainer2.growth_records] == [
        "insert_identity_block", "add_residual_adapter"]


def test_configurable_resource_budgets(tmp_path, monkeypatch):
    budget = ResourceBudget(max_wall_seconds=10.0, max_disk_mb=20.0, max_memory_mb=512.0,
                            max_tokens=1000, max_parameter_tokens=100000.0,
                            max_estimated_flops=600000.0)
    assert ResourceBudget.from_dict(budget.to_dict()) == budget
    with pytest.raises(ValueError):
        ResourceBudget(max_wall_seconds=0)
    with pytest.raises(ValueError):
        ResourceBudget(max_tokens=True)
    with pytest.raises(ValueError):
        ResourceBudget.from_dict({"unknown": 1})

    parent = make_parent(seed=2012)
    batches = make_batches(seed=2013)

    # Memory budget checked at setup (deterministically against model footprint/RSS).
    tiny_memory = GraphTrainingConfig(
        total_steps=2, interval_steps=1, tokenizer_sha256="tok", dataset_sha256="data",
        split_sha256="split", budget=ResourceBudget(max_memory_mb=0.0001))
    with pytest.raises(BudgetExceededError) as excinfo:
        GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, tiny_memory)
    assert excinfo.value.kind == "memory"

    # Wall-time budget checked during training with a controlled clock.
    wall_config = GraphTrainingConfig(
        total_steps=2, interval_steps=1, tokenizer_sha256="tok", dataset_sha256="data",
        split_sha256="split", budget=ResourceBudget(max_wall_seconds=1.0))
    wall_trainer = GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, wall_config)
    start = wall_trainer.monitor._start
    wall_trainer.monitor._clock = lambda: start + 5.0
    with pytest.raises(BudgetExceededError) as excinfo:
        wall_trainer.train(1)
    assert excinfo.value.kind == "wall_time"

    # Compute budgets (tokens, parameter-tokens, estimated FLOPs) stop training.
    for field, kind in (("max_tokens", "tokens"),
                        ("max_parameter_tokens", "parameter_tokens"),
                        ("max_estimated_flops", "estimated_flops")):
        compute_config = GraphTrainingConfig(
            total_steps=2, interval_steps=1, tokenizer_sha256="tok",
            dataset_sha256="data", split_sha256="split",
            budget=ResourceBudget(**{field: 1}))
        trainer = GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, compute_config)
        with pytest.raises(BudgetExceededError) as excinfo:
            trainer.train(1)
        assert excinfo.value.kind == kind

    # Disk budget prevents checkpoint promotion and preserves prior active pointer.
    root = tmp_path / "checkpoint"
    normal_config = GraphTrainingConfig(
        total_steps=2, interval_steps=1, seed=1, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split")
    normal = GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, normal_config)
    normal.train(1)
    first = normal.save_checkpoint(root)
    active_before = (root / "active.json").read_bytes()
    versions_before = sorted(p.name for p in (root / "versions").iterdir())
    tiny_disk_config = GraphTrainingConfig(
        total_steps=2, interval_steps=1, seed=1, tokenizer_sha256="tok",
        dataset_sha256="data", split_sha256="split",
        budget=ResourceBudget(max_disk_mb=0.000001))
    disk_trainer = GraphIntervalTrainer(
        GraphCodeModel.from_transformer(parent), batches, tiny_disk_config)
    disk_trainer.train(1)
    with pytest.raises(BudgetExceededError) as excinfo:
        disk_trainer.save_checkpoint(root)
    assert excinfo.value.kind == "disk"
    assert (root / "active.json").read_bytes() == active_before
    assert sorted(p.name for p in (root / "versions").iterdir()) == versions_before
    assert GraphIntervalTrainer.load_checkpoint(root, batches, device="cpu").global_step == 1
    assert first["global_step"] == 1
