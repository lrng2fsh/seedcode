import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import (
    ACTIVE_POINTER_SCHEMA_VERSION, GRAPH_SCHEMA_VERSION, MANIFEST_SCHEMA_VERSION,
    MAX_GRAPH_PARAMETERS, TIED_WEIGHT_KEYS, ArtifactCorruptionError, ArtifactError,
    ArtifactIncompleteError, ArtifactIndex, EdgeSpec, GraphArtifactStore, GraphCodeModel,
    GraphMigrationError, GraphSpec, GraphTrainingConfig, GraphValidationError,
    GraphIntervalTrainer, NodeSpec, OptimizerMigrationReport, StructuralChangeError,
    add_residual_adapter, apply_morphism, canonical_json, compute_manifest_sha256,
    create_adamw_optimizer, insert_identity_block, legacy_graph_sha256, load_artifact,
    load_graph_model, load_model_artifact, migrate_graph_dict, migrate_optimizer_state,
    optimizer_parameter_ids, optimizer_state_by_parameter_id, read_manifest,
    rebuild_adamw_optimizer, save_model_artifact, state_dict_sha256, tensor_sha256,
    validate_graph_spec, verify_artifact,
)
from seedcode.neural_graph import persistence as persistence_module


def make_parent(seed=123, dropout=0.0, device="cpu", dtype=torch.float32,
                vocab_size=32, context_length=12, hidden_size=16, num_layers=2):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=vocab_size, context_length=context_length,
                      hidden_size=hidden_size, num_layers=num_layers, num_heads=2,
                      dropout=dropout)
    return TinyCodeModel(cfg).to(device=device, dtype=dtype)


def fixed_batch(seed=999, B=2, T=6, V=32, device="cpu"):
    torch.manual_seed(seed)
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)
    return x, y


def legacy_graph_dict(parent_or_model, *, schema_version="adaptive-neural-graph-v1",
                      include_edge_ids=False):
    if isinstance(parent_or_model, ModelConfig):
        cfg = asdict(parent_or_model)
        nodes = [
            {"id": "input", "type": "input", "params": {}},
            {"id": "block_0", "type": "transformer_block", "params": {}},
            {"id": "block_1", "type": "transformer_block", "params": {}},
            {"id": "output", "type": "output", "params": {}},
        ]
        raw_edges = [(a, b) for a, b in zip(
            [node["id"] for node in nodes[:-1]],
            [node["id"] for node in nodes[1:]])]
        edges = []
        for source, target in raw_edges:
            edge = {"source": source, "target": target,
                    "source_port": "out", "target_port": "in"}
            if include_edge_ids:
                edge["id"] = EdgeSpec(source, target).id
            edges.append(edge)
    else:
        cfg = parent_or_model.config_dict()
        nodes = [node.to_dict() for node in parent_or_model.nodes]
        edges = []
        for edge in parent_or_model.edges:
            item = {"source": edge.source, "target": edge.target,
                    "source_port": edge.source_port, "target_port": edge.target_port}
            if include_edge_ids:
                item["id"] = edge.id
            edges.append(item)
    # Original M1 sorting behavior.
    nodes = sorted(nodes, key=lambda node: node["id"])
    if include_edge_ids:
        edges = sorted(edges, key=lambda e: (e["source"], e["source_port"], e["target"],
                                             e["target_port"], e["id"]))
    else:
        edges = sorted(edges, key=lambda e: (e["source"], e["source_port"], e["target"],
                                             e["target_port"]))
    return {"schema_version": schema_version, "model_config": cfg,
            "nodes": nodes, "edges": edges}


def make_legacy_checkpoint(path, parent, *, include_edge_ids=False):
    model = GraphCodeModel.from_transformer(parent)
    legacy_graph = legacy_graph_dict(model.graph if include_edge_ids else parent.config,
                                     include_edge_ids=include_edge_ids)
    original_sha = legacy_graph_sha256(legacy_graph)
    payload = {
        "checkpoint_schema_version": "adaptive-neural-graph-checkpoint-v1",
        "graph": legacy_graph,
        "graph_sha256": original_sha,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return model, legacy_graph, original_sha


def first_edge(model_or_graph, *, source=None, target=None):
    graph = model_or_graph.graph if hasattr(model_or_graph, "graph") else model_or_graph
    matches = [edge for edge in graph.edges
               if (source is None or edge.source == source)
               and (target is None or edge.target == target)]
    assert matches
    return matches[0]


def snapshot_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


# ---------------------------------------------------------------------------
# M2 review findings
# ---------------------------------------------------------------------------

def test_review_legacy_migration_verifies_original_hash():
    parent = make_parent(seed=1001)
    legacy = legacy_graph_dict(parent.config, include_edge_ids=False)
    original_sha = legacy_graph_sha256(legacy)
    assert len(original_sha) == 64
    spec = migrate_graph_dict(legacy, expected_sha256=original_sha)
    assert spec.schema_version == GRAPH_SCHEMA_VERSION
    validate_graph_spec(spec)
    assert all(edge.id for edge in spec.edges)
    assert len({edge.id for edge in spec.edges}) == len(spec.edges)
    assert migrate_graph_dict(legacy, expected_sha256=original_sha) == spec

    with pytest.raises(GraphMigrationError):
        migrate_graph_dict(legacy, expected_sha256="0" * 64)
    with pytest.raises(GraphMigrationError):
        migrate_graph_dict(legacy)  # original hash verification is mandatory
    tampered = json.loads(json.dumps(legacy))
    tampered["edges"][0]["target"] = "output"
    with pytest.raises(GraphMigrationError):
        migrate_graph_dict(tampered, expected_sha256=original_sha)

    # Legacy v1 graphs that already had explicit IDs preserve those IDs.
    with_ids = legacy_graph_dict(parent.config, include_edge_ids=True)
    original_id_sha = legacy_graph_sha256(with_ids)
    old_spec = GraphSpec("adaptive-neural-graph-v1", asdict(parent.config),
                         [NodeSpec(node["id"], node["type"]) for node in with_ids["nodes"]],
                         [EdgeSpec(edge["source"], edge["target"], id=edge["id"])
                          for edge in with_ids["edges"]])
    assert old_spec.sha256 == original_id_sha
    migrated = migrate_graph_dict(with_ids, expected_sha256=original_id_sha)
    assert migrated.schema_version == GRAPH_SCHEMA_VERSION
    assert {edge.id for edge in migrated.edges} == {edge["id"] for edge in with_ids["edges"]}

    model = GraphCodeModel.from_transformer(parent)
    with pytest.raises(GraphMigrationError):
        migrate_graph_dict(model.graph.to_dict(), expected_sha256="bad")


def test_review_legacy_m1_checkpoint_loads_and_preserves_rng(tmp_path):
    parent = make_parent(seed=1002)
    path = tmp_path / "legacy_m1.pt"
    expected, legacy, original_sha = make_legacy_checkpoint(path, parent, include_edge_ids=False)
    assert original_sha == legacy_graph_sha256(legacy)
    torch.manual_seed(4321)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    loaded = GraphCodeModel.load(path)
    assert torch.equal(cpu_before, torch.get_rng_state())
    if cuda_before is not None:
        assert all(torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all()))
    assert loaded.graph.schema_version == GRAPH_SCHEMA_VERSION
    assert all(edge.id for edge in loaded.graph.edges)
    assert state_dict_sha256(loaded) == state_dict_sha256(expected)
    expected.eval(); loaded.eval()
    x, y = fixed_batch(seed=1003)
    with torch.no_grad():
        expected_logits, expected_loss = expected(x, y)
        got_logits, got_loss = loaded(x, y)
    assert torch.allclose(got_logits, expected_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(got_loss, expected_loss, atol=1e-6, rtol=1e-5)

    # Tampering with the legacy graph hash or graph body must fail.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["graph_sha256"] = "0" * 64
    bad_hash_path = tmp_path / "bad_hash.pt"
    torch.save(payload, bad_hash_path)
    with pytest.raises(GraphMigrationError):
        load_graph_model(bad_hash_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["graph"]["nodes"][0]["type"] = "conv"
    bad_graph_path = tmp_path / "bad_graph.pt"
    torch.save(payload, bad_graph_path)
    with pytest.raises((ValueError, GraphMigrationError)):
        load_graph_model(bad_graph_path)


def test_review_legacy_v1_with_edge_ids_checkpoint_is_compatible(tmp_path):
    parent = make_parent(seed=1004)
    path = tmp_path / "legacy_v1_ids.pt"
    expected, _, original_sha = make_legacy_checkpoint(path, parent, include_edge_ids=True)
    loaded = GraphCodeModel.load(path)
    assert loaded.graph.schema_version == GRAPH_SCHEMA_VERSION
    assert list(loaded.graph.edges) == list(expected.graph.edges)
    assert state_dict_sha256(loaded) == state_dict_sha256(expected)
    assert original_sha == legacy_graph_sha256(
        legacy_graph_dict(expected.graph, include_edge_ids=True))


def test_review_graph_only_vs_model_growth_semantics():
    parent = make_parent(seed=1005)
    model = GraphCodeModel.from_transformer(parent)
    edge = first_edge(model)
    new_graph, graph_record = insert_identity_block(model.graph, edge.id, seed=3)
    assert isinstance(new_graph, GraphSpec)
    assert graph_record.scope == "graph_only"
    assert graph_record.weight_preserving_initialization is False
    assert graph_record.tensor_mapping == ()
    assert graph_record.parent_checkpoint_sha256 is None
    assert graph_record.to_dict()["scope"] == "graph_only"
    assert graph_record.to_dict()["weight_preserving_initialization"] is False
    assert type(graph_record).from_dict(json.loads(graph_record.canonical_json())) == graph_record

    child, model_record = insert_identity_block(model, edge.id, seed=3)
    assert model_record.scope == "model"
    assert model_record.weight_preserving_initialization is True
    assert model_record.tensor_mapping
    assert model_record.parent_checkpoint_sha256 == state_dict_sha256(model)
    assert type(model_record).from_dict(json.loads(model_record.canonical_json())) == model_record
    with pytest.raises(ValueError):
        type(model_record)(operation="x", parent_graph_sha256="h", seed=0,
                           scope="graph_only", weight_preserving_initialization=True)
    # Old records without explicit scope fields remain readable.
    old_graph_record = dict(graph_record.to_dict())
    old_graph_record.pop("scope"); old_graph_record.pop("weight_preserving_initialization")
    restored = type(graph_record).from_dict(old_graph_record)
    assert restored.scope == "graph_only"
    assert restored.weight_preserving_initialization is False
    old_model_record = dict(model_record.to_dict())
    old_model_record.pop("scope"); old_model_record.pop("weight_preserving_initialization")
    restored_model = type(model_record).from_dict(old_model_record)
    assert restored_model.scope == "model"
    assert restored_model.weight_preserving_initialization is True


def test_review_parameter_budget_propagates(tmp_path):
    parent = make_parent(seed=1006)
    model = GraphCodeModel.from_transformer(parent)
    assert model.param_count() == 7296
    edge = first_edge(model)
    small = GraphCodeModel.from_transformer(parent, max_parameters=8000)
    assert small.max_parameters == 8000
    with pytest.raises(GraphValidationError):
        insert_identity_block(small, edge.id, seed=1)
    grown, record = insert_identity_block(small, edge.id, seed=1, max_parameters=20000)
    assert grown.max_parameters == 20000
    assert grown.param_count() == 7296 + 3280
    assert record.parameter_delta == 3280

    store = GraphArtifactStore(tmp_path / "budget_store")
    manifest = store.commit(grown, tokenizer_sha256="tok", seed=1,
                            implementation_commit="test", version_id="v1")
    assert manifest["max_parameters"] == 20000
    loaded, loaded_manifest = store.load()
    assert loaded.max_parameters == 20000
    assert loaded_manifest["max_parameters"] == 20000
    with pytest.raises(GraphValidationError):
        store.load(max_parameters=9000)
    loaded_small, _ = store.load(max_parameters=30000)
    assert loaded_small.max_parameters == 30000

    # Legacy checkpoints propagate the stored budget too.
    legacy_path = tmp_path / "small_budget.pt"
    small.save(legacy_path)
    legacy_loaded = load_graph_model(legacy_path)
    assert legacy_loaded.max_parameters == 8000
    with pytest.raises(GraphValidationError):
        load_graph_model(legacy_path, max_parameters=6000)

    # Graph-only mutation also honors an explicit budget.
    plain_spec = model.graph
    with pytest.raises(GraphValidationError):
        insert_identity_block(plain_spec, edge.id, max_parameters=8000)
    assert insert_identity_block(plain_spec, edge.id, max_parameters=20000)[0]
    huge_cfg = {**asdict(parent.config), "vocab_size": 312_480}
    near_cap = validate_graph_spec(GraphSpec.create(
        huge_cfg, [NodeSpec("input", "input"), NodeSpec("output", "output")],
        [EdgeSpec("input", "output")]))
    with pytest.raises(GraphValidationError):
        insert_identity_block(near_cap, near_cap.edges[0].id)
    assert insert_identity_block(
        near_cap, near_cap.edges[0].id, max_parameters=6_000_000)[0]


def test_review_dtype_agnostic_tensor_state_hashing():
    tensors = {
        "a": torch.tensor([[1.0, -2.5], [3.25, 0.0]], dtype=torch.float32),
        "b": torch.tensor([1.0, -2.5], dtype=torch.float16),
        "c": torch.tensor([1.0, -2.5], dtype=torch.bfloat16),
        "scalar": torch.tensor(1.5, dtype=torch.bfloat16),
    }
    first = state_dict_sha256(tensors)
    assert state_dict_sha256(tensors) == first
    assert state_dict_sha256({k: v.clone() for k, v in tensors.items()}) == first
    changed = dict(tensors)
    changed["c"] = torch.tensor([1.0, -2.5], dtype=torch.bfloat16).to(torch.float16)
    assert state_dict_sha256(changed) != first
    changed = dict(tensors)
    changed["b"] = changed["b"] + 1
    assert state_dict_sha256(changed) != first
    for tensor in tensors.values():
        assert tensor_sha256(tensor) == tensor_sha256(tensor.clone())
    assert tensor_sha256(tensors["b"]) != tensor_sha256(tensors["b"].to(torch.float32))

    # FP32 hash stays byte-compatible with the previous numpy implementation.
    legacy_digest = hashlib.sha256()
    for name, tensor in sorted({"a": tensors["a"]}.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        legacy_digest.update(name.encode("utf-8"))
        legacy_digest.update(str(tuple(tensor.shape)).encode("ascii"))
        legacy_digest.update(str(tensor.dtype).encode("ascii"))
        legacy_digest.update(array.tobytes())
    assert state_dict_sha256({"a": tensors["a"]}) == legacy_digest.hexdigest()

    # Model state hashing works for bfloat16/float16 parameters and buffers.
    parent = make_parent(seed=1007)
    model = GraphCodeModel.from_transformer(parent)
    for dtype in (torch.float16, torch.bfloat16):
        converted = GraphCodeModel.from_transformer(parent).to(dtype=dtype)
        digest = state_dict_sha256(converted)
        assert digest == state_dict_sha256(converted.state_dict())
        assert digest != state_dict_sha256(model)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_m3_half_precision_artifact_roundtrip(tmp_path, dtype):
    parent = make_parent(seed=1030)
    model = GraphCodeModel.from_transformer(parent).to(dtype=dtype)
    artifact = tmp_path / f"artifact_{dtype}"
    manifest = save_model_artifact(
        model, artifact, tokenizer_sha256="tok", seed=1,
        implementation_commit="test", version_id="v1")
    assert manifest["dtype"] == str(dtype)
    loaded, loaded_manifest = load_artifact(artifact)
    assert loaded_manifest == manifest
    assert loaded.tok_emb.weight.dtype == dtype
    assert loaded.head.weight is loaded.tok_emb.weight
    assert state_dict_sha256(loaded) == state_dict_sha256(model)


def test_review_checkpoint_loading_preserves_rng(tmp_path):
    parent = make_parent(seed=1008)
    model = GraphCodeModel.from_transformer(parent)
    artifact = tmp_path / "artifact"
    save_model_artifact(model, artifact, tokenizer_sha256="tok", seed=5,
                        implementation_commit="test")
    torch.manual_seed(7654)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    loaded, _ = load_artifact(artifact)
    assert torch.equal(cpu_before, torch.get_rng_state())
    if cuda_before is not None:
        assert all(torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all()))
    assert state_dict_sha256(loaded) == state_dict_sha256(model)
    store = GraphArtifactStore(tmp_path / "store")
    store.commit(model, tokenizer_sha256="tok", seed=5,
                 implementation_commit="test", version_id="v1")
    torch.manual_seed(1111)
    cpu_before = torch.get_rng_state().clone()
    store.load()
    assert torch.equal(cpu_before, torch.get_rng_state())


# ---------------------------------------------------------------------------
# M3 artifact persistence, manifests, rollback, corruption, interrupted writes
# ---------------------------------------------------------------------------

def test_m3_artifact_roundtrip_manifest_and_tied_weights(tmp_path):
    parent = make_parent(seed=1010)
    model = GraphCodeModel.from_transformer(parent)
    model.eval()
    x, y = fixed_batch(seed=1011)
    store = GraphArtifactStore(tmp_path / "store")
    manifest = store.commit(
        model, tokenizer_sha256="tokenizer-sha", seed=17,
        mutation=None, metrics={"loss": 1.25}, implementation_commit="commit-abc",
        version_id="v1")
    assert manifest["manifest_schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["version_id"] == "v1"
    assert manifest["graph_sha256"] == model.graph.sha256
    assert manifest["graph_file_sha256"] == hashlib.sha256(
        (store.version_path("v1") / "graph.json").read_bytes()).hexdigest()
    assert manifest["tensor_sha256"] == state_dict_sha256(model)
    assert manifest["weights_sha256"] == hashlib.sha256(
        (store.version_path("v1") / "weights.safetensors").read_bytes()).hexdigest()
    assert manifest["tokenizer_sha256"] == "tokenizer-sha"
    assert manifest["config"] == model.graph.config_dict()
    assert manifest["seed"] == 17
    assert manifest["parent_version"] is None
    assert manifest["mutation"] is None
    assert manifest["metrics"] == {"loss": 1.25}
    assert manifest["implementation_commit"] == "commit-abc"
    assert manifest["max_parameters"] == model.max_parameters
    assert manifest["tied_weight_keys"] == [list(pair) for pair in TIED_WEIGHT_KEYS]
    assert compute_manifest_sha256(manifest) == manifest["manifest_sha256"]
    assert read_manifest(store.version_path("v1")) == manifest
    assert (store.version_path("v1") / "graph.json").read_text(encoding="utf-8") == model.graph.canonical_json()

    # Safetensors omits tied head.weight and reconstruction restores identity.
    from safetensors.torch import load_file
    stored_tensors = load_file(str(store.version_path("v1") / "weights.safetensors"))
    assert "head.weight" not in stored_tensors
    assert "tok_emb.weight" in stored_tensors
    assert torch.equal(stored_tensors["tok_emb.weight"], model.tok_emb.weight.cpu())

    loaded, loaded_manifest = store.load()
    assert loaded_manifest == manifest
    loaded.eval()
    assert loaded.head.weight is loaded.tok_emb.weight
    assert state_dict_sha256(loaded) == state_dict_sha256(model)
    with torch.no_grad():
        expected_logits, expected_loss = model(x, y)
        got_logits, got_loss = loaded(x, y)
    assert torch.allclose(got_logits, expected_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(got_loss, expected_loss, atol=1e-6, rtol=1e-5)

    # Standalone artifact directory + GraphCodeModel.load(directory).
    standalone = tmp_path / "standalone"
    standalone_manifest = save_model_artifact(
        model, standalone, tokenizer_sha256="tok2", seed=18,
        implementation_commit="commit-def")
    assert standalone_manifest["version_id"].startswith("v_")
    standalone_loaded = GraphCodeModel.load(standalone)
    assert state_dict_sha256(standalone_loaded) == state_dict_sha256(model)
    assert verify_artifact(standalone) == standalone_manifest


def _corrupt_artifact_copy(tmp_path, name):
    parent = make_parent(seed=1012)
    model = GraphCodeModel.from_transformer(parent)
    source = tmp_path / f"source_{name}"
    save_model_artifact(model, source, tokenizer_sha256="tok", seed=1,
                        implementation_commit="test", version_id="v1")
    target = tmp_path / name
    shutil.copytree(source, target)
    return model, target


def test_m3_corrupt_manifest_and_artifact_files_rejected(tmp_path):
    _, target = _corrupt_artifact_copy(tmp_path, "corrupt_manifest")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["seed"] = 999
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        load_artifact(target)
    with pytest.raises(ArtifactCorruptionError):
        verify_artifact(target)

    _, target = _corrupt_artifact_copy(tmp_path, "corrupt_manifest_hash")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["manifest_sha256"] = "0" * 64
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        read_manifest(target)

    _, target = _corrupt_artifact_copy(tmp_path, "corrupt_graph")
    graph_path = target / "graph.json"
    graph_path.write_text(graph_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        load_artifact(target)

    _, target = _corrupt_artifact_copy(tmp_path, "corrupt_weights")
    weights_path = target / "weights.safetensors"
    data = bytearray(weights_path.read_bytes())
    data[-1] ^= 0xFF
    weights_path.write_bytes(bytes(data))
    with pytest.raises(ArtifactCorruptionError):
        load_artifact(target)

    _, target = _corrupt_artifact_copy(tmp_path, "missing_files")
    (target / "weights.safetensors").unlink()
    with pytest.raises(ArtifactIncompleteError):
        load_artifact(target)
    (target / "weights.safetensors").write_bytes(b"")
    with pytest.raises(ArtifactCorruptionError):
        load_artifact(target)
    (target / "graph.json").unlink()
    with pytest.raises(ArtifactIncompleteError):
        load_artifact(target)

    # Self-consistent manifest with a wrong tensor hash is still rejected.
    _, target = _corrupt_artifact_copy(tmp_path, "wrong_tensor_hash")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["tensor_sha256"] = "f" * 64
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        verify_artifact(target)

    # Corrupt active pointer.
    store = GraphArtifactStore(tmp_path / "pointer_store")
    parent = make_parent(seed=1013)
    store.commit(GraphCodeModel.from_transformer(parent), tokenizer_sha256="tok",
                 seed=1, implementation_commit="test", version_id="v1")
    pointer = json.loads(store.active_path.read_text(encoding="utf-8"))
    pointer["manifest_sha256"] = "a" * 64
    store.active_path.write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(ArtifactCorruptionError):
        store.load()


def test_m3_rollback_lineage_and_immutable_versions(tmp_path):
    parent = make_parent(seed=1014)
    model1 = GraphCodeModel.from_transformer(parent).eval()
    x, y = fixed_batch(seed=1015)
    store = GraphArtifactStore(tmp_path / "store")
    manifest1 = store.commit(model1, tokenizer_sha256="tok", seed=1,
                             implementation_commit="test", version_id="v1")
    v1_snapshot = {name: (store.version_path("v1") / name).read_bytes()
                   for name in ("graph.json", "weights.safetensors", "manifest.json")}

    edge1 = first_edge(model1, source="input")
    model2, record2 = insert_identity_block(model1, edge1.id, seed=11)
    model2.eval()
    manifest2 = store.commit(model2, tokenizer_sha256="tok", seed=2,
                             mutation=record2, implementation_commit="test",
                             version_id="v2")
    assert manifest2["parent_version"] == "v1"
    assert manifest2["parent_manifest_sha256"] == manifest1["manifest_sha256"]
    assert manifest2["parent_graph_sha256"] == manifest1["graph_sha256"]
    assert manifest2["parent_checkpoint_sha256"] == manifest1["tensor_sha256"]
    assert manifest2["mutation"]["scope"] == "model"
    assert manifest2["mutation"]["weight_preserving_initialization"] is True

    edge2 = first_edge(model2, target="output")
    model3, record3 = add_residual_adapter(model2, edge2.id, 4, seed=12)
    model3.eval()
    manifest3 = store.commit(model3, tokenizer_sha256="tok", seed=3,
                             mutation=record3, implementation_commit="test",
                             version_id="v3")
    assert manifest3["parent_version"] == "v2"
    lineage = store.lineage()
    assert [item["version_id"] for item in lineage] == ["v1", "v2", "v3"]
    assert [item["parent_version"] for item in lineage] == [None, "v1", "v2"]
    assert store.active_version() == "v3"
    assert store.list_versions() == ("v1", "v2", "v3")

    # Rollback is pointer-only; immutable version bytes stay untouched.
    rolled = store.rollback()
    assert rolled["version_id"] == "v2"
    assert store.active_version() == "v2"
    active_model, active_manifest = store.load()
    assert active_manifest["version_id"] == "v2"
    active_model.eval()
    with torch.no_grad():
        assert torch.allclose(active_model(x, y)[0], model2(x, y)[0], atol=1e-6, rtol=1e-5)
        assert torch.allclose(active_model(x, y)[0], model1(x, y)[0], atol=1e-6, rtol=1e-5)
    rolled_v1 = store.rollback("v1")
    assert rolled_v1["version_id"] == "v1"
    assert state_dict_sha256(store.load()[0]) == state_dict_sha256(model1)
    with pytest.raises(ArtifactError):
        store.rollback()  # v1 has no parent
    for name, data in v1_snapshot.items():
        assert (store.version_path("v1") / name).read_bytes() == data
    store.activate("v3")
    assert state_dict_sha256(store.load()[0]) == state_dict_sha256(model3)


def test_m3_interrupted_write_preserves_active_and_cleans_staging(tmp_path, monkeypatch):
    parent = make_parent(seed=1016)
    model1 = GraphCodeModel.from_transformer(parent)
    store = GraphArtifactStore(tmp_path / "store")
    store.commit(model1, tokenizer_sha256="tok", seed=1,
                 implementation_commit="test", version_id="v1")
    model2, record = insert_identity_block(model1, first_edge(model1).id, seed=4)

    def failing_save(*args, **kwargs):
        raise RuntimeError("injected interrupted write")

    monkeypatch.setattr(persistence_module, "_save_safetensors_file", failing_save)
    with pytest.raises(RuntimeError, match="interrupted"):
        store.commit(model2, tokenizer_sha256="tok", seed=2, mutation=record,
                     implementation_commit="test", version_id="v2")
    assert store.active_version() == "v1"
    assert "v2" not in store.list_versions()
    assert not store.version_path("v2").exists()
    leftovers = [name for name in store.versions_dir.iterdir() if name.name.startswith(".")]
    assert leftovers == []
    loaded, manifest = store.load()
    assert manifest["version_id"] == "v1"
    assert state_dict_sha256(loaded) == state_dict_sha256(model1)

    # Standalone artifact publish also leaves no partial target.
    standalone = tmp_path / "interrupted_artifact"
    with pytest.raises(RuntimeError, match="interrupted"):
        save_model_artifact(model1, standalone, tokenizer_sha256="tok", seed=1,
                            implementation_commit="test")
    assert not standalone.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".interrupted_artifact")] == []

    # A stale staging directory is ignored and never promoted.
    stale = store.versions_dir / ".staging-stale"
    stale.mkdir()
    (stale / "graph.json").write_text("{}", encoding="utf-8")
    assert "staging" not in store.list_versions()
    assert store.load()[1]["version_id"] == "v1"

    # Legacy checkpoint writes are atomic too.
    monkeypatch.undo()
    legacy_path = tmp_path / "legacy.pt"
    model1.save(legacy_path)
    old_bytes = legacy_path.read_bytes()
    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(RuntimeError, match="interrupted"):
        model2.save(legacy_path)
    assert legacy_path.read_bytes() == old_bytes
    assert state_dict_sha256(load_model_artifact(store.version_path("v1"))) == state_dict_sha256(model1)


# ---------------------------------------------------------------------------
# Optimizer migration/reset and interval trainer
# ---------------------------------------------------------------------------

def test_m3_optimizer_migration_reset_and_matching_rules():
    parent = make_parent(seed=1017)
    model = GraphCodeModel.from_transformer(parent)
    model.train()
    x, y = fixed_batch(seed=1018)
    optimizer = create_adamw_optimizer(model, lr=1e-2)
    for _ in range(3):
        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    old_states = optimizer_state_by_parameter_id(model, optimizer)
    old_ids = optimizer_parameter_ids(model, optimizer)
    assert all(state_id in old_states for state_id in old_ids)
    assert int(old_states["tok_emb.weight"]["step"]) == 3

    child, record = insert_identity_block(model, first_edge(model).id, seed=7)
    new_optimizer, report = rebuild_adamw_optimizer(model, optimizer, child, reset=False)
    assert isinstance(report, OptimizerMigrationReport)
    assert report.mode == "migrate"
    assert set(report.migrated_parameter_ids) <= set(old_ids)
    assert set(report.fresh_parameter_ids) == {
        name for name in optimizer_parameter_ids(child, new_optimizer)
        if name not in set(old_ids)}
    assert report.mismatched_parameter_ids == ()
    assert report.dropped_parameter_ids == ()
    new_states = optimizer_state_by_parameter_id(child, new_optimizer)
    for param_id in report.migrated_parameter_ids:
        assert param_id in new_states
        for key, value in old_states[param_id].items():
            if torch.is_tensor(value):
                assert torch.equal(value, new_states[param_id][key])
                assert value.data_ptr() != new_states[param_id][key].data_ptr()
            else:
                assert value == new_states[param_id][key]
    for param_id in report.fresh_parameter_ids:
        assert param_id not in new_states
    assert report.to_dict()["mode"] == "migrate"

    # Newly added parameters initialize state normally on the first step;
    # migrated parameters continue their step count.
    child.train()
    new_optimizer.zero_grad()
    _, child_loss = child(x, y)
    child_loss.backward()
    new_optimizer.step()
    stepped = optimizer_state_by_parameter_id(child, new_optimizer)
    assert int(stepped["tok_emb.weight"]["step"]) == 4
    fresh_id = report.fresh_parameter_ids[0]
    assert int(stepped[fresh_id]["step"]) == 1

    reset_optimizer, reset_report = rebuild_adamw_optimizer(
        model, optimizer, child, reset=True)
    assert reset_report.mode == "reset"
    assert reset_report.migrated_parameter_ids == ()
    assert reset_report.mismatched_parameter_ids == ()
    assert set(reset_report.fresh_parameter_ids) == set(optimizer_parameter_ids(child, reset_optimizer))
    assert len(reset_optimizer.state) == 0
    reset_optimizer.zero_grad()
    _, reset_loss = child(x, y)
    reset_loss.backward()
    reset_optimizer.step()
    reset_states = optimizer_state_by_parameter_id(child, reset_optimizer)
    assert int(reset_states["tok_emb.weight"]["step"]) == 1
    assert int(reset_states[fresh_id]["step"]) == 1

    # Shape/dtype mismatches reset state; new IDs are fresh; dropped IDs reported.
    class OldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.x = nn.Parameter(torch.ones(4))
            self.z = nn.Parameter(torch.ones(2))

    class NewModel(nn.Module):
        def __init__(self, shape=(5,), dtype=torch.float32):
            super().__init__()
            self.x = nn.Parameter(torch.ones(shape, dtype=dtype))
            self.y = nn.Parameter(torch.ones(3, dtype=dtype))

    old_model = OldModel()
    old_opt = torch.optim.AdamW(old_model.parameters(), lr=1e-3)
    old_opt.zero_grad()
    (old_model.x.sum() + old_model.z.sum()).backward()
    old_opt.step()
    for new_model in (NewModel(), NewModel(shape=(4,), dtype=torch.float16)):
        new_opt = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
        mismatch_report = migrate_optimizer_state(old_opt, new_opt, old_model, new_model)
        assert mismatch_report.migrated_parameter_ids == ()
        assert mismatch_report.mismatched_parameter_ids == ("x",)
        assert mismatch_report.fresh_parameter_ids == ("y",)
        assert mismatch_report.dropped_parameter_ids == ("z",)
        assert len(new_opt.state) == 0


def test_m3_interval_boundaries_scheduler_and_reset_control():
    parent = make_parent(seed=1019)
    x, y = fixed_batch(seed=1020)
    batches = [(x, y), (y, x)]
    model = GraphCodeModel.from_transformer(parent)
    edge = first_edge(model, source="input")
    with pytest.raises(ValueError):
        GraphTrainingConfig(total_steps=6, interval_steps=3,
                            growth_schedule={2: {"operation": "insert_identity_block",
                                                  "edge_id": edge.id}})
    schedule = {3: ({"operation": "insert_identity_block",
                     "edge_id": edge.id, "seed": 21},)}
    config = GraphTrainingConfig(
        total_steps=6, interval_steps=3, lr=0.05, warmup_steps=1,
        seed=55, tokenizer_sha256="tok", growth_schedule=schedule)
    trainer = GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, config)
    trainer.train(1)
    with pytest.raises(StructuralChangeError):
        trainer.apply_structural_change("insert_identity_block", edge_id=edge.id, seed=1)
    assert trainer.global_step == 1
    losses = trainer.train()
    assert len(losses) == 5 and len(trainer.losses) == 6
    assert trainer.global_step == 6 and trainer.data_position == 6
    assert trainer.lr_history == [trainer.scheduler.lr_at(step) for step in range(6)]
    assert len(trainer.boundary_history) == 1
    entry = trainer.boundary_history[0]
    assert entry["boundary"] == 3 and entry["global_step"] == 3
    assert entry["optimizer_migration"]["mode"] == "migrate"
    assert entry["optimizer_reset"] is False
    assert len(entry["growth_records"]) == 1
    assert entry["growth_records"][0]["scope"] == "model"
    assert trainer.model.config.num_layers == 3
    states = optimizer_state_by_parameter_id(trainer.model, trainer.optimizer)
    assert int(states["tok_emb.weight"]["step"]) == 6
    new_param_ids = [name for name in optimizer_parameter_ids(trainer.model, trainer.optimizer)
                     if name.startswith(f"node_modules.{entry['growth_records'][0]['added_nodes'][0]}.")]
    assert new_param_ids
    assert all(int(states[name]["step"]) == 3 for name in new_param_ids)

    # Explicit reset mode is the matched control: same schedule/data/RNG/scheduler
    # progress and structural growth, but all optimizer state starts fresh.
    reset_config = GraphTrainingConfig(
        total_steps=6, interval_steps=3, lr=0.05, warmup_steps=1,
        seed=55, tokenizer_sha256="tok", growth_schedule=schedule,
        reset_optimizer_on_growth=True)
    reset_trainer = GraphIntervalTrainer(
        GraphCodeModel.from_transformer(parent), batches, reset_config)
    reset_trainer.train()
    assert reset_trainer.global_step == 6 and reset_trainer.data_position == 6
    assert reset_trainer.lr_history == trainer.lr_history
    assert reset_trainer.model.graph.sha256 == trainer.model.graph.sha256
    reset_entry = reset_trainer.boundary_history[0]
    assert reset_entry["optimizer_migration"]["mode"] == "reset"
    assert reset_entry["optimizer_migration"]["migrated_parameter_ids"] == []
    assert reset_entry["optimizer_reset"] is True
    reset_states = optimizer_state_by_parameter_id(reset_trainer.model, reset_trainer.optimizer)
    assert int(reset_states["tok_emb.weight"]["step"]) == 3
    reset_new_ids = [name for name in optimizer_parameter_ids(
        reset_trainer.model, reset_trainer.optimizer)
        if name.startswith(f"node_modules.{reset_entry['growth_records'][0]['added_nodes'][0]}.")]
    assert all(int(reset_states[name]["step"]) == 3 for name in reset_new_ids)
    assert reset_trainer.losses != trainer.losses

    # Manual structural change is allowed at a boundary and not reapplied.
    manual_config = GraphTrainingConfig(
        total_steps=6, interval_steps=3, lr=0.05, seed=56,
        tokenizer_sha256="tok")
    manual = GraphIntervalTrainer(GraphCodeModel.from_transformer(parent), batches, manual_config)
    manual.train(3)
    manual_entry = manual.apply_structural_change(
        "insert_identity_block", edge_id=first_edge(manual.model, source="input").id, seed=2)
    assert manual_entry["boundary"] == 3
    assert manual.model.config.num_layers == 3
    manual.train(3)
    assert manual.global_step == 6
    assert len(manual.growth_records) == 1
    assert manual.boundary_history[-1]["boundary"] == 3
    assert len(manual.boundary_history[-1]["growth_records"]) == 1


def test_m3_uninterrupted_vs_resumed_training(tmp_path):
    cfg_parent = dict(seed=1021, dropout=0.2)
    parent = make_parent(**cfg_parent)
    model_full = GraphCodeModel.from_transformer(parent)
    model_resume = GraphCodeModel.from_transformer(parent)
    assert state_dict_sha256(model_full) == state_dict_sha256(model_resume)
    x1, y1 = fixed_batch(seed=1022)
    x2, y2 = fixed_batch(seed=1023)
    batches = [(x1, y1), (x2, y2), (x1, y2)]
    edge_input = first_edge(model_full, source="input")
    edge_output = first_edge(model_full, target="output")
    schedule = {
        2: ({"operation": "insert_identity_block",
             "edge_id": edge_input.id, "seed": 301},),
        4: ({"operation": "add_residual_adapter",
             "edge_id": edge_output.id, "width": 4, "seed": 302},),
    }
    config = GraphTrainingConfig(
        total_steps=5, interval_steps=2, lr=0.03, warmup_steps=1,
        seed=777, tokenizer_sha256="tok", growth_schedule=schedule)
    full_trainer = GraphIntervalTrainer(model_full, batches, config)
    full_losses = full_trainer.train()
    assert len(full_losses) == 5
    assert len(full_trainer.boundary_history) == 2
    full_rng_cpu = torch.get_rng_state().clone()
    full_rng_cuda = (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None)
    full_state = snapshot_state(full_trainer.model)
    full_optimizer_states = optimizer_state_by_parameter_id(
        full_trainer.model, full_trainer.optimizer)

    # Resume path: save after one mid-interval step, reload and finish.
    resumed_trainer = GraphIntervalTrainer(model_resume, batches, config)
    first = resumed_trainer.train(1)
    assert resumed_trainer.global_step == 1 and resumed_trainer.data_position == 1
    checkpoint = tmp_path / "resume_ckpt"
    resumed_trainer.save_checkpoint(checkpoint)
    loaded = GraphIntervalTrainer.load_checkpoint(checkpoint, batches, device="cpu")
    assert loaded.global_step == 1 and loaded.data_position == 1
    assert loaded.losses == first == resumed_trainer.losses
    assert loaded.lr_history == resumed_trainer.lr_history
    assert loaded.processed_boundaries == set()
    remaining = loaded.train()
    assert len(remaining) == 4
    assert loaded.global_step == 5 and loaded.data_position == 5
    assert loaded.config.growth_schedule == config.growth_schedule
    assert loaded.losses == pytest.approx(full_trainer.losses, abs=1e-7, rel=1e-6)
    assert loaded.lr_history == pytest.approx(full_trainer.lr_history, abs=1e-12, rel=0)
    assert loaded.model.graph.sha256 == full_trainer.model.graph.sha256
    assert len(loaded.boundary_history) == 2
    loaded_state = snapshot_state(loaded.model)
    for key, tensor in full_state.items():
        assert torch.allclose(loaded_state[key], tensor, atol=1e-6, rtol=1e-5)
    assert loaded.model.head.weight is loaded.model.tok_emb.weight
    loaded_optimizer_states = optimizer_state_by_parameter_id(
        loaded.model, loaded.optimizer)
    assert set(loaded_optimizer_states) == set(full_optimizer_states)
    for param_id, state in full_optimizer_states.items():
        for key, value in state.items():
            if torch.is_tensor(value):
                assert torch.allclose(loaded_optimizer_states[param_id][key], value,
                                      atol=1e-6, rtol=1e-5)
            else:
                assert loaded_optimizer_states[param_id][key] == value
    assert torch.equal(torch.get_rng_state(), full_rng_cpu)
    if full_rng_cuda is not None:
        assert all(torch.equal(a, b) for a, b in zip(
            torch.cuda.get_rng_state_all(), full_rng_cuda))

    # Saving exactly at a growth boundary preserves post-growth model,
    # processed boundary flags and optimizer migration state without reapplying.
    boundary_path = tmp_path / "boundary_ckpt"
    boundary_trainer = GraphIntervalTrainer(
        GraphCodeModel.from_transformer(parent), batches,
        GraphTrainingConfig(total_steps=5, interval_steps=2, lr=0.03,
                            warmup_steps=1, seed=888, tokenizer_sha256="tok",
                            growth_schedule=schedule))
    boundary_trainer.train(2)
    assert 2 in boundary_trainer.processed_boundaries
    assert len(boundary_trainer.growth_records) == 1
    boundary_manifest = boundary_trainer.save_checkpoint(boundary_path)
    assert boundary_manifest["global_step"] == 2
    boundary_loaded = GraphIntervalTrainer.load_checkpoint(boundary_path, batches, device="cpu")
    assert boundary_loaded.processed_boundaries == {2}
    assert boundary_loaded.model.config.num_layers == 3
    records_before = len(boundary_loaded.growth_records)
    boundary_loaded.train()
    assert len(boundary_loaded.growth_records) == records_before + 1
    assert boundary_loaded.global_step == 5
    assert boundary_loaded.model.config.num_layers == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_m3_cpu_cuda_device_transfer(tmp_path):
    parent = make_parent(seed=1024)
    model_cpu = GraphCodeModel.from_transformer(parent).eval()
    x_cpu, y_cpu = fixed_batch(seed=1025)
    with torch.no_grad():
        cpu_logits, cpu_loss = model_cpu(x_cpu, y_cpu)
    artifact_cpu = tmp_path / "artifact_cpu"
    manifest_cpu = save_model_artifact(
        model_cpu, artifact_cpu, tokenizer_sha256="tok", seed=1,
        implementation_commit="test", version_id="cpu_v1")
    model_cuda, loaded_manifest = load_artifact(artifact_cpu, device="cuda")
    assert loaded_manifest == manifest_cpu
    assert all(param.device.type == "cuda" for param in model_cuda.parameters())
    assert model_cuda.tok_emb.weight.dtype == torch.float32
    assert model_cuda.head.weight is model_cuda.tok_emb.weight
    assert state_dict_sha256(model_cuda) == state_dict_sha256(model_cpu)
    model_cuda.eval()
    with torch.no_grad():
        cuda_logits, cuda_loss = model_cuda(x_cpu.cuda(), y_cpu.cuda())
    assert torch.allclose(cuda_logits.cpu(), cpu_logits, atol=1e-5, rtol=1e-4)
    assert torch.allclose(cuda_loss.cpu(), cpu_loss, atol=1e-5, rtol=1e-4)

    artifact_cuda = tmp_path / "artifact_cuda"
    save_model_artifact(model_cuda, artifact_cuda, tokenizer_sha256="tok", seed=2,
                        implementation_commit="test", version_id="cuda_v1")
    model_back_cpu, _ = load_artifact(artifact_cuda, device="cpu")
    assert all(param.device.type == "cpu" for param in model_back_cpu.parameters())
    assert model_back_cpu.head.weight is model_back_cpu.tok_emb.weight
    assert state_dict_sha256(model_back_cpu) == state_dict_sha256(model_cpu)
    model_back_cpu.eval()
    with torch.no_grad():
        back_logits, back_loss = model_back_cpu(x_cpu, y_cpu)
    assert torch.allclose(back_logits, cpu_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(back_loss, cpu_loss, atol=1e-6, rtol=1e-5)

    legacy_cuda_path = tmp_path / "legacy_cuda.pt"
    model_cuda.save(legacy_cuda_path)
    legacy_loaded = GraphCodeModel.load(legacy_cuda_path, device="cpu")
    assert all(param.device.type == "cpu" for param in legacy_loaded.parameters())
    assert state_dict_sha256(legacy_loaded) == state_dict_sha256(model_cpu)


def test_m3_sqlite_index_is_optional_and_manifest_remains_portable(tmp_path):
    parent = make_parent(seed=1026)
    model1 = GraphCodeModel.from_transformer(parent)
    store = GraphArtifactStore(tmp_path / "store")
    manifest1 = store.commit(model1, tokenizer_sha256="tok", seed=1,
                             implementation_commit="test", version_id="v1")
    model2, record = insert_identity_block(model1, first_edge(model1).id, seed=8)
    manifest2 = store.commit(model2, tokenizer_sha256="tok", seed=2,
                             mutation=record, metrics={"loss": 0.5},
                             implementation_commit="test", version_id="v2")
    db_path = tmp_path / "index.sqlite"
    with ArtifactIndex(db_path) as index:
        index.index_store_version(store, "v1")
        index.index_store_version(store, "v2")
        index.record_active("model", store, "v2")
        row = index.version("v2")
        assert row["manifest_sha256"] == manifest2["manifest_sha256"]
        assert row["parent_version"] == "v1"
        assert row["manifest_path"] == "versions/v2/manifest.json"
        assert len(index.nodes("v2")) == len(model2.graph.nodes)
        assert len(index.edges("v2")) == len(model2.graph.edges)
        refs = index.tensor_refs("v2")
        assert any(ref["tensor_name"] == "tok_emb.weight" for ref in refs)
        tied_ref = next(ref for ref in refs if ref["tensor_name"] == "head.weight")
        assert tied_ref["tied_to"] == "tok_emb.weight"
        mutation = index.mutation("v2")
        assert mutation["operation"] == "insert_identity_block"
        assert index.active("model")["version_id"] == "v2"
        # tensor_refs stores hashes/shapes/dtypes only, not weight blobs.
        types = [tuple(row) for row in index.connection.execute(
            "SELECT typeof(tensor_sha256), typeof(shape_json), typeof(dtype), typeof(tied_to) "
            "FROM tensor_refs")]
        assert all(kind != "blob" for row in types for kind in row)

    # Portable manifest/artifact directory loads without the SQLite index.
    portable = tmp_path / "portable_v2"
    shutil.copytree(store.version_path("v2"), portable)
    portable_model, portable_manifest = load_artifact(portable)
    assert portable_manifest == manifest2
    assert state_dict_sha256(portable_model) == state_dict_sha256(model2)
    assert manifest1["version_id"] == "v1"
