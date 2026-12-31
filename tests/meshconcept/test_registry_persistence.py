"""Checkpoint serialization, registry operations, loading/unloading and parameter accounting."""
from __future__ import annotations

import copy

import pytest
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.contracts import (
    ContractViolationError, INPUT_CONTRACT, ModelRecord, OUTPUT_CONTRACT,
    UNARY_INPUT_CONTRACT, VECTOR8_SCHEMA_ID,
)
from seedcode.meshconcept.model import MicroModel, build_micro_model
from seedcode.meshconcept.persistence import (
    CheckpointCorruptionError, compute_manifest_sha256, load_micro_model_checkpoint,
    read_manifest, record_from_manifest, save_micro_model_checkpoint, sha256_file,
    state_dict_sha256, verify_checkpoint,
)
from seedcode.meshconcept.registry import (
    InMemoryRegistryStore, JsonRegistryStore, ModelRegistry, RegistryError,
)


def _save(model_id: str, op: str, directory, *, seed: int = 0, unary: bool = False,
          version: str = "1", architecture: MicroArchitectureConfig | None = None,
          overwrite: bool = False):
    config = architecture or MicroArchitectureConfig()
    model = build_micro_model(config, seed=seed)
    manifest = save_micro_model_checkpoint(
        model, directory, model_id=model_id, version=version, seed=seed,
        capabilities=[op],
        input_contract=UNARY_INPUT_CONTRACT if unary else INPUT_CONTRACT,
        output_contract=OUTPUT_CONTRACT, overwrite=overwrite)
    record = record_from_manifest(manifest, str(directory))
    return model, record, manifest


def test_checkpoint_roundtrip_and_tamper_detection(tmp_path):
    model, record, manifest = _save("primitive.add", "add", tmp_path / "add" / "v1", seed=3)
    assert manifest["param_count"] == 552
    assert manifest["schema_version"] == "meshconcept-checkpoint-v1"
    verified = verify_checkpoint(tmp_path / "add" / "v1")
    assert verified["manifest_sha256"] == manifest["manifest_sha256"]
    assert verified["tensor_sha256"] == state_dict_sha256(model.state_dict())
    loaded, loaded_manifest = load_micro_model_checkpoint(tmp_path / "add" / "v1")
    assert loaded_manifest["manifest_sha256"] == manifest["manifest_sha256"]
    x = torch.randn(5, 8)
    model.eval(); loaded.eval()
    with torch.inference_mode():
        assert torch.allclose(model(x), loaded(x), atol=0, rtol=0)
    for original, restored in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(original, restored)
    # Loading does not perturb global RNG state.
    rng_before = torch.get_rng_state()
    load_micro_model_checkpoint(tmp_path / "add" / "v1")
    assert torch.equal(rng_before, torch.get_rng_state())

    # Tamper with weights -> file hash mismatch.
    weights_path = tmp_path / "add" / "v1" / manifest["weights_file"]
    original_bytes = weights_path.read_bytes()
    weights_path.write_bytes(original_bytes + b"tamper")
    with pytest.raises(CheckpointCorruptionError):
        verify_checkpoint(tmp_path / "add" / "v1")
    weights_path.write_bytes(original_bytes)

    # Tamper with manifest content -> manifest hash mismatch.
    manifest_path = tmp_path / "add" / "v1" / "manifest.json"
    original_manifest = manifest_path.read_text(encoding="utf-8")
    tampered = original_manifest.replace('"param_count": 552', '"param_count": 553')
    assert tampered != original_manifest
    manifest_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(CheckpointCorruptionError):
        read_manifest(tmp_path / "add" / "v1")
    manifest_path.write_text(original_manifest, encoding="utf-8")
    assert verify_checkpoint(tmp_path / "add" / "v1")["manifest_sha256"] == manifest[
        "manifest_sha256"]


def test_checkpoint_serialization_preserves_unary_contract_and_architecture(tmp_path):
    config = MicroArchitectureConfig(input_dim=8, hidden_dim=10, output_dim=8,
                                     num_hidden_layers=3)
    _, record, _ = _save("primitive.abs", "abs", tmp_path / "abs", seed=2, unary=True,
                         architecture=config)
    assert record.input_contract.arity == 1
    assert record.input_contract.schema_id == VECTOR8_SCHEMA_ID
    assert record.architecture["num_hidden_layers"] == 3
    assert record.param_count == 8 * 10 + 10 + 10 * 10 + 10 + 10 * 10 + 10 + 10 * 8 + 8
    loaded, manifest = load_micro_model_checkpoint(tmp_path / "abs")
    assert loaded.config == config
    assert manifest["capabilities"] == ["abs"]
    assert manifest["capability_source"] == "manual"


def test_registry_crud_discovery_and_persistence(tmp_path):
    registry_path = tmp_path / "registry.json"
    registry = ModelRegistry(JsonRegistryStore(registry_path))
    _, add_record, _ = _save("primitive.add", "add", tmp_path / "ckpt" / "add", seed=1)
    _, abs_record, _ = _save("primitive.abs", "abs", tmp_path / "ckpt" / "abs", seed=2,
                             unary=True)
    registry.register(add_record)
    registry.register(abs_record)
    assert registry.has("primitive.add")
    assert registry.get("primitive.add").capabilities == ["add"]
    with pytest.raises(RegistryError):
        registry.register(copy.deepcopy(add_record))
    # Discovery by capability and contract.
    assert [r.model_id for r in registry.discover(capability="add")] == ["primitive.add"]
    assert [r.model_id for r in registry.discover(arity=1)] == ["primitive.abs"]
    assert [r.model_id for r in registry.discover(
        input_schema=VECTOR8_SCHEMA_ID, output_schema=VECTOR8_SCHEMA_ID, arity=2)
    ] == ["primitive.add"]
    assert registry.discover(capability="mul") == []
    # Parameter accounting.
    assert registry.total_parameter_count() == 1104
    assert registry.active_parameter_count() == 0
    assert registry.active_model_ids() == []
    assert registry.inactive_model_ids() == ["primitive.abs", "primitive.add"]
    # Replace bumps version and preserves created_at.
    replacement = copy.deepcopy(add_record)
    replacement.training_history = [{"step": 1}]
    registry.register(replacement, replace=True)
    assert registry.get("primitive.add").version == "2"
    assert registry.get("primitive.add").created_at == add_record.created_at
    # Persisted JSON reload: statuses reset from loaded to unloaded, metadata preserved.
    reloaded = ModelRegistry(JsonRegistryStore(registry_path))
    assert set(record.model_id for record in reloaded.list_models()) == {
        "primitive.add", "primitive.abs"}
    assert reloaded.get("primitive.add").version == "2"
    assert reloaded.get("primitive.add").status == "registered"
    assert reloaded.total_parameter_count() == 1104
    # Update metrics and capabilities; retire and remove.
    reloaded.update_metrics("primitive.add", {"test_exact_match": 0.9})
    reloaded.add_capabilities("primitive.add", ["addition"]) 
    assert reloaded.get("primitive.add").evaluation_metrics["test_exact_match"] == 0.9
    assert "addition" in reloaded.get("primitive.add").capabilities
    reloaded.retire("primitive.abs")
    assert reloaded.total_parameter_count() == 552
    assert reloaded.discover(arity=1) == []
    assert len(reloaded.list_models(include_retired=True)) == 2
    reloaded.remove("primitive.abs")
    assert not reloaded.has("primitive.abs")
    # Invalid persisted schema is rejected.
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"schema_version": "nope", "models": {}}', encoding="utf-8")
    with pytest.raises(RegistryError):
        ModelRegistry(JsonRegistryStore(bad_path))


def test_registry_load_unload_and_hash_verification(tmp_path):
    registry_path = tmp_path / "registry.json"
    registry = ModelRegistry(JsonRegistryStore(registry_path))
    _, add_record, manifest = _save("primitive.add", "add", tmp_path / "add", seed=4)
    registry.register(add_record)
    assert registry.get("primitive.add").status == "registered"
    model = registry.load("primitive.add", device="cpu")
    assert registry.is_loaded("primitive.add")
    assert registry.get("primitive.add").status == "loaded"
    assert registry.active_model_ids() == ["primitive.add"]
    assert registry.active_parameter_count() == 552
    assert registry.inactive_model_ids() == []
    # Second load returns the cached object on the same device.
    assert registry.load("primitive.add", device="cpu") is model
    x = torch.randn(3, 8)
    model.eval()
    with torch.inference_mode():
        first = model(x).clone()
    registry.unload("primitive.add")
    assert not registry.is_loaded("primitive.add")
    assert registry.active_parameter_count() == 0
    assert registry.get("primitive.add").status == "unloaded"
    assert registry.inactive_model_ids() == ["primitive.add"]
    reloaded = registry.load("primitive.add", device="cpu")
    reloaded.eval()
    with torch.inference_mode():
        assert torch.equal(first, reloaded(x))
    with pytest.raises(RegistryError):
        registry.get_loaded("primitive.abs")
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(KeyError):
        registry.load("missing")
    # A retired model cannot be loaded or routed.
    registry.unload("primitive.add")
    registry.retire("primitive.add")
    with pytest.raises(RegistryError):
        registry.load("primitive.add")
    # Registry detects checkpoint tampering against recorded hashes.
    _, other_record, other_manifest = _save(
        "primitive.sub", "sub", tmp_path / "sub", seed=5)
    other_record.checkpoint_sha256 = "0" * 64
    registry.register(other_record)
    with pytest.raises(CheckpointCorruptionError):
        registry.load("primitive.sub")


def test_record_validation_rejects_invalid_metadata(tmp_path):
    _, record, _ = _save("primitive.add", "add", tmp_path / "add", seed=0)
    payload = record.to_dict()
    payload["status"] = "unknown"
    with pytest.raises(ValueError):
        ModelRecord.from_dict(payload)
    payload = record.to_dict()
    payload["capability_source"] = "emergent"
    with pytest.raises(ValueError):
        ModelRecord.from_dict(payload)
    payload = record.to_dict()
    payload["capability_source"] = "manual"
    payload["capabilities"] = ["add"]
    assert ModelRecord.from_dict(payload).capabilities == ["add"]


def test_frozen_weight_preservation_when_new_model_is_added(tmp_path):
    registry = ModelRegistry(JsonRegistryStore(tmp_path / "registry.json"))
    old_model, old_record, old_manifest = _save(
        "primitive.add", "add", tmp_path / "models" / "add" / "v1", seed=7)
    registry.register(old_record)
    checkpoint_dir = tmp_path / "models" / "add" / "v1"
    files_before = {
        path.name: sha256_file(path) for path in checkpoint_dir.iterdir() if path.is_file()}
    weights_before = {k: v.clone() for k, v in old_model.state_dict().items()}
    registry.load("primitive.add", device="cpu")
    old_model.eval()
    x = torch.randn(4, 8)
    with torch.inference_mode():
        predictions_before = old_model(x).clone()
    registry.unload("primitive.add")

    # Introduce a new micro-model: train, save and register it.
    new_model = build_micro_model(seed=99)
    with torch.no_grad():
        for parameter in new_model.parameters():
            parameter.add_(0.25)
    new_manifest = save_micro_model_checkpoint(
        new_model, tmp_path / "models" / "sub" / "v1", model_id="primitive.sub",
        capabilities=["sub"], seed=99)
    registry.register(record_from_manifest(new_manifest, str(tmp_path / "models" / "sub" / "v1")))
    assert registry.total_parameter_count() == 1104

    files_after = {
        path.name: sha256_file(path) for path in checkpoint_dir.iterdir() if path.is_file()}
    assert files_before == files_after
    manifest_after = verify_checkpoint(checkpoint_dir)
    assert manifest_after["manifest_sha256"] == old_manifest["manifest_sha256"]
    assert manifest_after["tensor_sha256"] == old_manifest["tensor_sha256"]
    reloaded = registry.load("primitive.add", device="cpu")
    reloaded.eval()
    with torch.inference_mode():
        predictions_after = reloaded(x)
    assert torch.equal(predictions_before, predictions_after)
    for key, value in old_model.state_dict().items():
        assert torch.equal(weights_before[key], value)
    # The new model exists independently: parameters are distinct objects.
    assert all(a is not b for a, b in zip(old_model.parameters(), new_model.parameters()))
    assert registry.discover(capability="add")[0].checkpoint_sha256 == old_record.checkpoint_sha256
