"""Graph checkpoint and versioned artifact persistence (M1 compatibility + M3).

M1 checkpoints remain loadable through ``load_graph_model`` (legacy torch
format, with explicit verified migration of v1 graphs).  M3 artifacts use
immutable canonical ``graph.json``, ``weights.safetensors`` (with tied-weight
reconstruction), and a self-hashing ``manifest.json``.  ``GraphArtifactStore``
stores immutable versions and promotes/rolls back only via an atomic pointer.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from seedcode.neural_graph.morphism import state_dict_sha256
from seedcode.neural_graph.schema import (
    GRAPH_SCHEMA_VERSION, GraphSpec, canonical_json, migrate_graph_dict,
)
from seedcode.neural_graph.validation import MAX_GRAPH_PARAMETERS, validate_graph_spec

CHECKPOINT_SCHEMA_VERSION = "adaptive-neural-graph-checkpoint-v1"
ARTIFACT_SCHEMA_VERSION = "adaptive-neural-graph-artifact-v1"
MANIFEST_SCHEMA_VERSION = "adaptive-neural-graph-manifest-v1"
ACTIVE_POINTER_SCHEMA_VERSION = "adaptive-neural-graph-active-v1"
VERSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
TIED_WEIGHT_KEYS = (("head.weight", "tok_emb.weight"),)
REQUIRED_MANIFEST_KEYS = frozenset({
    "manifest_schema_version", "version_id", "graph_schema_version",
    "graph_sha256", "graph_file_sha256", "tensor_sha256", "tensor_format",
    "weights_file", "weights_sha256", "tied_weight_keys", "dtype", "config",
    "tokenizer_sha256", "seed", "parent_version", "parent_manifest_sha256",
    "parent_graph_sha256", "parent_checkpoint_sha256", "mutation", "metrics",
    "implementation_commit", "max_parameters", "manifest_sha256",
})
REQUIRED_POINTER_KEYS = frozenset({"schema_version", "version_id", "manifest_sha256"})


class ArtifactError(ValueError):
    """Base class for versioned artifact errors."""


class ArtifactCorruptionError(ArtifactError):
    """Raised when hashes or manifest contents fail verification."""


class ArtifactIncompleteError(ArtifactError):
    """Raised when an artifact or pointer is missing or incomplete."""


@contextmanager
def preserve_rng_state():
    """Restore global CPU/CUDA RNG state on exit (including on errors)."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: str | Path, writer: Callable[[Path], None]) -> None:
    """Write via a same-directory temporary file, fsync, then atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle_tmp, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(handle_tmp)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        if not tmp.exists():
            raise ArtifactIncompleteError(f"Writer did not create {tmp}")
        with open(tmp, "r+b") as handle:
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_bytes(path: str | Path, data: bytes) -> None:
    _atomic_write(path, lambda tmp: tmp.write_bytes(data))


def _atomic_write_json(path: str | Path, value: Any) -> None:
    payload = canonical_json(value).encode("utf-8")
    _atomic_write_bytes(path, payload)


def _safetensors_torch():
    try:
        from safetensors.torch import load_file, save_file
    except ImportError as exc:  # pragma: no cover - exercised only without optional dep
        raise ImportError(
            "safetensors is required for versioned graph artifacts; "
            "install 'seedcode[graph]' or 'safetensors>=0.4'") from exc
    return save_file, load_file


def _save_safetensors_file(tensors: Mapping[str, torch.Tensor], path: Path,
                           metadata: Mapping[str, str] | None = None) -> None:
    save_file, _ = _safetensors_torch()
    save_file(dict(tensors), str(path), metadata=dict(metadata or {}))


def _load_safetensors_file(path: Path, *, device: str = "cpu") -> dict[str, torch.Tensor]:
    _, load_file = _safetensors_torch()
    return load_file(str(path), device=device)


def detect_implementation_commit() -> str:
    """Best-effort git HEAD lookup for manifest implementation commit."""
    try:
        root = Path(__file__).resolve().parents[2]
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True,
            stderr=subprocess.DEVNULL, timeout=3)
        commit = output.strip()
        return commit or "unknown"
    except Exception:
        return "unknown"


def _validate_max_parameters(value, *, name: str = "max_parameters") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


# ---------------------------------------------------------------------------
# M1-compatible legacy checkpoint format
# ---------------------------------------------------------------------------

def save_graph_model(model, path: str | Path) -> None:
    path = Path(path)
    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "graph": model.graph.to_dict(),
        "graph_sha256": model.graph.sha256,
        "state_dict": model.state_dict(),
        "max_parameters": getattr(model, "max_parameters", MAX_GRAPH_PARAMETERS),
    }
    _atomic_write(path, lambda tmp: torch.save(payload, tmp))


def load_graph_model(path: str | Path, *, device: str = "cpu",
                     max_parameters: int | None = None):
    path = Path(path)
    if path.is_dir():
        return load_model_artifact(path, device=device, max_parameters=max_parameters)
    from seedcode.neural_graph.model import GraphCodeModel

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Older PyTorch versions do not expose weights_only.
        data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or data.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported graph checkpoint schema")
    if not {"graph", "graph_sha256", "state_dict"} <= set(data):
        raise ValueError("Incomplete graph checkpoint")
    if not isinstance(data["graph_sha256"], str):
        raise ValueError("Invalid graph hash")
    spec = migrate_graph_dict(data["graph"], expected_sha256=data["graph_sha256"])
    if max_parameters is None:
        budget = data.get("max_parameters", MAX_GRAPH_PARAMETERS)
    else:
        budget = max_parameters
    budget = _validate_max_parameters(budget)
    validate_graph_spec(spec, max_parameters=budget)
    state = data["state_dict"]
    if not isinstance(state, Mapping) or not all(
            isinstance(key, str) and torch.is_tensor(value)
            for key, value in state.items()):
        raise ValueError("Invalid graph checkpoint state dict")
    dtype = next((t.dtype for t in state.values() if t.is_floating_point()), torch.float32)
    with preserve_rng_state():
        model = GraphCodeModel(spec, max_parameters=budget).to(device=device, dtype=dtype)
        model.load_state_dict(state, strict=True)
        model.head.weight = model.tok_emb.weight
    return model


# ---------------------------------------------------------------------------
# M3 immutable artifact files
# ---------------------------------------------------------------------------

def _validate_version_id(version_id: str) -> str:
    if (not isinstance(version_id, str) or not VERSION_ID_RE.fullmatch(version_id)
            or ".." in version_id):
        raise ValueError(f"Invalid artifact version id: {version_id!r}")
    return version_id


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _set_tied_parameter(model, child_key: str, source_key: str) -> None:
    child_module_name, child_attr = child_key.rsplit(".", 1)
    source_module_name, source_attr = source_key.rsplit(".", 1)
    child_module = model.get_submodule(child_module_name)
    source_module = model.get_submodule(source_module_name)
    setattr(child_module, child_attr, getattr(source_module, source_attr))


def _materialize_artifact(
    model,
    directory: Path,
    *,
    tokenizer_sha256: str,
    seed: int,
    parent_version: str | None,
    parent_manifest_sha256: str | None,
    parent_graph_sha256: str | None,
    parent_checkpoint_sha256: str | None,
    mutation: Any,
    metrics: Any,
    implementation_commit: str | None,
    version_id: str | None,
    max_parameters: int | None,
) -> dict[str, Any]:
    from seedcode.neural_graph.model import GraphCodeModel

    if not isinstance(model, GraphCodeModel):
        raise TypeError("model must be a GraphCodeModel")
    if not isinstance(tokenizer_sha256, str) or not tokenizer_sha256:
        raise ValueError("tokenizer_sha256 must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if implementation_commit is None:
        implementation_commit = detect_implementation_commit()
    if not isinstance(implementation_commit, str) or not implementation_commit:
        raise ValueError("implementation_commit must be a non-empty string")
    if parent_version is not None:
        _validate_version_id(parent_version)
    for name, value in (
        ("parent_manifest_sha256", parent_manifest_sha256),
        ("parent_graph_sha256", parent_graph_sha256),
        ("parent_checkpoint_sha256", parent_checkpoint_sha256),
    ):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{name} must be a string or None")
    if mutation is not None:
        if hasattr(mutation, "to_dict"):
            mutation = mutation.to_dict()
        if not isinstance(mutation, Mapping):
            raise TypeError("mutation must be a MorphismRecord, mapping or None")
        mutation = dict(mutation)
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    metrics = dict(metrics)
    budget = (getattr(model, "max_parameters", MAX_GRAPH_PARAMETERS)
              if max_parameters is None else max_parameters)
    budget = _validate_max_parameters(budget)
    validate_graph_spec(model.graph, max_parameters=budget)

    directory.mkdir(parents=True, exist_ok=True)
    graph_bytes = model.graph.canonical_json().encode("utf-8")
    graph_sha = model.graph.sha256
    graph_file_sha = _sha256_bytes(graph_bytes)
    _atomic_write_bytes(directory / "graph.json", graph_bytes)

    state = model.state_dict()
    full_state_hash = state_dict_sha256(state)
    tied_weight_keys: list[list[str]] = []
    omitted: set[str] = set()
    for child_key, source_key in TIED_WEIGHT_KEYS:
        if child_key in state:
            if source_key not in state:
                raise ValueError(f"Tied key {child_key} has no source {source_key}")
            if not torch.equal(state[child_key], state[source_key]):
                raise ValueError(f"Tied weights differ for {child_key} and {source_key}")
            tied_weight_keys.append([child_key, source_key])
            omitted.add(child_key)
    tensors_to_save = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in sorted(state.items()) if name not in omitted
    }
    weights_path = directory / "weights.safetensors"

    def save_weights(tmp: Path) -> None:
        _save_safetensors_file(
            tensors_to_save, tmp,
            metadata={"format": "pt", "graph_sha256": graph_sha,
                      "tensor_sha256": full_state_hash})

    _atomic_write(weights_path, save_weights)
    weights_sha = _sha256_file(weights_path)
    float_dtypes = [t.dtype for t in state.values() if torch.is_tensor(t) and t.is_floating_point()]
    dtype = str(float_dtypes[0] if float_dtypes else torch.float32)

    core = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "graph_schema_version": model.graph.schema_version,
        "graph_sha256": graph_sha,
        "graph_file_sha256": graph_file_sha,
        "tensor_sha256": full_state_hash,
        "tensor_format": "safetensors",
        "weights_file": "weights.safetensors",
        "weights_sha256": weights_sha,
        "tied_weight_keys": tied_weight_keys,
        "dtype": dtype,
        "config": model.graph.config_dict(),
        "tokenizer_sha256": tokenizer_sha256,
        "seed": seed,
        "parent_version": parent_version,
        "parent_manifest_sha256": parent_manifest_sha256,
        "parent_graph_sha256": parent_graph_sha256,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "mutation": mutation,
        "metrics": metrics,
        "implementation_commit": implementation_commit,
        "max_parameters": budget,
    }
    if version_id is None:
        version_id = "v_" + hashlib.sha256(
            canonical_json(core).encode("utf-8")).hexdigest()[:16]
    else:
        version_id = _validate_version_id(version_id)
    manifest = dict(core)
    manifest["version_id"] = version_id
    manifest = json.loads(canonical_json(manifest))
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    _atomic_write_json(directory / "manifest.json", manifest)
    return manifest


def save_model_artifact(
    model,
    directory: str | Path,
    *,
    tokenizer_sha256: str,
    seed: int,
    parent_version: str | None = None,
    parent_manifest_sha256: str | None = None,
    parent_graph_sha256: str | None = None,
    parent_checkpoint_sha256: str | None = None,
    mutation: Any = None,
    metrics: Any = None,
    implementation_commit: str | None = None,
    version_id: str | None = None,
    max_parameters: int | None = None,
) -> dict[str, Any]:
    """Atomically publish one immutable artifact directory."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ArtifactError(f"Artifact directory already exists: {directory}")
    staging = Path(tempfile.mkdtemp(
        prefix=f".{directory.name}.", suffix=".tmp", dir=str(directory.parent)))
    try:
        manifest = _materialize_artifact(
            model, staging, tokenizer_sha256=tokenizer_sha256, seed=seed,
            parent_version=parent_version,
            parent_manifest_sha256=parent_manifest_sha256,
            parent_graph_sha256=parent_graph_sha256,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            mutation=mutation, metrics=metrics,
            implementation_commit=implementation_commit,
            version_id=version_id, max_parameters=max_parameters)
        os.replace(staging, directory)
        staging = None
        return manifest
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def read_manifest(directory_or_manifest: str | Path) -> dict[str, Any]:
    path = Path(directory_or_manifest)
    manifest_path = path / "manifest.json" if path.is_dir() else path
    if not manifest_path.exists():
        raise ArtifactIncompleteError(f"Manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactCorruptionError(f"Invalid manifest JSON: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ArtifactCorruptionError("Manifest must be a JSON object")
    if set(manifest) != REQUIRED_MANIFEST_KEYS:
        missing = REQUIRED_MANIFEST_KEYS - set(manifest)
        extra = set(manifest) - REQUIRED_MANIFEST_KEYS
        raise ArtifactCorruptionError(
            f"Manifest keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    if manifest["manifest_schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ArtifactCorruptionError("Unsupported manifest schema version")
    if not isinstance(manifest["manifest_sha256"], str):
        raise ArtifactCorruptionError("Invalid manifest hash")
    _validate_version_id(manifest["version_id"])
    if compute_manifest_sha256(manifest) != manifest["manifest_sha256"]:
        raise ArtifactCorruptionError("Manifest content hash mismatch")
    if manifest["tensor_format"] != "safetensors":
        raise ArtifactCorruptionError("Unsupported tensor format")
    if manifest["weights_file"] != "weights.safetensors":
        raise ArtifactCorruptionError("Invalid weights file reference")
    _validate_max_parameters(manifest["max_parameters"], name="manifest max_parameters")
    if not isinstance(manifest["tokenizer_sha256"], str) or not manifest["tokenizer_sha256"]:
        raise ArtifactCorruptionError("Invalid tokenizer hash")
    if isinstance(manifest["seed"], bool) or not isinstance(manifest["seed"], int):
        raise ArtifactCorruptionError("Invalid seed")
    if not isinstance(manifest["implementation_commit"], str) or not manifest["implementation_commit"]:
        raise ArtifactCorruptionError("Invalid implementation commit")
    if not isinstance(manifest["config"], Mapping):
        raise ArtifactCorruptionError("Invalid config")
    if manifest["mutation"] is not None and not isinstance(manifest["mutation"], Mapping):
        raise ArtifactCorruptionError("Invalid mutation")
    if not isinstance(manifest["metrics"], Mapping):
        raise ArtifactCorruptionError("Invalid metrics")
    if not isinstance(manifest["tied_weight_keys"], list):
        raise ArtifactCorruptionError("Invalid tied weight metadata")
    for pair in manifest["tied_weight_keys"]:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(item, str) and item for item in pair)):
            raise ArtifactCorruptionError("Invalid tied weight pair")
    return manifest


def _verify_manifest_graph(manifest: Mapping[str, Any], directory: Path) -> GraphSpec:
    graph_path = directory / "graph.json"
    if not graph_path.exists():
        raise ArtifactIncompleteError(f"Graph file missing: {graph_path}")
    raw = graph_path.read_bytes()
    if _sha256_bytes(raw) != manifest["graph_file_sha256"]:
        raise ArtifactCorruptionError("Graph file hash mismatch")
    try:
        graph_data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ArtifactCorruptionError("Invalid graph JSON") from exc
    if not isinstance(graph_data, dict):
        raise ArtifactCorruptionError("Invalid graph object")
    if graph_data.get("schema_version") != manifest["graph_schema_version"]:
        raise ArtifactCorruptionError("Manifest graph schema version mismatch")
    spec = migrate_graph_dict(graph_data, expected_sha256=manifest["graph_sha256"])
    if spec.config_dict() != manifest["config"]:
        raise ArtifactCorruptionError("Manifest config does not match graph config")
    return spec


def _verify_weights(manifest: Mapping[str, Any], directory: Path):
    weights_path = directory / manifest["weights_file"]
    if not weights_path.exists():
        raise ArtifactIncompleteError(f"Weights file missing: {weights_path}")
    if _sha256_file(weights_path) != manifest["weights_sha256"]:
        raise ArtifactCorruptionError("Weights file hash mismatch")
    try:
        tensors = _load_safetensors_file(weights_path, device="cpu")
    except Exception as exc:
        raise ArtifactCorruptionError("Corrupted safetensors weights") from exc
    if not isinstance(tensors, dict) or not all(
            isinstance(key, str) and torch.is_tensor(value)
            for key, value in tensors.items()):
        raise ArtifactCorruptionError("Invalid safetensors tensor map")
    full_state = dict(tensors)
    for pair in manifest["tied_weight_keys"]:
        child_key, source_key = pair
        if child_key in tensors:
            raise ArtifactCorruptionError(
                f"Tied key {child_key} must be omitted from safetensors and reconstructed")
        if source_key not in tensors:
            raise ArtifactCorruptionError(f"Missing tied source tensor {source_key}")
        full_state[child_key] = tensors[source_key]
    if state_dict_sha256(full_state) != manifest["tensor_sha256"]:
        raise ArtifactCorruptionError("Tensor state hash mismatch")
    float_dtypes = [tensor.dtype for tensor in tensors.values()
                    if torch.is_tensor(tensor) and tensor.is_floating_point()]
    actual_dtype = str(float_dtypes[0] if float_dtypes else torch.float32)
    if actual_dtype != manifest["dtype"]:
        raise ArtifactCorruptionError("Tensor dtype does not match manifest")
    return tensors, full_state


def verify_artifact(directory: str | Path, *, verify_tensors: bool = True) -> dict[str, Any]:
    directory = Path(directory)
    manifest = read_manifest(directory)
    spec = _verify_manifest_graph(manifest, directory)
    validate_graph_spec(spec, max_parameters=manifest["max_parameters"])
    if verify_tensors:
        _verify_weights(manifest, directory)
    return manifest


def load_artifact(directory: str | Path, *, device: str = "cpu",
                  max_parameters: int | None = None):
    """Validate hashes and load ``(GraphCodeModel, manifest)`` with RNG preserved."""
    from seedcode.neural_graph.model import GraphCodeModel

    directory = Path(directory)
    manifest = read_manifest(directory)
    spec = _verify_manifest_graph(manifest, directory)
    budget = (manifest["max_parameters"] if max_parameters is None
              else _validate_max_parameters(max_parameters))
    validate_graph_spec(spec, max_parameters=budget)
    tensors, full_state = _verify_weights(manifest, directory)
    float_dtypes = [tensor.dtype for tensor in tensors.values() if tensor.is_floating_point()]
    dtype = float_dtypes[0] if float_dtypes else torch.float32
    with preserve_rng_state():
        model = GraphCodeModel(spec, max_parameters=budget).to(device=device, dtype=dtype)
        expected_keys = set(model.state_dict())
        if set(full_state) != expected_keys:
            raise ArtifactCorruptionError("Tensor keys do not match graph model")
        model.load_state_dict(full_state, strict=True)
        for child_key, source_key in manifest["tied_weight_keys"]:
            _set_tied_parameter(model, child_key, source_key)
        if state_dict_sha256(model) != manifest["tensor_sha256"]:
            raise ArtifactCorruptionError("Loaded tensor state hash mismatch")
    return model, manifest


def load_model_artifact(directory: str | Path, *, device: str = "cpu",
                        max_parameters: int | None = None):
    model, _ = load_artifact(directory, device=device, max_parameters=max_parameters)
    return model


# ---------------------------------------------------------------------------
# Version store with atomic active pointer/rollback
# ---------------------------------------------------------------------------

_AUTO_PARENT = object()


class GraphArtifactStore:
    """Immutable version directories plus atomic active pointer for rollback."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.active_path = self.root / "active.json"

    def version_path(self, version_id: str) -> Path:
        _validate_version_id(version_id)
        return self.versions_dir / version_id

    def _read_pointer(self):
        if not self.active_path.exists():
            return None
        try:
            pointer = json.loads(self.active_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ArtifactCorruptionError("Invalid active pointer JSON") from exc
        if not isinstance(pointer, dict) or set(pointer) != REQUIRED_POINTER_KEYS:
            raise ArtifactCorruptionError("Invalid active pointer object")
        if pointer["schema_version"] != ACTIVE_POINTER_SCHEMA_VERSION:
            raise ArtifactCorruptionError("Unsupported active pointer schema")
        version_id = _validate_version_id(pointer["version_id"])
        manifest_path = self.version_path(version_id)
        manifest = read_manifest(manifest_path)
        if manifest["manifest_sha256"] != pointer["manifest_sha256"]:
            raise ArtifactCorruptionError("Active pointer manifest hash mismatch")
        return version_id, manifest

    def active_version(self) -> str | None:
        pointer = self._read_pointer()
        return pointer[0] if pointer is not None else None

    def _write_pointer(self, manifest: Mapping[str, Any]) -> None:
        pointer = {
            "schema_version": ACTIVE_POINTER_SCHEMA_VERSION,
            "version_id": manifest["version_id"],
            "manifest_sha256": manifest["manifest_sha256"],
        }
        _atomic_write_json(self.active_path, pointer)

    def commit(
        self,
        model,
        *,
        tokenizer_sha256: str,
        seed: int,
        parent_version: Any = _AUTO_PARENT,
        parent_manifest_sha256: str | None = None,
        parent_graph_sha256: str | None = None,
        parent_checkpoint_sha256: str | None = None,
        mutation: Any = None,
        metrics: Any = None,
        implementation_commit: str | None = None,
        version_id: str | None = None,
        max_parameters: int | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        if parent_version is _AUTO_PARENT:
            pointer = self._read_pointer()
            parent_version = pointer[0] if pointer is not None else None
        elif parent_version is not None:
            parent_version = _validate_version_id(parent_version)
        mutation_mapping = None
        if mutation is not None:
            if hasattr(mutation, "to_dict"):
                mutation_mapping = mutation.to_dict()
            elif isinstance(mutation, Mapping):
                mutation_mapping = dict(mutation)
            else:
                raise TypeError("mutation must be a MorphismRecord, mapping or None")

        parent_manifest = None
        if parent_version is not None:
            parent_manifest = verify_artifact(
                self.version_path(parent_version), verify_tensors=True)
            if (parent_manifest_sha256 is not None
                    and parent_manifest_sha256 != parent_manifest["manifest_sha256"]):
                raise ArtifactError("Parent manifest hash does not match parent version")
            if (parent_graph_sha256 is not None
                    and parent_graph_sha256 != parent_manifest["graph_sha256"]):
                raise ArtifactError("Parent graph hash does not match parent version")
            if (parent_checkpoint_sha256 is not None
                    and parent_checkpoint_sha256 != parent_manifest["tensor_sha256"]):
                raise ArtifactError("Parent checkpoint tensor hash does not match parent version")
            parent_manifest_sha256 = parent_manifest["manifest_sha256"]
            parent_graph_sha256 = parent_manifest["graph_sha256"]
            parent_checkpoint_sha256 = parent_manifest["tensor_sha256"]
            if mutation_mapping is not None:
                declared_graph = mutation_mapping.get("parent_graph_sha256")
                declared_tensor = mutation_mapping.get("parent_checkpoint_sha256")
                if (declared_graph is not None
                        and declared_graph != parent_manifest["graph_sha256"]):
                    raise ArtifactError("Mutation parent graph hash does not match parent version")
                if (declared_tensor is not None
                        and declared_tensor != parent_manifest["tensor_sha256"]):
                    raise ArtifactError("Mutation parent tensor hash does not match parent version")
        else:
            if any(value is not None for value in (
                    parent_manifest_sha256, parent_graph_sha256, parent_checkpoint_sha256)):
                raise ArtifactError("Root artifact cannot declare parent hashes without parent_version")
            if mutation_mapping is not None and (
                    mutation_mapping.get("parent_graph_sha256") is not None
                    or mutation_mapping.get("parent_checkpoint_sha256") is not None):
                raise ArtifactError("Root artifact mutation cannot declare parent hashes")

        staging = Path(tempfile.mkdtemp(
            prefix=".staging-", suffix=".tmp", dir=str(self.versions_dir)))
        try:
            manifest = _materialize_artifact(
                model, staging, tokenizer_sha256=tokenizer_sha256, seed=seed,
                parent_version=parent_version,
                parent_manifest_sha256=parent_manifest_sha256,
                parent_graph_sha256=parent_graph_sha256,
                parent_checkpoint_sha256=parent_checkpoint_sha256,
                mutation=mutation, metrics=metrics,
                implementation_commit=implementation_commit,
                version_id=version_id, max_parameters=max_parameters)
            final_dir = self.version_path(manifest["version_id"])
            if final_dir.exists():
                existing = verify_artifact(final_dir, verify_tensors=True)
                if existing["manifest_sha256"] != manifest["manifest_sha256"]:
                    raise ArtifactError(
                        f"Version {manifest['version_id']} already exists with different manifest")
                shutil.rmtree(staging)
                staging = None
            else:
                os.replace(staging, final_dir)
                staging = None
            if activate:
                self._write_pointer(manifest)
            return manifest
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def read_manifest(self, version_id: str) -> dict[str, Any]:
        return read_manifest(self.version_path(version_id))

    def verify_lineage(self, version_id: str | None = None, *,
                       verify_tensors: bool = True) -> tuple[dict[str, Any], ...]:
        """Verify every ancestor manifest, graph, tensor and parent hash link."""
        if version_id is None:
            pointer = self._read_pointer()
            if pointer is None:
                raise ArtifactIncompleteError("No active graph version")
            version_id = pointer[0]
        version_id = _validate_version_id(version_id)
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current: str | None = version_id
        while current is not None:
            if current in seen:
                raise ArtifactCorruptionError("Cycle in artifact lineage")
            seen.add(current)
            directory = self.version_path(current)
            manifest = verify_artifact(directory, verify_tensors=verify_tensors)
            parent_version = manifest.get("parent_version")
            if parent_version is None:
                for key in ("parent_manifest_sha256", "parent_graph_sha256",
                            "parent_checkpoint_sha256"):
                    if manifest.get(key) is not None:
                        raise ArtifactCorruptionError(
                            f"Root artifact {current} has unexpected {key}")
                mutation = manifest.get("mutation")
                if isinstance(mutation, Mapping) and (
                        mutation.get("parent_graph_sha256") is not None
                        or mutation.get("parent_checkpoint_sha256") is not None):
                    raise ArtifactCorruptionError(
                        f"Root artifact {current} mutation declares parent hashes")
            else:
                parent_version = _validate_version_id(parent_version)
                if parent_version not in seen:
                    parent_directory = self.version_path(parent_version)
                    if not parent_directory.exists():
                        raise ArtifactIncompleteError(
                            f"Parent version missing: {parent_version}")
                    parent_manifest = verify_artifact(
                        parent_directory, verify_tensors=verify_tensors)
                    if manifest.get("parent_manifest_sha256") != parent_manifest["manifest_sha256"]:
                        raise ArtifactCorruptionError(
                            f"Parent manifest hash chain mismatch for {current}")
                    if manifest.get("parent_graph_sha256") != parent_manifest["graph_sha256"]:
                        raise ArtifactCorruptionError(
                            f"Parent graph hash chain mismatch for {current}")
                    if manifest.get("parent_checkpoint_sha256") != parent_manifest["tensor_sha256"]:
                        raise ArtifactCorruptionError(
                            f"Parent tensor hash chain mismatch for {current}")
                    mutation = manifest.get("mutation")
                    if isinstance(mutation, Mapping):
                        declared_graph = mutation.get("parent_graph_sha256")
                        declared_tensor = mutation.get("parent_checkpoint_sha256")
                        if (declared_graph is not None
                                and declared_graph != parent_manifest["graph_sha256"]):
                            raise ArtifactCorruptionError(
                                f"Mutation parent graph mismatch for {current}")
                        if (declared_tensor is not None
                                and declared_tensor != parent_manifest["tensor_sha256"]):
                            raise ArtifactCorruptionError(
                                f"Mutation parent tensor mismatch for {current}")
            chain.append(manifest)
            current = manifest.get("parent_version")
        chain.reverse()
        return tuple(chain)

    def verify(self, version_id: str | None = None, *, verify_tensors: bool = True,
               verify_lineage: bool = True) -> dict[str, Any]:
        pointer_manifest = None
        if version_id is None:
            pointer = self._read_pointer()
            if pointer is None:
                raise ArtifactIncompleteError("No active graph version")
            version_id, pointer_manifest = pointer
        manifest = verify_artifact(self.version_path(version_id),
                                   verify_tensors=verify_tensors)
        if verify_lineage:
            lineage = self.verify_lineage(version_id, verify_tensors=verify_tensors)
            manifest = lineage[-1]
        if pointer_manifest is not None and manifest["manifest_sha256"] != pointer_manifest["manifest_sha256"]:
            raise ArtifactCorruptionError("Active pointer manifest hash mismatch")
        return manifest

    def activate(self, version_id: str) -> dict[str, Any]:
        verify_artifact(self.version_path(version_id), verify_tensors=True)
        manifest = self.verify_lineage(version_id, verify_tensors=True)[-1]
        self._write_pointer(manifest)
        return manifest

    def rollback(self, target_version: str | None = None) -> dict[str, Any]:
        pointer = self._read_pointer()
        if pointer is None:
            raise ArtifactIncompleteError("No active version to roll back from")
        active_version_id, active_manifest = pointer
        if target_version is None:
            target_version = active_manifest.get("parent_version")
            if not target_version:
                raise ArtifactError("Active version has no parent version to roll back to")
        target_version = _validate_version_id(target_version)
        if target_version == active_version_id:
            return self.activate(target_version)
        return self.activate(target_version)

    def load(self, version_id: str | None = None, *, device: str = "cpu",
             max_parameters: int | None = None, verify_lineage: bool = True):
        pointer_manifest = None
        if version_id is None:
            pointer = self._read_pointer()
            if pointer is None:
                raise ArtifactIncompleteError("No active graph version")
            version_id, pointer_manifest = pointer
        model, manifest = load_artifact(
            self.version_path(version_id), device=device, max_parameters=max_parameters)
        if verify_lineage:
            manifest = self.verify_lineage(version_id, verify_tensors=True)[-1]
        if pointer_manifest is not None and manifest["manifest_sha256"] != pointer_manifest["manifest_sha256"]:
            raise ArtifactCorruptionError("Active pointer manifest hash mismatch")
        return model, manifest

    def list_versions(self) -> tuple[str, ...]:
        if not self.versions_dir.exists():
            return ()
        versions = []
        for entry in sorted(self.versions_dir.iterdir()):
            if entry.is_dir() and not entry.name.startswith(".") and (entry / "manifest.json").exists():
                versions.append(entry.name)
        return tuple(versions)

    def lineage(self, version_id: str | None = None) -> tuple[dict[str, Any], ...]:
        if version_id is None:
            pointer = self._read_pointer()
            if pointer is None:
                raise ArtifactIncompleteError("No active graph version")
            version_id = pointer[0]
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current = _validate_version_id(version_id)
        while current is not None:
            if current in seen:
                raise ArtifactCorruptionError("Cycle in version lineage")
            seen.add(current)
            manifest = read_manifest(self.version_path(current))
            chain.append(manifest)
            current = manifest.get("parent_version")
        chain.reverse()
        return tuple(chain)
