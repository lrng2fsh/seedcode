"""M3 extensible concept registry: lightweight metadata separate from lazy checkpoints."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m21.common import load_m21_checkpoint, write_json
from seedcode.meshconcept.m22.world import ConceptSpec, VOCAB_SIZE, apply_concept
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.persistence import state_dict_sha256

REGISTRY_SCHEMA = "meshconcept-m3-concept-registry-v1"


def behavior_grid_probs(model: torch.nn.Module, device: str | torch.device = "cpu") -> np.ndarray:
    """Evaluate a frozen local-role concept model on the 16 generic local value pairs
    (target class, source class). This is a capability descriptor, not a task answer."""
    target_device = torch.device(device)
    pairs = [(t, s) for t in range(VOCAB_SIZE) for s in range(VOCAB_SIZE)]
    target_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=target_device)
    source_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=target_device)
    x = torch.cat([
        F.one_hot(target_t, num_classes=VOCAB_SIZE),
        F.one_hot(source_t, num_classes=VOCAB_SIZE)], dim=1).to(dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        probs = F.softmax(model(x), dim=1).cpu().numpy().astype(np.float32)
    return probs.reshape(VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE)


@dataclass
class ConceptMetadata:
    concept_id: str
    name: str
    checkpoint_directory: str
    model_architecture: dict[str, Any]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    target_role: int | None
    source_role: int | None
    behavior_signature: list[float]          # [16,4] local-role model probabilities
    learned_embedding: list[float] = field(default_factory=list)
    capability_descriptors: dict[str, Any] = field(default_factory=dict)
    training_distribution_summary: dict[str, Any] = field(default_factory=dict)
    competence_measurements: dict[str, Any] = field(default_factory=dict)
    uncertainty_statistics: dict[str, Any] = field(default_factory=dict)
    related_concept_references: list[str] = field(default_factory=list)
    dependency_information: dict[str, Any] = field(default_factory=dict)
    model_version: str = "v1"
    resource_requirements: dict[str, Any] = field(default_factory=dict)
    validation_history: list[dict[str, Any]] = field(default_factory=list)
    state_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConceptMetadata":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in allowed})


class ConceptRegistry:
    """Registry with metadata/checkpoint separation and lazy model loading."""

    def __init__(self, root: str | Path, *, device: str | torch.device = "cpu"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.metadata: dict[str, ConceptMetadata] = {}
        self.order: list[str] = []
        self._model_cache: dict[str, torch.nn.Module] = {}
        self.load_events: list[dict[str, Any]] = []
        self.registration_events: list[dict[str, Any]] = []
        self.metadata_path = self.root / "registry_metadata.json"
        self._persist_metadata = True

    # ------------------------------------------------------------------ persistence
    def save_metadata(self) -> None:
        if not self._persist_metadata:
            return
        payload = {
            "schema_version": REGISTRY_SCHEMA,
            "order": list(self.order),
            "concepts": {cid: self.metadata[cid].to_dict() for cid in self.order},
            "registration_events": self.registration_events,
        }
        write_json(self.metadata_path, payload)

    def load_metadata(self) -> "ConceptRegistry":
        if not self.metadata_path.exists():
            return self
        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != REGISTRY_SCHEMA:
            raise ValueError("unsupported M3 registry metadata schema")
        self.order = list(payload.get("order", []))
        self.metadata = {cid: ConceptMetadata.from_dict(data)
                         for cid, data in payload.get("concepts", {}).items()}
        self.registration_events = list(payload.get("registration_events", []))
        return self

    # ------------------------------------------------------------------ registration
    def _build_model_and_descriptor(
        self, spec: ConceptSpec, checkpoint_directory: Path, model_architecture: Mapping[str, Any],
        *, training_distribution_summary: Mapping[str, Any] | None = None,
        competence: Mapping[str, Any] | None = None,
        validation_history: Sequence[Mapping[str, Any]] | None = None,
        register_embedding: bool = True,
    ) -> ConceptMetadata:
        architecture = dict(model_architecture)
        architecture.setdefault("representation", "local_role")
        model = BM.build_m23_concept_model(architecture, seed=1, device="cpu")
        state, manifest = load_m21_checkpoint(checkpoint_directory, map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
        probs = behavior_grid_probs(model, "cpu")
        checksum = manifest.get("tensor_sha256", state_dict_sha256(state))
        if checksum != state_dict_sha256(model.state_dict()):
            raise ValueError("checkpoint tensor hash mismatch during registration")
        checkpoint_bytes = sum(p.stat().st_size for p in Path(checkpoint_directory).rglob("*")
                               if p.is_file())
        params = int(model.param_count())
        prob_flat = probs.reshape(-1).astype(float).tolist()
        entropy = float(-(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=-1).mean())
        maxprob = float(probs.max(axis=-1).mean())
        # Deterministic lightweight embedding initialized from pooled behavior statistics
        # (no concept id/order/name/rule metadata); learned embedding can be updated later.
        pooled = probs.mean(axis=(0, 1))  # [4]
        transition = probs.reshape(-1, VOCAB_SIZE)
        emb = np.concatenate([
            pooled,
            transition.max(axis=0),
            transition.max(axis=1),
            np.array([float(probs.argmax(axis=-1).mean()) / VOCAB_SIZE,
                      float(entropy), float(maxprob)])]).astype(np.float32)
        concept_id = f"c{int(spec.index)}_{spec.name}"
        meta = ConceptMetadata(
            concept_id=concept_id, name=spec.name,
            checkpoint_directory=str(Path(checkpoint_directory)),
            model_architecture=architecture,
            input_schema={"type": "local_role_onehot", "dim": int(BM.representation_input_dim("local_role")),
                          "variables": ["target", "source"], "classes": VOCAB_SIZE},
            output_schema={"type": "target_class_logits", "classes": VOCAB_SIZE},
            target_role=int(spec.target_var), source_role=int(spec.source_var),
            behavior_signature=prob_flat,
            learned_embedding=emb.tolist() if register_embedding else [],
            capability_descriptors={
                "behavior_grid_shape": [VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE],
                "predicted_grid": probs.argmax(axis=-1).reshape(-1).astype(int).tolist(),
                "mean_max_probability": maxprob,
                "mean_entropy": entropy,
                "target_role": int(spec.target_var), "source_role": int(spec.source_var),
            },
            training_distribution_summary=dict(training_distribution_summary or {}),
            competence_measurements=dict(competence or {}),
            uncertainty_statistics={"mean_max_probability": maxprob, "mean_entropy": entropy},
            related_concept_references=[],
            dependency_information={"standalone": True, "shared_encoder": None,
                                    "requires_role_metadata_for_local_view": True},
            model_version="v1",
            resource_requirements={"param_count": params,
                                   "checkpoint_bytes": checkpoint_bytes,
                                   "device_load_bytes": int(params * 4)},
            validation_history=list(validation_history or []),
            state_sha256=checksum)
        return meta

    def register(
        self, spec: ConceptSpec, checkpoint_directory: str | Path,
        model_architecture: Mapping[str, Any], *, training_distribution_summary=None,
        competence=None, validation_history=None, embedding: Sequence[float] | None = None,
        overwrite: bool = False,
    ) -> ConceptMetadata:
        started = time.perf_counter()
        meta = self._build_model_and_descriptor(
            spec, Path(checkpoint_directory), model_architecture,
            training_distribution_summary=training_distribution_summary,
            competence=competence, validation_history=validation_history,
            register_embedding=embedding is None)
        if embedding is not None:
            meta.learned_embedding = [float(v) for v in embedding]
        if meta.concept_id in self.metadata and not overwrite:
            raise FileExistsError(f"concept already registered: {meta.concept_id}")
        if meta.concept_id not in self.order:
            self.order.append(meta.concept_id)
        self.metadata[meta.concept_id] = meta
        # Related references by behavior-grid cosine similarity excluding self, deterministic.
        self._refresh_related(meta.concept_id)
        self.registration_events.append({
            "concept_id": meta.concept_id, "action": "register",
            "seconds": float(time.perf_counter() - started),
            "metadata_only": True})
        self.save_metadata()
        return meta

    def _refresh_related(self, concept_id: str) -> None:
        meta = self.metadata[concept_id]
        vec = np.asarray(meta.behavior_signature, dtype=np.float64)
        scored = []
        for other_id, other in self.metadata.items():
            if other_id == concept_id:
                continue
            ov = np.asarray(other.behavior_signature, dtype=np.float64)
            sim = float(vec @ ov / max(np.linalg.norm(vec) * np.linalg.norm(ov), 1e-12))
            scored.append((sim, other_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        meta.related_concept_references = [oid for _, oid in scored[:5]]
        for other_id, other in self.metadata.items():
            if other_id == concept_id:
                continue
            other_refs = [r for r in other.related_concept_references if r != concept_id]
            ov = np.asarray(other.behavior_signature, dtype=np.float64)
            sim = float(vec @ ov / max(np.linalg.norm(vec) * np.linalg.norm(ov), 1e-12))
            candidate = (sim, concept_id)
            if candidate[0] > 0.2:
                other_refs.append(concept_id)
            other.related_concept_references = other_refs[:5]

    def remove(self, concept_id: str) -> bool:
        if concept_id not in self.metadata:
            return False
        del self.metadata[concept_id]
        self.order = [cid for cid in self.order if cid != concept_id]
        self._model_cache.pop(concept_id, None)
        for meta in self.metadata.values():
            meta.related_concept_references = [
                r for r in meta.related_concept_references if r != concept_id]
        self.registration_events.append({"concept_id": concept_id, "action": "remove",
                                         "seconds": 0.0, "metadata_only": True})
        self.save_metadata()
        return True

    # ------------------------------------------------------------------ views
    def __len__(self) -> int:
        return len(self.order)

    def ids(self) -> list[str]:
        return list(self.order)

    def entries(self) -> list[ConceptMetadata]:
        return [self.metadata[cid] for cid in self.order]

    def subset(self, count: int | Sequence[str]) -> "ConceptRegistry":
        """In-memory view over the first ``count`` or named concept ids (no metadata write)."""
        ids = self.order[:int(count)] if isinstance(count, int) else list(count)
        view = ConceptRegistry.__new__(ConceptRegistry)
        view.root = self.root
        view.device = self.device
        view.metadata = {cid: self.metadata[cid] for cid in ids}
        view.order = list(ids)
        view._model_cache = {}
        view.load_events = []
        view.registration_events = []
        view.metadata_path = self.metadata_path
        view._persist_metadata = False
        return view

    def role_visible(self, concept_id: str, *, target_visible: bool = True,
                     source_visible: bool = True) -> dict[str, int | None]:
        meta = self.metadata[concept_id]
        return {"target_role": meta.target_role if target_visible else None,
                "source_role": meta.source_role if source_visible else None}

    def behavior_table(self) -> np.ndarray:
        tables = []
        for cid in self.order:
            meta = self.metadata[cid]
            tables.append(np.asarray(meta.behavior_signature, dtype=np.float32).reshape(
                VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE))
        return np.stack(tables, axis=0) if tables else np.zeros((0, 4, 4, 4), dtype=np.float32)

    def embeddings(self) -> np.ndarray:
        vectors = [np.asarray(self.metadata[cid].learned_embedding, dtype=np.float32)
                   for cid in self.order]
        if not vectors:
            return np.zeros((0, 0), dtype=np.float32)
        max_dim = max(len(v) for v in vectors)
        padded = [np.pad(v, (0, max_dim - len(v))) for v in vectors]
        return np.stack(padded, axis=0)

    def set_embedding(self, concept_id: str, embedding: Sequence[float]) -> None:
        self.metadata[concept_id].learned_embedding = [float(v) for v in embedding]
        self.save_metadata()

    def public_views(self, *, user_id: str = "router", target_visible: bool = True,
                     source_visible: bool = True) -> dict[str, Any]:
        """Metadata exposed to a router/executor subject to role visibility."""
        if user_id != "router":
            raise PermissionError("public_views is for router metadata only")
        order = self.ids()
        roles = [self.role_visible(cid, target_visible=target_visible,
                                   source_visible=source_visible) for cid in order]
        return {
            "concept_ids_internal": order,
            "behavior_tables": self.behavior_table(),
            "embeddings": self.embeddings(),
            "target_roles": [r["target_role"] for r in roles],
            "source_roles": [r["source_role"] for r in roles],
            "target_visible": bool(target_visible),
            "source_visible": bool(source_visible),
            "behavior_signatures": np.stack([
                np.asarray(self.metadata[cid].behavior_signature, dtype=np.float32)
                for cid in order], axis=0) if order else np.zeros((0, 64)),
        }

    # ------------------------------------------------------------------ lazy model loading
    def load_model(self, concept_id: str, device: str | torch.device | None = None
                   ) -> torch.nn.Module:
        target = self.device if device is None else torch.device(device)
        if concept_id in self._model_cache:
            return self._model_cache[concept_id]
        started = time.perf_counter()
        meta = self.metadata[concept_id]
        state, manifest = load_m21_checkpoint(meta.checkpoint_directory, map_location="cpu")
        model = BM.build_m23_concept_model(meta.model_architecture, seed=1, device=target)
        model.load_state_dict({k: v.to(target) for k, v in state.items()}, strict=True)
        model.eval()
        elapsed = time.perf_counter() - started
        self._model_cache[concept_id] = model
        self.load_events.append({
            "concept_id": concept_id, "seconds": float(elapsed),
            "checkpoint_bytes": int(meta.resource_requirements.get("checkpoint_bytes", 0))})
        return model

    def unload_model(self, concept_id: str) -> None:
        self._model_cache.pop(concept_id, None)

    def unload_all(self) -> None:
        self._model_cache.clear()

    def loaded_count(self) -> int:
        return len(self._model_cache)

    def metadata_storage_bytes(self) -> int:
        if self.metadata_path.exists():
            return int(self.metadata_path.stat().st_size)
        return len(json.dumps([self.metadata[cid].to_dict() for cid in self.order]).encode())

    def metadata_retrieval_time_ms(self) -> float:
        started = time.perf_counter()
        count = 0
        for cid in self.order:
            meta = self.metadata[cid]
            count += 1 if meta.behavior_signature else 0
        return (time.perf_counter() - started) * 1000.0

    def verify_checkpoints_unchanged(self, baseline_hashes: Mapping[str, str]) -> dict[str, Any]:
        current = {}
        for cid in self.order:
            meta = self.metadata[cid]
            state, manifest = load_m21_checkpoint(meta.checkpoint_directory, map_location="cpu")
            current[cid] = manifest.get("tensor_sha256", state_dict_sha256(state))
        mismatches = [cid for cid in baseline_hashes
                      if cid in current and current[cid] != baseline_hashes[cid]]
        missing = [cid for cid in baseline_hashes if cid not in current]
        return {"unchanged": not mismatches and not missing,
                "mismatches": mismatches, "missing": missing,
                "checked": len(baseline_hashes)}

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": REGISTRY_SCHEMA, "concept_count": len(self),
            "metadata_storage_bytes": self.metadata_storage_bytes(),
            "metadata_retrieval_time_ms": self.metadata_retrieval_time_ms(),
            "checkpoint_bytes_total": int(sum(
                self.metadata[cid].resource_requirements.get("checkpoint_bytes", 0)
                for cid in self.order)),
            "loaded_model_count": self.loaded_count(),
            "registration_events": list(self.registration_events),
            "load_events_count": len(self.load_events),
            "load_seconds_total": float(sum(e["seconds"] for e in self.load_events)),
            "order": list(self.order),
        }


__all__ = ["REGISTRY_SCHEMA", "ConceptMetadata", "ConceptRegistry", "behavior_grid_probs"]
