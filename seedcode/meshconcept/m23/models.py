"""M2.3 representation, mesh/modular training, sequence evaluation and uncertainty tools.

Reuses M2.2 world/model primitives without modifying them. Representation modes are generic
architectural views; any role-based view uses only declared concept metadata (target/source
variable roles), never transition rules or answers, and is provided to role-aware baseline
models as well.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seedcode.core.runtime import get_device, set_seed
from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.m21.common import (
    ResourceTracker, load_m21_checkpoint, mean_std, save_m21_checkpoint,
)
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22ModularNet, M22TrainSpec, _lr, _make_optimizer
from seedcode.meshconcept.m22.world import (
    ConceptSequenceSuite, ConceptSpec, N_VARIABLES, STATE_DIM, VOCAB_SIZE,
    apply_concept, encode_states,
)
from seedcode.meshconcept.model import MicroModel, build_micro_model
from seedcode.meshconcept.persistence import state_dict_sha256

REPRESENTATION_MODES = ("flat", "canonical_all", "local_role", "local_relative")


def representation_input_dim(mode: str) -> int:
    if mode in ("flat", "canonical_all"):
        return STATE_DIM
    if mode == "local_role":
        return 2 * VOCAB_SIZE
    if mode == "local_relative":
        return 3 * VOCAB_SIZE
    raise ValueError(f"unknown representation mode: {mode}")


def _canonical_order(concept: ConceptSpec) -> list[int]:
    return [int(concept.target_var), int(concept.source_var)] + [
        i for i in range(N_VARIABLES)
        if i not in (int(concept.target_var), int(concept.source_var))]


def encode_for_concept(states: np.ndarray, concept: ConceptSpec, mode: str,
                       device: str | torch.device = "cpu") -> torch.Tensor:
    states = np.asarray(states, dtype=np.int64)
    if states.ndim == 1:
        states = states.reshape(1, -1)
    if mode == "flat":
        return encode_states(states, device=device)
    if mode == "canonical_all":
        order = _canonical_order(concept)
        return encode_states(states[:, order], device=device)
    target = states[:, int(concept.target_var)]
    source = states[:, int(concept.source_var)]
    if mode == "local_role":
        target_t = F.one_hot(torch.from_numpy(target), num_classes=VOCAB_SIZE)
        source_t = F.one_hot(torch.from_numpy(source), num_classes=VOCAB_SIZE)
        return torch.cat([target_t, source_t], dim=1).to(dtype=torch.float32, device=device)
    if mode == "local_relative":
        relative = (target - source) % VOCAB_SIZE
        parts = []
        for values in (target, source, relative):
            parts.append(F.one_hot(torch.from_numpy(values), num_classes=VOCAB_SIZE))
        return torch.cat(parts, dim=1).to(dtype=torch.float32, device=device)
    raise ValueError(f"unknown representation mode: {mode}")


def encode_per_sample(states: np.ndarray, concept_ids: np.ndarray,
                      concept_map: Mapping[int, ConceptSpec], mode: str,
                      device: str | torch.device = "cpu") -> torch.Tensor:
    states = np.asarray(states, dtype=np.int64)
    ids = np.asarray(concept_ids, dtype=np.int64)
    if mode == "flat":
        return encode_states(states, device=device)
    dim = representation_input_dim(mode)
    out = torch.empty((len(states), dim), dtype=torch.float32, device=device)
    for concept_index in np.unique(ids):
        rows = np.where(ids == int(concept_index))[0]
        out[rows] = encode_for_concept(
            states[rows], concept_map[int(concept_index)], mode, device=device)
    return out


def model_config_for_representation(mode: str, *, hidden_dim: int = 24,
                                    num_hidden_layers: int = 2,
                                    activation: str = "relu") -> dict[str, Any]:
    return {"representation": mode, "hidden_dim": int(hidden_dim),
            "num_hidden_layers": int(num_hidden_layers), "activation": activation,
            "input_dim": representation_input_dim(mode)}


def mesh_param_count_for_config(config: Mapping[str, Any]) -> int:
    return M22.mesh_param_count(representation_input_dim(config["representation"]),
                                VOCAB_SIZE, int(config["hidden_dim"]),
                                int(config["num_hidden_layers"]))


def build_m23_concept_model(config: Mapping[str, Any], seed: int,
                            device: str | torch.device = "cpu") -> MicroModel:
    mode = config["representation"]
    return M22.build_mesh_model(
        input_dim=representation_input_dim(mode), seed=int(seed),
        hidden_dim=int(config["hidden_dim"]),
        num_hidden_layers=int(config["num_hidden_layers"]),
        activation=config.get("activation", "relu"), device=device)


def train_mesh_concept_m23(
    concept: ConceptSpec, train_states: np.ndarray, validation_states: np.ndarray,
    *, representation: str, model_config: Mapping[str, Any], spec: M22TrainSpec,
    seed: int, device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    init_state: Mapping[str, torch.Tensor] | None = None,
    teacher_model: nn.Module | None = None,
    curriculum_late_states: np.ndarray | None = None,
    curriculum_switch_fraction: float = 0.0,
    save_directory: str | Path | None = None, overwrite_checkpoint: bool = True,
    train_pool_metadata: Mapping[str, Any] | None = None,
) -> tuple[MicroModel, dict[str, Any]]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    set_seed(int(seed))
    config = dict(model_config)
    config["representation"] = representation
    model = build_m23_concept_model(config, seed=int(seed), device=target_device)
    init_used = None
    if init_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in init_state.items()},
                              strict=True)
        init_used = "external_state_dict"
    if tracker is not None:
        tracker.check_model(model.param_count())
    if teacher_model is not None:
        teacher_model.eval()
        teacher_model.to(target_device)
    optimizer = _make_optimizer(model.parameters(), spec)
    x_train = encode_for_concept(train_states, concept, representation, target_device)
    y_train = torch.from_numpy(apply_concept(concept, train_states)).to(target_device)
    x_late = (encode_for_concept(curriculum_late_states, concept, representation,
                                 target_device)
              if curriculum_late_states is not None else None)
    y_late = (torch.from_numpy(apply_concept(concept, curriculum_late_states)).to(target_device)
              if curriculum_late_states is not None else None)
    x_val = encode_for_concept(validation_states, concept, representation, target_device)
    y_val = torch.from_numpy(apply_concept(concept, validation_states)).to(target_device)
    rng = np.random.default_rng([int(seed), 2230, int(concept.index)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    steps_to_mastery = None
    examples_to_mastery = None
    flops_to_mastery = None
    mastered = False
    last_train = float("inf")
    completed_steps = 0
    param_count = model.param_count()
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    start = time.perf_counter()
    for step in range(spec.steps):
        lr = _lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        use_late = (x_late is not None
                    and (step / max(spec.steps, 1)) >= float(curriculum_switch_fraction))
        x_source, y_source = (x_late, y_late) if use_late else (x_train, y_train)
        indices = rng.integers(0, len(x_source), size=spec.batch_size)
        index_t = torch.from_numpy(indices).to(target_device)
        xb = x_source[index_t]
        yb = y_source[index_t]
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if teacher_model is not None and spec.distill_weight > 0.0:
            with torch.no_grad():
                teacher_logits = teacher_model(xb)
            soft = F.softmax(teacher_logits / spec.distill_temperature, dim=1)
            distill = -(soft * F.log_softmax(logits / spec.distill_temperature, dim=1)).sum(1).mean()
            loss = (1.0 - spec.distill_weight) * loss + spec.distill_weight * distill
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if tracker is not None:
            tracker.check()
        last_train = float(loss.item())
        completed_steps = step + 1
        if completed_steps % spec.eval_every == 0 or completed_steps == spec.steps:
            model.eval()
            with torch.inference_mode():
                val_logits = model(x_val)
                val_loss = float(F.cross_entropy(val_logits, y_val).item())
                val_acc = float((torch.argmax(val_logits, dim=1) == y_val).float().mean().item())
            model.train()
            history.append({"step": completed_steps, "train_loss": last_train,
                            "val_loss": val_loss, "val_accuracy_clean": val_acc,
                            "lr": lr, "examples_seen": completed_steps * spec.batch_size})
            if (val_acc > best_val_acc + 1e-12
                    or (abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val - 1e-12)):
                best_val_acc = val_acc
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if (steps_to_mastery is None and completed_steps >= spec.min_steps_before_mastery
                    and val_acc >= spec.mastery_threshold):
                steps_to_mastery = completed_steps
                mastered = True
                examples_to_mastery = steps_to_mastery * spec.batch_size
                flops_to_mastery = float(6 * param_count * examples_to_mastery)
                if spec.stop_on_mastery:
                    break
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()},
                              strict=True)
    model.eval()
    with torch.inference_mode():
        val_logits = model(x_val)
        final_val_acc = float((torch.argmax(val_logits, dim=1) == y_val).float().mean().item())
    examples_seen = completed_steps * spec.batch_size
    teacher_flops = (2 * sum(p.numel() for p in teacher_model.parameters()) * examples_seen
                     if teacher_model is not None and spec.distill_weight > 0 else 0)
    estimated_flops = float(6 * param_count * examples_seen + teacher_flops)
    if tracker is not None:
        tracker.record_training(steps=completed_steps, examples=examples_seen,
                                flops=estimated_flops)
    result: dict[str, Any] = {
        "concept": concept.name, "concept_index": int(concept.index),
        "target_var": int(concept.target_var), "source_var": int(concept.source_var),
        "representation": representation, "model_config": model.architecture_dict(),
        "input_dim": int(representation_input_dim(representation)),
        "param_count": int(param_count), "steps": int(completed_steps),
        "planned_steps": int(spec.steps), "batch_size": int(spec.batch_size),
        "examples_seen": int(examples_seen), "train_seconds": float(elapsed),
        "estimated_training_flops": estimated_flops,
        "teacher_flops_included": float(teacher_flops),
        "steps_to_mastery": steps_to_mastery, "examples_to_mastery": examples_to_mastery,
        "flops_to_mastery": flops_to_mastery, "mastered": bool(mastered),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "final_val_accuracy_clean": final_val_acc,
        "init_source": init_used, "distillation_used": teacher_model is not None,
        "state_sha256": state_dict_sha256(model.state_dict()),
        "history": history, "seed": int(seed),
        "train_pool_metadata": dict(train_pool_metadata or {}),
        "curriculum_used": curriculum_late_states is not None,
    }
    if save_directory is not None:
        manifest = save_m21_checkpoint(
            save_directory, model.state_dict(),
            {"model_id": f"m23.concept.{concept.name}", "concept": concept.name,
             "concept_index": int(concept.index), "representation": representation,
             "model_config": model.architecture_dict(), "input_dim": int(
                 representation_input_dim(representation)), "seed": int(seed),
             "state_sha256": result["state_sha256"]},
            overwrite=bool(overwrite_checkpoint))
        result["checkpoint"] = {"directory": str(save_directory),
                                "manifest_sha256": manifest["manifest_sha256"],
                                "tensor_sha256": manifest["tensor_sha256"]}
    return model, result


def train_mesh_set_m23(
    concepts: Sequence[ConceptSpec], train_states: np.ndarray, validation_states: np.ndarray,
    *, representation: str, model_config: Mapping[str, Any], spec: M22TrainSpec,
    seed: int, device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    init_states: Mapping[int, Mapping[str, torch.Tensor]] | None = None,
    teacher_models: Mapping[int, nn.Module] | None = None,
    save_root: Path | None = None,
    curriculum_late_states: np.ndarray | None = None,
    curriculum_switch_fraction: float = 0.0,
    train_pool_metadata: Mapping[str, Any] | None = None,
    overwrite_checkpoint: bool = True,
) -> tuple[dict[int, MicroModel], dict[int, dict[str, Any]]]:
    models: dict[int, MicroModel] = {}
    results: dict[int, dict[str, Any]] = {}
    for concept in concepts:
        save_dir = (save_root / f"{concept.index}_{concept.name}" / "v1") if save_root else None
        model, result = train_mesh_concept_m23(
            concept, train_states, validation_states, representation=representation,
            model_config=model_config, spec=spec,
            seed=int(seed) * 1000 + 100 + int(concept.index), device=device,
            tracker=tracker,
            init_state=(init_states or {}).get(int(concept.index)),
            teacher_model=(teacher_models or {}).get(int(concept.index)),
            curriculum_late_states=curriculum_late_states,
            curriculum_switch_fraction=curriculum_switch_fraction,
            save_directory=save_dir, overwrite_checkpoint=overwrite_checkpoint,
            train_pool_metadata=train_pool_metadata)
        models[int(concept.index)] = model
        results[int(concept.index)] = result
    return models, results


@torch.inference_mode()
def evaluate_mesh_individual_m23(
    models: Mapping[int, MicroModel], concepts: Sequence[ConceptSpec],
    states: np.ndarray, representation: str, device: str | torch.device = "cpu",
    *, role_substitution: bool = False,
) -> dict[str, Any]:
    target_device = torch.device(device)
    per_concept: dict[str, Any] = {}
    correct = 0
    total = 0
    for spec in concepts:
        eval_states = (role_substituted_states_orders(spec, states)
                       if role_substitution else np.asarray(states, dtype=np.int64))
        x = encode_for_concept(eval_states, spec, representation, target_device)
        model = models[int(spec.index)]
        model.eval()
        prediction = torch.argmax(model(x), dim=1).cpu().numpy()
        labels = apply_concept(spec, eval_states)
        acc = float(np.mean(prediction == labels))
        per_concept[spec.name] = {"target_accuracy_clean": acc,
                                  "concept_index": int(spec.index),
                                  "target_var": int(spec.target_var)}
        correct += int(np.sum(prediction == labels))
        total += len(labels)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": correct / max(total, 1),
            "count": total}


def role_substituted_states_orders(concept: ConceptSpec, states: np.ndarray) -> np.ndarray:
    swapped = np.asarray(states, dtype=np.int64).copy()
    t, s = int(concept.target_var), int(concept.source_var)
    tmp = swapped[:, t].copy()
    swapped[:, t] = swapped[:, s]
    swapped[:, s] = tmp
    return swapped


@torch.inference_mode()
def evaluate_sequences_m23_mesh(
    models: Mapping[int, MicroModel], suite: ConceptSequenceSuite,
    concept_map: Mapping[int, ConceptSpec], representation: str,
    device: str | torch.device = "cpu",
    target_vars: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    started = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            x = encode_for_concept(states[rows], spec, representation, target_device)
            model = models[int(concept_index)]
            model.eval()
            prediction = torch.argmax(model(x), dim=1).cpu().numpy()
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else int(spec.target_var))
            states[rows, target_var] = prediction
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - started) * 1000.0
    metrics = M22._sequence_metrics(trajectory, suite, target_vars)
    params = {int(idx): model.param_count() for idx, model in models.items()}
    active_params = float(np.mean([
        params[int(c)] for c in suite.concepts.reshape(-1).tolist()]))
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(suite.count, 1),
        "latency_ms_per_step": latency_ms / max(suite.count * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": active_params,
        "activated_parameter_work_per_sequence": float(active_params * suite.length),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_modular_m23(
    model: M22ModularNet, concepts: Sequence[ConceptSpec], states: np.ndarray,
    representation: str, device: str | torch.device = "cpu",
) -> dict[str, Any]:
    target_device = torch.device(device)
    concept_map = {int(c.index): c for c in concepts}
    states = np.asarray(states, dtype=np.int64)
    model.eval()
    per_concept = {}
    correct = 0
    total = 0
    for spec in concepts:
        x = encode_for_concept(states, spec, representation, target_device)
        hidden = model.trunk(x)
        logits = model.forward_concept_logits(hidden, int(spec.index))
        prediction = torch.argmax(logits, dim=1).cpu().numpy()
        labels = apply_concept(spec, states)
        acc = float(np.mean(prediction == labels))
        per_concept[spec.name] = {"target_accuracy_clean": acc,
                                  "concept_index": int(spec.index)}
        correct += int(np.sum(prediction == labels))
        total += len(labels)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": correct / max(total, 1),
            "count": total}


def train_modular_m23(
    model: M22ModularNet, concepts: Sequence[ConceptSpec], train_states: np.ndarray,
    validation_states: np.ndarray, *, representation: str, spec: M22TrainSpec,
    seed: int, device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    replay_concepts: Sequence[ConceptSpec] | None = None,
    replay_train_states: np.ndarray | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    freeze_trunk: bool = False,
    trainable_concept_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    set_seed(int(seed))
    if initial_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in initial_state.items()},
                              strict=True)
    model.to(target_device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    train_concepts = list(concepts)
    replay_list = list(replay_concepts or [])
    concept_map = {int(c.index): c for c in train_concepts + replay_list}
    trainable = set(trainable_concept_indices if trainable_concept_indices is not None
                    else [c.index for c in train_concepts + replay_list])
    if freeze_trunk:
        for p in model.trunk.parameters():
            p.requires_grad_(False)
    for p in (model.head_w1, model.head_b1, model.head_w2, model.head_b2):
        p.requires_grad_(True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("no trainable parameters")
    optimizer = _make_optimizer(trainable_params, spec)
    untrainable_indices = [i for i in range(model.n_concepts) if i not in trainable]
    untrainable_tensor = (torch.tensor(untrainable_indices, dtype=torch.long,
                                       device=target_device)
                          if untrainable_indices else None)
    frozen_head_snapshots = ({
        name: getattr(model, name).detach().clone()
        for name in ("head_w1", "head_b1", "head_w2", "head_b2")}
        if untrainable_indices else {})
    train_concepts_all = list(train_concepts) + replay_list
    # Replay concepts use the state pool supplied for replay rows.
    states_map = {int(c.index): np.asarray(train_states, dtype=np.int64)
                  for c in train_concepts}
    if replay_train_states is not None:
        for c in replay_list:
            states_map[int(c.index)] = np.asarray(replay_train_states, dtype=np.int64)
    n_new = len(states_map[int(train_concepts[0].index)])
    n_replay = (len(states_map[int(replay_list[0].index)]) if replay_list else 0)
    rng = np.random.default_rng([int(seed), 2250, len(train_concepts), len(replay_list),
                                 len(trainable)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    steps_to_mastery = None
    mastered = False
    completed_steps = 0
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    started = time.perf_counter()
    val_x_cache: dict[int, torch.Tensor] = {}
    for step in range(spec.steps):
        lr = _lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        picked_new = rng.choice(np.asarray([c.index for c in train_concepts]),
                                size=spec.batch_size)
        new_idx = rng.integers(0, n_new, size=spec.batch_size)
        picked = picked_new
        state_indices = new_idx
        if replay_list:
            picked_replay = rng.choice(np.asarray([c.index for c in replay_list]),
                                       size=spec.batch_size)
            replay_idx = rng.integers(0, n_replay, size=spec.batch_size)
            picked = np.concatenate([picked_new, picked_replay])
            state_indices = np.concatenate([new_idx, replay_idx])
        states_batch = np.zeros((len(picked), N_VARIABLES), dtype=np.int64)
        labels_np = np.zeros(len(picked), dtype=np.int64)
        for concept_index in np.unique(picked):
            rows = np.where(picked == int(concept_index))[0]
            pool = states_map[int(concept_index)]
            rows_states = pool[state_indices[rows]]
            states_batch[rows] = rows_states
            labels_np[rows] = apply_concept(concept_map[int(concept_index)], rows_states)
        x_batch = encode_per_sample(states_batch, picked, concept_map, representation,
                                    target_device)
        concept_t = torch.from_numpy(picked).to(target_device, dtype=torch.long)
        labels = torch.from_numpy(labels_np).to(target_device)
        logits = model.forward_batch_concept(x_batch, concept_t)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if untrainable_indices:
            untrainable = ~torch.from_numpy(
                np.isin(np.arange(model.n_concepts), list(trainable))).to(target_device)
            with torch.no_grad():
                for parameter in (model.head_w1, model.head_b1, model.head_w2,
                                  model.head_b2):
                    if parameter.grad is not None:
                        parameter.grad[untrainable] = 0.0
        optimizer.step()
        if untrainable_indices:
            with torch.no_grad():
                for name, snapshot in frozen_head_snapshots.items():
                    getattr(model, name)[untrainable_tensor] = snapshot[untrainable_tensor]
        if tracker is not None:
            tracker.check()
        last_train = float(loss.item())
        completed_steps = step + 1
        if completed_steps % spec.eval_every == 0 or completed_steps == spec.steps:
            val_eval = evaluate_modular_m23(
                model, train_concepts, validation_states, representation, target_device)
            model.train()
            val_loss = _modular_val_loss_m23(
                model, train_concepts, validation_states, representation, target_device,
                val_x_cache, concept_map)
            history.append({"step": completed_steps, "train_loss": last_train,
                            "val_loss": val_loss,
                            "val_accuracy_clean": val_eval["mean_target_accuracy_clean"],
                            "lr": lr, "examples_seen": completed_steps * spec.batch_size
                            * (2 if replay_list else 1)})
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if (steps_to_mastery is None and completed_steps >= spec.min_steps_before_mastery
                    and val_eval["mean_target_accuracy_clean"] >= spec.mastery_threshold):
                steps_to_mastery = completed_steps
                mastered = True
                if spec.stop_on_mastery:
                    break
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()},
                              strict=True)
    examples = completed_steps * spec.batch_size * (2 if replay_list else 1)
    active = model.active_parameter_count_per_call()
    flops = float(6 * active * examples)
    if tracker is not None:
        tracker.record_training(steps=completed_steps, examples=examples, flops=flops)
    mastery_examples = (steps_to_mastery * spec.batch_size * (2 if replay_list else 1)
                        if steps_to_mastery is not None else None)
    return {
        "model": "m23_modular", "representation": representation,
        "train_concepts": [c.name for c in train_concepts],
        "replay_concepts": [c.name for c in replay_list],
        "trainable_concept_indices": sorted(trainable),
        "freeze_trunk": bool(freeze_trunk), "steps": int(completed_steps),
        "planned_steps": int(spec.steps), "batch_size": int(spec.batch_size),
        "new_examples_seen": int(completed_steps * spec.batch_size),
        "examples_seen": int(examples), "train_seconds": float(elapsed),
        "estimated_training_flops": flops, "param_count": int(model.param_count()),
        "active_param_count_per_call": int(active),
        "steps_to_mastery": steps_to_mastery, "mastered": bool(mastered),
        "examples_to_mastery": mastery_examples,
        "flops_to_mastery": (float(6 * active * mastery_examples)
                             if mastery_examples is not None else None),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "state_sha256": state_dict_sha256(model.state_dict()),
        "history": history, "seed": int(seed), "architecture": model.architecture_dict(),
    }


@torch.inference_mode()
def _modular_val_loss_m23(model, concepts, validation_states, representation, device,
                          cache, concept_map) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for spec in concepts:
        idx = int(spec.index)
        if idx not in cache:
            cache[idx] = encode_for_concept(validation_states, spec, representation, device)
        x = cache[idx]
        hidden = model.trunk(x)
        logits = model.forward_concept_logits(hidden, idx)
        labels = torch.from_numpy(apply_concept(spec, validation_states)).to(device)
        total_loss += float(F.cross_entropy(logits, labels).item()) * len(validation_states)
        count += len(validation_states)
    return total_loss / max(count, 1)


@torch.inference_mode()
def evaluate_sequences_m23_modular(
    model: M22ModularNet, suite: ConceptSequenceSuite,
    concept_map: Mapping[int, ConceptSpec], representation: str,
    device: str | torch.device = "cpu",
    target_vars: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    started = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        concept_step = suite.concepts[:, step]
        x = encode_per_sample(states, concept_step, concept_map, representation,
                              target_device)
        hidden = model.trunk(x)
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            logits = model.forward_concept_logits(hidden[rows], int(concept_index))
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else int(concept_map[int(concept_index)].target_var))
            states[rows, target_var] = prediction
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - started) * 1000.0
    metrics = M22._sequence_metrics(trajectory, suite, target_vars)
    active = model.active_parameter_count_per_call()
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(suite.count, 1),
        "latency_ms_per_step": latency_ms / max(suite.count * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(active),
        "activated_parameter_work_per_sequence": float(active * suite.length),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


# ---------------------------------------------------------------------------
# Frozen shared encoder + independent concept heads (B4 hybrid)
# ---------------------------------------------------------------------------

class SharedEncoderHybrid:
    """Shared frozen encoder plus independently weighted concept MLP heads."""

    def __init__(self, encoder_trunk: nn.Module, encoder_hidden: int,
                 heads: dict[int, MicroModel], representation: str,
                 encoder_param_count: int, encoder_training_info: dict[str, Any]):
        self.encoder_trunk = encoder_trunk
        self.encoder_hidden = int(encoder_hidden)
        self.heads = heads
        self.representation = representation
        self.encoder_param_count = int(encoder_param_count)
        self.encoder_training_info = encoder_training_info

    def param_count_total(self) -> int:
        return int(self.encoder_param_count + sum(m.param_count() for m in self.heads.values()))

    def active_param_count_per_call(self) -> int:
        first = next(iter(self.heads.values()))
        return int(self.encoder_param_count + first.param_count())

    @torch.inference_mode()
    def predict_concept(self, concept: ConceptSpec, states: np.ndarray,
                        device: str | torch.device = "cpu") -> np.ndarray:
        target = torch.device(device)
        x = encode_for_concept(states, concept, self.representation, target)
        hidden = self.encoder_trunk(x)
        head = self.heads[int(concept.index)]
        head.eval()
        return torch.argmax(head(hidden), dim=1).cpu().numpy()


def train_shared_encoder_hybrid_m23(
    concepts: Sequence[ConceptSpec], train_states: np.ndarray, validation_states: np.ndarray,
    *, representation: str, encoder_config: Mapping[str, Any], head_config: Mapping[str, Any],
    dense_spec: M22TrainSpec, head_spec: M22TrainSpec, seed: int,
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
) -> tuple[SharedEncoderHybrid, dict[str, Any]]:
    """Phase 1 trains shared encoder with temporary heads jointly (matched examples);
    phase 2 freezes encoder and old/other heads and trains independent concept heads."""
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    set_seed(int(seed))
    input_dim = representation_input_dim(representation)
    encoder = M22.build_modular_model(
        input_dim, len(concepts), int(seed) * 1000 + 700,
        trunk_hidden=int(encoder_config["trunk_hidden"]),
        trunk_layers=int(encoder_config.get("trunk_layers", 2)),
        head_hidden=int(encoder_config["head_hidden"]),
        activation=encoder_config.get("activation", "relu"), device=target_device)
    if tracker is not None:
        tracker.check_model(encoder.param_count())
    pre_info = train_modular_m23(
        encoder, concepts, train_states, validation_states, representation=representation,
        spec=dense_spec, seed=int(seed) * 1000 + 701, device=target_device, tracker=tracker)
    # Freeze encoder trunk exactly.
    for p in encoder.trunk.parameters():
        p.requires_grad_(False)
    encoder.eval()
    hidden_dim = int(encoder.trunk_hidden)
    heads: dict[int, MicroModel] = {}
    head_results: dict[int, dict[str, Any]] = {}
    head_config_full = dict(head_config)
    head_config_full["representation"] = representation
    # Train independent concept heads on frozen encoder features.
    for concept in concepts:
        x_train = encode_for_concept(train_states, concept, representation, target_device)
        with torch.inference_mode():
            h_train = encoder.trunk(x_train).detach()
        x_val = encode_for_concept(validation_states, concept, representation, target_device)
        with torch.inference_mode():
            h_val = encoder.trunk(x_val).detach()
        y_train = torch.from_numpy(apply_concept(concept, train_states)).to(target_device)
        y_val = torch.from_numpy(apply_concept(concept, validation_states)).to(target_device)
        set_seed(int(seed) * 1000 + 800 + int(concept.index))
        head = build_micro_model(
            MicroArchitectureConfig(input_dim=hidden_dim, output_dim=VOCAB_SIZE,
                                    hidden_dim=int(head_config["hidden_dim"]),
                                    num_hidden_layers=int(head_config.get(
                                        "num_hidden_layers", 2)),
                                    activation=head_config.get("activation", "relu")),
            seed=int(seed) * 1000 + 800 + int(concept.index), device=target_device)
        if tracker is not None:
            tracker.check_model(head.param_count())
        optimizer = _make_optimizer(head.parameters(), head_spec)
        rng = np.random.default_rng([int(seed), 2340, int(concept.index)])
        best_state = None
        best_loss = float("inf")
        steps_done = 0
        started = time.perf_counter()
        head.train()
        for step in range(head_spec.steps):
            lr = _lr(head_spec, step, head_spec.steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            idx = torch.from_numpy(rng.integers(0, len(h_train), size=head_spec.batch_size)
                                   ).to(target_device)
            logits = head(h_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if tracker is not None:
                tracker.check()
            steps_done = step + 1
            if steps_done % head_spec.eval_every == 0 or steps_done == head_spec.steps:
                head.eval()
                with torch.inference_mode():
                    val_loss = float(F.cross_entropy(head(h_val), y_val).item())
                head.train()
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in head.state_dict().items()}
        if best_state is not None:
            head.load_state_dict({k: v.to(target_device) for k, v in best_state.items()})
        head.eval()
        elapsed = time.perf_counter() - started
        examples = steps_done * head_spec.batch_size
        flops = float(6 * head.param_count() * examples)
        if tracker is not None:
            tracker.record_training(steps=steps_done, examples=examples, flops=flops)
        heads[int(concept.index)] = head
        head_results[int(concept.index)] = {
            "concept": concept.name, "steps": steps_done,
            "examples_seen": examples, "train_seconds": float(elapsed),
            "estimated_training_flops": flops, "param_count": head.param_count(),
            "state_sha256": state_dict_sha256(head.state_dict()),
        }
    hybrid = SharedEncoderHybrid(
        encoder.trunk, hidden_dim, heads, representation,
        encoder_param_count=sum(p.numel() for p in encoder.trunk.parameters()),
        encoder_training_info={
            "phase1_joint_training": pre_info,
            "encoder_architecture": encoder.architecture_dict(),
            "encoder_total_param_count": encoder.param_count(),
            "encoder_trunk_param_count": sum(p.numel() for p in encoder.trunk.parameters()),
            "encoder_frozen_after_phase1": True,
            "phase2_independent_head_results": head_results,
            "phase2_head_training_seconds": float(sum(
                r["train_seconds"] for r in head_results.values())),
            "phase2_head_estimated_flops": float(sum(
                r["estimated_training_flops"] for r in head_results.values())),
            "total_estimated_flops": float(pre_info["estimated_training_flops"] + sum(
                r["estimated_training_flops"] for r in head_results.values())),
            "total_train_seconds": float(pre_info["train_seconds"] + sum(
                r["train_seconds"] for r in head_results.values())),
        })
    return hybrid, hybrid.encoder_training_info


@torch.inference_mode()
def evaluate_sequences_m23_hybrid(
    hybrid: SharedEncoderHybrid, suite: ConceptSequenceSuite,
    concept_map: Mapping[int, ConceptSpec], device: str | torch.device = "cpu",
    target_vars: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    started = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    hybrid.encoder_trunk.eval()
    for step in range(suite.length):
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            x = encode_for_concept(states[rows], spec, hybrid.representation, target_device)
            hidden = hybrid.encoder_trunk(x)
            head = hybrid.heads[int(concept_index)]
            head.eval()
            prediction = torch.argmax(head(hidden), dim=1).cpu().numpy()
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else int(spec.target_var))
            states[rows, target_var] = prediction
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - started) * 1000.0
    metrics = M22._sequence_metrics(trajectory, suite, target_vars)
    active = hybrid.active_param_count_per_call()
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(suite.count, 1),
        "latency_ms_per_step": latency_ms / max(suite.count * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(active),
        "activated_parameter_work_per_sequence": float(active * suite.length),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_mesh_hybrid_individual(
    hybrid: SharedEncoderHybrid, concepts: Sequence[ConceptSpec], states: np.ndarray,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    per_concept = {}
    correct = 0
    total = 0
    for spec in concepts:
        prediction = hybrid.predict_concept(spec, states, device=device)
        labels = apply_concept(spec, states)
        acc = float(np.mean(prediction == labels))
        per_concept[spec.name] = {"target_accuracy_clean": acc, "concept_index": int(spec.index)}
        correct += int(np.sum(prediction == labels))
        total += len(labels)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": correct / max(total, 1),
            "count": total}


# ---------------------------------------------------------------------------
# B5 uncertainty/calibration/selective prediction
# ---------------------------------------------------------------------------

def expected_calibration_error(confidences: Sequence[float], correctness: Sequence[float],
                               n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(float(conf[mask].mean()) - float(corr[mask].mean()))
    return float(ece)


def roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based AUROC for binary labels (1=positive/OOD)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties with average ranks.
    sorted_s = s[order]
    start = 0
    while start < len(s):
        end = start + 1
        while end < len(s) and sorted_s[end] == sorted_s[start]:
            end += 1
        if end - start > 1:
            avg = 0.5 * (start + 1 + end)
            ranks[order[start:end]] = avg
        start = end
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def selective_prediction_summary(confidences: Sequence[float],
                                 correctness: Sequence[float],
                                 coverage_levels: Sequence[float] = (0.5, 0.8, 1.0)
                                 ) -> dict[str, Any]:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    order = np.argsort(-conf, kind="mergesort")
    output = {}
    for target in coverage_levels:
        k = max(1, min(len(conf), int(round(target * len(conf)))))
        selected = corr[order[:k]]
        output[str(target)] = {"coverage": float(k / max(len(conf), 1)),
                               "accuracy": float(selected.mean()) if k else 0.0,
                               "risk": float(1.0 - selected.mean()) if k else 1.0}
    return output


def minimum_hamming_distances(states: np.ndarray, reference: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.int64)
    out = np.zeros(len(states), dtype=np.float64)
    if len(reference) == 0 or len(states) == 0:
        return out
    chunk = 128
    for start in range(0, len(states), chunk):
        block = states[start:start + chunk]
        dist = np.sum(block[:, None, :] != reference[None, :, :], axis=2).min(axis=1)
        out[start:start + chunk] = dist.astype(np.float64) / N_VARIABLES
    return out


class LogisticUncertaintyEstimator:
    """Lightweight logistic error-probability estimator fit on validation features only."""

    def __init__(self, lr: float = 0.05, steps: int = 150):
        self.lr = float(lr)
        self.steps = int(steps)
        self.weights: np.ndarray | None = None
        self.bias = 0.0

    @staticmethod
    def features(confidence: np.ndarray, entropy: np.ndarray, states: np.ndarray,
                 distance: np.ndarray) -> np.ndarray:
        boundary = (np.asarray(states) == 3).sum(axis=1).astype(np.float64) / N_VARIABLES
        return np.stack([np.asarray(confidence, dtype=np.float64),
                         np.asarray(entropy, dtype=np.float64),
                         boundary, np.asarray(distance, dtype=np.float64)], axis=1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticUncertaintyEstimator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if len(X) == 0:
            self.weights = np.zeros(4)
            self.bias = -2.0
            return self
        self.weights = np.zeros(X.shape[1], dtype=np.float64)
        self.bias = -2.0
        for _ in range(self.steps):
            logits = X @ self.weights + self.bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            grad_w = X.T @ (probs - y) / len(X) + 1e-3 * self.weights
            grad_b = float(np.mean(probs - y))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("estimator not fitted")
        logits = np.asarray(X, dtype=np.float64) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


@torch.inference_mode()
def evaluate_concept_uncertainty(
    model: nn.Module, concept: ConceptSpec, states: np.ndarray, representation: str,
    reference_states: np.ndarray, device: str | torch.device = "cpu",
    role_substitution: bool = False,
) -> dict[str, Any]:
    target_device = torch.device(device)
    eval_states = (role_substituted_states_orders(concept, states)
                   if role_substitution else np.asarray(states, dtype=np.int64))
    x = encode_for_concept(eval_states, concept, representation, target_device)
    logits = model(x)
    probs = F.softmax(logits, dim=1)
    confidence = probs.max(dim=1).values.cpu().numpy()
    entropy = (-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=1)).cpu().numpy()
    prediction = torch.argmax(logits, dim=1).cpu().numpy()
    labels = apply_concept(concept, eval_states)
    correctness = (prediction == labels).astype(np.float64)
    distance = minimum_hamming_distances(eval_states, reference_states)
    return {
        "confidence": confidence, "entropy": entropy, "correctness": correctness,
        "distance": distance, "states": eval_states,
        "accuracy": float(np.mean(correctness)),
        "mean_confidence": float(np.mean(confidence)),
        "ece": expected_calibration_error(confidence, correctness),
        "selective": selective_prediction_summary(confidence, correctness),
    }


__all__ = [
    "REPRESENTATION_MODES", "representation_input_dim", "encode_for_concept",
    "encode_per_sample", "model_config_for_representation", "mesh_param_count_for_config",
    "build_m23_concept_model", "train_mesh_concept_m23", "train_mesh_set_m23",
    "evaluate_mesh_individual_m23", "role_substituted_states_orders",
    "evaluate_sequences_m23_mesh", "evaluate_modular_m23", "train_modular_m23",
    "evaluate_sequences_m23_modular", "SharedEncoderHybrid",
    "train_shared_encoder_hybrid_m23", "evaluate_sequences_m23_hybrid",
    "evaluate_mesh_hybrid_individual", "expected_calibration_error", "roc_auc_binary",
    "selective_prediction_summary", "minimum_hamming_distances",
    "LogisticUncertaintyEstimator", "evaluate_concept_uncertainty", "M22TrainSpec",
    "M22ModularNet", "MicroModel", "load_m21_checkpoint", "save_m21_checkpoint",
]
