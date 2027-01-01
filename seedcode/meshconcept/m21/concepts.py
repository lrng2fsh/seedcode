"""Stage G: discrete synthetic concept-transition world, independent concept models,
composition, baselines and concept retention (NCM-inspired; NOT published NCM)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seedcode.core.runtime import set_seed
from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.m21.common import (
    ResourceTracker, build_evaluation_bundle, mean_std, save_m21_checkpoint,
    load_m21_checkpoint,
)
from seedcode.meshconcept.m21.training import M21TrainingSpec
from seedcode.meshconcept.model import MicroModel, build_micro_model, preserve_rng_state
from seedcode.meshconcept.persistence import state_dict_sha256

VARIABLES = ("material", "temperature_band", "physical_state", "location",
             "movement_state", "integrity", "container_state")
VOCAB: dict[str, list[str]] = {
    "material": ["metal", "wood", "ice", "glass", "water"],
    "temperature_band": ["cold", "cool", "warm", "hot"],
    "physical_state": ["solid", "liquid", "gas"],
    "location": ["room", "shelf", "outside", "container"],
    "movement_state": ["still", "moving", "fast"],
    "integrity": ["intact", "cracked", "broken"],
    "container_state": ["none", "open", "closed"],
}
VOCAB_SIZES = tuple(len(VOCAB[name]) for name in VARIABLES)
VAR_INDEX = {name: i for i, name in enumerate(VARIABLES)}
STATE_DIM = sum(VOCAB_SIZES)  # 25
OFFSETS = np.cumsum((0,) + VOCAB_SIZES[:-1]).astype(int)

CONCEPTS = ("heating", "cooling", "melting", "freezing", "movement",
            "collision", "breaking", "opening", "closing", "containment")
CONCEPT_INDEX = {name: i for i, name in enumerate(CONCEPTS)}
CONCEPT_TARGET_VARIABLE = {
    "heating": "temperature_band", "cooling": "temperature_band",
    "melting": "physical_state", "freezing": "physical_state",
    "movement": "location", "collision": "integrity", "breaking": "integrity",
    "opening": "container_state", "closing": "container_state",
    "containment": "container_state",
}
TARGET_VAR_INDEX = np.array([VAR_INDEX[CONCEPT_TARGET_VARIABLE[c]] for c in CONCEPTS],
                            dtype=np.int64)
TARGET_VOCAB_SIZE = np.array([VOCAB_SIZES[i] for i in TARGET_VAR_INDEX], dtype=np.int64)
OLD_CONCEPTS = ("heating", "cooling", "melting", "freezing", "movement")
NEW_CONCEPTS = ("collision", "breaking", "opening", "closing", "containment")
OLD_INDICES = tuple(CONCEPT_INDEX[name] for name in OLD_CONCEPTS)
NEW_INDICES = tuple(CONCEPT_INDEX[name] for name in NEW_CONCEPTS)
OBSERVED_ADJACENT_PAIRS = {
    (CONCEPT_INDEX[a], CONCEPT_INDEX[b]) for a, b in (
        ("heating", "melting"), ("melting", "movement"), ("movement", "cooling"),
        ("cooling", "freezing"), ("freezing", "heating"), ("heating", "cooling"),
        ("collision", "breaking"), ("opening", "closing"), ("closing", "containment"),
        ("containment", "movement"),
    )
}

# ---------------------------------------------------------------------------
# State space and deterministic simulator
# ---------------------------------------------------------------------------

def _enumerate_states() -> np.ndarray:
    import itertools
    return np.array(list(itertools.product(*[range(size) for size in VOCAB_SIZES])),
                    dtype=np.int64)


def _valid_state_mask(states: np.ndarray) -> np.ndarray:
    material = states[:, VAR_INDEX["material"]]
    physical = states[:, VAR_INDEX["physical_state"]]
    location = states[:, VAR_INDEX["location"]]
    container = states[:, VAR_INDEX["container_state"]]
    ice_gas = (material == VOCAB["material"].index("ice")) & (
        physical == VOCAB["physical_state"].index("gas"))
    container_none = (location == VOCAB["location"].index("container")) & (
        container == VOCAB["container_state"].index("none"))
    return ~(ice_gas | container_none)


_ALL_STATES = _enumerate_states()
_VALID_MASK = _valid_state_mask(_ALL_STATES)
VALID_STATES = _ALL_STATES[_VALID_MASK].astype(np.int64)
N_VALID_STATES = int(len(VALID_STATES))
_STATE_KEY_TO_INDEX = {tuple(row): i for i, row in enumerate(VALID_STATES.tolist())}


def _rule_target(state_row: np.ndarray, concept: str) -> int:
    get = lambda name: int(state_row[VAR_INDEX[name]])  # noqa: E731
    material = get("material")
    temp = get("temperature_band")
    physical = get("physical_state")
    location = get("location")
    movement = get("movement_state")
    integrity = get("integrity")
    container = get("container_state")
    if concept == "heating":
        return min(temp + 1, VOCAB_SIZES[VAR_INDEX["temperature_band"]] - 1)
    if concept == "cooling":
        return max(temp - 1, 0)
    if concept == "melting":
        ice = VOCAB["material"].index("ice")
        metal = VOCAB["material"].index("metal")
        liquid = VOCAB["physical_state"].index("liquid")
        solid = VOCAB["physical_state"].index("solid")
        hot = VOCAB["temperature_band"].index("hot")
        if (material == ice and temp >= VOCAB["temperature_band"].index("warm")):
            return liquid
        if material == metal and temp == hot and physical == solid:
            return liquid
        return physical
    if concept == "freezing":
        solid = VOCAB["physical_state"].index("solid")
        liquid = VOCAB["physical_state"].index("liquid")
        if physical == liquid and temp <= VOCAB["temperature_band"].index("cool"):
            return solid
        return physical
    if concept == "movement":
        container_idx = VOCAB["location"].index("container")
        if location == container_idx or movement == VOCAB["movement_state"].index("still"):
            return location
        step = 2 if movement == VOCAB["movement_state"].index("fast") else 1
        return (location + step) % 3
    if concept == "collision":
        broken = VOCAB["integrity"].index("broken")
        cracked = VOCAB["integrity"].index("cracked")
        intact = VOCAB["integrity"].index("intact")
        glass = VOCAB["material"].index("glass")
        ice = VOCAB["material"].index("ice")
        fast = VOCAB["movement_state"].index("fast")
        moving = VOCAB["movement_state"].index("moving")
        if movement == fast:
            if material in (glass, ice):
                return broken
            return min(integrity + 1, broken)
        if movement == moving and material == glass and integrity == intact:
            return cracked
        return integrity
    if concept == "breaking":
        return min(integrity + 1, VOCAB["integrity"].index("broken"))
    if concept == "opening":
        closed = VOCAB["container_state"].index("closed")
        open_ = VOCAB["container_state"].index("open")
        return open_ if container == closed else container
    if concept == "closing":
        closed = VOCAB["container_state"].index("closed")
        open_ = VOCAB["container_state"].index("open")
        return closed if container == open_ else container
    if concept == "containment":
        if location == VOCAB["location"].index("container"):
            return VOCAB["container_state"].index("closed")
        return container
    raise ValueError(f"unknown concept: {concept}")


def _build_transition_table() -> np.ndarray:
    table = np.zeros((N_VALID_STATES, len(CONCEPTS)), dtype=np.int64)
    for state_index in range(N_VALID_STATES):
        row = VALID_STATES[state_index]
        for concept_index, concept in enumerate(CONCEPTS):
            new_value = _rule_target(row, concept)
            new_row = row.copy()
            new_row[TARGET_VAR_INDEX[concept_index]] = new_value
            key = tuple(new_row.tolist())
            if key not in _STATE_KEY_TO_INDEX:
                raise RuntimeError(
                    f"simulator produced invalid state for {concept}: {new_row.tolist()}")
            table[state_index, concept_index] = _STATE_KEY_TO_INDEX[key]
    return table


TRANSITION_TABLE = _build_transition_table()
# Class-index (7 variables) next state and target-variable labels per concept.
NEXT_CLASS = np.zeros((len(CONCEPTS), N_VALID_STATES, len(VARIABLES)), dtype=np.int64)
TARGET_LABELS = np.zeros((len(CONCEPTS), N_VALID_STATES), dtype=np.int64)
for concept_index in range(len(CONCEPTS)):
    NEXT_CLASS[concept_index] = VALID_STATES[TRANSITION_TABLE[:, concept_index]]
    TARGET_LABELS[concept_index] = NEXT_CLASS[concept_index][
        :, TARGET_VAR_INDEX[concept_index]]


def encode_state_indices(states: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """Encode class-index states [N, 7] into concatenated one-hot vectors [N, 25]."""
    states_arr = np.asarray(states, dtype=np.int64)
    if states_arr.ndim == 1:
        states_arr = states_arr.reshape(1, -1)
    parts = []
    for var_index, size in enumerate(VOCAB_SIZES):
        column = states_arr[:, var_index]
        if bool(((column < 0) | (column >= size)).any()):
            raise ValueError("state variable index outside vocabulary")
        parts.append(F.one_hot(torch.from_numpy(column), num_classes=int(size)))
    return torch.cat(parts, dim=1).to(dtype=torch.float32, device=device)


def invalid_state_mask(states: np.ndarray) -> np.ndarray:
    return ~_valid_state_mask(np.asarray(states, dtype=np.int64))


def apply_concept_to_class_state(states: np.ndarray, concept_index: int) -> np.ndarray:
    """Exact symbol control for one step on class-index state arrays [N,7]."""
    result = np.asarray(states, dtype=np.int64).copy()
    result[:, TARGET_VAR_INDEX[concept_index]] = TARGET_VAR_INDEX[concept_index] * 0 + result[
        :, TARGET_VAR_INDEX[concept_index]]
    # Exact lookup via valid-state key mapping (fallback for predicted invalid states is not
    # needed for exact symbolic paths, which always stay valid).
    keys = [tuple(row.tolist()) for row in result]
    for i, key in enumerate(keys):
        valid_index = _STATE_KEY_TO_INDEX[key]
        result[i] = NEXT_CLASS[concept_index, valid_index]
    return result


def _simulate_exact_trajectory(initial_valid_indices: np.ndarray,
                               concepts: np.ndarray) -> np.ndarray:
    n, length = concepts.shape
    trajectory = np.zeros((n, length + 1, len(VARIABLES)), dtype=np.int64)
    current = np.asarray(initial_valid_indices, dtype=np.int64).copy()
    trajectory[:, 0] = VALID_STATES[current]
    for step in range(length):
        current = TRANSITION_TABLE[current, concepts[:, step]]
        trajectory[:, step + 1] = VALID_STATES[current]
    return trajectory


# ---------------------------------------------------------------------------
# Datasets and sequence suites
# ---------------------------------------------------------------------------

def state_splits(dataset_seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([int(dataset_seed), 6001])
    order = rng.permutation(N_VALID_STATES)
    n_train = int(N_VALID_STATES * 0.60)
    n_val = int(N_VALID_STATES * 0.15)
    return {"train": order[:n_train], "validation": order[n_train:n_train + n_val],
            "test": order[n_train + n_val:]}


@dataclass
class SequenceSuite:
    name: str
    length: int
    initial_valid_indices: np.ndarray
    concepts: np.ndarray
    trajectory: np.ndarray
    metadata: dict[str, Any]

    @property
    def count(self) -> int:
        return int(self.concepts.shape[0])

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.name.encode())
        digest.update(self.initial_valid_indices.astype(np.int64).tobytes())
        digest.update(self.concepts.astype(np.int64).tobytes())
        digest.update(self.trajectory.astype(np.int64).tobytes())
        return digest.hexdigest()

    def to_manifest(self) -> dict[str, Any]:
        return {"name": self.name, "length": int(self.length), "count": self.count,
                "fingerprint": self.fingerprint(), **dict(self.metadata)}


def generate_sequence_suites(dataset_seed: int, *, split: Mapping[str, np.ndarray] | None = None
                             ) -> dict[str, SequenceSuite]:
    splits = split or state_splits(dataset_seed)
    test = splits["test"]
    if len(test) < 1100:
        raise RuntimeError("test state pool too small for disjoint sequence suites")
    pools = {
        "seq5": test[0:300], "seq10": test[300:600], "seq8": test[600:800],
        "unseen_initial": test[800:1100],
    }

    def make(name: str, length: int, count: int, pool: np.ndarray, *,
             unseen_combos: bool = False, mixed: bool = False, seed_salt: int) -> SequenceSuite:
        rng = np.random.default_rng([int(dataset_seed), seed_salt])
        if unseen_combos:
            collected: list[np.ndarray] = []
            total = 0
            while total < count:
                candidate = rng.integers(0, len(CONCEPTS), size=(count * 2, length))
                ok = np.ones(len(candidate), dtype=bool)
                for step in range(length - 1):
                    for i in range(len(candidate)):
                        if (int(candidate[i, step]), int(candidate[i, step + 1])
                                ) in OBSERVED_ADJACENT_PAIRS:
                            ok[i] = False
                accepted = candidate[ok]
                collected.append(accepted)
                total += len(accepted)
            concepts = np.concatenate(collected, axis=0)[:count]
        elif mixed:
            collected = []
            total = 0
            old_set = set(OLD_INDICES)
            new_set = set(NEW_INDICES)
            while total < count:
                candidate = rng.integers(0, len(CONCEPTS), size=(count * 2, length))
                ok = np.array([
                    any(int(v) in old_set for v in row) and any(int(v) in new_set for v in row)
                    for row in candidate], dtype=bool)
                accepted = candidate[ok]
                collected.append(accepted)
                total += len(accepted)
            concepts = np.concatenate(collected, axis=0)[:count]
        else:
            concepts = rng.integers(0, len(CONCEPTS), size=(count, length))
        initials = rng.choice(np.asarray(pool, dtype=np.int64), size=count, replace=True)
        trajectory = _simulate_exact_trajectory(initials, concepts)
        metadata = {"dataset_seed": int(dataset_seed), "length": int(length),
                    "initial_pool_size": int(len(pool)),
                    "unseen_combinations": bool(unseen_combos),
                    "mixed_old_new": bool(mixed)}
        return SequenceSuite(name=name, length=int(length),
                             initial_valid_indices=initials.astype(np.int64),
                             concepts=concepts.astype(np.int64), trajectory=trajectory,
                             metadata=metadata)

    suites = {
        "seq5_heldout": make("seq5_heldout", 5, 300, pools["seq5"], seed_salt=6101),
        "seq8_heldout": make("seq8_heldout", 8, 200, pools["seq8"], seed_salt=6102),
        "seq10_heldout": make("seq10_heldout", 10, 300, pools["seq10"], seed_salt=6103),
        "unseen_combinations": make("unseen_combinations", 5, 300, pools["seq5"],
                                    unseen_combos=True, seed_salt=6104),
        "unseen_initial_states": make("unseen_initial_states", 5, 300,
                                      pools["unseen_initial"], seed_salt=6105),
        "retention_mixed_sequences": make("retention_mixed_sequences", 6, 300, test,
                                          mixed=True, seed_salt=6106),
    }
    return suites


# ---------------------------------------------------------------------------
# Neural baselines
# ---------------------------------------------------------------------------

def _activation_module(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(name)


class ConceptMonolithicNet(nn.Module):
    """Baseline 1: one concept-conditioned network predicting the full next state."""

    def __init__(self, *, hidden_dim: int = 114, num_hidden_layers: int = 2,
                 activation: str = "relu"):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.activation = activation
        layers: list[nn.Module] = []
        in_features = STATE_DIM + len(CONCEPTS)
        for _ in range(self.num_hidden_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(_activation_module(activation))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, STATE_DIM))
        self.layers = nn.Sequential(*layers)

    def forward(self, state_onehot: torch.Tensor, concept_ids: torch.Tensor) -> torch.Tensor:
        concept_onehot = F.one_hot(concept_ids, num_classes=len(CONCEPTS)).to(
            dtype=state_onehot.dtype, device=state_onehot.device)
        return self.layers(torch.cat([state_onehot, concept_onehot], dim=1))

    def loss(self, output: torch.Tensor, target_next: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for var_index, size in enumerate(VOCAB_SIZES):
            offset = int(OFFSETS[var_index])
            total = total + F.cross_entropy(
                output[:, offset:offset + int(size)], target_next[:, var_index])
        return total / len(VOCAB_SIZES)

    def predict_next(self, output: torch.Tensor) -> torch.Tensor:
        predictions = []
        for var_index, size in enumerate(VOCAB_SIZES):
            offset = int(OFFSETS[var_index])
            predictions.append(torch.argmax(output[:, offset:offset + int(size)], dim=1))
        return torch.stack(predictions, dim=1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameter_count_per_call(self) -> int:
        return self.param_count()

    def architecture_dict(self) -> dict[str, Any]:
        return {"kind": "concept_monolithic", "hidden_dim": self.hidden_dim,
                "num_hidden_layers": self.num_hidden_layers, "activation": self.activation}


class ConceptModularNet(nn.Module):
    """Baseline 2: jointly trained shared trunk + concept-specific heads."""

    def __init__(self, *, trunk_hidden: int = 44, trunk_layers: int = 2,
                 head_hidden: int = 34, activation: str = "relu"):
        super().__init__()
        self.trunk_hidden = int(trunk_hidden)
        self.trunk_layers = int(trunk_layers)
        self.head_hidden = int(head_hidden)
        self.activation = activation
        layers: list[nn.Module] = []
        in_features = STATE_DIM
        for _ in range(self.trunk_layers):
            layers.append(nn.Linear(in_features, trunk_hidden))
            layers.append(_activation_module(activation))
            in_features = trunk_hidden
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_hidden, head_hidden),
                          _activation_module(activation),
                          nn.Linear(head_hidden, int(size)))
            for size in TARGET_VOCAB_SIZE
        ])

    def head_for(self, concept_index: int, hidden: torch.Tensor) -> torch.Tensor:
        return self.heads[concept_index](hidden)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameter_count_per_call(self, concept_index: int | None = None) -> int:
        trunk = sum(p.numel() for p in self.trunk.parameters())
        if concept_index is None:
            heads = [sum(p.numel() for p in h.parameters()) for h in self.heads]
            head = float(np.mean(heads))
        else:
            head = sum(p.numel() for p in self.heads[concept_index].parameters())
        return int(trunk + head)

    def architecture_dict(self) -> dict[str, Any]:
        return {"kind": "concept_modular", "trunk_hidden": self.trunk_hidden,
                "trunk_layers": self.trunk_layers, "head_hidden": self.head_hidden,
                "activation": self.activation}


def build_concept_monolithic(seed: int, *, hidden_dim: int = 114,
                             num_hidden_layers: int = 2, activation: str = "relu",
                             device: str | torch.device = "cpu") -> ConceptMonolithicNet:
    with preserve_rng_state():
        torch.manual_seed(int(seed))
        model = ConceptMonolithicNet(hidden_dim=hidden_dim,
                                     num_hidden_layers=num_hidden_layers,
                                     activation=activation)
    return model.to(device=device)


def build_concept_modular(seed: int, *, trunk_hidden: int = 44, trunk_layers: int = 2,
                          head_hidden: int = 34, activation: str = "relu",
                          device: str | torch.device = "cpu") -> ConceptModularNet:
    with preserve_rng_state():
        torch.manual_seed(int(seed))
        model = ConceptModularNet(trunk_hidden=trunk_hidden, trunk_layers=trunk_layers,
                                  head_hidden=head_hidden, activation=activation)
    return model.to(device=device)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _cosine_lr(spec: M21TrainingSpec, step: int, total: int) -> float:
    if spec.scheduler == "constant":
        return spec.learning_rate
    progress = min(max(step / max(total, 1), 0.0), 1.0)
    return spec.learning_rate * 0.5 * (1.0 + math_cos(progress))


def math_cos(progress: float) -> float:
    import math
    return math.cos(math.pi * progress)


def _optimizer(parameters, spec: M21TrainingSpec) -> torch.optim.Optimizer:
    if spec.optimizer == "adam":
        return torch.optim.Adam(parameters, lr=spec.learning_rate,
                                weight_decay=spec.weight_decay)
    if spec.optimizer == "sgd":
        return torch.optim.SGD(parameters, lr=spec.learning_rate,
                               weight_decay=spec.weight_decay)
    return torch.optim.AdamW(parameters, lr=spec.learning_rate,
                             weight_decay=spec.weight_decay)


class _StateCache:
    def __init__(self, device: torch.device):
        self.device = device
        self.onehot = encode_state_indices(VALID_STATES, device=device)
        self.next_class = torch.from_numpy(NEXT_CLASS).to(device=device, dtype=torch.long)
        self.target_labels = torch.from_numpy(TARGET_LABELS).to(device=device, dtype=torch.long)


@torch.inference_mode()
def _classifier_accuracy(model: MicroModel, x: torch.Tensor, y: torch.Tensor,
                         *, device: torch.device, batch_size: int = 4096) -> float:
    model.eval()
    correct = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size].to(device)
        yb = y[start:start + batch_size]
        logits = model(xb)
        correct += int((torch.argmax(logits, dim=1).cpu() == yb).sum().item())
    return correct / max(int(x.shape[0]), 1)


def train_concept_classifier(
    concept_index: int, cache: _StateCache, splits: Mapping[str, np.ndarray],
    model_config: MicroArchitectureConfig, spec: M21TrainingSpec, *, seed: int,
    device: torch.device, tracker: ResourceTracker | None = None,
    save_directory: str | Path | None = None,
) -> tuple[MicroModel, dict[str, Any]]:
    concept_name = CONCEPTS[concept_index]
    train_indices = splits["train"]
    val_indices = splits["validation"]
    test_indices = splits["test"]
    train_t = torch.from_numpy(np.asarray(train_indices, dtype=np.int64)).to(device)
    val_t = torch.from_numpy(np.asarray(val_indices, dtype=np.int64)).to(device)
    test_t = torch.from_numpy(np.asarray(test_indices, dtype=np.int64)).to(device)
    x_train = cache.onehot[train_t].cpu()
    y_train = cache.target_labels[concept_index, train_t].cpu()
    x_val = cache.onehot[val_t].to(device)
    y_val = cache.target_labels[concept_index, val_t]
    x_test = cache.onehot[test_t].to(device)
    y_test = cache.target_labels[concept_index, test_t]
    set_seed(int(seed))
    model = build_micro_model(model_config, seed=int(seed)).to(device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    optimizer = _optimizer(model.parameters(), spec)
    rng = np.random.default_rng([int(seed), 7100 + concept_index])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(spec.steps):
        lr = _cosine_lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch_indices = rng.integers(0, len(train_indices), size=spec.batch_size)
        xb = x_train[batch_indices].to(device)
        yb = y_train[batch_indices].to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_train = float(loss.item())
        completed = step + 1
        if completed % spec.eval_every == 0 or completed == spec.steps:
            model.eval()
            val_loss = float(F.cross_entropy(model(x_val), y_val).item())
            model.train()
            history.append({"step": completed, "train_loss": last_train,
                            "val_loss": val_loss, "lr": lr})
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    validation_accuracy = _classifier_accuracy(model, x_val.cpu(), y_val.cpu(), device=device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_start = time.perf_counter()
    test_accuracy = _classifier_accuracy(model, x_test.cpu(), y_test.cpu(), device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_ms = (time.perf_counter() - eval_start) * 1000.0
    examples = spec.steps * spec.batch_size
    flops = float(6 * model.param_count() * examples)
    if tracker is not None:
        tracker.record_training(steps=spec.steps, examples=examples, flops=flops)
    result = {
        "concept": concept_name, "concept_index": int(concept_index),
        "representation": "concept_state_onehot_v1",
        "model_config": model.architecture_dict(), "param_count": int(model.param_count()),
        "steps": spec.steps, "examples_seen": examples,
        "train_seconds": float(elapsed), "eval_ms": float(eval_ms),
        "estimated_training_flops": flops,
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "validation_accuracy": float(validation_accuracy),
        "test_accuracy": float(test_accuracy),
        "state_sha256": state_dict_sha256(model.state_dict()),
        "history": history, "seed": int(seed),
    }
    if save_directory is not None and tracker is not None:
        pass
    if save_directory is not None:
        manifest = save_m21_checkpoint(
            save_directory, model.state_dict(),
            {"concept": concept_name, "concept_index": int(concept_index),
             "model_config": model.architecture_dict(), "seed": int(seed),
             "state_sha256": result["state_sha256"]}, overwrite=True)
        result["checkpoint"] = {
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": manifest["tensor_sha256"],
            "directory": str(save_directory),
        }
    return model, result


@torch.inference_mode()
def _monolithic_eval(model: ConceptMonolithicNet, cache: _StateCache,
                     state_indices: np.ndarray, concepts_subset: Sequence[int]
                     ) -> tuple[float, float, float]:
    """Return (val loss, target-variable accuracy, full-state accuracy) on all pairs."""
    model.eval()
    device = cache.device
    total_loss = 0.0
    target_correct = 0
    full_correct = 0
    count = 0
    states = np.asarray(state_indices, dtype=np.int64)
    for concept_index in concepts_subset:
        for start in range(0, len(states), 1024):
            batch = states[start:start + 1024]
            batch_t = torch.from_numpy(batch).to(device)
            x = cache.onehot[batch_t]
            concept_ids = torch.full((len(batch),), int(concept_index), dtype=torch.long,
                                     device=device)
            output = model(x, concept_ids)
            target = cache.next_class[int(concept_index), batch_t]
            total_loss += float(model.loss(output, target).item()) * len(batch)
            prediction = model.predict_next(output)
            target_correct += int((prediction[:, TARGET_VAR_INDEX[concept_index]]
                                   == target[:, TARGET_VAR_INDEX[concept_index]]).sum().item())
            full_correct += int((prediction == target).all(dim=1).sum().item())
            count += len(batch)
    return (total_loss / max(count, 1), target_correct / max(count, 1),
            full_correct / max(count, 1))


def train_monolithic_concepts(
    model: ConceptMonolithicNet, cache: _StateCache, splits: Mapping[str, np.ndarray],
    *, train_concepts: Sequence[int], val_concepts: Sequence[int] | None = None,
    replay_concepts: Sequence[int] | None = None, spec: M21TrainingSpec, seed: int,
    tracker: ResourceTracker | None = None,
) -> dict[str, Any]:
    device = cache.device
    train_indices = splits["train"]
    val_indices = splits["validation"]
    val_concepts = list(val_concepts) if val_concepts is not None else list(train_concepts)
    set_seed(int(seed))
    model.to(device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    optimizer = _optimizer(model.parameters(), spec)
    rng = np.random.default_rng([int(seed), 7200 + len(train_concepts) * 7
                                 + (len(replay_concepts) if replay_concepts else 0)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(spec.steps):
        lr = _cosine_lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        concept_ids = rng.choice(np.asarray(train_concepts), size=spec.batch_size)
        state_ids = rng.integers(0, len(train_indices), size=spec.batch_size)
        valid_idx = train_indices[state_ids]
        if replay_concepts is not None:
            replay_ids = rng.choice(np.asarray(replay_concepts), size=spec.batch_size)
            replay_states = train_indices[rng.integers(0, len(train_indices),
                                                       size=spec.batch_size)]
            concept_ids = np.concatenate([concept_ids, replay_ids])
            valid_idx = np.concatenate([valid_idx, replay_states])
        concept_t = torch.from_numpy(concept_ids).to(device=device, dtype=torch.long)
        x_state = cache.onehot[torch.from_numpy(valid_idx).to(device)]
        output = model(x_state, concept_t)
        target = cache.next_class[torch.from_numpy(concept_ids).to(device),
                                  torch.from_numpy(valid_idx).to(device)]
        loss = model.loss(output, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_train = float(loss.item())
        completed = step + 1
        if completed % spec.eval_every == 0 or completed == spec.steps:
            val_loss, val_target_acc, val_full_acc = _monolithic_eval(
                model, cache, val_indices, val_concepts)
            model.train()
            history.append({"step": completed, "train_loss": last_train,
                            "val_loss": val_loss, "val_target_accuracy": val_target_acc,
                            "val_full_state_accuracy": val_full_acc, "lr": lr})
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    examples_per_step = spec.batch_size * (2 if replay_concepts is not None else 1)
    examples = spec.steps * examples_per_step
    flops = float(6 * model.param_count() * examples)
    if tracker is not None:
        tracker.record_training(steps=spec.steps, examples=examples, flops=flops)
    return {
        "model": "monolithic_concept", "train_concepts": list(train_concepts),
        "replay_concepts": list(replay_concepts) if replay_concepts else [],
        "steps": spec.steps, "batch_size": spec.batch_size,
        "new_examples_seen": spec.steps * spec.batch_size,
        "examples_seen": examples, "train_seconds": float(elapsed),
        "estimated_training_flops": flops, "param_count": int(model.param_count()),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "history": history, "state_sha256": state_dict_sha256(model.state_dict()),
        "architecture": model.architecture_dict(), "seed": int(seed),
    }


@torch.inference_mode()
def _modular_eval(model: ConceptModularNet, cache: _StateCache,
                  state_indices: np.ndarray, concepts_subset: Sequence[int]
                  ) -> tuple[float, float]:
    model.eval()
    device = cache.device
    states = np.asarray(state_indices, dtype=np.int64)
    states_t = torch.from_numpy(states).to(device)
    x_all = cache.onehot[states_t]
    hidden = model.trunk(x_all)
    total_loss = 0.0
    correct = 0
    count = 0
    for concept_index in concepts_subset:
        logits = model.head_for(int(concept_index), hidden)
        labels = cache.target_labels[int(concept_index), states_t]
        total_loss += float(F.cross_entropy(logits, labels).item()) * len(states)
        correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
        count += len(states)
    return total_loss / max(count, 1), correct / max(count, 1)


def train_modular_concepts(
    model: ConceptModularNet, cache: _StateCache, splits: Mapping[str, np.ndarray],
    *, train_concepts: Sequence[int], val_concepts: Sequence[int] | None = None,
    spec: M21TrainingSpec, seed: int, tracker: ResourceTracker | None = None,
    freeze_trunk: bool = False, trainable_concepts: Sequence[int] | None = None,
) -> dict[str, Any]:
    device = cache.device
    train_indices = splits["train"]
    val_indices = splits["validation"]
    train_concepts = list(train_concepts)
    val_concepts = list(val_concepts) if val_concepts is not None else list(train_concepts)
    trainable = set(trainable_concepts if trainable_concepts is not None else train_concepts)
    if freeze_trunk:
        for parameter in model.trunk.parameters():
            parameter.requires_grad_(False)
    for concept_index, head in enumerate(model.heads):
        if concept_index not in trainable:
            for parameter in head.parameters():
                parameter.requires_grad_(False)
        else:
            for parameter in head.parameters():
                parameter.requires_grad_(True)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise ValueError("no trainable parameters for modular concept training")
    set_seed(int(seed))
    model.to(device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    optimizer = _optimizer(trainable_parameters, spec)
    rng = np.random.default_rng([int(seed), 7300 + len(train_concepts) * 11
                                 + len(trainable)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(spec.steps):
        lr = _cosine_lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        concept_ids = rng.choice(np.asarray(train_concepts), size=spec.batch_size)
        state_ids = rng.integers(0, len(train_indices), size=spec.batch_size)
        valid_idx = train_indices[state_ids]
        concept_t = torch.from_numpy(concept_ids).to(device=device, dtype=torch.long)
        x_state = cache.onehot[torch.from_numpy(valid_idx).to(device)]
        hidden = model.trunk(x_state)
        loss = torch.zeros((), device=device)
        for concept_index in np.unique(concept_ids):
            mask = concept_t == int(concept_index)
            logits = model.head_for(int(concept_index), hidden[mask])
            labels = cache.target_labels[int(concept_index),
                                         torch.from_numpy(valid_idx).to(device)[mask]]
            loss = loss + F.cross_entropy(logits, labels) * int(mask.sum().item())
        loss = loss / spec.batch_size
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_train = float(loss.item())
        completed = step + 1
        if completed % spec.eval_every == 0 or completed == spec.steps:
            val_loss, _ = _modular_eval(model, cache, val_indices, val_concepts)
            model.train()
            history.append({"step": completed, "train_loss": last_train,
                            "val_loss": val_loss, "lr": lr})
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    examples = spec.steps * spec.batch_size
    active = model.active_parameter_count_per_call()
    flops = float(6 * active * examples)
    if tracker is not None:
        tracker.record_training(steps=spec.steps, examples=examples, flops=flops)
    return {
        "model": "modular_concept", "train_concepts": train_concepts,
        "trainable_concepts": sorted(trainable), "freeze_trunk": bool(freeze_trunk),
        "steps": spec.steps, "batch_size": spec.batch_size, "examples_seen": examples,
        "train_seconds": float(elapsed), "estimated_training_flops": flops,
        "param_count": int(model.param_count()),
        "active_param_count_per_call": int(active),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "history": history, "state_sha256": state_dict_sha256(model.state_dict()),
        "architecture": model.architecture_dict(), "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# Evaluation: individual transitions and sequences
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_individual_mesh(models: Mapping[int, MicroModel], cache: _StateCache,
                             splits: Mapping[str, np.ndarray],
                             concepts_subset: Sequence[int] | None = None
                             ) -> dict[str, Any]:
    concepts = list(concepts_subset) if concepts_subset is not None else list(range(len(CONCEPTS)))
    states = splits["test"]
    states_t = torch.from_numpy(np.asarray(states, dtype=np.int64)).to(cache.device)
    x = cache.onehot[states_t]
    per_concept: dict[str, Any] = {}
    for concept_index in concepts:
        model = models[int(concept_index)]
        model.eval()
        logits = model(x)
        labels = cache.target_labels[int(concept_index), states_t]
        accuracy = float((torch.argmax(logits, dim=1) == labels).float().mean().item())
        per_concept[CONCEPTS[int(concept_index)]] = {"test_accuracy": accuracy}
    values = [item["test_accuracy"] for item in per_concept.values()]
    return {"per_concept": per_concept, "mean_accuracy": float(np.mean(values)),
            "count_states": int(len(states))}


@torch.inference_mode()
def evaluate_individual_monolithic(model: ConceptMonolithicNet, cache: _StateCache,
                                   splits: Mapping[str, np.ndarray],
                                   concepts_subset: Sequence[int] | None = None
                                   ) -> dict[str, Any]:
    concepts = list(concepts_subset) if concepts_subset is not None else list(range(len(CONCEPTS)))
    states = splits["test"]
    states_t = torch.from_numpy(np.asarray(states, dtype=np.int64)).to(cache.device)
    x = cache.onehot[states_t]
    per_concept: dict[str, Any] = {}
    for concept_index in concepts:
        concept_ids = torch.full((len(states),), int(concept_index), dtype=torch.long,
                                 device=cache.device)
        output = model(x, concept_ids)
        target = cache.next_class[int(concept_index), states_t]
        prediction = model.predict_next(output)
        target_var = TARGET_VAR_INDEX[int(concept_index)]
        per_concept[CONCEPTS[int(concept_index)]] = {
            "test_accuracy": float((prediction[:, target_var] == target[:, target_var])
                                   .float().mean().item()),
            "full_state_accuracy": float((prediction == target).all(dim=1).float().mean().item()),
        }
    values = [item["test_accuracy"] for item in per_concept.values()]
    return {"per_concept": per_concept, "mean_accuracy": float(np.mean(values)),
            "count_states": int(len(states))}


@torch.inference_mode()
def evaluate_individual_modular(model: ConceptModularNet, cache: _StateCache,
                                splits: Mapping[str, np.ndarray],
                                concepts_subset: Sequence[int] | None = None
                                ) -> dict[str, Any]:
    concepts = list(concepts_subset) if concepts_subset is not None else list(range(len(CONCEPTS)))
    states = splits["test"]
    states_t = torch.from_numpy(np.asarray(states, dtype=np.int64)).to(cache.device)
    hidden = model.trunk(cache.onehot[states_t])
    per_concept: dict[str, Any] = {}
    for concept_index in concepts:
        logits = model.head_for(int(concept_index), hidden)
        labels = cache.target_labels[int(concept_index), states_t]
        per_concept[CONCEPTS[int(concept_index)]] = {
            "test_accuracy": float((torch.argmax(logits, dim=1) == labels).float().mean().item())}
    values = [item["test_accuracy"] for item in per_concept.values()]
    return {"per_concept": per_concept, "mean_accuracy": float(np.mean(values)),
            "count_states": int(len(states))}


def _sequence_metrics(predicted_trajectory: np.ndarray, suite: SequenceSuite) -> dict[str, Any]:
    exact_steps = np.all(predicted_trajectory[:, 1:] == suite.trajectory[:, 1:], axis=2)
    step_target_correct = np.zeros_like(exact_steps, dtype=bool)
    for step in range(suite.length):
        target_vars = TARGET_VAR_INDEX[suite.concepts[:, step]]
        rows = np.arange(suite.count)
        step_target_correct[:, step] = (
            predicted_trajectory[rows, step + 1, target_vars]
            == suite.trajectory[rows, step + 1, target_vars])
    all_steps_exact = exact_steps.all(axis=1)
    steps_before_first_error = np.where(
        all_steps_exact, suite.length,
        np.argmin(exact_steps, axis=1))
    invalid = invalid_state_mask(predicted_trajectory[:, 1:].reshape(-1, len(VARIABLES)))
    return {
        "count": int(suite.count), "length": int(suite.length),
        "sequence_final_state_accuracy": float(exact_steps[:, -1].mean()),
        "zero_error_sequence_fraction": float(all_steps_exact.mean()),
        "step_full_state_accuracy": float(exact_steps.mean()),
        "step_target_variable_accuracy": float(step_target_correct.mean()),
        "mean_steps_before_first_error": float(steps_before_first_error.mean()),
        "invalid_state_frequency": float(invalid.mean()),
    }


@torch.inference_mode()
def evaluate_sequences_mesh(models: Mapping[int, MicroModel], suite: SequenceSuite,
                            *, device: torch.device) -> dict[str, Any]:
    start = time.perf_counter()
    states = VALID_STATES[suite.initial_valid_indices].copy()
    n = suite.count
    trajectory = np.zeros((n, suite.length + 1, len(VARIABLES)), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        x_state = encode_state_indices(states, device=device)
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            model = models[int(concept_index)]
            model.eval()
            logits = model(x_state[rows])
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            states[rows, TARGET_VAR_INDEX[int(concept_index)]] = prediction
        trajectory[:, step + 1] = states
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite)
    active_counts = [models[int(c)].param_count() for c in range(len(CONCEPTS))]
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(n, 1),
        "latency_ms_per_step_per_sequence": latency_ms / max(n * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(np.mean([
            active_counts[int(c)] for c in suite.concepts.reshape(-1)])),
        "activated_parameter_work_per_sequence": float(np.sum(
            [active_counts[int(c)] for c in suite.concepts.reshape(-1)]) / max(n, 1)),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_sequences_monolithic(model: ConceptMonolithicNet, suite: SequenceSuite,
                                  *, device: torch.device) -> dict[str, Any]:
    start = time.perf_counter()
    states = VALID_STATES[suite.initial_valid_indices].copy()
    n = suite.count
    trajectory = np.zeros((n, suite.length + 1, len(VARIABLES)), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        x_state = encode_state_indices(states, device=device)
        concept_ids = torch.from_numpy(suite.concepts[:, step]).to(device=device,
                                                                    dtype=torch.long)
        output = model(x_state, concept_ids)
        states = model.predict_next(output).cpu().numpy()
        trajectory[:, step + 1] = states
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite)
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(n, 1),
        "latency_ms_per_step_per_sequence": latency_ms / max(n * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(model.param_count()),
        "activated_parameter_work_per_sequence": float(model.param_count() * suite.length),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_sequences_modular(model: ConceptModularNet, suite: SequenceSuite,
                               *, device: torch.device) -> dict[str, Any]:
    start = time.perf_counter()
    states = VALID_STATES[suite.initial_valid_indices].copy()
    n = suite.count
    trajectory = np.zeros((n, suite.length + 1, len(VARIABLES)), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        x_state = encode_state_indices(states, device=device)
        hidden = model.trunk(x_state)
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            logits = model.head_for(int(concept_index), hidden[rows])
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            states[rows, TARGET_VAR_INDEX[int(concept_index)]] = prediction
        trajectory[:, step + 1] = states
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite)
    active = [model.active_parameter_count_per_call(c) for c in range(len(CONCEPTS))]
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(n, 1),
        "latency_ms_per_step_per_sequence": latency_ms / max(n * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(np.mean(
            [active[int(c)] for c in suite.concepts.reshape(-1)])),
        "activated_parameter_work_per_sequence": float(np.sum(
            [active[int(c)] for c in suite.concepts.reshape(-1)]) / max(n, 1)),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


def evaluate_sequences_symbolic(suite: SequenceSuite) -> dict[str, Any]:
    metrics = _sequence_metrics(suite.trajectory, suite)
    metrics.update({
        "latency_ms_total": 0.0, "latency_ms_per_sequence": 0.0,
        "latency_ms_per_step_per_sequence": 0.0,
        "mean_activated_models_per_step": 0.0,
        "mean_active_parameters_per_step": 0.0,
        "activated_parameter_work_per_sequence": 0.0,
        "encoding_decoding_included_in_latency": False,
    })
    return metrics


# ---------------------------------------------------------------------------
# Experiment orchestration: concept screening, joint baselines and retention
# ---------------------------------------------------------------------------

def run_concept_screening(
    output_dir: str | Path, *, device: str | torch.device, tracker: ResourceTracker,
    dataset_seed: int = 20261231, seed: int = 42, steps: int = 400,
    hidden_options: Sequence[int] = (16, 32, 64),
) -> dict[str, Any]:
    target_device = torch.device(device)
    splits = state_splits(dataset_seed)
    cache = _StateCache(target_device)
    spec = M21TrainingSpec(steps=steps, eval_every=100, batch_size=256)
    candidates: dict[str, Any] = {}
    for hidden in hidden_options:
        per_concept: dict[str, Any] = {}
        for concept_index in OLD_INDICES:
            config = MicroArchitectureConfig(
                input_dim=STATE_DIM, output_dim=int(TARGET_VOCAB_SIZE[concept_index]),
                hidden_dim=int(hidden), num_hidden_layers=2, activation="relu")
            model, result = train_concept_classifier(
                concept_index, cache, splits, config, spec,
                seed=seed * 1000 + 100 + concept_index, device=target_device, tracker=tracker)
            per_concept[CONCEPTS[concept_index]] = {
                "validation_accuracy": result["validation_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "param_count": result["param_count"],
                "train_seconds": result["train_seconds"],
            }
        candidates[str(int(hidden))] = {
            "hidden_dim": int(hidden), "per_concept": per_concept,
            "mean_validation_accuracy": float(np.mean(
                [item["validation_accuracy"] for item in per_concept.values()])),
            "mean_test_accuracy": float(np.mean(
                [item["test_accuracy"] for item in per_concept.values()])),
            "mean_param_count": float(np.mean(
                [item["param_count"] for item in per_concept.values()])),
        }
    ranking = sorted(candidates, key=lambda key: (
        -candidates[key]["mean_validation_accuracy"], int(key)))
    selected_hidden = int(ranking[0])
    return {
        "stage": "G_screening",
        "dataset_seed": dataset_seed, "model_seed": int(seed), "steps": steps,
        "hidden_options": [int(h) for h in hidden_options],
        "candidates": candidates,
        "validation_ranking": [int(key) for key in ranking],
        "selected_hidden_dim": selected_hidden,
        "selection_rule": "highest mean validation transition accuracy on old concepts; "
                          "ties broken by smaller hidden width",
        "screening_concepts": list(OLD_CONCEPTS),
    }


def _train_mesh_set(
    concepts: Sequence[int], cache: _StateCache, splits: Mapping[str, np.ndarray],
    *, config: Mapping[str, Any], spec: M21TrainingSpec, seed: int, device: torch.device,
    tracker: ResourceTracker, save_root: Path | None = None,
) -> tuple[dict[int, MicroModel], dict[int, dict[str, Any]]]:
    models: dict[int, MicroModel] = {}
    results: dict[int, dict[str, Any]] = {}
    for concept_index in concepts:
        model_config = MicroArchitectureConfig(
            input_dim=STATE_DIM, output_dim=int(TARGET_VOCAB_SIZE[concept_index]),
            hidden_dim=int(config["hidden_dim"]),
            num_hidden_layers=int(config["num_hidden_layers"]),
            activation=config["activation"])
        save_dir = (save_root / CONCEPTS[concept_index] / "v1") if save_root else None
        model, result = train_concept_classifier(
            concept_index, cache, splits, model_config, spec,
            seed=seed * 1000 + 100 + concept_index, device=device, tracker=tracker,
            save_directory=save_dir)
        models[int(concept_index)] = model
        results[int(concept_index)] = result
    return models, results


def _evaluate_joint_arms(
    output_dir: Path, *, protocol: Mapping[str, Any], dataset_seed: int, suite_seed: int,
    seed: int, device: torch.device, tracker: ResourceTracker,
) -> dict[str, Any]:
    from seedcode.meshconcept.m21.common import build_evaluation_bundle  # noqa: F401
    splits = state_splits(dataset_seed)
    suites = generate_sequence_suites(dataset_seed, split=splits)
    cache = _StateCache(device)
    concept_config = protocol.get("selected_concept_config", {
        "hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
        "individual_steps": 600, "baseline_steps": 800})
    indiv_spec = M21TrainingSpec(steps=int(concept_config["individual_steps"]),
                                 eval_every=max(100, int(concept_config["individual_steps"]) // 6),
                                 batch_size=256)
    baseline_steps = int(concept_config["baseline_steps"])
    baseline_spec = M21TrainingSpec(steps=baseline_steps,
                                    eval_every=max(100, baseline_steps // 8), batch_size=256)
    all_concepts = tuple(range(len(CONCEPTS)))
    mesh_save = output_dir / "models" / "concepts" / f"pair{dataset_seed}" / f"seed{seed}" / "mesh"
    mesh_models, mesh_results = _train_mesh_set(
        all_concepts, cache, splits, config=concept_config, spec=indiv_spec, seed=seed,
        device=device, tracker=tracker, save_root=mesh_save)
    mono_cfg = concept_config.get("monolithic", {})
    modular_cfg = concept_config.get("modular", {})
    monolithic = build_concept_monolithic(
        seed * 1000 + 200, hidden_dim=int(mono_cfg.get("hidden_dim", 114)),
        num_hidden_layers=int(mono_cfg.get("num_hidden_layers", 2)),
        activation=mono_cfg.get("activation", "relu"), device=device)
    mono_result = train_monolithic_concepts(
        monolithic, cache, splits, train_concepts=all_concepts, spec=baseline_spec,
        seed=seed, tracker=tracker)
    modular = build_concept_modular(
        seed * 1000 + 300, trunk_hidden=int(modular_cfg.get("trunk_hidden", 44)),
        trunk_layers=int(modular_cfg.get("trunk_layers", 2)),
        head_hidden=int(modular_cfg.get("head_hidden", 34)),
        activation=modular_cfg.get("activation", "relu"), device=device)
    mod_result = train_modular_concepts(
        modular, cache, splits, train_concepts=all_concepts, spec=baseline_spec,
        seed=seed, tracker=tracker)
    arms_joint: dict[str, Any] = {}
    individual = {
        "mesh": evaluate_individual_mesh(mesh_models, cache, splits),
        "monolithic": evaluate_individual_monolithic(monolithic, cache, splits),
        "modular": evaluate_individual_modular(modular, cache, splits),
    }
    individual["symbolic"] = {
        "per_concept": {name: {"test_accuracy": 1.0} for name in CONCEPTS},
        "mean_accuracy": 1.0, "count_states": int(len(splits["test"]))}
    sequence_results: dict[str, dict[str, Any]] = {
        "mesh": {}, "monolithic": {}, "modular": {}, "symbolic": {}}
    for suite_name, suite in suites.items():
        sequence_results["mesh"][suite_name] = evaluate_sequences_mesh(
            mesh_models, suite, device=device)
        sequence_results["monolithic"][suite_name] = evaluate_sequences_monolithic(
            monolithic, suite, device=device)
        sequence_results["modular"][suite_name] = evaluate_sequences_modular(
            modular, suite, device=device)
        sequence_results["symbolic"][suite_name] = evaluate_sequences_symbolic(suite)
    return {
        "dataset_seed": dataset_seed, "suite_seed": suite_seed, "model_seed": int(seed),
        "individual_transition": individual,
        "sequences": sequence_results,
        "training": {
            "mesh": {"param_count_total": int(sum(m.param_count() for m in mesh_models.values())),
                     "active_param_count_per_step_mean": float(np.mean(
                         [m.param_count() for m in mesh_models.values()])),
                     "concept_config": concept_config,
                     "individual_steps": int(concept_config["individual_steps"]),
                     "training_cost": {
                         "num_models": len(mesh_models),
                         "steps_total": int(concept_config["individual_steps"]) * len(mesh_models),
                         "examples_total": int(concept_config["individual_steps"]) * 256 * len(mesh_models),
                         "train_seconds": float(sum(
                             result["train_seconds"] for result in mesh_results.values())),
                         "estimated_training_flops": float(sum(
                             6 * m.param_count() * int(concept_config["individual_steps"]) * 256
                             for m in mesh_models.values()))}},
            "monolithic": mono_result,
            "modular": mod_result,
            "symbolic": {"param_count_total": 0, "training_cost": {"steps_total": 0,
                                                                   "examples_total": 0,
                                                                   "estimated_training_flops": 0.0}},
        },
        "models": {"mesh": mesh_models, "monolithic": monolithic, "modular": modular},
        "suite_manifest": {name: suite.to_manifest() for name, suite in suites.items()},
    }


def _evaluate_retention_arms(
    output_dir: Path, *, protocol: Mapping[str, Any], dataset_seed: int,
    seed: int, device: torch.device, tracker: ResourceTracker,
) -> dict[str, Any]:
    splits = state_splits(dataset_seed)
    suites = generate_sequence_suites(dataset_seed, split=splits)
    cache = _StateCache(device)
    concept_config = protocol.get("selected_concept_config", {
        "hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
        "individual_steps": 600, "baseline_steps": 800})
    indiv_spec = M21TrainingSpec(steps=int(concept_config["individual_steps"]),
                                 eval_every=max(100, int(concept_config["individual_steps"]) // 6),
                                 batch_size=256)
    baseline_steps = int(concept_config["baseline_steps"])
    baseline_spec = M21TrainingSpec(steps=baseline_steps,
                                    eval_every=max(100, baseline_steps // 8), batch_size=256)
    results: dict[str, Any] = {}

    # MeshConcept: independent old models, then new models; old checkpoints frozen.
    mesh_root = (output_dir / "models" / "concept_retention" / f"pair{dataset_seed}" /
                 f"seed{seed}" / "mesh")
    old_models, old_results = _train_mesh_set(
        OLD_INDICES, cache, splits, config=concept_config, spec=indiv_spec, seed=seed,
        device=device, tracker=tracker, save_root=mesh_root / "old")
    old_hashes_before = {}
    for concept_index in OLD_INDICES:
        directory = mesh_root / "old" / CONCEPTS[concept_index] / "v1"
        from seedcode.meshconcept.m21.common import read_json
        manifest = read_json(directory / "manifest.json")
        state, _ = load_m21_checkpoint(directory)
        old_hashes_before[CONCEPTS[concept_index]] = {
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": manifest["tensor_sha256"],
            "weights_sha256": manifest["weights_sha256"]}
    old_before = evaluate_individual_mesh(old_models, cache, splits, OLD_INDICES)
    new_models, new_results = _train_mesh_set(
        NEW_INDICES, cache, splits, config=concept_config, spec=indiv_spec, seed=seed,
        device=device, tracker=tracker, save_root=mesh_root / "new")
    old_hashes_after = {}
    unchanged = True
    for concept_index in OLD_INDICES:
        directory = mesh_root / "old" / CONCEPTS[concept_index] / "v1"
        from seedcode.meshconcept.m21.common import read_json
        manifest = read_json(directory / "manifest.json")
        state, _ = load_m21_checkpoint(directory)
        after = {"manifest_sha256": manifest["manifest_sha256"],
                 "tensor_sha256": manifest["tensor_sha256"],
                 "weights_sha256": manifest["weights_sha256"]}
        old_hashes_after[CONCEPTS[concept_index]] = after
        unchanged = unchanged and after == old_hashes_before[CONCEPTS[concept_index]]
    old_after = evaluate_individual_mesh(old_models, cache, splits, OLD_INDICES)
    new_after = evaluate_individual_mesh(new_models, cache, splits, NEW_INDICES)
    combined_models = {**old_models, **new_models}
    mixed = evaluate_sequences_mesh(combined_models, suites["retention_mixed_sequences"],
                                    device=device)
    per_concept_retention = {
        name: (old_after["per_concept"][name]["test_accuracy"]
               / old_before["per_concept"][name]["test_accuracy"]
               if old_before["per_concept"][name]["test_accuracy"] > 0 else None)
        for name in OLD_CONCEPTS}
    valid_ratios = [v for v in per_concept_retention.values() if v is not None]
    results["mesh"] = {
        "old_before": old_before, "old_after": old_after, "new_after": new_after,
        "old_capability_retention": (float(np.mean(valid_ratios))
                                     if len(valid_ratios) == len(OLD_CONCEPTS) else None),
        "old_capability_retention_by_concept": per_concept_retention,
        "recognition": None, "mixed_sequences": mixed,
        "retention_mixed_sequence_state_accuracy": mixed["sequence_final_state_accuracy"],
        "frozen_checkpoints_unchanged": bool(unchanged),
        "old_checkpoint_hashes": {"before": old_hashes_before, "after": old_hashes_after},
        "isolated_degradation_max_abs": float(max(
            0.0,
            max(old_before["per_concept"][n]["test_accuracy"]
                - old_after["per_concept"][n]["test_accuracy"] for n in OLD_CONCEPTS))),
        "isolated_performance_unchanged": bool(all(
            abs(old_before["per_concept"][n]["test_accuracy"]
                - old_after["per_concept"][n]["test_accuracy"]) <= 1e-12
            for n in OLD_CONCEPTS)),
        "parameter_growth": int(sum(new_models[c].param_count() for c in NEW_INDICES)),
        "total_parameters": int(sum(combined_models[c].param_count()
                                    for c in range(len(CONCEPTS)))),
        "new_stage_cost": {
            "num_models": len(NEW_INDICES), "steps_total": indiv_spec.steps * len(NEW_INDICES),
            "examples_total": indiv_spec.steps * 256 * len(NEW_INDICES),
            "train_seconds": float(sum(new_results[c]["train_seconds"] for c in NEW_INDICES)),
            "old_stage_train_seconds": float(sum(
                old_results[c]["train_seconds"] for c in OLD_INDICES)),
            "estimated_training_flops": float(sum(
                6 * new_models[c].param_count() * indiv_spec.steps * 256 for c in NEW_INDICES))},
    }

    # Monolithic sequential and replay.
    mono_cfg = concept_config.get("monolithic", {})
    modular_cfg = concept_config.get("modular", {})
    for arm_name, replay in (("monolithic_sequential", False), ("monolithic_replay", True)):
        monolithic = build_concept_monolithic(
            seed * 1000 + 400, hidden_dim=int(mono_cfg.get("hidden_dim", 114)),
            num_hidden_layers=int(mono_cfg.get("num_hidden_layers", 2)),
            activation=mono_cfg.get("activation", "relu"), device=device)
        stage1 = train_monolithic_concepts(
            monolithic, cache, splits, train_concepts=OLD_INDICES,
            spec=baseline_spec, seed=seed, tracker=tracker)
        old_before_arm = evaluate_individual_monolithic(
            monolithic, cache, splits, OLD_INDICES)
        stage2 = train_monolithic_concepts(
            monolithic, cache, splits, train_concepts=NEW_INDICES,
            replay_concepts=OLD_INDICES if replay else None,
            spec=baseline_spec, seed=seed, tracker=tracker)
        old_after_arm = evaluate_individual_monolithic(
            monolithic, cache, splits, OLD_INDICES)
        new_after_arm = evaluate_individual_monolithic(
            monolithic, cache, splits, NEW_INDICES)
        mixed = evaluate_sequences_monolithic(
            monolithic, suites["retention_mixed_sequences"], device=device)
        per_retention = {
            name: (old_after_arm["per_concept"][name]["test_accuracy"]
                   / old_before_arm["per_concept"][name]["test_accuracy"]
                   if old_before_arm["per_concept"][name]["test_accuracy"] > 0 else None)
            for name in OLD_CONCEPTS}
        valid_ratios = [v for v in per_retention.values() if v is not None]
        results[arm_name] = {
            "old_before": old_before_arm, "old_after": old_after_arm,
            "new_after": new_after_arm,
            "old_capability_retention": (float(np.mean(valid_ratios))
                                         if len(valid_ratios) == len(OLD_CONCEPTS) else None),
            "old_capability_retention_by_concept": per_retention,
            "mixed_sequences": mixed,
            "retention_mixed_sequence_state_accuracy": mixed["sequence_final_state_accuracy"],
            "frozen_checkpoints_unchanged": False,
            "old_weights_modified": bool(stage1["state_sha256"] != stage2["state_sha256"]),
            "isolated_degradation_max_abs": float(max(
                0.0, max(old_before_arm["per_concept"][n]["test_accuracy"]
                         - old_after_arm["per_concept"][n]["test_accuracy"]
                         for n in OLD_CONCEPTS))),
            "isolated_performance_unchanged": bool(all(
                abs(old_before_arm["per_concept"][n]["test_accuracy"]
                    - old_after_arm["per_concept"][n]["test_accuracy"]) <= 1e-12
                for n in OLD_CONCEPTS)),
            "parameter_growth": 0,
            "total_parameters": int(monolithic.param_count()),
            "stage1": stage1, "stage2": stage2,
            "new_stage_cost": {
                "steps_total": stage2["steps"], "examples_total": stage2["examples_seen"],
                "new_examples_total": stage2["new_examples_seen"],
                "estimated_training_flops": stage2["estimated_training_flops"]},
        }

    # Frozen modular experts: train trunk+old heads, freeze, add/train new heads only.
    modular = build_concept_modular(
        seed * 1000 + 500, trunk_hidden=int(modular_cfg.get("trunk_hidden", 44)),
        trunk_layers=int(modular_cfg.get("trunk_layers", 2)),
        head_hidden=int(modular_cfg.get("head_hidden", 34)),
        activation=modular_cfg.get("activation", "relu"), device=device)
    stage1 = train_modular_concepts(
        modular, cache, splits, train_concepts=OLD_INDICES, spec=baseline_spec,
        seed=seed, tracker=tracker)
    old_before_mod = evaluate_individual_modular(modular, cache, splits, OLD_INDICES)
    frozen_before = state_dict_sha256({
        **{f"trunk.{k}": v for k, v in modular.trunk.state_dict().items()},
        **{f"old_heads.{i}.{k}": v for i, h in enumerate(modular.heads)
           for k, v in h.state_dict().items() if i in OLD_INDICES}})
    stage2 = train_modular_concepts(
        modular, cache, splits, train_concepts=NEW_INDICES, spec=baseline_spec,
        seed=seed, tracker=tracker, freeze_trunk=True, trainable_concepts=NEW_INDICES)
    frozen_after = state_dict_sha256({
        **{f"trunk.{k}": v for k, v in modular.trunk.state_dict().items()},
        **{f"old_heads.{i}.{k}": v for i, h in enumerate(modular.heads)
           for k, v in h.state_dict().items() if i in OLD_INDICES}})
    old_after_mod = evaluate_individual_modular(modular, cache, splits, OLD_INDICES)
    new_after_mod = evaluate_individual_modular(modular, cache, splits, NEW_INDICES)
    mixed_mod = evaluate_sequences_modular(
        modular, suites["retention_mixed_sequences"], device=device)
    per_retention_mod = {
        name: (old_after_mod["per_concept"][name]["test_accuracy"]
               / old_before_mod["per_concept"][name]["test_accuracy"]
               if old_before_mod["per_concept"][name]["test_accuracy"] > 0 else None)
        for name in OLD_CONCEPTS}
    valid_ratios = [v for v in per_retention_mod.values() if v is not None]
    results["modular_frozen_experts"] = {
        "old_before": old_before_mod, "old_after": old_after_mod,
        "new_after": new_after_mod,
        "old_capability_retention": (float(np.mean(valid_ratios))
                                     if len(valid_ratios) == len(OLD_CONCEPTS) else None),
        "old_capability_retention_by_concept": per_retention_mod,
        "mixed_sequences": mixed_mod,
        "retention_mixed_sequence_state_accuracy": mixed_mod["sequence_final_state_accuracy"],
        "frozen_checkpoints_unchanged": bool(frozen_before == frozen_after),
        "frozen_parameter_hash_before": frozen_before,
        "frozen_parameter_hash_after": frozen_after,
        "old_weights_modified": bool(frozen_before != frozen_after),
        "isolated_degradation_max_abs": float(max(
            0.0, max(old_before_mod["per_concept"][n]["test_accuracy"]
                     - old_after_mod["per_concept"][n]["test_accuracy"]
                     for n in OLD_CONCEPTS))),
        "isolated_performance_unchanged": bool(all(
            abs(old_before_mod["per_concept"][n]["test_accuracy"]
                - old_after_mod["per_concept"][n]["test_accuracy"]) <= 1e-12
            for n in OLD_CONCEPTS)),
        "parameter_growth": int(sum(sum(p.numel() for p in modular.heads[c].parameters())
                                    for c in NEW_INDICES)),
        "total_parameters": int(modular.param_count()),
        "stage1": stage1, "stage2": stage2,
        "new_stage_cost": {
            "steps_total": stage2["steps"], "examples_total": stage2["examples_seen"],
            "new_examples_total": stage2["examples_seen"],
            "estimated_training_flops": stage2["estimated_training_flops"]},
    }
    return {"dataset_seed": dataset_seed, "model_seed": int(seed), "arms": results,
            "suite_manifest": {name: suite.to_manifest() for name, suite in suites.items()},
            "split_sizes": {k: int(len(v)) for k, v in splits.items()},
            "split_fingerprints": {k: hashlib.sha256(
                np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                for k, v in splits.items()}}


def run_concept_experiment(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    device: str | torch.device, tracker: ResourceTracker,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run G2 joint concept baselines and G3 retention on confirmation data."""
    target_device = torch.device(device)
    output_dir = Path(output_dir)
    joint_runs: list[dict[str, Any]] = []
    retention_runs: list[dict[str, Any]] = []
    for dataset_seed, suite_seed in dataset_pairs:
        for seed in seeds:
            joint = _evaluate_joint_arms(
                output_dir, protocol=protocol, dataset_seed=dataset_seed,
                suite_seed=suite_seed, seed=int(seed), device=target_device, tracker=tracker)
            # Do not persist model objects in JSON.
            joint_public = {k: v for k, v in joint.items() if k != "models"}
            joint_runs.append(joint_public)
            retention = _evaluate_retention_arms(
                output_dir, protocol=protocol, dataset_seed=dataset_seed,
                seed=int(seed), device=target_device, tracker=tracker)
            retention_runs.append(retention)

    arms = ("mesh", "monolithic", "modular", "symbolic")
    suite_names = list(generate_sequence_suites(dataset_pairs[0][0]).keys())
    aggregate: dict[str, Any] = {"individual": {}, "sequences": {}, "training": {}}
    for arm in arms:
        individual_values = [run["individual_transition"][arm]["mean_accuracy"]
                             for run in joint_runs]
        aggregate["individual"][arm] = {
            "mean_accuracy": {"mean": mean_std(individual_values)[0],
                              "std": mean_std(individual_values)[1]},
            "runs": len(individual_values),
        }
        aggregate["sequences"][arm] = {}
        for suite_name in suite_names:
            per_suite = [run["sequences"][arm][suite_name] for run in joint_runs]
            aggregate["sequences"][arm][suite_name] = {
                key: {"mean": mean_std([item[key] for item in per_suite])[0],
                      "std": mean_std([item[key] for item in per_suite])[1]}
                for key in ("sequence_final_state_accuracy", "zero_error_sequence_fraction",
                            "step_full_state_accuracy", "step_target_variable_accuracy",
                            "mean_steps_before_first_error", "invalid_state_frequency",
                            "latency_ms_per_sequence", "latency_ms_per_step_per_sequence",
                            "mean_activated_models_per_step",
                            "mean_active_parameters_per_step",
                            "activated_parameter_work_per_sequence")}
    for arm in ("mesh", "monolithic", "modular"):
        if arm == "mesh":
            aggregate["training"][arm] = {
                "param_count_total": mean_std([float(run["training"]["mesh"]["param_count_total"])
                                               for run in joint_runs])[0],
                "active_param_count_per_step_mean": mean_std(
                    [run["training"]["mesh"]["active_param_count_per_step_mean"]
                     for run in joint_runs])[0],
                "estimated_training_flops_total": mean_std(
                    [run["training"]["mesh"]["training_cost"]["estimated_training_flops"]
                     for run in joint_runs])[0],
                "mean_train_seconds": mean_std(
                    [run["training"]["mesh"]["training_cost"]["train_seconds"]
                     for run in joint_runs])[0],
            }
        else:
            active_values = []
            for run in joint_runs:
                train = run["training"][arm]
                active_values.append(float(train.get(
                    "active_param_count_per_call", train.get("param_count", 0))))
            aggregate["training"][arm] = {
                "param_count_total": mean_std(
                    [float(run["training"][arm]["param_count"]) for run in joint_runs])[0],
                "active_param_count_per_step_mean": mean_std(active_values)[0],
                "estimated_training_flops_total": mean_std(
                    [run["training"][arm]["estimated_training_flops"] for run in joint_runs])[0],
                "mean_train_seconds": mean_std(
                    [run["training"][arm]["train_seconds"] for run in joint_runs])[0],
            }
    retention_arms = ("mesh", "monolithic_sequential", "monolithic_replay",
                      "modular_frozen_experts")
    retention_aggregate: dict[str, Any] = {}
    for arm in retention_arms:
        per_arm = [run["arms"][arm] for run in retention_runs]
        def _m(path: Sequence[str]):
            values = []
            for item in per_arm:
                current: Any = item
                for key in path:
                    if current is None:
                        break
                    current = current.get(key) if isinstance(current, dict) else None
                values.append(current)
            numeric = [float(v) for v in values if isinstance(v, (int, float))
                       and not isinstance(v, bool)]
            if len(numeric) != len(values) or not numeric:
                return {"mean": None, "std": None}
            return {"mean": mean_std(numeric)[0], "std": mean_std(numeric)[1]}
        retention_aggregate[arm] = {
            "old_capability_retention": _m(["old_capability_retention"]),
            "old_before_accuracy": _m(["old_before", "mean_accuracy"]),
            "old_after_accuracy": _m(["old_after", "mean_accuracy"]),
            "new_accuracy": _m(["new_after", "mean_accuracy"]),
            "mixed_sequence_final_state_accuracy": _m(
                ["retention_mixed_sequence_state_accuracy"]),
            "mixed_step_full_state_accuracy": _m(
                ["mixed_sequences", "step_full_state_accuracy"]),
            "mixed_step_target_variable_accuracy": _m(
                ["mixed_sequences", "step_target_variable_accuracy"]),
            "frozen_checkpoints_unchanged_all_runs": all(
                bool(item.get("frozen_checkpoints_unchanged")) for item in per_arm),
            "isolated_performance_unchanged_all_runs": all(
                bool(item.get("isolated_performance_unchanged")) for item in per_arm),
            "max_isolated_degradation": mean_std(
                [float(item.get("isolated_degradation_max_abs", 0.0))
                 for item in per_arm])[0],
            "parameter_growth": _m(["parameter_growth"]),
            "total_parameters": _m(["total_parameters"]),
            "new_stage_steps": _m(["new_stage_cost", "steps_total"]),
            "new_stage_examples": _m(["new_stage_cost", "examples_total"]),
            "new_stage_estimated_flops": _m(["new_stage_cost", "estimated_training_flops"]),
            "runs": len(per_arm),
        }
    concept_result = {
        "stage": "G_concept",
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "task_description": "Synthetic 7-variable discrete state world with 10 manually named "
                            "deterministic concept transitions; all variables are observable; "
                            "no hidden simulator variables are provided as inputs.",
        "state_variables": list(VARIABLES),
        "vocabularies": {name: list(VOCAB[name]) for name in VARIABLES},
        "concepts": [
            {"name": CONCEPTS[i], "target_variable": str(VARIABLES[TARGET_VAR_INDEX[i]]),
             "target_vocabulary_size": int(TARGET_VOCAB_SIZE[i]),
             "old": i in OLD_INDICES, "new": i in NEW_INDICES}
            for i in range(len(CONCEPTS))],
        "simulator_deterministic": True,
        "valid_state_count": N_VALID_STATES,
        "suite_manifest": {
            name: suite.to_manifest() for name, suite in
            generate_sequence_suites(dataset_pairs[0][0]).items()},
        "aggregate": aggregate,
        "runs": joint_runs,
    }
    retention_result = {
        "stage": "G_concept_retention",
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "old_concepts": list(OLD_CONCEPTS),
        "new_concepts": list(NEW_CONCEPTS),
        "aggregate": retention_aggregate,
        "runs": retention_runs,
    }
    return concept_result, retention_result


def refresh_concept_aggregate(result: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute derived aggregate fields from stored per-run concept results."""
    runs = result.get("runs", [])
    if not runs:
        return dict(result)
    updated = dict(result)
    aggregate = dict(updated.get("aggregate", {}))
    arms = ("mesh", "monolithic", "modular", "symbolic")
    suite_names = list(runs[0]["sequences"]["mesh"].keys())
    metric_keys = ("sequence_final_state_accuracy", "zero_error_sequence_fraction",
                   "step_full_state_accuracy", "step_target_variable_accuracy",
                   "mean_steps_before_first_error", "invalid_state_frequency",
                   "latency_ms_per_sequence", "latency_ms_per_step_per_sequence",
                   "mean_activated_models_per_step", "mean_active_parameters_per_step",
                   "activated_parameter_work_per_sequence")
    aggregate["individual"] = {}
    aggregate["sequences"] = {}
    for arm in arms:
        values = [run["individual_transition"][arm]["mean_accuracy"] for run in runs]
        aggregate["individual"][arm] = {
            "mean_accuracy": {"mean": mean_std(values)[0], "std": mean_std(values)[1]},
            "runs": len(values)}
        aggregate["sequences"][arm] = {}
        for suite_name in suite_names:
            per_suite = [run["sequences"][arm][suite_name] for run in runs]
            aggregate["sequences"][arm][suite_name] = {
                key: {"mean": mean_std([item[key] for item in per_suite])[0],
                      "std": mean_std([item[key] for item in per_suite])[1]}
                for key in metric_keys if key in per_suite[0]}
    training: dict[str, Any] = {}
    mesh_runs = [run["training"]["mesh"] for run in runs]
    mesh_seconds = [r["training_cost"].get("train_seconds") for r in mesh_runs]
    training["mesh"] = {
        "param_count_total": mean_std([float(r["param_count_total"]) for r in mesh_runs])[0],
        "active_param_count_per_step_mean": mean_std(
            [r["active_param_count_per_step_mean"] for r in mesh_runs])[0],
        "estimated_training_flops_total": mean_std(
            [r["training_cost"]["estimated_training_flops"] for r in mesh_runs])[0],
        "mean_train_seconds": (mean_std([float(v) for v in mesh_seconds if v is not None])[0]
                               if any(v is not None for v in mesh_seconds) else None),
    }
    for arm in ("monolithic", "modular"):
        arm_runs = [run["training"][arm] for run in runs]
        if arm == "monolithic":
            active = [float(r.get("active_param_count_per_call", r.get("param_count", 0)))
                      for r in arm_runs]
        else:
            active = [float(r.get("active_param_count_per_call", r.get("param_count", 0)))
                      for r in arm_runs]
        training[arm] = {
            "param_count_total": mean_std([float(r["param_count"]) for r in arm_runs])[0],
            "active_param_count_per_step_mean": mean_std(active)[0],
            "estimated_training_flops_total": mean_std(
                [r["estimated_training_flops"] for r in arm_runs])[0],
            "mean_train_seconds": mean_std([r["train_seconds"] for r in arm_runs])[0],
        }
    training["symbolic"] = {"param_count_total": 0.0,
                            "estimated_training_flops_total": 0.0}
    aggregate["training"] = training
    updated["aggregate"] = aggregate
    return updated


def run_matched_examples_concept_diagnostic(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    dataset_pairs: Sequence[tuple[int, int]], seeds: Sequence[int],
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Post-hoc fairness check: train dense concept baselines with matched per-concept examples.

    The frozen protocol trained joint baselines for ``baseline_steps`` total optimizer steps
    while each independent mesh concept model received ``individual_steps`` steps on its own
    concept.  This diagnostic gives each joint baseline ``individual_steps * num_concepts``
    steps, so every concept receives the same expected number of training examples as an
    independent concept model.  It was added after observing the pre-registered result and is
    reported only as a qualification of Gate D, not as a substitution for the frozen protocol.
    """
    target_device = torch.device(device)
    concept_config = protocol.get("selected_concept_config", {
        "hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
        "individual_steps": 800, "baseline_steps": 1000})
    individual_steps = int(concept_config.get("individual_steps", 800))
    matched_steps = 3 if smoke else individual_steps * len(CONCEPTS)
    mono_cfg = concept_config.get("monolithic", {})
    modular_cfg = concept_config.get("modular", {})
    all_concepts = tuple(range(len(CONCEPTS)))
    spec = M21TrainingSpec(steps=matched_steps, eval_every=max(1, min(1000, matched_steps)),
                           batch_size=256)
    runs: list[dict[str, Any]] = []
    for dataset_seed, suite_seed in dataset_pairs:
        splits = state_splits(dataset_seed)
        suites = generate_sequence_suites(dataset_seed, split=splits)
        cache = _StateCache(target_device)
        for seed in seeds:
            for arm in ("monolithic", "modular"):
                if arm == "monolithic":
                    model = build_concept_monolithic(
                        int(seed) * 1000 + 800, hidden_dim=int(mono_cfg.get("hidden_dim", 114)),
                        num_hidden_layers=int(mono_cfg.get("num_hidden_layers", 2)),
                        activation=mono_cfg.get("activation", "relu"), device=target_device)
                    trained = train_monolithic_concepts(
                        model, cache, splits, train_concepts=all_concepts, spec=spec,
                        seed=int(seed), tracker=tracker)
                    individual = evaluate_individual_monolithic(model, cache, splits)
                    sequences = {
                        name: evaluate_sequences_monolithic(model, suite, device=target_device)
                        for name, suite in suites.items()}
                    active_params = int(model.param_count())
                else:
                    model = build_concept_modular(
                        int(seed) * 1000 + 900, trunk_hidden=int(modular_cfg.get("trunk_hidden", 44)),
                        trunk_layers=int(modular_cfg.get("trunk_layers", 2)),
                        head_hidden=int(modular_cfg.get("head_hidden", 34)),
                        activation=modular_cfg.get("activation", "relu"), device=target_device)
                    trained = train_modular_concepts(
                        model, cache, splits, train_concepts=all_concepts, spec=spec,
                        seed=int(seed), tracker=tracker)
                    individual = evaluate_individual_modular(model, cache, splits)
                    sequences = {
                        name: evaluate_sequences_modular(model, suite, device=target_device)
                        for name, suite in suites.items()}
                    active_params = int(model.active_parameter_count_per_call())
                runs.append({
                    "dataset_seed": int(dataset_seed), "suite_seed": int(suite_seed),
                    "model_seed": int(seed), "arm": arm, "matched_steps": matched_steps,
                    "param_count": int(model.param_count()),
                    "active_param_count_per_step": active_params,
                    "training": trained,
                    "individual": individual, "sequences": sequences,
                })
    aggregate: dict[str, Any] = {}
    for arm in ("monolithic", "modular"):
        arm_runs = [run for run in runs if run["arm"] == arm]
        aggregate[arm] = {
            "individual_mean_accuracy": {
                "mean": mean_std([run["individual"]["mean_accuracy"] for run in arm_runs])[0],
                "std": mean_std([run["individual"]["mean_accuracy"] for run in arm_runs])[1]},
            "sequences": {
                suite_name: {
                    key: {"mean": mean_std(
                        [run["sequences"][suite_name][key] for run in arm_runs])[0],
                        "std": mean_std(
                            [run["sequences"][suite_name][key] for run in arm_runs])[1]}
                    for key in ("sequence_final_state_accuracy", "step_full_state_accuracy",
                                "step_target_variable_accuracy", "invalid_state_frequency",
                                "latency_ms_per_sequence")
                } for suite_name in arm_runs[0]["sequences"]
            },
            "training": {
                "matched_steps": matched_steps,
                "steps_per_run": matched_steps,
                "examples_per_run": matched_steps * 256,
                "param_count": int(arm_runs[0]["param_count"]),
                "active_param_count_per_step": int(arm_runs[0]["active_param_count_per_step"]),
                "estimated_training_flops_per_run": mean_std(
                    [run["training"]["estimated_training_flops"] for run in arm_runs])[0],
                "mean_train_seconds": mean_std(
                    [run["training"]["train_seconds"] for run in arm_runs])[0],
            },
            "runs": len(arm_runs),
        }
    return {
        "stage": "G_post_hoc_matched_examples_diagnostic",
        "post_hoc": True,
        "note": "Added after observing the pre-registered confirmation result. Joint dense "
                "baselines are trained with individual_steps * num_concepts steps so each "
                "concept receives the same expected number of training examples as an "
                "independent mesh concept model. Used only to qualify the interpretation of "
                "Gate D; the frozen protocol's pre-registered result is unchanged.",
        "individual_steps_per_mesh_concept": individual_steps,
        "matched_steps_per_baseline": matched_steps,
        "dataset_pairs": [list(pair) for pair in dataset_pairs],
        "model_seeds": [int(seed) for seed in seeds],
        "aggregate": aggregate,
        "runs": runs,
    }
