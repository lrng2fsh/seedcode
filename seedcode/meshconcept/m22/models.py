"""Models, matched-budget builders, training loops and evaluation for M2.2."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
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
from seedcode.meshconcept.m22.world import (
    CATALOG, ConceptSequenceSuite, ConceptSpec, N_VARIABLES, STATE_DIM, VARIABLES,
    VOCAB_SIZE, apply_concept, encode_states, observable_input_dim,
)
from seedcode.meshconcept.model import MicroModel, build_micro_model, preserve_rng_state
from seedcode.meshconcept.persistence import state_dict_sha256

MASTERY_THRESHOLD = 0.99


@dataclass(frozen=True)
class M22TrainSpec:
    steps: int = 300
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    eval_every: int = 50
    mastery_threshold: float = MASTERY_THRESHOLD
    stop_on_mastery: bool = False
    min_steps_before_mastery: int = 20
    distill_weight: float = 0.5
    distill_temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.optimizer not in ("adamw", "adam", "sgd"):
            raise ValueError("unsupported optimizer")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("unsupported scheduler")
        for name in ("steps", "batch_size", "eval_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.distill_weight <= 1.0:
            raise ValueError("distill_weight must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M22TrainSpec":
        return cls(**dict(data))


def _make_optimizer(params, spec: M22TrainSpec) -> torch.optim.Optimizer:
    if spec.optimizer == "adam":
        return torch.optim.Adam(params, lr=spec.learning_rate,
                                weight_decay=spec.weight_decay)
    if spec.optimizer == "sgd":
        return torch.optim.SGD(params, lr=spec.learning_rate,
                               weight_decay=spec.weight_decay)
    return torch.optim.AdamW(params, lr=spec.learning_rate,
                             weight_decay=spec.weight_decay)


def _lr(spec: M22TrainSpec, step: int, total: int) -> float:
    if spec.scheduler == "constant":
        return spec.learning_rate
    progress = min(max(step / max(total, 1), 0.0), 1.0)
    return spec.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Model builders / architecture accounting
# ---------------------------------------------------------------------------

def mesh_param_count(input_dim: int, output_dim: int, hidden_dim: int,
                     num_hidden_layers: int) -> int:
    total, current = 0, int(input_dim)
    for _ in range(int(num_hidden_layers)):
        total += current * int(hidden_dim) + int(hidden_dim)
        current = int(hidden_dim)
    total += current * int(output_dim) + int(output_dim)
    return total


def build_mesh_model(*, input_dim: int, seed: int, hidden_dim: int = 24,
                     num_hidden_layers: int = 2, activation: str = "relu",
                     device: str | torch.device = "cpu") -> MicroModel:
    config = MicroArchitectureConfig(input_dim=int(input_dim), output_dim=VOCAB_SIZE,
                                     hidden_dim=int(hidden_dim),
                                     num_hidden_layers=int(num_hidden_layers),
                                     activation=activation)
    return build_micro_model(config, seed=int(seed), device=device)


class M22MonolithicNet(nn.Module):
    """Concept-conditioned full-state predictor (Arm A / B)."""

    def __init__(self, *, input_dim: int, n_concepts: int, hidden_dim: int = 90,
                 num_hidden_layers: int = 2, activation: str = "relu"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_concepts = int(n_concepts)
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.activation = activation
        layers: list[nn.Module] = []
        in_features = self.input_dim + self.n_concepts
        for _ in range(self.num_hidden_layers):
            layers.append(nn.Linear(in_features, self.hidden_dim))
            layers.append(_activation(activation))
            in_features = self.hidden_dim
        layers.append(nn.Linear(in_features, STATE_DIM))
        self.layers = nn.Sequential(*layers)

    def forward(self, state_onehot: torch.Tensor, concept_ids: torch.Tensor) -> torch.Tensor:
        concept_onehot = F.one_hot(concept_ids, num_classes=self.n_concepts).to(
            dtype=state_onehot.dtype, device=state_onehot.device)
        return self.layers(torch.cat([state_onehot, concept_onehot], dim=1))

    def loss(self, output: torch.Tensor, target_next: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), device=output.device)
        for var_index in range(N_VARIABLES):
            offset = var_index * VOCAB_SIZE
            total = total + F.cross_entropy(
                output[:, offset:offset + VOCAB_SIZE], target_next[:, var_index])
        return total / N_VARIABLES

    def predict_next(self, output: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            torch.argmax(output[:, v * VOCAB_SIZE:(v + 1) * VOCAB_SIZE], dim=1)
            for v in range(N_VARIABLES)], dim=1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameter_count_per_call(self) -> int:
        return self.param_count()

    def architecture_dict(self) -> dict[str, Any]:
        return {"kind": "m22_monolithic", "input_dim": self.input_dim,
                "n_concepts": self.n_concepts, "hidden_dim": self.hidden_dim,
                "num_hidden_layers": self.num_hidden_layers,
                "activation": self.activation}


class M22ModularNet(nn.Module):
    """Shared trunk with concept-specific heads (Arm C; also shared-encoder transfer).

    Heads are stored as stacked parameter tensors for vectorized per-sample selection;
    the parameter count and active-per-call count are identical to an equivalent list of
    independent two-layer heads.
    """

    def __init__(self, *, input_dim: int, n_concepts: int, trunk_hidden: int = 48,
                 trunk_layers: int = 2, head_hidden: int = 21, activation: str = "relu"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_concepts = int(n_concepts)
        self.trunk_hidden = int(trunk_hidden)
        self.trunk_layers = int(trunk_layers)
        self.head_hidden = int(head_hidden)
        self.activation = activation
        layers: list[nn.Module] = []
        in_features = self.input_dim
        for _ in range(self.trunk_layers):
            layers.append(nn.Linear(in_features, self.trunk_hidden))
            layers.append(_activation(activation))
            in_features = self.trunk_hidden
        self.trunk = nn.Sequential(*layers)
        self.head_w1 = nn.Parameter(torch.empty(self.n_concepts, self.head_hidden,
                                                self.trunk_hidden))
        self.head_b1 = nn.Parameter(torch.empty(self.n_concepts, self.head_hidden))
        self.head_w2 = nn.Parameter(torch.empty(self.n_concepts, VOCAB_SIZE,
                                                self.head_hidden))
        self.head_b2 = nn.Parameter(torch.empty(self.n_concepts, VOCAB_SIZE))
        with preserve_rng_state():
            torch.manual_seed(0)
            for index in range(self.n_concepts):
                bound1 = 1.0 / math.sqrt(self.trunk_hidden)
                self.head_w1.data[index].uniform_(-bound1, bound1)
                self.head_b1.data[index].uniform_(-bound1, bound1)
                bound2 = 1.0 / math.sqrt(self.head_hidden)
                self.head_w2.data[index].uniform_(-bound2, bound2)
                self.head_b2.data[index].uniform_(-bound2, bound2)

    def _act(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(tensor)
        if self.activation == "gelu":
            return F.gelu(tensor)
        if self.activation == "silu":
            return F.silu(tensor)
        raise ValueError(self.activation)

    def forward_concept_logits(self, hidden: torch.Tensor, concept_index: int
                               ) -> torch.Tensor:
        index = int(concept_index)
        z = hidden @ self.head_w1[index].t() + self.head_b1[index]
        z = self._act(z)
        return z @ self.head_w2[index].t() + self.head_b2[index]

    def forward_batch_concept(self, state_onehot: torch.Tensor, concept_ids: torch.Tensor
                              ) -> torch.Tensor:
        hidden = self.trunk(state_onehot)
        w1 = self.head_w1[concept_ids]
        z = torch.bmm(w1, hidden.unsqueeze(-1)).squeeze(-1) + self.head_b1[concept_ids]
        z = self._act(z)
        w2 = self.head_w2[concept_ids]
        return torch.bmm(w2, z.unsqueeze(-1)).squeeze(-1) + self.head_b2[concept_ids]

    def head_parameter_count(self) -> int:
        return sum(p.numel() for p in (self.head_w1, self.head_b1, self.head_w2,
                                       self.head_b2)) // max(self.n_concepts, 1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_parameter_count_per_call(self, concept_index: int | None = None) -> int:
        trunk = sum(p.numel() for p in self.trunk.parameters())
        return int(trunk + self.head_parameter_count())

    def architecture_dict(self) -> dict[str, Any]:
        return {"kind": "m22_modular", "input_dim": self.input_dim,
                "n_concepts": self.n_concepts, "trunk_hidden": self.trunk_hidden,
                "trunk_layers": self.trunk_layers, "head_hidden": self.head_hidden,
                "activation": self.activation}


def build_monolithic_model(input_dim: int, n_concepts: int, seed: int, *,
                           hidden_dim: int = 90, num_hidden_layers: int = 2,
                           activation: str = "relu",
                           device: str | torch.device = "cpu") -> M22MonolithicNet:
    with preserve_rng_state():
        torch.manual_seed(int(seed))
        model = M22MonolithicNet(input_dim=input_dim, n_concepts=n_concepts,
                                 hidden_dim=hidden_dim,
                                 num_hidden_layers=num_hidden_layers,
                                 activation=activation)
    return model.to(device=device)


def build_modular_model(input_dim: int, n_concepts: int, seed: int, *,
                        trunk_hidden: int = 48, trunk_layers: int = 2,
                        head_hidden: int = 21, activation: str = "relu",
                        device: str | torch.device = "cpu") -> M22ModularNet:
    with preserve_rng_state():
        torch.manual_seed(int(seed))
        model = M22ModularNet(input_dim=input_dim, n_concepts=n_concepts,
                              trunk_hidden=trunk_hidden, trunk_layers=trunk_layers,
                              head_hidden=head_hidden, activation=activation)
    return model.to(device=device)


def monolithic_param_count(input_dim: int, n_concepts: int, hidden_dim: int,
                           num_hidden_layers: int = 2, output_dim: int = STATE_DIM
                           ) -> int:
    total, current = 0, int(input_dim) + int(n_concepts)
    for _ in range(int(num_hidden_layers)):
        total += current * int(hidden_dim) + int(hidden_dim)
        current = int(hidden_dim)
    return total + current * int(output_dim) + int(output_dim)


def modular_param_count(input_dim: int, n_concepts: int, trunk_hidden: int,
                        trunk_layers: int = 2, head_hidden: int = 21) -> int:
    total, current = 0, int(input_dim)
    for _ in range(int(trunk_layers)):
        total += current * int(trunk_hidden) + int(trunk_hidden)
        current = int(trunk_hidden)
    per_head = trunk_hidden * head_hidden + head_hidden + head_hidden * VOCAB_SIZE + VOCAB_SIZE
    return total + int(n_concepts) * per_head


def find_monolithic_architecture(input_dim: int, n_concepts: int, target_params: int,
                                 *, num_hidden_layers: int = 2, activation: str = "relu"
                                 ) -> dict[str, Any]:
    best = None
    for hidden in range(4, 512):
        actual = monolithic_param_count(input_dim, n_concepts, hidden, num_hidden_layers)
        deviation = abs(actual - target_params) / max(target_params, 1)
        if best is None or (deviation, actual) < (best[0], best[1]):
            best = (deviation, actual, hidden)
        if actual > target_params * 1.5:
            break
    assert best is not None
    deviation, actual, hidden = best
    return {"hidden_dim": int(hidden), "num_hidden_layers": int(num_hidden_layers),
            "activation": activation, "param_count": int(actual),
            "target_params": int(target_params),
            "relative_deviation": float((actual - target_params) / max(target_params, 1))}


def find_modular_architecture(input_dim: int, n_concepts: int, target_params: int,
                              *, trunk_layers: int = 2, activation: str = "relu"
                              ) -> dict[str, Any]:
    best = None
    for trunk_hidden in range(4, 160, 2):
        trunk_total, current = 0, int(input_dim)
        for _ in range(int(trunk_layers)):
            trunk_total += current * trunk_hidden + trunk_hidden
            current = trunk_hidden
        remaining = target_params - trunk_total
        if remaining <= 0:
            continue
        # Solve per-head budget: n * (H*(trunk_hidden + VOCAB_SIZE) + VOCAB_SIZE) ~= remaining
        head_hidden = max(1, int(round(
            (remaining / max(n_concepts, 1) - VOCAB_SIZE) / (trunk_hidden + VOCAB_SIZE))))
        for candidate_head in {max(1, head_hidden - 1), head_hidden, head_hidden + 1}:
            actual = modular_param_count(input_dim, n_concepts, trunk_hidden,
                                         trunk_layers, candidate_head)
            deviation = abs(actual - target_params) / max(target_params, 1)
            if best is None or (deviation, actual) < (best[0], best[1]):
                best = (deviation, actual, trunk_hidden, candidate_head)
    assert best is not None
    deviation, actual, trunk_hidden, head_hidden = best
    return {"trunk_hidden": int(trunk_hidden), "trunk_layers": int(trunk_layers),
            "head_hidden": int(head_hidden), "activation": activation,
            "param_count": int(actual), "target_params": int(target_params),
            "relative_deviation": float((actual - target_params) / max(target_params, 1))}


# ---------------------------------------------------------------------------
# Labels (clean and stochastic), state/sequence evaluation helpers
# ---------------------------------------------------------------------------

def make_label_tables(concepts: Sequence[ConceptSpec], states_by_split: Mapping[str, np.ndarray],
                      *, noise_prob: float = 0.0, seed: int = 0
                      ) -> dict[int, dict[str, Any]]:
    """Clean rule labels and optional stochastic-sample labels for every concept/split."""
    tables: dict[int, dict[str, Any]] = {}
    for spec in concepts:
        entry: dict[str, Any] = {"clean": {}, "labels": {}}
        for split_name, states in states_by_split.items():
            clean = apply_concept(spec, states)
            entry["clean"][split_name] = clean
            if noise_prob > 0.0:
                rng = np.random.default_rng([int(seed), 2220, spec.index,
                                             _split_salt(split_name)])
                noisy = apply_concept(spec, states, noise_prob=float(noise_prob), rng=rng)
                entry["labels"][split_name] = noisy
            else:
                entry["labels"][split_name] = clean
        tables[spec.index] = entry
    return tables


def _split_salt(name: str) -> int:
    return {"train": 1, "validation": 2, "test": 3, "ood_test": 4, "unseen_initial_pool": 5
            }.get(name, 99)


def labels_for_sequence(concepts: Sequence[ConceptSpec], states: np.ndarray,
                        concept_indices: np.ndarray) -> np.ndarray:
    """Exact target-variable class labels for states under each concept index."""
    mapping = {spec.index: spec for spec in concepts}
    result = np.zeros((len(states), len(concept_indices)), dtype=np.int64)
    for column, concept_index in enumerate(concept_indices):
        result[:, column] = apply_concept(mapping[int(concept_index)], states)
    return result


def next_state_for(concept: ConceptSpec, states: np.ndarray, labels: np.ndarray) -> np.ndarray:
    nxt = np.asarray(states, dtype=np.int64).copy()
    nxt[:, concept.target_var] = labels
    return nxt


# ---------------------------------------------------------------------------
# Mesh concept-model training (with optional transfer / distillation / early stop)
# ---------------------------------------------------------------------------

def train_mesh_concept(
    concept: ConceptSpec, splits: Mapping[str, np.ndarray], label_tables: Mapping[int, Any],
    *, input_dim: int, observable_mask: Sequence[bool] | None, model_config: Mapping[str, Any],
    spec: M22TrainSpec, seed: int, device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None, init_state: Mapping[str, torch.Tensor] | None = None,
    teacher_model: nn.Module | None = None, save_directory: str | Path | None = None,
    overwrite_checkpoint: bool = True,
) -> tuple[MicroModel, dict[str, Any]]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    set_seed(int(seed))
    model = build_mesh_model(
        input_dim=input_dim, seed=int(seed),
        hidden_dim=int(model_config["hidden_dim"]),
        num_hidden_layers=int(model_config["num_hidden_layers"]),
        activation=model_config.get("activation", "relu"), device=target_device)
    init_used = None
    if init_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in init_state.items()}, strict=True)
        init_used = "external_state_dict"
    if tracker is not None:
        tracker.check_model(model.param_count())
    if teacher_model is not None:
        teacher_model.eval()
        teacher_model.to(target_device)
    optimizer = _make_optimizer(model.parameters(), spec)
    x_train = encode_states(splits["train"], observable_mask=observable_mask, device=target_device)
    y_train_clean = torch.from_numpy(label_tables[concept.index]["clean"]["train"]).to(target_device)
    y_train_labels = torch.from_numpy(label_tables[concept.index]["labels"]["train"]).to(target_device)
    x_val = encode_states(splits["validation"], observable_mask=observable_mask,
                          device=target_device)
    y_val_clean = torch.from_numpy(label_tables[concept.index]["clean"]["validation"]).to(target_device)
    y_val_labels = torch.from_numpy(label_tables[concept.index]["labels"]["validation"]).to(target_device)
    rng = np.random.default_rng([int(seed), 2230, int(concept.index)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    steps_to_mastery: int | None = None
    examples_to_mastery: int | None = None
    flops_to_mastery: float | None = None
    mastered = False
    last_train = float("inf")
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    start = time.perf_counter()
    param_count = model.param_count()
    completed_steps = 0
    for step in range(spec.steps):
        lr = _lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = rng.integers(0, len(x_train), size=spec.batch_size)
        index_t = torch.from_numpy(indices).to(target_device)
        xb = x_train[index_t]
        yb = y_train_labels[index_t]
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
                val_loss = float(F.cross_entropy(val_logits, y_val_labels).item())
                val_acc_clean = float((torch.argmax(val_logits, dim=1) == y_val_clean)
                                      .float().mean().item())
                val_acc_labels = float((torch.argmax(val_logits, dim=1) == y_val_labels)
                                       .float().mean().item())
            model.train()
            history.append({
                "step": completed_steps, "train_loss": last_train, "val_loss": val_loss,
                "val_accuracy_clean": val_acc_clean, "val_accuracy_labels": val_acc_labels,
                "lr": lr, "examples_seen": completed_steps * spec.batch_size})
            if (val_acc_clean > best_val_acc + 1e-12
                    or (abs(val_acc_clean - best_val_acc) <= 1e-12
                        and val_loss < best_val - 1e-12)):
                best_val_acc = val_acc_clean
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if (steps_to_mastery is None and completed_steps >= spec.min_steps_before_mastery
                    and val_acc_clean >= spec.mastery_threshold):
                steps_to_mastery = completed_steps
                mastered = True
                examples_to_mastery = steps_to_mastery * spec.batch_size
                flops_to_mastery = float(6 * param_count * examples_to_mastery
                                         + (2 * sum(p.numel() for p in teacher_model.parameters())
                                            * examples_to_mastery if teacher_model is not None else 0))
                if spec.stop_on_mastery:
                    break
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()}, strict=True)
    model.eval()
    with torch.inference_mode():
        val_logits = model(x_val)
        final_val_clean = float((torch.argmax(val_logits, dim=1) == y_val_clean).float().mean().item())
        final_val_labels = float((torch.argmax(val_logits, dim=1) == y_val_labels).float().mean().item())
        test_x = encode_states(splits["test"], observable_mask=observable_mask,
                               device=target_device)
        test_logits = model(test_x)
        test_clean_labels = torch.from_numpy(label_tables[concept.index]["clean"]["test"]).to(target_device)
        test_label_labels = torch.from_numpy(label_tables[concept.index]["labels"]["test"]).to(target_device)
        test_clean = float((torch.argmax(test_logits, dim=1) == test_clean_labels).float().mean().item())
        test_labels = float((torch.argmax(test_logits, dim=1) == test_label_labels).float().mean().item())
        ood_x = encode_states(splits["ood_test"], observable_mask=observable_mask,
                              device=target_device)
        ood_logits = model(ood_x)
        ood_clean_labels = torch.from_numpy(label_tables[concept.index]["clean"]["ood_test"]).to(target_device)
        ood_clean = float((torch.argmax(ood_logits, dim=1) == ood_clean_labels).float().mean().item())
    # If mastery occurred only at the final evaluation, record it if not already.
    if steps_to_mastery is None and final_val_clean >= spec.mastery_threshold and completed_steps >= spec.min_steps_before_mastery:
        steps_to_mastery = completed_steps
        mastered = True
        examples_to_mastery = steps_to_mastery * spec.batch_size
        flops_to_mastery = float(6 * param_count * examples_to_mastery)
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
        "rule": concept.rule, "threshold": int(concept.threshold),
        "family_key": concept.family_key,
        "model_config": model.architecture_dict(), "input_dim": int(input_dim),
        "param_count": int(param_count), "steps": int(completed_steps),
        "planned_steps": int(spec.steps), "batch_size": int(spec.batch_size),
        "examples_seen": int(examples_seen), "train_seconds": float(elapsed),
        "estimated_training_flops": estimated_flops,
        "teacher_flops_included": float(teacher_flops),
        "steps_to_mastery": steps_to_mastery, "examples_to_mastery": examples_to_mastery,
        "flops_to_mastery": flops_to_mastery, "mastered": bool(mastered),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "final_val_accuracy_clean": final_val_clean,
        "final_val_accuracy_labels": final_val_labels,
        "final_test_accuracy_clean": test_clean, "final_test_accuracy_labels": test_labels,
        "final_ood_accuracy_clean": ood_clean,
        "init_source": init_used, "distillation_used": teacher_model is not None,
        "state_sha256": state_dict_sha256(model.state_dict()),
        "history": history, "seed": int(seed),
    }
    if save_directory is not None:
        manifest = save_m21_checkpoint(
            save_directory, model.state_dict(),
            {"model_id": f"m22.concept.{concept.name}", "concept": concept.name,
             "concept_index": int(concept.index), "model_config": model.architecture_dict(),
             "input_dim": int(input_dim), "seed": int(seed),
             "state_sha256": result["state_sha256"]},
            overwrite=bool(overwrite_checkpoint))
        result["checkpoint"] = {"directory": str(save_directory),
                                "manifest_sha256": manifest["manifest_sha256"],
                                "tensor_sha256": manifest["tensor_sha256"]}
    return model, result


# ---------------------------------------------------------------------------
# Monolithic and modular training
# ---------------------------------------------------------------------------

def _batch_next_state(concept: ConceptSpec, states: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return next_state_for(concept, states, labels)


@torch.inference_mode()
def evaluate_monolithic(model: M22MonolithicNet, concepts: Sequence[ConceptSpec],
                        states: np.ndarray, label_tables: Mapping[int, Any], split: str,
                        *, observable_mask: Sequence[bool] | None, device: torch.device
                        ) -> dict[str, Any]:
    model.eval()
    x_state = encode_states(states, observable_mask=observable_mask, device=device)
    target_correct = 0
    label_correct = 0
    full_correct = 0
    total = 0
    per_concept: dict[str, Any] = {}
    for spec in concepts:
        concept_ids = torch.full((len(states),), spec.index, dtype=torch.long, device=device)
        logits = model(x_state, concept_ids)
        prediction = model.predict_next(logits).cpu().numpy()
        clean_next = _batch_next_state(spec, states, label_tables[spec.index]["clean"][split])
        label_next = _batch_next_state(spec, states, label_tables[spec.index]["labels"][split])
        target_var = spec.target_var
        target_acc = float(np.mean(prediction[:, target_var] == clean_next[:, target_var]))
        label_acc = float(np.mean(prediction[:, target_var] == label_next[:, target_var]))
        full_acc = float(np.mean(np.all(prediction == clean_next, axis=1)))
        per_concept[spec.name] = {
            "target_accuracy_clean": target_acc, "target_accuracy_labels": label_acc,
            "full_state_accuracy": full_acc}
        target_correct += int((prediction[:, target_var] == clean_next[:, target_var]).sum())
        label_correct += int((prediction[:, target_var] == label_next[:, target_var]).sum())
        full_correct += int(np.all(prediction == clean_next, axis=1).sum())
        total += len(states)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": target_correct / max(total, 1),
            "mean_target_accuracy_labels": label_correct / max(total, 1),
            "mean_full_state_accuracy": full_correct / max(total, 1), "count": total}


def train_monolithic_concepts(
    model: M22MonolithicNet, concepts: Sequence[ConceptSpec], splits: Mapping[str, np.ndarray],
    label_tables: Mapping[int, Any], *, observable_mask: Sequence[bool] | None,
    spec: M22TrainSpec, seed: int, device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None, replay_concepts: Sequence[ConceptSpec] | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    target_device = get_device(device) if isinstance(device, str) else torch.device(device)
    set_seed(int(seed))
    if initial_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in initial_state.items()},
                              strict=True)
    model.to(target_device)
    if tracker is not None:
        tracker.check_model(model.param_count())
    optimizer = _make_optimizer(model.parameters(), spec)
    states_train = splits["train"]
    x_train_full = encode_states(states_train, observable_mask=observable_mask,
                                 device=target_device)
    n_train = len(states_train)
    train_concepts = list(concepts)
    replay_list = list(replay_concepts or [])
    rng = np.random.default_rng([int(seed), 2240, len(train_concepts), len(replay_list)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    steps_to_mastery: int | None = None
    mastered = False
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    start = time.perf_counter()
    completed_steps = 0
    for step in range(spec.steps):
        lr = _lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        picked = rng.choice(np.asarray([c.index for c in train_concepts]),
                            size=spec.batch_size)
        state_indices = rng.integers(0, n_train, size=spec.batch_size)
        if replay_list:
            replay_ids = rng.choice(np.asarray([c.index for c in replay_list]),
                                    size=spec.batch_size)
            replay_state_indices = rng.integers(0, n_train, size=spec.batch_size)
            picked = np.concatenate([picked, replay_ids])
            state_indices = np.concatenate([state_indices, replay_state_indices])
        spec_map = {c.index: c for c in list(train_concepts) + replay_list}
        states_batch = states_train[state_indices]
        labels_batch = np.zeros(len(states_batch), dtype=np.int64)
        for concept_index in np.unique(picked):
            rows = np.where(picked == int(concept_index))[0]
            labels_batch[rows] = np.asarray(
                label_tables[int(concept_index)]["labels"]["train"], dtype=np.int64)[
                state_indices[rows]]
        target_next = np.zeros((len(states_batch), N_VARIABLES), dtype=np.int64)
        # For every row, update only the selected concept's target variable.
        for concept_index in np.unique(picked):
            rows = np.where(picked == int(concept_index))[0]
            target_var = spec_map[int(concept_index)].target_var
            target_next[rows] = states_batch[rows]
            target_next[rows, target_var] = labels_batch[rows]
            # Other variables are unchanged in states_batch; all rows need initial state copy.
        concept_t = torch.from_numpy(picked).to(target_device, dtype=torch.long)
        state_x = x_train_full[torch.from_numpy(state_indices).to(target_device)]
        target_t = torch.from_numpy(target_next).to(target_device, dtype=torch.long)
        output = model(state_x, concept_t)
        loss = model.loss(output, target_t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if tracker is not None:
            tracker.check()
        last_train = float(loss.item())
        completed_steps = step + 1
        if completed_steps % spec.eval_every == 0 or completed_steps == spec.steps:
            val_eval = evaluate_monolithic(
                model, train_concepts, splits["validation"], label_tables, "validation",
                observable_mask=observable_mask, device=target_device)
            model.train()
            val_acc = val_eval["mean_target_accuracy_clean"]
            # Validation loss on a fixed subset (used for checkpoint selection).
            val_loss = _monolithic_val_loss(
                model, train_concepts, splits["validation"], label_tables, observable_mask,
                target_device)
            history.append({"step": completed_steps, "train_loss": last_train,
                            "val_loss": val_loss, "val_accuracy_clean": val_acc,
                            "lr": lr, "examples_seen": completed_steps * spec.batch_size
                            * (2 if replay_list else 1)})
            if val_loss < best_val - 1e-12:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if (steps_to_mastery is None and completed_steps >= spec.min_steps_before_mastery
                    and val_acc >= spec.mastery_threshold):
                steps_to_mastery = completed_steps
                mastered = True
                if spec.stop_on_mastery:
                    break
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()}, strict=True)
    examples_per_step = spec.batch_size * (2 if replay_list else 1)
    examples = completed_steps * examples_per_step
    param_count = model.param_count()
    flops = float(6 * param_count * examples)
    if tracker is not None:
        tracker.record_training(steps=completed_steps, examples=examples, flops=flops)
    mastery_examples = (steps_to_mastery * examples_per_step
                        if steps_to_mastery is not None else None)
    return {
        "model": "m22_monolithic", "train_concepts": [c.name for c in train_concepts],
        "replay_concepts": [c.name for c in replay_list], "steps": int(completed_steps),
        "planned_steps": int(spec.steps), "batch_size": int(spec.batch_size),
        "new_examples_seen": int(completed_steps * spec.batch_size),
        "examples_seen": int(examples), "train_seconds": float(elapsed),
        "estimated_training_flops": flops, "param_count": int(param_count),
        "active_param_count_per_call": int(model.active_parameter_count_per_call()),
        "steps_to_mastery": steps_to_mastery, "mastered": bool(mastered),
        "examples_to_mastery": mastery_examples,
        "flops_to_mastery": (float(6 * param_count * mastery_examples)
                             if mastery_examples is not None else None),
        "best_val_loss": float(best_val), "final_train_loss": float(last_train),
        "state_sha256": state_dict_sha256(model.state_dict()),
        "history": history, "seed": int(seed), "architecture": model.architecture_dict(),
    }


@torch.inference_mode()
def _monolithic_val_loss(model, concepts, states, label_tables, observable_mask, device,
                         batch_size: int = 1024) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for spec in concepts:
        x_state = encode_states(states, observable_mask=observable_mask, device=device)
        for start in range(0, len(states), batch_size):
            end = min(start + batch_size, len(states))
            ids = torch.full((end - start,), spec.index, dtype=torch.long, device=device)
            logits = model(x_state[start:end], ids)
            labels = np.asarray(label_tables[spec.index]["labels"]["validation"], dtype=np.int64)[
                start:end]
            target = next_state_for(spec, states[start:end], labels)
            target_t = torch.from_numpy(target).to(device, dtype=torch.long)
            total_loss += float(model.loss(logits, target_t).item()) * (end - start)
            count += end - start
    return total_loss / max(count, 1)


@torch.inference_mode()
def evaluate_modular(model: M22ModularNet, concepts: Sequence[ConceptSpec], states: np.ndarray,
                     label_tables: Mapping[int, Any], split: str, *,
                     observable_mask: Sequence[bool] | None, device: torch.device
                     ) -> dict[str, Any]:
    model.eval()
    x = encode_states(states, observable_mask=observable_mask, device=device)
    hidden = model.trunk(x)
    per_concept: dict[str, Any] = {}
    correct = 0
    label_correct = 0
    total = 0
    for spec in concepts:
        logits = model.forward_concept_logits(hidden, spec.index)
        prediction = torch.argmax(logits, dim=1).cpu().numpy()
        clean = np.asarray(label_tables[spec.index]["clean"][split], dtype=np.int64)
        labels = np.asarray(label_tables[spec.index]["labels"][split], dtype=np.int64)
        per_concept[spec.name] = {
            "target_accuracy_clean": float(np.mean(prediction == clean)),
            "target_accuracy_labels": float(np.mean(prediction == labels))}
        correct += int(np.sum(prediction == clean))
        label_correct += int(np.sum(prediction == labels))
        total += len(states)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": correct / max(total, 1),
            "mean_target_accuracy_labels": label_correct / max(total, 1), "count": total}


def train_modular_concepts(
    model: M22ModularNet, concepts: Sequence[ConceptSpec], splits: Mapping[str, np.ndarray],
    label_tables: Mapping[int, Any], *, observable_mask: Sequence[bool] | None,
    spec: M22TrainSpec, seed: int, device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None, replay_concepts: Sequence[ConceptSpec] | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    freeze_trunk: bool = False, trainable_concept_indices: Sequence[int] | None = None,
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
    trainable = set(trainable_concept_indices if trainable_concept_indices is not None
                    else [c.index for c in train_concepts])
    if freeze_trunk:
        for p in model.trunk.parameters():
            p.requires_grad_(False)
    for p in (model.head_w1, model.head_b1, model.head_w2, model.head_b2):
        p.requires_grad_(True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("no trainable parameters")
    optimistic = _make_optimizer(trainable_params, spec)
    trainable_mask_np = np.zeros(model.n_concepts, dtype=bool)
    trainable_mask_np[list(trainable)] = True
    trainable_mask = torch.from_numpy(trainable_mask_np).to(target_device)
    untrainable_indices = [i for i in range(model.n_concepts) if i not in trainable]
    untrainable_tensor = (torch.tensor(untrainable_indices, dtype=torch.long,
                                       device=target_device)
                          if untrainable_indices else None)
    frozen_head_snapshots = ({
        name: getattr(model, name).detach().clone()
        for name in ("head_w1", "head_b1", "head_w2", "head_b2")}
        if untrainable_indices else {})
    optimizer = optimistic
    states_train = splits["train"]
    x_train_full = encode_states(states_train, observable_mask=observable_mask,
                                 device=target_device)
    n_train = len(states_train)
    spec_map = {c.index: c for c in train_concepts + replay_list}
    rng = np.random.default_rng([int(seed), 2250, len(train_concepts), len(replay_list),
                                 len(trainable)])
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    last_train = float("inf")
    steps_to_mastery: int | None = None
    mastered = False
    model.train()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    start = time.perf_counter()
    completed_steps = 0
    for step in range(spec.steps):
        lr = _lr(spec, step, spec.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        picked = rng.choice(np.asarray([c.index for c in train_concepts]),
                            size=spec.batch_size)
        state_indices = rng.integers(0, n_train, size=spec.batch_size)
        if replay_list:
            replay_ids = rng.choice(np.asarray([c.index for c in replay_list]),
                                    size=spec.batch_size)
            picked = np.concatenate([picked, replay_ids])
            state_indices = np.concatenate([
                state_indices, rng.integers(0, n_train, size=spec.batch_size)])
        x_batch = x_train_full[torch.from_numpy(state_indices).to(target_device)]
        concept_t = torch.from_numpy(picked).to(target_device, dtype=torch.long)
        labels_np = np.zeros(len(picked), dtype=np.int64)
        for concept_index in np.unique(picked):
            rows = np.where(picked == int(concept_index))[0]
            table = np.asarray(label_tables[int(concept_index)]["labels"]["train"],
                               dtype=np.int64)
            labels_np[rows] = table[state_indices[rows]]
        labels = torch.from_numpy(labels_np).to(target_device)
        logits = model.forward_batch_concept(x_batch, concept_t)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if untrainable_indices:
            untrainable = ~trainable_mask
            with torch.no_grad():
                for parameter in (model.head_w1, model.head_b1, model.head_w2,
                                  model.head_b2):
                    if parameter.grad is not None:
                        parameter.grad[untrainable] = 0.0
        optimizer.step()
        if untrainable_indices:
            # AdamW decoupled weight decay can still modify zero-gradient rows;
            # restore frozen-head rows exactly so old concepts are bitwise unchanged.
            with torch.no_grad():
                for name, snapshot in frozen_head_snapshots.items():
                    getattr(model, name)[untrainable_tensor] = snapshot[
                        untrainable_tensor]
        if tracker is not None:
            tracker.check()
        last_train = float(loss.item())
        completed_steps = step + 1
        if completed_steps % spec.eval_every == 0 or completed_steps == spec.steps:
            val_eval = evaluate_modular(model, train_concepts, splits["validation"],
                                        label_tables, "validation",
                                        observable_mask=observable_mask, device=target_device)
            model.train()
            val_loss = _modular_val_loss(
                model, train_concepts, splits["validation"], label_tables, observable_mask,
                target_device)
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
    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()}, strict=True)
    examples = completed_steps * spec.batch_size * (2 if replay_list else 1)
    active = model.active_parameter_count_per_call()
    flops = float(6 * active * examples)
    if tracker is not None:
        tracker.record_training(steps=completed_steps, examples=examples, flops=flops)
    mastery_examples = (steps_to_mastery * spec.batch_size
                        * (2 if replay_list else 1)
                        if steps_to_mastery is not None else None)
    return {
        "model": "m22_modular", "train_concepts": [c.name for c in train_concepts],
        "replay_concepts": [c.name for c in replay_list],
        "trainable_concept_indices": sorted(trainable), "freeze_trunk": bool(freeze_trunk),
        "steps": int(completed_steps), "planned_steps": int(spec.steps),
        "batch_size": int(spec.batch_size),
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
def _modular_val_loss(model, concepts, states, label_tables, observable_mask, device
                      ) -> float:
    model.eval()
    x = encode_states(states, observable_mask=observable_mask, device=device)
    hidden = model.trunk(x)
    total_loss = 0.0
    count = 0
    for spec in concepts:
        logits = model.forward_concept_logits(hidden, spec.index)
        labels = torch.from_numpy(np.asarray(label_tables[spec.index]["labels"]["validation"],
                                             dtype=np.int64)).to(device)
        total_loss += float(F.cross_entropy(logits, labels).item()) * len(states)
        count += len(states)
    return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# Sequence evaluation
# ---------------------------------------------------------------------------

def _sequence_metrics(predicted: np.ndarray, suite: ConceptSequenceSuite,
                      target_vars: Mapping[int, int] | None = None) -> dict[str, Any]:
    exact = np.all(predicted[:, 1:] == suite.trajectory[:, 1:], axis=2)  # [N, L]
    target_correct = np.zeros_like(exact, dtype=bool)
    rows = np.arange(suite.count)
    for step in range(suite.length):
        concept_idx = suite.concepts[:, step]
        target_array = np.array([
            int(target_vars[int(c)]) if target_vars is not None else _concept_target_var(c)
            for c in concept_idx])
        target_correct[:, step] = (
            predicted[rows, step + 1, target_array]
            == suite.trajectory[rows, step + 1, target_array])
    all_exact = exact.all(axis=1)
    steps_before = np.where(all_exact, suite.length, np.argmin(exact, axis=1))
    # Error at a concept boundary: previous state exact (initial state is always exact),
    # current step state wrong.
    previous_exact = np.concatenate(
        [np.ones((exact.shape[0], 1), dtype=bool), exact[:, :-1]], axis=1)
    boundary_error = (~exact) & previous_exact
    return {
        "count": int(suite.count), "length": int(suite.length),
        "sequence_final_state_accuracy": float(exact[:, -1].mean()),
        "zero_error_sequence_fraction": float(all_exact.mean()),
        "step_full_state_accuracy": float(exact.mean()),
        "step_target_variable_accuracy": float(target_correct.mean()),
        "mean_steps_before_first_error": float(steps_before.mean()),
        "error_rate_at_step_boundaries": float(boundary_error.mean()),
    }


# Fast lookup of target variables for catalog concept indices.
_TARGET_VAR_BY_INDEX = np.array([spec.target_var for spec in CATALOG], dtype=np.int64)


def _concept_target_var(index: int) -> int:
    return int(_TARGET_VAR_BY_INDEX[int(index)])


@torch.inference_mode()
def evaluate_sequences_mesh(models: Mapping[int, MicroModel], suite: ConceptSequenceSuite,
                            *, observable_mask: Sequence[bool] | None,
                            device: str | torch.device = "cpu",
                            target_vars: Mapping[int, int] | None = None) -> dict[str, Any]:
    target_device = torch.device(device)
    start = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    activation_counts: list[int] = []
    for step in range(suite.length):
        x = encode_states(states, observable_mask=observable_mask, device=target_device)
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            model = models[int(concept_index)]
            model.eval()
            logits = model(x[rows])
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else _concept_target_var(int(concept_index)))
            states[rows, target_var] = prediction
            activation_counts.extend([int(concept_index)] * len(rows))
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite, target_vars)
    params = {int(idx): model.param_count() for idx, model in models.items()}
    work = sum(params[c] for c in suite.concepts.reshape(-1).tolist())
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(suite.count, 1),
        "latency_ms_per_step": latency_ms / max(suite.count * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(np.mean(
            [params[c] for c in suite.concepts.reshape(-1).tolist()])),
        "activated_parameter_work_per_sequence": float(work / max(suite.count, 1)),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_sequences_monolithic(model: M22MonolithicNet, suite: ConceptSequenceSuite, *,
                                  observable_mask: Sequence[bool] | None,
                                  device: str | torch.device = "cpu",
                                  target_vars: Mapping[int, int] | None = None) -> dict[str, Any]:
    target_device = torch.device(device)
    start = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        x = encode_states(states, observable_mask=observable_mask, device=target_device)
        concept_ids = torch.from_numpy(suite.concepts[:, step]).to(target_device,
                                                                    dtype=torch.long)
        output = model(x, concept_ids)
        states = model.predict_next(output).cpu().numpy()
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite, target_vars)
    metrics.update({
        "latency_ms_total": latency_ms,
        "latency_ms_per_sequence": latency_ms / max(suite.count, 1),
        "latency_ms_per_step": latency_ms / max(suite.count * suite.length, 1),
        "mean_activated_models_per_step": 1.0,
        "mean_active_parameters_per_step": float(model.param_count()),
        "activated_parameter_work_per_sequence": float(model.param_count() * suite.length),
        "encoding_decoding_included_in_latency": True,
    })
    return metrics


@torch.inference_mode()
def evaluate_sequences_modular(model: M22ModularNet, suite: ConceptSequenceSuite, *,
                               observable_mask: Sequence[bool] | None,
                               device: str | torch.device = "cpu",
                               target_vars: Mapping[int, int] | None = None) -> dict[str, Any]:
    target_device = torch.device(device)
    start = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        x = encode_states(states, observable_mask=observable_mask, device=target_device)
        hidden = model.trunk(x)
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            logits = model.forward_concept_logits(hidden[rows], int(concept_index))
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else _concept_target_var(int(concept_index)))
            states[rows, target_var] = prediction
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics = _sequence_metrics(trajectory, suite, target_vars)
    all_indices = sorted({int(i) for row in suite.concepts for i in row})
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


def evaluate_sequences_symbolic(suite: ConceptSequenceSuite,
                                target_vars: Mapping[int, int] | None = None
                                ) -> dict[str, Any]:
    metrics = _sequence_metrics(suite.trajectory, suite, target_vars)
    metrics.update({"latency_ms_total": 0.0, "latency_ms_per_sequence": 0.0,
                    "latency_ms_per_step": 0.0, "mean_activated_models_per_step": 0.0,
                    "mean_active_parameters_per_step": 0.0,
                    "activated_parameter_work_per_sequence": 0.0,
                    "encoding_decoding_included_in_latency": False})
    return metrics


def evaluate_mesh_individual(models: Mapping[int, MicroModel], concepts: Sequence[ConceptSpec],
                             states: np.ndarray, label_tables: Mapping[int, Any], split: str,
                             *, observable_mask: Sequence[bool] | None,
                             device: str | torch.device = "cpu") -> dict[str, Any]:
    target_device = torch.device(device)
    x = encode_states(states, observable_mask=observable_mask, device=target_device)
    per_concept: dict[str, Any] = {}
    clean_correct = 0
    label_correct = 0
    total = 0
    with torch.inference_mode():
        for spec in concepts:
            model = models[int(spec.index)]
            model.eval()
            logits = model(x)
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            clean = np.asarray(label_tables[spec.index]["clean"][split], dtype=np.int64)
            labels = np.asarray(label_tables[spec.index]["labels"][split], dtype=np.int64)
            per_concept[spec.name] = {
                "target_accuracy_clean": float(np.mean(prediction == clean)),
                "target_accuracy_labels": float(np.mean(prediction == labels))}
            clean_correct += int(np.sum(prediction == clean))
            label_correct += int(np.sum(prediction == labels))
            total += len(states)
    return {"per_concept": per_concept, "mean_target_accuracy_clean": clean_correct / max(total, 1),
            "mean_target_accuracy_labels": label_correct / max(total, 1), "count": total}
