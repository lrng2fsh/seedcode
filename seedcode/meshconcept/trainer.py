"""Independent training loop for individual micro-models."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.config import MeshTrainingConfig
from seedcode.meshconcept.model import MicroModel
from seedcode.meshconcept.persistence import state_dict_sha256
# Reuse SeedCode's generic device selection and seed helpers (no transformer/evolution dependency).
from seedcode.core.runtime import get_device, set_seed


@dataclass
class TrainingResult:
    history: list[dict[str, Any]] = field(default_factory=list)
    best_val_loss: float = float("inf")
    final_train_loss: float = float("inf")
    final_val_loss: float = float("inf")
    steps: int = 0
    examples_seen: int = 0
    batch_size: int = 0
    train_seconds: float = 0.0
    param_count: int = 0
    estimated_training_flops: float = 0.0
    state_sha256: str = ""
    device: str = "cpu"
    optimizer: str = ""
    learning_rate: float = 0.0
    weight_decay: float = 0.0
    scheduler: str = ""
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "history": list(self.history),
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.final_train_loss,
            "final_val_loss": self.final_val_loss,
            "steps": self.steps,
            "examples_seen": self.examples_seen,
            "batch_size": self.batch_size,
            "train_seconds": self.train_seconds,
            "param_count": self.param_count,
            "estimated_training_flops": self.estimated_training_flops,
            "state_sha256": self.state_sha256,
            "device": self.device,
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "scheduler": self.scheduler,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingResult":
        return cls(**data)


def _build_optimizer(model: MicroModel, config: MeshTrainingConfig) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                weight_decay=config.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                           weight_decay=config.weight_decay)


def _learning_rate(config: MeshTrainingConfig, step: int, total_steps: int) -> float:
    if config.scheduler == "constant":
        return config.learning_rate
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def dataset_mse(model: MicroModel, x: torch.Tensor, y: torch.Tensor, *,
                device: str | torch.device = "cpu", batch_size: int = 4096) -> float:
    """Full-split mean squared error under eval mode (weights untouched)."""
    model.eval()
    x = x.to(device=device, dtype=torch.float32)
    y = y.to(device=device, dtype=torch.float32)
    total = 0.0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size]
        yb = y[start:start + batch_size]
        pred = model(xb)
        total += float(F.mse_loss(pred, yb, reduction="sum").item())
    return total / max(x.numel(), 1)


class MicroModelTrainer:
    """Trains one MicroModel with its own optimizer and validation-based selection."""

    def __init__(self, model: MicroModel, config: MeshTrainingConfig, *,
                 device: str | torch.device = "cpu", seed: int = 42):
        self.model = model
        self.config = config
        self.device = get_device(device) if isinstance(device, str) else torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.seed = int(seed)
        self.model.to(self.device)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def train(self, train_x: torch.Tensor, train_y: torch.Tensor,
              val_x: torch.Tensor, val_y: torch.Tensor,
              *, total_steps: int | None = None) -> TrainingResult:
        config = self.config
        steps = int(total_steps) if total_steps is not None else config.steps
        if steps < 1:
            raise ValueError("training requires at least one step")
        set_seed(self.seed)
        optimizer = _build_optimizer(self.model, config)
        train_x = train_x.to(device=self.device, dtype=torch.float32)
        train_y = train_y.to(device=self.device, dtype=torch.float32)
        val_x = val_x.to(device=self.device, dtype=torch.float32)
        val_y = val_y.to(device=self.device, dtype=torch.float32)
        n_train = int(train_x.shape[0])
        if n_train < 1:
            raise ValueError("empty training split")
        rng = np.random.default_rng([self.seed, 12345])
        history: list[dict[str, Any]] = []
        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        last_train_loss = float("inf")

        self.model.train()
        self._sync()
        start_time = time.perf_counter()
        for step in range(steps):
            lr = _learning_rate(config, step, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            indices = rng.integers(0, n_train, size=config.batch_size)
            index_tensor = torch.from_numpy(indices).to(device=self.device)
            xb = train_x[index_tensor]
            yb = train_y[index_tensor]
            prediction = self.model(xb)
            loss = F.mse_loss(prediction, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_train_loss = float(loss.item())
            completed = step + 1
            if completed % config.eval_every == 0 or completed == steps:
                val_loss = dataset_mse(self.model, val_x, val_y, device=self.device)
                history.append({
                    "step": completed,
                    "train_loss": last_train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                })
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {name: tensor.detach().cpu().clone()
                                  for name, tensor in self.model.state_dict().items()}
        self._sync()
        elapsed = time.perf_counter() - start_time

        if best_state is not None:
            self.model.load_state_dict(best_state, strict=True)
            self.model.to(self.device)
        final_val = dataset_mse(self.model, val_x, val_y, device=self.device)
        final_train = dataset_mse(self.model, train_x, train_y, device=self.device)
        param_count = self.model.param_count()
        examples_seen = steps * config.batch_size
        return TrainingResult(
            history=history,
            best_val_loss=float(best_val),
            final_train_loss=float(final_train),
            final_val_loss=float(final_val),
            steps=steps,
            examples_seen=examples_seen,
            batch_size=config.batch_size,
            train_seconds=float(elapsed),
            param_count=param_count,
            estimated_training_flops=float(6 * param_count * examples_seen),
            state_sha256=state_dict_sha256(self.model.state_dict()),
            device=str(self.device),
            optimizer=config.optimizer,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            scheduler=config.scheduler,
            seed=self.seed,
        )
