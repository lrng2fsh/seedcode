"""Training pipeline for tiny code models."""
from __future__ import annotations

import time
import math
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from seedcode.core.config import TrainingConfig, ModelConfig, EarlyStopConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.early_stop import EarlyStopChecker

logger = logging.getLogger(__name__)


@dataclass
class TrainMetrics:
    """Captured training metrics."""
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_val_loss: float = float("inf")
    total_steps: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    tokens_per_sec: float = 0.0
    early_stopped: bool = False


def set_seed(seed: int) -> None:
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install a CUDA-enabled PyTorch build")
    return torch.device(requested)


class Trainer:
    """Compact training loop with checkpointing and metrics."""

    def __init__(
        self,
        model: TinyCodeModel,
        train_config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: str | Path = "outputs",
        early_stop_config: Optional[EarlyStopConfig] = None,
    ):
        self.model = model
        self.config = train_config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = get_device(train_config.device)
        self.model.to(self.device)
        self.metrics = TrainMetrics()
        self.early_stopper = EarlyStopChecker(early_stop_config) if early_stop_config else None

        # Optimizer
        self.optimizer = self._build_optimizer()
        self.scaler = torch.amp.GradScaler("cuda") if (
            train_config.mixed_precision and self.device.type == "cuda"
        ) else None

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config
        if cfg.optimizer == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        elif cfg.optimizer == "sgd":
            return torch.optim.SGD(self.model.parameters(), lr=cfg.learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _get_lr(self, step: int, total_steps: int) -> float:
        cfg = self.config
        if step < cfg.warmup_steps:
            return cfg.learning_rate * step / max(cfg.warmup_steps, 1)
        if cfg.scheduler == "cosine":
            progress = (step - cfg.warmup_steps) / max(total_steps - cfg.warmup_steps, 1)
            return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.learning_rate

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss, count = 0.0, 0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, y)
            total_loss += loss.item() * x.size(0)
            count += x.size(0)
        self.model.train()
        return total_loss / max(count, 1)

    def train(self) -> TrainMetrics:
        """Run full training loop."""
        set_seed(self.config.seed)
        cfg = self.config
        total_steps = cfg.max_steps or (cfg.epochs * len(self.train_loader))
        step = 0
        start_time = time.time()
        self.model.train()

        logger.info(f"Training: {total_steps} steps, device={self.device}")

        for epoch in range(cfg.epochs):
            for x, y in self.train_loader:
                if cfg.max_steps and step >= cfg.max_steps:
                    break
                x, y = x.to(self.device), y.to(self.device)
                lr = self._get_lr(step, total_steps)
                self._set_lr(lr)

                if self.scaler:
                    with torch.amp.autocast("cuda"):
                        _, loss = self.model(x, y)
                    self.scaler.scale(loss).backward()
                    if (step + 1) % cfg.gradient_accumulation_steps == 0:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                else:
                    _, loss = self.model(x, y)
                    loss.backward()
                    if (step + 1) % cfg.gradient_accumulation_steps == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                self.metrics.total_tokens += x.numel()
                step += 1

                if step % cfg.log_every == 0:
                    elapsed = time.time() - start_time
                    tps = self.metrics.total_tokens / max(elapsed, 1e-6)
                    logger.info(
                        f"step={step}/{total_steps} loss={loss.item():.4f} "
                        f"lr={lr:.2e} tok/s={tps:.0f}"
                    )
                    self.metrics.train_losses.append(loss.item())

                    # Early stopping check
                    if self.early_stopper and self.early_stopper.should_stop(step, loss.item()):
                        logger.info(f"Early stopping triggered at step {step}")
                        self.metrics.early_stopped = True
                        break

                if step % cfg.checkpoint_every == 0:
                    val_loss = self.evaluate()
                    self.metrics.val_losses.append(val_loss)
                    logger.info(f"step={step} val_loss={val_loss:.4f}")
                    if val_loss < self.metrics.best_val_loss:
                        self.metrics.best_val_loss = val_loss
                        self.model.save(self.output_dir / "best_model.pt")

            if cfg.max_steps and step >= cfg.max_steps:
                break
            if self.metrics.early_stopped:
                break

        # Final eval
        val_loss = self.evaluate()
        self.metrics.val_losses.append(val_loss)
        if val_loss < self.metrics.best_val_loss:
            self.metrics.best_val_loss = val_loss
            self.model.save(self.output_dir / "best_model.pt")

        self.metrics.total_steps = step
        self.metrics.elapsed_seconds = time.time() - start_time
        self.metrics.tokens_per_sec = (
            self.metrics.total_tokens / max(self.metrics.elapsed_seconds, 1e-6)
        )

        logger.info(
            f"Training done: steps={step}, best_val_loss={self.metrics.best_val_loss:.4f}, "
            f"time={self.metrics.elapsed_seconds:.1f}s, tok/s={self.metrics.tokens_per_sec:.0f}"
        )
        # Save final checkpoint
        self.model.save(self.output_dir / "final_model.pt")
        return self.metrics
