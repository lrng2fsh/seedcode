"""Knowledge distillation: compress an evolved model into a smaller student."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from seedcode.core.config import ModelConfig, TrainingConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.trainer import get_device, set_seed

logger = logging.getLogger(__name__)


class DistillationTrainer:
    """Train a student model to mimic a teacher model's outputs."""

    def __init__(
        self,
        teacher: TinyCodeModel,
        student: TinyCodeModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_config: TrainingConfig,
        temperature: float = 3.0,
        alpha: float = 0.5,
        output_dir: str | Path = "outputs/distill",
    ):
        self.teacher = teacher
        self.student = student
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = train_config
        self.temperature = temperature
        self.alpha = alpha  # weight for distillation loss vs hard loss
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = get_device(train_config.device)

        self.teacher.to(self.device).eval()
        self.student.to(self.device)

        # Freeze teacher
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=train_config.learning_rate,
        )

    def distill(self) -> dict:
        """Run distillation training loop."""
        set_seed(self.config.seed)
        cfg = self.config
        total_steps = cfg.max_steps or (cfg.epochs * len(self.train_loader))
        step = 0
        best_val_loss = float("inf")
        start = time.time()

        self.student.train()
        logger.info(f"Distillation: teacher={self.teacher.param_count():,} -> "
                     f"student={self.student.param_count():,} params")

        for epoch in range(cfg.epochs):
            for x, y in self.train_loader:
                if cfg.max_steps and step >= cfg.max_steps:
                    break
                x, y = x.to(self.device), y.to(self.device)

                # Teacher forward (no grad)
                with torch.no_grad():
                    teacher_logits, _ = self.teacher(x)

                # Student forward
                student_logits, hard_loss = self.student(x, y)

                # Soft distillation loss (KL divergence on softened distributions)
                T = self.temperature
                soft_teacher = F.log_softmax(teacher_logits / T, dim=-1)
                soft_student = F.log_softmax(student_logits / T, dim=-1)
                distill_loss = F.kl_div(
                    soft_student, soft_teacher.exp(), reduction="batchmean"
                ) * (T * T)

                # Combined loss
                loss = self.alpha * distill_loss + (1 - self.alpha) * hard_loss

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                step += 1

                if step % cfg.log_every == 0:
                    logger.info(f"distill step={step}/{total_steps} "
                                f"loss={loss.item():.4f} hard={hard_loss.item():.4f} "
                                f"soft={distill_loss.item():.4f}")

            if cfg.max_steps and step >= cfg.max_steps:
                break

        # Final eval
        val_loss = self._evaluate()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            self.student.save(self.output_dir / "student_best.pt")

        self.student.save(self.output_dir / "student_final.pt")
        elapsed = time.time() - start

        result = {
            "teacher_params": self.teacher.param_count(),
            "student_params": self.student.param_count(),
            "compression_ratio": self.teacher.param_count() / max(self.student.param_count(), 1),
            "student_val_loss": val_loss,
            "steps": step,
            "elapsed_seconds": elapsed,
        }
        logger.info(f"Distillation done: {result['compression_ratio']:.1f}x compression, "
                     f"student_val_loss={val_loss:.4f}")
        return result

    @torch.no_grad()
    def _evaluate(self) -> float:
        self.student.eval()
        total_loss, count = 0.0, 0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.student(x, y)
            total_loss += loss.item() * x.size(0)
            count += x.size(0)
        self.student.train()
        return total_loss / max(count, 1)
