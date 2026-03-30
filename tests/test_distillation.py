"""Tests for knowledge distillation."""
import torch
from torch.utils.data import DataLoader, TensorDataset
from seedcode.core.config import ModelConfig, TrainingConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.training.distillation import DistillationTrainer


def _make_loader(vocab=50, seq_len=16, n=64, batch=8):
    x = torch.randint(0, vocab, (n, seq_len))
    y = torch.randint(0, vocab, (n, seq_len))
    return DataLoader(TensorDataset(x, y), batch_size=batch)


def test_distillation_runs():
    teacher_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=2, num_heads=2)
    student_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=16, num_layers=1, num_heads=1)
    teacher = TinyCodeModel(teacher_cfg)
    student = TinyCodeModel(student_cfg)

    loader = _make_loader()
    train_cfg = TrainingConfig(epochs=1, max_steps=5, log_every=2)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        trainer = DistillationTrainer(
            teacher=teacher, student=student,
            train_loader=loader, val_loader=loader,
            train_config=train_cfg, output_dir=tmp,
        )
        result = trainer.distill()

    assert result["compression_ratio"] > 1.0
    assert result["student_val_loss"] > 0
    assert result["student_params"] < result["teacher_params"]
