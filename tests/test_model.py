"""Tests for the tiny transformer model."""
import tempfile
from pathlib import Path

import torch
from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel


def test_model_forward():
    cfg = ModelConfig(vocab_size=100, context_length=32, hidden_size=32, num_layers=1, num_heads=2)
    model = TinyCodeModel(cfg)
    x = torch.randint(0, 100, (2, 16))
    logits, loss = model(x)
    assert logits.shape == (2, 16, 100)
    assert loss is None


def test_model_forward_with_targets():
    cfg = ModelConfig(vocab_size=100, context_length=32, hidden_size=32, num_layers=1, num_heads=2)
    model = TinyCodeModel(cfg)
    x = torch.randint(0, 100, (2, 16))
    y = torch.randint(0, 100, (2, 16))
    logits, loss = model(x, y)
    assert loss is not None
    assert loss.item() > 0


def test_model_generate():
    cfg = ModelConfig(vocab_size=100, context_length=32, hidden_size=32, num_layers=1, num_heads=2)
    model = TinyCodeModel(cfg)
    prompt = torch.randint(0, 100, (1, 5))
    output = model.generate(prompt, max_new_tokens=10)
    assert output.shape == (1, 15)


def test_model_save_load():
    cfg = ModelConfig(vocab_size=100, context_length=32, hidden_size=32, num_layers=1, num_heads=2)
    model = TinyCodeModel(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pt"
        model.save(path)
        loaded = TinyCodeModel.load(path)
    assert loaded.param_count() == model.param_count()


def test_param_count():
    cfg = ModelConfig(vocab_size=100, context_length=32, hidden_size=32, num_layers=1, num_heads=2)
    model = TinyCodeModel(cfg)
    assert model.param_count() > 0
    assert model.footprint_mb() > 0
