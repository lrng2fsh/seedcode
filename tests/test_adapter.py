"""Tests for adapter injection."""
import torch
from seedcode.core.config import ModelConfig, AdapterConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.models.adapter import BottleneckAdapter, inject_adapters


def test_bottleneck_adapter():
    adapter = BottleneckAdapter(hidden_size=32, adapter_size=8)
    x = torch.randn(2, 10, 32)
    out = adapter(x)
    assert out.shape == x.shape


def test_inject_adapters():
    model_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=2, num_heads=2)
    adapter_cfg = AdapterConfig(enabled=True, adapter_size=8)
    model = TinyCodeModel(model_cfg)

    total_before = sum(p.numel() for p in model.parameters())
    model = inject_adapters(model, model_cfg, adapter_cfg)

    # Base params should be frozen
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert frozen > 0
    assert trainable > 0
    assert trainable < frozen  # adapters are small

    # Forward should still work
    x = torch.randint(0, 50, (1, 8))
    logits, _ = model(x)
    assert logits.shape == (1, 8, 50)


def test_inject_disabled():
    model_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=2, num_heads=2)
    adapter_cfg = AdapterConfig(enabled=False)
    model = TinyCodeModel(model_cfg)
    model2 = inject_adapters(model, model_cfg, adapter_cfg)
    assert model2 is model  # no change
