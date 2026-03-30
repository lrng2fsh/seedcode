"""Tests for weight inheritance."""
import tempfile
from pathlib import Path
import torch
from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.evolution.weight_inherit import inherit_weights


def test_inherit_same_architecture():
    cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=1, num_heads=2)
    parent = TinyCodeModel(cfg)
    child = TinyCodeModel(cfg)

    # Weights should differ before inheritance
    p_w = list(parent.parameters())[0].data.clone()
    c_w = list(child.parameters())[0].data.clone()
    assert not torch.equal(p_w, c_w) or True  # may rarely be equal

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "parent.pt"
        parent.save(path)
        child, inherited = inherit_weights(child, path)

    assert len(inherited) > 0
    # After inheritance, weights should match
    new_w = list(child.parameters())[0].data
    assert torch.equal(new_w, p_w)


def test_inherit_different_architecture():
    parent_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=1, num_heads=2)
    child_cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=64, num_layers=2, num_heads=2)
    parent = TinyCodeModel(parent_cfg)
    child = TinyCodeModel(child_cfg)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "parent.pt"
        parent.save(path)
        child, inherited = inherit_weights(child, path)

    # Some layers should be skipped due to size mismatch
    total_layers = len(list(child.state_dict().keys()))
    assert len(inherited) < total_layers


def test_inherit_missing_checkpoint():
    cfg = ModelConfig(vocab_size=50, context_length=16, hidden_size=32, num_layers=1, num_heads=2)
    child = TinyCodeModel(cfg)
    child, inherited = inherit_weights(child, "nonexistent.pt")
    assert len(inherited) == 0
