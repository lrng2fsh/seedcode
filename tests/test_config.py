"""Tests for config system."""
import tempfile
from pathlib import Path
from seedcode.core.config import ExperimentConfig, ModelConfig


def test_default_config():
    cfg = ExperimentConfig()
    assert cfg.name == "default"
    assert cfg.model.hidden_size == 64
    assert cfg.model.num_layers == 2


def test_config_yaml_roundtrip():
    cfg = ExperimentConfig(name="test_roundtrip")
    cfg.model.hidden_size = 128
    cfg.training.learning_rate = 1e-3

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.yaml"
        cfg.save_yaml(path)
        loaded = ExperimentConfig.from_yaml(path)

    assert loaded.name == "test_roundtrip"
    assert loaded.model.hidden_size == 128
    assert loaded.training.learning_rate == 1e-3


def test_config_clone():
    cfg = ExperimentConfig()
    clone = cfg.clone()
    clone.model.hidden_size = 999
    assert cfg.model.hidden_size == 64  # original unchanged


def test_config_to_dict():
    cfg = ExperimentConfig()
    d = cfg.to_dict()
    assert isinstance(d, dict)
    assert d["model"]["hidden_size"] == 64
