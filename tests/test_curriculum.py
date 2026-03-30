"""Tests for curriculum evolution."""
import torch
from seedcode.training.curriculum import (
    CurriculumConfig, estimate_difficulty, sort_by_difficulty,
    build_curriculum_loader, mutate_curriculum,
)
from seedcode.datasets.code_dataset import CodeDataset


def test_estimate_difficulty():
    easy = torch.tensor([1, 1, 1, 1, 1])
    hard = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert estimate_difficulty(hard) > estimate_difficulty(easy)


def test_sort_by_difficulty():
    tokens = list(range(200))
    ds = CodeDataset(tokens, seq_length=10)
    indices = sort_by_difficulty(ds, ascending=True)
    assert len(indices) == len(ds)


def test_build_curriculum_loader_disabled():
    tokens = list(range(200))
    ds = CodeDataset(tokens, seq_length=10)
    cfg = CurriculumConfig(enabled=False)
    loader = build_curriculum_loader(ds, cfg, batch_size=4)
    assert len(loader) > 0


def test_build_curriculum_loader_easy_first():
    tokens = list(range(200))
    ds = CodeDataset(tokens, seq_length=10)
    cfg = CurriculumConfig(enabled=True, strategy="easy_first", warmup_fraction=0.5)
    loader = build_curriculum_loader(ds, cfg, batch_size=4, phase="warmup")
    assert len(loader) > 0


def test_mutate_curriculum():
    cfg = CurriculumConfig(enabled=True)
    new_cfg, mutation = mutate_curriculum(cfg)
    assert isinstance(new_cfg, CurriculumConfig)
    # strategy_pool should still be valid
    assert new_cfg.strategy in new_cfg.strategy_pool
