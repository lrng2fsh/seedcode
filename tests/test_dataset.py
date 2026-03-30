"""Tests for the dataset pipeline."""
import torch
from seedcode.datasets.code_dataset import CodeDataset
from seedcode.datasets.tokenizer import CharTokenizer


def test_code_dataset():
    tokens = list(range(100))
    ds = CodeDataset(tokens, seq_length=10)
    assert len(ds) == 90  # 100 - 10
    x, y = ds[0]
    assert x.shape == (10,)
    assert y.shape == (10,)
    # y should be shifted by 1
    assert torch.equal(x, torch.tensor(tokens[:10]))
    assert torch.equal(y, torch.tensor(tokens[1:11]))


def test_code_dataset_small():
    tokens = list(range(5))
    ds = CodeDataset(tokens, seq_length=10)
    assert len(ds) == 0  # too short
