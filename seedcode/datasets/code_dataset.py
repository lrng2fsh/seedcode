"""Code dataset for training tiny models."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.core.config import DataConfig

logger = logging.getLogger(__name__)


class CodeDataset(Dataset):
    """Dataset of tokenized code sequences."""

    def __init__(self, tokens: list[int], seq_length: int):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.seq_length = seq_length

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_length)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[idx : idx + self.seq_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def load_code_files(path: str | Path) -> str:
    """Load all code files from a directory into one string."""
    path = Path(path)
    texts = []
    extensions = {".py", ".js", ".ts", ".c", ".cpp", ".java", ".go", ".rs", ".txt"}
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    for f in sorted(path.rglob("*")):
        if f.is_file() and f.suffix in extensions:
            texts.append(f.read_text(encoding="utf-8", errors="replace"))
    combined = "\n\n".join(texts)
    logger.info(f"Loaded {len(texts)} files, {len(combined)} chars from {path}")
    return combined


def build_dataloaders(
    config: DataConfig,
    tokenizer: Optional[CharTokenizer] = None,
) -> tuple[DataLoader, DataLoader, DataLoader, CharTokenizer]:
    """Build train/val/test dataloaders from config."""
    text = load_code_files(config.dataset_path)
    if not text.strip():
        raise ValueError(f"No data found at {config.dataset_path}")

    if tokenizer is None:
        tokenizer = CharTokenizer.from_text(text)

    tokens = tokenizer.encode(text)
    logger.info(f"Tokenized: {len(tokens)} tokens, vocab size: {tokenizer.vocab_size}")

    full_ds = CodeDataset(tokens, config.max_seq_length)
    n = len(full_ds)
    n_train = int(n * config.train_split)
    n_val = int(n * config.val_split)
    n_test = n - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    logger.info(f"Splits: train={n_train}, val={n_val}, test={n_test}")
    return train_loader, val_loader, test_loader, tokenizer