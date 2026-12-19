"""Code dataset for training tiny models."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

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


def load_documents(path: str | Path) -> list[str]:
    """Read documents in stable path order."""
    path = Path(path)
    extensions = {".py", ".js", ".ts", ".c", ".cpp", ".java", ".go", ".rs", ".txt"}
    paths = [path] if path.is_file() else [
        f for f in sorted(path.rglob("*")) if f.is_file() and f.suffix in extensions
    ]
    return [text for f in paths if (text := f.read_text(encoding="utf-8", errors="replace")).strip()]


def load_code_files(path: str | Path) -> str:
    return "\n\n".join(load_documents(path))


def split_documents(config: DataConfig) -> tuple[list[str], list[str], list[str]]:
    """Partition raw documents before tokenization/windowing.

    Use disjoint files when possible. For the tiny bundled smoke corpus,
    use disjoint contiguous character ranges instead (not a research benchmark).
    """
    docs = load_documents(config.dataset_path)
    if not docs:
        raise ValueError(f"No data found at {config.dataset_path}")
    fractions = (config.train_split, config.val_split, config.test_split)
    if any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("Train/validation/test fractions must be positive and sum to one")
    if len(docs) >= 3:
        n = len(docs)
        a = max(1, min(n - 2, int(n * fractions[0])))
        b = max(a + 1, min(n - 1, int(n * (fractions[0] + fractions[1]))))
        splits = (docs[:a], docs[a:b], docs[b:])
    else:
        logger.warning("Fewer than three files: using contiguous smoke-test splits")
        text = "\n\n".join(docs)
        a = int(len(text) * fractions[0])
        b = int(len(text) * (fractions[0] + fractions[1]))
        splits = ([text[:a]], [text[a:b]], [text[b:]])
    if any(not any(len(doc) > config.max_seq_length for doc in split) for split in splits):
        raise ValueError("Each split needs at least one document longer than max_seq_length")
    return splits


def build_dataloaders(
    config: DataConfig,
    tokenizer: Optional[CharTokenizer] = None,
    train_batch_size: int = 16,
    eval_batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, DataLoader, CharTokenizer]:
    """Fit tokenizer on training data only; never share windows across splits."""
    train, val, test = split_documents(config)
    if tokenizer is None:
        tokenizer = (CharTokenizer() if config.tokenizer_type == "ascii"
                     else CharTokenizer.from_text("\n\n".join(train)))

    def dataset(docs):
        return ConcatDataset([
            CodeDataset(tokenizer.encode(doc), config.max_seq_length)
            for doc in docs if len(doc) > config.max_seq_length
        ])

    return (
        DataLoader(dataset(train), batch_size=train_batch_size, shuffle=True),
        DataLoader(dataset(val), batch_size=eval_batch_size, shuffle=False),
        DataLoader(dataset(test), batch_size=eval_batch_size, shuffle=False),
        tokenizer,
    )
