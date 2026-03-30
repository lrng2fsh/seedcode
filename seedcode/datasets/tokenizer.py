"""Character-level tokenizer for code."""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CharTokenizer:
    """Simple character-level tokenizer for code snippets."""

    def __init__(self, vocab: dict[str, int] | None = None):
        if vocab is not None:
            self.char2idx = dict(vocab)
        else:
            # Default: printable ASCII + common whitespace
            chars = [chr(i) for i in range(32, 127)] + ["\n", "\t", "\r"]
            self.char2idx = {c: i for i, c in enumerate(chars)}
        self.idx2char = {v: k for k, v in self.char2idx.items()}
        self.unk_id = len(self.char2idx)  # OOV token

    @property
    def vocab_size(self) -> int:
        return len(self.char2idx) + 1  # +1 for UNK

    def encode(self, text: str) -> list[int]:
        return [self.char2idx.get(c, self.unk_id) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.idx2char.get(i, "?") for i in ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.char2idx, f)

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        with open(path) as f:
            vocab = json.load(f)
        return cls(vocab)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Build vocab from a corpus."""
        chars = sorted(set(text))
        vocab = {c: i for i, c in enumerate(chars)}
        return cls(vocab)
