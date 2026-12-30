"""Deterministic M4 benchmark data, training-only tokenizer and batch schedules."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.neural_graph.morphism import tensor_sha256
from seedcode.neural_graph.schema import canonical_json

SPLIT_ORDER = ("train", "validation", "development", "audit", "final")
SPLIT_NUMERIC_OFFSETS = {
    "train": 0,
    "validation": 1000,
    "development": 2000,
    "audit": 3000,
    "final": 5000,
}


def _split_seed(data_seed: int, split: str) -> int:
    raw = f"{data_seed}|{split}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _sequence_document(rng: random.Random, split: str, index: int) -> str:
    offset = SPLIT_NUMERIC_OFFSETS[split] * 100
    start = offset + rng.randint(1, 97)
    step = rng.randint(1, 19)
    length = rng.randint(8, 18)
    values = [start + j * step for j in range(length)]
    return (
        f"SEQUENCE {split} #{index}\n"
        + " ".join(str(value) for value in values)
        + f"\nNEXT {start + length * step}\n"
    )


def _code_document(rng: random.Random, split: str, index: int) -> str:
    offset = SPLIT_NUMERIC_OFFSETS[split]
    k = offset + rng.randint(1, 97)
    other = offset + rng.randint(100, 197)
    template = index % 3
    if template == 0:
        return (
            f"# code {split} {index}\n"
            f"def solve(a, b):\n"
            f"    t = a * {k} + b\n"
            f"    if t >= {other}:\n"
            f"        return t - {other}\n"
            f"    return t + {other}\n\n"
        )
    if template == 1:
        return (
            f"# total {split} {index}\n"
            f"def solve(xs):\n"
            f"    n = 0\n"
            f"    for value in xs:\n"
            f"        if value > {k}:\n"
            f"            n = n + value\n"
            f"    return n\n\n"
        )
    return (
        f"# sequence {split} {index}\n"
        f"def solve(x, y):\n"
        f"    if x < y:\n"
        f"        x, y = y, x\n"
        f"    return x - y + {k}\n\n"
    )


def _charset_document() -> str:
    return (
        "# printable characters\n"
        + "".join(chr(code) for code in range(32, 127))
        + "\n\t\r\n"
    )


def generate_documents(split: str, data_seed: int, count: int) -> tuple[str, ...]:
    if split not in SPLIT_ORDER:
        raise ValueError(f"Unknown split: {split}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Document count must be a positive integer")
    rng = random.Random(_split_seed(data_seed, split))
    docs: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(docs) < count:
        attempts += 1
        if attempts > count * 50:
            raise ValueError("Could not generate unique documents")
        index = len(docs)
        doc = (_sequence_document(rng, split, index) if index % 2 == 0
               else _code_document(rng, split, index))
        if doc in seen:
            continue
        seen.add(doc)
        docs.append(doc)
    if split == "train":
        charset = _charset_document()
        if charset in seen:
            raise ValueError("Charset document collided with generated training data")
        docs.append(charset)
    return tuple(docs)


def tokenizer_fingerprint(tokenizer: CharTokenizer) -> str:
    payload = {
        "char2idx": tokenizer.char2idx,
        "unk_id": tokenizer.unk_id,
        "vocab_size": tokenizer.vocab_size,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _window_documents(docs: tuple[str, ...], tokenizer: CharTokenizer,
                      context_length: int) -> dict[str, Any]:
    stream: list[int] = []
    for doc in docs:
        ids = tokenizer.encode(doc)
        if tokenizer.unk_id in ids:
            raise ValueError("Training-only tokenizer does not cover training document characters")
        stream.extend(ids)
    if len(stream) <= context_length:
        raise ValueError("Split has too few tokens for one context window")
    xs, ys = [], []
    stride = max(1, context_length)
    for start in range(0, len(stream) - context_length, stride):
        chunk = stream[start:start + context_length + 1]
        if len(chunk) != context_length + 1:
            break
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    if not xs:
        raise ValueError("Split produced no windows")
    x_tensor = torch.tensor(xs, dtype=torch.long)
    y_tensor = torch.tensor(ys, dtype=torch.long)
    return {
        "x": x_tensor,
        "y": y_tensor,
        "tokens": len(stream),
        "doc_count": len(docs),
        "window_count": len(xs),
        "window_x_sha256": tensor_sha256(x_tensor),
        "window_y_sha256": tensor_sha256(y_tensor),
    }


@dataclass
class DatasetBundle:
    tokenizer: CharTokenizer
    raw_docs: dict[str, tuple[str, ...]]
    splits: dict[str, dict[str, Any]]
    fingerprints: dict[str, str]
    tokenizer_sha256: str
    dataset_sha256: str
    split_sha256: str

    def batch_source_fingerprint(self, seed: int) -> str:
        key = f"batch_source_{seed}"
        if key not in self.fingerprints:
            raise KeyError(f"Missing batch-source fingerprint for seed {seed}")
        return self.fingerprints[key]


class DeterministicBatchSource:
    """Precomputed deterministic batch-index schedule paired across arms."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, *, seed: int, batch_size: int,
                 total_steps: int, request_seed: int):
        if len(x) == 0 or len(x) != len(y):
            raise ValueError("Batch source requires non-empty paired windows")
        if batch_size < 1 or total_steps < 1:
            raise ValueError("Invalid batch schedule settings")
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.total_steps = total_steps
        rng = random.Random(request_seed)
        count = len(x)
        self._indices = [
            [rng.randrange(count) for _ in range(batch_size)]
            for _ in range(total_steps)
        ]
        payload = {
            "seed": seed,
            "request_seed": request_seed,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "indices": self._indices,
            "x_sha256": tensor_sha256(x),
            "y_sha256": tensor_sha256(y),
        }
        self._fingerprint = hashlib.sha256(
            canonical_json(payload).encode("utf-8")).hexdigest()

    def __call__(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError("Batch position must be an integer")
        if not 0 <= position < len(self._indices):
            raise IndexError("Batch position outside schedule")
        indices = torch.tensor(self._indices[position], dtype=torch.long)
        return self.x[indices], self.y[indices]

    def fingerprint_sha256(self) -> str:
        return self._fingerprint

    def fingerprint(self) -> str:
        return self._fingerprint


def _request_seed(seed: int, data_seed: int) -> int:
    raw = (int(seed) * 1000003 + int(data_seed)) & 0xFFFFFFFFFFFFFFFF
    return raw


def build_batch_source(bundle: DatasetBundle, protocol, seed: int) -> DeterministicBatchSource:
    if seed not in protocol.seeds:
        raise ValueError(f"Seed {seed} is not part of the frozen protocol")
    train = bundle.splits["train"]
    source = DeterministicBatchSource(
        train["x"], train["y"], seed=seed, batch_size=protocol.batch_size,
        total_steps=protocol.max_steps,
        request_seed=_request_seed(seed, protocol.data_seed))
    expected = protocol.data_fingerprints_dict().get(f"batch_source_{seed}")
    if expected is not None and source.fingerprint_sha256() != expected:
        raise ValueError(f"Batch-source fingerprint mismatch for seed {seed}")
    return source


def build_dataset_bundle(protocol, *, verify: bool = True) -> DatasetBundle:
    counts = {
        "train": protocol.train_doc_count,
        "validation": protocol.validation_doc_count,
        "development": protocol.development_doc_count,
        "audit": protocol.audit_doc_count,
        "final": protocol.final_doc_count,
    }
    raw_docs: dict[str, tuple[str, ...]] = {}
    for split in SPLIT_ORDER:
        raw_docs[split] = generate_documents(split, protocol.data_seed, counts[split])
    # Deduplicate and enforce split disjointness before tokenization/windowing.
    all_seen: set[str] = set()
    for split in SPLIT_ORDER:
        docs = raw_docs[split]
        if len(docs) != len(set(docs)):
            raise ValueError(f"Duplicate documents within {split}")
        overlap = all_seen & set(docs)
        if overlap:
            raise ValueError(f"Document overlap across splits: {split}")
        all_seen.update(docs)
    if protocol.tokenizer_type != "training_only_char":
        raise ValueError("M4 protocol requires training_only_char tokenizer")
    tokenizer = CharTokenizer.from_text("\n\n".join(raw_docs["train"]))
    tokenizer_sha = tokenizer_fingerprint(tokenizer)
    splits: dict[str, dict[str, Any]] = {}
    dataset_payload: dict[str, Any] = {}
    split_payload: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        splits[split] = _window_documents(
            raw_docs[split], tokenizer, protocol.context_length)
        doc_hashes = [hashlib.sha256(doc.encode("utf-8")).hexdigest()
                      for doc in raw_docs[split]]
        dataset_payload[split] = doc_hashes
        split_payload[split] = {
            "doc_sha256": doc_hashes,
            "window_count": splits[split]["window_count"],
            "window_x_sha256": splits[split]["window_x_sha256"],
            "window_y_sha256": splits[split]["window_y_sha256"],
        }
    dataset_sha = hashlib.sha256(
        canonical_json(dataset_payload).encode("utf-8")).hexdigest()
    split_sha = hashlib.sha256(
        canonical_json(split_payload).encode("utf-8")).hexdigest()
    fingerprints = {
        "dataset": dataset_sha,
        "tokenizer": tokenizer_sha,
        "split": split_sha,
    }
    bundle = DatasetBundle(
        tokenizer=tokenizer, raw_docs=raw_docs, splits=splits,
        fingerprints=fingerprints, tokenizer_sha256=tokenizer_sha,
        dataset_sha256=dataset_sha, split_sha256=split_sha)
    for seed in protocol.seeds:
        train = splits["train"]
        source = DeterministicBatchSource(
            train["x"], train["y"], seed=seed, batch_size=protocol.batch_size,
            total_steps=protocol.max_steps,
            request_seed=_request_seed(seed, protocol.data_seed))
        fingerprints[f"batch_source_{seed}"] = source.fingerprint_sha256()
    bundle.fingerprints = fingerprints
    if verify:
        expected = protocol.data_fingerprints_dict()
        if fingerprints != expected:
            mismatches = sorted(
                key for key in set(fingerprints) | set(expected)
                if fingerprints.get(key) != expected.get(key))
            raise ValueError(f"Frozen data fingerprint mismatch: {mismatches}")
    return bundle
