"""M4.1 deterministic synthetic task families, splits and training-only tokenizer."""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.neural_graph.schema import canonical_json

TASK_FAMILIES = (
    "pattern_recognition",
    "sequence_prediction",
    "arithmetic",
    "rule_discovery",
    "rule_composition",
)
SPLIT_NAMES = ("train", "development", "audit", "final")


@dataclass(frozen=True)
class SyntheticTask:
    id: str
    family: str
    difficulty: int
    prompt: str
    answer: str


@dataclass
class EncodedTask:
    task: SyntheticTask
    x: torch.Tensor
    y: torch.Tensor
    answer_start: int


@dataclass
class M41Data:
    tokenizer: CharTokenizer
    tasks: dict[str, dict[str, dict[int, tuple[SyntheticTask, ...]]]]
    encoded: dict[str, dict[str, dict[int, tuple[EncodedTask, ...]]]]
    tokenizer_sha256: str
    dataset_sha256: str
    split_sha256: str


def _split_seed(seed: int, split: str) -> int:
    raw = f"{seed}|{split}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _pattern_candidate(rng: random.Random, difficulty: int) -> tuple[str, str]:
    alphabet = ("abcdef" if difficulty == 1 else
                "abcdefg" if difficulty == 2 else "abcdefgh")
    period = 2 if difficulty == 1 else 3 if difficulty == 2 else 4
    pattern = "".join(rng.choice(alphabet) for _ in range(period))
    if len(set(pattern)) == 1:
        pattern = pattern[:-1] + ("b" if pattern[0] != "b" else "a")
    repeats = rng.randint(4, 7)
    sequence = pattern * repeats
    next_count = 1 if difficulty < 3 else 2
    answer = (pattern * 2)[:next_count]
    return f"PATTERN: {sequence} -> NEXT: ", answer


def _sequence_candidate(rng: random.Random, difficulty: int) -> tuple[str, str]:
    start = rng.randint(1, 20) if difficulty == 1 else rng.randint(10, 90)
    if difficulty == 1:
        step = rng.randint(1, 5)
        values = [start + i * step for i in range(5)]
        answer = values[-1] + step
    elif difficulty == 2:
        step = rng.randint(2, 9)
        sign = 1 if rng.random() < 0.5 else -1
        values = [start + sign * i * step for i in range(5)]
        answer = values[-1] + sign * step
    else:
        a = rng.randint(1, 5)
        b = rng.randint(1, 5)
        values = [a * i * i + b * i + start for i in range(5)]
        answer = a * 25 + b * 5 + start
    return "SEQ: " + " ".join(str(v) for v in values) + " -> NEXT: ", str(answer)


def _arithmetic_candidate(rng: random.Random, difficulty: int) -> tuple[str, str]:
    if difficulty == 1:
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        if rng.random() < 0.5:
            return f"CALC: {a} + {b} = ", str(a + b)
        return f"CALC: {a + b} - {b} = ", str(a)
    if difficulty == 2:
        a, b = rng.randint(10, 49), rng.randint(2, 9)
        op = rng.choice(("+", "-", "*"))
        if op == "+":
            return f"CALC: {a} + {b} = ", str(a + b)
        if op == "-":
            return f"CALC: {a} - {b} = ", str(a - b)
        return f"CALC: {b} * {rng.randint(2, 6)} = ", str(b * rng.randint(2, 6))
    a, b, c = rng.randint(2, 9), rng.randint(2, 9), rng.randint(1, 9)
    if rng.random() < 0.5:
        return f"CALC: {a} * {b} + {c} = ", str(a * b + c)
    return f"CALC: ({a} + {b}) * {c} = ", str((a + b) * c)


def _rule_discovery_candidate(rng: random.Random, difficulty: int) -> tuple[str, str]:
    if difficulty == 1:
        k, b = rng.choice((2, 3)), rng.choice((0, 1, 2))
    elif difficulty == 2:
        k, b = rng.choice((2, 3, 4)), rng.choice((-2, -1, 1, 3))
    else:
        k, b = rng.choice((3, 4, 5)), rng.choice((-3, 2, 4))
    xs = rng.sample(range(1, 15), 4)
    examples = ", ".join(f"f({x})={k * x + b}" for x in xs[:3])
    return f"RULE: {examples} -> f({xs[3]}) = ", str(k * xs[3] + b)


def _rule_composition_candidate(rng: random.Random, difficulty: int) -> tuple[str, str]:
    a = rng.randint(1, 6) if difficulty == 1 else rng.randint(2, 12)
    b = rng.randint(1, 4) if difficulty < 3 else rng.randint(2, 5)
    x = rng.randint(1, 8) if difficulty < 3 else rng.randint(5, 15)
    if difficulty == 1:
        return f"COMPOSE: f(x)=x+{a}, g(x)={b}*x -> f(g({x}))= ", str(b * x + a)
    if difficulty == 2:
        return f"COMPOSE: f(x)=x+{a}, g(x)=x*{b} -> g(f({x}))= ", str((x + a) * b)
    return f"COMPOSE: f(x)=x+{a}, g(x)={b}*x -> f(g(f({x})))= ", str(b * (x + a) + a)


_CANDIDATES = {
    "pattern_recognition": _pattern_candidate,
    "sequence_prediction": _sequence_candidate,
    "arithmetic": _arithmetic_candidate,
    "rule_discovery": _rule_discovery_candidate,
    "rule_composition": _rule_composition_candidate,
}


def _generate_split(seed: int, split: str, protocol, global_seen: set[str]):
    tasks: dict[str, dict[int, tuple[SyntheticTask, ...]]] = {}
    counts = {
        "train": protocol.train_examples_per_level,
        "development": protocol.development_examples_per_level,
        "audit": protocol.audit_examples_per_level,
        "final": protocol.final_examples_per_level,
    }
    rng = random.Random(_split_seed(seed, split))
    for family in TASK_FAMILIES:
        tasks[family] = {}
        generator = _CANDIDATES[family]
        for difficulty in range(1, protocol.max_difficulty + 1):
            items = []
            attempts = 0
            local_seen: set[str] = set()
            while len(items) < counts[split]:
                attempts += 1
                if attempts > counts[split] * 100:
                    raise ValueError(f"Could not generate unique {split} tasks for {family}")
                prompt, answer = generator(rng, difficulty)
                if prompt in local_seen or prompt in global_seen:
                    continue
                local_seen.add(prompt)
                global_seen.add(prompt)
                items.append(SyntheticTask(
                    f"{split}-{family}-d{difficulty}-{len(items)}",
                    family, difficulty, prompt, answer))
            tasks[family][difficulty] = tuple(items)
    return tasks


def _answer_mask_encode(task: SyntheticTask, tokenizer: CharTokenizer,
                        context_length: int) -> EncodedTask:
    prompt_ids = tokenizer.encode(task.prompt)
    answer_ids = tokenizer.encode(task.answer + "\n")
    if len(prompt_ids) + len(answer_ids) - 1 > context_length:
        raise ValueError(f"Task exceeds context length: {task.id}")
    ids = prompt_ids + answer_ids
    x = ids[:-1]
    y = [-100] * (len(prompt_ids) - 1) + ids[len(prompt_ids):]
    pad = tokenizer.unk_id
    x = x + [pad] * (context_length - len(x))
    y = y + [-100] * (context_length - len(y))
    return EncodedTask(
        task=task, x=torch.tensor(x, dtype=torch.long),
        y=torch.tensor(y, dtype=torch.long), answer_start=len(prompt_ids))


def _hash_tasks(tasks_by_split) -> str:
    payload = {}
    for split, families in tasks_by_split.items():
        payload[split] = {
            fam: {
                str(level): [
                    {"id": t.id, "prompt": t.prompt, "answer": t.answer}
                    for t in items
                ] for level, items in levels.items()
            } for fam, levels in families.items()
        }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_m41_data(protocol) -> M41Data:
    split_seeds = {
        "train": protocol.data_seed,
        "development": protocol.development_seed,
        "audit": protocol.audit_seed,
        "final": protocol.final_seed,
    }
    if len(set(split_seeds.values())) != len(split_seeds):
        raise ValueError("M4.1 split seeds must be distinct")
    global_seen: set[str] = set()
    tasks_by_split = {
        split: _generate_split(split_seeds[split], split, protocol, global_seen)
        for split in SPLIT_NAMES
    }
    train_text = "\n".join(
        task.prompt + task.answer
        for family in TASK_FAMILIES
        for level in range(1, protocol.max_difficulty + 1)
        for task in tasks_by_split["train"][family][level]
    )
    charset_line = (
        "TASK ALPHABET: 0123456789+-*/()=,:; abcdefghijklmnopqrstuvwxyz "
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    tokenizer = CharTokenizer.from_text(train_text + "\n" + charset_line)
    for split in SPLIT_NAMES:
        for family in TASK_FAMILIES:
            for level in range(1, protocol.max_difficulty + 1):
                for task in tasks_by_split[split][family][level]:
                    if tokenizer.unk_id in tokenizer.encode(task.prompt + task.answer):
                        raise ValueError("Training-only tokenizer lacks evaluation characters")
    encoded: dict[str, dict[str, dict[int, tuple[EncodedTask, ...]]]] = {}
    for split in SPLIT_NAMES:
        encoded[split] = {}
        for family in TASK_FAMILIES:
            encoded[split][family] = {}
            for level in range(1, protocol.max_difficulty + 1):
                encoded[split][family][level] = tuple(
                    _answer_mask_encode(task, tokenizer, protocol.context_length)
                    for task in tasks_by_split[split][family][level]
                )
    tokenizer_sha = hashlib.sha256(canonical_json({
        "char2idx": tokenizer.char2idx,
        "unk_id": tokenizer.unk_id,
        "vocab_size": tokenizer.vocab_size,
    }).encode("utf-8")).hexdigest()
    dataset_sha = _hash_tasks(tasks_by_split)
    split_payload = {
        split: {
            family: {
                str(level): [
                    {"id": task.id, "prompt": task.prompt, "answer": task.answer,
                     "encoded_mask_sha256": hashlib.sha256(
                         encoded[split][family][level][i].y.numpy().tobytes()
                     ).hexdigest()}
                    for i, task in enumerate(tasks_by_split[split][family][level])
                ] for level in range(1, protocol.max_difficulty + 1)
            } for family in TASK_FAMILIES
        } for split in SPLIT_NAMES
    }
    split_sha = hashlib.sha256(canonical_json(split_payload).encode("utf-8")).hexdigest()
    data = M41Data(
        tokenizer=tokenizer, tasks=tasks_by_split, encoded=encoded,
        tokenizer_sha256=tokenizer_sha, dataset_sha256=dataset_sha,
        split_sha256=split_sha)
    expected = protocol.data_fingerprints_dict()
    if expected and {
            "dataset": dataset_sha, "tokenizer": tokenizer_sha, "split": split_sha} != expected:
        raise ValueError("M4.1 frozen data fingerprint mismatch")
    return data
