"""Idea 2: Dreamer/Skeptic self-generated curriculum pilot."""
from __future__ import annotations

import random
import time
from pathlib import Path

import torch

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m43.benchmark import generate_tasks
from seedcode.experiments.adaptive_graph.m43.representations import (
    char_tokenizer, encode_text_pair,
)
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.persistence import _atomic_write_json
from seedcode.training.trainer import set_seed

CONTEXT = 192


def _tasks(seed, split, count):
    out = []
    pattern_count = min(count, 80) if split == "train" else count
    sequence_count = min(count, 40)
    raw = generate_tasks(split, seed, {"pattern": pattern_count,
                                       "sequence": sequence_count})
    for items in raw.values():
        for t in items:
            if t.family in ("pattern_recognition", "sequence_prediction"):
                out.append(t)
    return out


def _evaluate(model, tok, tasks) -> float:
    model.eval()
    correct = 0
    for t in tasks:
        g, _ = greedy_answer(model, tok, t.prompt, 16)
        correct += int(g is not None and g.strip() == t.answer.strip())
    return correct / len(tasks) if tasks else 0.0


def _per_loss(model, examples, indices, device):
    xs = torch.stack([examples[i].x for i in indices]).to(device)
    ys = torch.stack([examples[i].y for i in indices]).to(device)
    logits, _ = model(xs)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), ys.reshape(-1), ignore_index=-100,
        reduction="none").reshape(ys.shape)
    mask = (ys != -100).float()
    return (loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def _train_arm(arm, train_tasks, dev_tasks, seed, device):
    set_seed(seed)
    text = "\n".join(t.prompt + t.answer for t in train_tasks)
    tok = char_tokenizer(text)
    train_ex = [encode_text_pair(tok, t, t.prompt, t.answer, CONTEXT) for t in train_tasks]
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_length=CONTEXT,
                      hidden_size=64, num_layers=2, num_heads=4,
                      dropout=0.0, activation="gelu")
    model = TinyCodeModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = random.Random(seed + 91)
    total = 400
    rounds = 4
    per_round = total // rounds
    for round_index in range(rounds):
        if arm == "dreamer":
            candidate_indices = [rng.randrange(len(train_ex))
                                 for _ in range(min(80, len(train_ex)))]
            model.eval()
            with torch.no_grad():
                losses = _per_loss(model, train_ex, candidate_indices, device)
            ranked = sorted(range(len(candidate_indices)),
                            key=lambda i: float(losses[i]), reverse=True)
            selected = [candidate_indices[i] for i in ranked[:20]]
        else:
            selected = None
        for _ in range(per_round):
            model.train()
            batch = ([rng.choice(selected) for _ in range(4)] if selected is not None
                     else [rng.randrange(len(train_ex)) for _ in range(4)])
            x = torch.stack([train_ex[i].x for i in batch]).to(device)
            y = torch.stack([train_ex[i].y for i in batch]).to(device)
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return _evaluate(model, tok, dev_tasks)


def run_dreamer_curriculum(workspace: str | Path, *, seed: int = 9801,
                           device: str = "cuda") -> dict:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    train = _tasks(seed, "train", 160)
    dev = _tasks(seed + 1, "development", 24)
    train_prompts = {t.prompt for t in train}
    dev = [t for t in dev if t.prompt not in train_prompts]
    start = time.perf_counter()
    fixed_acc = _train_arm("fixed", train, dev, seed + 2, device)
    dreamer_acc = _train_arm("dreamer", train, dev, seed + 2, device)
    output = {
        "schema_version": "crazy-dreamer-curriculum-v1",
        "train_tasks": len(train), "dev_tasks": len(dev),
        "fixed_dev_accuracy": fixed_acc, "dreamer_dev_accuracy": dreamer_acc,
        "dreamer_gain": dreamer_acc - fixed_acc,
        "passed_promising_threshold": dreamer_acc - fixed_acc >= 0.10,
        "wall_seconds": time.perf_counter() - start,
    }
    _atomic_write_json(workspace / "dreamer_curriculum.json", output)
    return output
