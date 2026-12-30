"""Small fixed-model tests of replay, uncertainty gating, homeostasis, freezing."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41.runner import greedy_answer
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, generate_tasks, solve_pattern, solve_sequence,
)
from seedcode.experiments.adaptive_graph.m43.representations import (
    FIXED_ALPHABET, char_tokenizer, encode_text_pair,
)
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.persistence import _atomic_write_json
from seedcode.training.trainer import set_seed

CONTEXT_LENGTH = 192
MODEL_SPEC = {"hidden_size": 64, "num_layers": 2, "num_heads": 4}
ARMS = ("baseline", "replay_consolidation", "uncertainty_gated",
        "ewc_homeostasis", "selective_freeze")


def build_protocol() -> dict[str, Any]:
    return {
        "schema_version": "nature-controls-protocol-v1",
        "frozen_before_run": True,
        "seeds": [52, 53, 54],
        "tasks": {
            "task_a_pattern_seed": 9701,
            "task_a_dev_seed": 9702,
            "task_b_sequence_seed": 9711,
            "task_b_dev_seed": 9712,
            "counts": {"pattern_train": 40, "pattern_dev": 16,
                       "sequence_train": 60, "sequence_dev": 12},
        },
        "training": {
            "phase_a_updates": 400, "phase_b_updates": 400,
            "batch_size": 8, "learning_rate": 0.001, "weight_decay": 0.01,
            "context_length": CONTEXT_LENGTH,
            "replay_fraction_a": 0.25,
            "uncertainty_candidate_multiplier": 2,
            "ewc_lambda": 5.0, "freeze_prefixes": ["tok_emb", "blocks.0"],
        },
        "arms": list(ARMS),
        "success_criteria": {
            "matched_total_updates_required": True,
            "retention_gain_absolute_min": 0.10,
            "acquisition_loss_absolute_max": 0.05,
            "primary_retention_metric": "task_a_training_exact_accuracy_after_phase_b",
            "secondary_retention_metric": "task_a_development_exact_accuracy_after_phase_b",
            "acquisition_metric": "task_b_development_exact_accuracy_after_phase_b",
        },
        "stop_rule": "Run all predeclared seeds/arms; stop mechanism if it fails retention or acquisition threshold.",
    }


def _build_tasks(protocol: dict[str, Any]):
    cfg = protocol["tasks"]
    train_a = [t for items in generate_tasks("train", cfg["task_a_pattern_seed"],
                                              {"pattern": cfg["counts"]["pattern_train"]}).values()
               for t in items if t.family == "pattern_recognition"]
    dev_a_all = [t for items in generate_tasks("development", cfg["task_a_dev_seed"],
                                               {"pattern": cfg["counts"]["pattern_dev"]}).values()
                 for t in items if t.family == "pattern_recognition"]
    train_b = [t for items in generate_tasks("train", cfg["task_b_sequence_seed"],
                                              {"sequence": cfg["counts"]["sequence_train"]}).values()
               for t in items if t.family == "sequence_prediction"]
    dev_b_all = [t for items in generate_tasks("development", cfg["task_b_dev_seed"],
                                               {"sequence": cfg["counts"]["sequence_dev"]}).values()
                 for t in items if t.family == "sequence_prediction"]
    train_prompts = {t.prompt for t in train_a + train_b}
    dev_a = [t for t in dev_a_all if t.prompt not in train_prompts]
    dev_b = [t for t in dev_b_all if t.prompt not in train_prompts]
    for task in train_a + dev_a:
        if solve_pattern(task) != task.answer:
            raise ValueError("pattern solver mismatch")
    for task in train_b + dev_b:
        if solve_sequence(task) != task.answer:
            raise ValueError("sequence solver mismatch")
    return train_a, dev_a, train_b, dev_b


def _token_hash(tokenizer) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(tokenizer.char2idx, sort_keys=True).encode()).hexdigest()


def _make_model(tokenizer, seed: int, device):
    set_seed(seed)
    cfg = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=CONTEXT_LENGTH,
                      hidden_size=MODEL_SPEC["hidden_size"],
                      num_layers=MODEL_SPEC["num_layers"],
                      num_heads=MODEL_SPEC["num_heads"],
                      dropout=0.0, activation="gelu")
    return TinyCodeModel(cfg).to(device)


def _encode(tokenizer, tasks):
    return [encode_text_pair(tokenizer, t, t.prompt, t.answer, CONTEXT_LENGTH)
            for t in tasks]


def _evaluate(model, tokenizer, tasks, device) -> float:
    model.eval()
    correct = 0
    for task in tasks:
        generated, _ = greedy_answer(model, tokenizer, task.prompt, 16)
        if generated is not None and generated.strip() == task.answer.strip():
            correct += 1
    return correct / len(tasks) if tasks else 0.0


def _batch_loss(model, x, y):
    _, loss = model(x, y)
    return loss


def _per_example_losses(model, examples, indices, device):
    xs = torch.stack([examples[i].x for i in indices]).to(device)
    ys = torch.stack([examples[i].y for i in indices]).to(device)
    logits, _ = model(xs)
    vocab = logits.shape[-1]
    losses = F.cross_entropy(logits.reshape(-1, vocab), ys.reshape(-1),
                             ignore_index=-100, reduction="none").reshape(ys.shape)
    mask = (ys != -100).float()
    sums = (losses * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return sums / counts


def _compute_ewc_fisher(model, examples, device, seed: int) -> dict[str, torch.Tensor]:
    rng = random.Random(seed)
    model.eval()
    fisher = {name: torch.zeros_like(param)
              for name, param in model.named_parameters() if param.requires_grad}
    model.zero_grad(set_to_none=True)
    for _ in range(min(30, len(examples))):
        idx = rng.randrange(len(examples))
        x = examples[idx].x.unsqueeze(0).to(device)
        y = examples[idx].y.unsqueeze(0).to(device)
        _, loss = model(x, y)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None and name in fisher:
                fisher[name] += param.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    return {name: value / min(30, len(examples)) for name, value in fisher.items()}


def _train_phase(model, optimizer, examples, *, updates: int, rng: random.Random,
                 device, phase: str, arm: str, replay_examples=None,
                 fisher=None, anchor=None, ewc_lambda=0.0,
                 uncertainty_multiplier=2, replay_fraction=0.25,
                 frozen_prefixes=()):
    model.train()
    batch_size = 8
    history = []
    overhead_seconds = 0.0
    for step in range(1, updates + 1):
        start_overhead = time.perf_counter()
        if arm == "uncertainty_gated" and phase == "B":
            candidates = [rng.randrange(len(examples))
                          for _ in range(batch_size * uncertainty_multiplier)]
            with torch.no_grad():
                scores = _per_example_losses(model, examples, candidates, device)
            order = torch.argsort(scores, descending=True).tolist()
            selected = [candidates[i] for i in order[:batch_size]]
            overhead_seconds += time.perf_counter() - start_overhead
        elif arm == "replay_consolidation" and phase == "B" and replay_examples:
            replay_n = max(1, int(round(batch_size * replay_fraction)))
            selected = [rng.randrange(len(examples)) for _ in range(batch_size - replay_n)]
            selected += [rng.randrange(len(replay_examples)) for _ in range(replay_n)]
            source_examples = examples if (len(selected) - replay_n) else []
            # Build x/y explicitly because selected mixes B task and A replay.
            b_indices = selected[:batch_size - replay_n]
            a_indices = selected[batch_size - replay_n:]
            x = torch.cat([torch.stack([examples[i].x for i in b_indices]),
                           torch.stack([replay_examples[i].x for i in a_indices])]).to(device)
            y = torch.cat([torch.stack([examples[i].y for i in b_indices]),
                           torch.stack([replay_examples[i].y for i in a_indices])]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append(float(loss.detach().cpu()))
            continue
        else:
            selected = [rng.randrange(len(examples)) for _ in range(batch_size)]
        x = torch.stack([examples[i].x for i in selected]).to(device)
        y = torch.stack([examples[i].y for i in selected]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = _batch_loss(model, x, y)
        if arm == "ewc_homeostasis" and phase == "B" and fisher and anchor is not None:
            penalty = torch.zeros((), device=device)
            for name, param in model.named_parameters():
                if name in fisher:
                    penalty = penalty + (fisher[name]
                                         * (param - anchor[name]) ** 2).sum()
            loss_for_backward = loss + ewc_lambda * penalty
        else:
            loss_for_backward = loss
        loss_for_backward.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    return history, overhead_seconds


def run_arm(protocol: dict[str, Any], arm: str, seed: int, tokenizer,
            train_a, dev_a, train_b, dev_b, device) -> dict[str, Any]:
    start = time.perf_counter()
    train_a_examples = _encode(tokenizer, train_a)
    dev_a_examples = _encode(tokenizer, dev_a)
    train_b_examples = _encode(tokenizer, train_b)
    model = _make_model(tokenizer, seed, device)
    rng = random.Random(seed * 1000003 + 17)
    if arm == "selective_freeze":
        for name, param in model.named_parameters():
            if any(name.startswith(prefix) for prefix in protocol["training"]["freeze_prefixes"]):
                param.requires_grad_(False)
        optimizer_params = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(optimizer_params, lr=0.001, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    # Phase A
    hist_a, overhead_a = _train_phase(
        model, optimizer, train_a_examples,
        updates=protocol["training"]["phase_a_updates"], rng=rng, device=device,
        phase="A", arm=arm)
    acc_a_train_after_a = _evaluate(model, tokenizer, train_a, device)
    acc_a_dev_after_a = _evaluate(model, tokenizer, dev_a, device)
    # Intermediate fisher/anchor for EWC
    fisher = None
    anchor = None
    if arm == "ewc_homeostasis":
        fisher = _compute_ewc_fisher(model, train_a_examples, device, seed)
        anchor = {name: param.detach().clone() for name, param in model.named_parameters()}
    # Phase B
    hist_b, overhead_b = _train_phase(
        model, optimizer, train_b_examples,
        updates=protocol["training"]["phase_b_updates"], rng=rng, device=device,
        phase="B", arm=arm, replay_examples=train_a_examples,
        fisher=fisher, anchor=anchor,
        ewc_lambda=protocol["training"]["ewc_lambda"],
        uncertainty_multiplier=protocol["training"]["uncertainty_candidate_multiplier"],
        replay_fraction=protocol["training"]["replay_fraction_a"],
        frozen_prefixes=protocol["training"]["freeze_prefixes"])
    acc_a_train_after_b = _evaluate(model, tokenizer, train_a, device)
    acc_a_dev_after_b = _evaluate(model, tokenizer, dev_a, device)
    acc_b_train_after_b = _evaluate(model, tokenizer, train_b, device)
    acc_b_dev_after_b = _evaluate(model, tokenizer, dev_b, device)
    elapsed = time.perf_counter() - start
    return {
        "arm": arm, "seed": seed, "params": model.param_count(),
        "phase_a_loss_first": hist_a[0] if hist_a else None,
        "phase_a_loss_last": hist_a[-1] if hist_a else None,
        "phase_b_loss_first": hist_b[0] if hist_b else None,
        "phase_b_loss_last": hist_b[-1] if hist_b else None,
        "task_a_train_after_a": acc_a_train_after_a,
        "task_a_dev_after_a": acc_a_dev_after_a,
        "task_a_train_after_b": acc_a_train_after_b,
        "task_a_dev_after_b": acc_a_dev_after_b,
        "task_b_train_after_b": acc_b_train_after_b,
        "task_b_dev_after_b": acc_b_dev_after_b,
        "retention_train_ratio": (acc_a_train_after_b / acc_a_train_after_a
                                  if acc_a_train_after_a > 0 else None),
        "retention_dev_ratio": (acc_a_dev_after_b / acc_a_dev_after_a
                                if acc_a_dev_after_a > 0 else None),
        "overhead_seconds": overhead_a + overhead_b,
        "wall_seconds": elapsed,
    }


def run_control_experiment(workspace: str | Path, protocol: dict[str, Any] | None = None,
                           device: str = "cuda") -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    protocol = protocol or build_protocol()
    _atomic_write_json(workspace / "protocol.json", protocol)
    train_a, dev_a, train_b, dev_b = _build_tasks(protocol)
    all_train_text = "\n".join(t.prompt + t.answer for t in train_a + train_b)
    tokenizer = char_tokenizer(all_train_text)
    results = []
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            result = run_arm(protocol, arm, seed, tokenizer, train_a, dev_a,
                             train_b, dev_b, device)
            results.append(result)
            print(arm, seed, "a_train", round(result["task_a_train_after_b"], 3),
                  "a_dev", round(result["task_a_dev_after_b"], 3),
                  "b_dev", round(result["task_b_dev_after_b"], 3),
                  "wall", round(result["wall_seconds"], 2), flush=True)
    aggregate = {}
    for arm in protocol["arms"]:
        rows = [r for r in results if r["arm"] == arm]
        aggregate[arm] = {
            "mean_task_a_train_after_a": sum(r["task_a_train_after_a"] for r in rows) / len(rows),
            "mean_task_a_train_after_b": sum(r["task_a_train_after_b"] for r in rows) / len(rows),
            "mean_task_a_dev_after_a": sum(r["task_a_dev_after_a"] for r in rows) / len(rows),
            "mean_task_a_dev_after_b": sum(r["task_a_dev_after_b"] for r in rows) / len(rows),
            "mean_task_b_dev_after_b": sum(r["task_b_dev_after_b"] for r in rows) / len(rows),
            "mean_task_b_train_after_b": sum(r["task_b_train_after_b"] for r in rows) / len(rows),
            "mean_wall_seconds": sum(r["wall_seconds"] for r in rows) / len(rows),
            "mean_overhead_seconds": sum(r["overhead_seconds"] for r in rows) / len(rows),
        }
    baseline = aggregate["baseline"]
    for arm, values in aggregate.items():
        values["retention_train_gain_vs_baseline"] = (
            values["mean_task_a_train_after_b"] - baseline["mean_task_a_train_after_b"])
        values["retention_dev_gain_vs_baseline"] = (
            values["mean_task_a_dev_after_b"] - baseline["mean_task_a_dev_after_b"])
        values["acquisition_delta_vs_baseline"] = (
            values["mean_task_b_dev_after_b"] - baseline["mean_task_b_dev_after_b"])
    output = {
        "schema_version": "nature-controls-result-v1",
        "protocol": protocol,
        "tokenizer_sha256": _token_hash(tokenizer),
        "task_counts": {"train_a": len(train_a), "dev_a": len(dev_a),
                        "train_b": len(train_b), "dev_b": len(dev_b)},
        "results": results,
        "aggregate": aggregate,
    }
    _atomic_write_json(workspace / "results.json", output)
    return output
