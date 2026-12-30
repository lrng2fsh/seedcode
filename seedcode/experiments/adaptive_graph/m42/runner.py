"""M4.2 fixed-architecture learnability and scaling runner."""
from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41.protocol import M41Protocol, create_m41_protocol
from seedcode.experiments.adaptive_graph.m41.runner import (
    _classify_failure, _final_evaluate_model, _empty_eval_cost, _add_eval_cost,
    _build_costs, _final_evaluate_model as final_eval_helper, greedy_answer,
    save_m41_checkpoint,
)
from seedcode.experiments.adaptive_graph.m41.tasks import (
    TASK_FAMILIES, EncodedTask, M41Data, build_m41_data,
)
from seedcode.experiments.adaptive_graph.m42.diagnostics import run_mechanical_diagnostics
from seedcode.experiments.adaptive_graph.m42.solvers import verify_solvers
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.budgets import (
    forward_flops_proxy, process_rss_mb, training_flops_proxy,
)
from seedcode.neural_graph.interval_trainer import GlobalStepScheduler, _resolve_device
from seedcode.neural_graph.persistence import _atomic_write_json
from seedcode.training.trainer import set_seed

M42_SCHEMA_VERSION = "adaptive-neural-graph-m4.2-result-v1"

CAPACITY_CONFIGS = {
    "117k": {"hidden_size": 64, "num_layers": 2, "num_heads": 4},
    "500k": {"hidden_size": 96, "num_layers": 4, "num_heads": 8},
    "2m": {"hidden_size": 192, "num_layers": 4, "num_heads": 8},
    "5m": {"hidden_size": 304, "num_layers": 4, "num_heads": 8},
}


def pilot_protocol_settings(**overrides):
    settings = dict(
        seeds=(52, 53, 54),
        max_difficulty=3,
        train_examples_per_level=24,
        development_examples_per_level=8,
        audit_examples_per_level=8,
        final_examples_per_level=8,
        data_seed=20290101,
        development_seed=20290102,
        audit_seed=20290103,
        final_seed=20290104,
        context_length=192,
        batch_size=8,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        max_parameters=5_000_000,
        max_steps=10000,
        eval_every=500,
        mastery_threshold=0.80,
        retention_floor=0.50,
        plateau_patience=3,
        plateau_min_improvement=0.01,
        scheduled_growth_steps=(1,),
        adapter_width=8,
        max_growth_events=1,
        learning_rate=0.001,
        weight_decay=0.01,
        warmup_steps=10,
        min_lr=0.0001,
        functional_max_tokens=16,
        budget=None,
        device="cuda",
    )
    settings.update(overrides)
    from seedcode.neural_graph.budgets import ResourceBudget
    if settings.get("budget") is None:
        settings["budget"] = ResourceBudget(
            max_parameter_tokens=5_000_000_000_000,
            max_estimated_flops=10_000_000_000_000,
            max_wall_seconds=7200.0,
            max_disk_mb=1024.0,
            max_memory_mb=4096.0,
        )
    return settings


def select_encoded(data: M41Data, split: str, families, levels,
                   limit: int | None = None) -> list[EncodedTask]:
    selected = []
    for family in families:
        for level in levels:
            selected.extend(data.encoded[split][family][level])
    return selected if limit is None else selected[:limit]


def evaluate_encoded_examples(model, tokenizer, examples: list[EncodedTask],
                              protocol: M41Protocol, device) -> dict[str, Any]:
    model.eval()
    correct = 0
    failures = []
    by_family_level = defaultdict(lambda: {"correct": 0, "total": 0})
    categories = defaultdict(int)
    generated_tokens = processed_tokens = context_pair_units = forward_calls = 0
    start = time.perf_counter()
    for example in examples:
        task = example.task
        generated, stats = greedy_answer(
            model, tokenizer, task.prompt, protocol.functional_max_tokens)
        generated_tokens += stats["generated_tokens"]
        processed_tokens += stats["processed_tokens"]
        context_pair_units += stats["context_pair_units"]
        forward_calls += stats["forward_calls"]
        category = _classify_failure(task, generated)
        categories[category] += 1
        bucket = by_family_level[(task.family, task.difficulty)]
        bucket["total"] += 1
        if category == "correct":
            correct += 1
            bucket["correct"] += 1
        elif len(failures) < 8:
            failures.append({
                "task_id": task.id, "family": task.family,
                "difficulty": task.difficulty, "prompt": task.prompt,
                "expected": task.answer, "generated": generated,
                "category": category,
            })
    total = len(examples)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "by_family_level": {
            f"{family}_d{level}": {
                "correct": value["correct"], "total": value["total"],
                "accuracy": value["correct"] / max(value["total"], 1),
            } for (family, level), value in sorted(by_family_level.items())
        },
        "categories": dict(categories),
        "failure_examples": failures,
        "generated_tokens": generated_tokens,
        "processed_tokens": processed_tokens,
        "context_pair_units": context_pair_units,
        "forward_calls": forward_calls,
        "estimated_flops": forward_flops_proxy(
            model, processed_tokens, context_pair_units),
        "wall_seconds": time.perf_counter() - start,
    }


def make_model(protocol: M41Protocol, data: M41Data, capacity: str, seed: int, device):
    if capacity not in CAPACITY_CONFIGS:
        raise ValueError(f"Unknown capacity: {capacity}")
    spec = CAPACITY_CONFIGS[capacity]
    cfg = ModelConfig(
        vocab_size=data.tokenizer.vocab_size,
        context_length=protocol.context_length,
        hidden_size=spec["hidden_size"],
        num_layers=spec["num_layers"],
        num_heads=spec["num_heads"],
        dropout=protocol.dropout,
        activation="gelu",
    )
    set_seed(seed)
    model = TinyCodeModel(cfg)
    model.to(_resolve_device(device))
    return model


def train_fixed_run(protocol: M41Protocol, data: M41Data, *,
                    train_examples: list[EncodedTask],
                    dev_examples: list[EncodedTask],
                    steps: int,
                    eval_steps: list[int],
                    capacity: str = "117k",
                    seed: int = 52,
                    device: str = "cuda",
                    batch_size: int = 16,
                    learning_rate: float | None = None,
                    checkpoint_dir: str | Path | None = None,
                    name: str = "run") -> dict[str, Any]:
    device_obj = _resolve_device(device)
    model = make_model(protocol, data, capacity, seed, device_obj)
    lr = protocol.learning_rate if learning_rate is None else learning_rate
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=protocol.weight_decay)
    scheduler = GlobalStepScheduler(
        total_steps=steps, lr=lr, warmup_steps=protocol.warmup_steps,
        min_lr=protocol.min_lr)
    rng = random.Random(seed * 1000003 + 23)
    eval_set = sorted(set(eval_steps) | {steps})
    history = []
    token_count = 0
    parameter_tokens = 0.0
    training_flops = 0.0
    val_eval_cost = _empty_eval_cost()
    final_eval_cost = _empty_eval_cost()
    train_loss_sum = 0.0
    train_loss_count = 0
    start_wall = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    checkpoint_record = None
    batch = min(batch_size, len(train_examples))
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = scheduler.lr_at(step - 1)
        indices = [rng.randrange(len(train_examples)) for _ in range(batch)]
        x = torch.stack([train_examples[i].x for i in indices]).to(device_obj)
        y = torch.stack([train_examples[i].y for i in indices]).to(device_obj)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        token_count += int(x.numel())
        parameter_tokens += float(model.param_count()) * int(x.numel())
        context_pairs = int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1])
        training_flops += training_flops_proxy(model, int(x.numel()), context_pairs)
        train_loss_sum += float(loss.detach().cpu())
        train_loss_count += 1
        if step in eval_set:
            train_eval = evaluate_encoded_examples(
                model, data.tokenizer, train_examples, protocol, device_obj)
            dev_eval = evaluate_encoded_examples(
                model, data.tokenizer, dev_examples, protocol, device_obj)
            _add_eval_cost(val_eval_cost, train_eval)
            _add_eval_cost(val_eval_cost, dev_eval)
            entry = {
                "step": step,
                "train_loss": train_loss_sum / max(train_loss_count, 1),
                "train_accuracy": train_eval["accuracy"],
                "development_accuracy": dev_eval["accuracy"],
                "train_by_family_level": train_eval["by_family_level"],
                "development_by_family_level": dev_eval["by_family_level"],
                "train_categories": train_eval["categories"],
                "development_categories": dev_eval["categories"],
                "development_failures": dev_eval["failure_examples"][:4],
                "tokens": token_count,
                "parameter_tokens": parameter_tokens,
                "estimated_flops": training_flops + val_eval_cost["estimated_flops"],
                "wall_seconds": time.perf_counter() - start_wall,
                "peak_device_memory_mb": (
                    torch.cuda.max_memory_allocated() / (1024 * 1024)
                    if torch.cuda.is_available() else 0.0),
            }
            history.append(entry)
            train_loss_sum = 0.0
            train_loss_count = 0
    checkpoints = None
    if checkpoint_dir is not None:
        checkpoints = save_m41_checkpoint(
            model, Path(checkpoint_dir) / name, protocol, data, seed, name)
    final_dev_eval = evaluate_encoded_examples(
        model, data.tokenizer, dev_examples, protocol, device_obj)
    final_train_eval = evaluate_encoded_examples(
        model, data.tokenizer, train_examples, protocol, device_obj)
    _add_eval_cost(final_eval_cost, final_dev_eval)
    _add_eval_cost(final_eval_cost, final_train_eval)
    wall_seconds = time.perf_counter() - start_wall
    peak_device = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                   if torch.cuda.is_available() else 0.0)
    rss = process_rss_mb() or 0.0
    training_cost = {
        "wall_seconds": wall_seconds,
        "input_tokens": token_count,
        "parameter_tokens": parameter_tokens,
        "estimated_flops": training_flops,
        "peak_device_memory_mb": peak_device,
        "process_memory_mb": rss,
        "budget": protocol.budget.to_dict(),
    }
    return {
        "schema_version": M42_SCHEMA_VERSION,
        "name": name,
        "capacity": capacity,
        "params": model.param_count(),
        "seed": seed,
        "steps": steps,
        "batch_size": batch,
        "learning_rate": lr,
        "train_example_count": len(train_examples),
        "development_example_count": len(dev_examples),
        "history": history,
        "final_train": final_train_eval,
        "final_development": final_dev_eval,
        "checkpoint": checkpoints,
        "costs": _build_costs(training_cost, val_eval_cost, final_eval_cost),
    }


def run_memorization_stage(protocol: M41Protocol, data: M41Data, workspace: str | Path,
                           device: str = "cuda") -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    families = ("pattern_recognition", "sequence_prediction")
    all_train = select_encoded(data, "train", families, (1, 2, 3))
    all_dev = select_encoded(data, "development", families, (1, 2))
    # Deterministic balanced subsets from the existing generators.
    pattern = select_encoded(data, "train", ("pattern_recognition",), (1, 2, 3))
    sequence = select_encoded(data, "train", ("sequence_prediction",), (1, 2, 3))
    interleaved = []
    for i in range(max(len(pattern), len(sequence))):
        if i < len(pattern):
            interleaved.append(pattern[i])
        if i < len(sequence):
            interleaved.append(sequence[i])
    ladder = []
    for count, cap in ((1, 500), (10, 1500), (100, 3000)):
        examples = interleaved[:count]
        result = train_fixed_run(
            protocol, data, train_examples=examples,
            dev_examples=all_dev, steps=cap,
            eval_steps=sorted(set(list(range(100, cap + 1, 100)))),
            capacity="117k", seed=52, device=device,
            batch_size=min(32, count), learning_rate=0.001,
            checkpoint_dir=workspace / "memorization" / f"{count}",
            name=f"memorize_{count}")
        best_train = max((h["train_accuracy"] for h in result["history"]), default=0.0)
        first_solved = next((h["step"] for h in result["history"]
                             if h["train_accuracy"] == 1.0 and h["development_accuracy"] >= 0.0),
                            None)
        best_dev = max((h["development_accuracy"] for h in result["history"]), default=0.0)
        ladder.append({
            "example_count": count,
            "step_cap": cap,
            "best_train_accuracy": best_train,
            "best_development_accuracy": best_dev,
            "steps_to_train_memorization": first_solved,
            "result": result,
        })
        if not result["history"] or max(h["train_accuracy"] for h in result["history"]) < 1.0:
            ladder[-1]["passed"] = False
            break
        ladder[-1]["passed"] = True
    return {
        "schema_version": M42_SCHEMA_VERSION,
        "stage": "memorization_ladder",
        "passed": all(item.get("passed") for item in ladder) and len(ladder) == 3,
        "ladder": ladder,
    }


def run_extended_training_stage(protocol: M41Protocol, data: M41Data,
                                workspace: str | Path, device: str = "cuda",
                                steps: int = 10000) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    families = ("pattern_recognition", "sequence_prediction")
    train_examples = select_encoded(data, "train", families, (1, 2))
    dev_examples = select_encoded(data, "development", families, (1, 2))
    eval_steps = sorted(set([300, 1000, 3000, 10000] + list(range(500, steps + 1, 500))))
    result = train_fixed_run(
        protocol, data, train_examples=train_examples, dev_examples=dev_examples,
        steps=steps, eval_steps=eval_steps, capacity="117k", seed=52,
        device=device, batch_size=16, learning_rate=0.001,
        checkpoint_dir=workspace / "extended", name="extended_117k")
    try:
        from seedcode.experiments.adaptive_graph.m42.solvers import verify_solvers
        _ = verify_solvers(data.tasks)
    except Exception:
        pass
    return {
        "schema_version": M42_SCHEMA_VERSION,
        "stage": "extended_training_117k",
        "train_examples": len(train_examples),
        "development_examples": len(dev_examples),
        "steps": steps,
        "result": result,
    }


def run_capacity_stage(protocol: M41Protocol, data: M41Data, workspace: str | Path,
                       device: str = "cuda", steps: int = 1000,
                       selected_capacities=("117k", "500k", "2m", "5m")) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    families = ("pattern_recognition", "sequence_prediction")
    train_examples = select_encoded(data, "train", families, (1, 2))
    dev_examples = select_encoded(data, "development", families, (1, 2))
    eval_steps = sorted(set([min(300, steps), min(1000, steps), min(3000, steps), steps]))
    outputs = []
    for capacity in selected_capacities:
        result = train_fixed_run(
            protocol, data, train_examples=train_examples, dev_examples=dev_examples,
            steps=steps, eval_steps=eval_steps, capacity=capacity, seed=52,
            device=device, batch_size=16, learning_rate=0.001,
            checkpoint_dir=workspace / "capacities" / capacity,
            name=f"capacity_{capacity}")
        outputs.append({
            "capacity": capacity,
            "params": result["params"],
            "steps": steps,
            "final_train_accuracy": result["final_train"]["accuracy"],
            "final_development_accuracy": result["final_development"]["accuracy"],
            "result": result,
        })
    return {
        "schema_version": M42_SCHEMA_VERSION,
        "stage": "capacity_scaling",
        "steps": steps,
        "results": outputs,
    }
