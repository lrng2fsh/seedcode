"""M4.1 learning-calibration runner, diagnostics and comparisons."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import secrets
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m41.growth import (
    conventional_grow_transformer, grow_graph_identity, grow_graph_targeted_adapter,
)
from seedcode.experiments.adaptive_graph.m41.protocol import (
    M41_ARM_DEFINITIONS, M41_ARMS, M41Protocol, create_m41_protocol,
    load_m41_protocol, save_m41_protocol,
)
from seedcode.experiments.adaptive_graph.m41.tasks import (
    TASK_FAMILIES, EncodedTask, M41Data, build_m41_data,
)
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.budgets import (
    forward_flops_proxy, process_rss_mb, training_flops_proxy,
)
from seedcode.neural_graph.interval_trainer import GlobalStepScheduler, _resolve_device
from seedcode.neural_graph.model import GraphCodeModel
from seedcode.neural_graph.morphism import state_dict_sha256
from seedcode.neural_graph.optimizer_state import (
    create_adamw_optimizer, rebuild_adamw_optimizer,
)
from seedcode.neural_graph.persistence import (
    _atomic_write, _atomic_write_json, _sha256_file, compute_manifest_sha256,
    detect_implementation_commit, load_artifact, preserve_rng_state,
    save_model_artifact,
)
from seedcode.training.trainer import set_seed

M41_RESULT_SCHEMA_VERSION = "adaptive-neural-graph-m4.1-result-v1"
M41_REPORT_SCHEMA_VERSION = "adaptive-neural-graph-m4.1-report-v1"


def model_config_for(protocol: M41Protocol, tokenizer) -> ModelConfig:
    return ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=protocol.context_length,
        hidden_size=protocol.hidden_size,
        num_layers=protocol.num_layers,
        num_heads=protocol.num_heads,
        dropout=protocol.dropout,
        activation="gelu",
    )


def create_m41_initial_model(arm: str, protocol: M41Protocol, data: M41Data,
                             seed: int, device):
    if arm not in M41_ARMS:
        raise ValueError(f"Unknown M4.1 arm: {arm}")
    set_seed(seed)
    cfg = model_config_for(protocol, data.tokenizer)
    tiny = TinyCodeModel(cfg)
    if arm in ("scheduled_graph", "plateau_graph", "targeted_adapter_graph"):
        model = GraphCodeModel.from_transformer(
            tiny, max_parameters=protocol.max_parameters)
    else:
        model = tiny
    model.to(device=device)
    return model


def greedy_answer(model, tokenizer, prompt: str, max_tokens: int):
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    stats = {"generated_tokens": 0, "processed_tokens": 0,
             "context_pair_units": 0, "forward_calls": 0}
    if tokenizer.unk_id in ids or len(ids) > model.config.context_length:
        return None, stats
    x = torch.tensor([ids], dtype=torch.long, device=device)
    chars: list[str] = []
    with torch.no_grad():
        for _ in range(max_tokens):
            context = x[:, -model.config.context_length:]
            batch, length = int(context.shape[0]), int(context.shape[1])
            stats["processed_tokens"] += int(context.numel())
            stats["context_pair_units"] += batch * length * length
            stats["forward_calls"] += 1
            logits, _ = model(context)
            token = int(logits[0, -1].argmax().item())
            stats["generated_tokens"] += 1
            if token == tokenizer.unk_id:
                return "".join(chars) + "\n?", stats
            char = tokenizer.decode([token])
            if chars and chars[-1] == "\n" and char not in " \t\r\n":
                break
            chars.append(char)
            x = torch.cat((x, torch.tensor([[token]], device=device)), dim=1)
            if char == "\n":
                break
    return "".join(chars), stats


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                previous[j] + 1, current[j - 1] + 1,
                previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _classify_failure(task, generated: str | None) -> str:
    if generated is None or not generated.strip():
        return "empty_or_unsupported"
    expected = task.answer.strip()
    actual = generated.strip()
    if actual == expected:
        return "correct"
    if expected.lstrip("-").isdigit():
        try:
            int(actual)
        except ValueError:
            return "format_or_non_numeric"
        return "wrong_value"
    return "wrong_pattern"


def evaluate_split_exact(model, tokenizer, data: M41Data, split: str, protocol: M41Protocol,
                         *, active_levels: dict[str, int] | None = None,
                         max_examples_per_level: int | None = None,
                         collect_failures: bool = True):
    by_family_level: dict[str, dict[int, float]] = {}
    counts: dict[str, dict[int, dict[str, Any]]] = {}
    failures: list[dict[str, Any]] = []
    total_correct = 0
    total_count = 0
    generated_tokens = 0
    processed_tokens = 0
    context_pair_units = 0
    forward_calls = 0
    start_wall = time.perf_counter()
    for family in TASK_FAMILIES:
        by_family_level[family] = {}
        counts[family] = {}
        max_level = active_levels[family] if active_levels is not None else protocol.max_difficulty
        for level in range(1, max_level + 1):
            examples = data.encoded[split][family][level]
            if max_examples_per_level is not None:
                examples = examples[:max_examples_per_level]
            correct = 0
            category_counts: dict[str, int] = defaultdict(int)
            edits = []
            for encoded in examples:
                task = encoded.task
                generated, stats = greedy_answer(
                    model, tokenizer, task.prompt, protocol.functional_max_tokens)
                generated_tokens += stats["generated_tokens"]
                processed_tokens += stats["processed_tokens"]
                context_pair_units += stats["context_pair_units"]
                forward_calls += stats["forward_calls"]
                category = _classify_failure(task, generated)
                category_counts[category] += 1
                if category == "correct":
                    correct += 1
                else:
                    edits.append(_edit_distance(generated or "", task.answer))
                    if collect_failures and len(failures) < 8:
                        failures.append({
                            "task_id": task.id, "family": family, "difficulty": level,
                            "prompt": task.prompt, "expected": task.answer,
                            "generated": generated, "category": category,
                        })
            accuracy = correct / len(examples) if examples else 0.0
            by_family_level[family][level] = accuracy
            counts[family][level] = {
                "total": len(examples), "correct": correct,
                "categories": dict(category_counts),
                "average_edit_distance": (sum(edits) / len(edits)) if edits else 0.0,
            }
            total_correct += correct
            total_count += len(examples)
    return {
        "overall_accuracy": total_correct / total_count if total_count else 0.0,
        "correct": total_correct,
        "total": total_count,
        "accuracy_by_family_level": by_family_level,
        "counts_by_family_level": counts,
        "failure_examples": failures,
        "generated_tokens": generated_tokens,
        "processed_tokens": processed_tokens,
        "context_pair_units": context_pair_units,
        "forward_calls": forward_calls,
        "estimated_flops": forward_flops_proxy(
            model, processed_tokens, context_pair_units),
        "wall_seconds": time.perf_counter() - start_wall,
    }


@torch.no_grad()
def evaluate_split_loss(model, encoded_by_family: dict[str, dict[int, tuple[EncodedTask, ...]]],
                        device=None) -> dict[str, float]:
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    processed_tokens = 0
    context_pair_units = 0
    forward_calls = 0
    estimated_flops = 0.0
    start_wall = time.perf_counter()
    for family in TASK_FAMILIES:
        for level, examples in encoded_by_family[family].items():
            for start in range(0, len(examples), 32):
                batch = examples[start:start + 32]
                x = torch.stack([item.x for item in batch]).to(device)
                y = torch.stack([item.y for item in batch]).to(device)
                batch_size, length = int(x.shape[0]), int(x.shape[1])
                tokens_now = batch_size * length
                pair_units = batch_size * length * length
                processed_tokens += tokens_now
                context_pair_units += pair_units
                forward_calls += 1
                estimated_flops += forward_flops_proxy(model, tokens_now, pair_units)
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum")
                valid = int((y != -100).sum())
                total_loss += float(loss.detach().cpu())
                total_tokens += valid
                pred = logits.argmax(dim=-1)
                total_correct += int(((pred == y) & (y != -100)).sum().item())
    return {
        "loss": total_loss / max(total_tokens, 1),
        "token_accuracy": total_correct / max(total_tokens, 1),
        "target_tokens": total_tokens,
        "processed_tokens": processed_tokens,
        "context_pair_units": context_pair_units,
        "forward_calls": forward_calls,
        "estimated_flops": estimated_flops,
        "wall_seconds": time.perf_counter() - start_wall,
    }


def _sample_batch(data: M41Data, protocol: M41Protocol,
                  active_levels: dict[str, int], rng: random.Random, device):
    xs, ys = [], []
    for _ in range(protocol.batch_size):
        family = rng.choice(TASK_FAMILIES)
        level = active_levels[family]
        examples = data.encoded["train"][family][level]
        item = examples[rng.randrange(len(examples))]
        xs.append(item.x)
        ys.append(item.y)
    x = torch.stack(xs).to(device)
    y = torch.stack(ys).to(device)
    return x, y


def _set_lr(optimizer, lr: float):
    for group in optimizer.param_groups:
        group["lr"] = lr


def _gradient_snapshot(model):
    norms = []
    zero = 0
    nonfinite = 0
    for param in model.parameters():
        if param.grad is None:
            zero += 1
            continue
        grad = param.grad.detach()
        norm = float(grad.norm().item())
        if not math.isfinite(norm):
            nonfinite += 1
        if norm == 0.0:
            zero += 1
        norms.append(norm)
    global_norm = math.sqrt(sum(value * value for value in norms))
    node_norms: dict[str, float] = {}
    if hasattr(model, "node_modules"):
        for node_id, module in model.node_modules.items():
            block_norms = [
                float(param.grad.detach().norm().item())
                for param in module.parameters() if param.grad is not None
            ]
            node_norms[node_id] = math.sqrt(sum(v * v for v in block_norms))
    else:
        for index, block in enumerate(getattr(model, "blocks", ())):
            block_norms = [
                float(param.grad.detach().norm().item())
                for param in block.parameters() if param.grad is not None
            ]
            node_norms[f"block_{index}"] = math.sqrt(sum(v * v for v in block_norms))
    return {
        "global_norm": global_norm,
        "max_grad": max(norms) if norms else 0.0,
        "zero_grad_fraction": zero / max(len(norms) + zero, 1),
        "nonfinite_count": nonfinite,
        "node_norms": node_norms,
    }


def _apply_growth(arm: str, model, optimizer, protocol: M41Protocol, seed: int,
                  step: int, node_grad_stats: dict[str, float],
                  growth_count: int):
    old_params = model.param_count()
    event: dict[str, Any]
    if arm == "scheduled_conventional":
        child = conventional_grow_transformer(model, seed=seed * 1000 + step)
        record = None
        operation = "conventional_insert_identity_block"
        edge_id = None
    elif arm in ("scheduled_graph", "plateau_graph"):
        child, record = grow_graph_identity(model, seed=seed * 1000 + step)
        operation = "insert_identity_block"
        edge_id = record.added_edges[0] if record.added_edges else None
    elif arm == "targeted_adapter_graph":
        child, record, edge_id = grow_graph_targeted_adapter(
            model, node_grad_stats, width=protocol.adapter_width,
            seed=seed * 1000 + step)
        operation = "add_residual_adapter"
    else:
        raise ValueError(f"Arm {arm} does not grow")
    new_optimizer, migration = rebuild_adamw_optimizer(
        model, optimizer, child, reset=False)
    event = {
        "step": step,
        "operation": operation,
        "edge_id": edge_id,
        "reason": "scheduled" if arm in ("scheduled_graph", "scheduled_conventional")
        else "plateau",
        "params_before": old_params,
        "params_after": child.param_count(),
        "parameter_delta": child.param_count() - old_params,
        "optimizer_migration": migration.to_dict(),
        "graph_sha256": child.graph.sha256 if hasattr(child, "graph") else None,
        "morphism_sha256": record.sha256 if record is not None else None,
        "model_state_sha256": state_dict_sha256(child),
    }
    return child, new_optimizer, event


def _empty_eval_cost():
    return {
        "wall_seconds": 0.0,
        "generated_tokens": 0,
        "processed_tokens": 0,
        "context_pair_units": 0,
        "forward_calls": 0,
        "estimated_flops": 0.0,
    }


def _add_eval_cost(target: dict[str, Any], evaluation: dict[str, Any]):
    for key in ("generated_tokens", "processed_tokens", "context_pair_units",
                "forward_calls"):
        target[key] += int(evaluation.get(key, 0))
    target["wall_seconds"] += float(evaluation.get("wall_seconds", 0.0))
    target["estimated_flops"] += float(evaluation.get("estimated_flops", 0.0))


def _final_evaluate_model(model, data: M41Data, protocol: M41Protocol, device):
    device_obj = _resolve_device(device if isinstance(device, str) else str(device))
    final_dev = evaluate_split_exact(
        model, data.tokenizer, data, "development", protocol)
    final_audit = evaluate_split_exact(
        model, data.tokenizer, data, "audit", protocol)
    final_final = evaluate_split_exact(
        model, data.tokenizer, data, "final", protocol)
    train_exact = evaluate_split_exact(
        model, data.tokenizer, data, "train", protocol,
        max_examples_per_level=min(4, protocol.train_examples_per_level))
    final_dev_loss = evaluate_split_loss(
        model, data.encoded["development"], device=device_obj)
    final_audit_loss = evaluate_split_loss(
        model, data.encoded["audit"], device=device_obj)
    final_final_loss = evaluate_split_loss(
        model, data.encoded["final"], device=device_obj)
    train_loss = evaluate_split_loss(model, data.encoded["train"], device=device_obj)
    cost = _empty_eval_cost()
    for evaluation in (final_dev, final_audit, final_final, train_exact,
                       final_dev_loss, final_audit_loss, final_final_loss, train_loss):
        _add_eval_cost(cost, evaluation)
    return {
        "development": final_dev,
        "audit": final_audit,
        "final": final_final,
        "train": train_exact,
        "losses": {
            "train": train_loss,
            "development": final_dev_loss,
            "audit": final_audit_loss,
            "final": final_final_loss,
        },
        "cost": cost,
    }


def _attach_final_evaluation(result: dict[str, Any], final_eval: dict[str, Any],
                             protocol: M41Protocol, final_params: int):
    final_dev = final_eval["development"]
    final_audit = final_eval["audit"]
    final_final = final_eval["final"]
    train_exact = final_eval["train"]
    losses = final_eval["losses"]
    mastery_events = result["mastery_events"]
    mastered = [(event["family"], event["level"])
                for event in mastery_events.values()]
    retention = {}
    for split_name, evaluation in (("development", final_dev),
                                   ("audit", final_audit),
                                   ("final", final_final)):
        if not mastered:
            retention[split_name] = None
            continue
        retained = sum(
            evaluation["accuracy_by_family_level"][family][level]
            >= protocol.mastery_threshold for family, level in mastered)
        retention[split_name] = retained / len(mastered)
    generalization_gaps = {
        "train_minus_development_accuracy": (
            train_exact["overall_accuracy"] - final_dev["overall_accuracy"]),
        "development_minus_audit_accuracy": (
            final_dev["overall_accuracy"] - final_audit["overall_accuracy"]),
        "development_minus_final_accuracy": (
            final_dev["overall_accuracy"] - final_final["overall_accuracy"]),
        "development_minus_audit_loss": (
            losses["development"]["loss"] - losses["audit"]["loss"]),
    }
    param_millions = max(final_params / 1_000_000, 1e-9)
    parameter_efficiency = {
        "final_params": final_params,
        "mastered_family_levels": len(mastered),
        "mastered_levels_per_million_parameters": len(mastered) / param_millions,
        "audit_accuracy_per_million_parameters": (
            final_audit["overall_accuracy"] / param_millions),
        "development_accuracy_per_million_parameters": (
            final_dev["overall_accuracy"] / param_millions),
    }
    result.update({
        "final_params": final_params,
        "development_final": final_dev,
        "audit_final": final_audit,
        "final_final": final_final,
        "train_evaluation": train_exact,
        "losses": losses,
        "retention": retention,
        "generalization_gaps": generalization_gaps,
        "parameter_efficiency": parameter_efficiency,
        "finalized": True,
    })
    return result


def _build_costs(training_cost, selection_cost, final_cost):
    total = {
        "wall_seconds": (
            training_cost["wall_seconds"] + selection_cost["wall_seconds"]
            + final_cost["wall_seconds"]),
        "input_tokens": training_cost["input_tokens"],
        "selection_generated_tokens": selection_cost["generated_tokens"],
        "selection_processed_tokens": selection_cost["processed_tokens"],
        "final_generated_tokens": final_cost["generated_tokens"],
        "final_processed_tokens": final_cost["processed_tokens"],
        "evaluation_tokens": (
            selection_cost["processed_tokens"] + final_cost["generated_tokens"]
            + final_cost["processed_tokens"]),
        "parameter_tokens": training_cost["parameter_tokens"],
        "estimated_flops": (
            training_cost["estimated_flops"] + selection_cost["estimated_flops"]
            + final_cost["estimated_flops"]),
        "peak_device_memory_mb": max(
            training_cost.get("peak_device_memory_mb", 0.0),
            final_cost.get("peak_device_memory_mb", 0.0)),
        "process_memory_mb": max(
            training_cost.get("process_memory_mb") or 0.0,
            final_cost.get("process_memory_mb") or 0.0),
    }
    return {
        "training": training_cost,
        "selection_evaluation": selection_cost,
        "final_evaluation": final_cost,
        "total": total,
        # Backward-compatible flat fields used by existing reports/tests.
        "wall_seconds": total["wall_seconds"],
        "input_tokens": total["input_tokens"],
        "parameter_tokens": total["parameter_tokens"],
        "estimated_flops": total["estimated_flops"],
        "peak_device_memory_mb": total["peak_device_memory_mb"],
        "process_memory_mb": total["process_memory_mb"],
    }


def run_m41_arm(protocol: M41Protocol, data: M41Data, seed: int, arm: str, device,
                *, final_split_evaluation: bool = True,
                save_checkpoint_path: str | Path | None = None):
    device_obj = _resolve_device(device if isinstance(device, str) else str(device))
    model = create_m41_initial_model(arm, protocol, data, seed, device_obj)
    set_seed(seed)
    optimizer = create_adamw_optimizer(
        model, lr=protocol.learning_rate, weight_decay=protocol.weight_decay)
    scheduler = GlobalStepScheduler(
        total_steps=protocol.max_steps, lr=protocol.learning_rate,
        warmup_steps=protocol.warmup_steps, min_lr=protocol.min_lr)
    rng = random.Random(seed * 1000003 + 17)
    active_levels = {family: 1 for family in TASK_FAMILIES}
    mastery_events: dict[str, dict[str, Any]] = {}
    compute_to_mastery: dict[str, dict[str, Any]] = {
        family: {str(level): None for level in range(1, protocol.max_difficulty + 1)}
        for family in TASK_FAMILIES
    }
    history: list[dict[str, Any]] = []
    growth_events: list[dict[str, Any]] = []
    progression_events: list[dict[str, Any]] = []
    plateau_count = 0
    best_score = -1.0
    best_loss = float("inf")
    growth_count = 0
    step = 0
    tokens = 0
    parameter_tokens = 0.0
    estimated_flops = 0.0
    start_wall = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    grad_interval = {"norm_sum": 0.0, "norm_max": 0.0, "count": 0, "zero_total": 0,
                     "nonfinite": 0, "node_sum": defaultdict(float), "node_steps": 0}
    stop_reason = None
    selection_eval_cost = _empty_eval_cost()

    def reset_grad_interval():
        nonlocal grad_interval
        grad_interval = {"norm_sum": 0.0, "norm_max": 0.0, "count": 0,
                         "zero_total": 0, "nonfinite": 0,
                         "node_sum": defaultdict(float), "node_steps": 0}

    def do_evaluation(phase: str):
        nonlocal best_score, best_loss, plateau_count
        dev_exact = evaluate_split_exact(
            model, data.tokenizer, data, "development", protocol,
            active_levels=active_levels)
        dev_loss = evaluate_split_loss(
            model, {f: {lvl: data.encoded["development"][f][lvl]
                        for lvl in dev_exact["accuracy_by_family_level"][f]}
                     for f in TASK_FAMILIES}, device=device_obj)
        _add_eval_cost(selection_eval_cost, dev_exact)
        _add_eval_cost(selection_eval_cost, dev_loss)
        current_accuracies = [
            dev_exact["accuracy_by_family_level"][family][active_levels[family]]
            for family in TASK_FAMILIES
        ]
        score = sum(current_accuracies) / len(current_accuracies)
        improved = (
            score > best_score + protocol.plateau_min_improvement
            or dev_loss["loss"] < best_loss * (1.0 - protocol.plateau_min_improvement))
        if improved:
            best_score = max(best_score, score)
            best_loss = min(best_loss, dev_loss["loss"])
            plateau_count = 0
        else:
            plateau_count += 1

        # Mastery progression uses development data only.
        for family in TASK_FAMILIES:
            level = active_levels[family]
            accuracy = dev_exact["accuracy_by_family_level"][family][level]
            if accuracy >= protocol.mastery_threshold:
                key = f"{family}_d{level}"
                if key not in mastery_events:
                    mastery_events[key] = {
                        "family": family, "level": level, "step": step,
                        "tokens": tokens, "parameter_tokens": parameter_tokens,
                        "estimated_flops": estimated_flops,
                        "params": model.param_count(),
                        "accuracy": accuracy,
                    }
                    compute_to_mastery[family][str(level)] = {
                        "step": step, "tokens": tokens,
                        "parameter_tokens": parameter_tokens,
                        "estimated_flops": estimated_flops,
                        "params": model.param_count(),
                    }
                if level < protocol.max_difficulty:
                    previous_ok = all(
                        dev_exact["accuracy_by_family_level"][family][prior]
                        >= protocol.retention_floor
                        for prior in range(1, level + 1))
                    if previous_ok:
                        active_levels[family] = level + 1
                        progression_events.append({
                            "step": step, "family": family,
                            "from_level": level, "to_level": level + 1,
                            "accuracy": accuracy,
                        })
        interval_steps = max(grad_interval["count"], 1)
        gradient_summary = {
            "mean_global_norm": grad_interval["norm_sum"] / interval_steps,
            "max_global_norm": grad_interval["norm_max"],
            "zero_grad_fraction": grad_interval["zero_total"]
            / max(grad_interval["count"] * max(1, sum(1 for _ in model.parameters())), 1),
            "nonfinite_count": grad_interval["nonfinite"],
            "mean_node_grad_norms": {
                key: value / max(grad_interval["node_steps"], 1)
                for key, value in grad_interval["node_sum"].items()
            },
        }
        entry = {
            "phase": phase,
            "step": step,
            "tokens": tokens,
            "parameter_tokens": parameter_tokens,
            "estimated_flops": estimated_flops,
            "params": model.param_count(),
            "num_layers": model.config.num_layers,
            "active_levels": dict(active_levels),
            "development_loss": dev_loss["loss"],
            "development_token_accuracy": dev_loss["token_accuracy"],
            "development_overall_accuracy": dev_exact["overall_accuracy"],
            "development_accuracy_by_family_level": dev_exact["accuracy_by_family_level"],
            "development_counts": dev_exact["counts_by_family_level"],
            "current_level_mean_accuracy": score,
            "plateau_count": plateau_count,
            "gradient_stats": gradient_summary,
        }
        history.append(entry)
        reset_grad_interval()
        return dev_exact, dev_loss

    do_evaluation("initial")
    model.train()
    budget = protocol.budget
    while step < protocol.max_steps:
        _set_lr(optimizer, scheduler.lr_at(step))
        x, y = _sample_batch(data, protocol, active_levels, rng, device_obj)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite M4.1 training loss")
        loss.backward()
        grad = _gradient_snapshot(model)
        if grad["nonfinite_count"]:
            raise RuntimeError("Non-finite M4.1 gradient")
        grad_interval["norm_sum"] += grad["global_norm"]
        grad_interval["norm_max"] = max(grad_interval["norm_max"], grad["global_norm"])
        grad_interval["count"] += 1
        grad_interval["zero_total"] += int(
            round(grad["zero_grad_fraction"] * max(
                1, sum(1 for p in model.parameters() if p.grad is not None))))
        grad_interval["nonfinite"] += grad["nonfinite_count"]
        grad_interval["node_steps"] += 1
        for node_id, value in grad["node_norms"].items():
            grad_interval["node_sum"][node_id] += value
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        input_tokens = int(x.numel())
        context_pair_units = int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1])
        tokens += input_tokens
        parameter_tokens += float(model.param_count()) * input_tokens
        estimated_flops += training_flops_proxy(
            model, input_tokens, context_pair_units)
        step += 1
        budget_reached = (
            (budget.max_parameter_tokens is not None
             and parameter_tokens >= budget.max_parameter_tokens)
            or (budget.max_estimated_flops is not None
                and estimated_flops >= budget.max_estimated_flops)
            or (budget.max_wall_seconds is not None
                and time.perf_counter() - start_wall >= budget.max_wall_seconds))
        should_eval = (
            step % protocol.eval_every == 0
            or step in protocol.scheduled_growth_steps
            or step >= protocol.max_steps
            or budget_reached)
        if should_eval:
            do_evaluation("progress")
            if not budget_reached and step < protocol.max_steps:
                # Node stats from the just-recorded evaluation interval.
                node_means = history[-1]["gradient_stats"]["mean_node_grad_norms"]
                if arm in ("scheduled_graph", "scheduled_conventional"):
                    if (step in protocol.scheduled_growth_steps
                            and growth_count < protocol.max_growth_events):
                        model, optimizer, event = _apply_growth(
                            arm, model, optimizer, protocol, seed, step,
                            node_means, growth_count)
                        growth_events.append(event)
                        growth_count += 1
                elif arm == "fixed_migration":
                    if step in protocol.scheduled_growth_steps:
                        new_opt, migration = rebuild_adamw_optimizer(
                            model, optimizer, model, reset=False)
                        optimizer = new_opt
                        growth_events.append({
                            "step": step, "operation": "optimizer_rebuild_migrate",
                            "reason": "scheduled_control",
                            "params_before": model.param_count(),
                            "params_after": model.param_count(),
                            "parameter_delta": 0,
                            "optimizer_migration": migration.to_dict(),
                            "graph_sha256": None,
                            "morphism_sha256": None,
                            "model_state_sha256": state_dict_sha256(model),
                        })
                elif arm in ("plateau_graph", "targeted_adapter_graph"):
                    if (plateau_count >= protocol.plateau_patience
                            and growth_count < protocol.max_growth_events):
                        model, optimizer, event = _apply_growth(
                            arm, model, optimizer, protocol, seed, step,
                            node_means, growth_count)
                        growth_events.append(event)
                        growth_count += 1
                        plateau_count = 0
            if budget_reached:
                stop_reason = "budget"
                break
        if step >= protocol.max_steps:
            stop_reason = "max_steps"
            break
        model.train()

    if not history or history[-1]["step"] != step:
        do_evaluation("final")
    checkpoint_record = None
    if save_checkpoint_path is not None:
        checkpoint_record = save_m41_checkpoint(
            model, Path(save_checkpoint_path), protocol, data, seed, arm)
    wall_seconds = time.perf_counter() - start_wall
    peak_device = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                   if torch.cuda.is_available() else 0.0)
    rss = process_rss_mb()
    training_cost = {
        "wall_seconds": wall_seconds,
        "input_tokens": tokens,
        "parameter_tokens": parameter_tokens,
        "estimated_flops": estimated_flops,
        "peak_device_memory_mb": peak_device,
        "process_memory_mb": rss,
        "budget": protocol.budget.to_dict(),
        "within_parameter_token_budget": (
            protocol.budget.max_parameter_tokens is None
            or parameter_tokens <= protocol.budget.max_parameter_tokens),
        "within_estimated_flops_budget": (
            protocol.budget.max_estimated_flops is None
            or estimated_flops <= protocol.budget.max_estimated_flops),
    }
    result = {
        "schema_version": M41_RESULT_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "seed": int(seed),
        "arm": arm,
        "arm_definition": M41_ARM_DEFINITIONS[arm],
        "model_type": "graph" if hasattr(model, "graph") else "transformer",
        "final_params": model.param_count(),
        "steps": step,
        "stop_reason": stop_reason or "completed",
        "history": history,
        "growth_events": growth_events,
        "progression_events": progression_events,
        "mastery_events": mastery_events,
        "compute_to_mastery": compute_to_mastery,
        "finalized": False,
        "checkpoint": checkpoint_record,
    }
    if final_split_evaluation:
        final_eval = _final_evaluate_model(model, data, protocol, device_obj)
        result["costs"] = _build_costs(
            training_cost, selection_eval_cost, final_eval["cost"])
        _attach_final_evaluation(result, final_eval, protocol, model.param_count())
    else:
        result["costs"] = _build_costs(
            training_cost, selection_eval_cost, _empty_eval_cost())
    return result


def save_m41_checkpoint(model, path_dir: str | Path, protocol: M41Protocol,
                        data: M41Data, seed: int, arm: str) -> dict[str, Any]:
    path_dir = Path(path_dir)
    path_dir.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "graph"):
        manifest = save_model_artifact(
            model, path_dir, tokenizer_sha256=data.tokenizer_sha256,
            seed=seed, implementation_commit=detect_implementation_commit(),
            metrics={"phase": "m41_frozen", "protocol_sha256": protocol.protocol_sha256,
                     "seed": seed, "arm": arm})
        return {
            "model_type": "graph",
            "path": str(path_dir),
            "version_id": manifest["version_id"],
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": manifest["tensor_sha256"],
            "graph_sha256": manifest["graph_sha256"],
        }
    path_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = path_dir / "model.pt"
    payload = {
        "model_type": "tiny",
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "tokenizer_sha256": data.tokenizer_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "seed": seed,
        "arm": arm,
        "state_sha256": state_dict_sha256(model),
    }
    _atomic_write(checkpoint_path, lambda tmp: torch.save(payload, tmp))
    return {
        "model_type": "tiny",
        "path": str(checkpoint_path),
        "file_sha256": _sha256_file(checkpoint_path),
        "state_sha256": payload["state_sha256"],
    }


def load_m41_checkpoint(record: dict[str, Any], protocol: M41Protocol,
                        data: M41Data, device):
    device_obj = _resolve_device(device if isinstance(device, str) else str(device))
    if record["model_type"] == "graph":
        model, manifest = load_artifact(
            Path(record["path"]), device=str(device_obj))
        if manifest["manifest_sha256"] != record["manifest_sha256"]:
            raise ValueError("M4.1 graph checkpoint manifest hash mismatch")
        return model
    path = Path(record["path"])
    if _sha256_file(path) != record["file_sha256"]:
        raise ValueError("M4.1 tiny checkpoint file hash mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("protocol_sha256") != protocol.protocol_sha256:
        raise ValueError("M4.1 checkpoint protocol hash mismatch")
    if payload.get("tokenizer_sha256") != data.tokenizer_sha256:
        raise ValueError("M4.1 checkpoint tokenizer hash mismatch")
    with preserve_rng_state():
        model = TinyCodeModel(ModelConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        model.head.weight = model.tok_emb.weight
        model.to(device_obj)
    if state_dict_sha256(model) != payload["state_sha256"]:
        raise ValueError("M4.1 checkpoint state hash mismatch")
    return model


def initialize_m41_workspace(workspace: str | Path, **settings: Any) -> dict[str, Any]:
    workspace = Path(workspace)
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"Workspace must be fresh: {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)
    protocol = create_m41_protocol(**settings)
    data = build_m41_data(protocol)
    save_m41_protocol(protocol, workspace / "protocol.json")
    data.tokenizer.save(workspace / "tokenizer.json")
    init = {
        "schema_version": "adaptive-neural-graph-m4.1-workspace-v1",
        "protocol_sha256": protocol.protocol_sha256,
        "data_fingerprints": protocol.data_fingerprints_dict(),
        "seeds": list(protocol.seeds),
        "arms": list(M41_ARMS),
        "environment": {
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "device": protocol.device,
        },
    }
    init["manifest_sha256"] = compute_manifest_sha256(init)
    _atomic_write_json(workspace / "init.json", init)
    return init


def load_m41_workspace(workspace: str | Path):
    from seedcode.datasets.tokenizer import CharTokenizer
    workspace = Path(workspace)
    protocol = load_m41_protocol(workspace / "protocol.json")
    init_path = workspace / "init.json"
    init = json.loads(init_path.read_text(encoding="utf-8"))
    if compute_manifest_sha256(init) != init.get("manifest_sha256"):
        raise ValueError("M4.1 workspace init manifest hash mismatch")
    if init.get("protocol_sha256") != protocol.protocol_sha256:
        raise ValueError("M4.1 workspace protocol hash mismatch")
    data = build_m41_data(protocol)
    saved_tokenizer = CharTokenizer.load(workspace / "tokenizer.json")
    if saved_tokenizer.char2idx != data.tokenizer.char2idx:
        raise ValueError("M4.1 workspace tokenizer mismatch")
    return protocol, data


def run_m41_workspace(workspace: str | Path, *, device: str | None = None):
    workspace = Path(workspace)
    protocol, data = load_m41_workspace(workspace)
    sensor_arm_results = []
    protocol_bytes = (workspace / "protocol.json").read_bytes()
    for seed in protocol.seeds:
        for arm in M41_ARMS:
            arm_dir = workspace / "runs" / f"seed-{seed}" / f"arm-{arm}"
            arm_dir.mkdir(parents=True, exist_ok=True)
            result = run_m41_arm(
                protocol, data, seed, arm, device or protocol.device,
                final_split_evaluation=False,
                save_checkpoint_path=arm_dir / "model")
            result["finalized"] = False
            _atomic_write_json(arm_dir / "result.json", result)
            sensor_arm_results.append(result)
    if (workspace / "protocol.json").read_bytes() != protocol_bytes:
        raise ValueError("Frozen M4.1 protocol changed during training")
    freeze_payload = {
        "schema_version": "adaptive-neural-graph-m4.1-freeze-v1",
        "protocol_sha256": protocol.protocol_sha256,
        "frozen_before_audit": True,
        "runs": [{
            "seed": result["seed"],
            "arm": result["arm"],
            "checkpoint": result["checkpoint"],
            "final_params": result["final_params"],
            "steps": result["steps"],
            "stop_reason": result["stop_reason"],
            "training_parameter_tokens": result["costs"]["training"]["parameter_tokens"],
            "training_estimated_flops": result["costs"]["training"]["estimated_flops"],
        } for result in sensor_arm_results],
    }
    freeze_payload["manifest_sha256"] = compute_manifest_sha256(freeze_payload)
    _atomic_write_json(workspace / "training_frozen.json", freeze_payload)
    for result in sensor_arm_results:
        seed = result["seed"]
        arm = result["arm"]
        arm_dir = workspace / "runs" / f"seed-{seed}" / f"arm-{arm}"
        model = load_m41_checkpoint(result["checkpoint"], protocol, data, device or protocol.device)
        final_eval = _final_evaluate_model(model, data, protocol, device or protocol.device)
        final_cost = final_eval["cost"]
        final_cost["peak_device_memory_mb"] = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if torch.cuda.is_available() else 0.0)
        final_cost["process_memory_mb"] = process_rss_mb() or 0.0
        costs = _build_costs(
            result["costs"]["training"],
            result["costs"]["selection_evaluation"],
            final_cost)
        result["costs"] = costs
        _attach_final_evaluation(result, final_eval, protocol, result["final_params"])
        result["finalized"] = True
        _atomic_write_json(arm_dir / "result.json", result)
    report = build_m41_report(protocol, sensor_arm_results)
    _atomic_write_json(workspace / "report.json", report)
    _atomic_write_json(workspace / "results.json", report)
    return report


def run_m41_experiment(protocol: M41Protocol, *, device: str | None = None):
    data = build_m41_data(protocol)
    results = []
    for seed in protocol.seeds:
        for arm in M41_ARMS:
            results.append(run_m41_arm(
                protocol, data, seed, arm, device or protocol.device))
    return build_m41_report(protocol, results)


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _paired(values_by_seed: dict[int, dict[str, float | None]], baseline: str,
            compare: str):
    per_seed = {}
    gains = []
    for seed in sorted(values_by_seed):
        b = values_by_seed[seed].get(baseline)
        c = values_by_seed[seed].get(compare)
        if b is None or c is None:
            continue
        diff = c - b
        per_seed[str(seed)] = {"baseline": b, "compare": c, "difference": diff}
        gains.append(diff)
    return {"baseline_arm": baseline, "compare_arm": compare,
            "per_seed": per_seed, "mean_difference": _mean(gains),
            "min_difference": min(gains) if gains else None,
            "max_difference": max(gains) if gains else None}


def build_m41_report(protocol: M41Protocol, results: list[dict[str, Any]]):
    per_seed: dict[str, dict[str, Any]] = {}
    compact: dict[int, dict[str, dict[str, Any]]] = {seed: {} for seed in protocol.seeds}
    for result in results:
        seed = result["seed"]
        arm = result["arm"]
        mastered = len(result["mastery_events"])
        compact_entry = {
            "steps": result["steps"],
            "stop_reason": result["stop_reason"],
            "final_params": result["final_params"],
            "growth_events": len(result["growth_events"]),
            "mastered_family_levels": mastered,
            "development_accuracy": result["development_final"]["overall_accuracy"],
            "audit_accuracy": result["audit_final"]["overall_accuracy"],
            "final_accuracy": result["final_final"]["overall_accuracy"],
            "train_accuracy": result["train_evaluation"]["overall_accuracy"],
            "development_loss": result["losses"]["development"]["loss"],
            "audit_loss": result["losses"]["audit"]["loss"],
            "final_loss": result["losses"]["final"]["loss"],
            "retention": result["retention"],
            "parameter_efficiency": result["parameter_efficiency"],
            "generalization_gaps": result["generalization_gaps"],
            "costs": result["costs"],
            "development_accuracy_by_family_level":
                result["development_final"]["accuracy_by_family_level"],
            "audit_accuracy_by_family_level":
                result["audit_final"]["accuracy_by_family_level"],
            "failure_examples": result["development_final"]["failure_examples"],
        }
        compact[seed][arm] = compact_entry
        per_seed.setdefault(str(seed), {})[arm] = compact_entry

    aggregate = {}
    for arm in M41_ARMS:
        entries = [compact[seed][arm] for seed in protocol.seeds]
        aggregate[arm] = {
            "arm_definition": M41_ARM_DEFINITIONS[arm],
            "mean_mastered_family_levels": _mean(
                entry["mastered_family_levels"] for entry in entries),
            "mean_development_accuracy": _mean(
                entry["development_accuracy"] for entry in entries),
            "mean_audit_accuracy": _mean(entry["audit_accuracy"] for entry in entries),
            "mean_final_accuracy": _mean(entry["final_accuracy"] for entry in entries),
            "mean_development_loss": _mean(
                entry["development_loss"] for entry in entries),
            "mean_audit_loss": _mean(entry["audit_loss"] for entry in entries),
            "mean_retention": {
                split: _mean(entry["retention"][split] for entry in entries)
                for split in ("development", "audit", "final")
            },
            "retention_defined_seeds": {
                split: sum(entry["retention"][split] is not None for entry in entries)
                for split in ("development", "audit", "final")
            },
            "mean_parameter_tokens": _mean(
                entry["costs"]["parameter_tokens"] for entry in entries),
            "mean_estimated_flops": _mean(
                entry["costs"]["estimated_flops"] for entry in entries),
            "mean_wall_seconds": _mean(entry["costs"]["wall_seconds"] for entry in entries),
            "mean_peak_device_memory_mb": _mean(
                entry["costs"]["peak_device_memory_mb"] for entry in entries),
            "mean_development_accuracy_by_family_level": {
                family: {
                    str(level): _mean(
                        entry["development_accuracy_by_family_level"][family][level]
                        for entry in entries)
                    for level in range(1, protocol.max_difficulty + 1)
                } for family in TASK_FAMILIES
            },
            "mean_audit_accuracy_by_family_level": {
                family: {
                    str(level): _mean(
                        entry["audit_accuracy_by_family_level"][family][level]
                        for entry in entries)
                    for level in range(1, protocol.max_difficulty + 1)
                } for family in TASK_FAMILIES
            },
        }

    def metric_map(key_fn):
        return {
            seed: {arm: key_fn(compact[seed][arm]) for arm in M41_ARMS}
            for seed in protocol.seeds
        }

    dev_acc = metric_map(lambda e: e["development_accuracy"])
    audit_acc = metric_map(lambda e: e["audit_accuracy"])
    final_acc = metric_map(lambda e: e["final_accuracy"])
    dev_loss = metric_map(lambda e: e["development_loss"])
    mastered_count = metric_map(lambda e: float(e["mastered_family_levels"]))
    comparisons = {
        "optimizer_migration_effect_fixed_migration_vs_fixed_arch": {
            "development_accuracy": _paired(dev_acc, "fixed_arch", "fixed_migration"),
            "audit_accuracy": _paired(audit_acc, "fixed_arch", "fixed_migration"),
            "development_loss": _paired(dev_loss, "fixed_arch", "fixed_migration"),
        },
        "structural_growth_effect_scheduled_graph_vs_fixed_migration": {
            "development_accuracy": _paired(dev_acc, "fixed_migration", "scheduled_graph"),
            "audit_accuracy": _paired(audit_acc, "fixed_migration", "scheduled_graph"),
            "mastered_levels": _paired(mastered_count, "fixed_migration", "scheduled_graph"),
        },
        "graph_representation_effect_scheduled_graph_vs_conventional": {
            "development_accuracy": _paired(
                dev_acc, "scheduled_conventional", "scheduled_graph"),
            "audit_accuracy": _paired(
                audit_acc, "scheduled_conventional", "scheduled_graph"),
            "development_loss": _paired(
                dev_loss, "scheduled_conventional", "scheduled_graph"),
        },
        "plateau_growth_vs_fixed_migration": {
            "development_accuracy": _paired(dev_acc, "fixed_migration", "plateau_graph"),
            "audit_accuracy": _paired(audit_acc, "fixed_migration", "plateau_graph"),
        },
        "targeted_adapter_vs_fixed_migration": {
            "development_accuracy": _paired(
                dev_acc, "fixed_migration", "targeted_adapter_graph"),
            "audit_accuracy": _paired(
                audit_acc, "fixed_migration", "targeted_adapter_graph"),
        },
    }

    fixed_results = [result for result in results if result["arm"] == "fixed_arch"]
    fixed_mastered = {
        str(result["seed"]): len(result["mastery_events"]) for result in fixed_results
    }
    fixed_mastery_defined = any(count > 0 for count in fixed_mastered.values())
    all_levels = len(TASK_FAMILIES) * protocol.max_difficulty
    calibration = {
        "fixed_arch_mastered_levels_by_seed": fixed_mastered,
        "fixed_arch_full_mastery_achieved": any(
            count == all_levels for count in fixed_mastered.values()),
        "fixed_arch_any_mastery_achieved": fixed_mastery_defined,
        "conclusion": (
            "fixed small transformer achieved full mastery on at least one seed"
            if any(count == all_levels for count in fixed_mastered.values())
            else "fixed small transformer achieved partial mastery on at least one seed"
            if fixed_mastery_defined
            else "fixed small transformer did not achieve functional mastery; "
                 "growth comparisons are inconclusive/negative and diagnostic bottlenecks are primary evidence"),
        "fixed_arch_diagnostic_summary": [
            {
                "seed": result["seed"],
                "development_accuracy_by_family_level":
                    result["development_final"]["accuracy_by_family_level"],
                "failure_examples": result["development_final"]["failure_examples"],
                "gradient_stats_last":
                    result["history"][-1]["gradient_stats"] if result["history"] else None,
                "train_vs_development_gap":
                    result["generalization_gaps"]["train_minus_development_accuracy"],
            } for result in fixed_results
        ],
    }
    report = {
        "schema_version": M41_REPORT_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "protocol": protocol.to_dict(),
        "arms": {arm: M41_ARM_DEFINITIONS[arm] for arm in M41_ARMS},
        "results": results,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "comparisons": comparisons,
        "calibration": calibration,
        "notes": [
            "M4.1 uses fresh development/audit/final synthetic tasks; audit/final are never used for progression or growth decisions.",
            "Growth comparisons are exploratory small-n; negative results and undefined retention are preserved.",
            "Optimizer migration effect is isolated by fixed_migration vs fixed_arch; structural growth effect by scheduled_graph vs fixed_migration; graph representation by scheduled_graph vs scheduled_conventional.",
            "No full M4.1 experiment is executed during implementation.",
        ],
    }
    return report


def save_m41_report(report: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
