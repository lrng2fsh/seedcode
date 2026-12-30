"""M4.3 development pilot runner and frozen confirmation protocol builder."""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from seedcode.experiments.adaptive_graph.m41.protocol import (
    M41Protocol, create_m41_protocol,
)
from seedcode.experiments.adaptive_graph.m41.runner import (
    _add_eval_cost, _build_costs, _empty_eval_cost,
)
from seedcode.experiments.adaptive_graph.m42.runner import make_model, pilot_protocol_settings
from seedcode.experiments.adaptive_graph.m43.benchmark import (
    M43Task, M43TaskSet, baseline_predictions, build_task_set, verify_solvers,
)
from seedcode.experiments.adaptive_graph.m43.representations import (
    VIEWS, ActionGrammarView, M43Encoded, SequenceView,
)
from seedcode.neural_graph.budgets import process_rss_mb, training_flops_proxy
from seedcode.neural_graph.interval_trainer import GlobalStepScheduler, _resolve_device
from seedcode.neural_graph.persistence import _atomic_write, _atomic_write_json, compute_manifest_sha256
from seedcode.training.trainer import set_seed

M43_SCHEMA_VERSION = "adaptive-neural-graph-m4.3-result-v1"


@dataclass
class M43ViewData:
    tokenizer: Any
    tokenizer_sha256: str


def tokenizer_digest(tokenizer) -> str:
    if hasattr(tokenizer, "char2idx"):
        payload = {"char2idx": tokenizer.char2idx, "unk_id": tokenizer.unk_id}
    else:
        payload = {"vocab": list(tokenizer.vocab)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def save_view_checkpoint(model, path: Path, protocol: M41Protocol,
                         view_data: M43ViewData, seed: int, view_name: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_path = path / "model.pt"
    payload = {
        "model_type": "tiny",
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "tokenizer_sha256": view_data.tokenizer_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "seed": seed,
        "view": view_name,
    }
    _atomic_write(file_path, lambda tmp: torch.save(payload, tmp))
    return {"path": str(file_path), "file_sha256": hashlib.sha256(file_path.read_bytes()).hexdigest()}


def flatten_tasks(task_set_entries: dict[str, tuple[M43Task, ...]],
                  keys: list[str] | None = None) -> list[M43Task]:
    selected = keys if keys is not None else list(task_set_entries)
    return [task for key in selected for task in task_set_entries[key]]


def encode_view_tasks(view, tasks: list[M43Task], context_length: int) -> list[M43Encoded]:
    return view.encode_examples(tasks, context_length)


def train_view_pilot(protocol: M41Protocol, task_set: M43TaskSet, view_name: str,
                     *, steps: int = 1000, seed: int = 52, device: str = "cuda",
                     eval_steps: list[int] | None = None, batch_size: int = 16,
                     max_parameter_tokens: float = 350_000_000_000.0,
                     checkpoint_dir: str | Path | None = None) -> dict[str, Any]:
    view_cls = VIEWS[view_name]
    view = view_cls(task_set.train_text)
    if isinstance(view, ActionGrammarView):
        view_data = M43ViewData(view.tokenizer, tokenizer_digest(view.tokenizer))
    else:
        view_data = M43ViewData(view.tokenizer, tokenizer_digest(view.tokenizer))
    train_tasks = flatten_tasks(task_set.tasks["train"])
    if view_name.startswith("pattern") or view_name == "pattern_direct":
        train_tasks = [t for t in train_tasks if t.family == "pattern_recognition"]
        dev_tasks = [t for items in task_set.tasks["development"].values()
                     for t in items if t.family == "pattern_recognition"]
    else:
        train_tasks = [t for t in train_tasks if t.family == "sequence_prediction"]
        dev_tasks = [t for items in task_set.tasks["development"].values()
                     for t in items if t.family == "sequence_prediction"]
    train_examples = encode_view_tasks(view, train_tasks, protocol.context_length)
    dev_examples = encode_view_tasks(view, dev_tasks, protocol.context_length)
    if protocol is None:  # pragma: no cover
        raise ValueError("Protocol required")
    device_obj = _resolve_device(device)
    model = make_model(protocol, view_data, "117k", seed, device_obj)
    lr = protocol.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=protocol.weight_decay)
    scheduler = GlobalStepScheduler(
        total_steps=steps, lr=lr, warmup_steps=protocol.warmup_steps,
        min_lr=protocol.min_lr)
    rng = random.Random(seed * 1000003 + 43)
    eval_set = sorted(set(eval_steps or [steps]))
    history = []
    token_count = 0
    parameter_tokens = 0.0
    training_flops = 0.0
    selection_cost = _empty_eval_cost()
    start_wall = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    executed_steps = 0
    stop_reason = "step_cap"
    for step in range(1, steps + 1):
        if step > 1 and parameter_tokens >= max_parameter_tokens:
            stop_reason = "parameter_token_budget"
            break
        for group in optimizer.param_groups:
            group["lr"] = scheduler.lr_at(step - 1)
        indices = [rng.randrange(len(train_examples)) for _ in range(batch_size)]
        x = torch.stack([train_examples[i].x for i in indices]).to(device_obj)
        y = torch.stack([train_examples[i].y for i in indices]).to(device_obj)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite M4.3 training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        executed_steps = step
        token_count += int(x.numel())
        parameter_tokens += float(model.param_count()) * int(x.numel())
        context_pairs = int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1])
        training_flops += training_flops_proxy(model, int(x.numel()), context_pairs)
        if step in eval_set:
            dev_eval = view.evaluate(model, dev_examples, protocol.functional_max_tokens)
            _add_eval_cost(selection_cost, dev_eval)
            history.append({
                "step": step,
                "train_loss": float(loss.detach().cpu()),
                "development_accuracy": dev_eval["accuracy"],
                "neural_only_exact": dev_eval["neural_only_exact"],
                "tool_assisted_accuracy": dev_eval["tool_assisted_accuracy"],
                "by_regime": dev_eval["by_regime"],
                "dev_cost": {k: dev_eval[k] for k in (
                    "generated_tokens", "processed_tokens", "context_pair_units",
                    "forward_calls", "estimated_flops", "wall_seconds")},
            })
    final_dev = view.evaluate(model, dev_examples, protocol.functional_max_tokens)
    _add_eval_cost(selection_cost, final_dev)
    wall_seconds = time.perf_counter() - start_wall
    peak_device = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                   if torch.cuda.is_available() else 0.0)
    training_cost = {
        "wall_seconds": wall_seconds,
        "input_tokens": token_count,
        "parameter_tokens": parameter_tokens,
        "estimated_flops": training_flops,
        "peak_device_memory_mb": peak_device,
        "process_memory_mb": process_rss_mb() or 0.0,
        "budget": protocol.budget.to_dict(),
        "max_parameter_tokens": max_parameter_tokens,
        "stop_reason": stop_reason,
        "steps_completed": executed_steps,
    }
    checkpoint = None
    if checkpoint_dir is not None:
        checkpoint = save_view_checkpoint(
            model, Path(checkpoint_dir) / view_name, protocol, view_data,
            seed, view_name)
    return {
        "schema_version": M43_SCHEMA_VERSION,
        "view": view_name,
        "seed": seed,
        "params": model.param_count(),
        "vocab_size": view_data.tokenizer.vocab_size,
        "tokenizer_sha256": view_data.tokenizer_sha256,
        "steps_requested": steps,
        "steps_completed": executed_steps,
        "batch_size": batch_size,
        "learning_rate": lr,
        "stop_reason": stop_reason,
        "train_examples": len(train_examples),
        "development_examples": len(dev_examples),
        "history": history,
        "development": final_dev,
        "checkpoint": checkpoint,
        "costs": _build_costs(training_cost, selection_cost, _empty_eval_cost()),
    }


def build_pilot_protocol(max_parameter_tokens: float = 400_000_000_000.0) -> M41Protocol:
    settings = pilot_protocol_settings(
        seeds=(52,), data_seed=20290301, development_seed=20290302,
        audit_seed=20290303, final_seed=20290304,
        max_steps=1000, eval_every=500, context_length=192, batch_size=16,
    )
    protocol = create_m41_protocol(**settings)
    return protocol


def run_development_pilots(workspace: str | Path, *, device: str = "cuda",
                           steps: int = 1000,
                           max_parameter_tokens: float = 350_000_000_000.0) -> dict[str, Any]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    counts = {"pattern": 24, "sequence": 16}
    task_set = build_task_set(
        {"train": 20290301, "development": 20290302,
         "audit": 20290303, "final": 20290304}, counts)
    protocol = build_pilot_protocol(max_parameter_tokens)
    solver_report = verify_solvers(task_set.tasks)
    train_tasks = flatten_tasks(task_set.tasks["train"])
    dev_tasks = flatten_tasks(task_set.tasks["development"])
    baselines = baseline_predictions(train_tasks, dev_tasks)
    _atomic_write_json(workspace / "benchmark_verification.json", {
        "schema_version": M43_SCHEMA_VERSION,
        "dataset_sha256": task_set.dataset_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "solver_verification": solver_report,
        "shortcut_baselines_development": baselines,
        "counts_per_regime": counts,
    })
    views = ["pattern_direct", "A_direct_answer", "B_supervised_reasoning",
             "C_v3_structured_actions", "D_v4_plan_skill_selection",
             "numeric_char", "numeric_digit", "numeric_place_value"]
    results = {}
    for index, view_name in enumerate(views):
        actual_view = "A_direct_answer" if view_name == "pattern_direct" else view_name
        view_cls = VIEWS[actual_view]
        view = view_cls(task_set.train_text)
        train_tasks_view = [t for t in train_tasks
                            if (t.family == "pattern_recognition") ==
                            (view_name == "pattern_direct")]
        dev_tasks_view = [t for t in dev_tasks
                          if (t.family == "pattern_recognition") ==
                          (view_name == "pattern_direct")]
        run_protocol = protocol
        if view_name == "pattern_direct":
            # Use the same 117K infrastructure via a tiny adapter on VIEWS-free path.
            train_examples = encode_view_tasks(view, train_tasks_view, protocol.context_length)
            dev_examples = encode_view_tasks(view, dev_tasks_view, protocol.context_length)
            run = _train_preencoded(
                run_protocol, view, view_name, train_examples, dev_examples,
                steps=steps, seed=52, device=device,
                max_parameter_tokens=max_parameter_tokens,
                checkpoint_dir=workspace / "pilots" / view_name)
        else:
            run = train_view_pilot(
                run_protocol, task_set, view_name, steps=steps, seed=52,
                device=device, max_parameter_tokens=max_parameter_tokens,
                checkpoint_dir=workspace / "pilots" / view_name)
        results[view_name] = run
        _atomic_write_json(workspace / "pilots" / f"{view_name}.json", run)
        print(view_name, "dev", round(run["development"]["accuracy"], 4),
              "neural_only", round(run["development"]["neural_only_exact"], 4),
              "tool", round(run["development"]["tool_assisted_accuracy"], 4),
              "steps", run["steps_completed"], "reason", run["stop_reason"])
    # Development-only selection: highest development exact answer accuracy.
    selected_view = max(results, key=lambda name: results[name]["development"]["accuracy"])
    summary = {
        "schema_version": M43_SCHEMA_VERSION,
        "dataset_sha256": task_set.dataset_sha256,
        "protocol_sha256": protocol.protocol_sha256,
        "selected_view_from_development": selected_view,
        "selection_metric": "development_accuracy",
        "views": {name: {
            "dev_accuracy": run["development"]["accuracy"],
            "dev_neural_only_exact": run["development"]["neural_only_exact"],
            "dev_tool_assisted_accuracy": run["development"]["tool_assisted_accuracy"],
            "params": run["params"], "steps_completed": run["steps_completed"],
            "stop_reason": run["stop_reason"],
            "by_regime": run["development"]["by_regime"],
            "costs": run["costs"]["total"],
        } for name, run in results.items()},
    }
    _atomic_write_json(workspace / "pilots_summary.json", summary)
    return {"task_set": task_set, "results": results, "summary": summary}


def _train_preencoded(protocol, view, name, train_examples, dev_examples, *,
                      steps, seed, device, max_parameter_tokens,
                      checkpoint_dir) -> dict[str, Any]:
    """Small adapter using the same training loop for the pattern view."""
    view_data = M43ViewData(view.tokenizer, tokenizer_digest(view.tokenizer))
    device_obj = _resolve_device(device)
    model = make_model(protocol, view_data, "117k", seed, device_obj)
    lr = protocol.learning_rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=protocol.weight_decay)
    scheduler = GlobalStepScheduler(total_steps=steps, lr=lr,
                                    warmup_steps=protocol.warmup_steps,
                                    min_lr=protocol.min_lr)
    rng = random.Random(seed * 1000003 + 43)
    history = []
    token_count = 0
    parameter_tokens = 0.0
    training_flops = 0.0
    selection_cost = _empty_eval_cost()
    start_wall = time.perf_counter()
    executed_steps = 0
    stop_reason = "step_cap"
    batch_size = min(16, len(train_examples))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        if step > 1 and parameter_tokens >= max_parameter_tokens:
            stop_reason = "parameter_token_budget"
            break
        for group in optimizer.param_groups:
            group["lr"] = scheduler.lr_at(step - 1)
        indices = [rng.randrange(len(train_examples)) for _ in range(batch_size)]
        x = torch.stack([train_examples[i].x for i in indices]).to(device_obj)
        y = torch.stack([train_examples[i].y for i in indices]).to(device_obj)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite M4.3 training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        executed_steps = step
        token_count += int(x.numel())
        parameter_tokens += float(model.param_count()) * int(x.numel())
        training_flops += training_flops_proxy(
            model, int(x.numel()), int(x.shape[0]) * int(x.shape[1]) * int(x.shape[1]))
        if step == steps or step % 500 == 0:
            dev_eval = view.evaluate(model, dev_examples, protocol.functional_max_tokens)
            _add_eval_cost(selection_cost, dev_eval)
            history.append({"step": step, "train_loss": float(loss.detach().cpu()),
                            "development_accuracy": dev_eval["accuracy"],
                            "neural_only_exact": dev_eval["neural_only_exact"]})
    final_dev = view.evaluate(model, dev_examples, protocol.functional_max_tokens)
    _add_eval_cost(selection_cost, final_dev)
    peak_device = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                   if torch.cuda.is_available() else 0.0)
    training_cost = {
        "wall_seconds": time.perf_counter() - start_wall,
        "input_tokens": token_count, "parameter_tokens": parameter_tokens,
        "estimated_flops": training_flops,
        "peak_device_memory_mb": peak_device,
        "process_memory_mb": process_rss_mb() or 0.0,
        "budget": protocol.budget.to_dict(),
        "max_parameter_tokens": max_parameter_tokens,
        "stop_reason": stop_reason, "steps_completed": executed_steps,
    }
    checkpoint = save_view_checkpoint(model, Path(checkpoint_dir) / name,
                                      protocol, view_data, seed, name)
    return {
        "schema_version": M43_SCHEMA_VERSION, "view": name, "seed": seed,
        "params": model.param_count(), "vocab_size": view_data.tokenizer.vocab_size,
        "tokenizer_sha256": view_data.tokenizer_sha256,
        "steps_requested": steps, "steps_completed": executed_steps,
        "batch_size": batch_size, "learning_rate": lr,
        "stop_reason": stop_reason, "train_examples": len(train_examples),
        "development_examples": len(dev_examples), "history": history,
        "development": final_dev, "checkpoint": checkpoint,
        "costs": _build_costs(training_cost, selection_cost, _empty_eval_cost()),
    }


def freeze_confirmation_protocol(workspace: str | Path,
                                 selected_view: str | dict[str, str],
                                 *, steps: int = 1000,
                                 max_parameter_tokens: float = 350_000_000_000.0) -> dict[str, Any]:
    """Freeze a fresh confirmation protocol without training or evaluation."""
    workspace = Path(workspace)
    seeds = {"train": 20290401, "development": 20290402,
             "audit": 20290403, "final": 20290404}
    counts = {"pattern": 32, "sequence": 24}
    task_set = build_task_set(seeds, counts)
    solver_report = verify_solvers(task_set.tasks)
    selected_views = (selected_view if isinstance(selected_view, dict)
                      else {"sequence": selected_view})
    payload = {
        "schema_version": "adaptive-neural-graph-m4.3-confirmation-protocol-v1",
        "selected_view_from_development": selected_views,
        "selection_metric": "development_accuracy",
        "seeds": seeds,
        "counts_per_regime": counts,
        "dataset_sha256": task_set.dataset_sha256,
        "solver_verification_passed": solver_report["passed"],
        "solver_accuracy": solver_report["accuracy"],
        "model": {"capacity": "117k", "hidden_size": 64, "num_layers": 2,
                  "num_heads": 4, "context_length": 192, "batch_size": 16},
        "training": {"max_steps": steps, "learning_rate": 0.001,
                     "max_parameter_tokens": max_parameter_tokens,
                     "seed": 52},
        "evaluation_plan": {
            "confirm_only_after_review": True,
            "report_separately": ["neural_only_exact", "tool_assisted_accuracy"],
            "do_not_tune_on_audit_or_final": True,
        },
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    _atomic_write_json(workspace / "confirmation_protocol.json", payload)
    return payload
