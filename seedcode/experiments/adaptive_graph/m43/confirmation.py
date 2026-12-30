"""M4.3 frozen confirmation execution and shortcut-template diagnostics."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from seedcode.core.config import ModelConfig
from seedcode.experiments.adaptive_graph.m43 import benchmark
from seedcode.experiments.adaptive_graph.m43.representations import VIEWS
from seedcode.experiments.adaptive_graph.m43.runner import (
    _train_preencoded, build_pilot_protocol, encode_view_tasks,
    flatten_tasks, train_view_pilot,
)
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.persistence import (
    _atomic_write_json, compute_manifest_sha256,
)


def _view_class(view_name: str):
    return VIEWS["A_direct_answer" if view_name == "pattern_direct" else view_name]


def target_template_analysis(view_name: str, train_text: str,
                             tasks_by_split: dict[str, dict[str, tuple]],
                             split: str = "development") -> dict[str, Any]:
    view = _view_class(view_name)(train_text)
    train_tasks = flatten_tasks(tasks_by_split["train"])
    dev_tasks = flatten_tasks(tasks_by_split[split])
    if view_name.startswith("pattern"):
        train_tasks = [t for t in train_tasks if t.family == "pattern_recognition"]
        dev_tasks = [t for t in dev_tasks if t.family == "pattern_recognition"]
    else:
        train_tasks = [t for t in train_tasks if t.family == "sequence_prediction"]
        dev_tasks = [t for t in dev_tasks if t.family == "sequence_prediction"]
    train_targets = [view.target(t) for t in train_tasks]
    dev_targets = [view.target(t) for t in dev_tasks]
    majority = Counter(train_targets).most_common(1)[0][0] if train_targets else ""
    by_regime: dict[str, dict[str, Any]] = {}
    for task in dev_tasks:
        target = view.target(task)
        bucket = by_regime.setdefault(task.regime, {
            "total": 0, "unique_targets": set(), "template": target})
        bucket["total"] += 1
        bucket["unique_targets"].add(target)
    return {
        "view": view_name,
        "train_target_unique": len(set(train_targets)),
        "train_target_total": len(train_targets),
        "train_target_most_common": majority,
        "dev_majority_template_accuracy": (
            sum(t == majority for t in dev_targets) / len(dev_targets)
            if dev_targets else 0.0),
        "by_regime": {
            regime: {
                "total": value["total"],
                "unique_targets": len(value["unique_targets"]),
                "constant_target": len(value["unique_targets"]) == 1,
                "example_target": next(iter(value["unique_targets"])),
            } for regime, value in sorted(by_regime.items())
        },
    }


def _load_checkpoint_model(checkpoint: dict[str, Any], tokenizer):
    path = Path(checkpoint["path"])
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyCodeModel(ModelConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.head.weight = model.tok_emb.weight
    model.eval()
    return model


def run_frozen_confirmation(workspace: str | Path, protocol_path: str | Path,
                            *, device: str = "cuda") -> dict[str, Any]:
    """Execute the already-frozen M4.3 confirmation protocol without tuning."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    protocol_file = Path(protocol_path)
    raw = protocol_file.read_bytes()
    protocol = json.loads(raw.decode("utf-8"))
    expected_manifest = compute_manifest_sha256({
        key: value for key, value in protocol.items() if key != "manifest_sha256"
    })
    if expected_manifest != protocol["manifest_sha256"]:
        raise ValueError("Frozen confirmation protocol manifest mismatch")
    task_set = benchmark.build_task_set(protocol["seeds"], protocol["counts_per_regime"])
    if task_set.dataset_sha256 != protocol["dataset_sha256"]:
        raise ValueError("Frozen confirmation dataset hash mismatch")
    solver_report = benchmark.verify_solvers(task_set.tasks)
    if not solver_report["passed"]:
        raise ValueError("Frozen confirmation solver verification failed")
    model_protocol = build_pilot_protocol(
        protocol["training"]["max_parameter_tokens"])
    selected = protocol["selected_view_from_development"]
    outputs: dict[str, Any] = {
        "schema_version": "adaptive-neural-graph-m4.3-confirmation-result-v1",
        "protocol_file_sha256": hashlib.sha256(raw).hexdigest(),
        "protocol_manifest_sha256": protocol["manifest_sha256"],
        "dataset_sha256": task_set.dataset_sha256,
        "solver_verification": {
            "passed": solver_report["passed"], "accuracy": solver_report["accuracy"],
            "total": solver_report["total"]},
        "selected_views": selected,
        "views": {},
    }
    train_tasks_all = flatten_tasks(task_set.tasks["train"])
    dev_tasks_all = flatten_tasks(task_set.tasks["development"])
    audit_tasks_all = flatten_tasks(task_set.tasks["audit"])
    final_tasks_all = flatten_tasks(task_set.tasks["final"])
    for family, view_name in selected.items():
        family_name = ("pattern_recognition" if family == "pattern"
                       else "sequence_prediction")
        train_tasks = [t for t in train_tasks_all if t.family == family_name]
        dev_tasks = [t for t in dev_tasks_all if t.family == family_name]
        audit_tasks = [t for t in audit_tasks_all if t.family == family_name]
        final_tasks = [t for t in final_tasks_all if t.family == family_name]
        view = _view_class(view_name)(task_set.train_text)
        checkpoint_dir = workspace / "models" / family / view_name
        if family == "pattern":
            train_examples = encode_view_tasks(view, train_tasks,
                                               model_protocol.context_length)
            dev_examples = encode_view_tasks(view, dev_tasks,
                                             model_protocol.context_length)
            run = _train_preencoded(
                model_protocol, view, view_name, train_examples, dev_examples,
                steps=protocol["training"]["max_steps"],
                seed=protocol["training"]["seed"], device=device,
                max_parameter_tokens=protocol["training"]["max_parameter_tokens"],
                checkpoint_dir=checkpoint_dir)
        else:
            run = train_view_pilot(
                model_protocol, task_set, view_name,
                steps=protocol["training"]["max_steps"],
                seed=protocol["training"]["seed"], device=device,
                max_parameter_tokens=protocol["training"]["max_parameter_tokens"],
                checkpoint_dir=checkpoint_dir)
        model = _load_checkpoint_model(run["checkpoint"], view.tokenizer)
        audit_eval = view.evaluate(
            model, encode_view_tasks(view, audit_tasks, model_protocol.context_length),
            model_protocol.functional_max_tokens)
        final_eval = view.evaluate(
            model, encode_view_tasks(view, final_tasks, model_protocol.context_length),
            model_protocol.functional_max_tokens)
        outputs["views"][family] = {
            "view": view_name,
            "training": run,
            "development_accuracy": run["development"]["accuracy"],
            "audit_accuracy": audit_eval["accuracy"],
            "final_accuracy": final_eval["accuracy"],
            "audit": audit_eval,
            "final": final_eval,
        }
        _atomic_write_json(workspace / f"confirmation_{family}.json", outputs["views"][family])
    outputs["shortcut_template_analysis"] = {
        view_name: target_template_analysis(view_name, task_set.train_text, task_set.tasks)
        for view_name in (*selected.values(), "A_direct_answer",
                          "B_supervised_reasoning")
    }
    _atomic_write_json(workspace / "confirmation_result.json", outputs)
    return outputs
