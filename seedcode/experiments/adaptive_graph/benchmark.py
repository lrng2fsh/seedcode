"""M4 workspace init, resumable benchmark execution, evaluation and reporting."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import torch

from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.experiments.adaptive_graph.arms import (
    GRAPH_ARMS, TRANSFORMER_ARMS, TransformerArmTrainer, create_initial_model,
    graph_training_config, load_checkpoint_model, recover_transformer_checkpoint,
    transformer_training_config,
)
from seedcode.experiments.adaptive_graph.data import (
    build_batch_source, build_dataset_bundle, tokenizer_fingerprint,
)
from seedcode.experiments.adaptive_graph.evaluation import (
    SUITE_NAMES, evaluate_all_suites, evaluate_corpus_split,
    verify_suite_fingerprints,
)
from seedcode.experiments.adaptive_graph.protocol import (
    ARM_DEFINITIONS, ARMS, PROTOCOL_SCHEMA_VERSION, AdaptiveGraphProtocol,
    create_protocol, load_protocol, save_protocol,
)
from seedcode.neural_graph.budgets import (
    BudgetExceededError, ResourceBudget, directory_size_mb, process_rss_mb,
)
from seedcode.neural_graph.interval_trainer import (
    GraphIntervalTrainer, _read_checkpoint_pointer, _resolve_device,
    recover_trainer_checkpoint,
)
from seedcode.neural_graph.persistence import (
    ArtifactCorruptionError, ArtifactIncompleteError, GraphArtifactStore,
    _atomic_write_json, compute_manifest_sha256, preserve_rng_state,
)

WORKSPACE_SCHEMA_VERSION = "adaptive-neural-graph-m4-workspace-v1"
PROGRESS_SCHEMA_VERSION = "adaptive-neural-graph-m4-progress-v1"
RESULT_SCHEMA_VERSION = "adaptive-neural-graph-m4-result-v1"
FREEZE_SCHEMA_VERSION = "adaptive-neural-graph-m4-freeze-v1"
REPORT_SCHEMA_VERSION = "adaptive-neural-graph-m4-report-v1"
BUDGET_STATE_SCHEMA_VERSION = "adaptive-neural-graph-m4-budget-state-v1"
MIB = 1024 * 1024


def _self_hashed(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["manifest_sha256"] = compute_manifest_sha256(result)
    return result


def _write_self_hashed(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    value = _self_hashed(payload)
    _atomic_write_json(path, value)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_self_hash(payload: dict[str, Any], what: str) -> None:
    if not isinstance(payload, dict) or not isinstance(payload.get("manifest_sha256"), str):
        raise ArtifactCorruptionError(f"Invalid {what} manifest")
    if compute_manifest_sha256(payload) != payload["manifest_sha256"]:
        raise ArtifactCorruptionError(f"{what} manifest hash mismatch")


def initialize_experiment(workspace: str | Path, **settings: Any) -> dict[str, Any]:
    workspace = Path(workspace)
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"Workspace must be fresh: {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)
    protocol = create_protocol(**settings)
    bundle = build_dataset_bundle(protocol, verify=True)
    if tokenizer_fingerprint(bundle.tokenizer) != protocol.data_fingerprints_dict()["tokenizer"]:
        raise ArtifactCorruptionError("Training tokenizer fingerprint mismatch")
    save_protocol(protocol, workspace / "protocol.json")
    bundle.tokenizer.save(workspace / "tokenizer.json")
    init = _write_self_hashed(workspace / "init.json", {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "arms": list(ARMS),
        "seeds": list(protocol.seeds),
        "data_fingerprints": protocol.data_fingerprints_dict(),
        "suite_fingerprints": protocol.suite_fingerprints_dict(),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_requested": protocol.device,
        },
    })
    return init


def _load_workspace(workspace: str | Path):
    workspace = Path(workspace)
    protocol = load_protocol(workspace)
    init_path = workspace / "init.json"
    if init_path.exists():
        init = _read_json(init_path)
        _verify_self_hash(init, "workspace init")
        if init.get("protocol_sha256") != protocol.protocol_sha256:
            raise ArtifactCorruptionError("Workspace protocol hash mismatch")
    bundle = build_dataset_bundle(protocol, verify=True)
    tokenizer_path = workspace / "tokenizer.json"
    if not tokenizer_path.exists():
        raise ArtifactIncompleteError("Workspace tokenizer.json missing")
    saved_tokenizer = CharTokenizer.load(tokenizer_path)
    if tokenizer_fingerprint(saved_tokenizer) != protocol.data_fingerprints_dict()["tokenizer"]:
        raise ArtifactCorruptionError("Saved tokenizer does not match frozen tokenizer fingerprint")
    if saved_tokenizer.char2idx != bundle.tokenizer.char2idx:
        raise ArtifactCorruptionError("Saved tokenizer contents differ from regenerated tokenizer")
    return protocol, bundle


def _arm_dir(workspace: Path, seed: int, arm: str) -> Path:
    return workspace / "runs" / f"seed-{seed}" / f"arm-{arm}"


def _budget_path(workspace: Path) -> Path:
    return workspace / "budget_state.json"


def _load_budget_state(workspace: Path) -> dict[str, Any]:
    path = _budget_path(workspace)
    if path.exists():
        state = _read_json(path)
        if state.get("schema_version") != BUDGET_STATE_SCHEMA_VERSION:
            raise ArtifactCorruptionError("Unsupported workspace budget state schema")
        return state
    return {
        "schema_version": BUDGET_STATE_SCHEMA_VERSION,
        "wall_seconds": 0.0,
        "tokens": 0,
        "parameter_tokens": 0.0,
        "estimated_flops": 0.0,
        "peak_memory_mb": 0.0,
        "peak_device_memory_mb": 0.0,
        "peak_disk_mb": 0.0,
    }


def _enforce_workspace_budget(workspace: Path, protocol: AdaptiveGraphProtocol,
                              state: dict[str, Any]) -> None:
    budget: ResourceBudget = protocol.budget
    failures: list[tuple[str, float, float]] = []
    if budget.max_wall_seconds is not None and state["wall_seconds"] > budget.max_wall_seconds:
        failures.append(("wall_time", budget.max_wall_seconds, state["wall_seconds"]))
    if budget.max_tokens is not None and state["tokens"] > budget.max_tokens:
        failures.append(("tokens", budget.max_tokens, state["tokens"]))
    if (budget.max_parameter_tokens is not None
            and state["parameter_tokens"] > budget.max_parameter_tokens):
        failures.append(("parameter_tokens", budget.max_parameter_tokens,
                         state["parameter_tokens"]))
    if (budget.max_estimated_flops is not None
            and state["estimated_flops"] > budget.max_estimated_flops):
        failures.append(("estimated_flops", budget.max_estimated_flops,
                         state["estimated_flops"]))
    if budget.max_memory_mb is not None:
        observed = max(state["peak_memory_mb"], state["peak_device_memory_mb"])
        if observed > budget.max_memory_mb:
            failures.append(("memory", budget.max_memory_mb, observed))
    if budget.max_disk_mb is not None and state["peak_disk_mb"] > budget.max_disk_mb:
        failures.append(("disk", budget.max_disk_mb, state["peak_disk_mb"]))
    if failures:
        kind, limit, observed = sorted(failures)[0]
        raise BudgetExceededError(kind, limit, observed,
                                  f"workspace {kind} budget exceeded: {observed} > {limit}")


def _check_workspace_budget_start(workspace: Path, protocol: AdaptiveGraphProtocol) -> None:
    _enforce_workspace_budget(workspace, protocol, _load_budget_state(workspace))


def _charge_workspace_budget(workspace: Path, protocol: AdaptiveGraphProtocol, *,
                             wall_seconds: float = 0.0, tokens: int = 0,
                             parameter_tokens: float = 0.0,
                             estimated_flops: float = 0.0,
                             peak_memory_mb: float = 0.0,
                             peak_device_memory_mb: float = 0.0) -> dict[str, Any]:
    state = _load_budget_state(workspace)
    state["wall_seconds"] += float(wall_seconds)
    state["tokens"] += int(tokens)
    state["parameter_tokens"] += float(parameter_tokens)
    state["estimated_flops"] += float(estimated_flops)
    state["peak_memory_mb"] = max(float(state["peak_memory_mb"]), float(peak_memory_mb))
    state["peak_device_memory_mb"] = max(
        float(state["peak_device_memory_mb"]), float(peak_device_memory_mb))
    disk_now = directory_size_mb(workspace)
    state["peak_disk_mb"] = max(float(state["peak_disk_mb"]), disk_now)
    _atomic_write_json(_budget_path(workspace), state)
    _enforce_workspace_budget(workspace, protocol, state)
    return state


def _expected_fingerprints(protocol, bundle, seed: int) -> dict[str, str]:
    fps = bundle.fingerprints
    return {
        "dataset": fps["dataset"],
        "tokenizer": fps["tokenizer"],
        "split": fps["split"],
        "batch_source": fps[f"batch_source_{seed}"],
    }


def _history_entry(trainer, model, protocol, checkpoint_version_id: str,
                   validation: dict[str, Any]):
    snapshot = trainer.monitor.snapshot()
    peak_device = trainer.monitor.peak_device_mb(getattr(trainer, "device", None))
    snapshot["peak_device_memory_mb"] = max(
        float(snapshot.get("peak_device_memory_mb", 0.0)), float(peak_device))
    rss = process_rss_mb()
    if rss is not None:
        snapshot["peak_memory_mb"] = max(float(snapshot.get("peak_memory_mb", 0.0)), rss)
    return {
        "step": int(trainer.global_step),
        "tokens": int(snapshot["tokens"]),
        "parameter_tokens": float(snapshot["parameter_tokens"]),
        "estimated_flops": float(snapshot["estimated_flops"]),
        "elapsed_seconds": float(snapshot["elapsed_seconds"]),
        "validation_loss": float(validation["loss"]),
        "validation_token_accuracy": float(validation["token_accuracy"]),
        "validation_tokens": int(validation["tokens"]),
        "validation_wall_seconds": float(validation["wall_seconds"]),
        "params": int(model.param_count()),
        "num_layers": int(model.config.num_layers),
        "graph_sha256": model.graph.sha256 if hasattr(model, "graph") else None,
        "checkpoint_version_id": checkpoint_version_id,
        "peak_memory_mb": float(snapshot.get("peak_memory_mb", 0.0)),
        "peak_device_memory_mb": float(snapshot.get("peak_device_memory_mb", 0.0)),
        "peak_disk_mb": float(snapshot.get("peak_disk_mb", 0.0)),
    }


def _reconcile_history(progress: dict[str, Any], trainer, model, protocol,
                       checkpoint_version_id: str, val_x, val_y, device):
    history = [entry for entry in progress.get("history", [])
               if int(entry["step"]) <= trainer.global_step]
    if not history or int(history[-1]["step"]) < trainer.global_step:
        validation = evaluate_corpus_split(
            model, val_x, val_y, device=getattr(trainer, "device", device))
        history.append(_history_entry(
            trainer, model, protocol, checkpoint_version_id, validation))
    history.sort(key=lambda entry: entry["step"])
    # Keep one entry per step, preferring the latest recorded.
    deduped: dict[int, dict[str, Any]] = {}
    for entry in history:
        deduped[int(entry["step"])] = entry
    history = [deduped[step] for step in sorted(deduped)]
    best = min(history, key=lambda entry: (entry["validation_loss"], entry["step"]))
    initial_version = progress.get("initial_checkpoint_version_id")
    if not initial_version:
        initial_version = history[0]["checkpoint_version_id"]
    progress.update({
        "history": history,
        "initial_checkpoint_version_id": initial_version,
        "checkpoint_version_id": checkpoint_version_id,
        "best_step": int(best["step"]),
        "best_loss": float(best["validation_loss"]),
        "best_checkpoint_version_id": best["checkpoint_version_id"],
        "training_complete": bool(trainer.global_step >= protocol.max_steps),
    })
    return progress


def _build_training_result(protocol: AdaptiveGraphProtocol, seed: int, arm: str,
                           trainer, model, history: list[dict[str, Any]],
                           progress: dict[str, Any], arm_dir: Path) -> dict[str, Any]:
    snapshot = trainer.monitor.snapshot()
    peak_device = max(
        float(snapshot.get("peak_device_memory_mb", 0.0)),
        float(trainer.monitor.peak_device_mb(getattr(trainer, "device", None))))
    rss = process_rss_mb()
    peak_memory = max(float(snapshot.get("peak_memory_mb", 0.0)),
                      float(rss) if rss is not None else 0.0)
    disk_mb = directory_size_mb(arm_dir)
    history = sorted(history, key=lambda entry: entry["step"])
    selection_tokens = sum(int(entry["validation_tokens"]) for entry in history)
    selection_wall = sum(float(entry["validation_wall_seconds"]) for entry in history)
    selection_flops = sum(
        2.0 * float(entry["params"]) * float(entry["validation_tokens"])
        for entry in history)
    costs = {
        "training": {
            "wall_seconds": float(snapshot["elapsed_seconds"]),
            "input_tokens": int(snapshot["tokens"]),
            "parameter_tokens": float(snapshot["parameter_tokens"]),
            "estimated_flops": float(snapshot["estimated_flops"]),
            "peak_memory_mb": peak_memory,
            "peak_device_memory_mb": peak_device,
            "peak_disk_mb": max(float(snapshot.get("peak_disk_mb", 0.0)), disk_mb),
        },
        "selection_evaluation": {
            "tokens": selection_tokens,
            "wall_seconds": selection_wall,
            "estimated_flops": selection_flops,
        },
        "evaluation": None,
        "search": {
            "search_candidates": 0,
            "rejected_trials": 0,
            "search_wall_seconds": 0.0,
            "search_estimated_flops": 0.0,
            "note": "Fixed pre-registered growth schedule; no candidate search or rejected trials.",
        },
        "total": None,
    }
    parameter_growth = [
        {"step": int(entry["step"]), "params": int(entry["params"]),
         "num_layers": int(entry["num_layers"]), "graph_sha256": entry["graph_sha256"]}
        for entry in history
    ]
    mutation_events = list(getattr(trainer, "boundary_history", []))
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "seed": int(seed),
        "arm": arm,
        "arm_definition": ARM_DEFINITIONS[arm],
        "model_type": "graph" if arm in GRAPH_ARMS else "transformer",
        "training_complete": True,
        "evaluated": False,
        "model_config": {
            "vocab_size": int(model.config.vocab_size),
            "context_length": int(model.config.context_length),
            "hidden_size": int(model.config.hidden_size),
            "num_heads": int(model.config.num_heads),
            "final_num_layers": int(model.config.num_layers),
            "dropout": float(model.config.dropout),
        },
        "initial_params": int(history[0]["params"]),
        "final_params": int(history[-1]["params"]),
        "initial_checkpoint_version_id": progress["initial_checkpoint_version_id"],
        "best_checkpoint_version_id": progress["best_checkpoint_version_id"],
        "final_checkpoint_version_id": progress["checkpoint_version_id"],
        "best_step": int(progress["best_step"]),
        "best_loss": float(progress["best_loss"]),
        "initial_validation_loss": float(history[0]["validation_loss"]),
        "final_validation_loss": float(history[-1]["validation_loss"]),
        "history": history,
        "parameter_growth": parameter_growth,
        "mutation_events": mutation_events,
        "costs": costs,
        "fingerprints": dict(getattr(trainer, "fingerprints")()),
    }
    return result


def _run_arm_training(workspace: Path, protocol: AdaptiveGraphProtocol, bundle,
                      seed: int, arm: str, device) -> dict[str, Any]:
    arm_dir = _arm_dir(workspace, seed, arm)
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "result.json"
    progress_path = arm_dir / "progress.json"
    checkpoint_root = arm_dir / "checkpoint"
    if result_path.exists():
        result = _read_json(result_path)
        if result.get("schema_version") == RESULT_SCHEMA_VERSION and result.get("training_complete"):
            if result.get("protocol_sha256") != protocol.protocol_sha256:
                raise ArtifactCorruptionError("Arm result protocol hash mismatch")
            return result
    _check_workspace_budget_start(workspace, protocol)
    batch_source = build_batch_source(bundle, protocol, seed)
    expected_fps = _expected_fingerprints(protocol, bundle, seed)
    val_x = bundle.splits["validation"]["x"]
    val_y = bundle.splits["validation"]["y"]
    resuming = progress_path.exists()
    if resuming and not (checkpoint_root / "versions").exists():
        raise ArtifactIncompleteError("Arm progress exists but checkpoint versions are missing")

    if arm in GRAPH_ARMS:
        store = GraphArtifactStore(arm_dir / "boundary_store")
        if resuming:
            progress = _read_json(progress_path)
            if (progress.get("schema_version") != PROGRESS_SCHEMA_VERSION
                    or progress.get("protocol_sha256") != protocol.protocol_sha256
                    or progress.get("seed") != seed or progress.get("arm") != arm):
                raise ArtifactCorruptionError("Arm progress metadata mismatch")
            recover_trainer_checkpoint(checkpoint_root)
            pointer = _read_checkpoint_pointer(checkpoint_root)
            if pointer is None:
                raise ArtifactIncompleteError("Arm checkpoint pointer missing after recovery")
            active_id = pointer[0]
            trainer = GraphIntervalTrainer.load_checkpoint(
                checkpoint_root, batch_source, device=str(device), artifact_store=store,
                expected_fingerprints=expected_fps, recover=True)
            progress = _reconcile_history(
                progress, trainer, trainer.model, protocol, active_id,
                val_x, val_y, device)
            _atomic_write_json(progress_path, progress)
            history = progress["history"]
        else:
            model = create_initial_model(arm, protocol, bundle.tokenizer, seed, device)
            config = graph_training_config(arm, protocol, bundle, seed, device)
            trainer = GraphIntervalTrainer(
                model, batch_source, config, artifact_store=store)
            cp = trainer.save_checkpoint(checkpoint_root)
            validation = evaluate_corpus_split(
                trainer.model, val_x, val_y, device=trainer.device)
            entry = _history_entry(
                trainer, trainer.model, protocol, cp["checkpoint_version_id"], validation)
            history = [entry]
            progress = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "protocol_sha256": protocol.protocol_sha256,
                "seed": seed,
                "arm": arm,
                "initial_checkpoint_version_id": cp["checkpoint_version_id"],
                "checkpoint_version_id": cp["checkpoint_version_id"],
                "best_step": 0,
                "best_loss": entry["validation_loss"],
                "best_checkpoint_version_id": cp["checkpoint_version_id"],
                "history": history,
                "training_complete": False,
            }
            _atomic_write_json(progress_path, progress)

        while trainer.global_step < protocol.max_steps:
            chunk = min(protocol.eval_every, protocol.max_steps - trainer.global_step)
            trainer.train(chunk)
            validation = evaluate_corpus_split(
                trainer.model, val_x, val_y, device=trainer.device)
            cp = trainer.save_checkpoint(checkpoint_root)
            entry = _history_entry(
                trainer, trainer.model, protocol, cp["checkpoint_version_id"], validation)
            history.append(entry)
            history.sort(key=lambda item: item["step"])
            best = min(history, key=lambda item: (item["validation_loss"], item["step"]))
            progress.update({
                "history": history,
                "checkpoint_version_id": cp["checkpoint_version_id"],
                "best_step": int(best["step"]),
                "best_loss": float(best["validation_loss"]),
                "best_checkpoint_version_id": best["checkpoint_version_id"],
                "training_complete": trainer.global_step >= protocol.max_steps,
            })
            _atomic_write_json(progress_path, progress)
        progress["training_complete"] = True
        _atomic_write_json(progress_path, progress)
    else:
        growth_boundaries = (
            tuple(boundary for boundary, _ops in protocol.growth_template)
            if arm == "C" else ())
        if resuming:
            progress = _read_json(progress_path)
            if (progress.get("schema_version") != PROGRESS_SCHEMA_VERSION
                    or progress.get("protocol_sha256") != protocol.protocol_sha256
                    or progress.get("seed") != seed or progress.get("arm") != arm):
                raise ArtifactCorruptionError("Arm progress metadata mismatch")
            recovered = recover_transformer_checkpoint(checkpoint_root)
            active_id = recovered["checkpoint_version_id"]
            trainer = TransformerArmTrainer.load_checkpoint(
                checkpoint_root, batch_source, device=str(device),
                growth_boundaries=growth_boundaries,
                expected_fingerprints=expected_fps)
            progress = _reconcile_history(
                progress, trainer, trainer.model, protocol, active_id,
                val_x, val_y, device)
            _atomic_write_json(progress_path, progress)
            history = progress["history"]
        else:
            model = create_initial_model(arm, protocol, bundle.tokenizer, seed, device)
            config = transformer_training_config(protocol, bundle, seed, device)
            trainer = TransformerArmTrainer(
                model, batch_source, config, arm=arm,
                growth_boundaries=growth_boundaries)
            cp = trainer.save_checkpoint(checkpoint_root)
            validation = evaluate_corpus_split(
                trainer.model, val_x, val_y, device=trainer.device)
            entry = _history_entry(
                trainer, trainer.model, protocol, cp["checkpoint_version_id"], validation)
            history = [entry]
            progress = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "protocol_sha256": protocol.protocol_sha256,
                "seed": seed,
                "arm": arm,
                "initial_checkpoint_version_id": cp["checkpoint_version_id"],
                "checkpoint_version_id": cp["checkpoint_version_id"],
                "best_step": 0,
                "best_loss": entry["validation_loss"],
                "best_checkpoint_version_id": cp["checkpoint_version_id"],
                "history": history,
                "training_complete": False,
            }
            _atomic_write_json(progress_path, progress)

        while trainer.global_step < protocol.max_steps:
            chunk = min(protocol.eval_every, protocol.max_steps - trainer.global_step)
            trainer.train(chunk)
            validation = evaluate_corpus_split(
                trainer.model, val_x, val_y, device=trainer.device)
            cp = trainer.save_checkpoint(checkpoint_root)
            entry = _history_entry(
                trainer, trainer.model, protocol, cp["checkpoint_version_id"], validation)
            history.append(entry)
            history.sort(key=lambda item: item["step"])
            best = min(history, key=lambda item: (item["validation_loss"], item["step"]))
            progress.update({
                "history": history,
                "checkpoint_version_id": cp["checkpoint_version_id"],
                "best_step": int(best["step"]),
                "best_loss": float(best["validation_loss"]),
                "best_checkpoint_version_id": best["checkpoint_version_id"],
                "training_complete": trainer.global_step >= protocol.max_steps,
            })
            _atomic_write_json(progress_path, progress)
        progress["training_complete"] = True
        _atomic_write_json(progress_path, progress)

    result = _build_training_result(
        protocol, seed, arm, trainer, trainer.model, history, progress, arm_dir)
    _atomic_write_json(result_path, result)
    costs = result["costs"]
    _charge_workspace_budget(
        workspace, protocol,
        wall_seconds=costs["training"]["wall_seconds"],
        tokens=costs["training"]["input_tokens"] + costs["selection_evaluation"]["tokens"],
        parameter_tokens=costs["training"]["parameter_tokens"],
        estimated_flops=(costs["training"]["estimated_flops"]
                         + costs["selection_evaluation"]["estimated_flops"]),
        peak_memory_mb=costs["training"]["peak_memory_mb"],
        peak_device_memory_mb=costs["training"]["peak_device_memory_mb"],
    )
    return result


def _all_training_complete(workspace: Path, protocol: AdaptiveGraphProtocol) -> bool:
    for seed in protocol.seeds:
        for arm in ARMS:
            result_path = _arm_dir(workspace, seed, arm) / "result.json"
            if not result_path.exists():
                return False
            result = _read_json(result_path)
            if not result.get("training_complete"):
                return False
    return True


def _load_all_results(workspace: Path, protocol: AdaptiveGraphProtocol) -> list[dict[str, Any]]:
    results = []
    for seed in protocol.seeds:
        for arm in ARMS:
            path = _arm_dir(workspace, seed, arm) / "result.json"
            if not path.exists():
                raise ArtifactIncompleteError(
                    f"Missing arm result for seed={seed} arm={arm}")
            result = _read_json(path)
            if result.get("schema_version") != RESULT_SCHEMA_VERSION:
                raise ArtifactCorruptionError("Unsupported arm result schema")
            if result.get("protocol_sha256") != protocol.protocol_sha256:
                raise ArtifactCorruptionError("Arm result protocol hash mismatch")
            if not result.get("training_complete"):
                raise RuntimeError("All arms must finish training before audit evaluation")
            results.append(result)
    return results


def _ensure_freeze(workspace: Path, protocol: AdaptiveGraphProtocol,
                   results: list[dict[str, Any]]) -> dict[str, Any]:
    entries = [{
        "seed": result["seed"],
        "arm": result["arm"],
        "initial_checkpoint_version_id": result["initial_checkpoint_version_id"],
        "best_checkpoint_version_id": result["best_checkpoint_version_id"],
        "best_step": result["best_step"],
        "best_loss": result["best_loss"],
    } for result in results]
    payload = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "frozen_before_audit": True,
        "results": entries,
    }
    freeze_path = workspace / "training_frozen.json"
    if freeze_path.exists():
        existing = _read_json(freeze_path)
        _verify_self_hash(existing, "training freeze")
        if existing.get("protocol_sha256") != protocol.protocol_sha256:
            raise ArtifactCorruptionError("Training freeze protocol hash mismatch")
        if existing.get("results") != entries:
            raise ArtifactCorruptionError("Training freeze arm manifest mismatch")
        return existing
    return _write_self_hashed(freeze_path, payload)


def _evaluate_workspace(workspace: Path, protocol: AdaptiveGraphProtocol, bundle,
                        device, *, force: bool = False) -> None:
    results = _load_all_results(workspace, protocol)
    _ensure_freeze(workspace, protocol, results)
    verify_suite_fingerprints(protocol)
    tokenizer = bundle.tokenizer
    final_x = bundle.splits["final"]["x"]
    final_y = bundle.splits["final"]["y"]
    for result in results:
        if result.get("evaluated") and not force:
            continue
        seed = int(result["seed"])
        arm = result["arm"]
        arm_dir = _arm_dir(workspace, seed, arm)
        checkpoint_root = arm_dir / "checkpoint"
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        initial_model = load_checkpoint_model(
            arm, checkpoint_root, result["initial_checkpoint_version_id"], device)
        best_model = load_checkpoint_model(
            arm, checkpoint_root, result["best_checkpoint_version_id"], device)
        start = time.monotonic()
        initial_eval = evaluate_all_suites(initial_model, tokenizer, protocol)
        initial_corpus = evaluate_corpus_split(
            initial_model, final_x, final_y, device=device)
        selected_eval = evaluate_all_suites(
            best_model, tokenizer, protocol, parents=initial_eval["reports"])
        selected_corpus = evaluate_corpus_split(
            best_model, final_x, final_y, device=device)
        eval_wall = time.monotonic() - start
        suite_summaries: dict[str, Any] = {}
        for name in SUITE_NAMES:
            initial_summary = initial_eval["suites"][name]
            selected_summary = selected_eval["suites"][name]
            suite_summaries[name] = {
                "suite_id": selected_summary["suite_id"],
                "task_count": selected_summary["task_count"],
                "pass_at_1": selected_summary["pass_at_1"],
                "initial_pass_at_1": initial_summary["pass_at_1"],
                "functional_delta": (
                    selected_summary["pass_at_1"] - initial_summary["pass_at_1"]),
                "retention": selected_summary.get("retention"),
                "syntax_rate": selected_summary["syntax_rate"],
                "case_pass_rate": selected_summary["case_pass_rate"],
                "skills": selected_summary["skills"],
                "prompt_coverage": selected_summary.get("prompt_coverage"),
                "protocol": selected_summary.get("protocol"),
                "purpose": selected_summary.get("purpose"),
                "initial": {
                    "pass_at_1": initial_summary["pass_at_1"],
                    "solved": initial_summary["solved"],
                    "syntax_rate": initial_summary["syntax_rate"],
                    "case_pass_rate": initial_summary["case_pass_rate"],
                },
                "selected": {
                    "pass_at_1": selected_summary["pass_at_1"],
                    "solved": selected_summary["solved"],
                    "syntax_rate": selected_summary["syntax_rate"],
                    "case_pass_rate": selected_summary["case_pass_rate"],
                    "generated_tokens": selected_summary["generated_tokens"],
                },
                "generated_tokens": (
                    initial_summary["generated_tokens"]
                    + selected_summary["generated_tokens"]),
            }
        final_test = {
            "initial": initial_corpus,
            "selected": selected_corpus,
            "loss_reduction": initial_corpus["loss"] - selected_corpus["loss"],
            "token_accuracy_delta": (
                selected_corpus["token_accuracy"] - initial_corpus["token_accuracy"]),
        }
        generated_tokens = (
            initial_eval["generated_tokens"] + selected_eval["generated_tokens"])
        calls = initial_eval["calls"] + selected_eval["calls"]
        corpus_tokens = initial_corpus["tokens"] + selected_corpus["tokens"]
        params_initial = initial_model.param_count()
        params_best = best_model.param_count()
        eval_flops = (
            2.0 * params_initial * (initial_eval["generated_tokens"] + initial_corpus["tokens"])
            + 2.0 * params_best * (selected_eval["generated_tokens"] + selected_corpus["tokens"])
        )
        peak_device = (torch.cuda.max_memory_allocated() / MIB
                       if torch.cuda.is_available() else 0.0)
        rss = process_rss_mb()
        peak_memory = max(
            float(rss) if rss is not None else 0.0,
            float(result["costs"]["training"]["peak_memory_mb"]))
        evaluation = {
            "wall_seconds": eval_wall,
            "generated_tokens": generated_tokens,
            "calls": calls,
            "corpus_tokens": corpus_tokens,
            "estimated_flops": eval_flops,
            "peak_memory_mb": peak_memory,
            "peak_device_memory_mb": peak_device,
            "suites": suite_summaries,
            "final_untouched_test": final_test,
            "functional_accuracy": {
                "primary_suite": "audit_functional",
                "pass_at_1": suite_summaries["audit_functional"]["pass_at_1"],
                "development_pass_at_1": suite_summaries["development_functional"]["pass_at_1"],
                "final_pass_at_1": suite_summaries["final_functional"]["pass_at_1"],
                "audit_composition_pass_at_1": suite_summaries["audit_composition"]["pass_at_1"],
                "audit_depth_three_pass_at_1": suite_summaries["audit_depth_three"]["pass_at_1"],
            },
            "retention": {
                name: suite_summaries[name]["retention"] for name in SUITE_NAMES
            },
        }
        result["evaluation"] = evaluation
        result["evaluated"] = True
        costs = result["costs"]
        costs["evaluation"] = {
            "wall_seconds": eval_wall,
            "generated_tokens": generated_tokens,
            "calls": calls,
            "corpus_tokens": corpus_tokens,
            "estimated_flops": eval_flops,
            "peak_memory_mb": peak_memory,
            "peak_device_memory_mb": peak_device,
        }
        disk_mb = directory_size_mb(arm_dir)
        training = costs["training"]
        selection = costs["selection_evaluation"]
        search = costs["search"]
        costs["total"] = {
            "wall_seconds": training["wall_seconds"] + eval_wall + search["search_wall_seconds"],
            "input_tokens": training["input_tokens"],
            "evaluation_tokens": (
                selection["tokens"] + generated_tokens + corpus_tokens),
            "parameter_tokens": training["parameter_tokens"],
            "estimated_flops": (
                training["estimated_flops"] + selection["estimated_flops"]
                + eval_flops + search["search_estimated_flops"]),
            "search_candidates": search["search_candidates"],
            "rejected_trials": search["rejected_trials"],
            "peak_memory_mb": max(training["peak_memory_mb"], peak_memory),
            "peak_device_memory_mb": max(
                training["peak_device_memory_mb"], peak_device),
            "peak_disk_mb": max(training["peak_disk_mb"], disk_mb),
        }
        _charge_workspace_budget(
            workspace, protocol,
            wall_seconds=eval_wall,
            tokens=generated_tokens + corpus_tokens,
            estimated_flops=eval_flops,
            peak_memory_mb=peak_memory,
            peak_device_memory_mb=peak_device,
        )
        _atomic_write_json(arm_dir / "result.json", result)
        del initial_model, best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_experiment(workspace: str | Path, *, device: str | None = None,
                   stop_after_training_arms: int | None = None) -> dict[str, Any]:
    workspace = Path(workspace)
    protocol, bundle = _load_workspace(workspace)
    actual_device = _resolve_device(device or protocol.device)
    trained_now = 0
    for seed in protocol.seeds:
        for arm in ARMS:
            result_path = _arm_dir(workspace, seed, arm) / "result.json"
            if result_path.exists():
                existing = _read_json(result_path)
                if existing.get("training_complete"):
                    continue
            _run_arm_training(workspace, protocol, bundle, seed, arm, actual_device)
            trained_now += 1
            if stop_after_training_arms is not None and trained_now >= stop_after_training_arms:
                return {
                    "workspace": str(workspace),
                    "protocol_sha256": protocol.protocol_sha256,
                    "training_complete": _all_training_complete(workspace, protocol),
                    "evaluated": False,
                    "stopped_after_training_arms": trained_now,
                    "report": None,
                }
    if not _all_training_complete(workspace, protocol):
        return {
            "workspace": str(workspace),
            "protocol_sha256": protocol.protocol_sha256,
            "training_complete": False,
            "evaluated": False,
            "report": None,
        }
    _evaluate_workspace(workspace, protocol, bundle, actual_device)
    report = build_report(workspace)
    return {
        "workspace": str(workspace),
        "protocol_sha256": protocol.protocol_sha256,
        "training_complete": True,
        "evaluated": True,
        "report": str(workspace / "report.json"),
        "arms": len(protocol.seeds) * len(ARMS),
        "report_schema_version": report["schema_version"],
    }


def resume_experiment(workspace: str | Path, *, device: str | None = None) -> dict[str, Any]:
    workspace = Path(workspace)
    protocol, bundle = _load_workspace(workspace)
    actual_device = _resolve_device(device or protocol.device)
    for seed in protocol.seeds:
        for arm in ARMS:
            result_path = _arm_dir(workspace, seed, arm) / "result.json"
            if result_path.exists():
                existing = _read_json(result_path)
                if existing.get("training_complete"):
                    continue
            _run_arm_training(workspace, protocol, bundle, seed, arm, actual_device)
    if not _all_training_complete(workspace, protocol):
        return {
            "workspace": str(workspace),
            "protocol_sha256": protocol.protocol_sha256,
            "training_complete": False,
            "evaluated": False,
            "report": None,
        }
    _evaluate_workspace(workspace, protocol, bundle, actual_device)
    report = build_report(workspace)
    return {
        "workspace": str(workspace),
        "protocol_sha256": protocol.protocol_sha256,
        "training_complete": True,
        "evaluated": True,
        "report": str(workspace / "report.json"),
        "arms": len(protocol.seeds) * len(ARMS),
        "report_schema_version": report["schema_version"],
    }


# ---------------------------------------------------------------------------
# Reporting / paired comparisons
# ---------------------------------------------------------------------------

def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _std(values):
    values = [float(v) for v in values if v is not None]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    history = result["history"]
    evaluation = result["evaluation"]
    initial_loss = float(history[0]["validation_loss"])
    final_loss = float(history[-1]["validation_loss"])
    parameter_tokens = float(result["costs"]["total"]["parameter_tokens"])
    loss_reduction = initial_loss - final_loss
    efficiency = (loss_reduction * 1e9 / parameter_tokens) if parameter_tokens > 0 else 0.0
    suites = evaluation["suites"]
    final_test = evaluation["final_untouched_test"]
    return {
        "seed": int(result["seed"]),
        "arm": result["arm"],
        "initial_params": int(result["initial_params"]),
        "final_params": int(result["final_params"]),
        "initial_validation_loss": initial_loss,
        "final_validation_loss": final_loss,
        "best_validation_loss": float(result["best_loss"]),
        "best_step": int(result["best_step"]),
        "validation_loss_reduction": loss_reduction,
        "learning_efficiency": efficiency,
        "final_validation_token_accuracy": float(history[-1]["validation_token_accuracy"]),
        "functional_accuracy": {
            name: float(suites[name]["pass_at_1"]) for name in SUITE_NAMES
        },
        "retention": {
            name: suites[name]["retention"] for name in SUITE_NAMES
        },
        "final_test_loss": float(final_test["selected"]["loss"]),
        "initial_test_loss": float(final_test["initial"]["loss"]),
        "final_test_token_accuracy": float(final_test["selected"]["token_accuracy"]),
        "costs": result["costs"]["total"],
        "peak_device_memory_mb": float(result["costs"]["total"]["peak_device_memory_mb"]),
        "peak_process_memory_mb": float(result["costs"]["total"]["peak_memory_mb"]),
        "peak_disk_mb": float(result["costs"]["total"]["peak_disk_mb"]),
    }


def _paired_stats(values_by_seed: dict[int, dict[str, float | None]],
                  baseline_arm: str, compare_arm: str, *, lower_is_better: bool):
    per_seed = {}
    gains = []
    relative = []
    for seed in sorted(values_by_seed):
        baseline = values_by_seed[seed].get(baseline_arm)
        compare = values_by_seed[seed].get(compare_arm)
        if baseline is None or compare is None:
            continue
        gain = (baseline - compare) if lower_is_better else (compare - baseline)
        rel = (gain / abs(baseline)) if abs(baseline) > 1e-12 else None
        per_seed[str(seed)] = {
            "baseline": float(baseline),
            "compare": float(compare),
            "difference": float(compare - baseline),
            "gain": float(gain),
            "relative_gain": None if rel is None else float(rel),
            "positive_gain": bool(gain > 0),
        }
        gains.append(gain)
        if rel is not None:
            relative.append(rel)
    return {
        "baseline_arm": baseline_arm,
        "compare_arm": compare_arm,
        "lower_is_better": lower_is_better,
        "per_seed": per_seed,
        "mean_gain": _mean(gains),
        "mean_relative_gain": _mean(relative),
        "positive_gain_seeds": sum(gain > 0 for gain in gains),
        "total_seeds": len(gains),
        "positive_gain_fraction": (sum(gain > 0 for gain in gains) / len(gains)
                                   if gains else 0.0),
    }


def _select_compute_point(history: list[dict[str, Any]], threshold: float):
    selected = history[0]
    for entry in history:
        if float(entry["parameter_tokens"]) <= threshold + 1e-9:
            selected = entry
        else:
            break
    return selected


def build_report(workspace: str | Path, *, output_path: str | Path | None = None) -> dict[str, Any]:
    workspace = Path(workspace)
    protocol = load_protocol(workspace)
    results = _load_all_results(workspace, protocol)
    for result in results:
        if not result.get("evaluated"):
            raise RuntimeError("All arms must be evaluated before building the report")
    results.sort(key=lambda r: (protocol.seeds.index(int(r["seed"])), ARMS.index(r["arm"])))
    token_budget = (
        protocol.max_steps * protocol.batch_size * protocol.context_length)

    compact: dict[int, dict[str, dict[str, Any]]] = {seed: {} for seed in protocol.seeds}
    per_seed: dict[str, dict[str, Any]] = {}
    learning_curves: dict[str, dict[str, Any]] = {}
    parameter_growth: dict[str, dict[str, Any]] = {}
    memory_usage: dict[str, dict[str, Any]] = {}
    functional: dict[str, dict[str, Any]] = {}
    for result in results:
        seed = int(result["seed"])
        arm = result["arm"]
        c = _compact_result(result)
        compact[seed][arm] = c
        per_seed.setdefault(str(seed), {})[arm] = c
        learning_curves.setdefault(str(seed), {})[arm] = result["history"]
        parameter_growth.setdefault(str(seed), {})[arm] = {
            "points": result["parameter_growth"],
            "events": result["mutation_events"],
        }
        memory_usage.setdefault(str(seed), {})[arm] = {
            "training_peak_device_memory_mb":
                result["costs"]["training"]["peak_device_memory_mb"],
            "evaluation_peak_device_memory_mb":
                result["costs"]["evaluation"]["peak_device_memory_mb"],
            "peak_process_memory_mb": result["costs"]["total"]["peak_memory_mb"],
            "peak_disk_mb": result["costs"]["total"]["peak_disk_mb"],
        }
        functional.setdefault(str(seed), {})[arm] = {
            "accuracy": c["functional_accuracy"],
            "retention": c["retention"],
            "suites": result["evaluation"]["suites"],
        }

    # Matched-token comparison: equal token budget for every arm by construction.
    token_metrics: dict[str, dict[int, dict[str, float | None]]] = {
        "final_validation_loss": {},
        "learning_efficiency": {},
        "audit_pass_at_1": {},
        "audit_retention": {},
    }
    for seed in protocol.seeds:
        for key in token_metrics:
            token_metrics[key][seed] = {}
        for arm in ARMS:
            c = compact[seed][arm]
            token_metrics["final_validation_loss"][seed][arm] = c["final_validation_loss"]
            token_metrics["learning_efficiency"][seed][arm] = c["learning_efficiency"]
            token_metrics["audit_pass_at_1"][seed][arm] = c["functional_accuracy"]["audit_functional"]
            token_metrics["audit_retention"][seed][arm] = c["retention"]["audit_functional"]
    token_baselines = [arm for arm in ARMS if arm != "D"]
    matched_tokens = {
        "basis": "same input-token budget (max_steps * batch_size * context_length)",
        "input_token_budget": token_budget,
        "per_seed_metrics": {
            str(seed): {arm: {
                "final_validation_loss": compact[seed][arm]["final_validation_loss"],
                "learning_efficiency": compact[seed][arm]["learning_efficiency"],
                "audit_pass_at_1": compact[seed][arm]["functional_accuracy"]["audit_functional"],
                "audit_retention": compact[seed][arm]["retention"]["audit_functional"],
                "training_parameter_tokens": compact[seed][arm]["costs"]["parameter_tokens"],
                "total_estimated_flops": compact[seed][arm]["costs"]["estimated_flops"],
            } for arm in ARMS}
            for seed in protocol.seeds
        },
        "paired_comparisons": {
            "all_arms_vs_B": {
                arm: _paired_stats(token_metrics["final_validation_loss"], "B", arm,
                                   lower_is_better=True)
                for arm in ARMS if arm != "B"
            },
            "D_vs_each_baseline": {
                baseline: _paired_stats(
                    token_metrics["final_validation_loss"], baseline, "D",
                    lower_is_better=True)
                for baseline in token_baselines
            },
            "D_audit_pass_vs_each_baseline": {
                baseline: _paired_stats(
                    token_metrics["audit_pass_at_1"], baseline, "D",
                    lower_is_better=False)
                for baseline in token_baselines
            },
        },
    }

    # Matched-compute comparison via cumulative parameter-token / FLOP-proxy thresholds.
    fractions = (0.25, 0.5, 0.75, 1.0)
    matched_compute_per_seed: dict[str, Any] = {}
    compute_loss_values: dict[str, dict[int, dict[str, float | None]]] = {
        f"{fraction:.2f}": {seed: {} for seed in protocol.seeds} for fraction in fractions
    }
    for seed in protocol.seeds:
        final_parameter_tokens = {
            arm: float(compact[seed][arm]["costs"]["parameter_tokens"]) for arm in ARMS
        }
        min_final = min(final_parameter_tokens.values())
        thresholds = {f"{fraction:.2f}": fraction * min_final for fraction in fractions}
        seed_entry: dict[str, Any] = {
            "final_parameter_tokens_by_arm": final_parameter_tokens,
            "thresholds": thresholds,
            "points": {},
        }
        for label, threshold in thresholds.items():
            seed_entry["points"][label] = {}
            for arm in ARMS:
                result = next(r for r in results
                              if int(r["seed"]) == seed and r["arm"] == arm)
                point = _select_compute_point(result["history"], threshold)
                seed_entry["points"][label][arm] = {
                    "step": int(point["step"]),
                    "tokens": int(point["tokens"]),
                    "parameter_tokens": float(point["parameter_tokens"]),
                    "estimated_flops": float(point["estimated_flops"]),
                    "validation_loss": float(point["validation_loss"]),
                    "validation_token_accuracy": float(point["validation_token_accuracy"]),
                    "params": int(point["params"]),
                }
                compute_loss_values[label][seed][arm] = float(point["validation_loss"])
        matched_compute_per_seed[str(seed)] = seed_entry
    matched_compute = {
        "basis": "shared cumulative parameter-token thresholds (estimated FLOPs = 6*parameter_tokens proxy)",
        "proxy_note": "Parameter-token work is a proxy, not exact FLOPs.",
        "threshold_fractions_of_min_arm_final_compute": list(fractions),
        "per_seed": matched_compute_per_seed,
        "paired_comparisons_D_vs_each_baseline": {
            label: {
                baseline: _paired_stats(compute_loss_values[label], baseline, "D",
                                        lower_is_better=True)
                for baseline in token_baselines
            }
            for label in compute_loss_values
        },
    }

    # Aggregate metrics per arm across paired seeds.
    aggregate: dict[str, Any] = {}
    for arm in ARMS:
        arm_metrics = [compact[seed][arm] for seed in protocol.seeds]
        aggregate[arm] = {
            "arm_definition": ARM_DEFINITIONS[arm],
            "seeds": list(protocol.seeds),
            "mean_initial_validation_loss": _mean(m["initial_validation_loss"] for m in arm_metrics),
            "mean_final_validation_loss": _mean(m["final_validation_loss"] for m in arm_metrics),
            "std_final_validation_loss": _std(m["final_validation_loss"] for m in arm_metrics),
            "mean_validation_loss_reduction": _mean(m["validation_loss_reduction"] for m in arm_metrics),
            "mean_learning_efficiency": _mean(m["learning_efficiency"] for m in arm_metrics),
            "mean_audit_pass_at_1": _mean(m["functional_accuracy"]["audit_functional"] for m in arm_metrics),
            "mean_audit_composition_pass_at_1": _mean(
                m["functional_accuracy"]["audit_composition"] for m in arm_metrics),
            "mean_audit_depth_three_pass_at_1": _mean(
                m["functional_accuracy"]["audit_depth_three"] for m in arm_metrics),
            "mean_final_functional_pass_at_1": _mean(
                m["functional_accuracy"]["final_functional"] for m in arm_metrics),
            "mean_final_test_loss": _mean(m["final_test_loss"] for m in arm_metrics),
            "mean_final_test_token_accuracy": _mean(
                m["final_test_token_accuracy"] for m in arm_metrics),
            "mean_audit_retention": _mean(m["retention"]["audit_functional"] for m in arm_metrics),
            "mean_final_retention": _mean(m["retention"]["final_functional"] for m in arm_metrics),
            "mean_parameter_tokens": _mean(
                m["costs"]["parameter_tokens"] for m in arm_metrics),
            "mean_estimated_flops": _mean(
                m["costs"]["estimated_flops"] for m in arm_metrics),
            "mean_total_wall_seconds": _mean(
                m["costs"]["wall_seconds"] for m in arm_metrics),
            "mean_peak_device_memory_mb": _mean(
                m["peak_device_memory_mb"] for m in arm_metrics),
            "mean_peak_process_memory_mb": _mean(
                m["peak_process_memory_mb"] for m in arm_metrics),
            "mean_peak_disk_mb": _mean(m["peak_disk_mb"] for m in arm_metrics),
            "final_params": [m["final_params"] for m in arm_metrics],
        }

    # Pre-registered screening gate D vs strongest matched baseline (development-selected).
    baseline_arms = [arm for arm in ARMS if arm != "D"]
    strongest_baseline = min(
        baseline_arms,
        key=lambda arm: (aggregate[arm]["mean_final_validation_loss"], arm))
    d_reduction = aggregate["D"]["mean_validation_loss_reduction"]
    base_reduction = aggregate[strongest_baseline]["mean_validation_loss_reduction"]
    d_eff = aggregate["D"]["mean_learning_efficiency"]
    base_eff = aggregate[strongest_baseline]["mean_learning_efficiency"]
    zero_baseline = (base_eff is None or base_eff <= 0 or base_reduction is None
                     or base_reduction <= 0)
    if zero_baseline:
        criterion_relative = bool(
            d_reduction is not None
            and d_reduction >= protocol.gate_zero_baseline_absolute_loss_reduction)
        relative_detail = {
            "mode": "zero_baseline_absolute_loss_reduction",
            "threshold": protocol.gate_zero_baseline_absolute_loss_reduction,
            "D_mean_loss_reduction": d_reduction,
        }
    else:
        relative_gain = (d_eff - base_eff) / abs(base_eff)
        criterion_relative = bool(relative_gain >= protocol.gate_min_relative_improvement)
        relative_detail = {
            "mode": "relative_efficiency_improvement",
            "D_mean_learning_efficiency": d_eff,
            "strongest_baseline_mean_learning_efficiency": base_eff,
            "relative_gain": relative_gain,
            "threshold": protocol.gate_min_relative_improvement,
        }
    loss_gain_stats = _paired_stats(
        token_metrics["final_validation_loss"], strongest_baseline, "D",
        lower_is_better=True)
    criterion_paired = bool(
        loss_gain_stats["positive_gain_fraction"] >= protocol.gate_min_paired_seed_fraction)
    d_retention = aggregate["D"]["mean_audit_retention"]
    base_retention = aggregate[strongest_baseline]["mean_audit_retention"]
    d_ret = d_retention if d_retention is not None else 0.0
    base_ret = base_retention if base_retention is not None else 0.0
    retention_regression = base_ret - d_ret
    criterion_retention = bool(retention_regression <= protocol.gate_max_retention_regression)
    reference_arm = protocol.gate_compute_cap_reference_arm
    d_flops = aggregate["D"]["mean_estimated_flops"]
    ref_flops = aggregate[reference_arm]["mean_estimated_flops"]
    compute_ratio = (d_flops / ref_flops) if ref_flops and ref_flops > 0 else None
    criterion_compute = bool(
        compute_ratio is not None
        and compute_ratio <= protocol.gate_compute_cap_multiplier + 1e-12)
    reasons = []
    if not criterion_relative:
        reasons.append("D did not meet pre-registered relative/zero-baseline efficiency threshold")
    if not criterion_paired:
        reasons.append("D did not show positive paired validation-loss gain on enough seeds")
    if not criterion_retention:
        reasons.append("D retention regression exceeded threshold")
    if not criterion_compute:
        reasons.append("D exceeded pre-registered compute cap")
    screening_gate = {
        "comparison_arm": "D",
        "strongest_matched_baseline_arm": strongest_baseline,
        "selected_by": "lowest mean final validation loss among non-D arms",
        "primary_metric": protocol.primary_metric,
        "efficiency_metric": protocol.efficiency_metric,
        "criteria": {
            "relative_improvement": criterion_relative,
            "relative_improvement_detail": relative_detail,
            "positive_paired_gain": criterion_paired,
            "positive_paired_gain_detail": loss_gain_stats,
            "retention_no_regression": criterion_retention,
            "retention_regression": retention_regression,
            "retention_threshold": protocol.gate_max_retention_regression,
            "within_compute_cap": criterion_compute,
            "compute_ratio_vs_reference": compute_ratio,
            "compute_cap_reference_arm": reference_arm,
            "compute_cap_multiplier": protocol.gate_compute_cap_multiplier,
        },
        "qualified": not reasons,
        "reasons": reasons,
        "interpretation": (
            "Exploratory screen only; three seeds are not statistical significance; "
            "negative results are valid and no policy is promoted."),
    }

    cost_accounting = {
        "charged": ["training", "selection_evaluation", "evaluation", "search"],
        "search_overhead_note": (
            "Fixed pre-registered growth schedule has zero candidate search/rejected trials; "
            "evaluation and selection costs are charged."),
        "per_seed_arm": {
            str(seed): {arm: {
                "training": next(r for r in results
                                 if int(r["seed"]) == seed and r["arm"] == arm)["costs"]["training"],
                "selection_evaluation": next(r for r in results
                                             if int(r["seed"]) == seed and r["arm"] == arm)["costs"]["selection_evaluation"],
                "evaluation": next(r for r in results
                                   if int(r["seed"]) == seed and r["arm"] == arm)["costs"]["evaluation"],
                "search": next(r for r in results
                               if int(r["seed"]) == seed and r["arm"] == arm)["costs"]["search"],
                "total": compact[seed][arm]["costs"],
            } for arm in ARMS}
            for seed in protocol.seeds
        },
        "aggregate_by_arm": {
            arm: {
                "mean_total_wall_seconds": aggregate[arm]["mean_total_wall_seconds"],
                "mean_parameter_tokens": aggregate[arm]["mean_parameter_tokens"],
                "mean_estimated_flops": aggregate[arm]["mean_estimated_flops"],
                "mean_peak_device_memory_mb": aggregate[arm]["mean_peak_device_memory_mb"],
                "mean_peak_process_memory_mb": aggregate[arm]["mean_peak_process_memory_mb"],
                "mean_peak_disk_mb": aggregate[arm]["mean_peak_disk_mb"],
            }
            for arm in ARMS
        },
    }

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "protocol_sha256": protocol.protocol_sha256,
        "protocol": protocol.to_dict(),
        "arms": {arm: ARM_DEFINITIONS[arm] for arm in ARMS},
        "results": results,
        "per_seed": per_seed,
        "learning_curves": learning_curves,
        "parameter_growth": parameter_growth,
        "memory_usage": memory_usage,
        "functional_accuracy": functional,
        "paired_baseline_comparisons": {
            "matched_tokens": matched_tokens["paired_comparisons"],
            "matched_compute": matched_compute["paired_comparisons_D_vs_each_baseline"],
        },
        "matched_tokens": matched_tokens,
        "matched_compute": matched_compute,
        "aggregate": aggregate,
        "screening_gate": screening_gate,
        "cost_accounting": cost_accounting,
        "workspace_budget_usage": (
            _load_budget_state(workspace) if _budget_path(workspace).exists() else None),
        "notes": [
            "Paired seeds: " + ", ".join(str(seed) for seed in protocol.seeds),
            "Matched-token comparisons use the equal input-token budget; matched-compute "
            "comparisons use shared cumulative parameter-token thresholds.",
            "Parameter-token work and estimated FLOPs are proxies, not exact FLOPs.",
            "Development selection uses validation loss only; audit and final suites are "
            "evaluated after all models are frozen.",
            "Three seeds are exploratory; no policy promotion or RSI claim is made.",
        ],
    }
    _atomic_write_json(workspace / "report.json", report)
    _atomic_write_json(workspace / "results.json", report)
    if output_path is not None:
        out = Path(output_path)
        if out.resolve() != (workspace / "report.json").resolve():
            _atomic_write_json(out, report)
    return report
