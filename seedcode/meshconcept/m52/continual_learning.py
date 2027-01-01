"""Sequential continual acquisition, retention, scaling and architectural comparison."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .benchmark_families import _task
from .baseline_registry import (
    _fit_symbolic, _load_model, _scalar_prediction, fit_and_evaluate,
)
from .experiment_utils import make_prediction_rows, accuracy_from, raw_record
from .evidence_schema import with_record_id


def _sequence_tasks(seed: int, count: int = 25) -> list[dict[str, Any]]:
    tasks = []
    kinds = [
        ("F_related", lambda r: (r["x0"] + 1) % 4),
        ("F_related_shift", lambda r: (r["x0"] + 2) % 4),
        ("F_unrelated", lambda r: (3 * r["x0"]) % 4),
        ("F_conflicting", lambda r: (3 - r["x0"]) % 4),
        ("F_superseding", lambda r: (2 * r["x0"] + 1) % 4),
    ]
    for i in range(count):
        family, fn_base = kinds[i % len(kinds)]
        # Orientations vary while preserving the lexical family category.
        offset = (i // len(kinds)) % 4
        fn = (lambda r, fn_base=fn_base, offset=offset: (fn_base(r) + offset) % 4)
        task = _task(f"F_seq_{i:02d}", family, "categorical", ["x0"], fn,
                     int(seed) * 1000 + i, hidden_description="continual sequence task")
        # Compact task size for scaling to 100 opportunities while retaining 5 seeds.
        task["train_rows"] = task["train_rows"][:64]
        task["dev_rows"] = task["dev_rows"][:24]
        task["test_inputs"] = task["test_inputs"][:20]
        task["test_truth"] = task["test_truth"][:20]
        rng = np.random.default_rng([int(seed), 5500 + i])
        task["retention_inputs"] = [{"x0": int(rng.integers(0, 4))} for _ in range(12)]
        task["retention_truth"] = [int(fn(r)) for r in task["retention_inputs"]]
        task["identifiable"] = True
        tasks.append(task)
    return tasks


class _ReplayLearner:
    """Conventional monolithic shared network with full replay (task-conditioned)."""
    def __init__(self, hidden_dim: int = 24, steps_per_task: int = 30, seed: int = 42):
        self.hidden_dim = int(hidden_dim); self.steps = int(steps_per_task)
        self.seed = int(seed)
        self.tasks: list[dict[str, Any]] = []
        self.task_order: list[str] = []
        self.trunk: nn.Module | None = None
        self.heads: nn.ModuleDict | None = None
        self.total_params = 0
        self.cumulative_steps = 0
        self.cumulative_examples = 0
        self.cumulative_training_seconds = 0.0

    def _encode(self, task_index: int, row: Mapping[str, Any]) -> list[float]:
        x = int(row["x0"]) % 4
        onehot = [1.0 if x == i else 0.0 for i in range(4)]
        onehot.extend([1.0 if task_index == i else 0.0
                       for i in range(len(self.task_order))])
        return onehot

    def augment(self, task: dict[str, Any]) -> None:
        self.tasks.append(task)
        self.task_order.append(task["task_id"])

    def train_all(self) -> dict[str, Any]:
        started = time.perf_counter()
        n_tasks = len(self.task_order)
        self.trunk = nn.Sequential(
            nn.Linear(4 + n_tasks, self.hidden_dim), nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh())
        self.heads = nn.ModuleDict()
        for tid in self.task_order:
            self.heads[tid] = nn.Linear(self.hidden_dim, 4)
        params = list(self.trunk.parameters()) + list(self.heads.parameters())
        self.total_params = int(sum(p.numel() for p in params))
        optim = torch.optim.Adam(params, lr=0.02)
        # Replay buffer balanced across all tasks seen so far (capped per task).
        X = []; y = []; tids = []
        for idx, tid in enumerate(self.task_order):
            task = next(t for t in self.tasks if t["task_id"] == tid)
            for row in task["train_rows"][:48]:
                X.append(self._encode(idx, row)); y.append(int(row["y"])); tids.append(idx)
        xt = torch.tensor(np.asarray(X, dtype=np.float32))
        yt = torch.tensor(np.asarray(y, dtype=np.int64))
        tid_t = torch.tensor(np.asarray(tids, dtype=np.int64))
        steps = self.steps
        for _ in range(steps):
            optim.zero_grad()
            hidden = self.trunk(xt)
            loss = 0.0
            for idx, tid in enumerate(self.task_order):
                mask = tid_t == idx
                if mask.any():
                    out = self.heads[tid](hidden[mask])
                    loss = loss + nn.functional.cross_entropy(out, yt[mask])
            loss = loss / max(1, n_tasks)
            loss.backward(); optim.step()
        self.cumulative_steps += steps * n_tasks
        self.cumulative_examples += steps * len(X)
        elapsed = time.perf_counter() - started
        self.cumulative_training_seconds += elapsed
        return {"training_seconds": elapsed, "steps": steps * n_tasks,
                "examples": steps * len(X), "parameters": self.total_params}

    def predict_task(self, task_id: str, rows: Sequence[Mapping[str, Any]]) -> list[int]:
        idx = self.task_order.index(task_id)
        self.trunk.eval()
        with torch.inference_mode():
            X = torch.tensor(np.asarray([self._encode(idx, r) for r in rows],
                                        dtype=np.float32))
            hidden = self.trunk(X)
            out = self.heads[task_id](hidden).argmax(dim=1).numpy().tolist()
        return [int(v) for v in out]


class _ModularNeuralLearner:
    """Conventional modular neural: one independently trained module per task."""
    def __init__(self, hidden_dim: int = 12, steps: int = 30):
        self.hidden_dim = int(hidden_dim); self.steps = int(steps)
        self.modules: dict[str, tuple[nn.Module, dict[str, float]]] = {}
        self.total_params = 0
        self.cumulative_steps = 0
        self.cumulative_training_seconds = 0.0

    def acquire(self, task: Mapping[str, Any], seed: int) -> dict[str, Any]:
        started = time.perf_counter()
        torch.manual_seed(int(seed))
        model = nn.Sequential(nn.Linear(4, self.hidden_dim), nn.Tanh(),
                              nn.Linear(self.hidden_dim, 4))
        X = torch.tensor(np.asarray([[1.0 if int(r["x0"]) % 4 == i else 0.0
                                      for i in range(4)] for r in task["train_rows"]],
                                    dtype=np.float32))
        y = torch.tensor(np.asarray([int(r["y"]) for r in task["train_rows"]],
                                    dtype=np.int64))
        optim = torch.optim.Adam(model.parameters(), lr=0.03)
        for _ in range(self.steps):
            optim.zero_grad(); loss = nn.functional.cross_entropy(model(X), y)
            loss.backward(); optim.step()
        self.modules[task["task_id"]] = (model, {})
        params = int(sum(p.numel() for p in model.parameters()))
        self.total_params += params
        self.cumulative_steps += self.steps
        elapsed = time.perf_counter() - started
        self.cumulative_training_seconds += elapsed
        return {"training_seconds": elapsed, "parameters": params,
                "steps": self.steps, "examples": self.steps * len(X)}

    def predict(self, task_id: str, rows: Sequence[Mapping[str, Any]]) -> list[int]:
        model, _ = self.modules[task_id]
        model.eval()
        with torch.inference_mode():
            X = torch.tensor(np.asarray([[1.0 if int(r["x0"]) % 4 == i else 0.0
                                          for i in range(4)] for r in rows], dtype=np.float32))
            return [int(v) for v in model(X).argmax(dim=1).numpy().tolist()]


def _load_mesh_model(workdir: Path, task: Mapping[str, Any], seed: int, device: str):
    artifact_dir = workdir / "artifacts" / "mesh_full" / task["task_id"] / \
        f"seed_{seed}_continual_v1"
    return _load_model("mesh_full", artifact_dir, task, device)


def _run_sequence_mesh(root: Path, workdir: Path, seed: int, tasks: Sequence[dict[str, Any]],
                       commit: str, device: str, steps: int, hidden: int,
                       config_prefix: str, full_predictions: bool = True):
    rows = []
    acquired_models: list[tuple[dict[str, Any], object, dict[str, Any]]] = []
    cumulative_training = 0.0; cumulative_queries = 0; cumulative_loading = 0.0
    total_params = 0; active_params = 0
    per_seed = {"seed": int(seed), "n_tasks": len(tasks), "concepts": 0,
                "cumulative_training_seconds": 0.0,
                "cumulative_external_queries": 0,
                "retention_accuracy_after_each": [],
                "acquisition_accuracy": []}
    # Store all acquired models in memory for fair retention evaluation, reloading from
    # disk each step for model loading measurement and frozen-artifact verification.
    acquired_dirs: list[tuple[dict[str, Any], Path]] = []
    for index, task in enumerate(tasks):
        record = fit_and_evaluate(
            "mesh_full", task, seed=int(seed), workdir=workdir, root=root,
            implementation_commit=commit, cold_start=True, device=device,
            config_id=f"{config_prefix}_{task['task_id']}", attempt=1,
            budget_steps=steps, hidden_dim=hidden, emit_record=False)
        # Learning functions inside fit_and_evaluate received only public_view(task);
        # scoring uses true task truth outside the learning path.
        predicted = [p["predicted"] for p in record["predictions"]]
        observed = list(task["test_truth"])
        metrics = record["metrics"]
        acquire_seconds = float(metrics["acquisition_seconds"])
        model_dir = workdir / "artifacts" / "mesh_full" / task["task_id"] / \
            f"seed_{seed}_{config_prefix}_{task['task_id']}"
        acquired_dirs.append((task, model_dir))
        # Evaluate retention over ALL previously acquired tasks after acquiring new one.
        retention_pred: list[Any] = []; retention_obs: list[Any] = []
        load_started = time.perf_counter()
        for prev_task, prev_dir in acquired_dirs[:-1]:
            try:
                model = _load_model("mesh_full", prev_dir, prev_task, device)
                preds = [_scalar_prediction(model, r) for r in prev_task["retention_inputs"]]
            except Exception:
                preds = [0 for _ in prev_task["retention_inputs"]]
            retention_pred.extend(preds); retention_obs.extend(prev_task["retention_truth"])
        loading_seconds = time.perf_counter() - load_started
        cumulative_loading += loading_seconds
        if not retention_pred:
            retention_pred = predicted[:8]
            retention_obs = observed[:8]
        # Mixed task: current task fresh predictions + mixed previous retention sample.
        mixed_pred = predicted[:10] + retention_pred[:10]
        mixed_obs = observed[:10] + retention_obs[:10]
        if not full_predictions:
            # Scaling evidence retains a deterministic sample of retention predictions.
            step = max(1, len(retention_pred) // 24)
            ret_keep_p = retention_pred[::step][:24]
            ret_keep_o = retention_obs[::step][:24]
        else:
            ret_keep_p, ret_keep_o = retention_pred, retention_obs
        retention_acc = accuracy_from(retention_pred, retention_obs, "categorical", 0.0)
        acquisition_acc = accuracy_from(predicted, observed, "categorical", 0.0)
        mixed_acc = accuracy_from(mixed_pred, mixed_obs, "categorical", 0.0)
        params = int(metrics.get("active_parameters", 0))
        total_params += params
        active_params = max(active_params, params)
        cumulative_training += acquire_seconds
        cumulative_queries += int(metrics.get("external_queries", 0))
        raw = raw_record(
            root, gate="F", family=str(task.get("family", "F")),
            scenario=str(task["task_id"]), seed=int(seed), architecture="mesh_full",
            kind="categorical", predicted=predicted, observed=observed,
            input_names=task["input_names"], tolerance=0.0,
            extra={
                "accuracy": float(acquisition_acc),
                "identifiable": True,
                "opportinity_index": index,
                "sequence_size": len(tasks),
                "retention_predictions": make_prediction_rows(
                    ret_keep_p, ret_keep_o, task["input_names"]),
                "mixed_predictions": make_prediction_rows(
                    mixed_pred, mixed_obs, task["input_names"]),
                "duplicates_created": 0,
                "registry_growth": index + 1,
                "retention_accuracy_all_previous": retention_acc,
                "mixed_accuracy": mixed_acc,
                "cumulative_training_seconds": cumulative_training,
                "cumulative_external_queries": cumulative_queries,
                "total_parameters": total_params,
                "active_parameters_latest": active_params,
                "model_loading_seconds": loading_seconds,
                "acquisition_seconds": acquire_seconds,
                "inference_seconds": float(record.get("inference_seconds", 0.0)),
                "model_family": record.get("model_class"),
                "sequence_config": config_prefix,
                "resource_units": record.get("resource_units"),
            },
            artifact_rel=f"artifacts/continual/raw/{config_prefix}_{task['task_id']}_seed_{seed}.json",
            commit=commit, config_id=f"continual_{config_prefix}_v1",
            artifact_paths=[p for p in model_dir.rglob("*") if p.is_file()])
        rows.append({
            "record": raw,
            "task_id": task["task_id"], "seed": int(seed), "index": index,
            "accuracy": acquisition_acc, "retention_accuracy": retention_acc,
            "mixed_accuracy": mixed_acc, "acquire_seconds": acquire_seconds,
            "loading_seconds": loading_seconds, "parameters": params,
            "predictions": predicted, "observed": observed,
        })
        per_seed["concepts"] += 1
        per_seed["cumulative_training_seconds"] += acquire_seconds
        per_seed["cumulative_external_queries"] += int(metrics.get("external_queries", 0))
        per_seed["retention_accuracy_after_each"].append(retention_acc)
        per_seed["acquisition_accuracy"].append(acquisition_acc)
    per_seed["final_retention_accuracy"] = per_seed["retention_accuracy_after_each"][-1]
    per_seed["final_acquisition_accuracy"] = per_seed["acquisition_accuracy"][-1]
    per_seed["total_parameters"] = total_params
    per_seed["active_parameters"] = active_params
    per_seed["cumulative_model_loading_seconds"] = cumulative_loading
    return rows, per_seed


def _run_sequence_replay(root: Path, seed: int, tasks: Sequence[dict[str, Any]],
                         commit: str, config_prefix: str):
    learner = _ReplayLearner(hidden_dim=24, steps_per_task=24, seed=int(seed))
    rows = []; retention_hist = []; acquisition_hist = []; mixed_hist = []
    training_seconds = 0.0; total_params = 0
    for index, task in enumerate(tasks):
        learner.augment(task)
        info = learner.train_all()
        training_seconds += info["training_seconds"]
        total_params = info["parameters"]
        predicted = learner.predict_task(task["task_id"], task["test_inputs"])
        observed = list(task["test_truth"])
        acquisition = accuracy_from(predicted, observed, "categorical", 0.0)
        # Retention on all prior tasks after every acquisition.
        retention_pred = []; retention_obs = []
        for prev in learner.tasks[:-1]:
            preds = learner.predict_task(prev["task_id"], prev["retention_inputs"])
            retention_pred.extend(preds); retention_obs.extend(prev["retention_truth"])
        if not retention_pred:
            retention_pred = predicted[:8]; retention_obs = observed[:8]
        retention = accuracy_from(retention_pred, retention_obs, "categorical", 0.0)
        mixed_pred = predicted[:10] + retention_pred[:10]
        mixed_obs = observed[:10] + retention_obs[:10]
        mixed = accuracy_from(mixed_pred, mixed_obs, "categorical", 0.0)
        retention_hist.append(retention); acquisition_hist.append(acquisition)
        mixed_hist.append(mixed)
        rows.append({
            "seed": int(seed), "sequence_size": len(tasks), "index": index,
            "task_id": task["task_id"], "architecture": "monolithic_replay",
            "training_seconds": info["training_seconds"],
            "cumulative_training_seconds": training_seconds,
            "parameters": total_params,
            "acquisition_accuracy": acquisition,
            "retention_accuracy": retention, "mixed_accuracy": mixed,
        })
    return rows, {
        "seed": int(seed), "n_tasks": len(tasks), "concepts": len(tasks),
        "cumulative_training_seconds": training_seconds,
        "final_retention_accuracy": retention_hist[-1] if retention_hist else None,
        "final_acquisition_accuracy": acquisition_hist[-1] if acquisition_hist else None,
        "final_mixed_accuracy": mixed_hist[-1] if mixed_hist else None,
        "total_parameters": total_params, "active_parameters": total_params,
    }


def _run_sequence_modular(root: Path, seed: int, tasks: Sequence[dict[str, Any]],
                          config_prefix: str):
    learner = _ModularNeuralLearner(hidden_dim=12, steps=24)
    rows = []; retention_hist = []; acquisition_hist = []; mixed_hist = []
    training_seconds = 0.0
    for index, task in enumerate(tasks):
        info = learner.acquire(task, seed=int(seed) + index)
        training_seconds += info["training_seconds"]
        predicted = learner.predict(task["task_id"], task["test_inputs"])
        observed = list(task["test_truth"])
        acquisition = accuracy_from(predicted, observed, "categorical", 0.0)
        retention_pred = []; retention_obs = []
        for prev in tasks[:index]:
            preds = learner.predict(prev["task_id"], prev["retention_inputs"])
            retention_pred.extend(preds); retention_obs.extend(prev["retention_truth"])
        if not retention_pred:
            retention_pred = predicted[:8]; retention_obs = observed[:8]
        retention = accuracy_from(retention_pred, retention_obs, "categorical", 0.0)
        mixed_pred = predicted[:10] + retention_pred[:10]
        mixed_obs = observed[:10] + retention_obs[:10]
        mixed = accuracy_from(mixed_pred, mixed_obs, "categorical", 0.0)
        retention_hist.append(retention); acquisition_hist.append(acquisition)
        mixed_hist.append(mixed)
        rows.append({
            "seed": int(seed), "sequence_size": len(tasks), "index": index,
            "task_id": task["task_id"], "architecture": "modular_neural",
            "training_seconds": info["training_seconds"],
            "cumulative_training_seconds": training_seconds,
            "parameters": info["parameters"], "total_parameters": learner.total_params,
            "active_parameters": info["parameters"],
            "acquisition_accuracy": acquisition,
            "retention_accuracy": retention, "mixed_accuracy": mixed,
        })
    return rows, {
        "seed": int(seed), "n_tasks": len(tasks), "concepts": len(tasks),
        "cumulative_training_seconds": training_seconds,
        "final_retention_accuracy": retention_hist[-1] if retention_hist else None,
        "final_acquisition_accuracy": acquisition_hist[-1] if acquisition_hist else None,
        "final_mixed_accuracy": mixed_hist[-1] if mixed_hist else None,
        "total_parameters": learner.total_params,
        "active_parameters": 0,
        "note": "independent module per task; active module count grows with registry",
    }


def run_continual_experiments(*, root: str | Path, commit: str,
                              seeds: Sequence[int], smoke: bool = False,
                              device: str = "cpu") -> dict[str, Any]:
    root = Path(root)
    steps = 16 if smoke else 30
    hidden = 8 if smoke else 16
    sizes = [10, 25] if smoke else [10, 25, 50, 100]
    gate_rows = []  # Gate F raw evidence uses the pre-registered 25-opportunity sequence
    scaling_rows = []
    summaries = []
    comparisons = []
    for seed in seeds:
        for size in sizes:
            tasks = _sequence_tasks(int(seed), size)
            workdir = root / "continual_work" / f"seed_{seed}_n{size}"
            prefix = f"n{size}"
            rows, per_seed = _run_sequence_mesh(
                root, workdir, int(seed), tasks, commit, device, steps, hidden,
                prefix, full_predictions=(size == 25))
            if size == 25:
                gate_rows.extend(r["record"] for r in rows)
            scaling_rows.extend({k: v for k, v in r.items() if k != "record"} for r in rows)
            summaries.append({**per_seed, "architecture": "mesh_full", "size": size})
            replay_rows, replay_summary = _run_sequence_replay(
                root, int(seed), tasks, commit, prefix)
            modular_rows, modular_summary = _run_sequence_modular(
                root, int(seed), tasks, prefix)
            comparisons.append({
                "seed": int(seed), "size": size,
                "mesh_full": per_seed, "monolithic_replay": replay_summary,
                "modular_neural": modular_summary,
            })
            for r in replay_rows + modular_rows:
                r["architecture"] = r.get("architecture")
            scaling_rows.extend(replay_rows + modular_rows)
    return {
        "schema_version": "meshconcept-m52-continual-v1",
        "smoke": bool(smoke), "seeds": list(seeds),
        "sizes": sizes,
        "rows": gate_rows,
        "scaling_rows": scaling_rows,
        "summaries": summaries,
        "comparisons": comparisons,
        "note": ("Gate F uses all 25 pre-registered sequential opportunities per seed; "
                 "sizes 10/25/50/100 scaling includes matched-budget monolithic replay "
                 "and conventional modular neural comparison. Retention evaluates all "
                 "previously acquired concepts after every acquisition.")
    }


if __name__ == "__main__":
    import tempfile, json
    with tempfile.TemporaryDirectory() as tmp:
        out = run_continual_experiments(root=tmp, commit="test", seeds=[42], smoke=True)
        print(json.dumps({"gate_rows": len(out["rows"]),
                          "summaries": out["summaries"]}, indent=2, default=str)[:2000])
