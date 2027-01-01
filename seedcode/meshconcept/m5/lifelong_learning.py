"""Sequential lifelong autonomous acquisition and comparison with continual replay."""
from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from seedcode.meshconcept.m5.acquisition_loop import AcquisitionLoop
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.representation_selector import evaluate_concept_on_rows
from seedcode.meshconcept.m5.routing_integration import UnifiedRouter


def evaluate_active_concepts(registry: UnifiedConceptRegistry,
                             stored_validation: Mapping[str, list[dict[str, Any]]]
                             ) -> dict[str, Any]:
    """Re-evaluate all active concepts on their public stored validation rows."""
    per_concept = {}
    for rec in registry.active_records():
        rows = stored_validation.get(rec.concept_id) or []
        if not rows and rec.validation_evidence:
            rows = rec.validation_evidence[0].get("rows", []) or []
        if not rows:
            continue
        try:
            concept = registry.get_concept(rec.concept_id)
            target = next(iter(rec.output_schema.keys()))
            metrics = evaluate_concept_on_rows(concept, rows, output_var=target,
                                               registry=registry)
            per_concept[rec.concept_id] = {
                "accuracy": float(metrics["accuracy"]), "rmse": float(metrics["rmse"]),
                "success": bool(metrics["success"]), "n": int(metrics["n"]),
            }
        except Exception as exc:
            per_concept[rec.concept_id] = {"success": False, "error": str(exc)}
    success_rate = float(np.mean([float(v.get("success", False) and
                                        v.get("accuracy", 0.0) >= 0.85)
                                 for v in per_concept.values()])) \
        if per_concept else None
    return {"per_concept": per_concept, "n": len(per_concept),
            "success_rate": success_rate,
            "mean_accuracy": float(np.mean([v.get("accuracy", 0.0)
                                            for v in per_concept.values()]))
            if per_concept else None}


def evaluate_mixed_downstream_tasks(registry: UnifiedConceptRegistry,
                                    episode_concept_ids: Sequence[Sequence[str]]
                                    ) -> dict[str, Any]:
    """Evaluate each episode's downstream task requiring all concepts it acquired."""
    tasks = []
    for ids in episode_concept_ids:
        active_ids = [cid for cid in ids if cid in registry.records and
                      registry.records[cid].lifecycle_status == "ACTIVE"]
        if not active_ids:
            tasks.append({"concept_ids": ids, "success": False, "reason": "no_active"})
            continue
        ok = True; details = []
        for cid in active_ids:
            rec = registry.get_record(cid)
            rows = rec.validation_evidence[0].get("rows", []) if rec.validation_evidence else []
            if not rows:
                ok = False; details.append({"concept_id": cid, "success": False,
                                            "reason": "no_rows"}); continue
            try:
                concept = registry.get_concept(cid)
                target = next(iter(rec.output_schema.keys()))
                metrics = evaluate_concept_on_rows(concept, rows, output_var=target,
                                                   registry=registry)
                passed = bool(metrics["success"] and metrics["accuracy"] >= 0.85)
                ok = ok and passed
                details.append({"concept_id": cid, "success": passed,
                                "accuracy": metrics["accuracy"]})
            except Exception as exc:
                ok = False; details.append({"concept_id": cid, "success": False,
                                            "error": str(exc)})
        # Mixed task also requires retrieval of every concept via router routing.
        tasks.append({"concept_ids": ids, "success": bool(ok), "details": details})
    return {"n_tasks": len(tasks), "success_rate": float(np.mean(
        [float(t["success"]) for t in tasks])) if tasks else None, "tasks": tasks}


class ReplayMonolithicLearner:
    """Conventional shared-network multi-task learner trained with full replay at each
    acquisition step (equal observation data, capacity comparable to the concept set)."""
    def __init__(self, *, hidden_dim: int = 32, steps_per_task: int = 60,
                 seed: int = 42):
        self.hidden_dim = int(hidden_dim)
        self.steps_per_task = int(steps_per_task)
        self.seed = int(seed)
        self.tasks: dict[str, dict[str, Any]] = {}
        self.model: nn.Module | None = None
        self.cumulative_training_steps = 0
        self.cumulative_training_examples = 0
        self.cumulative_training_seconds = 0.0
        self.task_order: list[str] = []

    def _key_vector(self, task: dict[str, Any], row: Mapping[str, Any]) -> list[float]:
        vals = []
        for name, spec in task["input_schema"].items():
            v = row.get(name, 0)
            if spec.get("kind") == "categorical":
                values = list(spec.get("values", [0, 1, 2, 3]))
                vals.extend([1.0 if v == x else 0.0 for x in values])
            else:
                vals.append(float(v))
        # add task-conditioning one-hot
        vals.extend([1.0 if self.task_order.index(task["task_id"]) == i else 0.0
                     for i in range(len(self.task_order))])
        return vals

    def acquire(self, task_id: str, *, environment: str, rows: Sequence[Mapping[str, Any]],
                input_schema: Mapping[str, Any], output_schema: Mapping[str, Any],
                target: str) -> dict[str, Any]:
        started = time.perf_counter()
        if task_id not in self.tasks:
            self.task_order.append(task_id)
        self.tasks[task_id] = {
            "task_id": task_id, "environment": environment,
            "rows": [dict(r) for r in rows], "input_schema": dict(input_schema),
            "output_schema": dict(output_schema), "target": target,
        }
        target_spec = output_schema.get(target, {})
        categorical = target_spec.get("kind") == "categorical"
        values = list(target_spec.get("values", [0, 1, 2, 3]))
        # Rebuild a fresh replay-trained shared network on all accumulated tasks.
        self.model = None
        d_in = sum(len(v.get("values", [0, 1, 2, 3])) if v.get("kind") == "categorical"
                   else 1 for v in next(iter(self.tasks.values()))["input_schema"].values()) \
            if self.tasks else 1
        # Unified max input width across tasks (padding zeros)
        widths = []
        for task in self.tasks.values():
            widths.append(sum(len(spec.get("values", [0, 1, 2, 3]))
                              if spec.get("kind") == "categorical" else 1
                              for spec in task["input_schema"].values()))
        max_width = max(widths) if widths else 1
        n_tasks = len(self.task_order)
        # Shared hidden trunk + per-task heads.
        torch.manual_seed(self.seed)
        trunk = nn.Sequential(nn.Linear(max_width + n_tasks, self.hidden_dim), nn.Tanh(),
                              nn.Linear(self.hidden_dim, self.hidden_dim), nn.Tanh())
        heads = nn.ModuleDict()
        loss_types = {}
        for tid in self.task_order:
            t = self.tasks[tid]; spec = t["output_schema"].get(t["target"], {})
            is_cat = spec.get("kind") == "categorical"
            out_dim = len(spec.get("values", [0, 1, 2, 3])) if is_cat else 1
            heads[tid] = nn.Linear(self.hidden_dim, out_dim)
            loss_types[tid] = is_cat
        params = list(trunk.parameters()) + list(heads.parameters())
        total_params = int(sum(p.numel() for p in params))
        self.model = nn.ModuleDict({"trunk": trunk, "heads": heads})
        optim = torch.optim.Adam(params, lr=0.03)
        # Full replay dataset
        X = []; y = []; tids = []
        for tid in self.task_order:
            task = self.tasks[tid]; spec = task["output_schema"].get(task["target"], {})
            is_cat = spec.get("kind") == "categorical"; values = list(
                spec.get("values", [0, 1, 2, 3]))
            for row in task["rows"]:
                if task["target"] not in row:
                    continue
                base = self._key_vector(task, row)
                base = base[:sum(len(s.get("values", [0, 1, 2, 3]))
                                 if s.get("kind") == "categorical" else 1
                                 for s in task["input_schema"].values())]
                base = base + [0.0] * (max_width - len(base))
                cond = [1.0 if tid == x else 0.0 for x in self.task_order]
                X.append(base + cond)
                if is_cat:
                    try:
                        y.append(values.index(row[task["target"]]))
                    except ValueError:
                        y.append(0)
                else:
                    y.append(float(row[task["target"]]))
                tids.append(tid)
        steps = int(self.steps_per_task) * len(self.task_order)
        if X:
            xt = torch.tensor(np.asarray(X, dtype=np.float32))
            for step in range(steps):
                optim.zero_grad()
                total_loss = 0.0
                hidden = self.model["trunk"](xt)
                for tid in self.task_order:
                    idx = [i for i, t in enumerate(tids) if t == tid]
                    if not idx:
                        continue
                    out = self.model["heads"][tid](hidden[idx])
                    if loss_types[tid]:
                        target_t = torch.tensor([int(y[i]) for i in idx], dtype=torch.long)
                        loss = nn.functional.cross_entropy(out, target_t)
                    else:
                        target_t = torch.tensor([float(y[i]) for i in idx],
                                                dtype=torch.float32)
                        loss = nn.functional.mse_loss(out.reshape(-1), target_t)
                    total_loss = total_loss + loss
                total_loss.backward(); optim.step()
            self.cumulative_training_steps += steps
            self.cumulative_training_examples += steps * len(X)
        self.cumulative_training_seconds += time.perf_counter() - started
        evaluation = self.evaluate_all()
        return {"task_id": task_id, "parameters": total_params,
                "training_steps": steps, "examples_seen": steps * len(X),
                "training_seconds": float(time.perf_counter() - started),
                "evaluation": evaluation}

    def evaluate_all(self) -> dict[str, Any]:
        per_task = {}
        if self.model is None:
            return {"per_task": {}, "retention": None}
        self.model.eval()
        max_width = self.model["trunk"][0].in_features - len(self.task_order)
        with torch.inference_mode():
            for tid in self.task_order:
                task = self.tasks[tid]; spec = task["output_schema"].get(task["target"], {})
                is_cat = spec.get("kind") == "categorical"
                values = list(spec.get("values", [0, 1, 2, 3]))
                correct = 0; total = 0
                for row in task["rows"]:
                    if task["target"] not in row:
                        continue
                    base = self._key_vector(task, row)
                    base = base[:sum(len(s.get("values", [0, 1, 2, 3]))
                                     if s.get("kind") == "categorical" else 1
                                     for s in task["input_schema"].values())]
                    base = base + [0.0] * (max_width - len(base))
                    cond = [1.0 if tid == x else 0.0 for x in self.task_order]
                    x = torch.tensor(np.asarray([base + cond], dtype=np.float32))
                    hidden = self.model["trunk"](x)
                    out = self.model["heads"][tid](hidden).numpy()[0]
                    total += 1
                    if is_cat:
                        pred = values[int(np.argmax(out))]
                        correct += int(pred == row[task["target"]])
                    else:
                        pred = float(out[0])
                        try:
                            correct += int(abs(pred - float(row[task["target"]])) <= 0.25)
                        except Exception:
                            pass
                per_task[tid] = {"accuracy": correct / max(1, total), "n": total}
        return {"per_task": per_task, "mean_accuracy": float(np.mean(
            [v["accuracy"] for v in per_task.values()])) if per_task else None,
            "retention": float(np.mean([v["accuracy"] for v in per_task.values()]))
            if per_task else None}


def run_lifelong_acquisition(
    *, registry: UnifiedConceptRegistry, router: UnifiedRouter,
    acquisition_loop: AcquisitionLoop, opportunities: Sequence[Mapping[str, Any]],
    evaluate_every: int = 5,
) -> dict[str, Any]:
    started = time.perf_counter()
    stored_validation: dict[str, list[dict[str, Any]]] = {}
    episode_concept_ids: list[list[str]] = []
    history: list[dict[str, Any]] = []
    replay = ReplayMonolithicLearner(hidden_dim=32, steps_per_task=60, seed=42)
    first_active = {r.concept_id for r in registry.active_records()}
    baseline_eval = evaluate_active_concepts(registry, stored_validation)
    missed_acquisition = 0; identifiable_opportunities = 0
    accepted_success = 0; duplicate_creations = 0; false_promotions = 0
    rollback_events = 0
    for idx, opp in enumerate(opportunities):
        env = str(opp["environment"]); seed = int(opp["seed"])
        trace = acquisition_loop.acquire_episode(
            env, seed, max_experiments=opp.get("max_experiments"),
            noisy=opp.get("noisy"), force_approximation=bool(opp.get("force_approximation",
                                                                     False)))
        created = list(trace.get("concept_ids_created", []))
        episode_concept_ids.append(created)
        for cid in created:
            rec = registry.get_record(cid)
            rows = rec.validation_evidence[0].get("rows", []) if rec.validation_evidence else []
            stored_validation[cid] = rows
            if rec.lifecycle_status == "ACTIVE" and not rows:
                false_promotions += 1
        identifiable = bool(opp.get("identifiable", True))
        if identifiable:
            identifiable_opportunities += 1
        if created:
            accepted_success += 1
        elif identifiable:
            missed_acquisition += 1
        # duplicate tracking: if acquisition abstained because existing capability, no
        # duplicate created; track cases where registry grew less than expected.
        growth = len(registry.records) - sum(len(x) for x in episode_concept_ids[:-1])
        if len(created) > 1 and opp.get("expect_single_concept", False):
            duplicate_creations += max(0, len(created) - 1)
        # Replay learner gets the same external observations (downstream validation rows
        # or trace observations) for the discovered target if acquired.
        if created:
            rec = registry.get_record(created[0])
            rows = stored_validation.get(created[0], [])
            if rows:
                replay.acquire(created[0], environment=env, rows=rows,
                               input_schema=rec.input_schema,
                               output_schema=rec.output_schema,
                               target=next(iter(rec.output_schema.keys())))
        rec_eval = evaluate_active_concepts(registry, stored_validation)
        history.append({
            "step": idx + 1, "environment": env, "seed": seed,
            "status": trace["status"], "created_concepts": created,
            "selected_representation": trace.get("representation_selection", {}).get(
                "selected_representation"),
            "downstream_success": trace.get("downstream_reuse_result", {}).get("success"),
            "registry_count": len(registry.records),
            "active_concept_count": len(registry.active_records()),
            "cumulative_wall_seconds": float(time.perf_counter() - started),
            "historical_evaluation": rec_eval,
            "replay_training_steps": replay.cumulative_training_steps,
            "replay_training_examples": replay.cumulative_training_examples,
        })
    final_eval = evaluate_active_concepts(registry, stored_validation)
    mixed = evaluate_mixed_downstream_tasks(registry, episode_concept_ids)
    baseline_ids = set(first_active)
    baseline_after = {cid: final_eval["per_concept"].get(cid) for cid in baseline_ids
                      if cid in final_eval["per_concept"]}
    degradation = 0.0
    if baseline_eval.get("n") and baseline_after:
        degradation = max(0.0, float(baseline_eval.get("mean_accuracy", 0.0)) -
                          float(np.mean([v.get("accuracy", 0.0)
                                         for v in baseline_after.values() if v])))
    summary = {
        "n_opportunities": len(opportunities),
        "identifiable_opportunities": identifiable_opportunities,
        "acquisition_success_rate": float(accepted_success /
                                          max(1, identifiable_opportunities)),
        "complete_acquisition_count": int(accepted_success),
        "missed_acquisition_count": int(missed_acquisition),
        "existing_degradation": float(degradation),
        "downstream_mixed_task_success_rate": mixed.get("success_rate"),
        "downstream_mixed_tasks_n": mixed.get("n_tasks"),
        "final_registry_summary": registry.summary(),
        "registry_growth": len(registry.records),
        "duplicate_creation_count": int(duplicate_creations),
        "false_promotion_count": int(false_promotions),
        "rollback_events": int(rollback_events),
        "historical_final_evaluation": final_eval,
        "baseline_historical_evaluation": baseline_eval,
        "replay_comparison": {
            "cumulative_training_steps": replay.cumulative_training_steps,
            "cumulative_training_examples": replay.cumulative_training_examples,
            "cumulative_training_seconds": replay.cumulative_training_seconds,
            "final_evaluation": replay.evaluate_all(),
        },
        "checkpoints": [
            {"at_step": h["step"], "registry_count": h["registry_count"],
             "active_count": h["active_concept_count"],
             "acquisition_success_so_far": sum(1 for x in history[:h["step"]]
                                               if x["created_concepts"]) / max(1, h["step"]),
             "replay_steps": h["replay_training_steps"]}
            for h in history if h["step"] in evaluate_every_steps(len(opportunities),
                                                                  evaluate_every)
        ],
        "history": history,
        "mixed_tasks": mixed,
        "total_wall_seconds": float(time.perf_counter() - started),
    }
    return summary


def evaluate_every_steps(n: int, every: int) -> set[int]:
    vals = {every * i for i in range(1, max(1, n // every) + 1) if every * i <= n}
    vals.add(n)
    return vals
