"""Corrected composition evaluation: MeshConcept evaluated separately from baselines."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_controller import acquire, save_acquired_artifacts
from .acquisition_experiments import _artifact_main_rel, acquisition_resource_metrics, _zero_justifications
from .baseline_registry import fit_and_evaluate_m53, _train_warmup
from .benchmark_families import _task, public_view
from .concept_reuse import ConceptRegistry
from seedcode.meshconcept.m52.evidence_schema import RESOURCE_UNITS
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, raw_record, write_artifact

COMPOSITION_BASELINES = (
    "symbolic_cached", "symbolic_first_fallback", "independent_neural_matched",
    "original_m52_mesh",
)


def _components(seed: int, split: str):
    if split == "confirmation":
        f = lambda r: (int(r["x0"]) + 2) % 4
        g = lambda r: (1 - int(r["x0"])) % 4
        h = lambda r: (int(r["x0"]) + 2) % 4 if int(r["x1"]) < 2 else \
            (3 - int(r["x0"])) % 4
        tag = "holdout"
    else:
        f = lambda r: (int(r["x0"]) + 1) % 4
        g = lambda r: (3 - int(r["x0"])) % 4
        h = lambda r: (int(r["x0"]) + 1) % 4 if int(r["x1"]) >= 2 else \
            (3 - int(r["x0"])) % 4
        tag = "dev"
    return f, g, h, tag


def _composition_data(seed: int, split: str):
    f, g, h, tag = _components(int(seed), split)
    rng = np.random.default_rng([int(seed), 8100 if split == "development" else 8101])

    def f_task(r): return f(r)
    def g_task(r): return g(r)
    def h_task(r): return h(r)
    comp_tasks = [
        _task(f"comp_{tag}_f", "component", "categorical", ["x0"], f_task, seed + 11),
        _task(f"comp_{tag}_g", "component", "categorical", ["x0"], g_task, seed + 12),
        _task(f"comp_{tag}_h", "component", "categorical", ["x0", "x1"], h_task,
              seed + 13),
    ]
    test_cases = []
    for _ in range(48):
        x0 = int(rng.integers(0, 4)); x1 = int(rng.integers(0, 4))
        f_out = int(f({"x0": x0})); g_out = int(g({"x0": x0}))
        test_cases.append({
            "inputs": {"x0": x0, "x1": x1},
            "g_of_f": int(g({"x0": f_out})),
            "f_of_g": int(f({"x0": g_out})),
            "h_after_f": int(h({"x0": f_out, "x1": x1})),
            "h_swapped_after_f": int(h({"x0": x1, "x1": f_out})),
        })

    def make_rows(input_names, fn, n):
        rows = []
        for _ in range(n):
            row = {name: int(rng.integers(0, 4)) for name in input_names}
            row["y"] = int(fn(row))
            rows.append(row)
        return rows

    targets = []
    specs = [
        ("order_gf", "composition_order_gf", ["x0"],
         lambda r: int(g({"x0": f({"x0": int(r["x0"])})})),
         lambda t: t["g_of_f"], lambda t: {"x0": t["inputs"]["x0"]}, False, None),
        ("order_fg", "composition_order_fg", ["x0"],
         lambda r: int(f({"x0": g({"x0": int(r["x0"])})})),
         lambda t: t["f_of_g"], lambda t: {"x0": t["inputs"]["x0"]}, False, None),
        ("h_after_f", "composition_h_after_f", ["x0", "x1"],
         lambda r: int(h({"x0": f({"x0": int(r["x0"])}), "x1": int(r["x1"])})),
         lambda t: t["h_after_f"], lambda t: {"x0": t["inputs"]["x0"],
                                             "x1": t["inputs"]["x1"]}, False, None),
        ("role_swap", "composition_role_permutation", ["x0", "x1"],
         lambda r: int(h({"x0": int(r["x1"]), "x1": f({"x0": int(r["x0"])})})),
         lambda t: t["h_swapped_after_f"],
         lambda t: {"x0": t["inputs"]["x0"], "x1": t["inputs"]["x1"]}, True, None),
    ]
    for name, family, inputs, fn, truth_fn, input_fn, role_perm, _ in specs:
        train = make_rows(inputs, fn, 96)
        dev = make_rows(inputs, fn, 32)
        test_inputs = [input_fn(t) for t in test_cases]
        test_truth = [int(truth_fn(t)) for t in test_cases]
        task = _task(f"comp_{tag}_{name}", family, "categorical", inputs, fn,
                     seed + 100 + len(targets), hidden_description=f"composition {name}")
        task["train_rows"] = train; task["dev_rows"] = dev
        task["test_inputs"] = test_inputs; task["test_truth"] = test_truth
        task["role_permutation"] = bool(role_perm)
        task["train_input_keys"] = [f"train_{name}_{i}" for i in range(len(train))]
        task["test_input_keys"] = [f"test_{name}_{i}" for i in range(len(test_inputs))]
        targets.append(task)
    for depth in (1, 3, 5, 10, 20):
        def fn_depth(r, depth=depth):
            value = int(r["x0"])
            for _ in range(depth):
                value = int(f({"x0": value}))
            return value
        train = make_rows(["x0"], fn_depth, 80)
        dev = make_rows(["x0"], fn_depth, 24)
        test_inputs = [{"x0": t["inputs"]["x0"]} for t in test_cases]
        test_truth = [int(fn_depth({"x0": t["inputs"]["x0"]})) for t in test_cases]
        task = _task(f"comp_{tag}_depth_{depth}", "composition_depth", "categorical",
                     ["x0"], fn_depth, seed + 300 + depth,
                     hidden_description=f"composition depth {depth}")
        task["train_rows"] = train; task["dev_rows"] = dev
        task["test_inputs"] = test_inputs; task["test_truth"] = test_truth
        task["depth"] = depth
        task["train_input_keys"] = [f"train_depth{depth}_{i}" for i in range(len(train))]
        task["test_input_keys"] = [f"test_depth{depth}_{i}" for i in range(len(test_inputs))]
        targets.append(task)
    return comp_tasks, targets


def run_composition_experiments(*, root: str | Path, commit: str,
                                seeds: Sequence[int], split: str = "development",
                                smoke: bool = False, device: str = "cpu"
                                ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    started = time.perf_counter()
    acq_budget = 40 if smoke else 100
    acq_hidden = 12 if smoke else 24
    base_budget = 70 if smoke else 180
    base_hidden = 20 if smoke else 32
    rows = []
    summaries = []
    behavior = []
    work_root = root / f"composition_work_{split}"
    for seed in seeds:
        comp_tasks, targets = _composition_data(int(seed), split)
        registry = ConceptRegistry(work_root / f"seed_{seed}_registry", enabled=True)
        component_info = []
        for index, task in enumerate(comp_tasks):
            public = public_view(task)
            work = work_root / f"seed_{seed}_component_{index}"
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
            res = acquire(public, registry=registry, policy="adaptive",
                          device=device, seed=int(seed) + 700 + index,
                          budget_steps=acq_budget, hidden_dim=acq_hidden)
            save_acquired_artifacts(res, work / "artifact")
            component_info.append({"task_id": task["task_id"], "decision": res.decision,
                                   "accepted": res.accepted,
                                   "model_family": res.model_family,
                                   "registry_id": res.registry_id})
        for index, task in enumerate(targets):
            public = public_view(task)
            work = work_root / f"seed_{seed}_target_{task['task_id']}"
            if work.exists():
                shutil.rmtree(work, ignore_errors=True)
            res = acquire(public, registry=registry, policy="adaptive",
                          device=device, seed=int(seed) + 900 + index,
                          budget_steps=acq_budget, hidden_dim=acq_hidden)
            artifact_dir = work / "artifact"
            save_acquired_artifacts(res, artifact_dir)
            preds = list(res.predictions); obs = list(task["test_truth"])
            acc = float(accuracy_from(preds, obs, "categorical", 0.0))
            metrics = acquisition_resource_metrics(res, artifact_dir, public)
            trace_rel = None
            trace_path = artifact_dir / "decision_trace.json"
            if trace_path.exists():
                trace_rel = str(trace_path.resolve().relative_to(root.resolve())).replace("\\", "/")
            accepted_artifact = _artifact_main_rel(root, artifact_dir) if (
                res.accepted and res.model is not None) else None
            extra = {
                "accuracy": acc,
                "composition_family": task["family"],
                "depth": task.get("depth"),
                "role_permutation": bool(task.get("role_permutation", False)),
                "train_input_keys": list(task["train_input_keys"]),
                "test_input_keys": list(task["test_input_keys"]),
                "accepted_model_artifact": accepted_artifact,
                "decision": res.decision, "accepted": bool(res.accepted),
                "model_family": res.model_family, "expression": res.expression,
                "validation_accuracy": float(res.validation_accuracy),
                "stages_executed": list(res.stages_executed),
                "decisions": [t["decision"] for t in res.traces],
                "decision_trace_artifact": trace_rel,
                "cold_start": True,
                "resource_units": dict(RESOURCE_UNITS),
                **metrics,
            }
            artifact_paths = [p for p in artifact_dir.rglob("*") if p.is_file()]
            record = raw_record(
                root, gate="I", family=str(task["family"]),
                scenario=str(task["task_id"]), seed=int(seed),
                architecture="adaptive_m53_mesh", kind="categorical",
                predicted=preds, observed=obs,
                input_names=list(task["input_names"]), tolerance=0.0,
                extra=extra,
                artifact_rel=f"artifacts/composition/raw/adaptive/{split}/{task['task_id']}_seed_{seed}.json",
                commit=commit, config_id=f"m53_composition_{split}_v1",
                artifact_paths=artifact_paths)
            rows.append(record)
            summaries.append({
                "seed": int(seed), "architecture": "adaptive_m53_mesh",
                "task_id": task["task_id"], "family": task["family"],
                "depth": task.get("depth"), "role_permutation": bool(
                    task.get("role_permutation", False)),
                "accuracy": acc, "accepted": bool(res.accepted),
                "decision": res.decision, "model_family": res.model_family,
                "acquisition_seconds": float(res.acquisition_seconds),
                "stages": list(res.stages_executed),
                "components": component_info,
            })
            behavior.append((int(seed), task["task_id"], acc, res.model_family,
                             res.decision))
        # Per-architecture baseline composition evaluation on main + depth5 targets.
        baseline_targets = [t for t in targets
                            if t["family"] in ("composition_order_gf", "composition_order_fg",
                                               "composition_h_after_f",
                                               "composition_role_permutation",
                                               "composition_depth") and
                            (t["family"] != "composition_depth" or t.get("depth") == 5)]
        for arch in COMPOSITION_BASELINES:
            for index, task in enumerate(baseline_targets):
                res_b = fit_and_evaluate_m53(
                    arch, task, seed=int(seed), workdir=work_root / "baselines",
                    root=root, implementation_commit=commit, cold_start=True,
                    device=device, config_id=f"{split}_comp", budget_steps=base_budget,
                    hidden_dim=base_hidden, emit_record=False)
                preds = list(res_b["predictions"]); obs = list(task["test_truth"])
                acc = float(accuracy_from(preds, obs, "categorical", 0.0))
                art_files = list(res_b.get("artifact_files") or [])
                main_artifact = None
                for p in art_files:
                    if p.name == "model.json":
                        try:
                            main_artifact = str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
                        except ValueError:
                            main_artifact = str(p).replace("\\", "/")
                        break
                bm = res_b["metrics"]
                extra_b = {
                    "accuracy": acc,
                    "composition_family": task["family"],
                    "depth": task.get("depth"),
                    "role_permutation": bool(task.get("role_permutation", False)),
                    "train_input_keys": list(task["train_input_keys"]),
                    "test_input_keys": list(task["test_input_keys"]),
                    "accepted_model_artifact": main_artifact,
                    "decision": res_b["meta"].get("decision", "baseline_fit"),
                    "accepted": True,
                    "model_family": arch,
                    "validation_accuracy": acc,
                    "cold_start": True,
                    "resource_units": dict(RESOURCE_UNITS),
                    "zero_value_justification": _zero_justifications(
                        bm, "not applicable to baseline component training"),
                    **bm,
                }
                # zero_value_justification must be inside extra as well as metrics fields
                record_b = raw_record(
                    root, gate="I", family=str(task["family"]),
                    scenario=str(task["task_id"]), seed=int(seed),
                    architecture=arch, kind="categorical",
                    predicted=preds, observed=obs,
                    input_names=list(task["input_names"]), tolerance=0.0,
                    extra=extra_b,
                    artifact_rel=f"artifacts/composition/raw/{arch}/{split}/{task['task_id']}_seed_{seed}.json",
                    commit=commit, config_id=f"m53_composition_baseline_{split}_v1",
                    artifact_paths=art_files)
                rows.append(record_b)
                summaries.append({
                    "seed": int(seed), "architecture": arch,
                    "task_id": task["task_id"], "family": task["family"],
                    "depth": task.get("depth"), "accuracy": acc,
                    "accepted": True, "decision": "baseline_fit",
                    "model_family": arch,
                    "acquisition_seconds": float(bm.get("acquisition_seconds", 0.0)),
                    "stages": ["component_training"], "components": [],
                })
    # Per-architecture summary.
    per_arch = {}
    for row in summaries:
        arch = row["architecture"]
        bucket = per_arch.setdefault(arch, {"n": 0, "accuracies": [],
                                            "by_family": {}})
        bucket["n"] += 1
        bucket["accuracies"].append(float(row["accuracy"]))
        bucket["by_family"].setdefault(row["family"], []).append(float(row["accuracy"]))
    per_arch_summary = {}
    for arch, data in per_arch.items():
        per_arch_summary[arch] = {
            "n": data["n"],
            "mean_accuracy": float(np.mean(data["accuracies"])) if data["accuracies"] else None,
            "by_family_mean_accuracy": {
                fam: float(np.mean(vals)) for fam, vals in data["by_family"].items()},
        }
    wall = time.perf_counter() - started
    result = {
        "schema_version": "meshconcept-m53-composition-v1",
        "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
        "rows": rows, "summaries": summaries,
        "per_architecture": per_arch_summary,
        "adaptive_own_accuracy": float(np.mean([
            s["accuracy"] for s in summaries
            if s["architecture"] == "adaptive_m53_mesh"])) if any(
            s["architecture"] == "adaptive_m53_mesh" for s in summaries) else None,
        "wall_seconds": float(wall),
        "note": ("adaptive MeshConcept composes stored concepts/reusable abstractions on unseen "
                 "orderings, role permutation and depths 1/3/5/10/20; baselines are reported "
                 "separately and are never aggregated into MeshConcept's Gate I score"),
    }
    write_artifact(root, f"artifacts/composition/{split}_summary.json", result)
    return result
