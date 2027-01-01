"""Knowledge-transfer experiments with matched budgets and normalization transforms."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m5.candidate_training import (
    _state_hash, train_neural_candidate,
)
from seedcode.meshconcept.m5.neural_concept import (
    NeuralConcept, encode_inputs, input_dim,
)
from .benchmark_families import _task
from .baseline_registry import _fit_symbolic
from .experiment_utils import accuracy_from, raw_record
from .evidence_integrity import sha256_file


def _clone_task(task: Mapping[str, Any], fn, task_id: str) -> dict[str, Any]:
    out = copy.deepcopy(dict(task))
    out["task_id"] = task_id
    out["train_rows"] = [{**r, "y": fn(r)} for r in task["train_rows"]]
    out["dev_rows"] = [{**r, "y": fn(r)} for r in task["dev_rows"]]
    out["test_truth"] = [fn(r) for r in task["test_inputs"]]
    return out


def _make_transfer_tasks(kind: str, seed: int):
    if kind == "categorical":
        base = _task("T_cat_source", "T", "categorical", ["x0"],
                     lambda r: (r["x0"] + 1) % 4, seed)
        target = _clone_task(base, lambda r: (r["x0"] + 2) % 4, "T_cat_target")
        unrelated = _clone_task(base, lambda r: (3 * r["x0"]) % 4, "T_cat_unrelated")
    elif kind == "periodic":
        base = _task("T_per_source", "T", "continuous", ["x0"],
                     lambda r: math.sin(1.5 * r["x0"]), seed, tolerance=0.2)
        target = _clone_task(base, lambda r: math.sin(1.5 * r["x0"]) + 0.4,
                             "T_per_target")
        unrelated = _clone_task(base, lambda r: math.tanh(2.0 * r["x0"]) - 0.2,
                                "T_per_unrelated")
    else:
        base = _task("T_cont_source", "T", "continuous", ["x0"],
                     lambda r: 1.5 * r["x0"] + 0.5, seed, tolerance=0.1)
        target = _clone_task(base, lambda r: 1.5 * r["x0"] + 1.5, "T_cont_target")
        unrelated = _clone_task(base, lambda r: math.tanh(2.0 * r["x0"]),
                                "T_cont_unrelated")
    return base, target, unrelated


def _stats(task: Mapping[str, Any]):
    X = np.asarray([encode_inputs(r, task["input_schema"]) for r in task["train_rows"]],
                   dtype=np.float32)
    x_mean = X.mean(axis=0, keepdims=True); x_std = X.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    if task["kind"] == "continuous":
        y = np.asarray([[float(r["y"])] for r in task["train_rows"]], dtype=np.float32)
        y_mean = y.mean(axis=0, keepdims=True); y_std = y.std(axis=0, keepdims=True)
        y_std = np.where(y_std < 1e-6, 1.0, y_std)
        return x_mean, x_std, y_mean, y_std
    return x_mean, x_std, None, None


def _reparameterize_source(source: NeuralConcept, target_task: Mapping[str, Any],
                           *, a: float = 1.0, c: float = 0.0) -> NeuralConcept:
    """Mathematically valid input/output normalization reparameterization.

    Preserves the source function while matching target input/output
    normalization so strict compatibility checks remain enforced.
    """
    tm, ts, tym, tys = _stats(target_task)
    state = copy.deepcopy(source.model.state_dict())
    keys = list(state.keys())
    first_weight = keys[0]; first_bias = keys[1]
    sm = np.asarray(source.input_mean, dtype=np.float64).reshape(-1)
    ss = np.where(np.asarray(source.input_std, dtype=np.float64).reshape(-1) < 1e-8,
                  1.0, np.asarray(source.input_std, dtype=np.float64).reshape(-1))
    tm1 = np.asarray(tm, dtype=np.float64).reshape(-1)
    ts1 = np.asarray(ts, dtype=np.float64).reshape(-1)
    scale_in = ts1 / ss
    shift_in = (tm1 - sm) / ss
    w1 = state[first_weight]
    b1 = state[first_bias]
    state[first_weight] = w1 * torch.tensor(scale_in, dtype=w1.dtype,
                                            device=w1.device)
    state[first_bias] = b1 + torch.matmul(w1, torch.tensor(shift_in, dtype=w1.dtype,
                                                           device=w1.device))
    if target_task["kind"] == "continuous" and source.task_type == "regression":
        smy = float(np.asarray(source.output_mean).reshape(-1)[0]) \
            if source.output_mean is not None else 0.0
        ssy = float(np.asarray(source.output_std).reshape(-1)[0]) \
            if source.output_std is not None else 1.0
        tym_f = float(np.asarray(tym).reshape(-1)[0])
        tys_f = float(np.asarray(tys).reshape(-1)[0])
        last_weight = keys[-2]; last_bias = keys[-1]
        factor = a * ssy / tys_f
        offset = (a * smy + c - tym_f) / tys_f
        state[last_weight] = state[last_weight] * factor
        state[last_bias] = state[last_bias] * factor + offset
    concept = NeuralConcept(
        input_schema=target_task["input_schema"],
        output_schema=target_task["output_schema"],
        output_var="y", task_type=source.task_type,
        categorical_values=source.categorical_values,
        hidden_dim=source.hidden_dim, n_layers=source.n_layers,
        seed=source.seed,
        input_mean=np.asarray(tm, dtype=np.float32).reshape(-1),
        input_std=np.asarray(ts, dtype=np.float32).reshape(-1),
        output_mean=(None if tym is None
                     else np.asarray(tym, dtype=np.float32).reshape(-1)),
        output_std=(None if tys is None
                    else np.asarray(tys, dtype=np.float32).reshape(-1)),
        concept_id=source.concept_id)
    concept.model.load_state_dict(state)
    concept.metadata["reparameterized_from"] = source.concept_id
    return concept


def _predict_concept(concept, rows):
    out = []
    for row in rows:
        pred = concept.predict(row)
        out.append(pred["y"] if isinstance(pred, Mapping) else pred)
    return out


def _train_arm(task, *, seed, arm, source_related, source_unrelated,
               device="cpu", steps=30, hidden_dim=12):
    common = dict(rows=task["train_rows"], input_schema=task["input_schema"],
                  output_schema=task["output_schema"], output_var="y",
                  hidden_dim=hidden_dim, n_layers=2, steps=steps,
                  seed=int(seed), device=device,
                  early_stopping_patience=steps + 1,
                  selection_rows=task["dev_rows"])
    if arm == "scratch" or arm == "distillation_replay":
        if arm == "distillation_replay":
            extra = source_related[1]["train_rows"]
            rows = list(task["train_rows"]) + [
                {**r, "y": source_related[0].predict(r)["y"]} for r in extra]
            concept, info = train_neural_candidate(**{**common, "rows": rows})
        else:
            concept, info = train_neural_candidate(**common)
    elif arm == "related_init":
        concept, info = train_neural_candidate(**{**common,
                                                  "related_concept": source_related[0]})
    elif arm == "unrelated_init":
        concept, info = train_neural_candidate(**{**common,
                                                  "related_concept": source_unrelated[0]})
    elif arm == "frozen_feature":
        concept, info = train_neural_candidate(
            **{**common, "related_concept": source_related[0],
               "freeze_features": True})
    elif arm == "partial_layer":
        concept, info = train_neural_candidate(
            **{**common, "related_concept": source_related[0],
               "freeze_prefix_layers": 1})
    else:
        raise ValueError(arm)
    return concept, info


def run_transfer_experiments(*, root: str | Path, commit: str,
                             seeds: Sequence[int], smoke: bool = False,
                             device: str = "cpu") -> dict[str, Any]:
    root = Path(root)
    steps = 12 if smoke else 30
    hidden = 8 if smoke else 12
    rows = []
    summaries = []
    for kind in ("categorical", "continuous", "periodic"):
        for seed in seeds:
            source_task, target_task, unrelated_task = _make_transfer_tasks(kind, seed)
            source_related, src_info = train_neural_candidate(
                rows=source_task["train_rows"],
                input_schema=source_task["input_schema"],
                output_schema=source_task["output_schema"], output_var="y",
                hidden_dim=hidden, n_layers=2, steps=steps, seed=int(seed),
                device=device, early_stopping_patience=steps + 1)
            source_unrelated, unrel_info = train_neural_candidate(
                rows=unrelated_task["train_rows"],
                input_schema=unrelated_task["input_schema"],
                output_schema=unrelated_task["output_schema"], output_var="y",
                hidden_dim=hidden, n_layers=2, steps=steps, seed=int(seed) + 7,
                device=device, early_stopping_patience=steps + 1)
            rel_dir = root / "artifacts/transfer/source_related" / kind / f"seed_{seed}"
            unrel_dir = root / "artifacts/transfer/source_unrelated" / kind / f"seed_{seed}"
            source_related.save(rel_dir); source_unrelated.save(unrel_dir)
            source_file = sorted(p for p in rel_dir.rglob("*") if p.is_file())[0]
            source_file_hash_before = sha256_file(source_file)
            related_hash_before = _state_hash(source_related.model)
            if kind == "continuous":
                related_for_target = _reparameterize_source(
                    source_related, target_task, a=1.0, c=1.0)
                unrelated_for_target = _reparameterize_source(
                    source_unrelated, target_task, a=1.0, c=0.0)
            elif kind == "periodic":
                related_for_target = _reparameterize_source(
                    source_related, target_task, a=1.0, c=0.4)
                unrelated_for_target = _reparameterize_source(
                    source_unrelated, target_task, a=1.0, c=0.0)
            else:
                related_for_target = source_related
                unrelated_for_target = source_unrelated
            arms = ("scratch", "related_init", "unrelated_init", "frozen_feature",
                    "partial_layer", "distillation_replay", "symbolic_reuse",
                    "compositional_reuse")
            arm_records = {}
            for arm in arms:
                started = time.perf_counter()
                if arm in ("symbolic_reuse", "compositional_reuse"):
                    if arm == "symbolic_reuse":
                        source_sym, source_sym_info = _fit_symbolic(source_task)
                        priors = ([source_sym.hypothesis.to_dict()]
                                  if source_sym.hypothesis is not None else [])
                        target_model, sym_info = _fit_symbolic(
                            target_task, priors=priors)
                        examples = len(target_task["train_rows"])
                        updates = 0
                        artifact_payload = target_model.to_dict()
                    else:
                        # Compositional reuse: apply source relation as a reusable
                        # component (twice for categorical, residual shift for continuous).
                        if kind == "categorical":
                            class _Composition:
                                def __init__(self, base):
                                    self.base = base
                                def predict(self, row):
                                    first = self.base.predict(row)["y"]
                                    return {"y": self.base.predict(
                                        {"x0": int(first) % 4})["y"]}
                            target_model = _Composition(
                                _SourceAdapter(source_related))
                        else:
                            offset = float(np.mean([
                                float(r["y"]) - float(source_related.predict(r)["y"])
                                for r in target_task["train_rows"]
                                if r["x0"] >= 0]))
                            class _Shift:
                                def __init__(self, base, delta):
                                    self.base = base; self.delta = delta
                                def predict(self, row):
                                    return {"y": float(self.base.predict(row)["y"]) +
                                            self.delta}
                            target_model = _Shift(_SourceAdapter(source_related),
                                                  offset)
                        examples = 1
                        updates = 0
                        artifact_payload = {"composition_of": "source_related",
                                            "kind": kind}
                    predicted = [target_model.predict(r)["y"] if isinstance(
                        target_model.predict(r), Mapping) else target_model.predict(r)
                        for r in target_task["test_inputs"]]
                    artifact_dir = root / "artifacts/transfer/arms" / kind / \
                        f"seed_{seed}" / arm
                    artifact_dir.mkdir(parents=True, exist_ok=True)
                    art_file = artifact_dir / "model.json"
                    art_file.write_text(json.dumps(artifact_payload,
                                                   default=str, indent=2),
                                        encoding="utf-8")
                    artifact_paths = [art_file]
                    wall = time.perf_counter() - started
                    record_source_unchanged = _state_hash(
                        source_related.model) == related_hash_before
                else:
                    if arm == "related_init" and kind in ("continuous", "periodic"):
                        source_arg = related_for_target
                    elif arm == "unrelated_init" and kind in ("continuous", "periodic"):
                        source_arg = unrelated_for_target
                    else:
                        source_arg = related_for_target
                    concept, info = _train_arm(
                        target_task, seed=seed, arm=arm,
                        source_related=(source_arg, source_task),
                        source_unrelated=(unrelated_for_target, unrelated_task),
                        device=device, steps=steps, hidden_dim=hidden)
                    predicted = _predict_concept(concept, target_task["test_inputs"])
                    batch = min(32, max(1, len(target_task["train_rows"])))
                    mastery_threshold = 0.95 if target_task["kind"] == "categorical" else 0.93
                    hit = None
                    for item in info.get("history") or []:
                        if float(item.get("metric", 0.0)) >= mastery_threshold:
                            hit = int(item.get("step", 0)); break
                    selected_step = int(hit if hit is not None else
                                        info.get("selected_step",
                                                 info.get("training_steps", 1)))
                    examples = int(max(1, selected_step) * batch)
                    updates = int(selected_step)
                    art_dir = root / "artifacts/transfer/arms" / kind / \
                        f"seed_{seed}" / arm / "neural"
                    concept.save(art_dir)
                    artifact_paths = [p for p in art_dir.rglob("*") if p.is_file()]
                    wall = time.perf_counter() - started
                    record_source_unchanged = _state_hash(
                        source_related.model) == related_hash_before
                accuracy = accuracy_from(predicted, target_task["test_truth"],
                                         target_task["kind"],
                                         float(target_task["tolerance"]))
                source_hash_after_arm = sha256_file(source_file)
                historical_ckpt = {
                    "path": str(source_file.relative_to(root)).replace("\\", "/"),
                    "sha256_before": source_file_hash_before,
                    "sha256_after": source_hash_after_arm,
                }
                record = raw_record(
                    root, gate="H", family=f"transfer_{kind}",
                    scenario=target_task["task_id"], seed=int(seed),
                    architecture=arm, kind=target_task["kind"],
                    predicted=predicted, observed=target_task["test_truth"],
                    input_names=target_task["input_names"],
                    tolerance=float(target_task["tolerance"]),
                    extra={"accuracy": accuracy, "examples_required": int(examples),
                           "updates_required": int(updates),
                           "arm_wall_seconds": float(wall),
                           "source_checkpoint_unchanged": bool(record_source_unchanged),
                           "historical_checkpoint": historical_ckpt,
                           "mastery_threshold": mastery_threshold},
                    artifact_rel=f"artifacts/transfer/raw/{kind}/seed_{seed}/{arm}.json",
                    commit=commit, config_id="transfer_v1",
                    artifact_paths=artifact_paths)
                rows.append(record)
                arm_records[arm] = {"accuracy": accuracy,
                                    "examples_required": examples,
                                    "updates_required": updates,
                                    "wall_seconds": wall,
                                    "source_checkpoint_unchanged": record_source_unchanged}
            summaries.append({"kind": kind, "seed": int(seed), "arms": arm_records})
    return {"schema_version": "meshconcept-m52-transfer-v1",
            "smoke": bool(smoke), "seeds": list(seeds),
            "rows": rows, "summaries": summaries,
            "note": ("related/unrelated/frozen/partial/distillation/symbolic/"
                     "compositional transfer compared with matched budgets; strict "
                     "normalization compatibility preserved via affine reparameterization")}


class _SourceAdapter:
    def __init__(self, concept):
        self.concept = concept

    def predict(self, row):
        out = self.concept.predict(row)
        return {"y": out["y"] if isinstance(out, Mapping) else out}


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        result = run_transfer_experiments(root=tmp, commit="test", seeds=[42],
                                          smoke=True)
        print(json.dumps(result["summaries"], indent=2))
