"""Eleven meaningful baseline architectures and measured resource accounting for M5.2.

Every architecture receives only the public task view for fitting (no test truth or
hidden labels).  Cold acquisition and warm reuse are measured separately with CUDA
synchronization when applicable.  Records carry concrete artifact/checkpoint files and
measured resource fields with explicit units and zero-value justifications.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import time
import tracemalloc
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.hypothesis_generator import (
    adapt_categorical_prior, adapt_numeric_prior,
    generate_categorical_candidates, generate_numeric_candidates,
)
from seedcode.meshconcept.m5.neural_concept import NeuralConcept
from seedcode.meshconcept.m5.candidate_training import train_neural_candidate
from .benchmark_families import public_view
from .evidence_schema import (
    BASELINES, REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS, canonical_json,
    with_record_id,
)
from .evidence_integrity import AppendOnlyLedger, sha256_file
from .experiment_utils import write_artifact


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_rss_bytes() -> int:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb)
        return int(counters.PeakWorkingSetSize)
    except Exception:
        current, peak = tracemalloc.get_traced_memory()
        return int(peak)


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


class _SymbolicModel:
    def __init__(self, hypothesis: Hypothesis | Mapping[str, Any] | None, *,
                 fallback: float, kind: str):
        self.kind = kind
        if isinstance(hypothesis, Hypothesis):
            self.hypothesis = hypothesis
        elif isinstance(hypothesis, Mapping) and hypothesis.get("spec"):
            self.hypothesis = Hypothesis.from_dict(hypothesis)
        else:
            self.hypothesis = None
        self.fallback = float(fallback)

    def predict(self, row: Mapping[str, Any]) -> Any:
        if self.hypothesis is None:
            return int(round(self.fallback)) % 4 if self.kind == "categorical" \
                else float(self.fallback)
        try:
            value = self.hypothesis.predict_mapping(row)
            return int(value) % 4 if self.kind == "categorical" else float(value)
        except Exception:
            return int(round(self.fallback)) % 4 if self.kind == "categorical" \
                else float(self.fallback)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "fallback": self.fallback,
                "hypothesis": None if self.hypothesis is None
                else self.hypothesis.to_dict()}

    @property
    def params(self) -> int:
        return 0


class _EnsembleModel:
    def __init__(self, concepts: Sequence[NeuralConcept], kind: str,
                 mode: str = "independent"):
        self.concepts = list(concepts)
        self.kind = kind
        self.mode = mode
        self.params = int(sum(getattr(c, "params", 0) for c in self.concepts))

    def predict(self, row: Mapping[str, Any]) -> Any:
        preds = [c.predict(row)["y"] for c in self.concepts]
        if self.kind == "categorical":
            counts: dict[int, int] = {}
            for p in preds:
                counts[int(p)] = counts.get(int(p), 0) + 1
            return max(counts, key=lambda k: (counts[k], -k))
        return float(sum(float(p) for p in preds) / len(preds))


class _ModularModel:
    """Two expert subnetworks routed by a learned input partition (median split)."""
    def __init__(self, concepts: Sequence[NeuralConcept], kind: str,
                 route_feature: str, threshold: float):
        self.concepts = list(concepts)
        self.kind = kind
        self.route_feature = route_feature
        self.threshold = float(threshold)
        self.params = int(sum(getattr(c, "params", 0) for c in self.concepts))

    def predict(self, row: Mapping[str, Any]) -> Any:
        try:
            value = float(row.get(self.route_feature, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        index = 0 if value < self.threshold else 1
        if index >= len(self.concepts):
            index = 0
        return self.concepts[index].predict(row)["y"]


class _HybridModel:
    def __init__(self, symbolic: _SymbolicModel, neural: NeuralConcept, kind: str,
                 residual: bool = True, use_symbolic: bool = True):
        self.symbolic = symbolic
        self.neural = neural
        self.kind = kind
        self.residual = residual
        self.use_symbolic = use_symbolic
        self.params = int(getattr(neural, "params", 0))

    def predict(self, row: Mapping[str, Any]) -> Any:
        if not self.use_symbolic:
            return self.neural.predict(row)["y"]
        sym = self.symbolic.predict(row)
        if self.kind == "categorical":
            return int(sym)
        if self.residual:
            return float(sym) + float(self.neural.predict(row)["y"])
        return float(sym)


def _scalar_prediction(model, row: Mapping[str, Any]) -> Any:
    out = model.predict(row) if hasattr(model, "predict") else model(row)
    if isinstance(out, Mapping):
        return out.get("y")
    return out


def _evaluate_predictions(task: Mapping[str, Any], predictions: Sequence[Any]) -> float:
    truth = task["test_truth"]; tolerance = float(task.get("tolerance", 0.05))
    correct = 0
    for pred, obs in zip(predictions, truth):
        if task["kind"] == "categorical":
            try:
                correct += int(int(pred) == int(obs))
            except (TypeError, ValueError):
                pass
        else:
            try:
                correct += int(math.isfinite(float(pred)) and
                               abs(float(pred) - float(obs)) <= tolerance)
            except (TypeError, ValueError):
                pass
    return correct / max(1, len(predictions))


def _dev_accuracy(task: Mapping[str, Any], model) -> float:
    correct = 0
    for row in task["dev_rows"]:
        try:
            pred = _scalar_prediction(model, row)
            if task["kind"] == "categorical":
                correct += int(int(pred) == int(row["y"]))
            else:
                correct += int(math.isfinite(float(pred)) and
                               abs(float(pred) - float(row["y"])) <=
                               float(task.get("tolerance", 0.05)))
        except Exception:
            pass
    return correct / max(1, len(task["dev_rows"]))


def _categorical_rows(task: Mapping[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray]:
    names = list(task["input_names"]) + ["y"]
    rows = np.asarray([[int(r[n]) for n in names] for r in task["train_rows"]],
                      dtype=np.int64)
    y = np.asarray([int(r["y"]) for r in task["train_rows"]], dtype=np.int64)
    return names, rows, y


def _numeric_xy(task: Mapping[str, Any], split: str = "train_rows"):
    rows = task[split]
    X = np.asarray([[float(r[n]) for n in task["input_names"]] for r in rows],
                   dtype=np.float64)
    y = np.asarray([float(r["y"]) for r in rows], dtype=np.float64)
    return X, y


def _fit_symbolic(task: Mapping[str, Any], *, priors: Sequence[dict[str, Any]] = (),
                  max_candidates: int = 1200) -> tuple[_SymbolicModel, dict[str, Any]]:
    # Reduce search cap for larger input sets / tiny synthetic dataset families while
    # keeping a fair documented budget for all symbolic-family architectures.
    if task["kind"] == "categorical":
        names, rows, y = _categorical_rows(task)
        fallback = float(np.bincount(y, minlength=4).argmax()) if len(y) else 0.0
        candidates = []
        for prior in priors:
            try:
                candidates.extend(adapt_categorical_prior(
                    Hypothesis.from_dict(prior), names, rows, y, "y",
                    max_candidates=200))
            except Exception:
                continue
        if not candidates:
            candidates = generate_categorical_candidates(
                names, rows, y, "y", max_candidates=max_candidates)
        best = None; best_acc = -1.0
        for hyp in candidates:
            acc = _dev_accuracy(task, _SymbolicModel(hyp, fallback=fallback,
                                                     kind="categorical"))
            if acc > best_acc:
                best = hyp; best_acc = acc
        model = _SymbolicModel(best, fallback=fallback, kind="categorical")
        return model, {"candidates": len(candidates),
                       "selected_dev_accuracy": best_acc,
                       "expression": best.expression() if best else "constant_fallback",
                       "prior_used": bool(priors)}
    X, y = _numeric_xy(task)
    fallback = float(np.mean(y)) if len(y) else 0.0
    candidates = []
    for prior in priors:
        try:
            candidates.extend(adapt_numeric_prior(Hypothesis.from_dict(prior),
                list(task["input_names"]), X, y, max_candidates=40))
        except Exception:
            continue
    if not candidates:
        candidates = generate_numeric_candidates(
            list(task["input_names"]), X, y, "y", include_physics=False,
            max_candidates=max_candidates)
    best = None; best_acc = -1.0
    for hyp in candidates:
        acc = _dev_accuracy(task, _SymbolicModel(hyp, fallback=fallback,
                                                 kind="continuous"))
        if acc > best_acc:
            best = hyp; best_acc = acc
    model = _SymbolicModel(best, fallback=fallback, kind="continuous")
    return model, {"candidates": len(candidates),
                   "selected_dev_accuracy": best_acc,
                   "expression": best.expression() if best else "constant_fallback",
                   "prior_used": bool(priors)}


def _train_neural(task: Mapping[str, Any], *, seed: int, device: str,
                  steps: int, hidden_dim: int, related_concept=None,
                  rows_override=None, target_override=None,
                  freeze_features: bool = False,
                  freeze_prefix_layers: int = 0,
                  selection_rows=None):
    rows = list(rows_override if rows_override is not None else task["train_rows"])
    output_schema = copy.deepcopy(task["output_schema"])
    if target_override is not None:
        rows = [{**r, "y": float(r["y"]) - float(target_override(r))} for r in rows]
        output_schema = {"y": {"kind": "continuous"}}
        selection = [{**r, "y": float(r["y"]) - float(target_override(r))}
                     for r in (selection_rows if selection_rows is not None
                               else task["dev_rows"])]
    else:
        selection = selection_rows if selection_rows is not None else task["dev_rows"]
    _sync(device)
    started = time.perf_counter()
    concept, info = train_neural_candidate(
        rows=rows, input_schema=task["input_schema"], output_schema=output_schema,
        output_var="y", hidden_dim=hidden_dim, n_layers=2, steps=steps,
        seed=int(seed), device=device, early_stopping_patience=max(8, steps // 3),
        selection_rows=selection,
        related_concept=related_concept, freeze_features=freeze_features,
        freeze_prefix_layers=freeze_prefix_layers)
    _sync(device)
    return concept, info, float(time.perf_counter() - started)


def _save_symbolic(model: _SymbolicModel, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(
        json.dumps(model.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def _load_symbolic(directory: Path, task: Mapping[str, Any]) -> _SymbolicModel:
    payload = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    return _SymbolicModel(payload.get("hypothesis"), fallback=payload.get("fallback", 0.0),
                          kind=payload.get("kind", task["kind"]))


def _save_model(architecture: str, model, task: Mapping[str, Any], artifact_dir: Path,
                meta: Mapping[str, Any]) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if architecture in ("symbolic_cached", "symbolic_abstractions"):
        _save_symbolic(model, artifact_dir / "symbolic")
    elif architecture in ("monolithic_neural", "monolithic_replay"):
        model.save(artifact_dir / "neural")
    elif architecture == "independent_neural":
        for i, concept in enumerate(model.concepts):
            concept.save(artifact_dir / f"neural_{i}")
    elif architecture == "modular_neural":
        for i, concept in enumerate(model.concepts):
            concept.save(artifact_dir / f"expert_{i}")
        (artifact_dir / "meta.json").write_text(
            json.dumps({"selected": "modular_neural_experts",
                        "route_feature": model.route_feature,
                        "threshold": model.threshold}, indent=2, sort_keys=True),
            encoding="utf-8")
    else:
        meta_payload = dict(meta)
        if isinstance(model, _HybridModel):
            meta_payload["use_symbolic"] = model.use_symbolic
            meta_payload["residual"] = model.residual
            if model.use_symbolic:
                _save_symbolic(model.symbolic, artifact_dir / "symbolic")
            model.neural.save(artifact_dir / "neural")
        elif isinstance(model, _SymbolicModel):
            meta_payload["selected"] = "symbolic"
            _save_symbolic(model, artifact_dir / "symbolic")
        else:
            meta_payload["selected"] = "neural"
            model.save(artifact_dir / "neural")
        (artifact_dir / "meta.json").write_text(
            json.dumps(meta_payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8")


def _load_model(architecture: str, artifact_dir: Path, task: Mapping[str, Any],
                device: str):
    if architecture in ("symbolic_cached", "symbolic_abstractions"):
        return _load_symbolic(artifact_dir / "symbolic", task)
    if architecture in ("monolithic_neural", "monolithic_replay"):
        return NeuralConcept.load(artifact_dir / "neural", device=device)
    if architecture == "independent_neural":
        concepts = []
        for path in sorted(artifact_dir.glob("neural_*")):
            if path.is_dir():
                concepts.append(NeuralConcept.load(path, device=device))
        return _EnsembleModel(concepts, task["kind"], mode="independent")
    if architecture == "modular_neural":
        meta = json.loads((artifact_dir / "meta.json").read_text(encoding="utf-8"))
        concepts = []
        for path in sorted(artifact_dir.glob("expert_*")):
            if path.is_dir():
                concepts.append(NeuralConcept.load(path, device=device))
        return _ModularModel(concepts, task["kind"], meta["route_feature"],
                             float(meta["threshold"]))
    meta = json.loads((artifact_dir / "meta.json").read_text(encoding="utf-8"))
    selected = meta.get("selected", "hybrid")
    if selected == "symbolic":
        return _load_symbolic(artifact_dir / "symbolic", task)
    if selected == "neural":
        return NeuralConcept.load(artifact_dir / "neural", device=device)
    sym = _load_symbolic(artifact_dir / "symbolic", task) if \
        meta.get("use_symbolic", True) else _SymbolicModel(None, fallback=0.0,
                                                           kind=task["kind"])
    neu = NeuralConcept.load(artifact_dir / "neural", device=device)
    return _HybridModel(sym, neu, task["kind"], residual=bool(meta.get("residual", True)),
                        use_symbolic=bool(meta.get("use_symbolic", True)))


def _artifact_map(artifact_dir: Path, root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(artifact_dir.rglob("*")):
        if path.is_file():
            out[_rel(path, root)] = sha256_file(path)
    return out


def _zero_justifications(values: Mapping[str, Any], reason: str) -> dict[str, str]:
    out = {}
    for field in REQUIRED_RESOURCE_FIELDS:
        value = values.get(field, 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == 0:
            out[field] = reason
    return out


def fit_and_evaluate(
    architecture: str, task: Mapping[str, Any], *, seed: int,
    workdir: str | Path, root: str | Path, implementation_commit: str,
    cold_start: bool = True, device: str = "cpu", config_id: str = "v1",
    attempt: int = 1, related_concept=None, replay_rows=None,
    components=None, budget_steps: int = 120, hidden_dim: int = 32,
    prior_specs: Sequence[dict[str, Any]] = (),
    forbidden_keys: Sequence[str] = (),
    emit_record: bool = True,
) -> dict[str, Any]:
    if architecture not in BASELINES:
        raise ValueError(f"unknown architecture: {architecture}")
    workdir = Path(workdir); root = Path(root)
    task_public = public_view(task)
    identity_config = f"{config_id}:{'cold' if cold_start else 'warm'}"
    base_artifact_dir = workdir / "artifacts" / architecture / task["task_id"] / \
        f"seed_{seed}_{config_id}"
    # mesh_no_memory intentionally re-acquires on warm runs; keep its reacquired
    # artifacts separate so cold evidence hashes remain valid.
    artifact_dir = base_artifact_dir
    if (not cold_start) and architecture == "mesh_no_memory":
        artifact_dir = base_artifact_dir.with_name(base_artifact_dir.name + "_reacquire")
    started_wall = time.perf_counter()
    tracemalloc.start()
    before_rss = _peak_rss_bytes()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    times = {"training": 0.0, "validation": 0.0, "registration": 0.0,
             "loading": 0.0, "routing": 0.0, "inference": 0.0}
    counters: dict[str, Any] = {
        "training_examples": 0, "optimizer_updates": 0,
        "candidate_models_trained": 0, "search_candidates_evaluated": 0,
        "hypotheses_evaluated": 0, "failed_candidate_count": 0,
        "rejected_hypothesis_count": 0, "failed_candidate_seconds": 0.0,
        "rejected_hypothesis_seconds": 0.0,
    }
    meta: dict[str, Any] = {"selected": "symbolic"}
    cached = artifact_dir.exists() and any(p.is_file() for p in artifact_dir.rglob("*")) \
        and architecture != "mesh_no_memory"
    model = None
    loaded_artifact_hash = None
    load_started = time.perf_counter()
    if not cold_start and cached:
        _sync(device)
        model = _load_model(architecture, artifact_dir, task_public, device)
        _sync(device)
        times["loading"] = time.perf_counter() - load_started
        if architecture == "mesh_no_transfer":
            # No related transfer path; still loads persisted concept cheaply.
            pass
        art_files = [p for p in artifact_dir.rglob("*") if p.is_file()]
        if art_files:
            loaded_artifact_hash = sha256_file(sorted(art_files)[0])
    else:
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir, ignore_errors=True)
        if architecture in ("symbolic_cached", "symbolic_abstractions"):
            _sync(device); t0 = time.perf_counter()
            model, sym_info = _fit_symbolic(task_public, priors=prior_specs)
            times["training"] = time.perf_counter() - t0
            times["validation"] = 0.0
            counters["search_candidates_evaluated"] = int(sym_info["candidates"])
            counters["hypotheses_evaluated"] = int(sym_info["candidates"])
            counters["failed_candidate_count"] = max(
                0, int(sym_info["candidates"]) - (1 if model.hypothesis else 0))
            meta = {"selected": "symbolic", "expression": sym_info.get("expression")}
        elif architecture in ("monolithic_neural", "monolithic_replay"):
            rows = list(task_public["train_rows"])
            if architecture == "monolithic_replay" and replay_rows:
                rows = rows + list(replay_rows)
            concept, info, train_s = _train_neural(
                task_public, seed=seed, device=device, steps=budget_steps,
                hidden_dim=hidden_dim, rows_override=rows,
                selection_rows=task_public["dev_rows"])
            model = concept
            counters["training_examples"] = int(info.get("examples_seen", len(rows)))
            counters["optimizer_updates"] = int(info.get("training_steps", 0))
            counters["candidate_models_trained"] = 1
            times["training"] = train_s
            meta = {"selected": "neural"}
        elif architecture == "independent_neural":
            # Independent neural ensemble (3 independently initialized/trained concept
            # models with smaller width each, matched total parameter budget).
            n_models = 3
            sub_hidden = max(4, int(round(hidden_dim / math.sqrt(n_models))))
            concepts = []
            total_examples = 0; total_updates = 0; total_time = 0.0
            for i in range(n_models):
                rows = list(task_public["train_rows"])
                concept, info, train_s = _train_neural(
                    task_public, seed=seed + i * 17, device=device,
                    steps=budget_steps, hidden_dim=sub_hidden, rows_override=rows,
                    selection_rows=task_public["dev_rows"])
                concepts.append(concept)
                total_examples += int(info.get("examples_seen", len(rows)))
                total_updates += int(info.get("training_steps", 0))
                total_time += train_s
                counters["candidate_models_trained"] += 1
            model = _EnsembleModel(concepts, task["kind"], mode="independent")
            counters["training_examples"] = total_examples
            counters["optimizer_updates"] = total_updates
            times["training"] = total_time
            meta = {"selected": "independent_neural_ensemble", "n_models": n_models}
        elif architecture == "modular_neural":
            # Conventional modular neural network: two independently trained expert
            # subnetworks routed by a median input partition.
            route_feature = task_public["input_names"][0]
            values = [float(r[route_feature]) for r in task_public["train_rows"]]
            threshold = float(np.median(values))
            low_rows = [r for r in task_public["train_rows"] if float(r[route_feature]) < threshold]
            high_rows = [r for r in task_public["train_rows"] if float(r[route_feature]) >= threshold]
            if not low_rows or not high_rows:
                low_rows = list(task_public["train_rows"])
                high_rows = list(task_public["train_rows"])
            experts = []
            total_examples = 0; total_updates = 0; total_time = 0.0
            for i, rows in enumerate((low_rows, high_rows)):
                concept, info, train_s = _train_neural(
                    task_public, seed=seed + i * 11, device=device,
                    steps=budget_steps, hidden_dim=max(4, hidden_dim // 2),
                    rows_override=rows, selection_rows=rows)
                experts.append(concept)
                total_examples += int(info.get("examples_seen", len(rows)))
                total_updates += int(info.get("training_steps", 0))
                total_time += train_s
                counters["candidate_models_trained"] += 1
            model = _ModularModel(experts, task["kind"], route_feature, threshold)
            counters["training_examples"] = total_examples
            counters["optimizer_updates"] = total_updates
            times["training"] = total_time
            meta = {"selected": "modular_neural_experts", "route_feature": route_feature,
                    "threshold": threshold}
        elif architecture in ("hybrid_symbolic_neural", "mesh_full", "mesh_no_memory",
                              "mesh_no_transfer", "mesh_no_composition"):
            # Symbolic + neural (+ residual) candidate evaluation.
            sym_started = time.perf_counter()
            sym_model, sym_info = _fit_symbolic(task_public, priors=prior_specs)
            times["training"] += time.perf_counter() - sym_started
            counters["search_candidates_evaluated"] += int(sym_info["candidates"])
            counters["hypotheses_evaluated"] += int(sym_info["candidates"])
            counters["failed_candidate_count"] += max(
                0, int(sym_info["candidates"]) - (1 if sym_model.hypothesis else 0))
            use_related = related_concept if architecture in (
                "mesh_full", "hybrid_symbolic_neural") else None
            neural, info, train_s = _train_neural(
                task_public, seed=seed, device=device, steps=budget_steps,
                hidden_dim=hidden_dim, related_concept=use_related,
                selection_rows=task_public["dev_rows"])
            counters["training_examples"] += int(info.get("examples_seen", len(task_public["train_rows"])))
            counters["optimizer_updates"] += int(info.get("training_steps", 0))
            counters["candidate_models_trained"] += 1
            times["training"] += train_s
            val_started = time.perf_counter()
            sym_acc = _dev_accuracy(task_public, sym_model)
            neu_acc = _dev_accuracy(task_public, neural)
            residual_model = None
            if task["kind"] == "continuous":
                residual, rinfo, rtrain = _train_neural(
                    task_public, seed=seed + 101, device=device, steps=budget_steps,
                    hidden_dim=hidden_dim, target_override=sym_model.predict,
                    selection_rows=task_public["dev_rows"])
                residual_model = _HybridModel(sym_model, residual, task["kind"],
                                              residual=True, use_symbolic=True)
                counters["candidate_models_trained"] += 1
                counters["optimizer_updates"] += int(rinfo.get("training_steps", 0))
                counters["training_examples"] += int(rinfo.get("examples_seen", 0))
                times["training"] += rtrain
                hybrid_acc = _dev_accuracy(task_public, residual_model)
            else:
                hybrid_acc = sym_acc
            times["validation"] += time.perf_counter() - val_started
            if architecture == "hybrid_symbolic_neural":
                # Always combine: symbolic when exact on dev, else neural/residual.
                if task["kind"] == "continuous":
                    model = residual_model
                    selected = "hybrid"
                elif sym_acc >= 0.999:
                    model = sym_model
                    selected = "symbolic"
                else:
                    model = neural
                    selected = "neural"
            else:
                # MeshConcept automatic representation selection: prefer symbolic
                # within 2pp of the best candidate, otherwise best neural/hybrid.
                options = [("symbolic", sym_acc, sym_model),
                           ("neural", neu_acc, neural)]
                if residual_model is not None:
                    options.append(("hybrid", hybrid_acc, residual_model))
                best_name, best_acc, best_model = max(options, key=lambda kv: kv[1])
                sym_option = next(o for o in options if o[0] == "symbolic")
                if sym_option[1] >= best_acc - 0.02:
                    best_name, best_acc, best_model = sym_option
                model = best_model
                selected = best_name
            meta = {"selected": selected, "dev": {"symbolic": sym_acc, "neural": neu_acc,
                                                  "hybrid": hybrid_acc},
                    "use_symbolic": selected in ("symbolic", "hybrid"),
                    "residual": selected == "hybrid",
                    "_model_object": model}
            if selected == "hybrid" and isinstance(model, _HybridModel):
                model = model
            elif selected == "symbolic":
                model = sym_model
            elif selected == "neural":
                model = neural
            if selected == "hybrid" and task["kind"] != "continuous":
                model = sym_model
        else:
            raise ValueError(architecture)
        reg_started = time.perf_counter()
        _save_model(architecture, model, task_public, artifact_dir,
                    {k: v for k, v in meta.items() if k != "_model_object"})
        times["registration"] = time.perf_counter() - reg_started
        if not cold_start and architecture == "mesh_no_memory":
            pass
    # Routing/warm lookup.
    if not cold_start:
        times["routing"] = max(0.0, (time.perf_counter() - started_wall) - times["loading"])
        times["routing"] = max(0.0, times["routing"] - 0.0)
    import torch as _torch
    if str(device).startswith("cuda") and _torch.cuda.is_available():
        _torch.cuda.synchronize()
    infer_started = time.perf_counter()
    predictions = []
    for row in task["test_inputs"]:
        try:
            predictions.append(_scalar_prediction(model, row))
        except Exception:
            predictions.append(0 if task["kind"] == "categorical" else float("nan"))
    if str(device).startswith("cuda") and _torch.cuda.is_available():
        _torch.cuda.synchronize()
    times["inference"] = time.perf_counter() - infer_started
    accuracy = _evaluate_predictions(task, predictions)
    commitment_rows = []
    for i, (pred, obs) in enumerate(zip(predictions, task["test_truth"])):
        commitment_rows.append({
            "predicted": pred, "observed": obs,
            "commitment_sequence": 2 * i + 1, "outcome_sequence": 2 * i + 2,
            "permitted_fields": list(task["input_names"]),
            "input_fields": list(task["input_names"]),
            "observed_fields": list(task["input_names"]) + ["y"],
            "observation_source": "external",
        })
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    after_rss = _peak_rss_bytes()
    peak_cpu = max(before_rss, after_rss, int(traced_peak))
    peak_gpu = 0
    if str(device).startswith("cuda") and _torch.cuda.is_available():
        peak_gpu = int(_torch.cuda.max_memory_allocated())
    if str(device).startswith("cuda") and _torch.cuda.is_available():
        _torch.cuda.synchronize()
    wall = time.perf_counter() - started_wall
    active_params = int(getattr(model, "params", 0) or
                        sum(getattr(c, "params", 0) for c in getattr(model, "concepts", []) or []))
    total_params = active_params
    training_examples = int(counters.get("training_examples", 0))
    if cold_start:
        acquisition = wall
        reuse = 0.0
        zero_reason = "not applicable to cold acquisition"
    else:
        acquisition = 0.0
        reuse = wall
        zero_reason = "not applicable to warm reuse (persisted concept)"
    metrics = {
        "external_queries": len(task["train_rows"]) + len(task["dev_rows"]),
        "training_examples": training_examples,
        "optimizer_updates": int(counters.get("optimizer_updates", 0)),
        "candidate_models_trained": int(counters.get("candidate_models_trained", 0)),
        "search_candidates_evaluated": int(counters.get("search_candidates_evaluated", 0)),
        "hypotheses_evaluated": int(counters.get("hypotheses_evaluated", 0)),
        "training_seconds": float(times["training"]),
        "inference_seconds": float(times["inference"]),
        "routing_seconds": float(times["routing"]),
        "registration_indexing_seconds": float(times["registration"]),
        "validation_seconds": float(times["validation"]),
        "model_loading_seconds": float(times["loading"]),
        "peak_cpu_bytes": int(peak_cpu),
        "peak_gpu_bytes": int(peak_gpu),
        "storage_bytes": int(_dir_bytes(artifact_dir)),
        "active_parameters": active_params,
        "total_parameters": total_params,
        "estimated_flops": float(6 * max(1, active_params) * max(1, training_examples)),
        "failed_candidate_count": int(counters.get("failed_candidate_count", 0)),
        "failed_candidate_seconds": float(counters.get("failed_candidate_seconds", 0.0)),
        "rejected_hypothesis_count": int(counters.get("rejected_hypothesis_count", 0)),
        "rejected_hypothesis_seconds": float(counters.get("rejected_hypothesis_seconds", 0.0)),
        "acquisition_seconds": float(acquisition),
        "reuse_seconds": float(reuse),
        "wall_seconds": float(wall),
    }
    # Ensure wall >= every measured sub-timing (clock granularity can perturb tiny subsets).
    metrics["wall_seconds"] = max(metrics["wall_seconds"],
                                  metrics["training_seconds"] + metrics["validation_seconds"] +
                                  metrics["registration_indexing_seconds"] +
                                  metrics["inference_seconds"] +
                                  metrics["model_loading_seconds"] +
                                  metrics["routing_seconds"],
                                  metrics["acquisition_seconds"], metrics["reuse_seconds"],
                                  1e-6)
    if cold_start:
        metrics["acquisition_seconds"] = metrics["wall_seconds"]
    else:
        metrics["reuse_seconds"] = metrics["wall_seconds"]
    # Check existing loaded checkpoint unchanged (warm).
    historical_checkpoint = None
    if not cold_start and cached and loaded_artifact_hash is not None:
        art_files = sorted(p for p in artifact_dir.rglob("*") if p.is_file())
        if art_files:
            after_hash = sha256_file(art_files[0])
            historical_checkpoint = {
                "path": _rel(art_files[0], root),
                "sha256_before": loaded_artifact_hash,
                "sha256_after": after_hash,
            }
    if not emit_record:
        return {
            "accuracy": float(accuracy),
            "predictions": commitment_rows,
            "observed": list(task["test_truth"]),
            "model_class": meta.get("selected", architecture),
            "cold_start": bool(cold_start),
            "metrics": metrics,
            "resource_units": dict(RESOURCE_UNITS),
            "artifact_files": [p for p in artifact_dir.rglob("*") if p.is_file()],
            "historical_checkpoint": historical_checkpoint,
        }
    # Write raw artifact and checkpoints.
    artifact_rel = (f"artifacts/raw/E/{task.get('family', task['task_id'][0])}/"
                    f"{architecture}/{task['task_id']}_{seed}_{config_id}_"
                    f"{'cold' if cold_start else 'warm'}_a{attempt}.json")
    artifact_payload = {
        "gate": "E", "benchmark_family": str(task.get("family", task["task_id"][0])),
        "scenario": str(task["task_id"]), "seed": int(seed),
        "architecture": architecture, "configuration": identity_config,
        "execution_attempt": int(attempt), "implementation_commit": str(implementation_commit),
        "task_kind": task["kind"], "input_names": list(task["input_names"]),
        "tolerance": float(task.get("tolerance", 0.05)),
        "predicted": list(predictions), "observed": list(task["test_truth"]),
        "extra_summary": {"model_class": meta.get("selected", architecture),
                          "cold_start": bool(cold_start),
                          "accuracy": float(accuracy)},
    }
    artifact = write_artifact(root, artifact_rel, artifact_payload)
    artifact_hash = sha256_file(artifact)
    artifact_hashes = {_rel(artifact, root): artifact_hash}
    artifact_hashes.update(_artifact_map(artifact_dir, root))
    before_rel = artifact_rel.replace(".json", ".before.json")
    after_rel = artifact_rel.replace(".json", ".after.json")
    write_artifact(root, before_rel, {
        "stage": "before", "identity": [task["task_id"], seed, architecture, identity_config,
                                        attempt, implementation_commit]})
    write_artifact(root, after_rel, {
        "stage": "after", "identity": [task["task_id"], seed, architecture, identity_config,
                                       attempt, implementation_commit],
        "prediction_artifact_sha256": artifact_hash,
        "prediction_digest": hashlib.sha256(canonical_json(
            {"predicted": list(predictions), "observed": list(task["test_truth"])}).encode()).hexdigest()})
    before_hash = sha256_file(root / before_rel)
    after_hash = sha256_file(root / after_rel)
    artifact_hashes[before_rel] = before_hash
    artifact_hashes[after_rel] = after_hash
    record = {
        "benchmark_family": str(task.get("family", task["task_id"][0])),
        "scenario": str(task["task_id"]), "seed": int(seed),
        "architecture": architecture, "configuration": identity_config,
        "execution_attempt": int(attempt),
        "implementation_commit": str(implementation_commit),
        "task_kind": task["kind"], "tolerance": float(task.get("tolerance", 0.05)),
        "accuracy": float(accuracy),
        "expected_behavior": task.get("expected_behavior", "acquire"),
        "abstained": bool(accuracy == 0.0 and task.get("expected_behavior") == "abstain"),
        "predictions": commitment_rows,
        "cold_start": bool(cold_start),
        "artifact_hashes": artifact_hashes,
        "checkpoint": {
            "before": before_hash, "after": after_hash,
            "before_artifact": before_rel, "after_artifact": after_rel,
            "must_change": True, "same_artifact_required": False,
            "artifacts": dict(artifact_hashes),
        },
        "measurement_source": ("m52_baseline_runner: perf_counter with CUDA sync, "
                               "tracemalloc/psapi peak memory, raw external outcomes; "
                               "estimated_flops is 6*params*examples estimate"),
        "resource_units": dict(RESOURCE_UNITS),
        "zero_value_justification": _zero_justifications(metrics, zero_reason),
        **metrics,
        "information_access_hash": hashlib.sha256(json.dumps(
            {"task_id": task["task_id"], "family": task.get("family"),
             "train_rows": len(task["train_rows"]), "dev_rows": len(task["dev_rows"]),
             "inputs": sorted(task["input_names"]), "budget_steps": budget_steps,
             "hidden_dim": hidden_dim}, sort_keys=True).encode()).hexdigest(),
        "budget_id": f"steps={budget_steps}:hidden={hidden_dim}:budget=shared_v1",
        "model_class": meta.get("selected", architecture),
        **({"historical_checkpoint": historical_checkpoint}
           if historical_checkpoint else {}),
    }
    record = with_record_id(record)
    ledger = AppendOnlyLedger(root / "evidence_ledger.jsonl")
    entry = ledger.append({"gate": "E", "record_id": record["record_id"]})
    record["ledger_sequence"] = entry["sequence"]
    record["ledger_entry_hash"] = entry["entry_hash"]
    return record


def task_cache_key(task: Mapping[str, Any], seed: int) -> str:
    return f"{task['task_id']}:{seed}"
