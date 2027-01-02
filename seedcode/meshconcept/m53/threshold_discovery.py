"""General threshold and piecewise-function discovery from permitted public data.

No benchmark formulas, threshold parameters or variable names are hard-coded.  The learner
uses only public train/dev rows, scans candidate split locations from observed values,
fits affine (continuous) or majority (categorical) leaves, and selects structure by
validation performance with bounded complexity and observations.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m52.baseline_registry import _dev_accuracy


def _fit_affine(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(y) == 0:
        return {"constant": 0.0, "coef": [0.0] * X.shape[1], "kind": "constant"}
    if len(y) < X.shape[1] + 2 or X.shape[0] < 2:
        return {"constant": float(np.mean(y)), "coef": [0.0] * X.shape[1],
                "kind": "constant"}
    design = np.column_stack([np.ones(len(y)), X])
    try:
        if np.linalg.matrix_rank(design) < design.shape[1]:
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
        else:
            ridge = 1e-6 * np.eye(design.shape[1])
            ridge[0, 0] = 0.0
            coef = np.linalg.solve(design.T @ design + ridge, design.T @ y)
        return {"constant": float(coef[0]),
                "coef": [float(v) for v in coef[1:]], "kind": "affine"}
    except Exception:
        return {"constant": float(np.mean(y)), "coef": [0.0] * X.shape[1],
                "kind": "constant"}


def _predict_affine(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    coef = np.asarray(model.get("coef") or [], dtype=np.float64)
    if len(coef) != X.shape[1]:
        coef = np.zeros(X.shape[1])
    return float(model.get("constant", 0.0)) + X @ coef


def _majority(y: np.ndarray) -> int:
    if len(y) == 0:
        return 0
    values, counts = np.unique(y.astype(np.int64), return_counts=True)
    return int(values[int(np.argmax(counts))])


class ThresholdModel:
    def __init__(self, tree: dict[str, Any], *, kind: str, input_names: Sequence[str],
                 tolerance: float, info: Mapping[str, Any] | None = None):
        self.tree = copy.deepcopy(tree)
        self.kind = str(kind)
        self.input_names = list(input_names)
        self.tolerance = float(tolerance)
        self.info = dict(info or {})
        self.params = 0

    def _leaf_predict(self, node: Mapping[str, Any], row: Mapping[str, Any]) -> Any:
        if self.kind == "categorical":
            return int(node.get("class", 0))
        x = np.asarray([float(row.get(n, 0.0)) for n in self.input_names],
                       dtype=np.float64).reshape(1, -1)
        return float(_predict_affine(node["affine"], x)[0])

    def predict(self, row: Mapping[str, Any]) -> Any:
        node = self.tree
        while not node.get("leaf", True):
            try:
                value = float(row.get(node["var"], 0.0))
            except (TypeError, ValueError):
                value = 0.0
            node = node["left"] if value <= float(node["threshold"]) else node["right"]
        return self._leaf_predict(node, row)

    def predict_rows(self, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
        return [self.predict(row) for row in rows]

    @property
    def complexity(self) -> int:
        return int(self.info.get("leaves", 1))

    @property
    def expression(self) -> str:
        return str(self.info.get("expression", "piecewise_model"))

    def to_dict(self) -> dict[str, Any]:
        return {"architecture": "threshold_piecewise_model", "kind": self.kind,
                "input_names": self.input_names, "tolerance": self.tolerance,
                "tree": self.tree, "info": self.info}


def _matrix(rows: Sequence[Mapping[str, Any]], names: Sequence[str]) -> np.ndarray:
    if not rows:
        return np.zeros((0, len(names)), dtype=np.float64)
    return np.asarray([[float(r.get(n, 0.0)) for n in names] for r in rows],
                      dtype=np.float64)


def _candidate_thresholds(values: np.ndarray) -> list[float]:
    unique = np.unique(values)
    if len(unique) <= 1:
        return []
    if len(unique) <= 28:
        mids = [(float(unique[i]) + float(unique[i + 1])) / 2.0
                for i in range(len(unique) - 1)]
    else:
        qs = np.quantile(values, np.linspace(0.04, 0.96, 25))
        mids = sorted(set(float(q) for q in np.unique(qs)))
    return mids


def _expression(node: Mapping[str, Any], depth: int = 0) -> str:
    if node.get("leaf", True):
        if node.get("kind") == "categorical" or "class" in node:
            return f"class({node.get('class', 0)})"
        aff = node.get("affine") or {}
        terms = [f"{float(aff.get('constant', 0.0)):.4g}"]
        for name, coef in zip(node.get("input_names", []), aff.get("coef", [])):
            if abs(float(coef)) > 1e-12:
                terms.append(f"{float(coef):.4g}*{name}")
        return " + ".join(terms)
    return (f"if {node['var']} <= {float(node['threshold']):.4g} then "
            f"({_expression(node['left'], depth + 1)}) else "
            f"({_expression(node['right'], depth + 1)})")


def fit_threshold_model(public: Mapping[str, Any], *, max_depth: int | None = None,
                        min_leaf: int = 8, max_candidates: int = 1400,
                        variables: Sequence[str] | None = None
                        ) -> tuple[ThresholdModel, dict[str, Any]]:
    if max_depth is None:
        max_depth = 4 if str(public.get("kind")) == "categorical" else 3
    allowed_split_vars = set(str(v) for v in variables) if variables is not None else None
    started = time.perf_counter()
    names = list(public["input_names"])
    kind = str(public["kind"])
    tolerance = float(public.get("tolerance", 0.05))
    train_rows = list(public.get("train_rows") or [])
    dev_rows = list(public.get("validation_rows") or public.get("dev_rows") or [])
    if not dev_rows:
        dev_rows = train_rows
    X_train = _matrix(train_rows, names)
    X_dev = _matrix(dev_rows, names)
    if kind == "categorical":
        y_train = np.asarray([int(r["y"]) for r in train_rows], dtype=np.int64)
        y_dev = np.asarray([int(r["y"]) for r in dev_rows], dtype=np.int64)
    else:
        y_train = np.asarray([float(r["y"]) for r in train_rows], dtype=np.float64)
        y_dev = np.asarray([float(r["y"]) for r in dev_rows], dtype=np.float64)
    stats = {"candidate_splits_evaluated": 0, "leaves": 1, "depth_used": 0,
             "max_depth": int(max_depth)}

    def tree_predictions(tree: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
        if kind == "categorical":
            out = np.zeros(len(X), dtype=np.int64)
        else:
            out = np.zeros(len(X), dtype=np.float64)
        if tree.get("leaf", True):
            if kind == "categorical":
                out[:] = int(tree.get("class", 0))
            else:
                out[:] = _predict_affine(tree["affine"], X)
            return out
        j = names.index(tree["var"])
        mask = X[:, j] <= float(tree["threshold"])
        if np.any(mask):
            out[mask] = tree_predictions(tree["left"], X[mask])
        if np.any(~mask):
            out[~mask] = tree_predictions(tree["right"], X[~mask])
        return out

    def accuracy(tree: Mapping[str, Any], dev_idx: np.ndarray) -> float:
        if len(dev_idx) == 0:
            return 0.0
        X = X_dev[dev_idx]
        y = y_dev[dev_idx]
        pred = tree_predictions(tree, X)
        if kind == "categorical":
            return float(np.mean(pred.astype(np.int64) == y.astype(np.int64)))
        return float(np.mean(np.abs(pred.astype(np.float64) - y.astype(np.float64))
                             <= tolerance))

    def leaf_loss(X: np.ndarray, y: np.ndarray, idx: np.ndarray) -> float:
        if len(idx) == 0:
            return 0.0
        if kind == "categorical":
            vals = y[idx]
            _, counts = np.unique(vals, return_counts=True)
            probs = counts.astype(np.float64) / max(1, len(vals))
            # Gini impurity (rather than 0/1 loss) permits informative splits that
            # enable subsequent pure leaves even when immediate accuracy ties.
            return float(len(vals) * (1.0 - np.sum(probs ** 2)))
        aff = _fit_affine(X[idx], y[idx])
        residual = y[idx] - _predict_affine(aff, X[idx])
        return float(np.sum(residual ** 2))

    def make_leaf(X: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
        if kind == "categorical":
            cls = _majority(y[idx])
            return {"leaf": True, "kind": "categorical", "class": int(cls),
                    "n_samples": int(len(idx))}
        aff = _fit_affine(X[idx], y[idx])
        return {"leaf": True, "kind": "affine", "affine": aff,
                "n_samples": int(len(idx)), "input_names": names}

    def build(train_idx: np.ndarray, dev_idx: np.ndarray, depth: int) -> dict[str, Any]:
        leaf = make_leaf(X_train, y_train, train_idx)
        base_loss = leaf_loss(X_train, y_train, train_idx)
        base_dev = accuracy(leaf, dev_idx)
        if depth >= int(max_depth) or len(train_idx) < 2 * int(min_leaf):
            return leaf
        candidates = []
        for j, name in enumerate(names):
            if allowed_split_vars is not None and name not in allowed_split_vars:
                continue
            col_train = X_train[train_idx, j]
            for threshold in _candidate_thresholds(col_train):
                left = train_idx[col_train <= threshold]
                right = train_idx[col_train > threshold]
                if len(left) < int(min_leaf) or len(right) < int(min_leaf):
                    continue
                stats["candidate_splits_evaluated"] += 1
                if stats["candidate_splits_evaluated"] > int(max_candidates):
                    break
                gain = base_loss - (leaf_loss(X_train, y_train, left) +
                                    leaf_loss(X_train, y_train, right))
                if gain <= 1e-9:
                    continue
                candidates.append((gain, j, name, float(threshold), left, right))
            if stats["candidate_splits_evaluated"] > int(max_candidates):
                break
        if not candidates:
            return leaf
        candidates.sort(key=lambda item: item[0], reverse=True)
        top = candidates[:8]
        best = None
        best_score = (base_dev, -1e-9)
        for gain, j, name, threshold, left, right in top:
            left_leaf = make_leaf(X_train, y_train, left)
            right_leaf = make_leaf(X_train, y_train, right)
            cand = {"leaf": False, "var": name, "threshold": float(threshold),
                    "left": left_leaf, "right": right_leaf, "train_gain": float(gain)}
            acc = accuracy(cand, dev_idx)
            score = (acc, float(gain))
            min_gain = -0.01 if kind == "categorical" else 0.004
            if acc > base_dev + min_gain and score > best_score:
                if kind == "categorical" and gain <= 0.0005 * len(train_idx):
                    continue
                best_score = score
                best = (gain, j, name, threshold, left, right)
        if best is None:
            return leaf
        gain, j, name, threshold, left, right = best
        dev_mask = X_dev[dev_idx, j] <= threshold
        left_dev = dev_idx[dev_mask]
        right_dev = dev_idx[~dev_mask]
        left_node = build(left, left_dev, depth + 1)
        right_node = build(right, right_dev, depth + 1)
        refined = {"leaf": False, "var": name, "threshold": float(threshold),
                   "left": left_node, "right": right_node, "train_gain": float(gain)}
        return refined

    train_idx = np.arange(len(train_rows), dtype=np.int64)
    dev_idx = np.arange(len(dev_rows), dtype=np.int64)
    tree = build(train_idx, dev_idx, 0)

    def count_leaves(node: Mapping[str, Any]) -> int:
        if node.get("leaf", True):
            return 1
        return count_leaves(node["left"]) + count_leaves(node["right"])

    def max_depth_used(node: Mapping[str, Any], d: int = 0) -> int:
        if node.get("leaf", True):
            return d
        return max(max_depth_used(node["left"], d + 1),
                   max_depth_used(node["right"], d + 1))

    stats["leaves"] = count_leaves(tree)
    stats["depth_used"] = max_depth_used(tree)
    stats["train_seconds"] = float(time.perf_counter() - started)
    stats["dev_accuracy"] = accuracy(tree, dev_idx)
    stats["expression"] = _expression(tree)
    info = {**stats, "candidates_evaluated": int(stats["candidate_splits_evaluated"]),
            "selected_dev_accuracy": float(stats["dev_accuracy"])}
    model = ThresholdModel(tree, kind=kind, input_names=names, tolerance=tolerance,
                           info=info)
    return model, info


def fit_single_threshold_candidate(public: Mapping[str, Any]) -> tuple[ThresholdModel, dict[str, Any]]:
    return fit_threshold_model(public, max_depth=1, min_leaf=6)


if __name__ == "__main__":
    from seedcode.meshconcept.m52.benchmark_families import family_a
    for seed in (42, 43, 44, 45, 46, 881296191, 941569442, 1035605988):
        task = family_a(seed)[3]
        model, info = fit_threshold_model(task)
        print(seed, info["dev_accuracy"], info["expression"][:120],
              "cands", info["candidate_splits_evaluated"],
              "leaves", info["leaves"], "sec", round(info["train_seconds"], 3))
