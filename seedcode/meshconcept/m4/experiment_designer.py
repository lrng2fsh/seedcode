"""Experiment selection policies over competing executable hypotheses.

All policies operate on public action specifications and hypothesis predictions only.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.hypotheses import Hypothesis

POLICIES = ("random", "coverage", "max_disagreement", "expected_information_gain",
            "uncertainty", "novelty", "counterfactual", "adaptive")


def _action_key(action: Mapping[str, Any]) -> str:
    return json.dumps({str(k): action[k] for k in sorted(action)}, sort_keys=True,
                      separators=(",", ":"))


def _feature_vector(action: Mapping[str, Any], variable_names: Sequence[str] | None = None
                    ) -> np.ndarray:
    names = list(variable_names or sorted(action.keys()))
    vals: list[float] = []
    for name in names:
        v = action.get(name, 0.0)
        try:
            vals.append(float(v))
        except Exception:
            vals.append(0.0)
    return np.asarray(vals, dtype=np.float64)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else 0.0


def _predictions(hypotheses: Sequence[Hypothesis], action: Mapping[str, Any]
                 ) -> tuple[list[Any], bool]:
    values: list[Any] = []
    categorical = True
    for h in hypotheses:
        val = h.predict_mapping(action)
        values.append(val)
        if h.kind != "categorical":
            categorical = False
    return values, categorical


def _entropy_from_weights(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    nz = w[w > 1e-15]
    if len(nz) == 0:
        return 0.0
    return float(-np.sum(nz * np.log(nz)))


def _information_gain(pred_values: list[Any], weights: np.ndarray,
                      categorical: bool) -> float:
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    if categorical:
        groups: dict[Any, float] = {}
        for value, weight in zip(pred_values, w):
            key = value if not isinstance(value, float) else round(value, 8)
            groups[key] = groups.get(key, 0.0) + float(weight)
        p_y = np.asarray(list(groups.values()), dtype=np.float64)
        h_y = _entropy_from_weights(p_y)
        conditional = 0.0
        for py in p_y:
            if py <= 1e-15:
                continue
            conditional += float(py) * float(math.log(max(py, 1e-15)))  # placeholder
        # Exact I(H;Y) = H(Y) + sum_groups sum_{h in group} w_h log(w_h / p_y).
        info = h_y
        for value, weight in zip(pred_values, w):
            key = value if not isinstance(value, float) else round(value, 8)
            py = groups[key]
            if weight > 1e-15 and py > 1e-15:
                info += float(weight) * float(math.log(weight / py))
        return float(max(0.0, info))
    vals = np.asarray([float(v) for v in pred_values], dtype=np.float64)
    mean = float(np.sum(w * vals))
    variance = float(np.sum(w * (vals - mean) ** 2))
    return float(math.log1p(max(0.0, variance)))


@dataclass
class SelectionResult:
    index: int
    policy: str
    action: dict[str, Any]
    scores: dict[str, float]
    score_table: list[dict[str, float]] | None = None


def score_actions(actions: Sequence[Mapping[str, Any]], hypotheses: Sequence[Hypothesis],
                  policy: str, *, history_actions: Sequence[Mapping[str, Any]] = (),
                  weights: Sequence[float] | None = None,
                  variable_names: Sequence[str] | None = None,
                  rng: np.random.Generator | None = None,
                  tolerance: float = 1e-9) -> tuple[list[dict[str, float]], list[list[Any]], bool]:
    if policy not in POLICIES:
        raise ValueError(f"unknown experiment policy: {policy}")
    n_actions = len(actions)
    n_hyp = len(hypotheses)
    if n_actions == 0 or n_hyp == 0:
        raise ValueError("actions and hypotheses must be non-empty")
    w = np.asarray(weights if weights is not None else np.ones(n_hyp), dtype=np.float64)
    if len(w) != n_hyp:
        raise ValueError("weights length mismatch")
    w = w / max(float(w.sum()), 1e-12)
    hist_features = [_feature_vector(a, variable_names) for a in history_actions]
    hist_keys = {_action_key(a) for a in history_actions}
    action_features = [_feature_vector(a, variable_names) for a in actions]
    scores: list[dict[str, float]] = []
    predictions_all: list[list[Any]] = []
    for idx, action in enumerate(actions):
        preds, categorical = _predictions(hypotheses, action)
        predictions_all.append(preds)
        row: dict[str, float] = {}
        # Random score is filled below (deterministic random tie-break independent of policy).
        if hist_features:
            distances = [_distance(action_features[idx], h) for h in hist_features]
            cover = float(min(distances))
            novelty = float(np.mean(distances)) if distances else 0.0
        else:
            cover = 1.0
            novelty = 1.0
        duplicate = _action_key(action) in hist_keys
        row["coverage"] = cover
        row["novelty"] = novelty + (0.0 if duplicate else 0.05)
        if categorical:
            # Pairwise disagreements among hypotheses.
            disag = 0.0
            if n_hyp > 1:
                for i in range(n_hyp):
                    for j in range(i + 1, n_hyp):
                        if preds[i] != preds[j]:
                            disag += float(w[i] * w[j])
                disag = disag / max(1e-12, float(0.5 * (1.0 - float(np.sum(w * w))))) if n_hyp > 1 else 0.0
                disag = float(min(1.0, max(0.0, disag)))
            else:
                disag = 0.0
            row["max_disagreement"] = disag
            groups: dict[Any, float] = {}
            for value, weight in zip(preds, w):
                groups[value] = groups.get(value, 0.0) + float(weight)
            row["uncertainty"] = _entropy_from_weights(
                np.asarray(list(groups.values()), dtype=np.float64))
            row["expected_information_gain"] = _information_gain(preds, w, True)
            # Counterfactual: disagreement with the highest-weight hypothesis prediction.
            top_idx = int(np.argmax(w))
            row["counterfactual"] = float(sum(
                float(w[k]) for k in range(n_hyp) if preds[k] != preds[top_idx]))
        else:
            vals = np.asarray([float(v) for v in preds], dtype=np.float64)
            mean = float(np.sum(w * vals))
            std = float(np.sqrt(max(0.0, float(np.sum(w * (vals - mean) ** 2)))))
            spread = float(np.max(vals) - np.min(vals)) if n_hyp > 1 else 0.0
            denom = max(1e-9, abs(mean) + spread + 1.0)
            row["max_disagreement"] = float(spread / denom)
            row["uncertainty"] = float(std / denom)
            row["expected_information_gain"] = _information_gain(preds, w, False)
            top_idx = int(np.argmax(w))
            row["counterfactual"] = float(abs(vals[top_idx] - float(np.mean(vals))) / denom)
        # Adaptive combines information, disagreement, uncertainty and novelty with a
        # redundancy penalty for already-observed actions.
        adaptive = (0.45 * row["expected_information_gain"]
                    + 0.25 * row["max_disagreement"]
                    + 0.20 * row["uncertainty"]
                    + 0.10 * row["coverage"]
                    + 0.05 * row["novelty"])
        if duplicate:
            adaptive -= 0.5
        row["adaptive"] = float(adaptive)
        if rng is not None:
            row["random"] = float(rng.random())
        else:
            row["random"] = float(((idx * 1103515245 + 12345) % (2**31)) / (2**31))
        scores.append(row)
    return scores, predictions_all, bool(all(h.kind == "categorical" for h in hypotheses))


def select_action(actions: Sequence[Mapping[str, Any]], hypotheses: Sequence[Hypothesis],
                  policy: str, *, history_actions: Sequence[Mapping[str, Any]] = (),
                  weights: Sequence[float] | None = None,
                  variable_names: Sequence[str] | None = None,
                  rng: np.random.Generator | None = None) -> SelectionResult:
    if policy == "random":
        if len(actions) == 0:
            raise ValueError("actions must be non-empty")
        generator = rng if rng is not None else np.random.default_rng()
        idx = int(generator.integers(0, len(actions)))
        return SelectionResult(index=idx, policy=policy, action=dict(actions[idx]),
                               scores={"random": float(generator.random())},
                               score_table=None)
    scores, _, _ = score_actions(
        actions, hypotheses, policy, history_actions=history_actions, weights=weights,
        variable_names=variable_names, rng=rng)
    values = [row[policy] for row in scores]
    best = int(np.argmax(np.asarray(values, dtype=np.float64)))
    return SelectionResult(
        index=best, policy=policy, action=dict(actions[best]),
        scores={key: float(scores[best][key]) for key in scores[best]},
        score_table=scores,
    )


def posterior_weights(hypotheses: Sequence[Hypothesis], *, complexity_penalty: float = 0.35
                      ) -> np.ndarray:
    weights = np.asarray([
        math.exp(-complexity_penalty * float(h.complexity or 1)) for h in hypotheses
    ], dtype=np.float64)
    return weights / max(float(weights.sum()), 1e-12)
