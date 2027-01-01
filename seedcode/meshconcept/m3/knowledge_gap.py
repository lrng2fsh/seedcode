"""M3 preliminary knowledge-gap evidence, detector and benchmark evaluation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m22.world import N_VARIABLES, VOCAB_SIZE
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3 import planner as PLAN
from seedcode.meshconcept.m3.registry import ConceptRegistry

GAP_FEATURE_NAMES = [
    "verified_success", "single_step_any_match", "single_step_match_count_norm",
    "single_step_min_mismatch", "descriptor_min_mismatch", "search_complete",
    "search_budget_exhausted", "horizon_exhausted", "permitted_horizon_norm",
    "changed_variable_count_norm", "changed_variables_supported",
    "max_router_score", "router_top1_top2_margin", "router_score_entropy",
    "model_confidence_mean", "model_uncertainty_mean", "input_support_distance",
    "input_boundary_fraction", "initial_observation_missing_fraction",
    "goal_observation_missing_fraction", "observed_outcome_disagreement",
]
GAP_LABELS = ["SOLVED", "SEARCH_EXHAUSTED", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS",
              "OUTSIDE_COMPETENCE", "POTENTIAL_KNOWLEDGE_GAP"]


@dataclass
class GapLogisticModel:
    weights: np.ndarray | None = None
    bias: float = 0.0
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    lr: float = 0.08
    steps: int = 300

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean[None, :]) / self.std[None, :]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GapLogisticModel":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-6] = 1.0
        Z = self._standardize(X)
        self.weights = np.zeros(Z.shape[1], dtype=np.float64)
        self.bias = 0.0
        # balanced class weights to avoid all-negative collapse on small positives
        pos = max(float(y.sum()), 1.0); neg = max(float(len(y) - y.sum()), 1.0)
        w_pos = len(y) / (2.0 * pos); w_neg = len(y) / (2.0 * neg)
        for _ in range(self.steps):
            logits = Z @ self.weights + self.bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            sample_w = np.where(y > 0.5, w_pos, w_neg)
            grad_w = Z.T @ (sample_w * (probs - y)) / len(y) + 1e-3 * self.weights
            grad_b = float(np.mean(sample_w * (probs - y)))
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or self.mean is None:
            raise ValueError("gap detector not fitted")
        Z = self._standardize(np.asarray(X, dtype=np.float64))
        logits = Z @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def to_dict(self) -> dict[str, Any]:
        return {"weights": self.weights.tolist() if self.weights is not None else None,
                "bias": float(self.bias),
                "mean": self.mean.tolist() if self.mean is not None else None,
                "std": self.std.tolist() if self.std is not None else None,
                "lr": self.lr, "steps": self.steps}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GapLogisticModel":
        model = cls(lr=float(data.get("lr", 0.08)), steps=int(data.get("steps", 300)))
        model.weights = np.asarray(data["weights"], dtype=np.float64)
        model.bias = float(data["bias"])
        model.mean = np.asarray(data["mean"], dtype=np.float64)
        model.std = np.asarray(data["std"], dtype=np.float64)
        return model


def _single_step_model_evidence(
    registry: ConceptRegistry, initial: np.ndarray, goal: np.ndarray,
    *, device: torch.device, role_visible: bool = True,
) -> dict[str, Any]:
    b = len(initial); n = len(registry)
    matches = np.zeros((b, n), dtype=bool)
    min_mismatch = np.full(b, N_VARIABLES, dtype=np.int64)
    matched_next = np.zeros((b, N_VARIABLES), dtype=np.int64)
    first_match = np.full(b, -1, dtype=np.int64)
    model_executions = 0
    forward_calls = 0
    started = time.perf_counter()
    for j, cid in enumerate(registry.ids()):
        meta = registry.metadata[cid]
        t = int(meta.target_role); s = int(meta.source_role)
        local = np.stack([initial[:, t], initial[:, s]], axis=1)
        x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                       F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1
                      ).float().to(device)
        model = registry.load_model(cid, device)
        with torch.inference_mode():
            pred = torch.argmax(model(x), dim=1).cpu().numpy()
        nxt = initial.copy(); nxt[:, t] = pred
        mismatch = (nxt != goal).sum(axis=1)
        min_mismatch = np.minimum(min_mismatch, mismatch)
        match = mismatch == 0
        matches[:, j] = match
        new = match & (first_match < 0)
        if new.any():
            first_match[new] = j; matched_next[new] = nxt[new]
        model_executions += b; forward_calls += 1
    elapsed = time.perf_counter() - started
    any_match = matches.any(axis=1)
    return {"any_match": any_match, "match_count": matches.sum(axis=1),
            "min_mismatch": min_mismatch, "first_match": first_match,
            "matched_next_state": matched_next,
            "model_executions": model_executions, "forward_calls": forward_calls,
            "latency_ms": elapsed * 1000.0,
            "matches": matches}


def _router_score_features(registry: ConceptRegistry, initial: np.ndarray,
                           goal: np.ndarray, router_score_fn: Callable,
                           device: torch.device) -> dict[str, Any]:
    scores = np.asarray(router_score_fn(initial, goal), dtype=np.float64)
    n = scores.shape[1]
    finite = scores.copy()
    finite[~np.isfinite(finite)] = -1e9
    max_score = finite.max(axis=1)
    order = np.argsort(-finite, axis=1)
    top1 = np.take_along_axis(finite, order[:, :1], axis=1)[:, 0]
    top2 = (np.take_along_axis(finite, order[:, 1:2], axis=1)[:, 0]
            if n > 1 else np.full(len(scores), -1e9))
    margin = top1 - top2
    # softmax entropy over finite candidate scores
    logits = finite - finite.max(axis=1, keepdims=True)
    probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1) / max(np.log(max(n, 2)), 1e-9)
    # candidate model confidence from behavior tables for top-3 compatible concepts
    view = registry.public_views()
    tables = view["behavior_tables"]; t_roles = np.asarray(view["target_roles"])
    s_roles = np.asarray(view["source_roles"])
    top_k = min(3, n)
    confs = []; uncs = []
    for rank in range(top_k):
        idx = order[:, rank]
        x_t = initial[np.arange(len(initial)), t_roles[idx]]
        x_s = initial[np.arange(len(initial)), s_roles[idx]]
        p = tables[idx, x_t, x_s, :]
        confs.append(p.max(axis=1))
        uncs.append(-(p * np.log(np.clip(p, 1e-9, 1.0))).sum(axis=1) / np.log(VOCAB_SIZE))
    return {"max_router_score": max_score, "router_margin": margin,
            "router_entropy": entropy,
            "model_confidence_mean": np.mean(confs, axis=0),
            "model_uncertainty_mean": np.mean(uncs, axis=0)}


def _descriptor_min_mismatch(registry: ConceptRegistry, initial: np.ndarray,
                             goal: np.ndarray) -> np.ndarray:
    view = registry.public_views()
    tables = view["behavior_tables"]
    n = len(registry)
    t_roles = np.asarray(view["target_roles"], dtype=np.int64)
    s_roles = np.asarray(view["source_roles"], dtype=np.int64)
    idx_n = np.arange(n)[None, :]
    x_t = initial[:, t_roles]; x_s = initial[:, s_roles]
    pred = tables[idx_n, x_t, x_s, :].argmax(axis=2)
    current_mis = (initial != goal).sum(axis=1)[:, None]
    target_mis = (initial[:, t_roles] != goal[:, t_roles]).astype(np.int64)
    new_mis = current_mis - target_mis + (pred != goal[:, t_roles]).astype(np.int64)
    return new_mis.min(axis=1)


def extract_gap_evidence(
    registry: ConceptRegistry, tasks: Sequence[Mapping[str, Any]], *,
    router_score_fn: Callable, planner_config: Mapping[str, Any],
    reference_states: np.ndarray, device: str | torch.device = "cpu",
    compatibility_model: Any | None = None, embedding_router: Any | None = None,
) -> list[dict[str, Any]]:
    target_device = torch.device(device)
    n_tasks = len(tasks)
    initial = np.asarray([t["initial"] for t in tasks], dtype=np.int64)
    goal = np.asarray([t["goal"] for t in tasks], dtype=np.int64)
    initial_masks = np.asarray([t.get("initial_observation_mask",
                                         [True] * N_VARIABLES) for t in tasks], dtype=bool)
    goal_masks = np.asarray([t.get("goal_observation_mask",
                                    [True] * N_VARIABLES) for t in tasks], dtype=bool)
    # Single-step model-based verification/evidence for all tasks (actual frozen models).
    single = _single_step_model_evidence(registry, initial, goal, device=target_device)
    router_feats = _router_score_features(registry, initial, goal, router_score_fn,
                                          target_device)
    desc_min = _descriptor_min_mismatch(registry, initial, goal)
    support_dist = BM.minimum_hamming_distances(initial, np.asarray(reference_states))
    changed_count = (initial != goal).sum(axis=1)
    boundary_fraction = (initial == 3).sum(axis=1).astype(np.float64) / N_VARIABLES
    library_targets = sorted({int(registry.metadata[cid].target_role)
                              for cid in registry.ids()})
    changed_supported = np.asarray([
        bool(np.all(np.isin(np.where(initial[i] != goal[i])[0], library_targets)))
        for i in range(n_tasks)], dtype=bool)
    initial_missing = 1.0 - initial_masks.mean(axis=1)
    goal_missing = 1.0 - goal_masks.mean(axis=1)
    outcome_disagreement = np.asarray([
        len({tuple(o.tolist()) for o in t.get("observed_outcomes", [t["goal"]])}) > 1
        for t in tasks], dtype=bool)
    horizons = np.asarray([int(t.get("permitted_horizon", 1)) for t in tasks], dtype=np.int64)
    # Planner search for multi-step tasks (horizon > 1).
    planner_result_by_index: dict[int, dict[str, Any]] = {}
    for horizon in sorted({int(h) for h in horizons if int(h) > 1}):
        indices = [i for i in range(n_tasks) if int(horizons[i]) == horizon]
        plan = PLAN.plan_batch(
            registry, initial[indices], goal[indices],
            mode=planner_config.get("mode", "goal_conditioned_beam"),
            beam_width=int(planner_config.get("beam_width", 8)),
            action_k=int(planner_config.get("action_k", 4)),
            max_depth=int(horizon),
            expansion_budget=int(planner_config.get("expansion_budget", 300)),
            retrieval_k=int(planner_config.get("retrieval_k", 10)),
            device=target_device, compatibility_model=compatibility_model,
            embedding_router=embedding_router,
            noise_prob=0.0, seed=int(planner_config.get("seed", 0)))
        for local_idx, global_idx in enumerate(indices):
            planner_result_by_index[global_idx] = {
                "success": bool(plan["task_success"][local_idx]),
                "search_budget_exhausted": bool(
                    plan["search_budget_exhausted"][local_idx]),
                "horizon_exhausted": bool(plan["horizon_exhausted"][local_idx]),
                "expansions": int(plan["expansions"][local_idx]),
                "plan": plan["plans"][local_idx],
                "plan_length": int(plan["plan_lengths"][local_idx]),
                "predicted_final_state": plan["final_predictions"][local_idx],
                "mode": plan["mode"],
            }
    evidence_list: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        horizon = int(horizons[i])
        if horizon == 1:
            verified_success = bool(single["any_match"][i])
            search_complete = True
            budget_exhausted = False; horizon_exhausted = False
            expansions = int(len(registry))
            plan = [int(single["first_match"][i])] if verified_success else []
            predicted_final = (single["matched_next_state"][i] if verified_success
                               else initial[i])
            planning_source = "exhaustive_single_step_model_verification"
            retry_recovered = bool(verified_success)
        else:
            pr = planner_result_by_index.get(i, {})
            verified_success = bool(pr.get("success", False))
            # Bounded beam/horizon planner failure is not a proof of non-existence.
            search_complete = bool(verified_success)
            budget_exhausted = bool(pr.get("search_budget_exhausted", False))
            horizon_exhausted = bool(pr.get("horizon_exhausted", False))
            expansions = int(pr.get("expansions", 0))
            plan = list(pr.get("plan", []))
            predicted_final = pr.get("predicted_final_state", initial[i])
            planning_source = "bounded_planner"
            retry_recovered = False
        if verified_success and horizon == 1 and int(task.get("_router_top1_correct", 1)) == 0:
            retry_recovered = True
        features = np.asarray([
            float(verified_success),
            float(single["any_match"][i]),
            float(single["match_count"][i]) / max(len(registry), 1),
            float(single["min_mismatch"][i]) / N_VARIABLES,
            float(desc_min[i]) / N_VARIABLES,
            float(search_complete),
            float(budget_exhausted), float(horizon_exhausted),
            float(horizon) / 20.0,
            float(changed_count[i]) / N_VARIABLES,
            float(changed_supported[i]),
            float(router_feats["max_router_score"][i]),
            float(router_feats["router_margin"][i]),
            float(router_feats["router_entropy"][i]),
            float(router_feats["model_confidence_mean"][i]),
            float(router_feats["model_uncertainty_mean"][i]),
            float(support_dist[i]),
            float(boundary_fraction[i]),
            float(initial_missing[i]), float(goal_missing[i]),
            float(outcome_disagreement[i]),
        ], dtype=np.float64)
        evidence_list.append({
            "task_index": i, "category": task.get("category"),
            "ground_truth_gap": bool(task.get("ground_truth_gap", False)),
            "solvable_known": bool(task.get("solvable_known", False)),
            "features": dict(zip(GAP_FEATURE_NAMES, features.tolist())),
            "feature_vector": features,
            "verified_success": verified_success,
            "planned_sequence": [int(v) for v in plan],
            "plan_length": len(plan),
            "predicted_final_state": predicted_final.tolist(),
            "planning_source": planning_source,
            "retry_recovered": bool(retry_recovered),
            "search_complete": bool(search_complete),
            "search_budget_exhausted": bool(budget_exhausted),
            "horizon_exhausted": bool(horizon_exhausted),
            "expansions": expansions,
            "detection_model_executions": int(single["model_executions"] / max(n_tasks, 1)
                                              + (expansions if horizon > 1 else 0)),
            "single_step_model_executions_total": int(single["model_executions"]),
            "single_step_latency_ms_total": float(single["latency_ms"]),
            "planner_expansions": int(expansions),
        })
    return evidence_list


def classify_gap_evidence(
    evidence: Mapping[str, Any], detector_score: float, *, threshold: float,
    support_distance_threshold: float,
) -> dict[str, Any]:
    f = evidence["features"]
    if f["observed_outcome_disagreement"] > 0.5:
        label, reason = "OUTSIDE_COMPETENCE", "stochastic_or_unpredictable_outcome"
    elif f["goal_observation_missing_fraction"] > 0.0:
        label, reason = "AMBIGUOUS", "goal_underspecified_or_ambiguous"
    elif f["initial_observation_missing_fraction"] > 0.0:
        label, reason = "INSUFFICIENT_EVIDENCE", "required_observation_information_missing"
    elif evidence["verified_success"]:
        label, reason = ("SOLVED", "retry_recovered_alternative_routing"
                         if evidence.get("retry_recovered") else "verified_solution")
    elif f["changed_variable_count_norm"] == 0.0:
        label, reason = "SOLVED", "no_action_required"
    elif f["changed_variables_supported"] < 0.5:
        label, reason = "OUTSIDE_COMPETENCE", "goal_impossible_under_available_actions"
    elif f["changed_variable_count_norm"] * N_VARIABLES > 1.0:
        label, reason = "OUTSIDE_COMPETENCE", "goal_nonlocal_or_unpredictable"
    elif f["input_support_distance"] > float(support_distance_threshold):
        label, reason = "OUTSIDE_COMPETENCE", "unfamiliar_input_or_generalization_failure"
    elif not evidence["search_complete"] or evidence["search_budget_exhausted"]:
        label, reason = "SEARCH_EXHAUSTED", "search_budget_or_horizon_exhausted"
    elif detector_score >= float(threshold):
        label, reason = "POTENTIAL_KNOWLEDGE_GAP", "no_supported_solution_within_horizon"
    else:
        label, reason = "SEARCH_EXHAUSTED", "no_solution_below_gap_score_threshold"
    return {"label": label, "reason": reason, "gap_score": float(detector_score),
            "threshold": float(threshold), "potential_knowledge_gap":
                label == "POTENTIAL_KNOWLEDGE_GAP"}


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    return BM.roc_auc_binary(scores.tolist(), labels.astype(int).tolist())


def _pr_points(scores: np.ndarray, labels: np.ndarray) -> list[dict[str, Any]]:
    order = np.argsort(-scores)
    points = []
    tp = 0; fp = 0; total_pos = int(labels.sum())
    for rank, idx in enumerate(order):
        if labels[idx]:
            tp += 1
        else:
            fp += 1
        prec = tp / max(tp + fp, 1); rec = tp / max(total_pos, 1)
        if rank == 0 or rank == len(order) - 1 or rank % max(1, len(order) // 50) == 0:
            points.append({"rank": rank + 1, "threshold": float(scores[idx]),
                           "precision": float(prec), "recall": float(rec)})
    return points


def fit_gap_detector(evidence_list: Sequence[Mapping[str, Any]]) -> GapLogisticModel:
    X = np.stack([e["feature_vector"] for e in evidence_list])
    y = np.asarray([1.0 if e["ground_truth_gap"] else 0.0 for e in evidence_list])
    return GapLogisticModel().fit(X, y)


def evaluate_gap_detector(
    evidence_list: Sequence[Mapping[str, Any]], model: GapLogisticModel, *,
    threshold: float, support_distance_threshold: float,
) -> dict[str, Any]:
    X = np.stack([e["feature_vector"] for e in evidence_list])
    scores = model.predict_proba(X)
    results = []
    for i, ev in enumerate(evidence_list):
        cls = classify_gap_evidence(
            ev, float(scores[i]), threshold=threshold,
            support_distance_threshold=support_distance_threshold)
        results.append({**{k: v for k, v in ev.items() if k != "feature_vector"},
                        "gap_probability_score": float(scores[i]), **cls})
    labels = np.asarray([bool(e["ground_truth_gap"]) for e in evidence_list])
    preds = np.asarray([bool(r["potential_knowledge_gap"]) for r in results])
    tp = int(np.sum(preds & labels)); fp = int(np.sum(preds & (~labels)))
    fn = int(np.sum((~preds) & labels)); tn = int(np.sum((~preds) & (~labels)))
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1); fnr = fn / max(fn + tp, 1)
    known_solvable_mask = np.asarray([bool(e["solvable_known"]) for e in evidence_list])
    fpr_known = (float(np.mean(preds[known_solvable_mask]))
                 if known_solvable_mask.any() else 0.0)
    unfamiliar_mask = np.asarray([e["category"] == "known_unfamiliar_inputs"
                                  for e in evidence_list])
    fpr_unfamiliar = (float(np.mean(preds[unfamiliar_mask]))
                      if unfamiliar_mask.any() else None)
    # Risk-vs-coverage using gap probability score on positive vs solvable known tasks.
    risk_cover_inputs = labels | known_solvable_mask
    rc_scores = scores[risk_cover_inputs]
    rc_labels = labels[risk_cover_inputs]
    rc_preds = preds[risk_cover_inputs]
    risk_curves = []
    order = np.argsort(-rc_scores)
    for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = max(1, int(round(cov * len(order))))
        idx = order[:k]
        coverage = k / max(len(order), 1)
        risk = float(1.0 - np.mean(rc_preds[idx] == rc_labels[idx]))
        risk_curves.append({"target_coverage": cov, "coverage": coverage, "risk": risk})
    # confusion matrix category x predicted status
    categories = sorted({e["category"] for e in evidence_list})
    confusion = {}
    for cat in categories:
        rows = [r for r in results if r["category"] == cat]
        confusion[cat] = {
            "count": len(rows),
            "status_counts": {lab: sum(1 for r in rows if r["label"] == lab)
                              for lab in GAP_LABELS},
            "predicted_gap_count": int(sum(1 for r in rows if r["potential_knowledge_gap"])),
            "verified_success_rate": float(np.mean([r["verified_success"] for r in rows]))
            if rows else 0.0,
        }
    latencies = [float(r.get("expansions", 0)) for r in results]
    model_execs = [float(r.get("detection_model_executions", 0)) for r in results]
    return {
        "threshold": float(threshold),
        "support_distance_threshold": float(support_distance_threshold),
        "precision": float(precision), "recall": float(recall),
        "false_positive_rate": float(fpr), "false_negative_rate": float(fnr),
        "false_positive_rate_on_solvable_known_tasks": float(fpr_known),
        "false_positive_rate_on_unfamiliar_known_inputs": fpr_unfamiliar,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "true_negatives": tn,
        "auroc_score": _auc(scores, labels.astype(int)),
        "auroc_status_prediction": _auc(preds.astype(float), labels.astype(int)),
        "pr_curve": _pr_points(scores, labels),
        "risk_vs_coverage": risk_curves,
        "confusion_by_category": confusion,
        "ambiguous_cases": sum(1 for r in results if r["label"] == "AMBIGUOUS"),
        "inconclusive_cases": sum(1 for r in results if r["label"] ==
                                  "INSUFFICIENT_EVIDENCE"),
        "search_exhausted_cases": sum(1 for r in results if r["label"] ==
                                      "SEARCH_EXHAUSTED"),
        "outside_competence_cases": sum(1 for r in results if r["label"] ==
                                        "OUTSIDE_COMPETENCE"),
        "unnecessary_creation_recommendations": int(sum(
            1 for r in results if r["potential_knowledge_gap"] and not r["ground_truth_gap"])),
        "total_creation_recommendations": int(sum(
            1 for r in results if r["potential_knowledge_gap"])),
        "detection_latency_expansions": {
            "mean": float(np.mean(latencies)), "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95))},
        "detection_latency_model_executions": {
            "mean": float(np.mean(model_execs)), "p95": float(np.percentile(model_execs, 95))},
        "results": results,
    }


__all__ = ["GAP_FEATURE_NAMES", "GAP_LABELS", "GapLogisticModel", "extract_gap_evidence",
           "fit_gap_detector", "classify_gap_evidence", "evaluate_gap_detector"]
