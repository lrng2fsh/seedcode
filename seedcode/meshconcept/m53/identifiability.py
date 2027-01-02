"""Identifiability, evidence-sufficiency and OOD checks before promotion."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _row_key(row: Mapping[str, Any], names: Sequence[str], kind: str) -> tuple:
    key = []
    for name in names:
        value = row.get(name, 0.0)
        if kind == "categorical":
            try:
                key.append(int(value))
            except (TypeError, ValueError):
                key.append(str(value))
        else:
            try:
                key.append(round(float(value), 6))
            except (TypeError, ValueError):
                key.append(0.0)
    return tuple(key)


def assess_identifiability(public: Mapping[str, Any], *,
                           candidate=None,
                           validation_accuracy: float | None = None,
                           validation_rows: Sequence[Mapping[str, Any]] | None = None
                           ) -> dict[str, Any]:
    names = list(public["input_names"])
    kind = str(public["kind"])
    tolerance = float(public.get("tolerance", 0.05))
    train = list(public.get("train_rows") or [])
    validation = list(validation_rows if validation_rows is not None else
                      (public.get("validation_rows") or public.get("dev_rows") or []))
    all_rows = train + validation
    reasons: list[str] = []
    # 1. Repeated-input consistency / conflicting observations.
    groups: dict[tuple, list[Any]] = {}
    for row in all_rows:
        groups.setdefault(_row_key(row, names, kind), []).append(row.get("y"))
    repeated = {k: v for k, v in groups.items() if len(v) >= 2}
    conflict_fraction = 0.0
    majority_strength = 1.0
    repeated_count = 0
    uncertain_key_count = 0
    if repeated:
        total_rows = sum(len(v) for v in repeated.values())
        majority_hits = 0
        for values in repeated.values():
            if kind == "categorical":
                vals = [int(v) for v in values]
                counts: dict[int, int] = {}
                for v in vals:
                    counts[v] = counts.get(v, 0) + 1
                hit = max(counts.values())
            else:
                vals = [float(v) for v in values]
                med = float(np.median(vals))
                hit = sum(1 for v in vals if abs(v - med) <= max(tolerance, 1e-9) * 2)
            majority_hits += hit
            repeated_count += 1
            if hit / max(1, len(values)) < 0.70:
                uncertain_key_count += 1
        majority_strength = majority_hits / max(1, total_rows)
        conflict_fraction = max(0.0, 1.0 - majority_strength)
    uncertain_key_fraction = (uncertain_key_count / repeated_count) if repeated_count else 0.0
    # 2. Feature rank deficiency and observation sufficiency.
    n_features = max(1, len(names))
    required_rows = max(10, 4 * (n_features + 1))
    rank_deficient = False
    if kind == "continuous" and len(train) >= 1:
        try:
            X = np.asarray([[float(r.get(n, 0.0)) for n in names] for r in train],
                           dtype=np.float64)
            design = np.column_stack([np.ones(len(X)), X])
            rank = int(np.linalg.matrix_rank(design))
            rank_deficient = rank < n_features + 1
        except Exception:
            rank_deficient = True
    insufficient = len(train) < required_rows or rank_deficient
    # 3. OOD detection from public test inputs versus train ranges.
    ood = False
    ood_details = {}
    test_inputs = list(public.get("test_inputs") or [])
    if test_inputs:
        for name in names:
            if kind == "categorical":
                seen = {int(r.get(name, 0)) for r in train}
                unseen = [int(r.get(name, 0)) for r in test_inputs
                          if int(r.get(name, 0)) not in seen]
                if unseen:
                    ood = True
                    ood_details[name] = {"unseen_values": sorted(set(unseen))[:5]}
            else:
                train_vals = [float(r.get(name, 0.0)) for r in train]
                test_vals = [float(r.get(name, 0.0)) for r in test_inputs]
                if not train_vals or not test_vals:
                    continue
                lo, hi = min(train_vals), max(train_vals)
                span = max(1e-6, hi - lo)
                low_margin = lo - 0.15 * span
                high_margin = hi + 0.15 * span
                if min(test_vals) < low_margin or max(test_vals) > high_margin:
                    ood = True
                    ood_details[name] = {"train_range": [lo, hi],
                                         "test_range": [min(test_vals), max(test_vals)]}
    # 4. Residual/noise estimate and validation evidence.
    val_acc = validation_accuracy
    if val_acc is None and candidate is not None and validation:
        try:
            from seedcode.meshconcept.m52.experiment_utils import accuracy_from
            preds = [candidate.predict(r) if hasattr(candidate, "predict")
                     else candidate(r) for r in validation]
            if isinstance(preds[0], Mapping):
                preds = [p.get("y") for p in preds]
            val_acc = accuracy_from(preds, [r["y"] for r in validation], kind, tolerance)
        except Exception:
            val_acc = None
    residual_noise = 0.0
    if kind == "continuous" and candidate is not None and train:
        try:
            preds = []
            for r in train:
                p = candidate.predict(r) if hasattr(candidate, "predict") else candidate(r)
                if isinstance(p, Mapping):
                    p = p.get("y")
                preds.append(float(p))
            resid = [float(r["y"]) - p for r, p in zip(train, preds)]
            residual_noise = float(np.sqrt(np.mean(np.square(resid)))) if resid else 0.0
        except Exception:
            residual_noise = 0.0
    # 5. Competing hypotheses disagreement (if candidate exposes alternatives).
    disagreement = 0.0
    alternatives = getattr(candidate, "alternatives", None) if candidate is not None else None
    if alternatives and test_inputs:
        try:
            base_pred = []
            for r in test_inputs:
                p = candidate.predict(r) if hasattr(candidate, "predict") else candidate(r)
                base_pred.append(p.get("y") if isinstance(p, Mapping) else p)
            diffs = []
            for alt in alternatives:
                alt_pred = []
                for r in test_inputs:
                    p = alt.predict(r) if hasattr(alt, "predict") else alt(r)
                    alt_pred.append(p.get("y") if isinstance(p, Mapping) else p)
                if kind == "categorical":
                    diffs.append(sum(int(a != b) for a, b in zip(base_pred, alt_pred)) /
                                 max(1, len(base_pred)))
                else:
                    diffs.append(float(np.mean([abs(float(a) - float(b)) > tolerance
                                                for a, b in zip(base_pred, alt_pred)])))
            disagreement = float(max(diffs)) if diffs else 0.0
        except Exception:
            disagreement = 0.0
    # 6. Determine status and recommendation.
    status = "identifiable"
    recommendation = "promote"
    if ood:
        status = "out_of_distribution_input"
        recommendation = "abstain"
        reasons.append("test inputs outside observed training distribution")
    elif insufficient:
        status = "insufficient_observations"
        recommendation = "collect_more_evidence"
        reasons.append("insufficient observations or rank-deficient feature matrix")
    elif (conflict_fraction >= 0.30 or majority_strength < 0.65 or
          (conflict_fraction >= 0.20 and majority_strength < 0.78) or
          (uncertain_key_fraction >= 0.25 and conflict_fraction >= 0.10)):
        status = "unidentifiable_relationship"
        recommendation = "abstain"
        reasons.append("repeated inputs conflict with no consistently predictive mapping")
    elif conflict_fraction >= 0.10:
        status = "conflicting_observations"
        if conflict_fraction >= 0.25 and majority_strength < 0.75:
            recommendation = "abstain"
            reasons.append("conflicting observations overwhelm majority relationship")
        else:
            recommendation = "promote" if (val_acc is not None and val_acc >= 0.75) else \
                "collect_more_evidence"
            reasons.append("conflicting observations present but majority mapping is learnable")
    elif kind == "continuous" and residual_noise > max(0.05, tolerance * 0.25):
        status = "measurement_noise"
        recommendation = "promote" if (val_acc is not None and val_acc >= 0.75) else \
            "collect_more_evidence"
        reasons.append("measurement noise detected within public tolerance")
    elif disagreement >= 0.20:
        status = "unidentifiable_relationship"
        recommendation = "abstain"
        reasons.append("competing hypotheses disagree on unseen inputs")
    uncertainty = float(max(conflict_fraction, disagreement,
                            max(0.0, 1.0 - float(val_acc)) if val_acc is not None else 0.5,
                            min(1.0, residual_noise / max(1e-6, tolerance))))
    evidence = {
        "conflict_fraction": float(conflict_fraction),
        "majority_strength": float(majority_strength),
        "uncertain_key_fraction": float(uncertain_key_fraction),
        "repeated_input_groups": int(repeated_count),
        "n_train": len(train), "n_validation": len(validation),
        "required_rows": int(required_rows), "rank_deficient": bool(rank_deficient),
        "ood": bool(ood), "ood_details": ood_details,
        "residual_noise": float(residual_noise),
        "validation_accuracy": float(val_acc) if val_acc is not None else None,
        "competing_disagreement": float(disagreement),
        "status": status, "reasons": reasons,
    }
    abstain = recommendation == "abstain" or status in (
        "unidentifiable_relationship", "out_of_distribution_input")
    certified = bool(recommendation == "promote" and not abstain and status in (
        "identifiable", "measurement_noise", "conflicting_observations"))
    return {
        "identifiable": certified,
        "status": status,
        "recommendation": recommendation,
        "reasons": reasons,
        "uncertainty": float(min(1.0, max(0.0, uncertainty))),
        "evidence": evidence,
    }
