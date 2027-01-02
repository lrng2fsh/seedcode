"""Budget-aware progressive acquisition controller for MeshConcept M5.3.

The controller receives only a safe public task view (no hidden truth, expected
representation or evaluator metadata).  It records every decision, estimated and actual
cost, validation performance, uncertainty, escalation/stop reasons and remaining budget.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .benchmark_families import public_view
from .concept_reuse import AdapterConcept, ComposedConcept, ConceptRegistry
from .gap_diagnosis import diagnose_gap
from .identifiability import assess_identifiability
from .progressive_training import train_staged_neural
from .resource_estimator import (
    AcquisitionBudget, estimate_stage_cost, expected_information_gain,
    should_escalate,
)
from .threshold_discovery import ThresholdModel, fit_threshold_model
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.hypothesis_generator import (
    adapt_categorical_prior, adapt_numeric_prior,
)
from seedcode.meshconcept.m52.baseline_registry import (
    _HybridModel, _SymbolicModel, _dev_accuracy, _fit_symbolic, _train_neural,
    _peak_rss_bytes,
)
from seedcode.meshconcept.m52.experiment_utils import accuracy_from


def validation_target(public: Mapping[str, Any]) -> float:
    return 0.85 if public.get("kind") == "categorical" else 0.80


def validation_rows(public: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = public.get("validation_rows") or public.get("dev_rows") or []
    return list(rows)


def _predict_values(model, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    out = []
    for row in rows:
        p = model.predict(row) if hasattr(model, "predict") else model(row)
        if isinstance(p, Mapping):
            p = p.get("y")
        out.append(p)
    return out


def _categorical_domain(public: Mapping[str, Any]) -> list[str] | None:
    if str(public.get("kind")) != "categorical":
        return None
    schema = public.get("input_schema") or {}
    names = list(public.get("input_names") or [])
    doms = []
    total = 1
    for name in names:
        spec = schema.get(name, {})
        if spec.get("kind") != "categorical":
            return None
        vals = [int(v) for v in spec.get("values", [0, 1, 2, 3])]
        doms.append(vals)
        total *= len(vals)
    if not doms or total > 64:
        return None
    import itertools
    return doms


def model_validation_accuracy(public: Mapping[str, Any], model) -> float:
    rows = validation_rows(public)
    if not rows:
        return 0.0
    names = list(public.get("input_names") or [])
    doms = _categorical_domain(public)
    if doms is not None:
        import itertools
        table = {}
        try:
            for combo in itertools.product(*doms):
                row = {name: val for name, val in zip(names, combo)}
                p = model.predict(row) if hasattr(model, "predict") else model(row)
                if isinstance(p, Mapping):
                    p = p.get("y")
                table[combo] = int(p)
            preds = [table.get(tuple(int(r.get(n, 0)) for n in names), 0) for r in rows]
        except Exception:
            preds = _predict_values(model, rows)
    else:
        preds = _predict_values(model, rows)
    truth = [r["y"] for r in rows]
    return float(accuracy_from(preds, truth, str(public["kind"]),
                               float(public.get("tolerance", 0.05))))


def _process_peak_rss() -> int:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except Exception:
        return 0


def _resource_snapshot(budget: AcquisitionBudget) -> dict[str, Any]:
    return {"remaining_seconds": float(budget.remaining_seconds),
            "remaining_updates": int(budget.remaining_updates),
            "remaining_candidates": int(budget.remaining_candidates),
            "remaining_cost_fraction": float(budget.remaining_cost_fraction()),
            "observations_used": int(budget.observations_used),
            "search_candidates_used": int(budget.search_candidates_used),
            "neural_updates_used": int(budget.neural_updates_used)}


@dataclass
class AcquisitionResult:
    model: Any
    model_family: str | None
    expression: str
    decision: str
    accepted: bool
    abstained: bool
    validation_accuracy: float
    uncertainty: float
    identifiability: dict[str, Any]
    gap_diagnosis: dict[str, Any]
    traces: list[dict[str, Any]]
    acquisition_seconds: float
    inference_seconds: float
    wall_seconds: float
    counters: dict[str, Any]
    best_symbolic_accuracy: float
    best_candidate_accuracy: float
    registry_id: str | None
    duplicate_prevented: int
    stages_executed: list[str]
    models_trained: int
    candidate_models: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    predictions: list[Any] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "decision": self.decision, "accepted": self.accepted,
            "abstained": self.abstained, "model_family": self.model_family,
            "expression": self.expression,
            "validation_accuracy": self.validation_accuracy,
            "uncertainty": self.uncertainty, "stages_executed": self.stages_executed,
            "acquisition_seconds": self.acquisition_seconds,
            "inference_seconds": self.inference_seconds,
            "wall_seconds": self.wall_seconds, "counters": self.counters,
            "best_symbolic_accuracy": self.best_symbolic_accuracy,
            "best_candidate_accuracy": self.best_candidate_accuracy,
            "gap_diagnosis": self.gap_diagnosis, "identifiability": self.identifiability,
            "registry_id": self.registry_id, "duplicate_prevented": self.duplicate_prevented,
            "models_trained": self.models_trained,
            "n_trace_steps": len(self.traces),
        }


class ProgressiveAcquisitionController:
    def __init__(self, *, policy: str = "adaptive", ablation: str | None = None,
                 device: str = "cpu", seed: int = 42,
                 budget_steps: int = 220, hidden_dim: int = 32,
                 learned_params: Mapping[str, Any] | None = None,
                 quarantine_signal: Mapping[str, Any] | None = None):
        self.policy = str(policy)
        self.ablation = ablation
        self.device = str(device)
        self.seed = int(seed)
        self.budget_steps = int(budget_steps)
        self.hidden_dim = int(hidden_dim)
        self.learned_params = dict(learned_params or {})
        self.quarantine_signal = dict(quarantine_signal) if quarantine_signal else None
        self.ablation_flags = self._ablation_flags(ablation)

    @staticmethod
    def _ablation_flags(name: str | None) -> dict[str, bool]:
        flags = {"no_memory": False, "no_retrieval": False, "no_adaptation": False,
                 "no_composition": False, "no_symbolic": False, "no_neural": False,
                 "no_abstention": False, "no_progressive": False}
        if name:
            key = str(name)
            if key in flags:
                flags[key] = True
            else:
                raise ValueError(f"unknown ablation: {name}")
        return flags

    def acquire(self, task_or_public: Mapping[str, Any], *, registry: ConceptRegistry | None = None,
                public_override: Mapping[str, Any] | None = None
                ) -> AcquisitionResult:
        public = dict(public_override) if public_override is not None else public_view(task_or_public)
        started_wall = time.perf_counter()
        before_rss = _process_peak_rss()
        if str(self.device).startswith("cuda"):
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        budget = AcquisitionBudget(
            max_observations=max(64, len(public.get("train_rows") or []) + len(validation_rows(public))),
            max_search_candidates=3000,
            max_neural_updates=max(120, self.budget_steps * 2),
            max_wall_seconds=60.0)
        target = validation_target(public)
        kind = str(public["kind"])
        val_rows = validation_rows(public)
        traces: list[dict[str, Any]] = []
        stages_executed: list[str] = []
        candidate_models: list[dict[str, Any]] = []
        candidate_pool: list[dict[str, Any]] = []
        counters = {
            "training_examples": 0, "optimizer_updates": 0,
            "candidate_models_trained": 0, "search_candidates_evaluated": 0,
            "hypotheses_evaluated": 0, "failed_candidate_count": 0,
            "rejected_hypothesis_count": 0, "failed_candidate_seconds": 0.0,
            "rejected_hypothesis_seconds": 0.0, "external_queries": 0,
        }
        timing = {"training": 0.0, "validation": 0.0, "routing": 0.0,
                  "registration": 0.0, "loading": 0.0, "inference": 0.0}
        best_symbolic_acc = 0.0
        best_candidate_acc = 0.0
        models_trained = 0
        memory_enabled = registry is not None and registry.enabled and not self.ablation_flags["no_memory"]
        retrieval_enabled = memory_enabled and not self.ablation_flags["no_retrieval"]
        adapt_enabled = retrieval_enabled and not self.ablation_flags["no_adaptation"]
        compose_enabled = retrieval_enabled and not self.ablation_flags["no_composition"]
        symbolic_enabled = not self.ablation_flags["no_symbolic"]
        neural_enabled = not self.ablation_flags["no_neural"]
        abstention_enabled = not self.ablation_flags["no_abstention"]
        progressive = not self.ablation_flags["no_progressive"]

        def trace(*, decision: str, stage: str, representation: str,
                  estimated: Mapping[str, Any] | None = None,
                  actual_seconds: float = 0.0, actual_updates: int = 0,
                  actual_examples: int = 0, gain: float = 0.0,
                  validation_performance: float | None = None,
                  uncertainty: float = 0.0, escalation_reason: str = "",
                  stopping_reason: str = "", diagnosis: Mapping[str, Any] | None = None,
                  existing: Sequence[str] = (), extra: Mapping[str, Any] | None = None) -> None:
            estimated = dict(estimated or {})
            traces.append({
                "step": len(traces) + 1, "decision": decision, "stage": stage,
                "available_observations": {
                    "n_train": len(public.get("train_rows") or []),
                    "n_validation": len(val_rows),
                    "input_names": list(public["input_names"]),
                    "kind": kind, "n_test_inputs": len(public.get("test_inputs") or []),
                },
                "diagnosed_gap": (diagnosis or {}).get("diagnosis", "not_yet_diagnosed"),
                "existing_candidate_concepts": list(existing),
                "candidate_representation": representation,
                "estimated_acquisition_cost": {
                    "seconds": float(estimated.get("estimated_seconds", 0.0)),
                    "optimizer_updates": int(estimated.get("estimated_updates", 0)),
                    "search_candidates": int(estimated.get("estimated_candidates", 0)),
                },
                "actual_acquisition_cost": {
                    "seconds": float(actual_seconds), "optimizer_updates": int(actual_updates),
                    "training_examples": int(actual_examples),
                },
                "expected_information_gain": float(gain),
                "validation_performance": (float(validation_performance)
                                           if validation_performance is not None else None),
                "uncertainty": float(uncertainty),
                "reason_for_escalation": escalation_reason,
                "reason_for_stopping": stopping_reason,
                "remaining_budget": _resource_snapshot(budget),
                **dict(extra or {}),
            })

        def finish(*, decision: str, model: Any, model_family: str | None,
                   expression: str, accepted: bool, validation_accuracy: float,
                   uncertainty: float, ident: Mapping[str, Any],
                   diagnosis: Mapping[str, Any], reason: str,
                   registry_id: str | None = None, duplicate_prevented: int = 0
                   ) -> AcquisitionResult:
            trace(decision=decision, stage="finalize",
                  representation=model_family or "none",
                  validation_performance=validation_accuracy,
                  uncertainty=uncertainty, diagnosis=diagnosis,
                  stopping_reason=reason, existing=[
                      c.concept_id for c in (registry.all() if registry else [])])
            inference_started = time.perf_counter()
            test_inputs = list(public.get("test_inputs") or [])
            preds = _predict_values(model, test_inputs) if model is not None else \
                [0 if kind == "categorical" else 0.0 for _ in test_inputs]
            if str(self.device).startswith("cuda"):
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception:
                    pass
            timing["inference"] = time.perf_counter() - inference_started
            wall = time.perf_counter() - started_wall
            peak_cpu = max(before_rss, _process_peak_rss())
            peak_gpu = 0
            if str(self.device).startswith("cuda"):
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        peak_gpu = int(torch.cuda.max_memory_allocated())
                except Exception:
                    peak_gpu = 0
            return AcquisitionResult(
                model=model, model_family=model_family, expression=expression,
                decision=decision, accepted=accepted, abstained=not accepted,
                validation_accuracy=float(validation_accuracy),
                uncertainty=float(uncertainty), identifiability=dict(ident),
                gap_diagnosis=dict(diagnosis), traces=traces,
                acquisition_seconds=float(wall), inference_seconds=float(timing["inference"]),
                wall_seconds=float(wall), counters={
                    **counters, "timing": timing, "peak_cpu_bytes": int(peak_cpu),
                    "peak_gpu_bytes": int(peak_gpu),
                    "stages_executed": list(stages_executed),
                    "predictions": preds,
                }, best_symbolic_accuracy=float(best_symbolic_acc),
                best_candidate_accuracy=float(best_candidate_acc),
                registry_id=registry_id, duplicate_prevented=int(duplicate_prevented),
                stages_executed=stages_executed, models_trained=models_trained,
                candidate_models=candidate_models, predictions=list(preds))

        if self.quarantine_signal:
            trace(decision="QUARANTINE", stage="external_contradiction",
                  representation="existing_concept",
                  uncertainty=1.0,
                  diagnosis={"diagnosis": "conflicting_external_observation"},
                  existing=[c.concept_id for c in (registry.all() if registry else [])],
                  stopping_reason="pre-designated external contradiction signal",
                  extra={"quarantine_signal": self.quarantine_signal})
            return finish(decision="QUARANTINE", model=None, model_family=None,
                          expression="", accepted=False, validation_accuracy=0.0,
                          uncertainty=1.0,
                          ident=assess_identifiability(public),
                          diagnosis={"diagnosis": "conflicting_external_observation"},
                          reason="external contradiction quarantine signal")

        def certify(model, acc: float, *, stage: str) -> dict[str, Any]:
            timing["validation"] += 0.0
            return assess_identifiability(
                public, candidate=model, validation_accuracy=acc,
                validation_rows=val_rows)

        # ---------- Policy A: original M5.2 eager acquisition ----------
        if self.policy == "original_eager" or self.ablation_flags["no_progressive"]:
            diagnosis = diagnose_gap(public, None, identifiability=assess_identifiability(public))
            if self.policy == "original_eager":
                # Eager M5.2 behavior: symbolic discovery + full neural + residual always.
                stages_executed.append("original_symbolic")
                t0 = time.perf_counter()
                sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
                sym_sec = time.perf_counter() - t0
                counters["search_candidates_evaluated"] += int(sym_info.get("candidates", 0))
                counters["hypotheses_evaluated"] += int(sym_info.get("candidates", 0))
                budget.consume(candidates=int(sym_info.get("candidates", 0)))
                sym_acc = model_validation_accuracy(public, sym_model)
                best_symbolic_acc = max(best_symbolic_acc, sym_acc)
                best_candidate_acc = max(best_candidate_acc, sym_acc)
                timing["training"] += sym_sec
                trace(decision="DISCOVER_SYMBOLIC", stage="original_symbolic",
                      representation="symbolic_m4",
                      estimated=estimate_stage_cost("LOW_SYMBOLIC", public),
                      actual_seconds=sym_sec, validation_performance=sym_acc,
                      gain=expected_information_gain("LOW_SYMBOLIC", public,
                                                     current_validation=sym_acc, target=target),
                      diagnosis=diagnosis, stopping_reason="eager policy always evaluates all stages")
                candidate_models.append({"stage": "original_symbolic", "accuracy": sym_acc,
                                         "seconds": sym_sec,
                                         "representation": "symbolic_m4"})
                stages_executed.append("original_neural")
                models_trained += 1
                counters["candidate_models_trained"] += 1
                neural, info, neural_sec = _train_neural(
                    public, seed=self.seed, device=self.device,
                    steps=max(40, self.budget_steps), hidden_dim=max(8, self.hidden_dim),
                    selection_rows=val_rows)
                neu_acc = model_validation_accuracy(public, neural)
                best_candidate_acc = max(best_candidate_acc, neu_acc)
                timing["training"] += neural_sec
                counters["training_examples"] += int(info.get("examples_seen",
                                                              len(public["train_rows"])))
                counters["optimizer_updates"] += int(info.get("training_steps", 0))
                budget.consume(updates=int(info.get("training_steps", 0)))
                trace(decision="TRAIN_NEURAL", stage="original_neural",
                      representation="full_neural",
                      estimated=estimate_stage_cost("LARGE_NEURAL", public, device=self.device,
                                                    hidden_dim=self.hidden_dim,
                                                    steps=self.budget_steps),
                      actual_seconds=neural_sec,
                      actual_updates=int(info.get("training_steps", 0)),
                      actual_examples=int(info.get("examples_seen", 0)),
                      validation_performance=neu_acc,
                      gain=expected_information_gain("LARGE_NEURAL", public,
                                                     current_validation=sym_acc, target=target),
                      diagnosis=diagnosis, stopping_reason="eager neural stage executed regardless")
                candidate_models.append({"stage": "original_neural", "accuracy": neu_acc,
                                         "seconds": neural_sec,
                                         "representation": "full_neural"})
                hybrid_model = None
                hyb_acc = sym_acc
                if kind == "continuous":
                    stages_executed.append("original_residual")
                    models_trained += 1
                    counters["candidate_models_trained"] += 1
                    residual, rinfo, rsec = _train_neural(
                        public, seed=self.seed + 101, device=self.device,
                        steps=max(40, self.budget_steps), hidden_dim=max(8, self.hidden_dim),
                        target_override=sym_model.predict, selection_rows=val_rows)
                    hybrid_model = _HybridModel(sym_model, residual, kind, residual=True,
                                                use_symbolic=True)
                    hyb_acc = model_validation_accuracy(public, hybrid_model)
                    best_candidate_acc = max(best_candidate_acc, hyb_acc)
                    timing["training"] += rsec
                    counters["training_examples"] += int(rinfo.get("examples_seen", 0))
                    counters["optimizer_updates"] += int(rinfo.get("training_steps", 0))
                    budget.consume(updates=int(rinfo.get("training_steps", 0)))
                    trace(decision="TRAIN_HYBRID", stage="original_residual",
                          representation="hybrid_residual",
                          estimated=estimate_stage_cost("HYBRID_RESIDUAL", public,
                                                        device=self.device,
                                                        hidden_dim=self.hidden_dim,
                                                        steps=self.budget_steps),
                          actual_seconds=rsec,
                          actual_updates=int(rinfo.get("training_steps", 0)),
                          actual_examples=int(rinfo.get("examples_seen", 0)),
                          validation_performance=hyb_acc, diagnosis=diagnosis,
                          stopping_reason="eager residual stage executed regardless")
                    candidate_models.append({"stage": "original_residual",
                                             "accuracy": hyb_acc, "seconds": rsec,
                                             "representation": "hybrid_residual"})
                options = [("symbolic", sym_acc, sym_model, "symbolic_m4"),
                           ("neural", neu_acc, neural, "full_neural")]
                if hybrid_model is not None:
                    options.append(("hybrid", hyb_acc, hybrid_model, "hybrid_residual"))
                best_name, best_acc, best_model, best_family = max(
                    options, key=lambda item: item[1])
                if sym_acc >= best_acc - 0.02:
                    best_name, best_acc, best_model, best_family = options[0]
                # Original M5.2 threshold used validation accuracy without new conflict checks.
                accepted = bool(best_acc >= target)
                ident = {"identifiable": accepted, "status": "legacy_validation_only",
                         "recommendation": "promote" if accepted else "abstain",
                         "reasons": ["M5.2 eager validation threshold only"],
                         "uncertainty": float(max(0.0, 1.0 - best_acc)),
                         "evidence": {"validation_accuracy": best_acc}}
                cid = None
                dup = 0
                if accepted and memory_enabled:
                    cid, created, dup = registry.add(
                        best_model, public, expression=str(best_family),
                        model_family=best_family,
                        metadata={"policy": "original_eager"})
                decision = "DISCOVER_SYMBOLIC" if best_name == "symbolic" else (
                    "TRAIN_HYBRID" if best_name == "hybrid" else "TRAIN_NEURAL")
                return finish(decision=decision if accepted else "ABSTAIN",
                              model=best_model if accepted else best_model,
                              model_family=best_family if accepted else None,
                              expression=str(best_family) if accepted else "",
                              accepted=accepted, validation_accuracy=best_acc,
                              uncertainty=float(max(0.0, 1.0 - best_acc)),
                              ident=ident, diagnosis=diagnosis,
                              reason=("validation threshold met" if accepted else
                                      "original eager validation threshold not met"),
                              registry_id=cid, duplicate_prevented=dup)

        # ---------- Adaptive / ablation policies ----------
        pre_ident = assess_identifiability(public)
        # Registry retrieval and routing (only if memory enabled and not no_retrieval).
        route_result = None
        if retrieval_enabled and registry is not None:
            t0 = time.perf_counter()
            route_result = registry.route(public)
            timing["routing"] += time.perf_counter() - t0
        diagnosis = diagnose_gap(
            public, registry if retrieval_enabled else None,
            identifiability=pre_ident, route_result=route_result, threshold=target,
            probe_composition=False)
        existing_ids = [c.concept_id for c in (registry.all() if registry else [])]

        # Identifiability early stops (with optional collect-more-evidence decision).
        if abstention_enabled:
            if pre_ident["status"] in ("unidentifiable_relationship",
                                       "out_of_distribution_input"):
                trace(decision="ABSTAIN", stage="identifiability",
                      representation="none", uncertainty=pre_ident["uncertainty"],
                      diagnosis=diagnosis, existing=existing_ids,
                      stopping_reason="identifiability checks failed before training")
                return finish(decision="ABSTAIN", model=None, model_family=None,
                              expression="", accepted=False, validation_accuracy=0.0,
                              uncertainty=pre_ident["uncertainty"], ident=pre_ident,
                              diagnosis=diagnosis,
                              reason=f"{pre_ident['status']}: {', '.join(pre_ident['reasons'])}")
            if pre_ident["status"] == "insufficient_observations":
                trace(decision="COLLECT_MORE_EVIDENCE", stage="identifiability",
                      representation="none", uncertainty=pre_ident["uncertainty"],
                      diagnosis=diagnosis, existing=existing_ids,
                      stopping_reason="requiring additional observations before promotion")
                trace(decision="ABSTAIN", stage="identifiability",
                      representation="none", uncertainty=pre_ident["uncertainty"],
                      diagnosis=diagnosis, existing=existing_ids,
                      stopping_reason="no additional observation channel/budget in static task")
                return finish(decision="ABSTAIN", model=None, model_family=None,
                              expression="", accepted=False, validation_accuracy=0.0,
                              uncertainty=pre_ident["uncertainty"], ident=pre_ident,
                              diagnosis=diagnosis,
                              reason="insufficient observations; cannot certify relationship")

        def consider_candidate(stage_name: str, model: Any, model_family: str,
                               acc: float, sec: float, *, decision: str,
                               updates: int = 0, examples: int = 0,
                               representation: str = "", gain: float = 0.0,
                               stop_if_ok: bool = True,
                               extra_trace: Mapping[str, Any] | None = None
                               ) -> tuple[bool, Any, dict[str, Any]]:
            nonlocal best_candidate_acc, best_symbolic_acc
            best_candidate_acc = max(best_candidate_acc, acc)
            if model_family in ("symbolic_m4", "threshold_symbolic"):
                best_symbolic_acc = max(best_symbolic_acc, acc)
            cert = certify(model, acc, stage=stage_name) if abstention_enabled else {
                "identifiable": True, "status": "abstention_disabled",
                "recommendation": "promote", "uncertainty": max(0.0, 1.0 - acc),
                "reasons": ["abstention disabled by ablation"], "evidence": {}}
            trace(decision=decision, stage=stage_name,
                  representation=representation or model_family,
                  estimated=estimate_stage_cost(
                      {"symbolic": "LOW_SYMBOLIC", "threshold": "THRESHOLD",
                       "neural": "SMALL_NEURAL", "neural_large": "LARGE_NEURAL",
                       "hybrid": "HYBRID_RESIDUAL"}.get(stage_name, "REUSE"), public,
                      device=self.device, hidden_dim=self.hidden_dim,
                      steps=self.budget_steps),
                  actual_seconds=sec, actual_updates=updates, actual_examples=examples,
                  gain=gain, validation_performance=acc,
                  uncertainty=cert["uncertainty"], diagnosis=diagnosis,
                  existing=existing_ids, stopping_reason=(
                      "candidate met validation target with certified identifiability"
                      if (acc >= target and cert["identifiable"]) else ""),
                  extra=extra_trace)
            candidate_pool.append({
                "model": model, "family": model_family, "accuracy": float(acc),
                "representation": representation or model_family, "cert": cert,
                "decision": decision})
            return bool(acc >= target and cert["identifiable"] and stop_if_ok), cert, extra_trace or {}

        def promote_model(model, family, expression, acc, cert, decision, diagnosis,
                          *, extra_meta: Mapping[str, Any] | None = None):
            cid = None
            dup = 0
            if memory_enabled and registry is not None:
                cid, created, dup = registry.add(
                    model, public, expression=expression, model_family=family,
                    metadata={"policy": self.policy, "ablation": self.ablation,
                              **(dict(extra_meta or {}))})
            return finish(decision=decision, model=model, model_family=family,
                          expression=expression, accepted=True,
                          validation_accuracy=acc, uncertainty=cert["uncertainty"],
                          ident=cert, diagnosis=diagnosis,
                          reason="validation target met and identifiability certified",
                          registry_id=cid, duplicate_prevented=dup)

        # ---------- Policy B: fixed symbolic-first cascade ----------
        if self.policy == "fixed_symbolic_first":
            stages_executed.append("fixed_symbolic")
            t0 = time.perf_counter()
            sym_model, sym_info = _fit_symbolic(public, max_candidates=1200)
            th_model, th_info = fit_threshold_model(public)
            fixed_sec = time.perf_counter() - t0
            counters["search_candidates_evaluated"] += int(sym_info.get("candidates", 0)) + \
                int(th_info.get("candidate_splits_evaluated", 0))
            counters["hypotheses_evaluated"] = counters["search_candidates_evaluated"]
            budget.consume(candidates=counters["search_candidates_evaluated"])
            sym_acc = model_validation_accuracy(public, sym_model)
            th_acc = model_validation_accuracy(public, th_model)
            timing["training"] += fixed_sec
            if th_acc >= sym_acc:
                best_sym, best_sym_acc = th_model, th_acc
                best_sym_expr = str(th_info.get("expression", "threshold_piecewise"))
                best_sym_family = "threshold_symbolic"
            else:
                best_sym, best_sym_acc = sym_model, sym_acc
                best_sym_expr = str(sym_info.get("expression", "symbolic_m4"))
                best_sym_family = "symbolic_m4"
            best_symbolic_acc = max(best_symbolic_acc, best_sym_acc)
            ok, cert, _ = consider_candidate(
                "fixed_symbolic", best_sym, best_sym_family, best_sym_acc, fixed_sec,
                decision="DISCOVER_SYMBOLIC", representation=best_sym_family,
                gain=expected_information_gain("LOW_SYMBOLIC", public,
                                               current_validation=best_sym_acc, target=target),
                stop_if_ok=True)
            if ok:
                return promote_model(best_sym, best_sym_family, best_sym_expr,
                                     best_sym_acc, cert, "DISCOVER_SYMBOLIC", diagnosis)
            candidate_models.append({"stage": "fixed_symbolic",
                                     "accuracy": best_sym_acc, "seconds": fixed_sec,
                                     "representation": best_sym_family})
            if neural_enabled:
                stages_executed.append("fixed_neural")
                models_trained += 1
                counters["candidate_models_trained"] += 1
                neural, ninfo, nsec = _train_neural(
                    public, seed=self.seed, device=self.device,
                    steps=max(40, self.budget_steps), hidden_dim=max(8, self.hidden_dim),
                    selection_rows=val_rows)
                neu_acc = model_validation_accuracy(public, neural)
                timing["training"] += nsec
                counters["training_examples"] += int(ninfo.get("examples_seen", 0))
                counters["optimizer_updates"] += int(ninfo.get("training_steps", 0))
                budget.consume(updates=int(ninfo.get("training_steps", 0)))
                ok, cert, _ = consider_candidate(
                    "fixed_neural", neural, "full_neural", neu_acc, nsec,
                    decision="TRAIN_NEURAL",
                    updates=int(ninfo.get("training_steps", 0)),
                    examples=int(ninfo.get("examples_seen", 0)),
                    representation="full_neural", gain=1.0, stop_if_ok=True)
                if ok:
                    return promote_model(neural, "full_neural", "fixed_cascade_neural",
                                         neu_acc, cert, "TRAIN_NEURAL", diagnosis)
                candidate_models.append({"stage": "fixed_neural", "accuracy": neu_acc,
                                         "seconds": nsec, "representation": "full_neural"})
            if abstention_enabled:
                return finish(decision="ABSTAIN", model=None, model_family=None,
                              expression="", accepted=False,
                              validation_accuracy=max(best_sym_acc, best_candidate_acc),
                              uncertainty=float(max(0.0, 1.0 - best_candidate_acc)),
                              ident=assess_identifiability(public), diagnosis=diagnosis,
                              reason="fixed cascade candidates did not meet certified target")
            # no_abstention within fixed policy picks best validation model.
            candidates = [(best_sym_acc, best_sym, best_sym_family, best_sym_expr)]
            if candidate_models and candidate_models[-1]["stage"] == "fixed_neural" and \
                    'neural' in locals():
                candidates.append((neu_acc, neural, "full_neural", "fixed_cascade_neural"))
            acc, model, family, expr = max(candidates, key=lambda x: x[0])
            cert = {"identifiable": True, "status": "abstention_disabled",
                    "recommendation": "promote", "uncertainty": 0.0, "reasons": [],
                    "evidence": {"validation_accuracy": acc}}
            return promote_model(model, family, expr, acc, cert,
                                 "TRAIN_NEURAL" if family == "full_neural" else
                                 "DISCOVER_SYMBOLIC", diagnosis)

        # 1. Retrieval: exact reuse.
        if retrieval_enabled and registry is not None and route_result:
            selected_id = route_result.get("selected_concept_id")
            if selected_id is not None:
                selected = registry.get(selected_id)
                selected_acc = float(route_result.get("selected_accuracy", 0.0))
                if selected is not None and selected_acc >= target:
                    cert = certify(selected.model, selected_acc, stage="reuse")
                    if cert["identifiable"] and abstention_enabled:
                        trace(decision="REUSE", stage="retrieval", representation=selected.model_family,
                              estimated=estimate_stage_cost("REUSE", public),
                              actual_seconds=route_result.get("routing_seconds", 0.0),
                              validation_performance=selected_acc,
                              uncertainty=cert["uncertainty"], diagnosis=diagnosis,
                              existing=existing_ids,
                              stopping_reason="existing concept satisfied validation target")
                        return finish(decision="REUSE", model=selected.model,
                                      model_family=selected.model_family,
                                      expression=selected.expression, accepted=True,
                                      validation_accuracy=selected_acc,
                                      uncertainty=cert["uncertainty"], ident=cert,
                                      diagnosis=diagnosis,
                                      reason="retrieved existing concept met validation target",
                                      registry_id=selected_id, duplicate_prevented=0)
        # 2. Adapt an existing symbolic/threshold concept using a small prior-guided
        # candidate set, only when a cheap applicability check indicates relatedness.
        if adapt_enabled and registry is not None:
            compatible = registry.schema_compatible(public)
            candidate_sources = [
                c for c in compatible
                if (("context" not in public) or c.context == public.get("context"))
                and (getattr(c.model, "hypothesis", None) is not None or
                     isinstance(c.model, ThresholdModel))]
            sources = []
            train_rows_pub = list(public.get("train_rows") or [])
            for source in candidate_sources:
                applicable = isinstance(source.model, ThresholdModel)
                try:
                    if not applicable:
                        src_preds = source.predict_rows(train_rows_pub)
                        ys = [r["y"] for r in train_rows_pub]
                        if kind == "categorical" and src_preds and ys:
                            offsets = [int(round(float(y) - float(p))) % 4
                                       for p, y in zip(src_preds, ys)]
                            counts: dict[int, int] = {}
                            for off in offsets:
                                counts[off] = counts.get(off, 0) + 1
                            applicable = (max(counts.values()) / len(offsets)) >= 0.80
                        elif src_preds and ys:
                            x_arr = np.asarray([float(p) for p in src_preds], dtype=np.float64)
                            y_arr = np.asarray([float(y) for y in ys], dtype=np.float64)
                            if np.std(y_arr) > 1e-6 and np.std(x_arr) > 1e-6:
                                corr = float(np.corrcoef(x_arr, y_arr)[0, 1])
                                if np.isfinite(corr) and abs(corr) >= 0.80:
                                    design = np.column_stack([np.ones(len(x_arr)), x_arr])
                                    coef = np.linalg.lstsq(design, y_arr, rcond=None)[0]
                                    pred = design @ coef
                                    ss_res = float(np.sum((y_arr - pred) ** 2))
                                    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
                                    applicable = (1.0 - ss_res / max(1e-12, ss_tot)) >= 0.78
                except Exception:
                    applicable = False
                if applicable:
                    sources.append(source)
            if sources:
                stages_executed.append("adapt")
                t0 = time.perf_counter()
                best_adapted = None
                best_adapt_acc = 0.0
                best_expr = "adapted_symbolic"
                best_source_id = None
                total_candidates = 0
                try:
                    for source in sources[:3]:
                        adapted = None
                        adapt_acc = 0.0
                        expr_local = "adapted_symbolic"
                        if isinstance(source.model, ThresholdModel):
                            def collect_vars(node):
                                if node.get("leaf", True):
                                    return set()
                                return {node["var"]} | collect_vars(node["left"]) | \
                                    collect_vars(node["right"])
                            split_vars = collect_vars(source.model.tree)
                            depth = max(1, int(source.model.info.get("depth_used", 1)))
                            th_model, th_info = fit_threshold_model(
                                public, max_depth=depth, max_candidates=300,
                                variables=sorted(split_vars))
                            total_candidates += int(th_info.get("candidate_splits_evaluated", 0))
                            adapted = th_model
                            adapt_acc = model_validation_accuracy(public, th_model)
                            expr_local = str(th_info.get("expression", "adapted_threshold"))
                        else:
                            prior = source.model.hypothesis.to_dict()
                            if kind == "categorical":
                                names_y = list(public["input_names"]) + ["y"]
                                rows_arr = np.asarray([[int(r.get(n, 0)) for n in names_y]
                                                       for r in public["train_rows"]],
                                                      dtype=np.int64)
                                y_arr = rows_arr[:, -1]
                                cands = adapt_categorical_prior(
                                    Hypothesis.from_dict(prior), names_y, rows_arr, y_arr,
                                    max_candidates=20)
                            else:
                                X = np.asarray([[float(r.get(n, 0.0))
                                                for n in public["input_names"]]
                                               for r in public["train_rows"]],
                                              dtype=np.float64)
                                y_arr = np.asarray([float(r["y"])
                                                    for r in public["train_rows"]],
                                                   dtype=np.float64)
                                cands = adapt_numeric_prior(
                                    Hypothesis.from_dict(prior),
                                    list(public["input_names"]), X, y_arr,
                                    max_candidates=8)
                            total_candidates += len(cands)
                            fallback_val = float(np.mean([float(r["y"])
                                                         for r in public["train_rows"]]))
                            for hyp in cands:
                                cand_model = _SymbolicModel(hyp, fallback=fallback_val,
                                                            kind=kind)
                                acc = model_validation_accuracy(public, cand_model)
                                if acc > adapt_acc:
                                    adapt_acc = acc
                                    adapted = cand_model
                                    expr_local = hyp.expression() if hasattr(
                                        hyp, "expression") else expr_local
                        if adapt_acc > best_adapt_acc:
                            best_adapted, best_adapt_acc = adapted, adapt_acc
                            best_expr, best_source_id = expr_local, source.concept_id
                        if best_adapt_acc >= target:
                            break
                    adapt_sec = time.perf_counter() - t0
                    timing["training"] += adapt_sec
                    counters["search_candidates_evaluated"] += total_candidates
                    budget.consume(candidates=total_candidates)
                    if best_adapted is not None and best_adapt_acc > 0:
                        ok, cert, _ = consider_candidate(
                            "adapt", best_adapted, "adapted_symbolic", best_adapt_acc,
                            adapt_sec, decision="ADAPT",
                            representation=f"adapted_from={best_source_id}",
                            gain=expected_information_gain("ADAPT", public,
                                                           current_validation=0, target=target),
                            stop_if_ok=progressive)
                        if ok:
                            return promote_model(best_adapted, "adapted_symbolic", best_expr,
                                                 best_adapt_acc, cert, "ADAPT", diagnosis,
                                                 extra_meta={"adapted_from": best_source_id})
                    candidate_models.append({"stage": "adapt", "accuracy": best_adapt_acc,
                                             "seconds": adapt_sec,
                                             "representation": "adapted_symbolic"})
                except Exception as exc:
                    adapt_sec = time.perf_counter() - t0
                    counters["failed_candidate_count"] += 1
                    counters["failed_candidate_seconds"] += adapt_sec
                    budget.failed_candidate_seconds += adapt_sec
                    trace(decision="ADAPT", stage="adapt", representation="adapted_symbolic",
                          actual_seconds=adapt_sec,
                          validation_performance=None, diagnosis=diagnosis,
                          existing=existing_ids,
                          stopping_reason=f"adaptation failed: {type(exc).__name__}: {exc}")
        # 3. Composition of stored concepts (repeated abstraction first, then pairs).
        # Continuous pair/repeated search is skipped when no stored single-input
        # categorical abstractions are applicable (cheap applicability guard).
        if compose_enabled and registry is not None:
            t0 = time.perf_counter()
            comp = None
            if kind == "categorical":
                comp = registry.find_repeated_composition(public, max_depth=20,
                                                          threshold=target)
                if comp is None and len(registry.all()) >= 2:
                    comp = registry.find_composition(public, threshold=target,
                                                     max_pairs=16)
            comp_sec = time.perf_counter() - t0
            if comp is not None:
                diagnosis["diagnosis"] = "incorrect_composition"
                diagnosis["recommended_action"] = "COMPOSE"
                stages_executed.append("compose")
                composed = comp["model"]
                comp_acc = float(comp["accuracy"])
                counters["search_candidates_evaluated"] += int(comp.get("pairs_checked", 0))
                budget.consume(candidates=int(comp.get("pairs_checked", 0)))
                ok, cert, _ = consider_candidate(
                    "compose", composed, "composed_symbolic", comp_acc, comp_sec,
                    decision="COMPOSE", representation=comp["expression"],
                    gain=expected_information_gain("COMPOSE", public, current_validation=0,
                                                   target=target),
                    stop_if_ok=progressive)
                if ok:
                    return promote_model(composed, "composed_symbolic", comp["expression"],
                                         comp_acc, cert, "COMPOSE", diagnosis,
                                         extra_meta={"composition_sequence": comp["sequence"]})
                candidate_models.append({"stage": "compose", "accuracy": comp_acc,
                                         "seconds": comp_sec,
                                         "representation": comp["expression"]})

        # 4. Low-cost symbolic discovery (M4 grammar).
        if symbolic_enabled:
            stages_executed.append("low_symbolic")
            t0 = time.perf_counter()
            sym_model, sym_info = _fit_symbolic(public, max_candidates=150)
            sym_sec = time.perf_counter() - t0
            timing["training"] += sym_sec
            counters["search_candidates_evaluated"] += int(sym_info.get("candidates", 0))
            counters["hypotheses_evaluated"] += int(sym_info.get("candidates", 0))
            budget.consume(candidates=int(sym_info.get("candidates", 0)))
            sym_acc = model_validation_accuracy(public, sym_model)
            ok, cert, _ = consider_candidate(
                "low_symbolic", sym_model, "symbolic_m4", sym_acc, sym_sec,
                decision="DISCOVER_SYMBOLIC",
                representation="symbolic_m4",
                gain=expected_information_gain("LOW_SYMBOLIC", public,
                                               current_validation=0, target=target),
                stop_if_ok=progressive)
            if ok:
                return promote_model(sym_model, "symbolic_m4",
                                     str(sym_info.get("expression", "symbolic_m4")),
                                     sym_acc, cert, "DISCOVER_SYMBOLIC", diagnosis)
            candidate_models.append({"stage": "low_symbolic", "accuracy": sym_acc,
                                     "seconds": sym_sec,
                                     "representation": "symbolic_m4"})
            # 4b. Extended symbolic: general threshold/piecewise discovery.
            stages_executed.append("threshold_symbolic")
            t0 = time.perf_counter()
            th_model, th_info = fit_threshold_model(
                public, max_depth=(4 if kind == "categorical" else 3),
                max_candidates=1400)
            th_sec = time.perf_counter() - t0
            th_acc = model_validation_accuracy(public, th_model)
            timing["training"] += th_sec
            counters["search_candidates_evaluated"] += int(
                th_info.get("candidate_splits_evaluated", 0))
            counters["hypotheses_evaluated"] += int(
                th_info.get("candidate_splits_evaluated", 0))
            budget.consume(candidates=int(th_info.get("candidate_splits_evaluated", 0)))
            ok, cert, _ = consider_candidate(
                "threshold", th_model, "threshold_symbolic", th_acc, th_sec,
                decision="DISCOVER_SYMBOLIC",
                representation="threshold_piecewise",
                gain=expected_information_gain("THRESHOLD", public,
                                               current_validation=sym_acc, target=target),
                stop_if_ok=progressive)
            if ok:
                return promote_model(th_model, "threshold_symbolic",
                                     str(th_info.get("expression", "threshold_piecewise")),
                                     th_acc, cert, "DISCOVER_SYMBOLIC", diagnosis)
            candidate_models.append({"stage": "threshold", "accuracy": th_acc,
                                     "seconds": th_sec,
                                     "representation": "threshold_piecewise"})

        # 5. Neural fallback: staged small -> large -> hybrid residual.
        best_sym_obj = None
        best_sym_acc = best_symbolic_acc
        if symbolic_enabled and candidate_models:
            for cand in candidate_models:
                if cand["representation"] in ("symbolic_m4", "threshold_piecewise"):
                    if cand["accuracy"] >= best_sym_acc:
                        # Retrieve corresponding model from local variables when available.
                        if cand["representation"] == "threshold_piecewise":
                            best_sym_obj = th_model if 'th_model' in locals() else best_sym_obj
                        elif cand["representation"] == "symbolic_m4":
                            best_sym_obj = sym_model if 'sym_model' in locals() else best_sym_obj
        best_neural = None
        best_neural_acc = 0.0
        best_neural_family = None
        if neural_enabled:
            esc = should_escalate("SMALL_NEURAL", public, current_validation=best_candidate_acc,
                                  target=target, budget=budget, device=self.device,
                                  hidden_dim=self.hidden_dim, steps=self.budget_steps)
            if esc["escalate"] or not abstention_enabled or not progressive:
                stages_executed.append("small_neural")
                small = train_staged_neural(public, stage="small", seed=self.seed,
                                            device=self.device,
                                            budget_steps=self.budget_steps,
                                            hidden_dim=self.hidden_dim, target=target)
                models_trained += 1
                counters["candidate_models_trained"] += 1
                counters["training_examples"] += int(small["training_examples"])
                counters["optimizer_updates"] += int(small["optimizer_updates"])
                batch = min(32, max(1, len(public.get("train_rows") or [])))
                counters["training_examples"] = max(counters["training_examples"],
                                                    int(small["selected_step"]) * batch) \
                    if small["selected_step"] else counters["training_examples"]
                budget.consume(updates=int(small["optimizer_updates"]))
                if small["concept"] is not None:
                    small_acc = float(small["validation_accuracy"])
                    ok, cert, _ = consider_candidate(
                        "neural", small["concept"], "neural_small", small_acc,
                        small["training_seconds"], decision="TRAIN_NEURAL",
                        updates=small["optimizer_updates"],
                        examples=small["training_examples"],
                        representation=f"small_mlp_h{small['hidden_dim']}_s{small['steps_requested']}",
                        gain=esc["expected_information_gain"], stop_if_ok=progressive)
                    best_neural, best_neural_acc, best_neural_family = \
                        small["concept"], small_acc, "neural_small"
                    if ok:
                        return promote_model(small["concept"], "neural_small",
                                             f"neural_small(h{small['hidden_dim']})",
                                             small_acc, cert, "TRAIN_NEURAL", diagnosis)
                    candidate_models.append({"stage": "small_neural",
                                             "accuracy": small_acc,
                                             "seconds": small["training_seconds"],
                                             "representation": "neural_small"})
                else:
                    counters["failed_candidate_count"] += 1
                    counters["failed_candidate_seconds"] += small["training_seconds"]
                    budget.failed_candidate_seconds += small["training_seconds"]
                # Escalate to larger neural only if justified and budget remains.
                esc2 = should_escalate("LARGE_NEURAL", public,
                                       current_validation=best_candidate_acc,
                                       target=target, budget=budget, device=self.device,
                                       hidden_dim=self.hidden_dim, steps=self.budget_steps)
                if (esc2["escalate"] or not progressive) and (
                        small["validation_accuracy"] < target or not progressive):
                    stages_executed.append("large_neural")
                    large = train_staged_neural(public, stage="large", seed=self.seed,
                                                device=self.device,
                                                budget_steps=self.budget_steps,
                                                hidden_dim=self.hidden_dim, target=target)
                    models_trained += 1
                    counters["candidate_models_trained"] += 1
                    counters["training_examples"] += int(large["training_examples"])
                    counters["optimizer_updates"] += int(large["optimizer_updates"])
                    budget.consume(updates=int(large["optimizer_updates"]))
                    if large["concept"] is not None:
                        large_acc = float(large["validation_accuracy"])
                        ok, cert, _ = consider_candidate(
                            "neural_large", large["concept"], "neural_large", large_acc,
                            large["training_seconds"], decision="TRAIN_NEURAL",
                            updates=large["optimizer_updates"],
                            examples=large["training_examples"],
                            representation=f"large_mlp_h{large['hidden_dim']}_s{large['steps_requested']}",
                            gain=esc2["expected_information_gain"],
                            stop_if_ok=progressive)
                        if large_acc >= best_neural_acc:
                            best_neural, best_neural_acc, best_neural_family = \
                                large["concept"], large_acc, "neural_large"
                        if ok:
                            return promote_model(large["concept"], "neural_large",
                                                 f"neural_large(h{large['hidden_dim']})",
                                                 large_acc, cert, "TRAIN_NEURAL", diagnosis)
                        candidate_models.append({"stage": "large_neural",
                                                 "accuracy": large_acc,
                                                 "seconds": large["training_seconds"],
                                                 "representation": "neural_large"})
                    else:
                        counters["failed_candidate_count"] += 1
                        counters["failed_candidate_seconds"] += large["training_seconds"]
                        budget.failed_candidate_seconds += large["training_seconds"]
                # Hybrid residual only if symbolic candidate has meaningful explanatory value.
                if kind == "continuous" and best_sym_obj is not None and \
                        best_sym_acc >= 0.45 and (best_candidate_acc < target or
                                                  not progressive):
                    esc3 = should_escalate("HYBRID_RESIDUAL", public,
                                           current_validation=best_candidate_acc,
                                           target=target, budget=budget, device=self.device,
                                           hidden_dim=self.hidden_dim,
                                           steps=min(160, self.budget_steps))
                    if esc3["escalate"] or not progressive:
                        stages_executed.append("hybrid_residual")
                        try:
                            residual, rinfo, rsec = _train_neural(
                                public, seed=self.seed + 101, device=self.device,
                                steps=min(160, self.budget_steps),
                                hidden_dim=min(24, max(8, self.hidden_dim)),
                                target_override=best_sym_obj.predict,
                                selection_rows=val_rows)
                            hybrid_model = _HybridModel(best_sym_obj, residual, kind,
                                                        residual=True, use_symbolic=True)
                            hyb_acc = model_validation_accuracy(public, hybrid_model)
                            models_trained += 1
                            counters["candidate_models_trained"] += 1
                            counters["training_examples"] += int(rinfo.get("examples_seen", 0))
                            counters["optimizer_updates"] += int(rinfo.get("training_steps", 0))
                            budget.consume(updates=int(rinfo.get("training_steps", 0)))
                            ok, cert, _ = consider_candidate(
                                "hybrid", hybrid_model, "hybrid_residual", hyb_acc, rsec,
                                decision="TRAIN_HYBRID",
                                updates=int(rinfo.get("training_steps", 0)),
                                examples=int(rinfo.get("examples_seen", 0)),
                                representation="hybrid_symbolic_residual",
                                gain=esc3["expected_information_gain"],
                                stop_if_ok=progressive)
                            if ok:
                                return promote_model(
                                    hybrid_model, "hybrid_residual",
                                    f"residual_after({best_sym_obj.expression if hasattr(best_sym_obj, 'expression') else 'symbolic'})",
                                    hyb_acc, cert, "TRAIN_HYBRID", diagnosis)
                            candidate_models.append({"stage": "hybrid_residual",
                                                     "accuracy": hyb_acc,
                                                     "seconds": rsec,
                                                     "representation": "hybrid_symbolic_residual"})
                        except Exception as exc:
                            counters["failed_candidate_count"] += 1
                            rsec = 0.0
                            trace(decision="TRAIN_HYBRID", stage="hybrid",
                                  representation="hybrid_symbolic_residual",
                                  validation_performance=None, diagnosis=diagnosis,
                                  existing=existing_ids,
                                  stopping_reason=f"residual failed: {type(exc).__name__}")
        # ---------- Final selection / abstention ----------
        if not progressive and candidate_pool:
            certified = [c for c in candidate_pool
                         if c.get("model") is not None and
                         c.get("cert", {}).get("identifiable") is True and
                         float(c.get("accuracy", 0.0)) >= target]
            if certified:
                best = max(certified, key=lambda c: float(c.get("accuracy", 0.0)))
                return promote_model(
                    best["model"], best["family"], best["representation"],
                    best["accuracy"], best["cert"], best["decision"], diagnosis,
                    extra_meta={"ablation": "no_progressive_all_stages_evaluated"})
        if self.ablation_flags["no_abstention"]:
            # Deliberately skip identifiability/validation abstention; promote best candidate.
            all_candidates = []
            if symbolic_enabled and 'sym_model' in locals():
                all_candidates.append((sym_acc, sym_model, "symbolic_m4", "symbolic"))
            if symbolic_enabled and 'th_model' in locals():
                all_candidates.append((th_acc, th_model, "threshold_symbolic",
                                       "threshold_piecewise"))
            if best_neural is not None:
                all_candidates.append((best_neural_acc, best_neural,
                                       best_neural_family or "neural_small", "neural"))
            for cand in candidate_models:
                pass
            if all_candidates:
                acc, model, family, expression = max(all_candidates, key=lambda x: x[0])
            else:
                # Fallback constant/simple model when no stage produced one.
                fallback = _SymbolicModel(None, fallback=0.0, kind=kind)
                acc, model, family, expression = 0.0, fallback, "fallback_constant", "fallback"
            cert = {"identifiable": True, "status": "abstention_disabled",
                    "recommendation": "promote", "reasons": ["abstention disabled by ablation"],
                    "uncertainty": 0.0, "evidence": {"validation_accuracy": acc}}
            return promote_model(model, family, expression, acc, cert,
                                 "TRAIN_NEURAL" if family.startswith("neural") else
                                 "DISCOVER_SYMBOLIC", diagnosis,
                                 extra_meta={"ablation": "no_abstention"})
        # No candidate certified target -> abstain with best candidate recorded.
        reason = (f"no candidate met validation target {target:.2f} with certified "
                  f"identifiability; best validation={best_candidate_acc:.3f}")
        return finish(decision="ABSTAIN", model=None, model_family=None, expression="",
                      accepted=False, validation_accuracy=best_candidate_acc,
                      uncertainty=float(max(0.0, 1.0 - best_candidate_acc)),
                      ident=assess_identifiability(public), diagnosis=diagnosis,
                      reason=reason)


def acquire(task_or_public: Mapping[str, Any], *, registry: ConceptRegistry | None = None,
            policy: str = "adaptive", ablation: str | None = None,
            device: str = "cpu", seed: int = 42, budget_steps: int = 220,
            hidden_dim: int = 32, learned_params: Mapping[str, Any] | None = None,
            quarantine_signal: Mapping[str, Any] | None = None
            ) -> AcquisitionResult:
    controller = ProgressiveAcquisitionController(
        policy=policy, ablation=ablation, device=device, seed=seed,
        budget_steps=budget_steps, hidden_dim=hidden_dim,
        learned_params=learned_params, quarantine_signal=quarantine_signal)
    return controller.acquire(task_or_public, registry=registry)


def save_acquired_artifacts(result: AcquisitionResult, directory: str | Path) -> list[Path]:
    from .model_store import save_model_files
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    trace_path = directory / "decision_trace.json"
    trace_path.write_text(json.dumps({
        "schema_version": "meshconcept-m53-decision-trace-v1",
        "decision": result.decision, "accepted": result.accepted,
        "model_family": result.model_family, "expression": result.expression,
        "traces": result.traces,
    }, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    files.append(trace_path)
    model = result.model
    if model is None:
        return files
    if isinstance(model, ComposedConcept):
        p = directory / "model.json"
        p.write_text(json.dumps({
            "architecture": "composed_concept",
            "sequence": [c.concept_id for c in model.sequence],
            "bindings": model.bindings,
            "expression": result.expression,
        }, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        files.append(p)
        return files
    files.extend(save_model_files(model, directory,
                                  public={"kind": model.kind if hasattr(model, "kind") else "continuous",
                                          "input_names": getattr(model, "input_names", [])},
                                  expression=result.expression,
                                  model_family=result.model_family or ""))
    return files
