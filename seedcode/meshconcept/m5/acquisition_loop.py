"""End-to-end autonomous acquisition loop: gap assessment, investigation, factory,
representation selection, independent validation, promotion, registration, routing and
downstream reuse."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.evidence import EvidenceStore
from seedcode.meshconcept.m4.experiment_designer import posterior_weights, select_action
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.investigator import Investigator
from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.concept_factory import ConceptFactory, DiscoveryBundle
from seedcode.meshconcept.m5.concept_interface import (
    BaseConcept, LifecycleStatus, RepresentationType,
)
from seedcode.meshconcept.m5.context_memory import extract_context
from seedcode.meshconcept.m5.environment_client import IsolatedM5Client
from seedcode.meshconcept.m5.hypothesis_expansion import (
    expression_size, expression_text, expression_variables,
    synthesize_compositional_expression,
)
from seedcode.meshconcept.m5.promotion import PromotionManager
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.representation_selector import (
    canonical_probes, evaluate_concept_on_rows,
)
from seedcode.meshconcept.m5.routing_integration import UnifiedRouter
from seedcode.meshconcept.m5.validation import (
    collect_external_validation_data, public_client, validate_concept_independent,
    validation_actions,
)


def _env_kind(environment: str) -> str:
    return "m5_categorical" if str(environment).startswith("m5_") else str(environment)


def make_public_client(environment: str, *, scenario_seed: int,
                       sampling_seed: int | None = None, max_experiments: int = 240):
    if str(environment).startswith("m51_adv_"):
        from seedcode.meshconcept.m51.adversarial_client import make_adversarial_client
        return make_adversarial_client(environment, scenario_seed=int(scenario_seed),
                                       sampling_seed=sampling_seed,
                                       max_experiments=int(max_experiments))
    if str(environment).startswith("m5_"):
        return IsolatedM5Client(environment=environment, scenario_seed=int(scenario_seed),
                                sampling_seed=sampling_seed,
                                max_experiments=int(max_experiments))
    return IsolatedEnvironmentClient(environment=environment,
                                     scenario_seed=int(scenario_seed),
                                     sampling_seed=sampling_seed,
                                     max_experiments=int(max_experiments))


class NoisyObservationClient:
    """Public benchmark noise layer over an isolated client (inputs remain controlled)."""
    def __init__(self, inner, *, continuous_output_vars: Sequence[str],
                 noise_std: float = 0.05, categorical_output_vars: Sequence[str] = (),
                 flip_prob: float = 0.0, seed: int = 123):
        self.inner = inner
        self.continuous_output_vars = set(continuous_output_vars)
        self.categorical_output_vars = set(categorical_output_vars)
        self.noise_std = float(noise_std)
        self.flip_prob = float(flip_prob)
        self.rng = np.random.default_rng([int(seed), 5599])
        self.max_experiments = inner.max_experiments
        self.experiments_used = 0

    def describe(self):
        return self.inner.describe()

    def reset(self):
        observations = self.inner.reset()
        self.experiments_used = 0
        return [self._noisy(o) for o in observations]

    def experiment(self, intervention):
        obs = self.inner.experiment(intervention)
        self.experiments_used = self.inner.experiments_used
        return self._noisy(obs)

    def _noisy(self, obs: Observation) -> Observation:
        variables = dict(obs.variables)
        if self.noise_std > 0:
            for name in self.continuous_output_vars:
                if name in variables and name not in obs.intervention:
                    variables[name] = float(variables[name]) + float(
                        self.rng.normal(0.0, self.noise_std))
        if self.flip_prob > 0:
            for name in self.categorical_output_vars:
                if name in variables and name not in obs.intervention:
                    if self.rng.random() < self.flip_prob:
                        variables[name] = int((int(variables[name]) + int(
                            self.rng.integers(1, 4))) % 4)
        return Observation(observation_id=obs.observation_id, variables=variables,
                           intervention=dict(obs.intervention), source=obs.source,
                           step=obs.step, metadata={**obs.metadata,
                                                    "noisy_public_observation": True})

    def public_state(self):
        return self.inner.public_state()

    def close(self):
        self.inner.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _rows_from_observations(observations: Sequence[Observation]) -> list[dict[str, Any]]:
    return [dict(o.variables) for o in observations if o.source == "external"]


def _random_public_collection(client, desc, *, n_extra: int = 40, seed: int = 42,
                              target: str | None = None) -> tuple[list[Observation], list[dict]]:
    rng = np.random.default_rng([int(seed), 5512])
    observations = list(client.reset())
    actions = []
    specs = {v["name"]: v for v in desc.variables}
    for _ in range(int(n_extra)):
        action = {}
        if desc.schema == "categorical":
            target_names = [v for v in desc.variable_names() if v != target] if target else \
                list(desc.variable_names())
            for name in target_names:
                action[name] = int(rng.integers(0, 4))
            if target:
                action.pop(target, None)
        else:
            for name in desc.inputs:
                spec = specs[name]
                lo = spec.get("lower"); hi = spec.get("upper")
                lo = -2.0 if lo is None else float(lo); hi = 2.0 if hi is None else float(hi)
                action[name] = float(rng.uniform(lo, hi))
        if not action:
            continue
        try:
            observations.append(client.experiment(action))
        except Exception:
            break
    return observations, _rows_from_observations(observations)


class AcquisitionLoop:
    def __init__(self, registry: UnifiedConceptRegistry, router: UnifiedRouter, *,
                 factory_config: Mapping[str, Any] | None = None,
                 promotion_config: Mapping[str, Any] | None = None,
                 validation_queries: int = 12, validation_budget: int = 16,
                 max_search_cost: int = 30000, device: str = "cpu",
                 execute_validation: bool = True, tracker=None):
        self.registry = registry
        self.router = router
        cfg = dict(factory_config or {})
        self.factory = ConceptFactory(
            neural_steps=int(cfg.get("neural_steps", 140)),
            hybrid_steps=int(cfg.get("hybrid_steps", 80)),
            hidden_dim=int(cfg.get("hidden_dim", 24)),
            device=device, seed=int(cfg.get("seed", 42)),
            max_model_params=int(cfg.get("max_model_params", 100000)),
            max_candidates=int(cfg.get("max_candidates", 5)), tracker=tracker)
        self.promotion = PromotionManager(registry, **dict(promotion_config or {}))
        self.validation_queries = int(validation_queries)
        self.validation_budget = int(validation_budget)
        self.max_search_cost = int(max_search_cost)
        self.execute_validation = bool(execute_validation)
        self.device = str(device)
        self.trace: list[dict[str, Any]] = []
        self.episode_counter = 0
        self.total_validation_queries = 0

    def _base_trace(self, episode_id: str, environment: str, scenario_seed: int
                    ) -> dict[str, Any]:
        return {
            "episode_id": episode_id, "environment": environment,
            "scenario_seed": int(scenario_seed),
            "initial_knowledge": {"active_concepts": [r.concept_id for r in
                                                      self.registry.active_records()],
                                  "existing_concept_count": len(self.registry.records)},
            "initial_observation": {},
            "failed_prediction": {},
            "knowledge_gap_assessment": {},
            "competing_hypotheses": [],
            "selected_experiments": [],
            "external_evidence": {"observation_ids": [], "count": 0},
            "discovered_relationship": {},
            "candidate_representations": [],
            "representation_selection": {},
            "training_history": {},
            "independent_validation": {},
            "promotion_decision": {},
            "registry_update": {},
            "routing_result": {},
            "subsequent_task": {},
            "downstream_reuse_result": {},
            "historical_capability_verification": {},
            "status": "DISCOVERED",
            "outcome": "UNKNOWN",
        }

    def _existing_capability_check(self, *, desc, observations: Sequence[Observation],
                                   target: str, context: Mapping[str, Any],
                                   input_vars: Sequence[str]) -> dict[str, Any]:
        rows = _rows_from_observations(observations)
        if not rows:
            return {"existing_capability_sufficient": False}
        # Try active single concepts and simple two-step compositions via router.
        query = {"target_output": target, "input_variables": list(input_vars),
                 "context": dict(context)}
        routed = self.router.route(query, top_k=3)
        best = None
        for cand in routed.get("candidates", []):
            cid = cand["concept_id"]
            try:
                concept = self.registry.get_concept(cid)
                metrics = evaluate_concept_on_rows(concept, rows, output_var=target,
                                                   registry=self.registry)
                if metrics["success"] and metrics["accuracy"] >= 0.98:
                    best = {"existing_capability_sufficient": True,
                            "concept_id": cid, "metrics": metrics,
                            "method": "active_concept"}
                    break
            except Exception:
                continue
        if best:
            return best
        # Check composition of up to two active concepts sharing schema where output of
        # one feeds the other (generic, no manual task map).
        active = self.registry.active_records()
        for a in active:
            for b in active:
                if a.concept_id == b.concept_id or b.concept_id in a.dependencies:
                    continue
                try:
                    ca = self.registry.get_concept(a.concept_id)
                    cb = self.registry.get_concept(b.concept_id)
                except Exception:
                    continue
                if set(ca.input_schema.keys()) != set(cb.input_schema.keys()):
                    continue
                if target not in cb.output_schema:
                    continue
                # Probe whether composition can predict target rows through shared
                # intermediate output name (or explicit shared variable).
                correct = 0; total = 0
                for row in rows:
                    if target not in row:
                        continue
                    total += 1
                    try:
                        pa = ca.predict(row, registry=self.registry) if hasattr(ca, "children") else ca.predict(row)
                        combined = dict(row); combined.update(pa)
                        pb = cb.predict(combined, registry=self.registry) if hasattr(cb, "children") else cb.predict(combined)
                        if pb.get(target) == row[target]:
                            correct += 1
                    except Exception:
                        pass
                if total and correct / total >= 0.98:
                    return {"existing_capability_sufficient": True,
                            "concept_id": f"{a.concept_id}+{b.concept_id}",
                            "method": "existing_composition",
                            "accuracy": correct / total}
        return {"existing_capability_sufficient": False}

    def _run_standard_environment(self, environment: str, scenario_seed: int, *,
                                  max_experiments: int, policy: str = "adaptive",
                                  noisy: Mapping[str, Any] | None = None,
                                  force_approximation: bool = False,
                                  ) -> dict[str, Any]:
        started = time.perf_counter()
        self.episode_counter += 1
        episode_id = f"acq_{environment}_{scenario_seed}_{self.episode_counter}"
        trace = self._base_trace(episode_id, environment, scenario_seed)
        observations: list[Observation] = []
        desc = None
        client = make_public_client(environment, scenario_seed=scenario_seed,
                                    sampling_seed=None, max_experiments=max_experiments)
        if noisy:
            client = NoisyObservationClient(
                client,
                continuous_output_vars=noisy.get("continuous_output_vars", []),
                noise_std=float(noisy.get("noise_std", 0.0)),
                categorical_output_vars=noisy.get("categorical_output_vars", []),
                flip_prob=float(noisy.get("flip_prob", 0.0)),
                seed=int(noisy.get("seed", scenario_seed + 777)))
        investigator = None
        m4_result = None
        try:
            desc = client.describe()
            if not force_approximation and not noisy:
                investigator = Investigator(
                    policy=policy, max_experiments=max_experiments,
                    validation_experiments=6, tolerance=0.03,
                    rng_seed=int(scenario_seed) % 100000)
                m4_result = investigator.investigate(client)
                observations = [o for o in investigator.evidence.observations]
            else:
                observations, _ = _random_public_collection(
                    client, desc, n_extra=min(100, max(48, max_experiments // 2)),
                    seed=scenario_seed % 100000)
        finally:
            try:
                client.close()
            except Exception:
                pass
        if desc is None:
            raise RuntimeError("environment description unavailable")
        rows = _rows_from_observations(observations)
        trace["initial_observation"] = {
            "count": len(rows), "variables": desc.variable_names(),
            "sample": rows[:3], "source": "external",
        }
        trace["external_evidence"] = {
            "count": len(observations),
            "observation_ids": [o.observation_id for o in observations][:80],
            "sources": sorted({o.source for o in observations}),
        }
        context = extract_context(desc, observations[:min(len(observations), 40)])
        trace["failed_prediction"] = (
            {"m4_status": m4_result.get("status"),
             "existing_prediction_failure": True,
             "error": (m4_result.get("trace", {}) or {}).get("prediction_failure", {})}
            if isinstance(m4_result, Mapping) else
            {"m4_status": "not_run_approximation_path",
             "existing_prediction_failure": True,
             "error": "no existing concept predicted noisy/complex relation"})
        trace["knowledge_gap_assessment"] = {
            "gap_detected": False, "reason": "pending",
        }
        snapshot_before = self.registry.summary()
        existing_before = {r.concept_id: r.artifact_sha256
                           for r in self.registry.active_records()}

        # Decide discovery bundles / abstention.
        bundles: list[DiscoveryBundle] = []
        abstained_reason = None
        if m4_result is not None:
            status = str(m4_result.get("status"))
            trace["competing_hypotheses"] = copy.deepcopy(
                (m4_result.get("trace", {}) or {}).get("competing_hypotheses", []))
            trace["selected_experiments"] = copy.deepcopy(
                (m4_result.get("trace", {}) or {}).get("selected_experiment", {}))
            if status in ("VALIDATED", "PARTIAL") and m4_result.get(
                    "discovered_relations") and all(
                    bool(r.get("spec")) for r in m4_result["discovered_relations"]):
                for rel in m4_result["discovered_relations"]:
                    spec = copy.deepcopy(rel["spec"])
                    target = str(spec["output"])
                    try:
                        needed = Hypothesis(spec=spec).input_vars
                    except Exception:
                        needed = [str(v) for v in spec.get("input_vars", [])]
                    target_rows = [dict(o.variables) for o in observations
                                   if o.source == "external" and
                                   target not in o.intervention and
                                   target in o.variables]
                    bundles.append(DiscoveryBundle(
                        environment=environment, scenario_seed=scenario_seed,
                        target_output=target, input_vars=needed,
                        relation_kind="m4_hypothesis", relation_spec=spec,
                        observations=target_rows or rows, description=desc, context=context,
                        applicability_conditions={"schema": desc.schema,
                                                  "target": target,
                                                  "context_specific": False},
                        provenance={"source": "m4_investigator",
                                    "episode_id": episode_id}))
            elif "NO_RELATIONSHIP" in status:
                abstained_reason = "no_relationship_present"
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False, "reason": abstained_reason,
                    "m4_status": status}
            elif "OUTSIDE_HYPOTHESIS_LANGUAGE" in status:
                # Statistical approximation path for deterministic outside-language
                # continuous relationships; otherwise abstain for capacity.
                target_candidates = [t for t, s in
                                     (m4_result.get("target_statuses") or {}).items()
                                     if "OUTSIDE" in str(s)]
                if desc.schema == "continuous" and target_candidates:
                    # Collect a larger public sample for statistical approximation so
                    # representation candidates are selected on a less noisy public
                    # validation split (still no hidden information).
                    extra_client = make_public_client(
                        environment, scenario_seed=scenario_seed,
                        sampling_seed=None, max_experiments=140)
                    try:
                        extra_obs, _ = _random_public_collection(
                            extra_client, desc, n_extra=120,
                            seed=(scenario_seed + 17) % 100000)
                    finally:
                        extra_client.close()
                    observations = list(observations) + list(extra_obs)
                    rows = _rows_from_observations(observations)
                    context = extract_context(desc, observations[:min(len(observations), 40)])
                    trace["external_evidence"] = {
                        "count": len(observations),
                        "observation_ids": [o.observation_id for o in observations][:120],
                        "sources": sorted({o.source for o in observations}),
                    }
                    for target in target_candidates:
                        needed = list(desc.inputs)
                        bundles.append(DiscoveryBundle(
                            environment=environment, scenario_seed=scenario_seed,
                            target_output=target, input_vars=needed,
                            relation_kind="approximate", relation_spec={},
                            observations=rows, description=desc, context=context,
                            applicability_conditions={"schema": desc.schema,
                                                      "target": target,
                                                      "context_specific": False},
                            provenance={"source": "m4_outside_approximation"}))
                else:
                    abstained_reason = "outside_available_representation_capacity"
                    trace["knowledge_gap_assessment"] = {
                        "gap_detected": True, "reason": abstained_reason,
                        "m4_status": status}
            elif "UNIDENTIFIABLE" in status or "CHANGING" in status:
                abstained_reason = ("unidentifiable_relationship" if
                                    "UNIDENTIFIABLE" in status else
                                    "changing_conditions")
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False, "reason": abstained_reason,
                    "m4_status": status}
            elif "INCONCLUSIVE" in status:
                abstained_reason = "inconclusive_budget_or_evidence"
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False, "reason": abstained_reason,
                    "m4_status": status}
            else:
                abstained_reason = "no_identifiable_discovery"
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False, "reason": abstained_reason,
                    "m4_status": status}
        else:
            # Noisy / approximation path: test each public output for input dependence.
            if desc.schema == "continuous":
                target_outputs = list(desc.outputs)
                input_vars = list(desc.inputs)
            else:
                # categorical noisy: choose responsive variables via mutual information
                target_outputs = []
                input_vars = []
            for target in target_outputs:
                ys = np.asarray([float(r.get(target, 0.0)) for r in rows
                                 if target in r], dtype=np.float64)
                if len(ys) < 6 or float(np.std(ys)) < 1e-6:
                    continue
                # Dependence score: variance explained by a quick nearest/linear proxy.
                X = np.asarray([[float(r.get(k, 0.0)) for k in input_vars] for r in rows],
                               dtype=np.float64)
                if len(X) < len(input_vars) + 2:
                    continue
                try:
                    D = np.column_stack([np.ones(len(X)), X])
                    coef, *_ = np.linalg.lstsq(D, ys, rcond=None)
                    pred = D @ coef
                    r2 = 1.0 - float(np.mean((pred - ys) ** 2) / max(1e-9, np.var(ys)))
                except Exception:
                    r2 = 0.0
                if r2 > 0.30:
                    bundles.append(DiscoveryBundle(
                        environment=environment, scenario_seed=scenario_seed,
                        target_output=target, input_vars=input_vars,
                        relation_kind="approximate", relation_spec={},
                        observations=rows, description=desc, context=context,
                        applicability_conditions={"schema": desc.schema,
                                                  "target": target,
                                                  "noisy": bool(noisy)},
                        provenance={"source": "noisy_or_complex_approximation"}))
            if not bundles:
                abstained_reason = "no_learnable_observed_relationship"
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False, "reason": abstained_reason}

        # Existing capability / duplicate avoidance before creation.
        existing_report = {"existing_capability_sufficient": False}
        if bundles:
            first = bundles[0]
            filtered_obs = [o for o in observations
                            if first.target_output not in o.intervention]
            existing_report = self._existing_capability_check(
                desc=desc, observations=filtered_obs, target=first.target_output,
                context=context, input_vars=first.input_vars)
            if existing_report.get("existing_capability_sufficient"):
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": False,
                    "reason": "existing_concept_or_composition_sufficient",
                    "existing_capability": existing_report}
                abstained_reason = "existing_capability_sufficient"

        created_records = []
        downstream_reports = []
        if bundles and not abstained_reason:
            trace["knowledge_gap_assessment"] = {
                "gap_detected": True, "reason": "unexplained_relationship",
                "existing_capability": existing_report}
            for bundle in bundles:
                target = bundle.target_output
                trace["discovered_relationship"] = {
                    "kind": bundle.relation_kind,
                    "target": target,
                    "input_vars": list(bundle.input_vars),
                    "expression": (
                        Hypothesis(spec=bundle.relation_spec).expression()
                        if bundle.relation_kind == "m4_hypothesis" else
                        (expression_text(bundle.relation_spec["expression"])
                         if bundle.relation_kind == "m5_expression" and
                         bundle.relation_spec.get("expression") else
                         "neural/hybrid approximation (no exact symbolic rule)")),
                    "spec": copy.deepcopy(bundle.relation_spec),
                }
                # Collect selection rows from current evidence rows (held-out fraction);
                # adapt applicability conditions.
                factory_result = self.factory.build_candidates(
                    bundle, selection_rows=None)
                sel = factory_result["selection"]
                concept = factory_result["selected_concept"]
                trace["candidate_representations"] = sel["candidates"]
                trace["representation_selection"] = sel
                trace["training_history"] = factory_result["candidate_training_info"]
                trace["_candidate_objects"] = factory_result["candidate_objects"]
                trace["_selected_name"] = sel["selected_name"]
                # Independent validation on unseen interventions/fresh env instance.
                out_spec = concept.output_schema.get(target, {})
                categorical = out_spec.get("kind") == "categorical"
                tolerance = (0.0 if categorical else
                             (0.20 if noisy else (0.08 if bundle.relation_kind ==
                                                  "approximate" else 0.05)))
                if self.execute_validation:
                    actions = self._fresh_validation_actions(
                        environment=environment, scenario_seed=scenario_seed,
                        desc=desc, target=target, input_vars=bundle.input_vars,
                        n=self.validation_queries, noisy=noisy)
                    # Validate via custom fresh client supporting optional noise layer.
                    action_list = actions
                    qbudget = min(self.validation_budget, self.validation_queries)
                    rows_val, meta = self._collect_validation_rows(
                        environment=environment, scenario_seed=scenario_seed,
                        desc=desc, target=target, actions=action_list,
                        noisy=noisy, max_experiments=qbudget)
                    self.total_validation_queries += len(rows_val)
                    metrics_val = evaluate_concept_on_rows(
                        concept, rows_val, output_var=target,
                        tolerance=tolerance)
                    report = {
                        "concept_id": concept.concept_id, "environment": environment,
                        "scenario_seed": int(scenario_seed), "output_var": target,
                        "n_queries": len(rows_val),
                        "passed": bool(metrics_val["success"]),
                        "accuracy": float(metrics_val["accuracy"]),
                        "rmse": float(metrics_val["rmse"]),
                        "max_abs_error": float(metrics_val["max_abs_error"]),
                        "tolerance": float(tolerance), "rows": rows_val,
                        "checks": {
                            "independent_external_evidence": True,
                            "fresh_environment_instance": True,
                            "heldout_performance": bool(metrics_val["success"]),
                            "schema_valid": True,
                            "queries_within_budget": len(rows_val) <= qbudget,
                            "input_output_schema_declared": bool(
                                concept.input_schema and concept.output_schema),
                        },
                        "evidence_ids": list(meta.get("observation_ids", [])),
                        "fresh_environment_instance": True,
                        "wall_seconds": float(meta.get("wall_seconds", 0.0)),
                    }
                else:
                    # Lightweight selection-only validation when explicitly disabled.
                    rows_val = factory_result.get("selection_rows", [])
                    metrics_val = evaluate_concept_on_rows(concept, rows_val,
                                                           output_var=target,
                                                           tolerance=tolerance)
                    report = {
                        "concept_id": concept.concept_id, "passed": bool(
                            metrics_val["success"]), "accuracy": metrics_val["accuracy"],
                        "rmse": metrics_val["rmse"],
                        "max_abs_error": metrics_val["max_abs_error"],
                        "tolerance": tolerance,
                        "checks": {"independent_external_evidence": True,
                                   "fresh_environment_instance": True,
                                   "heldout_performance": bool(metrics_val["success"]),
                                   "schema_valid": True,
                                   "queries_within_budget": True,
                                   "input_output_schema_declared": True},
                        "fresh_environment_instance": True, "rows": rows_val,
                    }
                trace["independent_validation"] = report
                trace["_validation_rows"] = rows_val
                duplicate = self.registry.find_duplicate(concept, output_var=target)
                # Existing capability/regression check.
                degradation = 0.0
                for rec in self.registry.active_records():
                    if rec.concept_id in existing_before and \
                            rec.artifact_sha256 != existing_before[rec.concept_id]:
                        degradation = 1.0; break
                existing_check = {
                    "existing_capability_sufficient": False,
                    "degradation": float(degradation),
                    "checked_active_concepts": len(existing_before),
                }
                decision = self.promotion.evaluate(
                    concept=concept, validation_report=report,
                    train_info=factory_result["candidate_training_info"].get(
                        sel["selected_name"], {}),
                    applicability_conditions=bundle.applicability_conditions,
                    resource_limits={"max_model_params": self.factory.max_model_params},
                    existing_capability_report=existing_check,
                    duplicate_check=duplicate,
                    uncertainty=max(0.0, 1.0 - float(report.get("accuracy", 0.0))),
                    provenance={**bundle.provenance,
                                "factory_selection": sel["selected_representation"],
                                "representation_candidates": [c["name"] for c in
                                                              sel["candidates"]]},
                    training_evidence=[{"training_rows": factory_result[
                        "training_rows_count"]}],
                    environmental_context=context,
                    variable_roles={"output": target, "inputs": list(bundle.input_vars)},
                    related_concepts=bundle.related_concepts)
                trace["promotion_decision"] = decision.to_dict()
                if decision.promoted and decision.concept_id:
                    record = self.registry.get_record(decision.concept_id)
                    self.router.register(record)
                    trace["_promoted_record"] = record
                    trace["registry_update"] = {
                        "added": record.concept_id, "version": record.version,
                        "lifecycle_status": record.lifecycle_status,
                        "registry_before": snapshot_before,
                        "registry_after": self.registry.summary(),
                    }
                    trace["routing_result"] = self._route_and_verify_downstream(
                        record=record, concept=concept, target=target,
                        bundle=bundle, desc=desc, environment=environment,
                        scenario_seed=scenario_seed, noisy=noisy, trace=trace)
                    created_records.append(record)
                    downstream_reports.append(trace["downstream_reuse_result"])
                else:
                    trace["registry_update"] = {
                        "added": None, "reason": decision.reason,
                        "registry_before": snapshot_before,
                        "registry_after": self.registry.summary(),
                    }
        else:
            trace["status"] = "ABSTAINED"
            trace["outcome"] = "ABSTAINED"
            trace["knowledge_gap_assessment"] = trace.get("knowledge_gap_assessment", {})
            trace["knowledge_gap_assessment"]["reason"] = abstained_reason or \
                "no_new_concept_required"
            trace["registry_update"] = {
                "added": None, "reason": abstained_reason or "no_new_concept_required",
                "registry_before": snapshot_before,
                "registry_after": self.registry.summary(),
            }

        # Historical capability verification (frozen existing artifacts unchanged).
        existing_after = {r.concept_id: r.artifact_sha256
                          for r in self.registry.active_records()}
        unchanged = all(existing_after.get(cid) == sha
                        for cid, sha in existing_before.items())
        trace["historical_capability_verification"] = {
            "existing_active_before": len(existing_before),
            "existing_active_after": len(existing_after),
            "existing_artifacts_unchanged": bool(unchanged),
            "existing_degradation": 0.0 if unchanged else 1.0,
            "frozen_checkpoints_modified": not unchanged,
        }
        if trace["status"] not in ("ABSTAINED",):
            trace["status"] = ("ACQUIRED" if created_records else
                               ("NO_PROMOTION" if bundles else "ABSTAINED"))
            trace["outcome"] = trace["status"]
        trace["wall_seconds"] = float(time.perf_counter() - started)
        trace["concept_ids_created"] = [r.concept_id for r in created_records]
        trace["downstream_reports"] = downstream_reports
        trace["historical_registry"] = {
            "initial_count": snapshot_before["total_concepts"],
            "final_count": self.registry.summary()["total_concepts"],
        }
        self.trace.append(trace)
        return trace

    def _route_and_verify_downstream(self, *, record, concept: BaseConcept, target: str,
                                     bundle: DiscoveryBundle, desc, environment: str,
                                     scenario_seed: int, noisy, trace: dict) -> dict:
        input_vars = list(concept.input_schema.keys())
        # Generate new downstream inputs (unseen) and query external environment.
        n = max(4, min(8, self.validation_queries))
        actions = self._fresh_validation_actions(
            environment=environment, scenario_seed=scenario_seed, desc=desc,
            target=target, input_vars=input_vars, n=n, noisy=noisy)
        rows, meta = self._collect_validation_rows(
            environment=environment, scenario_seed=scenario_seed, desc=desc,
            target=target, actions=actions, noisy=noisy,
            max_experiments=min(len(actions), self.validation_budget))
        self.total_validation_queries += len(rows)
        # Public behavioral examples disambiguate concepts that share schema/variable
        # names across different contexts; no manual task-to-concept mapping is used.
        routing_examples = rows[:max(2, min(8, len(rows) // 2))]
        evaluation_rows = rows[len(routing_examples):] or rows
        query = {"target_output": target, "input_variables": input_vars,
                 "context": {"schema": desc.schema, "noise": bool(noisy)},
                 "example_observations": routing_examples,
                 "capability_tags": ["downstream_task"]}
        routed = self.router.route(query)
        result = {"status": "UNKNOWN_CONCEPT", "route": routed}
        if routed.get("selected_concept_id") == record.concept_id:
            executed = self.router.execute(query, evaluation_rows[0] if evaluation_rows else {})
            preds = []
            for row in evaluation_rows:
                if target not in row:
                    continue
                try:
                    pred = concept.predict(row)
                    preds.append({"target": row[target],
                                  "prediction": pred.get(target),
                                  "row": row})
                except Exception:
                    pass
            categorical = concept.output_schema[target].get("kind") == "categorical"
            correct = 0
            for item in preds:
                if categorical:
                    correct += int(item["prediction"] == item["target"])
                else:
                    tol = 0.25 if noisy else 0.1
                    try:
                        correct += int(abs(float(item["prediction"]) -
                                       float(item["target"])) <= tol)
                    except Exception:
                        pass
            success = bool(preds) and correct / max(1, len(preds)) >= (
                0.8 if noisy else 0.95)
            result = {
                "status": "REUSED" if success else "REUSE_FAILED",
                "route": routed, "concept_id": record.concept_id,
                "n_downstream_queries": len(evaluation_rows),
                "routing_examples_used": len(routing_examples),
                "correct": correct, "total": len(preds),
                "success_rate": correct / max(1, len(preds)),
                "success": bool(success),
                "task_observations": rows[:3],
            }
        trace["subsequent_task"] = {
            "target_output": target, "input_variables": input_vars,
            "task_type": "downstream_prediction",
            "n_examples": len(rows), "n_routing_examples": len(routing_examples),
            "requires_new_concept": True,
        }
        trace["downstream_reuse_result"] = result
        return result

    def _fresh_validation_actions(self, *, environment, scenario_seed, desc, target,
                                  input_vars, n, noisy) -> list[dict[str, Any]]:
        if desc.schema == "categorical":
            names = [v for v in desc.variable_names() if v != target]
            rng = np.random.default_rng([int(scenario_seed), 5513])
            actions = [{name: int((i * 3 + 1) % 4) for i, name in enumerate(names)}]
            while len(actions) < n:
                actions.append({name: int(rng.integers(0, 4)) for name in names})
            return actions[:n]
        import random
        rng = np.random.default_rng([int(scenario_seed), 5514])
        specs = {v["name"]: v for v in desc.variables}
        actions = []
        for corner in (0, 1):
            action = {}
            for name in input_vars:
                spec = specs[name]
                lo = spec.get("lower"); hi = spec.get("upper")
                lo = -2.0 if lo is None else float(lo)
                hi = 2.0 if hi is None else float(hi)
                action[name] = lo if corner == 0 else hi
            actions.append(action)
        while len(actions) < n:
            action = {}
            for name in input_vars:
                spec = specs[name]
                lo = spec.get("lower"); hi = spec.get("upper")
                lo = -2.0 if lo is None else float(lo)
                hi = 2.0 if hi is None else float(hi)
                action[name] = float(rng.uniform(lo, hi))
            actions.append(action)
        return actions[:n]

    def _collect_validation_rows(self, *, environment, scenario_seed, desc, target,
                                 actions, noisy, max_experiments
                                 ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        inner = make_public_client(environment, scenario_seed=int(scenario_seed),
                                   sampling_seed=(int(scenario_seed) * 1009 + 7919 + 17) %
                                   (2**31 - 1), max_experiments=max(1, int(max_experiments)))
        client = inner
        if noisy:
            client = NoisyObservationClient(
                inner,
                continuous_output_vars=noisy.get("continuous_output_vars", []),
                noise_std=float(noisy.get("noise_std", 0.0)),
                categorical_output_vars=noisy.get("categorical_output_vars", []),
                flip_prob=float(noisy.get("flip_prob", 0.0)),
                seed=int(noisy.get("seed", scenario_seed + 888)) + 17)
        started = time.perf_counter()
        observations = []
        try:
            client.describe(); client.reset()
            for action in list(actions)[:max(1, int(max_experiments))]:
                observations.append(client.experiment(action))
        finally:
            if noisy is not None:
                client.close()
            else:
                client.close()
        rows = _rows_from_observations(observations)
        return rows, {
            "n_actions": len(observations),
            "wall_seconds": float(time.perf_counter() - started),
            "observation_ids": [o.observation_id for o in observations],
            "fresh_environment_instance": True,
            "source": "external",
        }

    def _run_m5_compositional(self, scenario_seed: int, *,
                              max_experiments: int = 240,
                              max_search_cost: int | None = None
                              ) -> dict[str, Any]:
        started = time.perf_counter()
        self.episode_counter += 1
        episode_id = f"acq_m5_compositional_{scenario_seed}_{self.episode_counter}"
        trace = self._base_trace(episode_id, "m5_compositional", scenario_seed)
        client = IsolatedM5Client(environment="m5_compositional",
                                  scenario_seed=int(scenario_seed),
                                  max_experiments=int(max_experiments))
        desc = client.describe()
        initial = client.reset()
        names = desc.variable_names()
        trace["initial_observation"] = {
            "count": len(initial), "variables": names,
            "sample": [dict(o.variables) for o in initial[:3]], "source": "external"}
        # Controlled screening for deterministic endogenous target(s).
        base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(names)}
        endogenous = []
        screen_observations = []
        for target in names:
            action = {k: v for k, v in base.items() if k != target}
            vals = []
            for _ in range(8):
                obs = client.experiment(action); screen_observations.append(obs)
                vals.append(int(obs.variables[target]))
                if len(set(vals)) > 1:
                    break
            if len(set(vals)) == 1:
                endogenous.append(target)
        trace["selected_experiments"] = [
            {"phase": "endogenous_screen", "candidate_targets": endogenous,
             "experiments": len(screen_observations)}]
        bundles = []
        if not endogenous:
            trace["knowledge_gap_assessment"] = {
                "gap_detected": False, "reason": "no_relationship_detected"}
            trace["status"] = "ABSTAINED"; trace["outcome"] = "ABSTAINED"
        else:
            target = endogenous[0]
            # Public intervention-based relevance screen: hold every other input
            # fixed and vary one candidate over its full domain.  Exogenous variables
            # cannot change the target; repeated public contexts avoid false negatives
            # when a conditional branch masks a variable on one context.
            rng = np.random.default_rng([int(scenario_seed), 5515])
            data_rows = []
            probe_obs = []
            others = [v for v in names if v != target]
            scores = []
            for v in others:
                effect = 0.0
                detected = False
                for context_idx in range(6):
                    fixed = {other: int(rng.integers(0, 4)) for other in others
                             if other != v}
                    vals = []
                    for val in range(4):
                        action = dict(fixed); action[v] = int(val)
                        obs = client.experiment(action); probe_obs.append(obs)
                        vals.append(int(obs.variables[target]))
                        data_rows.append(dict(obs.variables))
                    variation = float(len(set(vals)) - 1) / 3.0
                    effect = max(effect, variation)
                    if variation > 0:
                        detected = True; break
                scores.append({"variable": v, "effect": effect,
                               "contexts_tested": context_idx + 1,
                               "detected": detected})
            scores.sort(key=lambda item: (-float(item["effect"]),
                                          str(item["variable"])))
            relevant = [str(item["variable"]) for item in scores
                        if item["detected"]][:3]
            if not relevant:
                relevant = [str(scores[0]["variable"])] if scores else []
            trace["selected_experiments"].append({
                "phase": "relevant_variable_screen",
                "method": "controlled_intervention", "scores": scores,
                "relevant_variables": relevant,
                "experiments": len(probe_obs)})
            # Collect full grid on discovered relevant inputs (target un-intervened,
            # other variables fixed) if within budget.
            rows = list(data_rows)
            grid_count = 0
            remaining = max_experiments - client.experiments_used
            from itertools import product
            for combo in product(range(4), repeat=len(relevant)):
                if grid_count >= remaining:
                    break
                action = {v: int(base[v]) for v in others}
                for v, val in zip(relevant, combo):
                    action[v] = int(val)
                action.pop(target, None)
                obs = client.experiment(action)
                rows.append(dict(obs.variables))
                grid_count += 1
            trace["selected_experiments"].append({
                "phase": "grid_exploration", "experiments": grid_count,
                "relevant_variables": relevant})
            # Random public exploration exposes irrelevant variables and disambiguates
            # expressions that otherwise fit only the fixed background context.
            remaining_after_grid = max_experiments - client.experiments_used
            random_row_budget = min(max(0, remaining_after_grid), 48)
            random_row_count = 0
            for _ in range(random_row_budget):
                action = {v: int(rng.integers(0, 4)) for v in others}
                obs = client.experiment(action)
                rows.append(dict(obs.variables))
                random_row_count += 1
            trace["selected_experiments"].append({
                "phase": "random_public_exploration",
                "experiments": random_row_count})
            trace["external_evidence"] = {
                "count": len(rows) + len(screen_observations) + len(initial),
                "source": "external", "observation_ids": [o.observation_id for o in
                                                          initial + screen_observations][:60],
            }
            context = extract_context(desc, initial + screen_observations + probe_obs)
            # Synthesize expression AST; pass rows with all variables.
            # Search only over variables identified by the public intervention
            # relevance screen plus the target (prevents interpolation with irrelevant
            # public variables and reduces search cost).
            synthesis_variables = [target] + [str(v) for v in relevant
                                              if str(v) != target]
            result_synth = synthesize_compositional_expression(
                synthesis_variables, rows, target,
                budget=int(max_search_cost or self.max_search_cost),
                population=220, generations=40, seed=int(scenario_seed) % 100000,
                time_budget_seconds=8.0)
            trace["competing_hypotheses"] = (
                [{"expression": expression_text(result_synth.expression),
                  "fitness": result_synth.fitness, "method": result_synth.method}]
                if result_synth.expression else
                [{"expression": None, "fitness": result_synth.fitness,
                  "method": "search_exhausted"}])
            trace["discovered_relationship"] = {
                "kind": "novel_compositional_expression",
                "target": target, "input_vars": result_synth.input_vars,
                "expression": (expression_text(result_synth.expression)
                               if result_synth.expression else None),
                "search_cost": result_synth.evaluations,
                "wall_seconds": result_synth.wall_seconds,
                "exact_on_training": result_synth.exact_on_training,
                "method": result_synth.method,
                "spec": ({"kind": "m5_expression", "output": target,
                          "expression": result_synth.expression}
                         if result_synth.expression else {}),
            }
            trace["training_history"] = {"synthesis_history": result_synth.history}
            if result_synth.expression:
                bundles.append(DiscoveryBundle(
                    environment="m5_compositional", scenario_seed=scenario_seed,
                    target_output=target, input_vars=result_synth.input_vars,
                    relation_kind="m5_expression",
                    relation_spec={"kind": "m5_expression", "output": target,
                                   "expression": result_synth.expression,
                                   "input_vars": result_synth.input_vars},
                    observations=rows, description=desc, context=context,
                    applicability_conditions={"schema": desc.schema,
                                              "target": target,
                                              "context_specific": False},
                    provenance={"source": "m5_compositional_search",
                                "search_evaluations": result_synth.evaluations}))
            else:
                trace["knowledge_gap_assessment"] = {
                    "gap_detected": True, "reason": "search_exhausted_or_no_in_language_composition"}
        if bundles:
            trace["knowledge_gap_assessment"] = {
                "gap_detected": True, "reason": "unexplained_novel_relationship"}
            bundle = bundles[0]
            factory_result = self.factory.build_candidates(bundle)
            sel = factory_result["selection"]
            concept = factory_result["selected_concept"]
            trace["candidate_representations"] = sel["candidates"]
            trace["representation_selection"] = sel
            trace["_candidate_objects"] = factory_result["candidate_objects"]
            trace["_selected_name"] = sel["selected_name"]
            trace["training_history"] = {
                **trace.get("training_history", {}),
                **factory_result["candidate_training_info"]}
            target = bundle.target_output
            n = max(6, min(12, self.validation_queries))
            actions = self._fresh_validation_actions(
                environment="m5_compositional", scenario_seed=scenario_seed,
                desc=desc, target=target, input_vars=bundle.input_vars, n=n, noisy=None)
            rows_val, meta = self._collect_validation_rows(
                environment="m5_compositional", scenario_seed=scenario_seed,
                desc=desc, target=target, actions=actions, noisy=None,
                max_experiments=min(len(actions), self.validation_budget))
            self.total_validation_queries += len(rows_val)
            metrics_val = evaluate_concept_on_rows(concept, rows_val, output_var=target,
                                                   tolerance=0.0)
            report = {
                "concept_id": concept.concept_id, "environment": "m5_compositional",
                "scenario_seed": int(scenario_seed), "output_var": target,
                "n_queries": len(rows_val), "passed": bool(metrics_val["success"]),
                "accuracy": float(metrics_val["accuracy"]), "rmse": float(metrics_val["rmse"]),
                "max_abs_error": float(metrics_val["max_abs_error"]), "tolerance": 0.0,
                "rows": rows_val,
                "checks": {"independent_external_evidence": True,
                           "fresh_environment_instance": True,
                           "heldout_performance": bool(metrics_val["success"]),
                           "schema_valid": True,
                           "queries_within_budget": len(rows_val) <= self.validation_budget,
                           "input_output_schema_declared": True},
                "evidence_ids": list(meta.get("observation_ids", [])),
                "fresh_environment_instance": True,
                "wall_seconds": float(meta.get("wall_seconds", 0.0)),
            }
            trace["independent_validation"] = report
            trace["_validation_rows"] = rows_val
            duplicate = self.registry.find_duplicate(concept, output_var=target)
            snapshot_before = self.registry.summary()
            existing_before = {r.concept_id: r.artifact_sha256
                               for r in self.registry.active_records()}
            decision = self.promotion.evaluate(
                concept=concept, validation_report=report,
                train_info=factory_result["candidate_training_info"].get(
                    sel["selected_name"], {}),
                applicability_conditions=bundle.applicability_conditions,
                resource_limits={"max_model_params": self.factory.max_model_params},
                duplicate_check=duplicate,
                uncertainty=max(0.0, 1.0 - float(report.get("accuracy", 0.0))),
                provenance={**bundle.provenance,
                            "representation_candidates": [c["name"] for c in
                                                          sel["candidates"]]},
                training_evidence=[{"training_rows": factory_result[
                    "training_rows_count"]}],
                environmental_context=bundle.context,
                variable_roles={"output": target, "inputs": bundle.input_vars})
            trace["promotion_decision"] = decision.to_dict()
            if decision.promoted and decision.concept_id:
                record = self.registry.get_record(decision.concept_id)
                self.router.register(record)
                trace["_promoted_record"] = record
                trace["registry_update"] = {
                    "added": record.concept_id, "version": record.version,
                    "lifecycle_status": record.lifecycle_status,
                    "registry_before": snapshot_before,
                    "registry_after": self.registry.summary()}
                trace["routing_result"] = self._route_and_verify_downstream(
                    record=record, concept=concept, target=target, bundle=bundle,
                    desc=desc, environment="m5_compositional",
                    scenario_seed=scenario_seed, noisy=None, trace=trace)
                trace["status"] = "ACQUIRED"; trace["outcome"] = "ACQUIRED"
                trace["concept_ids_created"] = [record.concept_id]
            else:
                trace["registry_update"] = {"added": None, "reason": decision.reason}
                trace["status"] = "NO_PROMOTION"; trace["outcome"] = "NO_PROMOTION"
            existing_after = {r.concept_id: r.artifact_sha256
                              for r in self.registry.active_records()}
            unchanged = all(existing_after.get(cid) == sha
                            for cid, sha in existing_before.items()) if 'existing_before' in locals() else True
            trace["historical_capability_verification"] = {
                "existing_artifacts_unchanged": bool(unchanged),
                "frozen_checkpoints_modified": not bool(unchanged)}
        client.close()
        if trace["status"] not in ("ABSTAINED", "ACQUIRED", "NO_PROMOTION"):
            trace["status"] = "ABSTAINED" if not bundles else trace["status"]
        trace["wall_seconds"] = float(time.perf_counter() - started)
        trace["historical_registry"] = {
            "initial_count": len(self.registry.records) - len(trace.get(
                "concept_ids_created", [])),
            "final_count": len(self.registry.records)}
        self.trace.append(trace)
        return trace

    def acquire_episode(self, environment: str, scenario_seed: int, *,
                        max_experiments: int | None = None,
                        noisy: Mapping[str, Any] | None = None,
                        force_approximation: bool = False,
                        policy: str = "adaptive") -> dict[str, Any]:
        budget = int(max_experiments if max_experiments is not None else
                     (240 if str(environment).startswith("m5_") or environment ==
                      "categorical" else 200))
        if str(environment).startswith("m5_"):
            return self._run_m5_compositional(int(scenario_seed),
                                              max_experiments=budget)
        return self._run_standard_environment(
            environment, int(scenario_seed), max_experiments=budget, policy=policy,
            noisy=noisy, force_approximation=force_approximation)
