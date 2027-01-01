"""Core M4 evidence-driven bounded investigation loop.

The investigator uses only public observations obtained through an isolated environment
client, the declared hypothesis language, scientific memory and external validation.  It
never imports hidden environment specifications or evaluator ground truth.
"""
from __future__ import annotations

import copy
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.dependency_discovery import (
    build_dependency_report, permutation_invariance_check, variable_permutation_equivariance,
)
from seedcode.meshconcept.m4.evidence import EvidenceStore
from seedcode.meshconcept.m4.experiment_designer import (
    posterior_weights, select_action, _action_key,
)
from seedcode.meshconcept.m4.hypotheses import Hypothesis, are_behaviorally_equivalent
from seedcode.meshconcept.m4.hypothesis_generator import (
    adapt_categorical_prior, adapt_numeric_prior, generate_categorical_candidates,
    generate_numeric_candidates,
)
from seedcode.meshconcept.m4.internal_simulation import InternalSimulator
from seedcode.meshconcept.m4.observation import (
    EnvironmentDescription, Observation, SimulatedPrediction,
)
from seedcode.meshconcept.m4.scientific_memory import ScientificMemory
from seedcode.meshconcept.m4.validation import (
    action_key, generate_validation_actions, validate_hypothesis_external,
)


class BudgetStop(RuntimeError):
    """Internal signal that the bounded experiment budget has been reached."""


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _mutual_information_bits(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    n = max(1, len(x))
    joint = np.zeros((4, 4), dtype=np.float64)
    for a, b in zip(x, y):
        joint[int(a) % 4, int(b) % 4] += 1.0
    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(4):
        for j in range(4):
            if joint[i, j] > 0 and px[i, 0] > 0 and py[0, j] > 0:
                mi += joint[i, j] * math.log2(joint[i, j] / (px[i, 0] * py[0, j]))
    return float(mi)


def _chi_square_independence(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.int64) % 4
    y = np.asarray(y, dtype=np.int64) % 4
    n = max(1, len(x))
    joint = np.zeros((4, 4), dtype=np.float64)
    for a, b in zip(x, y):
        joint[int(a), int(b)] += 1.0
    row = joint.sum(axis=1, keepdims=True)
    col = joint.sum(axis=0, keepdims=True)
    expected = row @ col / n
    mask = expected > 1e-12
    return float(np.sum(((joint - expected) ** 2)[mask] / expected[mask]))


class Investigator:
    def __init__(self, *, policy: str = "adaptive", max_experiments: int = 240,
                 validation_experiments: int = 6, tolerance: float = 0.03,
                 memory: ScientificMemory | None = None,
                 prior_hypotheses: Sequence[Hypothesis] = (),
                 prior_observations: Sequence[Observation] = (),
                 use_memory_hypotheses: bool = False,
                 use_memory_observations: bool = False,
                 use_prior_hypotheses: bool = True,
                 use_prior_observations: bool = False,
                 stop_after_targets: int | None = None,
                 checkpoint_id: str | None = None,
                 rng_seed: int | None = None,
                 complexity_penalty: float = 0.35):
        self.policy = str(policy)
        self.max_experiments = int(max_experiments)
        self.validation_experiments = int(validation_experiments)
        self.tolerance = float(tolerance)
        self.memory = memory
        self.prior_hypotheses = list(prior_hypotheses)
        self.prior_observations = list(prior_observations)
        self.use_memory_hypotheses = bool(use_memory_hypotheses)
        self.use_memory_observations = bool(use_memory_observations)
        self.use_prior_hypotheses = bool(use_prior_hypotheses)
        self.use_prior_observations = bool(use_prior_observations)
        self.stop_after_targets = stop_after_targets
        self.checkpoint_id = checkpoint_id
        self.rng_seed = rng_seed
        self.complexity_penalty = float(complexity_penalty)
        self.evidence = EvidenceStore()
        self.total_experiments = 0
        self.main_experiments = 0
        self.validation_experiments_used = 0
        self.internal_simulations = 0
        self.accounting: dict[str, int] = {
            "experiments_main": 0, "experiments_validation": 0,
            "hypothesis_generations": 0, "hypotheses_generated": 0,
            "internal_simulations": 0, "validation_checks": 0,
            "memory_reads": 0, "memory_writes": 0,
        }
        self.relations: list[Hypothesis] = []
        self.validation_reports: list[dict[str, Any]] = []
        self.rejected_explanations: list[dict[str, Any]] = []
        self.trace: dict[str, Any] = {
            "initial_observation": {},
            "existing_prediction": {},
            "prediction_failure": {},
            "competing_hypotheses": [],
            "selected_experiment": {},
            "observed_result": {},
            "evidence_update": {},
            "rejected_explanations": [],
            "final_discovered_relationship": {},
            "independent_validation": [],
        }
        self._prior_entry_map: dict[str, str] = {}
        self._action_history: list[dict[str, Any]] = []
        self._completed_targets: dict[str, Any] = {}
        self._screening_state: dict[str, Any] = {}
        self._resumed = False
        self._status = ""
        self._environment = ""
        self._total_initial_observations = 0
        self._checkpoint_targets_done = 0
        self._prior_observations_used = 0
        self._prior_observations_discarded = False
        self._failed_prior_fingerprints: set[str] = set()
        self._prevalidated_targets: dict[str, Any] = {}
        self._behavior_cache: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def investigate(self, client, *, checkpoint_id: str | None = None) -> dict[str, Any]:
        if checkpoint_id is not None:
            self.checkpoint_id = str(checkpoint_id)
        desc = client.describe()
        self._environment = desc.environment
        self._maybe_resume(client, desc)
        started = time.perf_counter()
        try:
            if desc.schema == "categorical":
                result = self._investigate_categorical(client, desc)
            else:
                result = self._investigate_continuous(client, desc)
        except BudgetStop:
            self._status = "INCONCLUSIVE_BUDGET"
            self._finalize_trace(status=self._status,
                                 target_statuses=getattr(self, "_partial_statuses", {}))
            result = self._make_result(
                status=self._status, started=started, desc=desc,
                target_statuses=getattr(self, "_partial_statuses", {}),
                extra={"budget_exhausted": True, "identifiable": False})
        return result

    # ------------------------------------------------------------------
    # Budget / experiment helpers
    # ------------------------------------------------------------------
    def _remaining_budget(self) -> int:
        return max(0, self.max_experiments - self.total_experiments)

    def _check_budget(self) -> None:
        if self.total_experiments >= self.max_experiments:
            raise BudgetStop("experiment budget exhausted")

    def _experiment_main(self, client, action: Mapping[str, Any], *,
                         reason: str = "discovery") -> Observation:
        self._check_budget()
        obs = client.experiment(dict(action))
        self.total_experiments += 1
        self.main_experiments += 1
        self.accounting["experiments_main"] += 1
        self.evidence.add_observation(obs)
        self._action_history.append({
            "action": {str(k): _json_safe(v) for k, v in action.items()},
            "observation": obs.to_dict(), "reason": reason,
        })
        return obs

    def _apply_validation_evidence(self, observations: Sequence[Observation],
                                   report: Mapping[str, Any]) -> None:
        for obs in observations:
            self.evidence.add_observation(obs)
        used = len(observations)
        self.total_experiments += used
        self.validation_experiments_used += used
        self.accounting["experiments_validation"] += used
        self.accounting["validation_checks"] += 1
        self.validation_reports.append(copy.deepcopy(dict(report)))
        self.trace["independent_validation"].append(copy.deepcopy(dict(report)))

    def _relabel_observation(self, obs: Observation,
                             mapping: Mapping[str, str]) -> Observation:
        return Observation(
            observation_id=obs.observation_id,
            variables={str(mapping.get(k, k)): v for k, v in obs.variables.items()},
            intervention={str(mapping.get(k, k)): v for k, v in obs.intervention.items()},
            source=obs.source, step=obs.step, metadata=dict(obs.metadata),
        )

    def _validate(self, client, desc: EnvironmentDescription, hypothesis: Hypothesis,
                  *, exclude_keys: set[str] | None = None,
                  n_experiments: int | None = None,
                  rng: np.random.Generator | None = None
                  ) -> tuple[dict[str, Any], list[Observation]] | None:
        remaining = self._remaining_budget()
        if remaining <= 0:
            return None
        budget = min(int(n_experiments or self.validation_experiments), remaining)
        state = client.public_state()
        scenario_seed = int(state.get("scenario_seed", 0))
        validation_desc = desc
        validation_hypothesis = hypothesis
        relabel_mapping: dict[str, str] | None = None
        if state.get("relabeled"):
            # VariableRelabelingClient is a public test wrapper.  Validate on the same
            # underlying original variable identifiers, then map observations back to the
            # agent's public relabeled identifiers before adding them to evidence.
            orig_to_new = {str(k): str(v) for k, v in
                           state.get("variable_mapping", {}).items()}
            new_to_orig = {v: k for k, v in orig_to_new.items()}
            relabel_mapping = orig_to_new
            raw_desc = desc.to_dict()
            def to_orig(name: str) -> str:
                return new_to_orig.get(str(name), str(name))
            raw_desc["variables"] = [
                {**v, "name": to_orig(v["name"])} for v in raw_desc["variables"]]
            raw_desc["inputs"] = [to_orig(v) for v in raw_desc["inputs"]]
            raw_desc["outputs"] = [to_orig(v) for v in raw_desc["outputs"]]
            raw_desc["manipulable"] = [to_orig(v) for v in raw_desc["manipulable"]]
            validation_desc = EnvironmentDescription.from_dict(raw_desc)
            validation_hypothesis = hypothesis.permute_variables(new_to_orig)
        report, observations = validate_hypothesis_external(
            environment=desc.environment, scenario_seed=scenario_seed,
            sampling_seed=None, description=validation_desc,
            hypothesis=validation_hypothesis,
            n_experiments=budget, rng=rng,
            tolerance=(0.0 if hypothesis.kind == "categorical" else self.tolerance),
            exclude_keys=exclude_keys, max_experiments=budget)
        # Internal simulation is used only for explanatory predictions and is recorded
        # separately from external validation evidence.
        simulator = InternalSimulator(validation_hypothesis)
        for row in report.get("rows", [])[:3]:
            action = dict(row.get("action", {}))
            if action:
                prediction = simulator.simulate(action)
                self.evidence.add_internal_prediction(prediction)
                self.internal_simulations += 1
                self.accounting["internal_simulations"] += 1
        self.trace.setdefault("internal_simulation", {
            "source": "internal", "independent_evidence": False,
            "predictions": [p.to_dict() for p in simulator.history],
        })
        if relabel_mapping is not None:
            observations = [self._relabel_observation(o, relabel_mapping)
                            for o in observations]
            # Preserve the inner hypothesis id for diagnostics but associate the report
            # with the public relabeled hypothesis for acceptance bookkeeping.
            report["inner_hypothesis_id"] = report.get("hypothesis_id")
            report["hypothesis_id"] = hypothesis.hypothesis_id
            report["output"] = hypothesis.output
        self._apply_validation_evidence(observations, report)
        return report, observations

    # ------------------------------------------------------------------
    # Checkpointing / resumption
    # ------------------------------------------------------------------
    def _maybe_resume(self, client, desc: EnvironmentDescription) -> None:
        if self.memory is None or not self.checkpoint_id:
            return
        state = self.memory.load_checkpoint(self.checkpoint_id)
        if state is None:
            return
        if state.get("environment") != desc.environment:
            raise ValueError("checkpoint environment mismatch")
        public = client.public_state()
        if int(state.get("scenario_seed", -1)) != int(public.get("scenario_seed", -2)):
            raise ValueError("checkpoint scenario_seed mismatch")
        client.reset()
        stored_history = list(state.get("action_history", []))
        for item in stored_history:
            action = dict(item.get("action", {}))
            replay = client.experiment(action)
            stored_obs = item.get("observation", {})
            if replay.variables != stored_obs.get("variables"):
                raise ValueError("deterministic replay mismatch while resuming investigation")
        self.evidence = EvidenceStore.from_dict(state.get("evidence", {}))
        self._action_history = [copy.deepcopy(item) for item in stored_history]
        self.total_experiments = int(state.get("total_experiments", 0))
        self.main_experiments = int(state.get("main_experiments", 0))
        self.validation_experiments_used = int(state.get("validation_experiments_used", 0))
        self.internal_simulations = int(state.get("internal_simulations", 0))
        self.accounting.update(state.get("accounting", {}))
        self.relations = [Hypothesis.from_dict(item) for item in state.get("relations", [])]
        self.validation_reports = list(state.get("validation_reports", []))
        self.rejected_explanations = list(state.get("rejected_explanations", []))
        self.trace = copy.deepcopy(state.get("trace", self.trace))
        self._completed_targets = copy.deepcopy(state.get("completed_targets", {}))
        self._screening_state = copy.deepcopy(state.get("screening_state", {}))
        self._prior_observations = [Observation.from_dict(o) for o in
                                    state.get("prior_observations", [])]
        self._prior_entry_map = dict(state.get("prior_entry_map", {}))
        self._prior_observations_used = int(state.get("prior_observations_used", 0))
        self._total_initial_observations = int(state.get("total_initial_observations", 0))
        self._checkpoint_targets_done = int(state.get("checkpoint_targets_done", 0))
        self._resumed = True

    def _save_checkpoint(self, client, desc: EnvironmentDescription) -> None:
        if self.memory is None or not self.checkpoint_id:
            return
        public = client.public_state()
        state = {
            "checkpoint_id": self.checkpoint_id,
            "environment": desc.environment,
            "schema": desc.schema,
            "scenario_seed": int(public.get("scenario_seed", 0)),
            "sampling_seed": int(public.get("sampling_seed", 0)),
            "action_history": copy.deepcopy(self._action_history),
            "evidence": self.evidence.to_dict(),
            "total_experiments": int(self.total_experiments),
            "main_experiments": int(self.main_experiments),
            "validation_experiments_used": int(self.validation_experiments_used),
            "internal_simulations": int(self.internal_simulations),
            "accounting": dict(self.accounting),
            "relations": [r.to_dict() for r in self.relations],
            "validation_reports": copy.deepcopy(self.validation_reports),
            "rejected_explanations": copy.deepcopy(self.rejected_explanations),
            "trace": copy.deepcopy(self.trace),
            "completed_targets": copy.deepcopy(self._completed_targets),
            "screening_state": copy.deepcopy(self._screening_state),
            "prior_observations": [o.to_dict() for o in self._prior_observations],
            "prior_entry_map": dict(self._prior_entry_map),
            "prior_observations_used": int(self._prior_observations_used),
            "total_initial_observations": int(self._total_initial_observations),
            "checkpoint_targets_done": int(self._checkpoint_targets_done),
        }
        self.memory.save_checkpoint(self.checkpoint_id, state)
        self.accounting["memory_writes"] += 1

    # ------------------------------------------------------------------
    # Prior / memory helpers
    # ------------------------------------------------------------------
    def _collect_priors(self, desc: EnvironmentDescription
                        ) -> list[tuple[Hypothesis, str | None, str]]:
        names = set(desc.variable_names())
        collected: list[tuple[Hypothesis, str | None, str]] = []
        seen: set[str] = set()
        if self.use_prior_hypotheses:
            for h in self.prior_hypotheses:
                if h.output in names and set(h.input_vars).issubset(names):
                    if h.fingerprint() not in seen:
                        seen.add(h.fingerprint())
                        collected.append((h, None, "supplied_prior"))
        if self.memory is not None and self.use_memory_hypotheses:
            self.accounting["memory_reads"] += 1
            for entry, h in self.memory.retrieve_hypotheses(environment=desc.environment):
                if h.output in names and set(h.input_vars).issubset(names):
                    if h.fingerprint() in seen:
                        continue
                    seen.add(h.fingerprint())
                    collected.append((h, entry["entry_id"], "scientific_memory"))
                    self._prior_entry_map[h.fingerprint()] = entry["entry_id"]
        return collected

    def _collect_prior_observations(self, desc: EnvironmentDescription
                                    ) -> list[Observation]:
        result: list[Observation] = []
        if self.use_prior_observations:
            result.extend([o for o in self.prior_observations
                           if o.source == "external" and
                           set(o.variables.keys()) == set(desc.variable_names())])
        if self.memory is not None and self.use_memory_observations:
            self.accounting["memory_reads"] += 1
            result.extend(self.memory.retrieve_prior_observations(
                environment=desc.environment, variable_names=desc.variable_names()))
        # Deduplicate by observation id keeping earliest.
        unique: list[Observation] = []
        seen: set[str] = set()
        for obs in result:
            if obs.observation_id in seen:
                continue
            seen.add(obs.observation_id)
            unique.append(obs)
        self._prior_observations_used = len(unique)
        return unique

    def _summarize_initial_observation(self, observations: Sequence[Observation],
                                       desc: EnvironmentDescription) -> None:
        samples = [o.to_dict() for o in observations[:3]]
        self.trace["initial_observation"] = {
            "source": "external",
            "count": len(observations),
            "observation_ids": [o.observation_id for o in observations],
            "variables": desc.variable_names(),
            "sample_rows": samples,
            "interventions": "none (passive initial batch)",
        }
        # A trivial default existing prediction (constant = first observed value) is
        # always available for the trace; real memory/prior predictions are recorded too.
        if observations:
            first = observations[0]
            mismatches = 0
            total = 0
            for obs in observations[1:]:
                for name in desc.variable_names():
                    total += 1
                    if obs.variables.get(name) != first.variables.get(name):
                        mismatches += 1
            self.trace["existing_prediction"] = {
                "source": "default_constant_baseline" if not self._collect_priors_cached(desc)
                else "scientific_memory_or_prior",
                "description": "predict every public variable remains at its first observed "
                               "value",
                "accuracy": float(1.0 - mismatches / max(1, total)),
                "prior_predictions": self._prior_initial_predictions,
            }
            self.trace["prediction_failure"] = {
                "failed": bool(mismatches > 0),
                "mismatches": int(mismatches),
                "evaluated_predictions": int(total),
                "failure_type": "genuine_unexplained_signal_pending_investigation"
                                if mismatches > 0 else "initial_constant_consistent",
            }

    def _collect_priors_cached(self, desc: EnvironmentDescription):
        if not hasattr(self, "_priors_cache") or self._priors_cache is None:
            self._priors_cache = self._collect_priors(desc)
        return self._priors_cache

    def _record_prior_predictions(self, desc: EnvironmentDescription,
                                  observations: Sequence[Observation]) -> None:
        self._priors_cache = self._collect_priors(desc)
        self._prior_initial_predictions: list[dict[str, Any]] = []
        priors = self._priors_cache
        for hyp, entry_id, source in priors:
            details = self._evaluate_prior_on_observations(hyp, observations)
            details.update({"provenance": source, "memory_entry_id": entry_id})
            self._prior_initial_predictions.append(details)
        if priors:
            # Use the best matching prior as the primary "existing prediction" narrative.
            best = max(self._prior_initial_predictions,
                       key=lambda d: float(d.get("accuracy", -1.0)))
            self.trace["existing_prediction"] = {
                "source": best.get("provenance"),
                "memory_entry_id": best.get("memory_entry_id"),
                "description": best.get("expression"),
                "accuracy": best.get("accuracy"),
                "prior_predictions": self._prior_initial_predictions,
            }
            self.trace["prediction_failure"] = {
                "failed": bool(not best.get("fully_consistent", False)),
                "mismatches": int(best.get("mismatches", 0)),
                "evaluated_predictions": int(best.get("evaluated", 0)),
                "failure_type": "existing_prediction_mismatch" if not best.get(
                    "fully_consistent", False) else "existing_prediction_consistent",
            }

    def _evaluate_prior_on_observations(
        self, hypothesis: Hypothesis, observations: Sequence[Observation]
    ) -> dict[str, Any]:
        evaluated = 0
        mismatches = 0
        details: list[dict[str, Any]] = []
        for obs in observations:
            if hypothesis.output not in obs.variables:
                continue
            if hypothesis.output in obs.intervention:
                continue
            try:
                predicted = hypothesis.predict_mapping(obs.variables)
            except Exception:
                continue
            observed = obs.variables[hypothesis.output]
            if hypothesis.kind == "categorical":
                ok = predicted == observed
                err = 0.0 if ok else 1.0
            else:
                err = abs(float(predicted) - float(observed))
                ok = bool(err <= self.tolerance)
            evaluated += 1
            mismatches += int(not ok)
            if len(details) < 8:
                details.append({"observation_id": obs.observation_id,
                                "predicted": predicted, "observed": observed,
                                "correct": bool(ok)})
        return {
            "hypothesis_id": hypothesis.hypothesis_id,
            "output": hypothesis.output,
            "expression": hypothesis.expression(),
            "spec": hypothesis.canonical_spec(),
            "evaluated": evaluated,
            "mismatches": mismatches,
            "accuracy": float(1.0 - mismatches / max(1, evaluated)),
            "fully_consistent": bool(evaluated > 0 and mismatches == 0),
            "sample_predictions": details,
        }

    def _record_memory_accept(self, hypothesis: Hypothesis, *,
                              prior_entry_id: str | None = None,
                              prior_hypothesis: Hypothesis | None = None,
                              evidence_ids: Sequence[str] = (), reason: str = "") -> str | None:
        if self.memory is None:
            return None
        entry_id: str | None = None
        existing = self.memory._find_by_fingerprint(hypothesis)
        if existing is not None:
            entry_id = existing["entry_id"]
            if existing["status"] != "VALIDATED":
                self.memory.mark_under_investigation(
                    entry_id, reason=reason or "validated in investigation",
                    evidence_ids=evidence_ids)
                self.memory.validate(entry_id, reason=reason or "independent validation passed",
                                     evidence_ids=evidence_ids)
        elif prior_entry_id is not None and prior_hypothesis is not None and \
                prior_hypothesis.fingerprint() != hypothesis.fingerprint():
            new_entry = self.memory.revise(
                prior_entry_id, hypothesis,
                reason=reason or "revised after new external evidence",
                evidence_ids=evidence_ids)
            entry_id = new_entry["entry_id"]
            self.memory.mark_under_investigation(entry_id, reason="revised hypothesis "
                                                 "under external validation",
                                                 evidence_ids=evidence_ids)
            self.memory.validate(entry_id, reason=reason or "independent validation passed",
                                 evidence_ids=evidence_ids)
        else:
            entry = self.memory.propose(
                hypothesis, environment=self._environment, provenance="investigator",
                evidence_ids=evidence_ids, status="PROPOSED")
            entry_id = entry["entry_id"]
            self.memory.mark_under_investigation(entry_id, reason="investigation active",
                                                 evidence_ids=evidence_ids)
            self.memory.validate(entry_id, reason=reason or "independent validation passed",
                                 evidence_ids=evidence_ids)
        self.accounting["memory_writes"] += 1
        return entry_id

    def _record_memory_prior_failure(self, hypothesis: Hypothesis,
                                     entry_id: str | None, *,
                                     evidence_ids: Sequence[str] = (),
                                     reason: str = "", rejected: bool = True) -> None:
        if self.memory is None or entry_id is None:
            return
        try:
            if rejected:
                self.memory.apply_new_evidence(
                    entry_id, validation_passed=False, evidence_ids=evidence_ids,
                    reason=reason or "prior prediction failed on new external evidence",
                    contradiction={"kind": "prior_prediction_failed",
                                   "spec_fingerprint": hypothesis.fingerprint()})
            self.accounting["memory_writes"] += 1
        except Exception:
            pass

    def _serialize_target_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(result)
        relation = out.get("relation")
        if isinstance(relation, Hypothesis):
            out["relation"] = relation.to_dict()
        prior_hyp = out.get("prior_hypothesis")
        if isinstance(prior_hyp, Hypothesis):
            out["prior_hypothesis"] = prior_hyp.to_dict(include_metadata=False)
        if out.get("competing"):
            out["competing"] = [
                h.to_dict(include_metadata=False) if isinstance(h, Hypothesis) else h
                for h in out["competing"]]
        return _json_safe(out)

    def _store_rejected_competitors(self, title: str,
                                    competitors: Sequence[Hypothesis],
                                    final: Hypothesis | None,
                                    evidence_ids: Sequence[str]) -> None:
        stored = 0
        for comp in competitors:
            if final is not None and comp.fingerprint() == final.fingerprint():
                continue
            item = {
                "target": final.output if final is not None else comp.output,
                "hypothesis": comp.to_dict(include_metadata=False),
                "expression": comp.expression(),
                "reason": title,
            }
            if not any(r.get("hypothesis", {}).get("hypothesis_id") ==
                       comp.hypothesis_id for r in self.rejected_explanations):
                self.rejected_explanations.append(item)
            if self.memory is not None and stored < 2:
                entry = self.memory.propose(
                    comp, environment=self._environment, provenance="rejected_competitor",
                    evidence_ids=evidence_ids, status="PROPOSED")
                self.memory.reject(entry["entry_id"], reason=title,
                                   evidence_ids=evidence_ids)
                self.accounting["memory_writes"] += 1
                stored += 1
            if stored >= 2 and self.memory is not None:
                break

    # ------------------------------------------------------------------
    # Categorical investigation
    # ------------------------------------------------------------------
    def _categorical_data(self, target: str, names: Sequence[str],
                          prior_observations: Sequence[Observation]
                          ) -> tuple[np.ndarray | None, np.ndarray | None, list[Observation]]:
        obs_list = [o for o in self.evidence.observations
                    if target not in o.intervention and target in o.variables]
        obs_list.extend([o for o in prior_observations
                         if target not in o.intervention and target in o.variables])
        if not obs_list:
            return None, None, []
        rows = np.asarray([[int(o.variables[name]) for name in names] for o in obs_list],
                          dtype=np.int64)
        y = np.asarray([int(o.variables[target]) for o in obs_list], dtype=np.int64)
        return rows, y, obs_list

    def _categorical_pool(self, names: Sequence[str], target: str,
                          seed: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
        others = [v for v in names if v != target]
        actions: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(action: dict[str, int]) -> None:
            key = action_key(action)
            if key not in seen:
                seen.add(key)
                actions.append(action)

        base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(others)}
        for ia in range(len(others)):
            for ib in range(ia + 1, len(others)):
                a, b = others[ia], others[ib]
                for va in range(4):
                    for vb in range(4):
                        action = dict(base)
                        action[a] = va; action[b] = vb
                        add(action)
        rng = np.random.default_rng([int(seed), 44, 501])
        for _ in range(64):
            action = {name: int(rng.integers(0, 4)) for name in others}
            add(action)
        pool_map = {name: np.asarray([a[name] for a in actions], dtype=np.int64)
                    for name in others}
        return actions, pool_map

    def _categorical_behavior_signature(self, hypothesis: Hypothesis) -> str:
        """Exact canonical semantic signature over public domain (<=2 variables)."""
        cache_key = hypothesis.fingerprint()
        cached = self._behavior_cache.get(cache_key)
        if cached is not None:
            return cached
        vars_all = [str(v) for v in dict.fromkeys(hypothesis.input_vars)]
        if not vars_all:
            pred = hypothesis.predict_mapping({})
            sig = json.dumps({"vars": [], "table": [int(pred)]}, sort_keys=True,
                             separators=(",", ":"))
            self._behavior_cache[cache_key] = sig
            return sig

        def sig_json(payload: Any) -> str:
            return json.dumps(payload, sort_keys=True, separators=(",", ":"))

        def table_for(variables: Sequence[str]) -> list[int]:
            if len(variables) == 1:
                mapping = {variables[0]: np.arange(4, dtype=np.int64)}
                return [int(v) for v in hypothesis.predict_batch(mapping)]
            if len(variables) == 2:
                a = np.repeat(np.arange(4, dtype=np.int64), 4)
                b = np.tile(np.arange(4, dtype=np.int64), 4)
                mapping = {variables[0]: a, variables[1]: b}
                return [int(v) for v in hypothesis.predict_batch(mapping)]
            raise ValueError("categorical hypotheses use at most two input variables")

        vars_sorted = sorted(vars_all)
        table = table_for(vars_sorted)
        # Drop variables the relation does not actually depend on for canonical identity.
        if len(vars_sorted) == 2:
            arr = np.asarray(table, dtype=np.int64).reshape(4, 4)
            depends_first = bool(np.any(arr != arr[0:1, :]))
            depends_second = bool(np.any(arr != arr[:, 0:1]))
            if not depends_first and not depends_second:
                sig = sig_json({"vars": [], "table": [int(arr[0, 0])]})
                self._behavior_cache[cache_key] = sig
                return sig
            if not depends_first:
                sig = sig_json({"vars": [vars_sorted[1]],
                                "table": [int(x) for x in arr[0, :].tolist()]})
                self._behavior_cache[cache_key] = sig
                return sig
            if not depends_second:
                sig = sig_json({"vars": [vars_sorted[0]],
                                "table": [int(x) for x in arr[:, 0].tolist()]})
                self._behavior_cache[cache_key] = sig
                return sig
        sig = sig_json({"vars": vars_sorted, "table": table})
        self._behavior_cache[cache_key] = sig
        return sig

    def _dedupe_categorical_semantics(
        self, candidates: Sequence[Hypothesis]
    ) -> list[Hypothesis]:
        by_signature: dict[str, Hypothesis] = {}
        for hyp in candidates:
            sig = self._categorical_behavior_signature(hyp)
            current = by_signature.get(sig)
            if current is None or (int(hyp.complexity or 0) <
                                   int(current.complexity or 0)):
                by_signature[sig] = hyp
        reps = list(by_signature.values())
        reps.sort(key=lambda h: (int(h.complexity or 0),
                                 json.dumps(h.canonical_spec(), sort_keys=True)))
        return reps

    def _prevalidate_categorical_priors(
        self, client, desc: EnvironmentDescription,
        priors: list[tuple[Hypothesis, str | None, str]],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Use related prior structure to validate a target before full screening.

        This is the main experiment-saving reuse mechanism: a validated prior needs only a
        few target-specific external probes, and screening for *other* variables still
        runs to preserve open-ended completeness (the system is never told how many
        relationships exist).
        """
        names = desc.variable_names()
        initial_obs = [o for o in self.evidence.observations
                       if o.source == "external" and not o.intervention]
        if len(initial_obs) < 8:
            return {}
        prevalidated: dict[str, Any] = {}
        used_targets: set[str] = set()
        for prior, entry_id, source in priors:
            target = prior.output
            if target not in names or target in used_targets:
                continue
            X, y, _ = self._categorical_data(target, names, [])
            if X is None or len(y) < 4:
                continue
            evaluation = self._evaluate_prior_on_observations(prior, initial_obs)
            adapted = adapt_categorical_prior(prior, names, X, y)
            if not adapted:
                self._failed_prior_fingerprints.add(prior.fingerprint())
                self.rejected_explanations.append({
                    "target": target,
                    "hypothesis": prior.to_dict(include_metadata=False),
                    "reason": "pre-screening prior structure incompatible with initial data",
                    "prior_accuracy": evaluation.get("accuracy"),
                })
                self._record_memory_prior_failure(
                    prior, entry_id,
                    evidence_ids=[o.observation_id for o in initial_obs[:5]],
                    reason="pre-screening prior incompatible with initial data")
                continue
            # Prefer adapted candidates closest to the prior primitive vocabulary/parameters.
            def similarity(hyp: Hypothesis) -> tuple[int, str]:
                spec = hyp.canonical_spec()
                p_spec = prior.canonical_spec()
                same_template = int(spec.get("template") == p_spec.get("template"))
                same_prim = int(spec.get("primitive") == p_spec.get("primitive"))
                return (-(same_template + same_prim), json.dumps(spec, sort_keys=True))
            cand = sorted(adapted, key=similarity)[0]
            validation = self._validate(
                client, desc, cand, n_experiments=min(4, self.validation_experiments),
                rng=rng)
            if validation is None:
                continue
            report, val_obs = validation
            if report.get("passed"):
                stationarity = self._categorical_stationarity_check(
                    client, target, cand, report)
                if stationarity is not None:
                    self._failed_prior_fingerprints.add(prior.fingerprint())
                    self.rejected_explanations.append({
                        "target": target,
                        "hypothesis": prior.to_dict(include_metadata=False),
                        "adapted_candidate": cand.to_dict(include_metadata=False),
                        "reason": "nonstationary environment detected after prior "
                                  "validation"})
                    continue
                accepted = cand.with_metadata(
                    prior_adapted=True, prior_hypothesis_id=prior.hypothesis_id,
                    target_prevalidated_before_screening=True,
                    validation_evidence=report.get("evidence_ids", []))
                used_targets.add(target)
                prevalidated[target] = {
                    "relation": accepted, "validation": report,
                    "prior": prior, "prior_entry_id": entry_id,
                    "evaluation": evaluation,
                }
                self.relations.append(accepted)
                validation_ids = report.get("evidence_ids", [])
                self._record_memory_accept(
                    accepted, prior_entry_id=entry_id, prior_hypothesis=prior,
                    evidence_ids=validation_ids,
                    reason="prior-adapted categorical relation validated before screening")
                self._completed_targets[target] = self._serialize_target_result({
                    "target": target, "status": "VALIDATED",
                    "relation": accepted, "validation": report,
                    "prior_entry_id": entry_id, "prior_adapted": True,
                    "prior_hypothesis": prior, "rejected_priors": [],
                    "validation_failures": 0, "competing": [],
                    "candidate_count": len(adapted),
                })
                self._checkpoint_targets_done += 1
                self.trace["selected_experiment"] = {
                    "phase": "pre_screening_prior_validation",
                    "action": (report.get("rows") or [{}])[0].get("action", {}),
                    "policy": "related_prior_adaptation",
                }
                if report.get("rows"):
                    row = report["rows"][0]
                    self.trace["observed_result"] = {
                        "variables": {target: row.get("observed")},
                        "prediction": row.get("predicted"),
                        "observation_id": row.get("observation_id"),
                    }
                self.trace["evidence_update"] = _json_safe({
                    **dict(self.trace.get("evidence_update", {})),
                    "prevalidated_target": target,
                    "prior_adaptation_validation_experiments": len(val_obs),
                })
            else:
                self._failed_prior_fingerprints.add(prior.fingerprint())
                self.rejected_explanations.append({
                    "target": target,
                    "hypothesis": prior.to_dict(include_metadata=False),
                    "adapted_candidate": cand.to_dict(include_metadata=False),
                    "reason": "pre-screening adapted prior failed independent validation",
                })
                self._record_memory_prior_failure(
                    prior, entry_id, evidence_ids=report.get("evidence_ids", []),
                    reason="pre-screening adapted prior failed independent validation")
        self._prevalidated_targets = prevalidated
        return prevalidated

    def _categorical_screening(self, client, desc: EnvironmentDescription,
                               evidence: EvidenceStore,
                               exclude: set[str] | None = None) -> dict[str, Any]:
        names = desc.variable_names()
        base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(names)}
        screened: dict[str, Any] = {}
        for target in names:
            if exclude and target in exclude:
                continue
            action = {k: v for k, v in base.items() if k != target}
            values: list[Any] = []
            exogenous = False
            obs_ids: list[str] = []
            repeats = 0
            for attempt in range(2):
                obs = self._experiment_main(client, action, reason="endogenous_screen")
                obs_ids.append(obs.observation_id)
                values.append(obs.variables[target])
                repeats += 1
                if len(values) >= 2 and any(v != values[0] for v in values):
                    exogenous = True
                    break
            if not exogenous:
                obs = self._experiment_main(client, action, reason="endogenous_screen")
                obs_ids.append(obs.observation_id)
                values.append(obs.variables[target]); repeats += 1
                if any(v != values[0] for v in values):
                    exogenous = True
            if not exogenous:
                obs = self._experiment_main(client, action, reason="endogenous_screen")
                obs_ids.append(obs.observation_id)
                values.append(obs.variables[target]); repeats += 1
                if any(v != values[0] for v in values):
                    exogenous = True
            screened[target] = {
                "deterministic_under_full_control": bool(not exogenous),
                "exogenous_or_nondeterministic": bool(exogenous),
                "repeats": int(repeats),
                "values": values,
                "evidence_ids": obs_ids,
                "screen_action": action,
            }
        return screened

    def _stochastic_dependence_screen(self, client, desc: EnvironmentDescription,
                                      names: Sequence[str], seed: int
                                      ) -> dict[str, Any] | None:
        observations = [o for o in self.evidence.observations
                        if len(o.intervention) == 0]
        if len(observations) < 8:
            observations = list(self.evidence.observations)
        if len(observations) < 8:
            return None
        matrix = np.asarray([[int(o.variables[n]) for n in names] for o in observations],
                            dtype=np.int64)
        best_pair: tuple[str, str, float, float] | None = None
        for ti, target in enumerate(names):
            for xi, other in enumerate(names):
                if ti == xi:
                    continue
                chi = _chi_square_independence(matrix[:, ti], matrix[:, xi])
                mi = _mutual_information_bits(matrix[:, ti], matrix[:, xi])
                score = float(chi + 4.0 * mi)
                if best_pair is None or score > best_pair[3]:
                    best_pair = (target, other, chi, score)
        if best_pair is None:
            return None
        first_target, first_other, chi, score = best_pair
        if chi < 18.0 and score < 30.0:
            return None
        # Direction is not identifiable from passive dependence alone: test both
        # directions of the top suspect pair with repeated controlled interventions.
        trials_per_value = 8
        for target, other in ((first_target, first_other),
                              (first_other, first_target)):
            base = {name: 0 for name in names if name not in (target,)}
            samples: dict[int, list[int]] = {v: [] for v in range(4)}
            for value in range(4):
                action = dict(base)
                action[other] = value
                for _ in range(trials_per_value):
                    if self._remaining_budget() <= 0:
                        break
                    obs = self._experiment_main(
                        client, action, reason="stochastic_dependence_test")
                    samples[value].append(int(obs.variables[target]))
            xs: list[int] = []; ys: list[int] = []
            for value, vals in samples.items():
                xs.extend([value] * len(vals)); ys.extend(vals)
            confirm_chi = _chi_square_independence(np.asarray(xs), np.asarray(ys)) \
                if xs else 0.0
            if confirm_chi >= 27.9:
                result = {
                    "suspect_target": target, "suspect_input": other,
                    "initial_chi_square": float(chi),
                    "interventional_chi_square": float(confirm_chi),
                    "samples_per_input_value": trials_per_value,
                    "dependent_distribution": True,
                    "deterministic": False,
                }
                self.trace["evidence_update"].setdefault("stochastic_screen", result)
                return result
        return None

    def _validate_no_relation(self, client, desc: EnvironmentDescription,
                              seed: int) -> dict[str, Any] | None:
        remaining = self._remaining_budget()
        if remaining < 2:
            return None
        state = client.public_state()
        scenario_seed = int(state.get("scenario_seed", 0))
        sampling = (scenario_seed * 1009 + 7919 + 17) % (2**31 - 1)
        from seedcode.meshconcept.m4.environments.isolation import (
            IsolatedEnvironmentClient,
        )
        names = desc.variable_names()
        budget = min(64, remaining)
        if str(desc.environment).startswith("m51_adv_"):
            from seedcode.meshconcept.m51.adversarial_client import (
                make_adversarial_client,
            )
            fresh = make_adversarial_client(
                desc.environment, scenario_seed=scenario_seed,
                sampling_seed=sampling, max_experiments=budget)
        else:
            fresh = IsolatedEnvironmentClient(
                environment=desc.environment, scenario_seed=scenario_seed,
                sampling_seed=sampling, max_experiments=budget)
        rows = []
        passed = True
        try:
            fresh.describe(); fresh.reset()
            for idx, target in enumerate(names):
                base = {name: int((i * 3 + 1) % 4) for i, name in enumerate(names)
                        if name != target}
                repeated: list[int] = []
                attempts = 0
                while len(repeated) < 6 and attempts < 6 and \
                        fresh.experiments_used < budget:
                    attempts += 1
                    obs = fresh.experiment(base)
                    repeated.append(int(obs.variables[target]))
                    if len(set(repeated)) > 1:
                        break
                varied = len(set(repeated)) > 1
                if not varied and fresh.experiments_used < budget:
                    # Try a second controlled background before concluding a variable
                    # is deterministically constant under all full-control actions.
                    alt = {name: int((i + 2) % 4) for i, name in enumerate(names)
                           if name != target}
                    for _ in range(3):
                        if fresh.experiments_used >= budget:
                            break
                        obs = fresh.experiment(alt)
                        repeated.append(int(obs.variables[target]))
                    varied = len(set(repeated)) > 1
                rows.append({"target": target, "repeated_values": repeated,
                             "varied_under_identical_intervention": bool(varied)})
                if not varied:
                    passed = False
                    break
        finally:
            fresh.close()
        used = fresh.experiments_used
        report = {
            "hypothesis_id": "no_relationship",
            "output": "*", "kind": "categorical", "n_actions": int(used),
            "n_mismatches": 0 if passed else 1, "accuracy": 1.0 if passed else 0.0,
            "max_abs_error": 0.0 if passed else 1.0, "rmse": 0.0,
            "passed": bool(passed),
            "method": "fresh_instance_exogenous_nondeterminism_replication",
            "independent_environment_instance": True,
            "validation_sampling_seed": int(sampling),
            "rows": rows,
            "evidence_ids": [],
        }
        self.total_experiments += used
        self.validation_experiments_used += used
        self.accounting["experiments_validation"] += used
        self.accounting["validation_checks"] += 1
        self.validation_reports.append(copy.deepcopy(report))
        self.trace["independent_validation"].append(copy.deepcopy(report))
        return report

    def _discover_categorical_target(
        self, client, desc: EnvironmentDescription, target: str,
        prior_observations: Sequence[Observation], priors: list[tuple[Hypothesis, str | None, str]],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        names = desc.variable_names()
        X, y, data_obs = self._categorical_data(target, names, prior_observations)
        if X is None or y is None or len(y) == 0:
            return {"target": target, "status": "INCONCLUSIVE_NO_DATA",
                    "relation": None, "validation": None}
        screening_info = self._screening_state.get("screened", {}).get(target)
        is_endogenous, exog_check = self._verify_categorical_endogenous(
            client, target, screening_info)
        if not is_endogenous:
            unident = self._categorical_stochastic_target_test(
                client, target, names, require_nondeterminism=True)
            self.trace["evidence_update"] = _json_safe({
                **dict(self.trace.get("evidence_update", {})),
                "exogenous_verification": exog_check,
                "latent_stochastic_test": unident,
            })
            if unident is not None:
                return {"target": target, "status": "UNIDENTIFIABLE_STOCHASTIC",
                        "relation": None, "validation": unident,
                        "rejected_priors": [], "validation_failures": 0,
                        "competing": [], "candidate_count": 0}
            return {"target": target, "status": "NO_RELATIONSHIP_NO_EFFECT",
                    "substatus": "EXOGENOUS_AFTER_VERIFICATION",
                    "relation": None, "validation": None,
                    "rejected_priors": [], "validation_failures": 0,
                    "competing": [], "candidate_count": 0}
        X, y, data_obs = self._categorical_data(target, names, prior_observations)
        target_history: list[dict[str, Any]] = []
        tried_keys: set[str] = set()
        if screening_info:
            target_history.append({
                "action": dict(screening_info.get("screen_action", {})),
                "observation_id": (screening_info.get("evidence_ids") or [None])[0],
                "observed": (screening_info.get("values") or [None])[0],
            })
        validation_failures = 0
        candidate_snapshot_taken = False
        stochastic_target_checked = False
        rejected_priors: list[dict[str, Any]] = []
        fallback_attempts = 0
        last_selected: dict[str, Any] = {}
        last_observed: dict[str, Any] = {}
        candidate_count_before = 0
        candidate_count_after = 0
        final_hypothesis: Hypothesis | None = None

        # ---- prior-guided reuse / adaptation -----------------------------
        target_priors = [(h, eid, src) for (h, eid, src) in priors
                         if h.output == target and
                         h.fingerprint() not in self._failed_prior_fingerprints]
        for prior, entry_id, source in target_priors:
            evaluation = self._evaluate_prior_on_observations(
                prior, [o for o in self.evidence.observations
                        if target not in o.intervention])
            adapted = adapt_categorical_prior(prior, names, X, y)
            if adapted:
                cand = adapted[0]
                validation = self._validate(
                    client, desc, cand, exclude_keys=tried_keys,
                    n_experiments=min(4, self.validation_experiments), rng=rng)
                if validation is not None:
                    report, val_obs = validation
                    if report.get("passed"):
                        stationarity = self._categorical_stationarity_check(
                            client, target, cand, report)
                        if stationarity is not None:
                            return {"target": target,
                                    "status": "CHANGING_CONDITIONS",
                                    "relation": None, "validation": stationarity,
                                    "rejected_priors": rejected_priors,
                                    "validation_failures": validation_failures,
                                    "competing": [], "candidate_count": len(adapted)}
                        final_hypothesis = cand
                        final_hypothesis = final_hypothesis.with_metadata(
                            prior_adapted=True, prior_hypothesis_id=prior.hypothesis_id,
                            validation_evidence=report.get("evidence_ids", []))
                        self.trace["selected_experiment"] = {
                            "phase": "prior_adaptation_validation",
                            "action": report.get("rows", [{}])[0].get("action", {}),
                            "policy": "related_prior_adaptation",
                        }
                        if report.get("rows"):
                            last_observed = report["rows"][0]
                        return {
                            "target": target, "status": "VALIDATED",
                            "relation": final_hypothesis, "validation": report,
                            "prior_entry_id": entry_id,
                            "prior_adapted": True,
                            "prior_hypothesis": prior,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": len(adapted),
                        }
                    validation_failures += 1
                    # Add mismatching external validation data for the general search.
                    for obs in val_obs:
                        if target not in obs.intervention:
                            target_history.append({"action": dict(obs.intervention),
                                                   "observation_id": obs.observation_id,
                                                   "observed": obs.variables[target]})
                    # If validation mismatches on a defined action, check for drift.
                    for row in report.get("rows", []):
                        if not row.get("correct"):
                            rejected_priors.append({
                                "hypothesis": prior.to_dict(include_metadata=False),
                                "adapted_candidate": cand.to_dict(include_metadata=False),
                                "reason": "adapted prior failed independent validation",
                                "predicted": row.get("predicted"),
                                "observed": row.get("observed"),
                            })
                            self._record_memory_prior_failure(
                                prior, entry_id, evidence_ids=report.get("evidence_ids", []),
                                reason="adapted from prior failed independent validation")
                            break
                    X, y, data_obs = self._categorical_data(
                        target, names, prior_observations)
            else:
                rejected_priors.append({
                    "hypothesis": prior.to_dict(include_metadata=False),
                    "reason": "prior structure could not explain current external data",
                    "prior_accuracy": evaluation.get("accuracy"),
                })
                self._record_memory_prior_failure(
                    prior, entry_id,
                    evidence_ids=[o.observation_id for o in data_obs[:5]],
                    reason="prior structure incompatible with current external data")

        # ---- active in-language search ----------------------------------
        pool, pool_map = self._categorical_pool(names, target, int(rng.integers(1, 2**31)))
        while True:
            try:
                self._check_budget()
            except BudgetStop:
                return {"target": target, "status": "INCONCLUSIVE_BUDGET",
                        "relation": None, "validation": None,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": 0}
            # If we added prior observations and they conflict with current evidence,
            # discard them once and retry with current external evidence only.
            X, y, data_obs = self._categorical_data(target, names, prior_observations)
            if X is None:
                return {"target": target, "status": "INCONCLUSIVE_NO_DATA",
                        "relation": None, "validation": None,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": 0}
            candidates = generate_categorical_candidates(
                names, X, y, target, max_candidates=6000)
            self.accounting["hypothesis_generations"] += 1
            self.accounting["hypotheses_generated"] += len(candidates)
            if not candidates and prior_observations and not self._prior_observations_discarded:
                self._prior_observations_discarded = True
                prior_observations = []
                self.trace.setdefault("evidence_update", {})[
                    "prior_observations_discarded"] = (
                    "prior experimental observations conflicted with current evidence; "
                    "discarded as negative transfer")
                continue
            candidate_count_after = len(candidates)
            if not candidate_snapshot_taken and candidates:
                candidate_snapshot_taken = True
                self.trace["competing_hypotheses"] = [
                    {"hypothesis_id": h.hypothesis_id,
                     "expression": h.expression(), "complexity": int(h.complexity or 0),
                     "spec": h.canonical_spec()}
                    for h in candidates[:4]
                ]
            if not candidates:
                # Could be an unidentifiable latent-stochastic target, a representation
                # boundary, a regime change, or insufficient support for a branch.
                if not stochastic_target_checked:
                    stochastic_target_checked = True
                    unident = self._categorical_unidentifiable_check(
                        client, target, names, rng)
                    if unident is not None:
                        return {"target": target,
                                "status": "UNIDENTIFIABLE_STOCHASTIC",
                                "relation": None, "validation": unident,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": 0}
                conflict = self._categorical_initial_vs_recent_conflict(
                    target, names, pool_map)
                if conflict is not None:
                    self.trace["independent_validation"].append(copy.deepcopy(conflict))
                    return {"target": target, "status": "CHANGING_CONDITIONS",
                            "relation": None, "validation": conflict,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": 0}
                change = self._categorical_regime_change_check(
                    client, target, target_history)
                if change is not None:
                    return {"target": target, "status": "CHANGING_CONDITIONS",
                            "relation": None, "validation": change,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": 0}
                if fallback_attempts >= 8:
                    conflict = self._categorical_initial_vs_recent_conflict(
                        target, names, pool_map)
                    change = conflict or self._categorical_regime_change_check(
                        client, target, target_history)
                    if change is not None:
                        if conflict is not None:
                            self.trace["independent_validation"].append(
                                copy.deepcopy(conflict))
                        return {"target": target, "status": "CHANGING_CONDITIONS",
                                "relation": None, "validation": change,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": 0}
                    self._store_rejected_competitors(
                        "no in-language hypothesis remained consistent with external "
                        "observations (search exhausted / outside language)",
                        [], None, [o.observation_id for o in data_obs[:5]])
                    return {"target": target,
                            "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                            "substatus": "SEARCH_EXHAUSTED",
                            "relation": None, "validation": None,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": 0}
                # Fallback coverage/random query until new observations support a branch.
                available = [a for a in pool if action_key(a) not in tried_keys]
                if not available:
                    available = [a for a in pool]
                idx = int(rng.integers(0, len(available)))
                action = available[idx]
                obs = self._experiment_main(client, action, reason="coverage_fallback")
                tried_keys.add(action_key(action)); fallback_attempts += 1
                target_history.append({"action": dict(action),
                                       "observation_id": obs.observation_id,
                                       "observed": obs.variables[target]})
                last_selected = {"phase": "fallback_coverage", "action": action,
                                 "policy": "coverage"}
                last_observed = obs.to_dict()
                self.trace["selected_experiment"] = last_selected
                self.trace["observed_result"] = last_observed
                self.trace["evidence_update"] = {
                    "phase": "coverage_fallback",
                    "external_observation_id": obs.observation_id,
                    "external_observations_total": int(self.evidence.external_count()),
                    "fallback_attempt": int(fallback_attempts),
                }
                self.evidence.record_update(
                    "coverage_fallback_observed", observation_ids=[obs.observation_id],
                    detail={"target": target, "action": action})
                continue

            represented = self._dedupe_categorical_semantics(candidates)
            candidate_count_before = len(candidates)
            # Behaviourally unique equivalence class -> independent validation.
            if len(represented) <= 1:
                candidate = represented[0] if represented else candidates[0]
                validation = self._validate(client, desc, candidate,
                                            exclude_keys=tried_keys, rng=rng)
                if validation is not None:
                    report, val_obs = validation
                    self.trace["independent_validation"] = self.trace.get(
                        "independent_validation", [])
                    if report.get("passed"):
                        stationarity = self._categorical_stationarity_check(
                            client, target, candidate, report)
                        if stationarity is not None:
                            return {"target": target,
                                    "status": "CHANGING_CONDITIONS",
                                    "relation": None, "validation": stationarity,
                                    "rejected_priors": rejected_priors,
                                    "validation_failures": validation_failures,
                                    "competing": [], "candidate_count": len(candidates)}
                        nondeterminism = self._categorical_nondeterminism_check(
                            client, target, names, candidate)
                        if nondeterminism is not None:
                            return {"target": target,
                                    "status": "UNIDENTIFIABLE_STOCHASTIC",
                                    "relation": None, "validation": nondeterminism,
                                    "rejected_priors": rejected_priors,
                                    "validation_failures": validation_failures,
                                    "competing": [], "candidate_count": len(candidates)}
                        final_hypothesis = candidate
                        return {
                            "target": target, "status": "VALIDATED",
                            "relation": final_hypothesis, "validation": report,
                            "prior_entry_id": None, "prior_adapted": False,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [h for h in candidates[:4]
                                          if h.fingerprint() != candidate.fingerprint()],
                            "candidate_count": len(candidates),
                        }
                    validation_failures += 1
                    for obs in val_obs:
                        if target not in obs.intervention:
                            target_history.append({"action": dict(obs.intervention),
                                                   "observation_id": obs.observation_id,
                                                   "observed": obs.variables[target]})
                    change = self._categorical_regime_change_check(
                        client, target, target_history)
                    if change is not None:
                        return {"target": target, "status": "CHANGING_CONDITIONS",
                                "relation": None, "validation": change,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": len(candidates)}
                    if validation_failures >= 3:
                        return {"target": target,
                                "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                                "substatus": "VALIDATION_REPEATEDLY_REJECTED",
                                "relation": None, "validation": report,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": len(candidates)}
                    continue
                return {"target": target, "status": "INCONCLUSIVE_BUDGET",
                        "relation": None, "validation": None,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": len(candidates)}

            # Multiple competing behaviours: pick an informative experiment.
            available = [a for a in pool if action_key(a) not in tried_keys]
            if not available:
                available = pool
                tried_keys.clear()
            if self.policy == "random":
                action = available[int(rng.integers(0, len(available)))]
                selection_scores = {"random": float(rng.random())}
            else:
                weights = posterior_weights(represented,
                                            complexity_penalty=self.complexity_penalty)
                selection = select_action(
                    available, represented, self.policy,
                    history_actions=[item["action"] for item in target_history],
                    weights=weights,
                    variable_names=[v for v in names if v != target], rng=rng)
                action = selection.action
                selection_scores = selection.scores
            obs = self._experiment_main(client, action, reason="active_discovery")
            tried_keys.add(action_key(action))
            target_history.append({"action": dict(action),
                                   "observation_id": obs.observation_id,
                                   "observed": obs.variables[target]})
            last_selected = {"phase": "active_discovery", "action": action,
                             "policy": self.policy, "scores": selection_scores}
            last_observed = obs.to_dict()
            # External evidence update bookkeeping.
            self.trace["selected_experiment"] = last_selected
            self.trace["observed_result"] = last_observed
            self.trace["evidence_update"] = {
                "candidates_before": int(candidate_count_before),
                "candidates_after_generation": int(candidate_count_after),
                "behaviour_classes_before": int(len(represented)),
                "external_observation_id": obs.observation_id,
                "external_observations_total": int(self.evidence.external_count()),
            }
            self.evidence.record_update(
                "external_experiment_observed",
                observation_ids=[obs.observation_id],
                detail={"target": target, "action": action})

    def _verify_categorical_endogenous(
        self, client, target: str, screening_info: Mapping[str, Any] | None
    ) -> tuple[bool, dict[str, Any] | None]:
        """Guard against a rare 4-repeat collision on an exogenous variable."""
        if not screening_info:
            return True, None
        action = dict(screening_info.get("screen_action", {}))
        if not action:
            return True, None
        baseline = (screening_info.get("values") or [None])[0]
        try:
            for _ in range(2):
                if self._remaining_budget() <= 0:
                    break
                obs = self._experiment_main(client, action,
                                            reason="endogenous_verification")
                if int(obs.variables[target]) != int(baseline):
                    return False, {
                        "exogenous_verification": True,
                        "screen_action": action,
                        "screen_value": baseline,
                        "later_value": int(obs.variables[target]),
                        "later_observation_id": obs.observation_id,
                        "passed": True,
                    }
        except BudgetStop:
            return True, None
        return True, None

    def _categorical_stationarity_check(
        self, client, target: str, hypothesis: Hypothesis,
        report: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Check first-pass acceptance against current external environment state."""
        rows = list(report.get("rows", []) or [])
        for row in rows[:2]:
            action = dict(row.get("action", {}) or {})
            if not action or target in action:
                continue
            if self._remaining_budget() <= 0:
                return None
            try:
                obs = self._experiment_main(client, action,
                                            reason="post_validation_stationarity")
            except BudgetStop:
                return None
            predicted = hypothesis.predict_mapping(obs.variables)
            observed = obs.variables[target]
            if int(predicted) != int(observed):
                change_report = {
                    "regime_change_detected": True,
                    "method": "post_validation_current_environment_mismatch",
                    "action": action,
                    "predicted": predicted,
                    "observed": observed,
                    "observation_id": obs.observation_id,
                    "passed": True,
                }
                self.trace["independent_validation"].append(copy.deepcopy(change_report))
                return change_report
        return None

    def _categorical_stochastic_target_test(
        self, client, target: str, names: Sequence[str], *,
        require_nondeterminism: bool = False
    ) -> dict[str, Any] | None:
        """Test whether a target's output distribution depends on a candidate input.

        Used only for variables that already showed nondeterminism under repeated
        identical controlled action (or for the global stochastic screen).  A
        deterministic outside-language target returns nondeterminism=False and is not
        mislabeled as unidentifiable.
        """
        initial = [o for o in self.evidence.observations
                   if target not in o.intervention and target in o.variables]
        if len(initial) < 6:
            return None
        y = np.asarray([int(o.variables[target]) for o in initial], dtype=np.int64)
        best = None
        for other in names:
            if other == target:
                continue
            x = np.asarray([int(o.variables[other]) for o in initial], dtype=np.int64)
            chi = _chi_square_independence(x, y)
            if best is None or chi > best[0]:
                best = (chi, other)
        if best is None:
            return None
        partner = best[1]
        base = {name: int((i * 2 + 1) % 4) for i, name in enumerate(names)
                if name not in (target,)}
        samples: dict[int, list[int]] = {v: [] for v in range(4)}
        any_variation = False
        for value in range(4):
            action = dict(base); action[partner] = value
            for _ in range(8):
                if self._remaining_budget() <= 0:
                    break
                obs = self._experiment_main(
                    client, action, reason="stochastic_target_test")
                samples[value].append(int(obs.variables[target]))
            if len(set(samples[value])) > 1:
                any_variation = True
        xs: list[int] = []; ys: list[int] = []
        for value, vals in samples.items():
            xs.extend([value] * len(vals)); ys.extend(vals)
        chi_confirm = _chi_square_independence(np.asarray(xs), np.asarray(ys)) \
            if xs else 0.0
        dependent = bool(chi_confirm >= 24.0)
        if require_nondeterminism and not any_variation:
            return None
        if dependent and (any_variation or not require_nondeterminism):
            report = {
                "unidentifiable_nondeterminism_detected": bool(any_variation),
                "target": target, "partner_input": partner,
                "initial_chi_square_dependence": float(best[0]),
                "interventional_chi_square_dependence": float(chi_confirm),
                "sample_outputs_by_partner_value": {
                    str(k): v for k, v in samples.items()},
                "deterministic": not any_variation,
                "passed": True,
            }
            self.trace["independent_validation"].append(copy.deepcopy(report))
            return report
        return None

    def _categorical_unidentifiable_check(
        self, client, target: str, names: Sequence[str], rng: np.random.Generator
    ) -> dict[str, Any] | None:
        """Differentiate latent-stochastic targets from deterministic outside-language."""
        return self._categorical_stochastic_target_test(
            client, target, names, require_nondeterminism=True)

    def _categorical_nondeterminism_check(
        self, client, target: str, names: Sequence[str], hypothesis: Hypothesis
    ) -> dict[str, Any] | None:
        """Detect latent nondeterminism by repeating identical interventions.

        A candidate can pass a small independent validation set by chance in a
        latent-relation environment whose two relation sets differ on only one
        input value.  Repeating identical controlled actions is a public,
        hidden-free test: identical inputs with different target outputs prove
        the target is not a deterministic function of the observed variables.
        """
        input_vars = [str(v) for v in (getattr(hypothesis, "input_vars", []) or [])]
        if not input_vars:
            input_vars = [str(v) for v in names if str(v) != str(target)]
        base = {str(name): int((index * 2 + 1) % 4)
                for index, name in enumerate(names) if str(name) != str(target)}
        tested: set[tuple[tuple[str, int], ...]] = set()
        for variable in input_vars[:2]:
            for value in range(4):
                action = dict(base)
                action[variable] = int(value)
                key = tuple(sorted(action.items()))
                if key in tested:
                    continue
                tested.add(key)
                outputs: list[int] = []
                for _ in range(3):
                    if self._remaining_budget() <= 0:
                        return None
                    try:
                        obs = self._experiment_main(
                            client, action, reason="nondeterminism_check")
                    except BudgetStop:
                        return None
                    outputs.append(int(obs.variables[target]))
                if len(set(outputs)) > 1:
                    report = {
                        "unidentifiable_nondeterminism_detected": True,
                        "method": "repeated_identical_intervention",
                        "target": target,
                        "action": action,
                        "observed_values": outputs,
                        "passed": True,
                    }
                    self.trace["independent_validation"].append(
                        copy.deepcopy(report))
                    return report
        return None

    def _categorical_initial_vs_recent_conflict(
        self, target: str, names: Sequence[str],
        pool_map: Mapping[str, np.ndarray]
    ) -> dict[str, Any] | None:
        initial_obs = [o for o in self.evidence.observations
                       if target not in o.intervention and target in o.variables
                       and o.step == 0 and not o.intervention]
        recent_obs = [o for o in self.evidence.observations
                      if target not in o.intervention and target in o.variables
                      and (bool(o.intervention) or o.step > 0)]
        if len(initial_obs) < 8 or len(recent_obs) < 3:
            return None
        def fit(obs_subset):
            rows = np.asarray([[int(o.variables[n]) for n in names]
                               for o in obs_subset], dtype=np.int64)
            y = np.asarray([int(o.variables[target]) for o in obs_subset], dtype=np.int64)
            return generate_categorical_candidates(names, rows, y, target,
                                                   max_candidates=200)
        init_cands = fit(initial_obs)
        recent_cands = fit(recent_obs)
        if not init_cands or not recent_cands:
            return None
        init_h = init_cands[0]
        recent_h = recent_cands[0]
        pred_init = init_h.predict_batch(pool_map)
        pred_recent = recent_h.predict_batch(pool_map)
        if np.array_equal(pred_init, pred_recent):
            return None
        # Confirm each regime-specific model contradicts the other period's data.
        recent_rows = np.asarray([int(o.variables[target]) for o in recent_obs])
        init_rows = np.asarray([int(o.variables[target]) for o in initial_obs])
        recent_map = {n: np.asarray([int(o.variables[n]) for o in recent_obs],
                                    dtype=np.int64) for n in names if n != target}
        init_map = {n: np.asarray([int(o.variables[n]) for o in initial_obs],
                                  dtype=np.int64) for n in names if n != target}
        init_mismatch = int(np.sum(init_h.predict_batch(recent_map) != recent_rows))
        recent_mismatch = int(np.sum(recent_h.predict_batch(init_map) != init_rows))
        if init_mismatch == 0 and recent_mismatch == 0:
            return None
        return {
            "regime_change_detected": True,
            "method": "initial_passive_vs_recent_interventional_conflict",
            "initial_candidate": init_h.expression(),
            "recent_candidate": recent_h.expression(),
            "initial_model_mismatches_on_recent": init_mismatch,
            "recent_model_mismatches_on_initial": recent_mismatch,
            "passed": True,
        }

    def _categorical_regime_change_check(self, client, target: str,
                                         target_history: Sequence[Mapping[str, Any]]
                                         ) -> dict[str, Any] | None:
        if not target_history:
            return None
        # Repeat the earliest recorded controlled action and compare its target value.
        first = target_history[0]
        action = dict(first.get("action", {}))
        if not action or target in action:
            return None
        try:
            if self._remaining_budget() <= 0:
                return None
            obs = self._experiment_main(client, action, reason="regime_change_check")
        except BudgetStop:
            return None
        if int(obs.variables[target]) != int(first.get("observed")):
            report = {
                "regime_change_detected": True,
                "action": action, "earlier_observed": first.get("observed"),
                "current_observed": obs.variables[target],
                "earlier_observation_id": first.get("observation_id"),
                "current_observation_id": obs.observation_id,
                "passed": True,
            }
            self.trace["independent_validation"].append(copy.deepcopy(report))
            return report
        return None

    def _investigate_categorical(self, client, desc: EnvironmentDescription) -> dict[str, Any]:
        started = time.perf_counter()
        if not self._resumed:
            initial = client.reset()
            self._initial_ids = []
            self.evidence.add_observations(initial)
            self._total_initial_observations = len(initial)
            self._record_prior_predictions(desc, initial)
            self._summarize_initial_observation(initial, desc)
            prior_observations = self._collect_prior_observations(desc)
            self._prior_observations = prior_observations
            rng = np.random.default_rng([
                self.rng_seed if self.rng_seed is not None else
                int(client.public_state().get("scenario_seed", 0)), 44, 77])
            priors = self._collect_priors_cached(desc)
            # Related-prior pre-validation can skip screening only for the validated
            # target(s); all other public variables are still screened.
            prevalidated = self._prevalidate_categorical_priors(
                client, desc, priors, rng)
            screened = self._categorical_screening(
                client, desc, self.evidence, exclude=set(prevalidated.keys()))
            candidate_targets = [t for t, info in screened.items()
                                 if info["deterministic_under_full_control"]
                                 and t not in self._completed_targets]
            exogenous_targets = [t for t, info in screened.items()
                                 if info["exogenous_or_nondeterministic"]]
            self._screening_state = {
                "screened": screened, "candidate_targets": candidate_targets,
                "exogenous_targets": exogenous_targets,
                "prevalidated_targets": sorted(prevalidated.keys()),
            }
            self._save_checkpoint(client, desc)
        else:
            prior_observations = self._prior_observations
            rng = np.random.default_rng([
                self.rng_seed if self.rng_seed is not None else
                int(client.public_state().get("scenario_seed", 0)), 44, 77])
            screened = self._screening_state.get("screened", {})
            candidate_targets = list(self._screening_state.get("candidate_targets", []))
            priors = self._collect_priors_cached(desc)
        names = desc.variable_names()
        # Exogenous target stochastic-dependence screening when no deterministic target
        # was found (detects unidentifiable latent-context environment).
        stochastic_result = None
        if not candidate_targets and not self.relations:
            stochastic_result = self._stochastic_dependence_screen(
                client, desc, names, int(rng.integers(1, 2**31)))
            if stochastic_result is not None:
                self._status = "UNIDENTIFIABLE_STOCHASTIC"
                self.trace["evidence_update"]["stochastic_screen"] = stochastic_result
                self._finalize_trace(status=self._status, target_statuses={
                    stochastic_result["suspect_target"]: self._status})
                return self._make_result(
                    status=self._status, started=started, desc=desc,
                    target_statuses={stochastic_result["suspect_target"]: self._status},
                    extra={"stochastic_screen": stochastic_result,
                           "identifiable": False})
            # No deterministic endogenous variable and no stochastic dependence:
            # confirm absence of relationship on a fresh instance and finish.
            relation_report = self._validate_no_relation(client, desc,
                                                         int(rng.integers(1, 2**31)))
            self._status = "NO_RELATIONSHIP"
            self._finalize_trace(status=self._status, target_statuses={
                t: "NO_RELATIONSHIP_NO_EFFECT" for t in names})
            return self._make_result(
                status=self._status, started=started, desc=desc,
                target_statuses={t: "NO_RELATIONSHIP_NO_EFFECT" for t in names},
                extra={"no_relation_validation": relation_report,
                       "identifiable": True, "relations_found": 0})

        target_statuses: dict[str, str] = {}
        for target, saved in self._completed_targets.items():
            target_statuses[target] = str(saved.get("status"))
            if saved.get("relation") is not None:
                rel = Hypothesis.from_dict(saved["relation"])
                if not any(existing.fingerprint() == rel.fingerprint()
                           for existing in self.relations):
                    self.relations.append(rel)
        for target in candidate_targets:
            if target in self._completed_targets:
                saved = self._completed_targets[target]
                target_statuses[target] = str(saved.get("status"))
                if saved.get("relation") is not None:
                    rel = Hypothesis.from_dict(saved["relation"])
                    if not any(existing.fingerprint() == rel.fingerprint()
                               for existing in self.relations):
                        self.relations.append(rel)
                continue
            result_target = self._discover_categorical_target(
                client, desc, target, prior_observations, priors, rng)
            target_statuses[target] = result_target["status"]
            relation = result_target.get("relation")
            if relation is not None:
                self.relations.append(relation)
                validation_ids = (result_target.get("validation") or {}).get(
                    "evidence_ids", [])
                self._record_memory_accept(
                    relation, prior_entry_id=result_target.get("prior_entry_id"),
                    prior_hypothesis=result_target.get("prior_hypothesis"),
                    evidence_ids=validation_ids,
                    reason="categorical relation validated on independent environment")
            if result_target.get("rejected_priors"):
                self.rejected_explanations.extend(result_target["rejected_priors"])
            if result_target.get("competing"):
                final = result_target.get("relation")
                self._store_rejected_competitors(
                    result_target.get("status", "competitor eliminated"),
                    result_target["competing"], final,
                    (result_target.get("validation") or {}).get("evidence_ids", []))
            self._completed_targets[target] = {
                "status": result_target["status"],
                "relation": relation.to_dict() if relation is not None else None,
                "validation": result_target.get("validation"),
                "target_status": self._serialize_target_result(result_target),
            }
            self._checkpoint_targets_done += 1
            self._save_checkpoint(client, desc)
            if self.stop_after_targets is not None and \
                    self._checkpoint_targets_done >= int(self.stop_after_targets):
                self._status = "IN_PROGRESS"
                self._finalize_trace(status=self._status, target_statuses=target_statuses)
                result = self._make_result(
                    status=self._status, started=started, desc=desc,
                    target_statuses=target_statuses,
                    extra={"checkpoint_id": self.checkpoint_id,
                           "resume_required": True})
                return result

        # Aggregate final status.
        non_valid = {t: s for t, s in target_statuses.items()
                     if s not in ("VALIDATED", "NO_RELATIONSHIP_NO_EFFECT")}
        if not self.relations and not any(
                s in ("CHANGING_CONDITIONS", "OUTSIDE_HYPOTHESIS_LANGUAGE")
                for s in non_valid.values()) and stochastic_result is None:
            # No deterministic target survived verification; check whether a
            # non-deterministic dependence exists (unidentifiable) or confirm absence.
            stochastic_result = self._stochastic_dependence_screen(
                client, desc, names, int(rng.integers(1, 2**31)))
            if stochastic_result is not None:
                target_statuses[stochastic_result["suspect_target"]] = (
                    "UNIDENTIFIABLE_STOCHASTIC")
                non_valid[stochastic_result["suspect_target"]] = (
                    "UNIDENTIFIABLE_STOCHASTIC")
                self.trace["evidence_update"]["stochastic_screen"] = stochastic_result
        if not self.relations and (stochastic_result is not None or any(
                "UNIDENTIFIABLE" in s for s in non_valid.values())):
            status = "UNIDENTIFIABLE_STOCHASTIC"
        elif not self.relations and any(s == "CHANGING_CONDITIONS"
                                        for s in non_valid.values()):
            status = "CHANGING_CONDITIONS"
        elif not self.relations and any(
                s == "OUTSIDE_HYPOTHESIS_LANGUAGE" for s in non_valid.values()):
            status = "OUTSIDE_HYPOTHESIS_LANGUAGE"
        elif not self.relations and not non_valid:
            relation_report = self._validate_no_relation(
                client, desc, int(rng.integers(1, 2**31)))
            status = "NO_RELATIONSHIP"
            self._status = status
            self._finalize_trace(status=status, target_statuses=target_statuses)
            return self._make_result(
                status=status, started=started, desc=desc,
                target_statuses=target_statuses,
                extra={"no_relation_validation": relation_report,
                       "identifiable": True, "relations_found": 0})
        elif self.relations and not non_valid:
            status = "VALIDATED"
        elif self.relations:
            status = "PARTIAL"
            if len(candidate_targets) == 1:
                status = next(iter(non_valid.values()))
        else:
            status = "INCONCLUSIVE"
        self._status = status
        self._finalize_trace(status=status, target_statuses=target_statuses)
        return self._make_result(status=status, started=started, desc=desc,
                                 target_statuses=target_statuses,
                                 extra={"identifiable": status == "VALIDATED",
                                        "stochastic_screen": stochastic_result})

    # ------------------------------------------------------------------
    # Continuous (numerical + minimal physics) investigation
    # ------------------------------------------------------------------
    def _continuous_data(self, output: str, input_names: Sequence[str],
                         prior_observations: Sequence[Observation]
                         ) -> tuple[np.ndarray | None, np.ndarray | None, list[Observation]]:
        if output in self._column_names:
            obs_list = [o for o in self.evidence.observations
                        if output in o.variables and
                        all(name in o.variables for name in input_names)]
            obs_list.extend([o for o in prior_observations
                             if output in o.variables and
                             all(name in o.variables for name in input_names)])
        else:
            obs_list = []
        if not obs_list:
            return None, None, []
        X = np.asarray([[float(o.variables[name]) for name in input_names]
                        for o in obs_list], dtype=np.float64)
        y = np.asarray([float(o.variables[output]) for o in obs_list], dtype=np.float64)
        return X, y, obs_list

    def _continuous_action_pool(self, input_names: Sequence[str], seed: int,
                                description: EnvironmentDescription
                                ) -> list[dict[str, Any]]:
        specs = {v["name"]: v for v in description.variables}
        bounds = []
        for name in input_names:
            lo, hi = specs[name].get("lower"), specs[name].get("upper")
            if lo is None or hi is None:
                lo, hi = -2.0, 2.0
            bounds.append((float(lo), float(hi)))
        rng = np.random.default_rng([int(seed), 44, 601])
        actions: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(action: dict[str, float]) -> None:
            key = action_key(action)
            if key not in seen:
                seen.add(key); actions.append(action)

        if input_names:
            for corner in (0, 1):
                add({name: (bounds[i][0] if corner == 0 else bounds[i][1])
                     for i, name in enumerate(input_names)})
            for _ in range(96):
                add({name: float(rng.uniform(bounds[i][0], bounds[i][1]))
                     for i, name in enumerate(input_names)})
            for idx in range(len(input_names)):
                for frac in (0.25, 0.5, 0.75):
                    action = {name: float(rng.uniform(bounds[i][0], bounds[i][1]))
                              for i, name in enumerate(input_names)}
                    action[input_names[idx]] = float(
                        bounds[idx][0] + frac * (bounds[idx][1] - bounds[idx][0]))
                    add(action)
        return actions

    def _select_competing_numeric(self, candidates: Sequence[Hypothesis],
                                  max_models: int = 10) -> list[Hypothesis]:
        if not candidates:
            return []
        chosen: list[Hypothesis] = []
        seen_keys: set[str] = set()
        seen_structures: set[tuple[str, tuple[str, ...]]] = set()
        # Best candidate per structural family first.
        for hyp in candidates:
            structure = (hyp.template, tuple(sorted(hyp.input_vars)))
            if structure in seen_structures:
                continue
            seen_structures.add(structure)
            chosen.append(hyp)
            seen_keys.add(hyp.canonical_key())
            if len(chosen) >= max_models:
                return chosen
        for hyp in candidates:
            if hyp.canonical_key() in seen_keys:
                continue
            chosen.append(hyp); seen_keys.add(hyp.canonical_key())
            if len(chosen) >= max_models:
                break
        return chosen

    def _continuous_repeat_check(self, client, input_names: Sequence[str],
                                 rng: np.random.Generator, reason: str = "stochastic_check",
                                 trials: int = 7) -> dict[str, Any] | None:
        """Run one identical controlled action repeatedly to detect nondeterminism."""
        if self._remaining_budget() < 2:
            return None
        specs = {name: float(rng.uniform(-1.0, 1.0)) for name in input_names}
        observations: list[Observation] = []
        try:
            for _ in range(max(2, int(trials))):
                if self._remaining_budget() <= 0:
                    break
                observations.append(self._experiment_main(client, specs, reason=reason))
        except BudgetStop:
            pass
        if len(observations) < 2:
            return None
        diffs = {}
        ranges = {}
        values_by_output: dict[str, list[float]] = {}
        for out in self._column_names:
            vals = [float(o.variables[out]) for o in observations if out in o.variables]
            if len(vals) >= 2:
                diffs[out] = max(vals) - min(vals)
                ranges[out] = max(vals) - min(vals)
                values_by_output[out] = vals
        return {"action": specs, "absolute_differences": diffs, "ranges": ranges,
                "values": values_by_output,
                "observation_ids": [o.observation_id for o in observations],
                "trials": len(observations)}

    def _continuous_regime_change_check(self, client, target_output: str,
                                        input_names: Sequence[str],
                                        target_history: Sequence[Mapping[str, Any]]
                                        ) -> dict[str, Any] | None:
        if not target_history or self._remaining_budget() <= 0:
            return None
        first = target_history[0]
        action = dict(first.get("action", {}))
        if not action or not set(input_names).issubset(action.keys()):
            return None
        try:
            obs = self._experiment_main(client, action, reason="regime_change_check")
        except BudgetStop:
            return None
        earlier = float(first.get("observed", 0.0))
        current = float(obs.variables.get(target_output, 0.0))
        if abs(current - earlier) > max(self.tolerance, 1e-4):
            report = {
                "regime_change_detected": True, "action": action,
                "earlier_observed": earlier, "current_observed": current,
                "earlier_observation_id": first.get("observation_id"),
                "current_observation_id": obs.observation_id, "passed": True,
            }
            self.trace["independent_validation"].append(copy.deepcopy(report))
            return report
        return None

    def _discover_continuous_output(
        self, client, desc: EnvironmentDescription, output: str,
        input_names: Sequence[str], prior_observations: Sequence[Observation],
        priors: list[tuple[Hypothesis, str | None, str]],
        rng: np.random.Generator, target_history: list[dict[str, Any]],
        tried_keys: set[str], stochastic_hint: bool = False,
        repeat_classification: str = "",
    ) -> dict[str, Any]:
        X, y, data_obs = self._continuous_data(output, input_names, prior_observations)
        if X is None or len(y) == 0:
            return {"target": output, "status": "INCONCLUSIVE_NO_DATA",
                    "relation": None, "validation": None}
        if repeat_classification == "deterministic_regime_change":
            initial_vals = self._screening_state.get("initial_repeat_check", {}).get(
                "values", {}).get(output, [])
            local_vals = self._screening_state.get(
                "local_repeat_check", {}).get("values", {}).get(output, [])
            report = {
                "regime_change_detected": True,
                "method": "identical_controlled_action_repeat_deterministic_step_change",
                "initial_repeat_values": initial_vals,
                "local_repeat_values": local_vals,
                "passed": True,
            }
            self.trace["independent_validation"].append(copy.deepcopy(report))
            return {"target": output, "status": "CHANGING_CONDITIONS",
                    "relation": None, "validation": report,
                    "rejected_priors": [], "validation_failures": 0,
                    "competing": [], "candidate_count": 0}
        y_var = float(np.var(y))
        y_scale = max(1.0, float(np.max(np.abs(y))) if len(y) else 1.0)
        if y_var < 1e-12:
            # Confirm no relation via diverse controlled points on main environment.
            actions = generate_validation_actions(
                desc, Hypothesis(spec={"kind": "numeric", "template": "constant",
                                       "output": output, "input_vars": [],
                                       "params": {"a": float(np.mean(y))}}),
                n_random=3, rng=rng)[:3]
            values = []
            for action in actions:
                obs = self._experiment_main(client, action, reason="constant_output_check")
                values.append(float(obs.variables[output]))
                target_history.append({"action": dict(action),
                                       "observation_id": obs.observation_id,
                                       "observed": obs.variables[output]})
            if max(values) - min(values) <= max(self.tolerance, 1e-6):
                return {"target": output, "status": "NO_RELATIONSHIP_NO_EFFECT",
                        "relation": None, "validation": None,
                        "rejected_priors": [], "validation_failures": 0,
                        "competing": [], "candidate_count": 0}
        rejected_priors: list[dict[str, Any]] = []
        validation_failures = 0
        candidate_snapshot_taken = False
        last_validation: dict[str, Any] | None = None
        # Prior-guided adaptation.
        target_priors = [(h, eid, src) for (h, eid, src) in priors if h.output == output]
        for prior, entry_id, source in target_priors:
            adapted = adapt_numeric_prior(prior, input_names, X, y)
            if adapted:
                cand = adapted[0]
                validation = self._validate(client, desc, cand, exclude_keys=tried_keys,
                                            n_experiments=min(4, self.validation_experiments),
                                            rng=rng)
                if validation is not None:
                    report, val_obs = validation
                    if report.get("passed"):
                        cand = cand.with_metadata(
                            prior_adapted=True, prior_hypothesis_id=prior.hypothesis_id,
                            validation_evidence=report.get("evidence_ids", []))
                        return {"target": output, "status": "VALIDATED",
                                "relation": cand, "validation": report,
                                "prior_entry_id": entry_id, "prior_adapted": True,
                                "prior_hypothesis": prior,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": len(adapted)}
                    validation_failures += 1
                    rejected_priors.append({
                        "hypothesis": prior.to_dict(include_metadata=False),
                        "adapted_candidate": cand.to_dict(include_metadata=False),
                        "reason": "adapted continuous prior failed independent validation",
                    })
                    self._record_memory_prior_failure(
                        prior, entry_id, evidence_ids=report.get("evidence_ids", []),
                        reason="adapted prior failed independent validation")
                    X, y, data_obs = self._continuous_data(
                        output, input_names, prior_observations)
            else:
                rejected_priors.append({
                    "hypothesis": prior.to_dict(include_metadata=False),
                    "reason": "prior structure could not be fit to current data",
                })
                self._record_memory_prior_failure(
                    prior, entry_id,
                    evidence_ids=[o.observation_id for o in data_obs[:5]],
                    reason="prior structure incompatible with current external data")

        pool = self._continuous_action_pool(input_names, int(rng.integers(1, 2**31)), desc)
        active_iterations = 0
        max_active = 28
        while True:
            try:
                self._check_budget()
            except BudgetStop:
                return {"target": output, "status": "INCONCLUSIVE_BUDGET",
                        "relation": None, "validation": last_validation,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": 0}
            X, y, data_obs = self._continuous_data(
                output, input_names, prior_observations)
            if X is None:
                return {"target": output, "status": "INCONCLUSIVE_NO_DATA",
                        "relation": None, "validation": last_validation,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": 0}
            candidates = generate_numeric_candidates(
                input_names, X, y, output, include_physics=(len(input_names) == 2),
                max_candidates=80)
            self.accounting["hypothesis_generations"] += 1
            self.accounting["hypotheses_generated"] += len(candidates)
            if stochastic_hint and candidates:
                best_mse_probe = float(candidates[0].metadata.get("train_mse",
                                                                   float("inf")))
                if best_mse_probe > max(2e-4 * y_var, 1e-4):
                    return {"target": output, "status": "UNIDENTIFIABLE",
                            "relation": None, "validation": None,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": len(candidates),
                            "repeat_check": self._screening_state.get(
                                "initial_repeat_check")}
            if not candidates:
                # Fallback random/coverage exploration.
                available = [a for a in pool if action_key(a) not in tried_keys]
                if not available:
                    available = pool
                action = available[int(rng.integers(0, len(available)))]
                obs = self._experiment_main(client, action, reason="coverage_fallback")
                tried_keys.add(action_key(action))
                target_history.append({"action": dict(action),
                                       "observation_id": obs.observation_id,
                                       "observed": obs.variables[output]})
                active_iterations += 1
                if active_iterations >= max_active:
                    return {"target": output,
                            "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                            "substatus": "NO_IN_LANGUAGE_FIT",
                            "relation": None, "validation": last_validation,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": 0}
                continue
            competing = self._select_competing_numeric(candidates, max_models=10)
            best = competing[0]
            if not candidate_snapshot_taken:
                candidate_snapshot_taken = True
                self.trace["competing_hypotheses"] = [
                    {"hypothesis_id": h.hypothesis_id, "expression": h.expression(),
                     "complexity": int(h.complexity or 0), "bic": h.metadata.get("bic"),
                     "train_mse": h.metadata.get("train_mse"),
                     "spec": h.canonical_spec()} for h in competing[:5]
                ]
            best_mse = float(best.metadata.get("train_mse", float("inf")))
            fit_good = best_mse <= max(1e-5, 2e-4 * y_var)
            if fit_good:
                validation = self._validate(client, desc, best, exclude_keys=tried_keys,
                                            rng=rng)
                if validation is not None:
                    report, val_obs = validation
                    last_validation = report
                    if report.get("passed"):
                        accepted = best.with_metadata(
                            validation_evidence=report.get("evidence_ids", []))
                        if accepted.template == "physics_friction":
                            accepted = accepted.with_metadata(
                                identified_parameters={
                                    "mass": accepted.spec["params"].get("m"),
                                    "mu_g_product": accepted.spec["params"].get("f"),
                                },
                                equivalence_class_note=(
                                    "mass and mu*g are identified; mu and g are "
                                    "individually unidentifiable from acceleration data "
                                    "and form an equivalence class at fixed mu*g"))
                        return {"target": output, "status": "VALIDATED",
                                "relation": accepted, "validation": report,
                                "prior_entry_id": None, "prior_adapted": False,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [h for h in competing[1:]
                                              if h.fingerprint() != accepted.fingerprint()],
                                "candidate_count": len(candidates)}
                    validation_failures += 1
                    for obs in val_obs:
                        target_history.append({"action": dict(obs.intervention),
                                               "observation_id": obs.observation_id,
                                               "observed": obs.variables[output]})
                    change = self._continuous_regime_change_check(
                        client, output, input_names, target_history)
                    if change is not None:
                        return {"target": output, "status": "CHANGING_CONDITIONS",
                                "relation": None, "validation": change,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": len(candidates)}
                    if validation_failures >= 3:
                        # Distinguish stochastic/unidentifiable from deterministic
                        # regime change and outside-language search exhaustion.
                        repeat_check = self._continuous_repeat_check(
                            client, input_names, rng, reason="unidentifiable_check",
                            trials=9)
                        variation = bool(stochastic_hint) or (
                            repeat_check is not None and any(
                                d > max(1e-3, 1e-3 * y_scale)
                                for d in repeat_check["absolute_differences"].values()))
                        if variation:
                            return {"target": output, "status": "UNIDENTIFIABLE",
                                    "relation": None, "validation": report,
                                    "rejected_priors": rejected_priors,
                                    "validation_failures": validation_failures,
                                    "competing": [], "candidate_count": len(candidates),
                                    "repeat_check": repeat_check}
                        change = self._continuous_regime_change_check(
                            client, output, input_names, target_history)
                        if change is not None:
                            return {"target": output, "status": "CHANGING_CONDITIONS",
                                    "relation": None, "validation": change,
                                    "rejected_priors": rejected_priors,
                                    "validation_failures": validation_failures,
                                    "competing": [], "candidate_count": len(candidates)}
                        return {"target": output,
                                "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                                "substatus": "VALIDATION_REPEATEDLY_REJECTED",
                                "relation": None, "validation": report,
                                "rejected_priors": rejected_priors,
                                "validation_failures": validation_failures,
                                "competing": [], "candidate_count": len(candidates)}
                    continue
                return {"target": output, "status": "INCONCLUSIVE_BUDGET",
                        "relation": None, "validation": last_validation,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": len(candidates)}

            # Fit still poor: actively sample a query that distinguishes candidates.
            available = [a for a in pool if action_key(a) not in tried_keys]
            if not available:
                available = pool; tried_keys.clear()
            weights = posterior_weights(competing, complexity_penalty=self.complexity_penalty)
            selection = select_action(
                available, competing, self.policy,
                history_actions=[item["action"] for item in target_history],
                weights=weights, variable_names=input_names, rng=rng)
            action = selection.action
            obs = self._experiment_main(client, action, reason="active_discovery")
            tried_keys.add(action_key(action))
            target_history.append({"action": dict(action),
                                   "observation_id": obs.observation_id,
                                   "observed": obs.variables[output]})
            active_iterations += 1
            self.trace["selected_experiment"] = {
                "phase": "active_discovery", "action": action, "policy": self.policy,
                "scores": selection.scores,
            }
            self.trace["observed_result"] = obs.to_dict()
            self.trace["evidence_update"] = {
                "candidates_generated": len(candidates),
                "behaviour_models": len(competing),
                "best_train_mse": best_mse,
                "external_observation_id": obs.observation_id,
                "external_observations_total": int(self.evidence.external_count()),
            }
            self.evidence.record_update(
                "external_experiment_observed", observation_ids=[obs.observation_id],
                detail={"output": output, "action": action})
            if active_iterations >= max_active:
                # Stochastic/unidentifiable, deterministic regime change, or
                # outside-language search exhaustion are distinguished before abstaining.
                repeat_check = self._continuous_repeat_check(
                    client, input_names, rng, reason="unidentifiable_check", trials=9)
                variation = bool(stochastic_hint) or (
                    repeat_check is not None and any(
                        d > max(1e-3, 1e-3 * y_scale)
                        for d in repeat_check["absolute_differences"].values()))
                if variation:
                    return {"target": output, "status": "UNIDENTIFIABLE",
                            "relation": None, "validation": last_validation,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": len(candidates),
                            "repeat_check": repeat_check}
                change = self._continuous_regime_change_check(
                    client, output, input_names, target_history)
                if change is not None:
                    return {"target": output, "status": "CHANGING_CONDITIONS",
                            "relation": None, "validation": change,
                            "rejected_priors": rejected_priors,
                            "validation_failures": validation_failures,
                            "competing": [], "candidate_count": len(candidates)}
                return {"target": output,
                        "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                        "substatus": "SEARCH_EXHAUSTED",
                        "relation": None, "validation": last_validation,
                        "rejected_priors": rejected_priors,
                        "validation_failures": validation_failures,
                        "competing": [], "candidate_count": len(candidates)}

    def _validate_no_relation_continuous(self, client, desc: EnvironmentDescription,
                                         outputs: Sequence[str],
                                         input_names: Sequence[str],
                                         rng: np.random.Generator) -> dict[str, Any] | None:
        remaining = self._remaining_budget()
        if remaining < 4:
            return None
        state = client.public_state()
        scenario_seed = int(state.get("scenario_seed", 0))
        sampling = (scenario_seed * 1009 + 7919 + 17) % (2**31 - 1)
        from seedcode.meshconcept.m4.environments.isolation import (
            IsolatedEnvironmentClient,
        )
        budget = min(8, remaining)
        if str(desc.environment).startswith("m51_adv_"):
            from seedcode.meshconcept.m51.adversarial_client import (
                make_adversarial_client,
            )
            fresh = make_adversarial_client(
                desc.environment, scenario_seed=scenario_seed,
                sampling_seed=sampling, max_experiments=budget)
        else:
            fresh = IsolatedEnvironmentClient(
                environment=desc.environment, scenario_seed=scenario_seed,
                sampling_seed=sampling, max_experiments=budget)
        actions = []
        specs = {v["name"]: v for v in desc.variables}
        for idx in range(min(4, budget)):
            action = {}
            for j, name in enumerate(input_names):
                lo, hi = specs[name].get("lower"), specs[name].get("upper")
                if lo is None or hi is None:
                    lo, hi = -2.0, 2.0
                action[name] = float(lo if (idx + j) % 2 == 0 else hi)
            if action and action_key(action) not in {action_key(a) for a in actions}:
                actions.append(action)
        obs_list = []
        try:
            fresh.describe(); fresh.reset()
            for action in actions:
                obs_list.append(fresh.experiment(action))
        finally:
            fresh.close()
        passed = True
        rows = []
        for out in outputs:
            vals = [float(o.variables[out]) for o in obs_list]
            varied = (max(vals) - min(vals)) if vals else 0.0
            rows.append({"output": out, "values": vals, "range": float(varied)})
            if varied > max(self.tolerance, 1e-6):
                passed = False
        used = len(obs_list)
        report = {
            "hypothesis_id": "no_relationship", "output": "*", "kind": "numeric",
            "n_actions": int(used), "n_mismatches": 0 if passed else 1,
            "accuracy": 1.0 if passed else 0.0,
            "max_abs_error": 0.0 if passed else max(
                (r["range"] for r in rows), default=0.0),
            "rmse": 0.0, "passed": bool(passed),
            "method": "fresh_instance_constant_output_check",
            "independent_environment_instance": True,
            "validation_sampling_seed": int(sampling), "rows": rows,
            "evidence_ids": [],
        }
        self.total_experiments += used
        self.validation_experiments_used += used
        self.accounting["experiments_validation"] += used
        self.accounting["validation_checks"] += 1
        self.validation_reports.append(copy.deepcopy(report))
        self.trace["independent_validation"].append(copy.deepcopy(report))
        return report

    def _investigate_continuous(self, client, desc: EnvironmentDescription) -> dict[str, Any]:
        started = time.perf_counter()
        names = desc.variable_names()
        input_names = [v for v in desc.inputs if v in names]
        outputs = [v for v in desc.outputs if v in names]
        self._column_names = names
        if not self._resumed:
            initial = client.reset()
            self.evidence.add_observations(initial)
            self._total_initial_observations = len(initial)
            self._record_prior_predictions(desc, initial)
            self._summarize_initial_observation(initial, desc)
            prior_observations = self._collect_prior_observations(desc)
            self._prior_observations = prior_observations
            rng = np.random.default_rng([
                self.rng_seed if self.rng_seed is not None else
                int(client.public_state().get("scenario_seed", 0)), 45, 78])
            repeat = self._continuous_repeat_check(
                client, input_names, rng, reason="stochastic_screen", trials=9)
            repeat_classification: dict[str, str] = {}
            initial_ranges = (repeat or {}).get("ranges", {})
            local_repeat = None
            if repeat is not None and any(float(v) > 1e-6
                                          for v in initial_ranges.values()):
                local_repeat = self._continuous_repeat_check(
                    client, input_names, rng, reason="repeat_classification", trials=9)
                for out in outputs:
                    init_range = float(initial_ranges.get(out, 0.0))
                    local_range = float((local_repeat or {}).get("ranges", {}).get(
                        out, 0.0))
                    if init_range > 1e-6 or local_range > 1e-6:
                        if local_range > 1e-4:
                            repeat_classification[out] = "stochastic_nondeterminism"
                        elif init_range > 1e-6:
                            repeat_classification[out] = "deterministic_regime_change"
            self._screening_state = {
                "initial_repeat_check": repeat,
                "local_repeat_check": local_repeat,
                "repeat_classification": repeat_classification,
            }
            self._save_checkpoint(client, desc)
        else:
            prior_observations = self._prior_observations
            rng = np.random.default_rng([
                self.rng_seed if self.rng_seed is not None else
                int(client.public_state().get("scenario_seed", 0)), 45, 78])
        priors = self._collect_priors_cached(desc)
        repeat = self._screening_state.get("initial_repeat_check")
        repeat_classification = self._screening_state.get("repeat_classification", {})
        target_statuses: dict[str, str] = {}
        no_relation_outputs: list[str] = []
        if repeat is not None:
            diffs = repeat.get("absolute_differences", {})
            significant = {k: float(v) for k, v in diffs.items()
                           if float(v) > max(1e-3, self.tolerance * 0.1)}
            # Store as trace diagnostics; it only becomes an unidentifiable verdict if
            # deterministic fitting/validation also fails.
            self.trace["evidence_update"]["initial_repeat_check"] = repeat
        for output in outputs:
            if output in self._completed_targets:
                saved = self._completed_targets[output]
                target_statuses[output] = str(saved.get("status"))
                if saved.get("relation") is not None:
                    rel = Hypothesis.from_dict(saved["relation"])
                    if not any(e.fingerprint() == rel.fingerprint() for e in self.relations):
                        self.relations.append(rel)
                continue
            target_history: list[dict[str, Any]] = []
            tried_keys: set[str] = set()
            classification = str(repeat_classification.get(output, ""))
            stochastic_hint = classification == "stochastic_nondeterminism"
            result_output = self._discover_continuous_output(
                client, desc, output, input_names, prior_observations, priors, rng,
                target_history, tried_keys, stochastic_hint=stochastic_hint,
                repeat_classification=classification)
            status = result_output["status"]
            target_statuses[output] = status
            relation = result_output.get("relation")
            if relation is not None:
                self.relations.append(relation)
                validation_ids = (result_output.get("validation") or {}).get(
                    "evidence_ids", [])
                self._record_memory_accept(
                    relation, prior_entry_id=result_output.get("prior_entry_id"),
                    prior_hypothesis=result_output.get("prior_hypothesis"),
                    evidence_ids=validation_ids,
                    reason="continuous relation validated on independent environment")
            if result_output.get("rejected_priors"):
                self.rejected_explanations.extend(result_output["rejected_priors"])
            if result_output.get("competing"):
                self._store_rejected_competitors(
                    status, result_output["competing"], relation,
                    (result_output.get("validation") or {}).get("evidence_ids", []))
            if status == "NO_RELATIONSHIP_NO_EFFECT":
                no_relation_outputs.append(output)
            self._completed_targets[output] = {
                "status": status,
                "relation": relation.to_dict() if relation is not None else None,
                "validation": result_output.get("validation"),
                "target_status": self._serialize_target_result(result_output),
            }
            self._checkpoint_targets_done += 1
            self._save_checkpoint(client, desc)
            if self.stop_after_targets is not None and \
                    self._checkpoint_targets_done >= int(self.stop_after_targets):
                self._status = "IN_PROGRESS"
                self._finalize_trace(status=self._status, target_statuses=target_statuses)
                return self._make_result(
                    status=self._status, started=started, desc=desc,
                    target_statuses=target_statuses,
                    extra={"checkpoint_id": self.checkpoint_id, "resume_required": True})

        non_valid = {t: s for t, s in target_statuses.items()
                     if s not in ("VALIDATED", "NO_RELATIONSHIP_NO_EFFECT")}
        if not self.relations and any(s == "UNIDENTIFIABLE" for s in non_valid.values()):
            status = "UNIDENTIFIABLE"
        elif not self.relations and any(s == "CHANGING_CONDITIONS"
                                        for s in non_valid.values()):
            status = "CHANGING_CONDITIONS"
        elif not self.relations and any(
                s == "OUTSIDE_HYPOTHESIS_LANGUAGE" for s in non_valid.values()):
            status = "OUTSIDE_HYPOTHESIS_LANGUAGE"
        elif not self.relations and no_relation_outputs and \
                len(no_relation_outputs) == len(outputs):
            status = "NO_RELATIONSHIP"
            self._validate_no_relation_continuous(
                client, desc, outputs, input_names, rng)
        elif self.relations and not non_valid:
            status = "VALIDATED"
        elif self.relations:
            status = "PARTIAL"
            if len(outputs) == 1:
                status = next(iter(non_valid.values()))
        else:
            status = "INCONCLUSIVE"
        self._status = status
        self._finalize_trace(status=status, target_statuses=target_statuses)
        return self._make_result(status=status, started=started, desc=desc,
                                 target_statuses=target_statuses,
                                 extra={"identifiable": status == "VALIDATED",
                                        "no_relation_validation":
                                            self.validation_reports[-1]
                                            if status == "NO_RELATIONSHIP" and
                                            self.validation_reports else None})

    # ------------------------------------------------------------------
    # Result assembly
    # ------------------------------------------------------------------
    def _finalize_trace(self, *, status: str, target_statuses: Mapping[str, str]) -> None:
        self.trace["status"] = status
        self.trace["target_statuses"] = dict(target_statuses)
        self.trace["competing_hypotheses"] = self.trace.get("competing_hypotheses", [])
        if self.relations and not self.trace.get("selected_experiment"):
            self.trace["selected_experiment"] = {
                "phase": "prior_adapted_direct_validation", "action": {},
                "policy": "related_prior_adaptation",
            }
        if self.relations and not self.trace.get("observed_result"):
            # Populate from validation report sample if available.
            for rep in self.validation_reports:
                if rep.get("rows"):
                    row = rep["rows"][0]
                    self.trace["observed_result"] = {
                        "variables": {self.relations[0].output: row.get("observed")},
                        "prediction": row.get("predicted"),
                        "observation_id": row.get("observation_id"),
                    }
                    break
        self.trace["rejected_explanations"] = list(self.rejected_explanations)
        self.trace["final_discovered_relationship"] = {
            "status": status,
            "relations": [h.to_dict() for h in self.relations],
            "expressions": [h.expression() for h in self.relations],
            "no_relation": bool(status == "NO_RELATIONSHIP"),
            "unidentifiable": bool("UNIDENTIFIABLE" in status),
            "outside_language": bool("OUTSIDE_HYPOTHESIS_LANGUAGE" in status),
        }
        self.trace["independent_validation"] = copy.deepcopy(self.validation_reports)
        self.trace["evidence_update"] = _json_safe(self.trace.get("evidence_update", {}))

    def _make_result(self, *, status: str, started: float,
                     desc: EnvironmentDescription,
                     target_statuses: Mapping[str, str],
                     extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        validation_passed = bool(self.validation_reports) and all(
            bool(r.get("passed")) for r in self.validation_reports
            if r.get("method") not in ("fresh_instance_exogenous_nondeterminism_replication",
                                       "fresh_instance_constant_output_check"))
        # Only validation reports for finally accepted relations (or a no-relation
        # confirmation report) count toward the final validation flag; failed prior or
        # competitor validation attempts remain preserved separately in the trace.
        if self.relations:
            final_ids = {h.hypothesis_id for h in self.relations}
            matching = [r for r in self.validation_reports
                        if r.get("hypothesis_id") in final_ids and r.get("passed")]
            validation_passed = bool(matching) and all(
                any(r.get("hypothesis_id") == h.hypothesis_id and r.get("passed")
                    for r in self.validation_reports) for h in self.relations)
        else:
            nr_reports = [r for r in self.validation_reports
                          if r.get("hypothesis_id") == "no_relationship"]
            validation_passed = bool(nr_reports) and all(
                bool(r.get("passed")) for r in nr_reports)
        relation_payloads = [h.to_dict() for h in self.relations]
        relations_hypotheses = [Hypothesis.from_dict(item) for item in relation_payloads]
        dep_report = build_dependency_report(
            relations=relations_hypotheses, all_variables=desc.variable_names(),
            observations=self.evidence.observations, status=status,
            target_candidates=(desc.outputs if desc.outputs else desc.variable_names()))
        if relations_hypotheses:
            dep_report["permutation_equivariance"] = variable_permutation_equivariance(
                relations_hypotheses, desc.variable_names())
        if status == "VALIDATED":
            confidence = 0.98 if validation_passed else 0.60
        elif status == "NO_RELATIONSHIP":
            confidence = 0.95 if validation_passed else 0.55
        elif "UNIDENTIFIABLE" in status or "CHANGING" in status:
            confidence = 0.88
        elif "OUTSIDE_HYPOTHESIS_LANGUAGE" in status:
            confidence = 0.85
        elif status == "PARTIAL":
            confidence = 0.65
        else:
            confidence = 0.50
        statuses_all = [str(status), *[str(v) for v in target_statuses.values()]]
        result = {
            "schema": desc.schema,
            "environment": desc.environment,
            "status": status,
            "confidence": float(confidence),
            "outside_hypothesis_language": any(
                "OUTSIDE_HYPOTHESIS_LANGUAGE" in s or "SEARCH_EXHAUSTED" in s
                for s in statuses_all),
            "search_exhausted": any(
                "OUTSIDE_HYPOTHESIS_LANGUAGE" in s or "SEARCH_EXHAUSTED" in s
                for s in statuses_all),
            "unidentifiable": any("UNIDENTIFIABLE" in s for s in statuses_all),
            "changing_conditions": any("CHANGING" in s for s in statuses_all),
            "target_statuses": dict(target_statuses),
            "discovered_relations": relation_payloads,
            "relations_found": len(relation_payloads),
            "validation_passed": bool(validation_passed),
            "validation_reports": copy.deepcopy(self.validation_reports),
            "rejected_explanations": copy.deepcopy(self.rejected_explanations),
            "dependency_report": _json_safe(dep_report),
            "trace": _json_safe(self.trace),
            "evidence_summary": self.evidence.summary(),
            "experiments_used": int(self.main_experiments),
            "validation_experiments": int(self.validation_experiments_used),
            "initial_observations": int(self._total_initial_observations),
            "total_experiments": int(self.total_experiments),
            "total_queries_including_initial": int(self.total_experiments +
                                                    self._total_initial_observations),
            "internal_simulations": int(self.internal_simulations),
            "accounting": dict(self.accounting),
            "policy": self.policy,
            "prior_observations_used": int(self._prior_observations_used),
            "prior_observations_discarded": bool(self._prior_observations_discarded),
            "completed_targets": {
                t: {"status": d.get("status"),
                    "relation_expressions": [Hypothesis.from_dict(x).expression()
                                             for x in ([d["relation"]]
                                                       if d.get("relation") else [])]}
                for t, d in self._completed_targets.items()
            },
            "wall_seconds": float(time.perf_counter() - started),
            "evidence": self.evidence.to_dict() if len(self.evidence) <= 600 else None,
            "run_metadata": {
                "agent_hidden_imports": False,
                "internal_predictions_are_evidence": False,
                "manual_task_specific_roles_supplied": False,
            },
        }
        if extra:
            result.update(_json_safe(dict(extra)))
        if self.memory is not None:
            result["memory_summary"] = self.memory.summary()
        return _json_safe(result)


def run_investigation(client, *, policy: str = "adaptive", max_experiments: int = 240,
                      memory: ScientificMemory | None = None,
                      prior_hypotheses: Sequence[Hypothesis] = (),
                      prior_observations: Sequence[Observation] = (),
                      use_memory_hypotheses: bool = False,
                      use_memory_observations: bool = False,
                      validation_experiments: int = 6,
                      tolerance: float = 0.03,
                      checkpoint_id: str | None = None,
                      stop_after_targets: int | None = None,
                      rng_seed: int | None = None) -> dict[str, Any]:
    investigator = Investigator(
        policy=policy, max_experiments=max_experiments, memory=memory,
        prior_hypotheses=prior_hypotheses, prior_observations=prior_observations,
        use_memory_hypotheses=use_memory_hypotheses,
        use_memory_observations=use_memory_observations,
        validation_experiments=validation_experiments, tolerance=tolerance,
        checkpoint_id=checkpoint_id, stop_after_targets=stop_after_targets,
        rng_seed=rng_seed)
    return investigator.investigate(client, checkpoint_id=checkpoint_id)
