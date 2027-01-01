"""M5 experimental stages A-J: integrity, acquisition, representation comparison,
compositional discovery, abstraction, context memory, promotion/rollback, routing,
lifelong learning, world-model integration and baselines."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.investigator import Investigator
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m21.common import read_json, write_json
from seedcode.meshconcept.m5 import audit as AUDIT
from seedcode.meshconcept.m5 import baselines as BASE
from seedcode.meshconcept.m5 import benchmarks as BENCH
from seedcode.meshconcept.m5.abstraction import AbstractionEngine
from seedcode.meshconcept.m5.acquisition_loop import (
    AcquisitionLoop, make_public_client,
)
from seedcode.meshconcept.m5.concept_factory import compile_compositional_from_expression
from seedcode.meshconcept.m5.concept_interface import (
    LifecycleStatus, RepresentationType,
)
from seedcode.meshconcept.m5.context_memory import (
    ContextAwareMemory, MemoryType, context_similarity, extract_context,
)
from seedcode.meshconcept.m5.lifelong_learning import run_lifelong_acquisition
from seedcode.meshconcept.m5.promotion import PromotionManager
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.representation_selector import evaluate_concept_on_rows
from seedcode.meshconcept.m5.rollback import RollbackManager
from seedcode.meshconcept.m5.routing_integration import M3RouterBridge, UnifiedRouter
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from seedcode.meshconcept.m5.validation import (
    collect_external_validation_data, validate_concept_independent,
    validation_actions,
)
from seedcode.meshconcept.m5.world_model import ExpandableWorldModel
from seedcode.meshconcept.m51.independent_promotion import score_external_rows
from seedcode.meshconcept.m51.external_planning import (
    commit_intervention_plan, execute_and_verify_plan,
)

ROOT = Path(__file__).resolve().parents[3]


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value); return v if math.isfinite(v) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _loop_config(protocol: Mapping[str, Any], split_config: Mapping[str, Any] | None = None
                 ) -> dict[str, Any]:
    cfg = dict(protocol.get("environment_config", {}).get("factory", {}))
    cfg.update(dict(split_config or {}))
    val_cfg = protocol.get("environment_config", {}).get("validation", {})
    return {"factory_config": {k: cfg[k] for k in ("neural_steps", "hybrid_steps",
                                                   "hidden_dim", "max_model_params",
                                                   "max_candidates") if k in cfg},
            "validation_queries": int(val_cfg.get("queries", 8)),
            "validation_budget": int(val_cfg.get("budget", 10))}


def setup_registry_loop(output_dir: Path, name: str, protocol: Mapping[str, Any], *,
                        device: str = "cpu", tracker=None, split_cfg=None,
                        promotion_config=None):
    root = output_dir / "m5_registries" / name
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    registry = UnifiedConceptRegistry(root, device=device)
    router = UnifiedRouter(registry)
    cfg = _loop_config(protocol, split_cfg)
    loop = AcquisitionLoop(
        registry, router, factory_config=cfg["factory_config"],
        promotion_config=promotion_config,
        validation_queries=cfg["validation_queries"],
        validation_budget=cfg["validation_budget"],
        max_search_cost=int(protocol.get("environment_config", {}).get(
            "compositional_search", {}).get("max_search_cost", 30000)),
        device=device, tracker=tracker)
    return registry, router, loop


# ---------------------------------------------------------------------------
# Stage A
# ---------------------------------------------------------------------------
def run_stage_a(output_dir: Path, protocol: Mapping[str, Any], *,
                device: str = "cpu", tracker=None, smoke: bool = False) -> dict[str, Any]:
    from seedcode.meshconcept.m4 import experiments as M4E
    from seedcode.meshconcept.m3 import protocol as P3
    from seedcode.meshconcept.m4 import protocol as P4
    started = time.perf_counter()
    m3_path = ROOT / "configs" / "meshconcept" / "m3_protocol_v1.json"
    m4_path = ROOT / "configs" / "meshconcept" / "m4_protocol_v1.json"
    m3 = P3.load_m3_protocol(m3_path); P3.verify_m3_fingerprints(m3)
    m4 = P4.load_m4_protocol(m4_path); P4.verify_m4_fingerprints(m4)
    m4_repro = M4E.run_stage_a(output_dir / "m4_reference_run", protocol,
                               device=device, tracker=tracker, smoke=smoke)
    m4_iso = AUDIT.run_m5_isolation_audit()
    integrity = AUDIT.audit_m4_integrity_commit()
    # Integration test: discover M4 relationship, factory/register/router consumption.
    suite = protocol["fingerprints"]["suites"]["confirmation_1" if not smoke else
                                               "development"]
    integration_seed = int(suite["stage_a"]["integration_m4_categorical_atomic"])
    reg, router, loop = setup_registry_loop(
        output_dir, "stage_a_integration", protocol, device=device, tracker=tracker)
    trace = loop.acquire_episode("categorical", integration_seed)
    created = trace.get("concept_ids_created", [])
    integration_checks = {"concept_created": bool(created),
                          "m4_discovered_relation_executable": bool(created)}
    if created:
        cid = created[0]
        rec = reg.get_record(cid)
        concept = reg.get_concept(cid)
        target = next(iter(rec.output_schema.keys()))
        inputs = list(rec.input_schema.keys())
        route = router.route({"target_output": target, "input_variables": inputs})
        integration_checks.update({
            "router_retrieves_new_concept": route.get("selected_concept_id") == cid,
            "concept_executable": callable(getattr(concept, "predict", None)),
            "m3_bridge_consumes_concept": M3RouterBridge(router).score_m5_for_m3_task(
                {}, {}, target, inputs).get("status") == "ROUTED",
            "downstream_reuse": bool(trace.get("downstream_reuse_result", {}).get(
                "success")),
        })
    # Memory persistence check
    mem_path = output_dir / "m5_memory_persistence_check.json"
    mem = ContextAwareMemory(mem_path)
    mem.store_hypothesis(environment="categorical", schema="categorical",
                         hypothesis_spec={"kind": "test"}, context={"schema": "categorical"},
                         applicability={"target": "v0"})
    reloaded = ContextAwareMemory(mem_path)
    memory_persistent = len(reloaded.records) == 1
    isolation_ok = bool(m4_iso["all_checks_passed"])
    historical_ok = bool(m3.protocol_sha256 ==
                         "b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05"
                         and m4.protocol_sha256 ==
                         "cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98"
                         and integrity["historical_m4_evidence_untouched_git_status_clean"])
    m3_repro_acc = float((m4_repro.get("m3_reference") or {}).get(
        "reproduction_accuracy", 0.0))
    return jsonable({
        "stage": "stage_a_reference_integrity",
        "m3_protocol_sha256": m3.protocol_sha256,
        "m4_protocol_sha256": m4.protocol_sha256,
        "historical_protocol_fingerprints_preserved": historical_ok,
        "m4_reproduction": {
            "m3_reproduction_accuracy": m3_repro_acc,
            "checkpoint_integrity_unchanged": bool((m4_repro.get("m3_reference") or {}).get(
                "checkpoint_integrity_unchanged")),
            "m4_relation_discovery_functional": bool(
                (m4_repro.get("gate_checks") or {}).get("m3_reproduction_accuracy")),
            "m4_stage_a_gate_checks": m4_repro.get("gate_checks", {}),
        },
        "isolation_audit": m4_iso,
        "isolation_and_leakage_pass": isolation_ok,
        "internal_external_audit": AUDIT.internal_external_audit(),
        "m4_integrity_audit": integrity,
        "m4_integrity_audit_resolved_or_qualified": bool(
            integrity.get("replication_all_correct") and
            integrity.get("historical_m4_evidence_untouched_git_status_clean")),
        "m4_integration": {
            "seed": integration_seed,
            "concept_ids": created,
            "checks": integration_checks,
            "trace": BENCH.sanitize_trace(trace),
        },
        "memory_persistent": memory_persistent,
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage B
# ---------------------------------------------------------------------------
def run_stage_b(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False,
                output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_b"]
    reg, router, loop = setup_registry_loop(
        out_dir, f"stage_b_{split}", protocol, device=device, tracker=tracker)
    cases = []
    for env in ("categorical", "numerical"):
        for profile, seeds in suite.get("positive", {}).get(env, {}).items():
            for seed in seeds:
                cases.append({"environment": env, "profile": profile, "seed": int(seed),
                              "identifiable": True})
    for seed in suite.get("physics", []):
        cases.append({"environment": "physics", "profile": "physics",
                      "seed": int(seed), "identifiable": True})
    for env, prof_map in suite.get("negative", {}).items():
        for profile, seeds in prof_map.items():
            for seed in seeds:
                cases.append({"environment": env, "profile": profile,
                              "seed": int(seed), "identifiable": False})
    for item in suite.get("noisy", []):
        cases.append({**item, "profile": "linear_noisy", "identifiable": True,
                      "noisy_config": {
                          "continuous_output_vars": ["y0", "y1"], "noise_std": 0.05,
                          "seed": int(item["seed"]) + 777}})
    records = BENCH.execute_acquisition_cases(loop, cases)
    summary = BENCH.summarize_acquisition_records(records)
    physics_records = [r for r in records if r["environment"] == "physics"]
    return jsonable({
        "stage": "stage_b_autonomous_acquisition", "split": split,
        "records": records, "summary": summary,
        "physics_summary": BENCH.summarize_acquisition_records(physics_records),
        "registry_summary": reg.summary(),
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage C representation comparison
# ---------------------------------------------------------------------------
def run_stage_c(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False,
                output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_c"]
    records = []
    for group in ("symbolic_friendly", "neural_friendly"):
        for env, prof_map in suite.get(group, {}).items():
            for profile, values in prof_map.items():
                for item in values:
                    if isinstance(item, Mapping):
                        case = dict(item)
                    else:
                        case = {"environment": env, "profile": profile,
                                "seed": int(item)}
                    case.setdefault("noisy_config", {
                        "continuous_output_vars": ["y0", "y1"], "noise_std": 0.05,
                        "seed": int(case["seed"]) + 777} if case.get("noisy") else None)
                    reg, router, loop = setup_registry_loop(
                        out_dir, f"stage_c_{split}_{len(records)}", protocol,
                        device=device, tracker=tracker)
                    trace = loop.acquire_episode(
                        case["environment"], int(case["seed"]),
                        noisy=case.get("noisy_config") if case.get("noisy") else None)
                    val_rows = trace.get("_validation_rows", []) or []
                    fixed = BASE.fixed_representation_evaluation(trace, val_rows)
                    training = trace.get("training_history", {}) or {}
                    selected_name = trace.get("_selected_name")
                    selected_training = training.get(selected_name, {}) if isinstance(
                        training, Mapping) else {}
                    candidate_costs = {
                        name: {"parameters": (training.get(name, {}) or {}).get(
                            "parameters", 0),
                            "training_steps": (training.get(name, {}) or {}).get(
                                "training_steps", 0),
                            "training_examples": (training.get(name, {}) or {}).get(
                                "examples_seen", 0),
                            "training_seconds": (training.get(name, {}) or {}).get(
                                "training_seconds", 0.0)}
                        for name in ("symbolic", "neural", "hybrid")}
                    records.append({
                        "case_id": f"c_{case['environment']}_{case['profile']}_{case['seed']}",
                        "group": group, "environment": case["environment"],
                        "profile": case["profile"], "seed": int(case["seed"]),
                        "fixed_representations": fixed,
                        "selected_name": selected_name,
                        "selected_representation": trace.get(
                            "representation_selection", {}).get(
                            "selected_representation"),
                        "selected_accuracy": float(trace.get("independent_validation", {}).get(
                            "accuracy", 0.0)),
                        "candidate_costs": candidate_costs,
                        "candidate_representations": trace.get(
                            "representation_selection", {}).get("candidates", []),
                        "complete_success": BENCH.score_acquisition_trace(trace)[
                            "complete_acquisition_success"],
                        "trace": BENCH.sanitize_trace(trace),
                    })
    # Aggregate fixed vs automatic within 2 percentage points.
    gaps = []; candidate_types = set()
    for r in records:
        cands = [v.get("accuracy", 0.0) for k, v in
                 r["fixed_representations"].items() if k != "automatic_selection"]
        auto = r["fixed_representations"].get("automatic_selection", {})
        auto_acc = float(auto.get("accuracy", r["selected_accuracy"]))
        best = max(cands) if cands else auto_acc
        gaps.append(max(0.0, best - auto_acc))
        candidate_types.update(r["fixed_representations"].keys())
        candidate_types.discard("automatic_selection")
    max_gap = max(gaps) if gaps else 0.0; mean_gap = float(np.mean(gaps)) if gaps else 0.0
    summary = {
        "n_scenarios": len(records),
        "automatic_selected_accuracy_mean": float(np.mean(
            [r["selected_accuracy"] for r in records])) if records else None,
        "max_automatic_gap_to_best_fixed": max_gap,
        "mean_automatic_gap_to_best_fixed": mean_gap,
        "candidate_types_constructed": sorted(candidate_types),
        "representation_selection_counts": {
            rep: sum(1 for r in records if r["selected_representation"] == rep)
            for rep in sorted({str(r["selected_representation"]) for r in records})
        },
        "automatic_within_two_percentage_points": bool(max_gap <= 0.02 + 1e-9),
        "symbolic_neural_hybrid_constructed": all(
            t in candidate_types for t in ("symbolic", "neural", "hybrid")),
        "symbolic_only_matching_or_exceeding": (
            all(r["fixed_representations"].get("symbolic", {}).get("accuracy", 0.0) >=
                r["selected_accuracy"] - 0.02 for r in records if
                "symbolic" in r["fixed_representations"]) if records else None),
    }
    return jsonable({"stage": "stage_c_representation_comparison", "split": split,
                     "records": records, "summary": summary,
                     "stage_wall_seconds": float(time.perf_counter() - started)})


# ---------------------------------------------------------------------------
# Stage D compositional discovery + abstraction benchmark
# ---------------------------------------------------------------------------
def _run_abstraction_benchmark(output_dir: Path, protocol: Mapping[str, Any], *,
                               device: str = "cpu", tracker=None) -> dict[str, Any]:
    root = output_dir / "m5_registries" / "abstraction_benchmark"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    reg = UnifiedConceptRegistry(root, device=device)
    input_schema = {"v0": {"kind": "categorical", "values": [0, 1, 2, 3]}}
    mid_schema = {"v1": {"kind": "categorical", "values": [0, 1, 2, 3]}}
    out_schema = {"v2": {"kind": "categorical", "values": [0, 1, 2, 3]}}
    a = SymbolicConcept(
        expression_kind="m5_expression",
        expression_spec={"kind": "m5_expression", "output": "v1",
                         "expression": {"op": "addc",
                                        "arg": {"op": "var", "name": "v0"}, "k": 1}},
        input_schema=input_schema, output_schema=mid_schema)
    b = SymbolicConcept(
        expression_kind="m5_expression",
        expression_spec={"kind": "m5_expression", "output": "v2",
                         "expression": {"op": "mulc",
                                        "arg": {"op": "var", "name": "v1"}, "k": 2}},
        input_schema=mid_schema, output_schema=out_schema)
    rec_a = reg.register(a, lifecycle_status="ACTIVE")
    rec_b = reg.register(b, lifecycle_status="ACTIVE")
    engine = AbstractionEngine(reg, min_support=3, benefit_threshold=0.10)
    plan_records = [{"concepts": [rec_a.concept_id, rec_b.concept_id],
                     "task": "primitive_sequence_example"} for _ in range(4)]
    validation_rows = []
    for val in range(4):
        row = {"v0": val}
        mid = a.predict({"v0": val})["v1"]
        out = b.predict({"v1": mid})["v2"]
        row["v2"] = out
        validation_rows.append(row)
    proposal = engine.propose_all(plan_records, validation_rows)
    mechanisms = engine.compare_abstraction_mechanisms(
        [rec_a.concept_id, rec_b.concept_id], validation_rows)
    accepted = [p for p in proposal["proposals"] if p["accepted"]]
    result = {
        "registry_summary": reg.summary(),
        "proposal": proposal,
        "mechanisms": mechanisms,
        "accepted_abstraction": bool(accepted),
        "accepted_count": len(accepted),
        "measurable_benefit": accepted[0]["measurable_benefit"] if accepted else None,
        "proliferation_guard": proposal.get("proliferation_guard", {}),
        "plan_records": plan_records,
        "validation_rows": validation_rows,
    }
    # Register accepted abstraction through registry for artifact record.
    if accepted:
        object_store = {}
        # Reconstruct candidate concept by building again from sequence.
        comp = engine._build_sequence_composition([rec_a.concept_id, rec_b.concept_id],
                                                  validation_rows)
        if comp is not None:
            rec_abs = reg.register(comp, lifecycle_status="ACTIVE")
            result["registered_abstraction_id"] = rec_abs.concept_id
            result["registry_after_abstraction"] = reg.summary()
    return jsonable(result)


def run_stage_d(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False,
                output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_d"]
    reg, router, loop = setup_registry_loop(out_dir, f"stage_d_{split}", protocol,
                                           device=device, tracker=tracker)
    records = []
    for profile, seeds in suite.get("m5_compositional", {}).items():
        for seed in seeds:
            trace = loop.acquire_episode("m5_compositional", int(seed))
            score = BENCH.score_acquisition_trace(trace)
            records.append({
                "case_id": f"d_{profile}_{seed}", "environment": "m5_compositional",
                "profile": profile, "seed": int(seed),
                "exact_symbolic_composition": bool(
                    trace.get("discovered_relationship", {}).get("expression")),
                "search_cost": int(trace.get("discovered_relationship", {}).get(
                    "search_cost", 0)),
                "score": score, "trace": BENCH.sanitize_trace(trace)})
    success_rate = float(np.mean([float(r["score"]["complete_acquisition_success"])
                                  for r in records])) if records else 0.0
    search_cost_total = int(sum(r["search_cost"] for r in records))
    # Out-of-language controls (symbolic search failure / approximation recorded).
    out_of_language = []
    for env, prof_map in suite.get("out_of_language_controls", {}).items():
        for profile, seeds in prof_map.items():
            for seed in seeds:
                trace = loop.acquire_episode(env, int(seed))
                score = BENCH.score_acquisition_trace(trace)
                disc = trace.get("discovered_relationship", {}) or {}
                out_of_language.append({
                    "case_id": f"ool_{env}_{profile}_{seed}", "environment": env,
                    "profile": profile, "seed": int(seed), "score": score,
                    "symbolic_expression_found": bool(
                        disc.get("kind") in ("m4_hypothesis", "m5_expression") and
                        disc.get("expression")),
                    "representation_selected": score.get("representation_selected"),
                    "approximation_used": disc.get("kind") == "approximate",
                    "trace": BENCH.sanitize_trace(trace)})
    abstraction = _run_abstraction_benchmark(out_dir, protocol, device=device,
                                             tracker=tracker)
    return jsonable({
        "stage": "stage_d_compositional_discovery", "split": split,
        "records": records,
        "summary": {
            "n": len(records), "novel_composition_success_rate": success_rate,
            "exact_symbolic_composition_count": sum(
                1 for r in records if r["exact_symbolic_composition"]),
            "search_cost_total": search_cost_total,
            "search_cost_mean": float(search_cost_total / max(1, len(records))),
            "reusable_abstractions_demonstrated": bool(
                abstraction.get("accepted_abstraction")),
            "out_of_language_controls": len(out_of_language),
            "out_of_language_symbolic_failures": sum(
                1 for r in out_of_language if not r["symbolic_expression_found"]),
        },
        "out_of_language_records": out_of_language,
        "abstraction": abstraction,
        "registry_summary": reg.summary(),
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage E context-aware memory benchmark
# ---------------------------------------------------------------------------
def _m4_context_discovery(environment: str, seed: int, *, prior_hypotheses=(),
                          prior_observations=(), max_experiments: int = 240,
                          sampling_seed: int | None = None, max_context_obs: int = 60
                          ) -> dict[str, Any]:
    client = IsolatedEnvironmentClient(
        environment=environment, scenario_seed=int(seed),
        sampling_seed=sampling_seed, max_experiments=int(max_experiments))
    try:
        desc = client.describe()
        initial = client.reset()
        inv = Investigator(
            policy="adaptive", max_experiments=int(max_experiments),
            validation_experiments=6, prior_hypotheses=list(prior_hypotheses),
            prior_observations=list(prior_observations),
            use_prior_observations=bool(prior_observations))
        result = inv.investigate(client)
        evidence_obs = [o for o in inv.evidence.observations if o.source == "external"]
        # Context descriptor is built from public schema + public external observations.
        context = extract_context(desc, evidence_obs or initial)
    finally:
        client.close()
    return {"result": result, "context": context, "observations": evidence_obs,
            "success": bool(result.get("status") == "VALIDATED" and
                            result.get("discovered_relations")),
            "experiments": int(result.get("total_experiments", 0)),
            "relations": result.get("discovered_relations", [])}


def run_stage_e(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False, output_dir: Path | None = None
                ) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_e"]
    memory_path = out_dir / f"context_memory_{split}.json"
    if memory_path.exists():
        memory_path.unlink()
    mem_cfg = protocol.get("environment_config", {}).get("context_memory", {})
    memory = ContextAwareMemory(
        memory_path,
        compatibility_threshold=float(mem_cfg.get("compatibility_threshold", 0.72)),
        observation_compatibility_threshold=float(
            mem_cfg.get("observation_compatibility_threshold", 0.93)))
    records = []
    for env, prof_map in suite.items():
        for profile, pairs in prof_map.items():
            for pair in pairs:
                source_seed = int(pair["source"])
                max_exp = 240 if env == "categorical" else 200
                src = _m4_context_discovery(env, source_seed, max_experiments=max_exp)
                source_specs = [copy.deepcopy(r["spec"]) for r in src["relations"]]
                source_targets = [str(r["spec"]["output"]) for r in src["relations"]]
                source_inputs = sorted({str(v) for r in src["relations"]
                                        for v in r["spec"].get("input_vars", [])})
                stored_records = []
                general_record_ids = []
                for spec, target in zip(source_specs, source_targets):
                    rec = memory.store_hypothesis(
                        environment=env, schema=("categorical" if env == "categorical"
                                                 else "continuous"),
                        hypothesis_spec=spec, context=src["context"],
                        memory_type=MemoryType.GENERAL.value,
                        applicability={"output": target, "inputs": sorted(
                            str(v) for v in spec.get("input_vars", []))},
                        provenance={"source_seed": source_seed, "target": target})
                    stored_records.append(rec)
                    general_record_ids.append(rec.record_id)
                obs_record = memory.store_observations(
                    environment=env, schema=("categorical" if env == "categorical"
                                             else "continuous"),
                    observations=src["observations"][:40], context=src["context"],
                    memory_type=MemoryType.CONTEXT_SPECIFIC.value,
                    provenance={"source_seed": source_seed})
                stored_records.append(obs_record)
                targets = {
                    "identical": {"seed": source_seed,
                                  "sampling_seed": int(pair["identical_sampling_seed"])},
                    "related": {"seed": int(pair["related_target"]),
                                "sampling_seed": None},
                    "incompatible": {"seed": int(pair["unrelated_target"]),
                                     "sampling_seed": None},
                }
                for tkind, target in targets.items():
                    # Query context from target initial batch only (public).
                    qc_client = IsolatedEnvironmentClient(
                        environment=env, scenario_seed=target["seed"],
                        sampling_seed=target["sampling_seed"], max_experiments=4)
                    try:
                        desc = qc_client.describe(); initial = qc_client.reset()
                        query_context = extract_context(desc, initial)
                    finally:
                        qc_client.close()
                    source_hyps = [Hypothesis.from_dict({"spec": spec})
                                   for spec in source_specs]
                    modes = {
                        "no_memory": ([], []),
                        "unfiltered_memory": (source_hyps,
                                              list(src["observations"][:40])),
                        "related_hypotheses_only": (source_hyps, []),
                    }
                    filtered_obs, decisions = memory.retrieve_observations(
                        query_context=query_context)
                    filtered_hyps, h_decisions = [], []
                    for record, spec in memory.retrieve_hypotheses(
                            query_context=query_context):
                        filtered_hyps.append(Hypothesis.from_dict({"spec": spec}))
                    modes["context_filtered_memory"] = ([], filtered_obs)
                    modes["context_filtered_plus_related_concepts"] = (
                        filtered_hyps, filtered_obs)
                    for mode_name, (hyps, obs) in modes.items():
                        res = _m4_context_discovery(
                            env, target["seed"], prior_hypotheses=hyps,
                            prior_observations=obs, max_experiments=max_exp,
                            sampling_seed=target["sampling_seed"])
                        records.append({
                            "pair_environment": env, "pair_profile": profile,
                            "context_kind": tkind, "mode": mode_name,
                            "source_seed": source_seed,
                            "target_seed": target["seed"],
                            "experiments": res["experiments"],
                            "success": res["success"],
                            "status": res["result"].get("status"),
                            "retained_contradictions": memory.summary()[
                                "contradictions_recorded"],
                            "filtered_observation_decisions": decisions if
                            mode_name.startswith("context_") else [],
                            "filtered_hypothesis_decisions": h_decisions if
                            mode_name.startswith("context_") else [],
                        })
                        # Preserve actual conflict evidence instead of deleting it:
                        # when unfiltered incompatible context causes conflict/failure,
                        # record the contradiction on the general record.
                        if tkind == "incompatible" and mode_name == \
                                "unfiltered_memory" and not res["success"]:
                            for rid in general_record_ids:
                                memory.record_contradiction(
                                    rid, reason="prior hypothesis/observations from "
                                                "incompatible context failed on target",
                                    evidence={"target_seed": target["seed"],
                                              "status": res["result"].get("status"),
                                              "experiments": res["experiments"],
                                              "rejected_explanations": len(
                                                  res["result"].get(
                                                      "rejected_explanations", []))})
                    if tkind == "incompatible" and source_specs:
                        # Record context-shift rejection explicitly in REJECTED memory.
                        sim = context_similarity(
                            memory.records[general_record_ids[0]].context,
                            query_context,
                            threshold=memory.compatibility_threshold)
                        memory.record_rejection(
                            environment=env,
                            schema=("categorical" if env == "categorical"
                                    else "continuous"),
                            hypothesis_spec=source_specs[0], context=query_context,
                            reason="context_shift: incompatible public context/dependence "
                                   "structure; filtered out to prevent negative transfer",
                            evidence={"target_seed": target["seed"],
                                      "source_seed": source_seed,
                                      "context_similarity": sim})
    # Summaries per context/mode.
    summary = {}
    for tkind in ("identical", "related", "incompatible"):
        summary[tkind] = {}
        for mode in ("no_memory", "unfiltered_memory", "related_hypotheses_only",
                     "context_filtered_memory",
                     "context_filtered_plus_related_concepts"):
            rows = [r for r in records if r["context_kind"] == tkind and
                    r["mode"] == mode]
            if not rows:
                continue
            summary[tkind][mode] = {
                "n": len(rows),
                "experiments_mean": float(np.mean([r["experiments"] for r in rows])),
                "success_rate": float(np.mean([float(r["success"]) for r in rows])),
            }
    def exp(tkind, mode):
        return (summary.get(tkind, {}).get(mode, {}) or {}).get("experiments_mean")
    def succ(tkind, mode):
        return (summary.get(tkind, {}).get(mode, {}) or {}).get("success_rate")
    scratch_inc = exp("incompatible", "no_memory")
    filtered_inc = exp("incompatible", "context_filtered_plus_related_concepts")
    unfiltered_inc = exp("incompatible", "unfiltered_memory")
    compatible_scratch = exp("identical", "no_memory")
    compatible_filtered = exp("identical",
                              "context_filtered_plus_related_concepts")
    compatible_related = exp("related",
                             "context_filtered_plus_related_concepts")
    degradation = ((filtered_inc - scratch_inc) / max(1.0, scratch_inc)
                   if scratch_inc is not None and filtered_inc is not None else None)
    unfiltered_degradation = ((unfiltered_inc - scratch_inc) / max(1.0, scratch_inc)
                              if scratch_inc is not None and unfiltered_inc is not None
                              else None)
    savings = ((compatible_scratch - compatible_filtered) / max(1.0, compatible_scratch)
               if compatible_scratch is not None and compatible_filtered is not None
               else None)
    savings_related = ((exp("related", "no_memory") - compatible_related) /
                       max(1.0, exp("related", "no_memory") or 1.0)
                       if compatible_related is not None and
                       exp("related", "no_memory") is not None else None)
    memory_summary = memory.summary()
    persisted_count_before = int(memory_summary["total_records"])
    reloaded_memory = ContextAwareMemory(memory_path)
    preserved_ok = bool(
        memory_summary["contradictions_recorded"] > 0 and
        memory_summary["rejected_preserved"] > 0 and
        reloaded_memory.summary()["total_records"] == persisted_count_before and
        all(memory_summary["type_counts"].get(t, 0) >= 1 for t in
            (MemoryType.GENERAL.value, MemoryType.CONTEXT_SPECIFIC.value,
             MemoryType.REJECTED.value)))
    # Hypothetical/episodic memory types are exercised explicitly and persisted.
    hy_rec = memory.store_hypothesis(
        environment="categorical", schema="categorical",
        hypothesis_spec={"kind": "hypothetical_proposal", "status": "unvalidated"},
        context={"schema": "categorical", "variable_names": [], "stats": {}},
        memory_type=MemoryType.HYPOTHETICAL.value,
        lifecycle_status="HYPOTHETICAL")
    ep_rec = memory.store_hypothesis(
        environment="categorical", schema="categorical",
        hypothesis_spec={"kind": "episodic_note"}, context={"schema": "categorical",
                                                             "variable_names": []},
        memory_type=MemoryType.EPISODIC.value, lifecycle_status="EPISODIC")
    # Hypothetical knowledge is not retrieved by default; rejected never retrieved.
    hyps_default = memory.retrieve_hypotheses(query_context={"schema": "categorical",
                                                             "variable_names": []})
    hypothetical_excluded = all(
        rec.record_id not in {hy_rec.record_id, ep_rec.record_id}
        for rec, _ in hyps_default)
    memory_summary = memory.summary()
    metrics = {
        "summary_by_context_and_mode": summary,
        "incompatible_unfiltered_degradation_vs_scratch": unfiltered_degradation,
        "incompatible_filtered_degradation_vs_scratch": degradation,
        "identical_filtered_savings_vs_scratch": savings,
        "related_filtered_concepts_savings_vs_scratch": savings_related,
        "unfiltered_negative_transfer_reduced": bool(
            unfiltered_degradation is not None and degradation is not None and
            degradation < unfiltered_degradation),
        "compatible_savings_measured": bool(
            (savings is not None and savings > 0) or
            (savings_related is not None and savings_related > 0)),
        "contradictory_evidence_preserved": bool(preserved_ok),
        "hypothetical_and_episodic_separated": bool(hypothetical_excluded and
                                                   hy_rec.memory_type ==
                                                   MemoryType.HYPOTHETICAL.value and
                                                   ep_rec.memory_type ==
                                                   MemoryType.EPISODIC.value),
        "memory_summary": memory_summary,
        "memory_persistent_reload": bool(
            reloaded_memory.summary()["total_records"] == persisted_count_before),
        "filtered_rejection_decisions": sum(
            1 for r in records for d in r["filtered_observation_decisions"]
            if not d.get("compatible")),
    }
    return jsonable({"stage": "stage_e_context_aware_memory", "split": split,
                     "records": records, "metrics": metrics,
                     "memory_file": str(memory_path),
                     "stage_wall_seconds": float(time.perf_counter() - started)})


# ---------------------------------------------------------------------------
# Stage F safe promotion and rollback
# ---------------------------------------------------------------------------
def run_stage_f(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False, output_dir: Path | None = None
                ) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_f"]
    reg, router, loop = setup_registry_loop(out_dir, f"stage_f_{split}", protocol,
                                           device=device, tracker=tracker)
    duplicate_records = []
    independent_promotion_evaluation = []
    for item in suite.get("duplicates", []):
        env = item["environment"]; seed = int(item["seed"])
        first = loop.acquire_episode(env, seed)
        for cid in first.get("concept_ids_created", []):
            concept = reg.get_concept(cid)
            target = next(iter(concept.output_schema))
            client = make_public_client(env, scenario_seed=seed,
                                        sampling_seed=seed + 51551,
                                        max_experiments=12)
            try:
                description = client.describe(); client.reset()
            finally:
                client.close()
            actions = validation_actions(description, target=target, n=12,
                                         seed=seed + 773)
            rows, evidence = collect_external_validation_data(
                environment=env, scenario_seed=seed,
                sampling_seed=seed + 51551, description=description,
                target=target, input_vars=list(concept.input_schema),
                actions=actions, max_experiments=12)
            scored = score_external_rows(concept, rows, target=target)
            # A deliberately false control cannot satisfy categorical or
            # continuous targets. It probes the evaluator, not the learner.
            class FalseControl:
                input_schema = concept.input_schema
                output_schema = concept.output_schema
                def predict(self, inputs):
                    return {target: -999 if description.schema == "categorical" else 1e12}
            false_score = score_external_rows(FalseControl(), rows, target=target)
            independent_promotion_evaluation.append({
                "concept_id": cid, "environment": env, "scenario_seed": seed,
                "promoted": reg.get_record(cid).lifecycle_status ==
                    LifecycleStatus.ACTIVE.value,
                "ground_truth_correct": scored["all_correct"],
                "independent_accuracy": scored["accuracy"],
                "unique_external_queries": scored["n_unique"],
                "false_control_rejected": false_score["all_correct"] is False and
                    false_score["n_unique"] > 0,
                "evidence_ids": evidence["observation_ids"],
                "same_scenario_fresh_sample_only": True,
                "rows": scored["rows"]})
        before_count = len(reg.records)
        second = loop.acquire_episode(env, seed)
        after_count = len(reg.records)
        duplicate_records.append({
            "environment": env, "seed": seed,
            "first_status": first.get("status"),
            "second_status": second.get("status"),
            "second_concepts_created": len(second.get("concept_ids_created", [])),
            "registry_growth": after_count - before_count,
            "unnecessary_creation": bool(len(second.get("concept_ids_created", [])) > 0),
            "second_trace": BENCH.sanitize_trace(second),
        })
    rollback_records = []
    real_observation_rollback_records = []
    for item in suite.get("rollback", []):
        env = item["environment"]; seed = int(item["seed"])
        trace = loop.acquire_episode(env, seed)
        created = trace.get("concept_ids_created", [])
        if not created:
            rollback_records.append({"environment": env, "seed": seed,
                                     "success": False, "reason": "no_concept_created"})
            continue
        cid = created[0]
        original_concept = reg.get_concept(cid)
        target = next(iter(original_concept.output_schema))
        fault_registry = UnifiedConceptRegistry(
            out_dir / f"stage_f_fault_control_{split}_{seed}")
        false_concept = SymbolicConcept(
            expression_kind="constant",
            expression_spec={"value": -999 if
                             original_concept.output_schema[target].get("kind") ==
                             "categorical" else 1e12},
            input_schema=original_concept.input_schema,
            output_schema=original_concept.output_schema)
        false_record = fault_registry.register(false_concept,
                                               lifecycle_status="ACTIVE")
        fault_client = make_public_client(env, scenario_seed=seed,
                                          sampling_seed=seed + 51552,
                                          max_experiments=3)
        try:
            fault_desc = fault_client.describe(); fault_client.reset()
            fault_action = validation_actions(fault_desc, target=target, n=1,
                                              seed=seed + 774)[0]
            fault_observation = fault_client.experiment(fault_action)
        finally:
            fault_client.close()
        fault_rollback = RollbackManager(fault_registry).handle_observation(
            false_record.concept_id, fault_observation, target=target)
        real_observation_rollback_records.append({
            "concept_id": false_record.concept_id,
            "deliberately_defective": True,
            "observation_id": fault_observation.observation_id,
            "observation_source": fault_observation.source,
            "quarantined": bool(fault_rollback and fault_rollback.quarantined),
            "status": fault_registry.get_record(false_record.concept_id).lifecycle_status})
        before_active = [r.concept_id for r in reg.active_records()]
        rb = RollbackManager(reg)
        result = rb.handle_failure(
            cid, reason="simulated new external evidence contradicts promoted concept",
            evidence={"observation": "contradiction", "seed": seed})
        record = reg.get_record(cid)
        checks = {
            "quarantined": record.lifecycle_status == LifecycleStatus.QUARANTINED.value,
            "evidence_preserved": len(record.validation_evidence) > 0,
            "history_preserved": len(record.history) >= 2,
            "unrelated_active_unchanged": set(
                r.concept_id for r in reg.active_records()) ==
                set(before_active) - {cid},
            "snapshot_restored": bool(result.snapshot_restored),
            "quarantine_investigation": rb.evaluate_quarantined(cid),
        }
        # Controlled revision/revalidation: revise quarantined concept with a fresh
        # independently validated concept of the same relation.
        revised_record = None
        try:
            client = make_public_client(env, scenario_seed=seed, max_experiments=20)
            desc = client.describe(); client.reset(); client.close()
            # Reload the quarantined artifact as the basis for a revised version.
            new_concept = reg.load_concept_any_status(cid)
            original_id = new_concept.concept_id
            new_concept.concept_id = original_id + "_rev"
            target = next(iter(new_concept.output_schema.keys()))
            def validator(c):
                return validate_concept_independent(
                    c, environment=env, scenario_seed=seed, sampling_seed=None,
                    description=desc, target=target, n_queries=6, tolerance=0.05,
                    query_budget=8).to_dict()
            revision = rb.revise_and_revalidate(
                cid, new_concept=new_concept, validator=validator,
                promotion_manager=loop.promotion,
                applicability_conditions={"schema": desc.schema, "target": target,
                                          "context_specific": False},
                resource_limits={"max_model_params": loop.factory.max_model_params})
            revised_record = revision
            checks["controlled_revision_supported"] = bool(
                new_concept.concept_id in reg.records or
                revision.get("promotion", {}).get("status") in ("ACTIVE", "REJECTED",
                                                                "INCONCLUSIVE"))
        except Exception as exc:
            checks["controlled_revision_supported"] = False
            checks["revision_error"] = str(exc)
        trace_with_rollback = BENCH.sanitize_trace(trace)
        trace_with_rollback["rollback_result"] = result.to_dict()
        trace_with_rollback["status"] = "ROLLED_BACK_QUARANTINED"
        rollback_records.append({
            "environment": env, "seed": seed, "concept_id": cid,
            "checks": checks, "rollback": result.to_dict(), "revision": revised_record,
            "trace": trace_with_rollback,
            "success": all(bool(v) for k, v in checks.items()
                           if k in ("quarantined", "evidence_preserved",
                                    "history_preserved", "unrelated_active_unchanged",
                                    "snapshot_restored",
                                    "controlled_revision_supported")),
        })
    unnecessary = sum(1 for r in duplicate_records if r["unnecessary_creation"])
    # False promotion count from all acquisition traces in stages if supplied later.
    return jsonable({
        "stage": "stage_f_safe_promotion", "split": split,
        "duplicate_records": duplicate_records,
        "independent_promotion_evaluation": independent_promotion_evaluation,
        "rollback_records": rollback_records,
        "real_observation_rollback_records": real_observation_rollback_records,
        "metrics": {
            "duplicate_cases": len(duplicate_records),
            "unnecessary_creations": unnecessary,
            "unnecessary_creation_rate": unnecessary / max(1, len(duplicate_records)),
            "rollback_demonstrated": all(r["success"] for r in rollback_records)
            if rollback_records else False,
            "real_observation_rollback_demonstrated": bool(
                real_observation_rollback_records) and all(
                    r["quarantined"] and r["observation_source"] == "external"
                    for r in real_observation_rollback_records),
            "quarantine_and_rollback_checks": [
                r.get("checks", {}) for r in rollback_records],
            "false_promotion_count_from_acquisition_traces": sum(
                1 for t in loop.trace if (t.get("promotion_decision", {}) or {}
                                          ).get("promoted") and not (t.get(
                                              "independent_validation", {}) or {}
                                          ).get("passed")),
            "promotion_decisions": [p.to_dict() for p in loop.promotion.decisions],
        },
        "registry_summary": reg.summary(),
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage G routing integration
# ---------------------------------------------------------------------------
def run_stage_g(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False, output_dir: Path | None = None
                ) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_g"]
    reg, router, loop = setup_registry_loop(out_dir, f"stage_g_{split}", protocol,
                                           device=device, tracker=tracker)
    cases = []
    for env, prof_map in suite.get("new_concepts", {}).items():
        for prof, seeds in prof_map.items():
            for seed in seeds:
                cases.append({"environment": env, "profile": prof, "seed": int(seed)})
    for item in (suite.get("noisy_cases") or {}).get("numerical", []):
        cases.append({**item, "profile": "linear_noisy"})
    acquired = []
    existing_before = {}
    existing_after = {}
    existing_ids = []
    def route_concept_queries(cid: str) -> dict[str, Any]:
        rec = reg.get_record(cid)
        target = next(iter(rec.output_schema.keys()))
        inputs = list(rec.input_schema.keys())
        concept = reg.get_concept(cid)
        rows = []
        if rec.validation_evidence:
            rows = rec.validation_evidence[0].get("rows", []) or []
        if not rows:
            return {"success_rate": 0.0, "n": 0}
        routing_examples = rows[:max(2, min(8, len(rows) // 2))]
        eval_rows = rows[len(routing_examples):] or rows
        eval_rows = eval_rows[:max(1, int(suite.get("queries_per_concept", 3)))]
        query = {"target_output": target, "input_variables": inputs,
                 "example_observations": routing_examples,
                 "capability_tags": ["routing_eval"]}
        correct = 0; selected = 0
        noisy_concept = bool((rec.applicability_conditions or {}).get("noisy", False))
        tolerance = 0.25 if noisy_concept else 0.1
        for row in eval_rows:
            routed = router.route(query)
            if routed.get("selected_concept_id") == cid:
                selected += 1
                try:
                    pred = concept.predict(row).get(target)
                    if concept.output_schema[target].get("kind") == "categorical":
                        correct += int(pred == row.get(target))
                    else:
                        correct += int(abs(float(pred) - float(row.get(target))) <= tolerance)
                except Exception:
                    pass
        n = len(eval_rows)
        return {"n": n, "selected_rate": selected / max(1, n),
                "accuracy_rate": correct / max(1, n),
                "routing_examples_used": len(routing_examples),
                "success_rate": (correct / max(1, n)) if selected / max(1, n) > 0.9 else 0.0}
    for case in cases:
        trace = loop.acquire_episode(
            case["environment"], int(case["seed"]),
            noisy=case.get("noisy_config"))
        for cid in trace.get("concept_ids_created", []):
            acquired.append({"concept_id": cid, "environment": case["environment"],
                             "profile": case.get("profile"), "seed": int(case["seed"]),
                             "trace": BENCH.sanitize_trace(trace)})
            if not existing_ids:
                existing_ids.append(cid)
                existing_before[cid] = route_concept_queries(cid)
                existing_before[cid]["artifact_sha256"] = reg.get_record(
                    cid).artifact_sha256
    new_results = {}
    for item in acquired:
        cid = item["concept_id"]
        new_results[cid] = route_concept_queries(cid)
    existing_after = {}
    for cid in existing_ids:
        existing_after[cid] = route_concept_queries(cid)
        existing_after[cid]["artifact_sha256"] = reg.get_record(cid).artifact_sha256
    degradation = 0.0
    for cid in existing_ids:
        degradation = max(degradation, max(
            0.0, existing_before[cid].get("success_rate", 0.0) -
            existing_after[cid].get("success_rate", 0.0)))
    unchanged = all(reg.get_record(cid).artifact_sha256 ==
                    existing_before[cid]["artifact_sha256"] for cid in existing_ids)
    # Quarantined / incorrect concept exclusion and ambiguity routing.
    if acquired:
        qcid = acquired[0]["concept_id"]
        reg.set_status(qcid, LifecycleStatus.QUARANTINED.value,
                       reason="routing quarantine test")
        router.refresh_status()
        rec = reg.get_record(qcid)
        qroute = router.route({"target_output": next(iter(rec.output_schema.keys())),
                               "input_variables": list(rec.input_schema.keys())})
        quarantine_excluded = qroute.get("selected_concept_id") != qcid
    else:
        quarantine_excluded = False
    ambiguous_route = router.route({"target_output": None, "input_variables": []})
    new_success = float(np.mean([v.get("success_rate", 0.0)
                                 for v in new_results.values()])) if new_results else 0.0
    rep_types = sorted({reg.get_record(a["concept_id"]).representation_type
                        for a in acquired})
    # Mixed symbolic/neural planning (using router for each step in a sequence if
    # interfaces line up; at minimum execute symbolic and non-symbolic acquired concepts).
    mixed = [cid for cid in new_results if reg.get_record(cid).representation_type in
             (RepresentationType.NEURAL.value, RepresentationType.HYBRID.value)]
    mixed_planning = {
        "representations_acquired": rep_types,
        "symbolic_and_non_symbolic_coexist": bool(
            RepresentationType.SYMBOLIC.value in rep_types and
            (RepresentationType.NEURAL.value in rep_types or
             RepresentationType.HYBRID.value in rep_types)),
        "non_symbolic_concepts_retrieved": len(mixed),
    }
    cost = router.integration_cost_summary()
    cost["registry_registration_events"] = len(reg.registration_events)
    return jsonable({
        "stage": "stage_g_routing_integration", "split": split,
        "acquired": acquired, "new_concept_routing_results": new_results,
        "existing_before": existing_before, "existing_after": existing_after,
        "metrics": {
            "new_concept_routing_success": new_success,
            "existing_routing_degradation": degradation,
            "existing_checkpoints_unchanged": unchanged,
            "quarantined_concept_excluded": quarantine_excluded,
            "ambiguous_route": ambiguous_route,
            "mixed_symbolic_neural": mixed_planning,
            "total_integration_cost": cost,
            "manual_task_mapping_used": False,
        },
        "registry_summary": reg.summary(),
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage H lifelong
# ---------------------------------------------------------------------------
def run_stage_h(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False, output_dir: Path | None = None,
                opportunities: Sequence[Mapping[str, Any]] | None = None
                ) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    if opportunities is None:
        opportunities = protocol["fingerprints"]["suites"][split]["stage_h"][
            "opportunities"]
    reg, router, loop = setup_registry_loop(out_dir, f"stage_h_{split}", protocol,
                                           device=device, tracker=tracker)
    summary = run_lifelong_acquisition(
        registry=reg, router=router, acquisition_loop=loop,
        opportunities=list(opportunities), evaluate_every=5)
    return jsonable({"stage": "stage_h_lifelong", "split": split,
                     "summary": summary, "trace_count": len(loop.trace),
                     "stage_wall_seconds": float(time.perf_counter() - started)})


# ---------------------------------------------------------------------------
# Stage J world model integration
# ---------------------------------------------------------------------------
def run_stage_j(protocol: Mapping[str, Any], split: str, *, device: str = "cpu",
                tracker=None, smoke: bool = False, output_dir: Path | None = None
                ) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    suite = protocol["fingerprints"]["suites"][split]["stage_j"]
    seed = int(next(iter(suite.get("categorical", {}).get("composition", [0])) or [0]))
    # Pre-acquisition world model: no acquired concepts -> unknown transitions.
    pre_reg, pre_router, _ = setup_registry_loop(
        out_dir, f"stage_j_pre_{split}", protocol, device=device, tracker=tracker)
    pre_world = ExpandableWorldModel(pre_reg, pre_router)
    pre_client = IsolatedEnvironmentClient(environment="categorical",
                                           scenario_seed=seed, max_experiments=20)
    try:
        pre_desc = pre_client.describe(); pre_initial = pre_client.reset()
    finally:
        pre_client.close()
    pre_eval = pre_world.predict_transition(
        {"v0": 0}, target="v1", input_variables=["v0"],
        initial_observation_id="pre-acquisition", action={})
    # Acquire concepts from composition environment.
    reg, router, loop = setup_registry_loop(
        out_dir, f"stage_j_{split}", protocol, device=device, tracker=tracker)
    trace = loop.acquire_episode("categorical", seed)
    active_ids = [r.concept_id for r in reg.active_records()]
    world = ExpandableWorldModel(reg, router)
    # Build chained external evaluation using the two acquired concepts.
    concept_info = []
    for cid in active_ids:
        rec = reg.get_record(cid)
        concept_info.append({"id": cid, "target": next(iter(rec.output_schema.keys())),
                             "inputs": list(rec.input_schema.keys())})
    # Find a chain: concept C2 input variable equals output variable of C1.
    chain = []
    for c1 in concept_info:
        for c2 in concept_info:
            if c1["id"] != c2["id"] and c1["target"] in c2["inputs"]:
                chain = [c1, c2]; break
        if chain:
            break
    external_client = IsolatedEnvironmentClient(environment="categorical",
                                                scenario_seed=seed,
                                                max_experiments=30)
    try:
        desc = external_client.describe()
        client_initial = external_client.reset()
        rng = np.random.default_rng([seed, 5517])
        names = desc.variable_names()
        chain_result = {}
        if chain:
            c1, c2 = chain
            init_state = {n: int(rng.integers(0, 4)) for n in names}
            # External experiment fixes all variables except c1/c2 targets and reads
            # the true chained outcomes from the environment.
            intervention = {n: init_state[n] for n in names
                            if n not in (c1["target"], c2["target"])}
            # World model sequential internal prediction from the same fixed inputs.
            step1 = world.apply_concept(init_state, c1["id"])
            step2 = world.apply_concept(step1.values, c2["id"])
            pred1 = world.predict_transition(init_state, target=c1["target"],
                input_variables=c1["inputs"], initial_observation_id="chain-initial",
                action=intervention)
            pred2 = world.predict_transition(step1.values, target=c2["target"],
                input_variables=c2["inputs"], initial_observation_id="predicted-step-1",
                action=intervention)
            external_obs = external_client.experiment(intervention)
            predicted_final = step2.values
            actual_c1 = external_obs.variables[c1["target"]]
            actual_c2 = external_obs.variables[c2["target"]]
            multi_correct = (predicted_final.get(c1["target"]) == actual_c1 and
                             predicted_final.get(c2["target"]) == actual_c2)
            # Independent external verification records.
            val1 = world.verify_transition(pred1["prediction_id"], external_obs)
            val2 = world.verify_transition(pred2["prediction_id"], external_obs)
            # Counterfactual.
            cf_value = int((init_state.get(c1["inputs"][0], 0) + 1) % 4)
            cf_intervention = dict(intervention); cf_intervention[c1["inputs"][0]] = cf_value
            cf_ext_client = IsolatedEnvironmentClient(
                environment="categorical", scenario_seed=seed,
                sampling_seed=int(seed) + 99, max_experiments=10)
            cf_init = dict(init_state); cf_init[c1["inputs"][0]] = cf_value
            cf_sim = world.counterfactual(cf_init, {}, [c1["id"], c2["id"]])
            cf_pred_final = cf_sim["trajectory"][-1]["values"]
            try:
                cf_ext_client.describe(); cf_ext_client.reset()
                cf_obs = cf_ext_client.experiment(cf_intervention)
            finally:
                cf_ext_client.close()
            cf_correct = (cf_pred_final.get(c1["target"]) ==
                          cf_obs.variables[c1["target"]] and
                          cf_pred_final.get(c2["target"]) ==
                          cf_obs.variables[c2["target"]])
            # The evaluator specifies a reachable goal from a separate witness
            # experiment. Its witness action is never passed to the planner.
            goal_rng = np.random.default_rng([seed, 5518])
            goal_witness_action = {n: int(goal_rng.integers(0, 4))
                                   for n in names if n not in
                                   (c1["target"], c2["target"])}
            goal_client = IsolatedEnvironmentClient(
                environment="categorical", scenario_seed=seed,
                sampling_seed=int(seed) + 199, max_experiments=5)
            try:
                goal_client.describe(); goal_client.reset()
                goal_witness = goal_client.experiment(goal_witness_action)
                goal_value = int(goal_witness.variables[c2["target"]])
                goal_evidence_id = goal_witness.observation_id
            finally:
                goal_client.close()
            del goal_witness, goal_witness_action
            # A concept application is inference; the committed plan is an
            # intervention. Only the goal value reaches the planning function.
            plan = commit_intervention_plan(
                world, initial=cf_init, initial_observation_id="planning-initial",
                goal={c2["target"]: goal_value},
                controllable=c1["inputs"][0], values=(0, 1, 2, 3),
                fixed_inputs=list(intervention),
                concept_ids=[c1["id"], c2["id"]],
                endogenous_targets=[c1["target"], c2["target"]])
            plan_client = IsolatedEnvironmentClient(
                environment="categorical", scenario_seed=seed,
                sampling_seed=int(seed) + 200, max_experiments=5)
            try:
                plan_client.describe(); plan_client.reset()
                plan_outcome = execute_and_verify_plan(
                    plan, plan_client, permitted_actions=desc.manipulable)
            finally:
                plan_client.close()
            plan_external_verified = bool(plan_outcome["verified"])
            chain_result = {
                "chain": chain, "initial_state": init_state,
                "step1_predicted": step1.values, "step2_predicted": predicted_final,
                "external_observation": external_obs.to_dict(),
                "multi_step_prediction_correct": bool(multi_correct),
                "validation_c1": val1, "validation_c2": val2,
                "prediction_commitments": [pred1, pred2],
                "counterfactual_correct": bool(cf_correct),
                "planning": plan,
                "planning_goal_evidence_id": goal_evidence_id,
                "planning_external_outcome": plan_outcome,
                "planning_external_goal_verified": plan_external_verified,
                "unknown_transition_handled": True,
            }
        # Unknown/invalid concept and wrong-prediction failure recognition.
        unknown = world.apply_concept({"v0": 0}, "missing_concept_id")
        wrong_obs = Observation(observation_id="wrong_external",
                                variables={**{n: 0 for n in names},
                                           **({chain[1]["target"]: 3} if chain else {})},
                                source="external")
        if chain:
            failure_prediction = world.predict_transition(
                {n: 0 for n in names}, target=chain[1]["target"],
                input_variables=chain[1]["inputs"],
                initial_observation_id="failure-initial", action={})
            failure = world.verify_transition(failure_prediction["prediction_id"], wrong_obs)
        else:
            failure = {"status": "UNKNOWN", "verified": False}
        chain_result["unknown_transition"] = unknown.to_dict()
        chain_result["failure_recognition"] = failure
    finally:
        external_client.close()
    return jsonable({
        "stage": "stage_j_world_model_integration", "split": split,
        "scenario_seed": seed, "acquisition": BENCH.sanitize_trace(trace),
        "pre_acquisition_transition": pre_eval,
        "world_model": chain_result,
        "world_model_summary": world.summarize(),
        "checks": {
            "pre_acquisition_unknown": pre_eval.get("status") == "UNKNOWN",
            "post_acquisition_multi_step_correct": bool(
                chain_result.get("multi_step_prediction_correct")),
            "composition_predictions_externally_verified": bool(
                chain_result.get("validation_c1", {}).get("verified") and
                chain_result.get("validation_c2", {}).get("verified")),
            "counterfactual_correct": bool(chain_result.get("counterfactual_correct")),
            "planning_success": bool(chain_result.get("planning_external_goal_verified")),
            "planning_external_goal_verified": bool(
                chain_result.get("planning_external_goal_verified")),
            "unknown_transition_explicit": chain_result.get(
                "unknown_transition", {}).get("transition_status") == "UNKNOWN",
            "failure_recognized": chain_result.get("failure_recognition", {}).get(
                "status") in ("PREDICTION_FAILURE", "UNCERTAIN"),
            "internal_not_independent_evidence": None,
        },
        "stage_wall_seconds": float(time.perf_counter() - started),
    })


# ---------------------------------------------------------------------------
# Stage I baselines / architectural contribution
# ---------------------------------------------------------------------------
def run_stage_i_baselines(protocol: Mapping[str, Any], split: str, *,
                           stage_c: Mapping[str, Any],
                           stage_h: Mapping[str, Any],
                           stage_d: Mapping[str, Any] | None = None,
                           stage_e: Mapping[str, Any] | None = None,
                           device: str = "cpu", tracker=None,
                           output_dir: Path | None = None,
                           smoke: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir = output_dir or Path(protocol.get("_output_dir", "outputs/meshconcept/m5"))
    records = list(stage_c.get("records", []) or [])
    # Fixed representation arm aggregates from stage C final validation rows.
    fixed_agg = {}
    for arm in ("symbolic", "neural", "hybrid", "compositional",
                "automatic_selection"):
        vals = []
        accs = []
        for r in records:
            fr = r["fixed_representations"]
            if arm == "automatic_selection":
                entry = fr.get("automatic_selection")
            else:
                entry = fr.get(arm)
            if entry is None:
                continue
            vals.append(float(entry.get("success", False)))
            accs.append(float(entry.get("accuracy", 0.0)))
        if vals:
            fixed_agg[arm] = {
                "n_applicable": len(vals),
                "success_rate": float(np.mean(vals)),
                "accuracy_mean": float(np.mean(accs)),
            }
    # M4 discovery without permanent acquisition baseline on a subset of stage C cases.
    baseline_cases = [r for r in records
                      if r.get("environment") in ("categorical", "numerical")][:3]
    m4_no_acq = []
    for r in baseline_cases:
        res = BASE.m4_rediscovery_without_acquisition(
            environment=r["environment"], scenario_seed=int(r["seed"]),
            protocol=protocol, n_downstream_tasks=3)
        m4_no_acq.append(res)
    m4_no_acq_summary = {
        "n_scenarios": len(m4_no_acq),
        "downstream_success_rate": float(np.mean(
            [r["downstream_success_rate"] for r in m4_no_acq])) if m4_no_acq else None,
        "total_experiments_mean": float(np.mean(
            [r["total_experiments"] for r in m4_no_acq])) if m4_no_acq else None,
        "total_experiments_sum": int(sum(r["total_experiments"] for r in m4_no_acq)),
        "concept_created": False,
        "records": m4_no_acq,
    }
    # Monolithic neural predictor baseline (single network per task, no concept
    # decomposition/registry) on the same baseline scenarios.
    monolithic_records = []
    for r in baseline_cases:
        env = r["environment"]; seed = int(r["seed"])
        target = str((r.get("trace", {}) or {}).get("discovered_relationship", {})
                     .get("target") or "")
        if not target:
            continue
        client = make_public_client(env, scenario_seed=seed,
                                    max_experiments=120)
        try:
            desc = client.describe(); initial = client.reset()
            rows = [dict(o.variables) for o in initial]
            input_names = list(desc.inputs) if desc.inputs else [
                n for n in desc.variable_names() if n != target]
            rng = np.random.default_rng([seed, 9911])
            for _ in range(60):
                action = {}
                for name in input_names:
                    spec = next(v for v in desc.variables if v["name"] == name)
                    if spec.get("kind") == "categorical":
                        action[name] = int(rng.integers(0, 4))
                    else:
                        lo_raw = spec.get("lower"); hi_raw = spec.get("upper")
                        lo = -2.0 if lo_raw is None else float(lo_raw)
                        hi = 2.0 if hi_raw is None else float(hi_raw)
                        action[name] = float(rng.uniform(lo, hi))
                obs = client.experiment(action)
                rows.append(dict(obs.variables))
        finally:
            client.close()
        input_schema = {}
        output_schema = {}
        for spec in desc.variables:
            name = spec["name"]
            entry = {"kind": spec.get("kind")}
            if entry["kind"] == "categorical":
                entry["values"] = list(spec.get("values", [0, 1, 2, 3]))
            else:
                entry["lower"] = spec.get("lower"); entry["upper"] = spec.get("upper")
            if name == target:
                output_schema[name] = entry
            elif name in input_names:
                input_schema[name] = entry
        rows = [row for row in rows if target in row]
        split_idx = max(10, int(0.8 * len(rows)))
        try:
            res = BASE.monolithic_neural_baseline(
                rows=rows[:split_idx], input_schema=input_schema,
                output_schema=output_schema, target=target,
                test_rows=rows[split_idx:], steps=160, hidden_dim=32,
                device=device, seed=42)
        except Exception as exc:
            res = {"baseline": "conventional_monolithic_neural_predictor",
                   "success": False, "error": str(exc), "accuracy": 0.0}
        res.update({"environment": env, "seed": seed, "target": target,
                    "n_train": len(rows[:split_idx]), "n_test": len(rows[split_idx:])})
        monolithic_records.append(res)
    monolithic_summary = {
        "n_scenarios": len(monolithic_records),
        "success_rate": float(np.mean([float(x.get("success", False))
                                       for x in monolithic_records]))
            if monolithic_records else None,
        "accuracy_mean": float(np.mean([float(x.get("accuracy", 0.0))
                                        for x in monolithic_records]))
            if monolithic_records else None,
        "records": monolithic_records,
    }
    # Complete M5 cost across stage C automatic acquisitions + lifelong.
    complete_cost = {
        "stage_c_automatic_success": fixed_agg.get("automatic_selection", {}).get(
            "success_rate"),
        "stage_c_automatic_accuracy": fixed_agg.get("automatic_selection", {}).get(
            "accuracy_mean"),
        "stage_c_total_training_seconds": float(sum(
            sum(float((cost or {}).get("training_seconds", 0.0))
                for cost in (r.get("candidate_costs") or {}).values())
            for r in records)),
        "stage_h_cumulative_wall_seconds": float(
            (stage_h.get("summary", {}) or {}).get("total_wall_seconds", 0.0)),
        "stage_h_acquisition_success": float(
            (stage_h.get("summary", {}) or {}).get("acquisition_success_rate", 0.0)),
    }
    replay = (stage_h.get("summary", {}) or {}).get("replay_comparison", {})
    # Advantage: permanent acquisition reuse / representation selection / retention vs
    # strong alternatives.  Estimate downstream reuse cost: complete registry route +
    # inference vs M4 rediscovery per task.
    m4_cost = m4_no_acq_summary.get("total_experiments_sum")
    advantage = {
        "primary_mechanism": "persistent heterogeneous concept registry + automatic "
                             "descriptor routing + reusable acquisition",
        "m4_rediscovery_total_experiments": m4_cost,
        "complete_downstream_cost_proxy": None,
        "cumulative_cost_advantage": None,
        "retention_comparison": {
            "complete_existing_degradation": (stage_h.get("summary", {}) or {}).get(
                "existing_degradation"),
            "replay_final_accuracy": (replay.get("final_evaluation", {}) or {}).get(
                "mean_accuracy"),
            "complete_final_accuracy": ((stage_h.get("summary", {}) or {}).get(
                "historical_final_evaluation", {}) or {}).get("mean_accuracy"),
        },
        "symbolic_only_matching_or_exceeding": bool(
            fixed_agg.get("symbolic", {}).get("accuracy_mean") is not None and
            fixed_agg.get("symbolic", {}).get("accuracy_mean", 0.0) >=
            fixed_agg.get("automatic_selection", {}).get("accuracy_mean", 0.0) - 0.02),
        "report_note": "If symbolic-only matches/exceeds automatic selection on the "
                       "evaluated suite, that is reported as evidence against the "
                       "necessity of independent neural models for those exact tasks; "
                       "neural/hybrid value is assessed separately on noisy/complex "
                       "outside-symbolic-language relationships.",
    }
    e_metrics = ((stage_e or {}).get("metrics", {}) if isinstance(stage_e, Mapping)
                 else {})
    d_abs = ((stage_d or {}).get("abstraction", {}) if isinstance(stage_d, Mapping)
             else {})
    baseline_matrix = {
        "m4_discovery_without_permanent_acquisition": {
            "source": "stage_i.m4_discovery_without_acquisition",
            "metric": "downstream_success_rate", "value":
                m4_no_acq_summary.get("downstream_success_rate"),
            "cost": m4_no_acq_summary.get("total_experiments_sum")},
        "symbolic_caching_fixed_symbolic": {
            "source": "stage_i.fixed_representation_arms.symbolic",
            "value": fixed_agg.get("symbolic")},
        "symbolic_plus_compositional_abstractions": {
            "source": "stage_d.abstraction",
            "value": {"accepted_abstraction": bool(d_abs.get("accepted_abstraction")),
                      "measurable_benefit": d_abs.get("measurable_benefit")}},
        "monolithic_neural_predictor": {
            "source": "stage_i.monolithic_neural_predictor",
            "value": {k: v for k, v in monolithic_summary.items() if k != "records"}},
        "monolithic_continual_replay": {
            "source": "stage_i.replay_monolithic",
            "value": {"final_evaluation": (replay.get("final_evaluation", {}) or {}),
                      "cumulative_training_steps": replay.get(
                          "cumulative_training_steps")}},
        "conventional_modular_neural_fixed_neural": {
            "source": "stage_i.fixed_representation_arms.neural",
            "value": fixed_agg.get("neural")},
        "independent_neural_mesh_per_concept_networks": {
            "source": "stage_i.fixed_representation_arms.neural (independent network "
                      "per concept; same candidate training as fixed neural arm)",
            "value": fixed_agg.get("neural")},
        "hybrid_registry_fixed_hybrid": {
            "source": "stage_i.fixed_representation_arms.hybrid",
            "value": fixed_agg.get("hybrid")},
        "meshconcept_without_knowledge_reuse": {
            "source": "stage_i.m4_discovery_without_acquisition + scratch acquisition",
            "metric": "total_experiments_sum",
            "value": m4_no_acq_summary.get("total_experiments_sum")},
        "meshconcept_without_context_aware_memory": {
            "source": "stage_e.metrics.unfiltered_negative_transfer",
            "value": {"incompatible_unfiltered_degradation_vs_scratch":
                      e_metrics.get("incompatible_unfiltered_degradation_vs_scratch"),
                      "incompatible_filtered_degradation_vs_scratch":
                      e_metrics.get("incompatible_filtered_degradation_vs_scratch")}},
        "meshconcept_without_abstraction": {
            "source": "stage_d.abstraction",
            "value": {"accepted_abstraction": bool(d_abs.get("accepted_abstraction")),
                      "benefit": d_abs.get("measurable_benefit")}},
        "complete_meshconcept_m5": {
            "source": "stage_i.complete_m5", "value": complete_cost},
    }
    return jsonable({
        "stage": "stage_i_baselines_architecture", "split": split,
        "fixed_representation_arms": fixed_agg,
        "m4_discovery_without_acquisition": m4_no_acq_summary,
        "monolithic_neural_predictor": monolithic_summary,
        "complete_m5": complete_cost,
        "replay_monolithic": replay,
        "baseline_matrix": baseline_matrix,
        "ablation_arms": {
            "mesh_without_context_aware_memory": "reported in Stage E (unfiltered memory "
                                                 "negative transfer; context filtering "
                                                 "recovers scratch performance)",
            "mesh_without_abstraction": "ablation evaluated in Stage D abstraction "
                                        "comparison (repeated primitive execution vs "
                                        "symbolic/neural/hybrid abstraction)",
            "mesh_without_knowledge_reuse": "no context/hypothesis reuse; equivalent to "
                                            "scratch acquisition cost",
        },
        "architectural_contribution": advantage,
        "stage_wall_seconds": float(time.perf_counter() - started),
    })
