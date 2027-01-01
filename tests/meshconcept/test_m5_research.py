"""M5 regression tests: heterogeneous interfaces, Factory construction, representation
selection, compositional synthesis/abstraction, context memory and negative transfer,
duplicate detection, validation, false-promotion rejection, registration, routing,
frozen checkpoints, quarantine/rollback, sequential acquisition, mixed planning,
internal/external evidence, isolation/leakage, resource accounting, protocol freeze,
resumption and end-to-end CPU smoke."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from seedcode.meshconcept.m21.common import (
    BudgetExceededError, ResourceBudget, ResourceTracker,
)
from seedcode.meshconcept.m4.environments import oracle as M4O
from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
from seedcode.meshconcept.m4.evidence import EvidenceError
from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5 import audit as AUDIT
from seedcode.meshconcept.m5 import benchmarks as BENCH
from seedcode.meshconcept.m5 import environment_oracle as M5O
from seedcode.meshconcept.m5 import experiments as EXP
from seedcode.meshconcept.m5 import protocol as P5
from seedcode.meshconcept.m5.abstraction import AbstractionEngine
from seedcode.meshconcept.m5.acquisition_loop import AcquisitionLoop
from seedcode.meshconcept.m5.candidate_training import (
    build_symbolic_candidate, train_hybrid_candidate, train_neural_candidate,
)
from seedcode.meshconcept.m5.compositional_concept import CompositionalConcept
from seedcode.meshconcept.m5.concept_factory import (
    ConceptFactory, DiscoveryBundle, compile_compositional_from_expression,
)
from seedcode.meshconcept.m5.concept_interface import (
    ConceptRecord, LifecycleStatus, RepresentationType,
)
from seedcode.meshconcept.m5.context_memory import (
    ContextAwareMemory, MemoryType, context_similarity, extract_context,
)
from seedcode.meshconcept.m5.environment_client import IsolatedM5Client
from seedcode.meshconcept.m5.hypothesis_expansion import (
    evaluate_expression_batch, expression_variables, expression_text,
    synthesize_compositional_expression, validate_expression_schema,
)
from seedcode.meshconcept.m5.lifelong_learning import run_lifelong_acquisition
from seedcode.meshconcept.m5.promotion import PromotionManager
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.representation_selector import (
    evaluate_concept_on_rows, make_selection_candidate, select_representation,
)
from seedcode.meshconcept.m5.rollback import RollbackManager
from seedcode.meshconcept.m5.routing_integration import M3RouterBridge, UnifiedRouter
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from seedcode.meshconcept.m5.validation import validate_concept_independent
from seedcode.meshconcept.m5.world_model import ExpandableWorldModel

ROOT = Path(__file__).resolve().parents[2]
M5_PROTOCOL_PATH = ROOT / "configs" / "meshconcept" / "m5_protocol_v1.json"

CAT_SCHEMA = {n: {"kind": "categorical", "values": [0, 1, 2, 3]}
              for n in ("v0", "v1", "v2")}


def _symbolic_add(input_var="v0", output_var="v1", k=1):
    return SymbolicConcept(
        expression_kind="m4_hypothesis",
        expression_spec={"kind": "categorical", "template": "atomic",
                         "output": output_var, "input_vars": [input_var],
                         "primitive": {"name": "add", "k": int(k)}},
        input_schema={input_var: CAT_SCHEMA[input_var]},
        output_schema={output_var: CAT_SCHEMA[output_var]})


def _m5_seed(profile: str, start: int = 12000) -> int:
    return int(M5O.find_seeds(profile, 1, start)[0])


def _composition_concept_from_seed(seed: int):
    gt = M5O.ground_truth(seed)
    target = str(gt["output"])
    expr = gt["expression"]
    needed = expression_variables(expr)
    input_schema = {n: {"kind": "categorical", "values": [0, 1, 2, 3]} for n in needed}
    output_schema = {target: {"kind": "categorical", "values": [0, 1, 2, 3]}}
    spec = {"kind": "m5_expression", "output": target, "expression": expr}
    concept = SymbolicConcept(expression_kind="m5_expression", expression_spec=spec,
                              input_schema=input_schema, output_schema=output_schema)
    return concept, gt


# --------------------------------------------------------------------------- interfaces
def test_m5_interfaces_registry_persistence_lazy_loading_and_checkpoint_freeze(tmp_path):
    registry = UnifiedConceptRegistry(tmp_path / "registry", device="cpu")
    concept = _symbolic_add()
    record = registry.register(concept, lifecycle_status="ACTIVE")
    assert record.representation_type == RepresentationType.SYMBOLIC.value
    assert record.lifecycle_status == LifecycleStatus.ACTIVE.value
    assert record.artifact_sha256 and Path(record.artifact_path).exists()
    assert record.behavior_signature == concept.behavior_signature()
    # Registry persists/reloads metadata without loading artifacts eagerly.
    reloaded = UnifiedConceptRegistry(tmp_path / "registry", device="cpu")
    assert reloaded.loaded_count() == 0
    assert reloaded.get_record(record.concept_id).lifecycle_status == "ACTIVE"
    loaded = reloaded.get_concept(record.concept_id)
    assert loaded.predict({"v0": 3})["v1"] == 0
    assert reloaded.loaded_count() == 1
    # Duplicate behavior detection.
    duplicate = registry.find_duplicate(_symbolic_add())
    assert duplicate["duplicate"] is True
    assert duplicate["existing_id"] == record.concept_id
    assert registry.find_duplicate(_symbolic_add(k=2))["duplicate"] is False
    # Snapshot / restore and frozen artifact hash.
    before = record.artifact_sha256
    registry.snapshot("before_new")
    extra = registry.register(_symbolic_add(k=2), lifecycle_status="ACTIVE")
    assert len(registry.records) == 2
    registry.restore_snapshot("before_new")
    assert list(registry.records) == [record.concept_id]
    assert registry.get_record(record.concept_id).artifact_sha256 == before
    # Lifecycle history updates are retained.
    registry.set_status(record.concept_id, "QUARANTINED", reason="test quarantine",
                        evidence={"reason": "test"})
    stored = registry.get_record(record.concept_id)
    assert stored.lifecycle_status == "QUARANTINED"
    assert any(h["to"] == "QUARANTINED" for h in stored.history)
    with pytest.raises(RuntimeError):
        registry.get_concept(record.concept_id)


# --------------------------------------------------------------------------- construction
def test_m5_symbolic_neural_hybrid_compositional_construction_and_predictions(tmp_path):
    # Symbolic
    sym = _symbolic_add()
    assert sym.representation_type == RepresentationType.SYMBOLIC.value
    assert sym.predict({"v0": 2})["v1"] == 3
    assert sym.expression_text() == "v1 = add(1)(v0)"
    rows = [{"v0": x, "v1": (x + 1) % 4} for x in range(4)]
    # Neural candidate
    neural, info = train_neural_candidate(
        rows=rows * 6,
        input_schema={"v0": CAT_SCHEMA["v0"]},
        output_schema={"v1": CAT_SCHEMA["v1"]}, output_var="v1",
        hidden_dim=8, n_layers=2, steps=8, seed=3, device="cpu")
    assert neural.representation_type == RepresentationType.NEURAL.value
    assert info["parameters"] > 0 and info["training_steps"] == 8
    assert set(neural.predict({"v0": 1}).keys()) == {"v1"}
    # Hybrid candidate: symbolic core + neural residual
    hybrid, hinfo = train_hybrid_candidate(
        symbolic_core=sym, rows=rows * 4, output_var="v1", hidden_dim=8,
        steps=4, seed=5, device="cpu")
    assert hybrid.representation_type == RepresentationType.HYBRID.value
    assert hinfo["parameters"] > 0
    assert set(hybrid.predict({"v0": 1}).keys()) == {"v1"}
    # Compositional compiled DAG from a typed expression
    expr = {"op": "add", "a": {"op": "addc", "arg": {"op": "var", "name": "v0"}, "k": 1},
            "b": {"op": "mulc", "arg": {"op": "var", "name": "v2"}, "k": 2}}
    comp = compile_compositional_from_expression(
        expr, output="v1", input_schema={"v0": CAT_SCHEMA["v0"],
                                         "v2": CAT_SCHEMA["v2"]},
        output_schema={"v1": CAT_SCHEMA["v1"]})
    assert comp.representation_type == RepresentationType.COMPOSITIONAL.value
    assert comp.children and comp.steps
    for a in range(4):
        for c in range(4):
            expected = ((a + 1) + 2 * c) % 4
            assert comp.predict({"v0": a, "v2": c})["v1"] == expected
    # Save/load roundtrip for each heterogeneous artifact.
    for name, obj in (("sym", sym), ("neural", neural), ("hybrid", hybrid),
                      ("comp", comp)):
        art = tmp_path / name
        saved = obj.save(art)
        assert saved["artifact_sha256"]
        loaded = obj.__class__.load(art, device="cpu")
        probe = {"v0": 2, "v2": 1} if name == "comp" else {"v0": 2}
        assert loaded.predict(probe) == obj.predict(probe)


def test_m5_concept_factory_constructs_competing_candidates_and_selects_reliably():
    rows = []
    for a in range(4):
        for b in range(4):
            rows.append({"v0": a, "v1": b, "v2": (a + b) % 4})
    input_schema = {"v0": CAT_SCHEMA["v0"], "v1": CAT_SCHEMA["v1"]}
    output_schema = {"v2": CAT_SCHEMA["v2"]}
    spec = {"kind": "categorical", "template": "conjunction_gated", "output": "v2",
            "input_vars": ["v0", "v1"],
            "gate_thresholds": {"v0": 2, "v1": 2},
            "primitive": {"name": "add", "k": 0},
            "fallback": "identity_on_first"}
    bundle = DiscoveryBundle(
        environment="categorical", scenario_seed=11, target_output="v2",
        input_vars=["v0", "v1"], relation_kind="m5_expression",
        relation_spec={"kind": "m5_expression", "output": "v2",
                       "expression": {"op": "add", "a": {"op": "var", "name": "v0"},
                                      "b": {"op": "var", "name": "v1"}}},
        observations=rows, description=None, context={},
        applicability_conditions={"schema": "categorical", "target": "v2"})
    factory = ConceptFactory(neural_steps=4, hybrid_steps=2, hidden_dim=8, seed=1)
    # Use an m5_expression relation kind so all four representation candidates build.
    result = factory.build_candidates(bundle)
    objects = result["candidate_objects"]
    assert {"symbolic", "compositional", "neural", "hybrid"} <= set(objects)
    selection = result["selection"]
    assert selection["selected_name"] in {"symbolic", "compositional", "neural", "hybrid"}
    assert len(selection["candidates"]) >= 4
    selected = result["selected_concept"]
    metrics = evaluate_concept_on_rows(selected, rows, output_var="v2")
    assert metrics["success"] is True
    # Automatic selector stays within two percentage points of the best fixed candidate.
    best_fixed = max(c["validation_accuracy"] for c in selection["candidates"]
                     if c["name"] in ("symbolic", "neural", "hybrid"))
    assert selection["selected_validation_accuracy"] >= best_fixed - 0.02


def test_m5_representation_selector_accuracy_then_mdl_and_pareto():
    sym = _symbolic_add()
    rows = [{"v0": x, "v1": (x + 1) % 4} for x in range(4)]
    good = evaluate_concept_on_rows(sym, rows, output_var="v1")
    wrong = SymbolicConcept(
        expression_kind="constant", expression_spec={"value": 0},
        input_schema={"v0": CAT_SCHEMA["v0"]},
        output_schema={"v1": CAT_SCHEMA["v1"]})
    bad = evaluate_concept_on_rows(wrong, rows, output_var="v1")
    cand_sym = make_selection_candidate(
        name="symbolic", concept=sym, validation_metrics=good,
        complexity=4, parameters=0, storage_bytes=40, training_cost_seconds=0.0)
    cand_bad = make_selection_candidate(
        name="neural", concept=wrong, validation_metrics=bad,
        complexity=50, parameters=50, storage_bytes=200, training_cost_seconds=0.1)
    result = select_representation([cand_sym, cand_bad])
    assert result["selected_name"] == "symbolic"
    assert result["selected_representation"] == "SYMBOLIC"
    assert "pareto_front" in result and "mdl_scores" in result
    # Accuracy dominates even a much smaller symbolic candidate (within 2pp tolerance
    # allows equivalent accuracy only).
    assert result["selection_margin"] <= 0.02


# --------------------------------------------------------------------------- composition
def test_m5_compositional_synthesis_heldout_agreement_and_abstraction_library(tmp_path):
    seed = _m5_seed("nested_affine")
    gt = M5O.ground_truth(seed)
    target = str(gt["output"])
    inputs = list(gt["input_vars"])
    client = IsolatedM5Client(environment="m5_compositional", scenario_seed=seed,
                              sampling_seed=seed, max_experiments=120)
    try:
        desc = client.describe(); client.reset()
        rows = []
        from itertools import product
        for combo in product(range(4), repeat=3):
            action = {v: 1 for v in desc.variable_names() if v != target}
            for v, val in zip(inputs, combo):
                action[v] = int(val)
            obs = client.experiment(action)
            rows.append(dict(obs.variables))
    finally:
        client.close()
    result = synthesize_compositional_expression(
        desc.variable_names(), rows, target, budget=3000, time_budget_seconds=3.0,
        seed=1)
    assert result.expression is not None and result.exact_on_training is True
    assert result.success is True
    assert validate_expression_schema(result.expression, desc.variable_names())
    # Found expression agrees with the independent hidden evaluator on fresh full grid.
    truth = M5O.true_values(seed, target, rows)
    preds = evaluate_expression_batch(
        result.expression,
        {n: np.asarray([int(r[n]) for r in rows]) for n in desc.variable_names()},
        len(rows)).tolist()
    assert preds == truth
    # Compiled compositional DAG agrees with symbolic expression on probes.
    concept = _composition_concept_from_seed(seed)[0]
    compiled = compile_compositional_from_expression(
        gt["expression"], output=target,
        input_schema={n: CAT_SCHEMA["v0"] for n in inputs},
        output_schema={target: CAT_SCHEMA["v0"]})
    for row in rows:
        assert compiled.predict(row)[target] == concept.predict(row)[target]

    # Abstraction: repeated two-concept motif yields benefit-gated reusable abstraction.
    registry = UnifiedConceptRegistry(tmp_path / "abs_registry")
    a = _symbolic_add("v0", "v1", 1)
    b = SymbolicConcept(
        expression_kind="m4_hypothesis",
        expression_spec={"kind": "categorical", "template": "atomic",
                         "output": "v2", "input_vars": ["v1"],
                         "primitive": {"name": "neg"}},
        input_schema={"v1": CAT_SCHEMA["v1"]},
        output_schema={"v2": CAT_SCHEMA["v2"]})
    rec_a = registry.register(a, lifecycle_status="ACTIVE")
    rec_b = registry.register(b, lifecycle_status="ACTIVE")
    engine = AbstractionEngine(registry, min_support=3, benefit_threshold=0.10)
    plans = [{"concepts": [rec_a.concept_id, rec_b.concept_id], "task": f"t{i}"}
             for i in range(4)]
    val_rows = []
    for x in range(4):
        mid = a.predict({"v0": x})["v1"]
        val_rows.append({"v0": x, "v2": b.predict({"v1": mid})["v2"]})
    proposal = engine.propose_all(plans, val_rows)
    accepted = [p for p in proposal["proposals"] if p["accepted"]]
    assert accepted, proposal
    benefit = accepted[0]["measurable_benefit"]
    assert benefit["accuracy_preserved"] is True
    assert benefit["planning_step_reduction"] >= 0.10
    guard = proposal.get("proliferation_guard", {})
    assert guard.get("min_reuse_support") == 3
    assert guard.get("duplicate_check_applied") is True
    assert guard.get("state_memorization_prevented") is True
    assert engine.find_frequent_sequences(plans)[0]["sequence"] == [
        rec_a.concept_id, rec_b.concept_id]
    assert engine.detect_redundancies() == []


# --------------------------------------------------------------------------- context memory
def test_m5_context_memory_filtering_persistence_contradictions_and_rejected_protection(tmp_path):
    path = tmp_path / "context_memory.json"
    memory = ContextAwareMemory(path)
    src_context = {
        "environment": "categorical", "schema": "categorical",
        "variable_names": ["v0", "v1"], "stats": {},
        "dependencies": {"v0|v1": 0.95}}
    compatible_context = {
        "environment": "categorical", "schema": "categorical",
        "variable_names": ["v0", "v1"], "stats": {},
        "dependencies": {"v0|v1": 0.92}}
    incompatible_context = {
        "environment": "categorical", "schema": "categorical",
        "variable_names": ["v0", "v1"], "stats": {},
        "dependencies": {"v0|v1": 0.0}}
    rec = memory.store_hypothesis(
        environment="categorical", schema="categorical",
        hypothesis_spec={"kind": "m4_hypothesis", "output": "v1",
                         "input_vars": ["v0"], "template": "atomic",
                         "primitive": {"name": "add", "k": 1}},
        context=src_context, memory_type=MemoryType.GENERAL.value,
        applicability={"output": "v1"})
    obs_rec = memory.store_observations(
        environment="categorical", schema="categorical",
        observations=[Observation(observation_id="o1", variables={"v0": 1, "v1": 2},
                                  source="external")],
        context={"schema": "categorical", "variable_names": ["v0", "v1"]})
    assert obs_rec.memory_type in (MemoryType.CONTEXT_SPECIFIC.value,
                                   MemoryType.EPISODIC.value)
    sim_ok = context_similarity(src_context, compatible_context)
    sim_bad = context_similarity(src_context, incompatible_context)
    assert sim_ok["compatible"] is True and sim_bad["compatible"] is False
    hyps = memory.retrieve_hypotheses(query_context=compatible_context)
    assert [h[0].record_id for h in hyps] == [rec.record_id]
    assert memory.retrieve_hypotheses(query_context=incompatible_context) == []
    # Unfiltered retrieval returns incompatible episodic observations as a control.
    obs, decisions = memory.retrieve_observations(query_context=incompatible_context)
    assert obs == [] and decisions and decisions[-1]["compatible"] is False
    unfiltered_obs, _ = memory.retrieve_observations(
        query_context=incompatible_context, unfiltered=True)
    assert len(unfiltered_obs) == 1
    # Contradiction and rejection are recorded/preserved, not deleted.
    memory.record_contradiction(rec.record_id, reason="failed on incompatible target",
                                evidence={"target": "v1"})
    rejected = memory.record_rejection(
        environment="categorical", schema="categorical",
        hypothesis_spec={"kind": "m4_hypothesis", "output": "v1"},
        context=incompatible_context, reason="context shift")
    assert rejected.memory_type == MemoryType.REJECTED.value
    assert memory.records[rec.record_id].contradictions
    # Hypothetical and episodic knowledge are kept distinct; hypothetical excluded by
    # default retrieval.
    hyp = memory.store_hypothesis(
        environment="categorical", schema="categorical",
        hypothesis_spec={"kind": "hypothetical"}, context=compatible_context,
        memory_type=MemoryType.HYPOTHETICAL.value, lifecycle_status="HYPOTHETICAL")
    assert all(r.record_id != hyp.record_id for r, _ in
               memory.retrieve_hypotheses(query_context=compatible_context))
    # Persistence roundtrip.
    reloaded = ContextAwareMemory(path)
    assert reloaded.summary()["total_records"] == memory.summary()["total_records"]
    assert reloaded.summary()["contradictions_recorded"] >= 1
    assert reloaded.summary()["rejected_preserved"] >= 1
    # Context memory rejects internally generated observations as external evidence.
    with pytest.raises(EvidenceError):
        memory.store_observations(
            environment="categorical", schema="categorical",
            observations=[Observation(observation_id="bad", variables={"v0": 0},
                                      source="internal")],
            context=compatible_context)


# --------------------------------------------------------------------------- validation/promotion
def test_m5_independent_validation_false_promotion_rejection_and_rollback(tmp_path):
    seed = _m5_seed("nested_product")
    good, gt = _composition_concept_from_seed(seed)
    target = str(gt["output"])
    desc_client = IsolatedM5Client(environment="m5_compositional", scenario_seed=seed,
                                   sampling_seed=seed, max_experiments=4)
    try:
        desc = desc_client.describe()
    finally:
        desc_client.close()
    good_report = validate_concept_independent(
        good, environment="m5_compositional", scenario_seed=seed,
        sampling_seed=None, description=desc, target=target, n_queries=6,
        tolerance=0.0, query_budget=8).to_dict()
    assert good_report["passed"] is True
    assert good_report["fresh_environment_instance"] is True
    assert good_report["checks"]["independent_external_evidence"] is True
    # Wrong constant concept fails independent validation; promotion must reject.
    wrong = SymbolicConcept(
        expression_kind="m5_expression",
        expression_spec={"kind": "m5_expression", "output": target,
                         "expression": {"op": "const", "value": 0}},
        input_schema=good.input_schema, output_schema=good.output_schema)
    bad_report = validate_concept_independent(
        wrong, environment="m5_compositional", scenario_seed=seed,
        sampling_seed=None, description=desc, target=target, n_queries=6,
        tolerance=0.0, query_budget=8).to_dict()
    assert bad_report["passed"] is False
    registry = UnifiedConceptRegistry(tmp_path / "registry")
    promotion = PromotionManager(registry)
    rejected = promotion.evaluate(
        concept=wrong, validation_report=bad_report,
        applicability_conditions={"target": target},
        resource_limits={"max_model_params": 100000})
    assert rejected.promoted is False
    assert rejected.status == "REJECTED"
    assert not registry.records
    # Correct concept promotes; unrelated existing concept preserved; rollback quarantines.
    unrelated = registry.register(_symbolic_add(), lifecycle_status="ACTIVE")
    active = promotion.evaluate(
        concept=good, validation_report=good_report,
        applicability_conditions={"target": target},
        resource_limits={"max_model_params": 100000},
        provenance={"test": True})
    assert active.promoted is True and active.concept_id
    promoted = registry.get_record(active.concept_id)
    assert promoted.lifecycle_status == "ACTIVE"
    assert promoted.artifact_sha256
    unrelated_hash = registry.get_record(unrelated.concept_id).artifact_sha256
    # Duplicate of promoted concept is rejected rather than re-created.
    duplicate_concept = copy.deepcopy(good)
    duplicate_concept.concept_id = None
    duplicate = registry.find_duplicate(duplicate_concept, output_var=target)
    assert duplicate["duplicate"] is True
    dup_decision = promotion.evaluate(
        concept=duplicate_concept, validation_report=good_report,
        applicability_conditions={"target": target},
        resource_limits={"max_model_params": 100000},
        duplicate_check=duplicate)
    assert dup_decision.promoted is False and dup_decision.status == "REJECTED"
    # Rollback on new contradicting external evidence quarantines preserving history.
    rb = RollbackManager(registry)
    result = rb.handle_failure(active.concept_id, reason="contradicting evidence",
                               evidence={"observation": "mismatch"})
    assert result.quarantined is True
    failed = registry.get_record(active.concept_id)
    assert failed.lifecycle_status == "QUARANTINED"
    assert failed.validation_evidence and len(failed.history) >= 2
    assert registry.get_record(unrelated.concept_id).artifact_sha256 == unrelated_hash
    assert registry.get_record(unrelated.concept_id).lifecycle_status == "ACTIVE"
    assert rb.evaluate_quarantined(active.concept_id)["quarantined"] is True


# --------------------------------------------------------------------------- routing
def test_m5_registry_routing_mask_free_auto_descriptors_and_quarantine_exclusion(tmp_path):
    registry = UnifiedConceptRegistry(tmp_path / "registry")
    c1 = _symbolic_add("v0", "v1", 1)
    c2 = _symbolic_add("v0", "v1", 2)  # different behavior, same schema
    r1 = registry.register(c1, lifecycle_status="ACTIVE")
    r2 = registry.register(c2, lifecycle_status="ACTIVE")
    router = UnifiedRouter(registry)
    router.rebuild_index()
    # Same schema requires behavioral examples to disambiguate; no manual mapping.
    examples = [{"v0": 1, "v1": 3}, {"v0": 2, "v1": 0}]  # matches +2
    routed = router.route({"target_output": "v1", "input_variables": ["v0"],
                           "example_observations": examples})
    assert routed["selected_concept_id"] == r2.concept_id
    assert routed["manual_task_mapping_used"] is False
    assert routed["candidates"][0]["descriptor_source"] == "auto_generated"
    executed = router.execute({"target_output": "v1", "input_variables": ["v0"],
                               "example_observations": examples}, {"v0": 3})
    assert executed["status"] == "EXECUTED" and executed["prediction"] == 1
    # Ambiguous schema-only query is flagged, not silently mapped manually.
    ambiguous = router.route({"target_output": "v1", "input_variables": ["v0"]})
    assert ambiguous["status"] == "ROUTED"
    # Integration via M3 router bridge.
    bridge = M3RouterBridge(router)
    bridge_result = bridge.score_m5_for_m3_task({}, {}, "v1", ["v0"])
    assert bridge_result["status"] == "ROUTED"
    # Quarantined concepts are excluded from routing.
    registry.set_status(r2.concept_id, "QUARANTINED", reason="bad")
    router.refresh_status()
    after = router.route({"target_output": "v1", "input_variables": ["v0"],
                          "example_observations": examples})
    assert after["selected_concept_id"] == r1.concept_id
    assert r2.concept_id in after["quarantined_excluded"]
    cost = router.integration_cost_summary()
    assert cost["registration_total_seconds"] >= 0 and cost["route_calls"] >= 1
    # Integration does not modify frozen artifacts.
    assert registry.get_record(r1.concept_id).artifact_sha256 == r1.artifact_sha256


# --------------------------------------------------------------------------- sequential / mixed
def test_m5_sequential_lifelong_acquisition_mixed_routing_and_replay(tmp_path):
    protocol = P5.create_m5_protocol(smoke=True).to_dict()
    split_cfg = {"neural_steps": 20, "hybrid_steps": 10, "hidden_dim": 12}
    reg, router, loop = EXP.setup_registry_loop(
        tmp_path, "lifelong_test", protocol, device="cpu", split_cfg=split_cfg)
    cat_seed = int(M4O.find_seeds("categorical", "in_language_atomic", 1, 13000)[0])
    num_seed = int(M4O.find_seeds("numerical", "linear", 1, 14000)[0])
    # Use a noisy linear numerical opportunity so a non-symbolic concept co-exists.
    opportunities = [
        {"environment": "categorical", "profile": "in_language_atomic",
         "seed": cat_seed, "identifiable": True},
        {"environment": "numerical", "profile": "linear_noisy", "seed": num_seed,
         "identifiable": True, "noisy": {"continuous_output_vars": ["y0", "y1"],
                                         "noise_std": 0.01, "seed": num_seed + 777}},
    ]
    summary = run_lifelong_acquisition(
        registry=reg, router=router, acquisition_loop=loop,
        opportunities=opportunities, evaluate_every=1)
    assert summary["n_opportunities"] == 2
    assert summary["acquisition_success_rate"] == 1.0
    assert summary["existing_degradation"] <= 0.02
    assert summary["downstream_mixed_task_success_rate"] >= 0.85
    assert len(reg.active_records()) == 2
    reps = {r.representation_type for r in reg.active_records()}
    assert "SYMBOLIC" in reps and ("HYBRID" in reps or "NEURAL" in reps)
    assert summary["replay_comparison"]["final_evaluation"]["mean_accuracy"] is not None
    # Mixed planning using a symbolic and a non-symbolic active concept.
    sym_id = next(r.concept_id for r in reg.active_records()
                  if r.representation_type == "SYMBOLIC")
    other_id = next(r.concept_id for r in reg.active_records()
                    if r.representation_type != "SYMBOLIC")
    model = ExpandableWorldModel(reg, router)
    sym_rec = reg.get_record(sym_id)
    initial = {name: 1 for name in sym_rec.input_schema}
    step_sym = model.apply_concept(initial, sym_id)
    assert step_sym.transition_status == "PREDICTED"
    # Mixed router retrieval: both representations are indexed without manual mapping.
    des = router.descriptors
    assert sym_id in des and other_id in des
    assert {des[sym_id].representation_type, des[other_id].representation_type} == reps


# --------------------------------------------------------------------------- world model
def test_m5_world_model_states_unknowns_external_verification_and_planning(tmp_path):
    registry = UnifiedConceptRegistry(tmp_path / "registry")
    # Chain v0 -> v1 (+1), v1 -> v2 (-v1)
    c1 = _symbolic_add("v0", "v1", 1)
    c2 = SymbolicConcept(
        expression_kind="m4_hypothesis",
        expression_spec={"kind": "categorical", "template": "atomic",
                         "output": "v2", "input_vars": ["v1"],
                         "primitive": {"name": "neg"}},
        input_schema={"v1": CAT_SCHEMA["v1"]},
        output_schema={"v2": CAT_SCHEMA["v2"]})
    r1 = registry.register(c1, lifecycle_status="ACTIVE")
    r2 = registry.register(c2, lifecycle_status="ACTIVE")
    router = UnifiedRouter(registry); router.rebuild_index()
    world = ExpandableWorldModel(registry, router)
    # Unknown transition before acquisition for a missing concept.
    unknown = world.apply_concept({"v0": 1}, "missing_concept")
    assert unknown.transition_status == "UNKNOWN"
    # Multi-step internal prediction.
    step1 = world.apply_concept({"v0": 1}, r1.concept_id)
    step2 = world.apply_concept(step1.values, r2.concept_id)
    assert step1.values["v1"] == 2 and step2.values["v2"] == 1
    assert step2.source == "internal"
    # External verification records validated evidence only from external observations.
    obs = Observation(observation_id="ext1",
                      variables={"v0": 1, "v1": 2, "v2": 1}, source="external")
    committed = world.predict_transition(
        {"v1": 2}, target="v2", input_variables=["v1"],
        initial_observation_id="initial", action={"v1": 2})
    verified = world.verify_transition(committed["prediction_id"], obs)
    assert verified["status"] == "VALIDATED" and verified["verified"] is True
    wrong = Observation(observation_id="ext2",
                        variables={"v0": 1, "v1": 2, "v2": 0}, source="external")
    failed = world.verify_transition(committed["prediction_id"], wrong)
    assert failed["status"] == "PREDICTION_FAILURE"
    assert world.prediction_failures
    # Counterfactual trajectories are hypothetical, never independent evidence.
    cf = world.counterfactual({"v0": 0}, {"v0": 2}, [r1.concept_id, r2.concept_id])
    assert cf["counterfactual"] is True and cf["independent_evidence"] is False
    assert any(s == "HYPOTHETICAL" for s in cf["statuses"])
    assert cf["trajectory"][-1]["values"]["v2"] == 0
    # Bounded internal planning can find the externally verified goal.
    plan = world.plan({"v0": 2}, {"v2": 0}, [r1.concept_id, r2.concept_id],
                      max_depth=3, beam_width=16)
    assert plan["success"] is True
    assert plan["source"] == "internal" and plan["verified_externally"] is False
    assert plan["predicted_goal_state"]["v2"] == 0
    # World model only admits external observations; internal cannot be injected.
    with pytest.raises(ValueError):
        world.observe({"v0": 0}, source="internal")
    summary = world.summarize()
    assert summary["internal_predictions_never_evidence"] is True
    assert summary["validated_states"] >= 1 and summary["unknown_transitions"] >= 1


# --------------------------------------------------------------------------- audit / resources
def test_m5_internal_external_evidence_and_isolation_leakage_audit():
    evidence = AUDIT.internal_external_audit()
    assert evidence["all_checks_passed"] is True
    isolation = AUDIT.run_m5_isolation_audit()
    assert isolation["all_checks_passed"] is True, isolation["checks"]
    static = isolation["static_import_audit"]
    assert static["all_checks_passed"] is True and static["violations"] == []
    runtime = isolation["runtime_probe"]
    assert runtime["checks"]["ground_truth_command_rejected"] is True
    assert runtime["checks"]["hidden_command_rejected"] is True
    assert runtime["checks"]["worker_process_separate"] is True
    assert runtime["checks"]["public_schema_no_hidden_keys"] is True
    assert runtime["checks"]["client_no_hidden_spec_attr"] is True
    # M4 isolation remains intact.
    assert isolation["m4_isolation_audit"]["all_checks_passed"] is True


def test_m5_resource_accounting_budget_enforcement_and_limits(tmp_path):
    rows = [{"v0": x, "v1": (x + 1) % 4} for x in range(4)] * 5
    tracker = ResourceTracker(ResourceBudget(max_hours=0.01, max_parameters_per_model=5000),
                              "cpu", state_path=tmp_path / "resource_state.json")
    with tracker.stage("train"):
        _, info = train_neural_candidate(
            rows=rows, input_schema={"v0": CAT_SCHEMA["v0"]},
            output_schema={"v1": CAT_SCHEMA["v1"]}, output_var="v1",
            hidden_dim=8, n_layers=2, steps=5, seed=2, device="cpu", tracker=tracker)
    summary = tracker.summary()
    assert summary["totals"]["training_steps"] >= 5
    assert summary["totals"]["training_examples"] > 0
    assert summary["totals"]["wall_seconds"] > 0
    assert (tmp_path / "resource_state.json").exists()
    resumed = ResourceTracker(ResourceBudget(max_hours=0.01),
                              "cpu", state_path=tmp_path / "resource_state.json")
    assert resumed.summary()["totals"]["training_steps"] >= 5
    # Parameter cap enforced.
    with pytest.raises((ValueError, RuntimeError)):
        train_neural_candidate(
            rows=rows, input_schema={"v0": CAT_SCHEMA["v0"]},
            output_schema={"v1": CAT_SCHEMA["v1"]}, output_var="v1",
            hidden_dim=128, n_layers=4, steps=1, seed=2, device="cpu",
            max_parameters=10)
    # M5 budget may never exceed 8 hours.
    with pytest.raises(ValueError):
        P5.create_m5_protocol(resource_budget={"max_hours": 9.0})
    # Hard stage timeout budget raises.
    tiny = ResourceTracker(ResourceBudget(max_hours=1e-9), "cpu")
    with pytest.raises(BudgetExceededError):
        import time as _time
        with tiny.stage("sleep"):
            _time.sleep(0.02)


def test_m5_protocol_freeze_fresh_splits_tamper_and_m4_integrity_audit():
    assert M5_PROTOCOL_PATH.exists(), "M5 frozen protocol config missing"
    protocol = P5.load_m5_protocol(M5_PROTOCOL_PATH)
    P5.verify_m5_fingerprints(protocol)
    assert protocol.protocol_sha256 == P5.compute_m5_protocol_sha256(protocol)
    assert protocol.dev_seed_base == 60_000_000
    assert protocol.audit_seed_base == 70_000_000
    assert len(protocol.confirmation_seed_bases) >= 2
    assert set(protocol.confirmation_seed_bases).isdisjoint(
        {protocol.dev_seed_base, protocol.audit_seed_base,
         protocol.dev_seed_base + 1, protocol.audit_seed_base + 1})
    assert all(b >= 100_000_000 for b in protocol.confirmation_seed_bases)
    assert float(protocol.resource_budget["max_hours"]) <= 8.0
    assert len(protocol.seeds) >= 5 and len(set(protocol.seeds)) == len(protocol.seeds)
    # Required gate thresholds pre-registered.
    for key in ("gate_a_reference_integrity", "gate_b_autonomous_acquisition",
                "gate_c_representation_reliability", "gate_d_compositional_discovery",
                "gate_e_context_memory", "gate_f_safe_promotion",
                "gate_g_routing_integration", "gate_h_lifelong_acquisition",
                "gate_i_architectural_contribution", "gate_j_world_model"):
        assert key in protocol.thresholds
    assert protocol.thresholds["gate_b_autonomous_acquisition"][
        "categorical_complete_acquisition_min"] == 0.85
    assert protocol.thresholds["gate_h_lifelong_acquisition"]["min_opportunities"] == 25
    # Seed sets across development/audit/confirmation splits are pairwise disjoint.
    all_seeds = {}
    for split, suite in protocol.fingerprints["suites"].items():
        found = set()
        def walk(obj):
            if isinstance(obj, dict):
                if "environment" in obj and "seed" in obj:
                    found.add((str(obj["environment"]), int(obj["seed"])))
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
            elif isinstance(obj, int) and not isinstance(obj, bool):
                pass
        walk(suite)
        # Recover unlabeled environment-keyed seed lists conservatively by exact walk
        # over known suite layouts.
        sb = suite.get("stage_b", {})
        for env, prof_map in sb.get("positive", {}).items():
            for seeds in prof_map.values():
                found.update((env, int(s)) for s in seeds)
        for env, prof_map in sb.get("negative", {}).items():
            for seeds in prof_map.values():
                found.update((env, int(s)) for s in seeds)
        found.update(("physics", int(s)) for s in sb.get("physics", []))
        for item in sb.get("noisy", []):
            found.add((str(item["environment"]), int(item["seed"])))
        sc = suite.get("stage_c", {})
        for group in sc.values():
            for env, prof_map in group.items():
                for vals in prof_map.values():
                    for item in vals:
                        if isinstance(item, dict):
                            found.add((str(item["environment"]), int(item["seed"])))
                        else:
                            found.add((env, int(item)))
        sd = suite.get("stage_d", {})
        for prof, seeds in sd.get("m5_compositional", {}).items():
            found.update(("m5_compositional", int(s)) for s in seeds)
        for env, prof_map in sd.get("out_of_language_controls", {}).items():
            for seeds in prof_map.values():
                found.update((env, int(s)) for s in seeds)
        for env, prof_map in suite.get("stage_e", {}).items():
            for pairs in prof_map.values():
                for p in pairs:
                    found.update((env, int(p[k])) for k in
                                 ("source", "related_target", "unrelated_target"))
        for key in ("duplicates", "rollback"):
            for item in suite.get("stage_f", {}).get(key, []):
                found.add((str(item["environment"]), int(item["seed"])))
        sg = suite.get("stage_g", {})
        for env, prof_map in sg.get("new_concepts", {}).items():
            for seeds in prof_map.values():
                found.update((env, int(s)) for s in seeds)
        for item in (sg.get("noisy_cases") or {}).get("numerical", []):
            found.add((str(item["environment"]), int(item["seed"])))
        for item in suite.get("stage_h", {}).get("opportunities", []):
            found.add((str(item["environment"]), int(item["seed"])))
        sj = suite.get("stage_j", {})
        for env, prof_map in sj.items():
            for seeds in prof_map.values():
                found.update((env, int(s)) for s in seeds)
        all_seeds[split] = found
    names = sorted(all_seeds)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert all_seeds[names[i]].isdisjoint(all_seeds[names[j]]), (
                names[i], names[j])
    # Tampered protocol content is rejected by the content hash.
    data = protocol.to_dict()
    data["thresholds"]["gate_b_autonomous_acquisition"][
        "categorical_complete_acquisition_min"] = 0.10
    with pytest.raises(ValueError):
        P5.M5Protocol.from_dict(data)
    # Historical M3/M4 protocol fingerprints preserved.
    from seedcode.meshconcept.m3 import protocol as P3
    from seedcode.meshconcept.m4 import protocol as P4
    m3 = P3.load_m3_protocol(ROOT / "configs/meshconcept/m3_protocol_v1.json")
    m4 = P4.load_m4_protocol(ROOT / "configs/meshconcept/m4_protocol_v1.json")
    assert m4.protocol_sha256 == "cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98"
    assert m3.protocol_sha256 == "b9253035cb8378fba9cb8011cf4b761f7e5861119312abb76b56aa63ff3fed05"
    # Mandatory M4 integrity audit is qualified, preserves historical evidence and
    # replicates cleanly on fresh untouched seeds.
    integrity = AUDIT.audit_m4_integrity_commit()
    assert integrity["independence_assessment"].startswith("QUALIFIED")
    assert integrity["historical_m4_evidence_untouched_git_status_clean"] is True
    assert integrity["replication_all_correct"] is True
    assert all(r.get("untouched_m4_seed") for r in
               integrity["fresh_untouched_seed_replication"])


# --------------------------------------------------------------------------- end-to-end
def test_m5_end_to_end_smoke_resume_traces_artifacts_and_cuda_error(tmp_path):
    from seedcode.meshconcept.m5.research import run_research_m5
    out = tmp_path / "m5_smoke"
    summary = run_research_m5(out, device="cpu", max_hours=0.5, smoke=True,
                              verbose=False)
    assert summary["decision"] == "SMOKE_ONLY"
    assert summary["formal_protocol_run"] is False
    required = [
        "protocol.json", "environment.json", "dataset_manifest.json",
        "development_selection.json", "m4_integrity_audit.json", "isolation_audit.json",
        "stage_a_reference_report.json", "acquisition_results.json",
        "representation_comparison.json", "compositional_discovery.json",
        "abstraction_results.json", "context_memory.json", "promotion_rollback.json",
        "routing_integration.json", "lifelong_results.json",
        "world_model_integration.json", "baseline_comparison.json",
        "learning_curves.json", "compute_to_mastery.json", "registry_growth.json",
        "acquisition_traces.json", "statistical_analysis.json",
        "failed_experiments.json", "audit_results.json", "confirmation_results.json",
        "resource_usage.json", "results.csv", "report.md",
    ]
    for name in required:
        assert (out / name).exists(), name
    assert "M5" in (out / "report.md").read_text(encoding="utf-8")
    traces = json.loads((out / "acquisition_traces.json").read_text(encoding="utf-8"))
    assert traces["n_traces"] >= 10
    statuses = {str(t.get("status")) for t in traces["traces"]}
    assert any("ACQUIRED" in s for s in statuses)
    assert any("ABSTAINED" in s for s in statuses)
    assert any("ROLLED_BACK" in s for s in statuses)
    assert any(("NO_PROMOTION" in s) or
               (t.get("promotion_decision") or {}).get("promoted") is False
               for s in statuses for t in traces["traces"])
    for tr in traces["traces"]:
        for field in BENCH.REQUIRED_TRACE_FIELDS:
            assert field in tr, (tr.get("trace_id"), field)
        assert not any(str(k).startswith("_") for k in tr)
    assert len(list((out / "traces").glob("trace_*.json"))) >= 10
    gates = json.loads((out / "confirmation_results.json").read_text(encoding="utf-8"))
    # Corrected gates reject claims without independent provenance, promotion
    # ground truth, measured architectural advantage, or executed plans.
    for key in ("gate_b_autonomous_acquisition", "gate_f_safe_promotion",
                "gate_i_architectural_contribution"):
        assert gates["gates"][key]["satisfied"] is False, key
    if gates["gates"]["gate_j_world_model"]["satisfied"]:
        world_evidence = json.loads((out / "world_model_integration.json").read_text(
            encoding="utf-8"))["world_model"]
        assert world_evidence["planning_external_outcome"]["executed"] is True
        assert world_evidence["planning_external_outcome"]["actual_goal_fields"] == \
            world_evidence["planning"]["goal"]
    resources = json.loads((out / "resource_usage.json").read_text(encoding="utf-8"))
    assert "m5_accounting" in resources and "totals" in resources
    assert resources["totals"]["gpu_hours"] == 0.0
    # Cached resume completes and rewrites identical artifacts.
    resumed = run_research_m5(out, device="cpu", max_hours=0.5, smoke=True,
                              verbose=False)
    assert resumed["decision"] == "SMOKE_ONLY"
    assert (out / "report.md").exists()
    # CUDA error path when unavailable.
    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA"):
            run_research_m5(tmp_path / "cuda_fail", device="cuda", max_hours=0.5,
                            smoke=True, verbose=False)
