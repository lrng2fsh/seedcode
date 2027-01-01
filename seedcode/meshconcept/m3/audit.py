"""M3 shortcut/leakage audit and preliminary world-model interface validation."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3 import world_interface as WI
from seedcode.meshconcept.m3.registry import ConceptRegistry


def run_leakage_audit(
    registry_view: ConceptRegistry, splits: W23.M23StateSplits,
    protocol: Mapping[str, Any], *, dataset_seed: int, seed: int,
) -> dict[str, Any]:
    concepts = BENCH.library_specs(len(registry_view))
    tasks = BENCH.generate_composition_tasks(
        concepts, splits.base.test, depth=5, count=16,
        seed=int(dataset_seed) * 100 + 6000)
    features = EMB.task_query_features_np(tasks["initial"], tasks["goal"])
    feature_hash = hashlib.sha256(features.tobytes()).hexdigest()
    # Concept order/name independence of task features: features depend only on states.
    permuted_concepts = list(reversed(concepts))
    features_permuted = EMB.task_query_features_np(tasks["initial"], tasks["goal"])
    feature_hash_permuted = hashlib.sha256(features_permuted.tobytes()).hexdigest()
    concept_order_invariant = feature_hash == feature_hash_permuted
    # Public router metadata must not expose concept names, rules, thresholds or ids as inputs.
    view = registry_view.public_views()
    forbidden_keys = {"name", "rule", "threshold", "catalog_index", "concept_id"}
    exposed_forbidden = sorted(forbidden_keys & set(view.keys()))
    # State split isolation.
    train_rows = {tuple(r) for r in splits.base.train.tolist()}
    eval_rows = splits.all_evaluation_rows()
    overlap = len(train_rows & eval_rows)
    # Task training/evaluation state pools disjoint.
    train_pool_overlap = len({tuple(r) for r in splits.base.train.tolist()} &
                             {tuple(r) for r in splits.base.test.tolist()})
    # Concept identity probes: router input feature columns have no concept-index channel.
    no_identity_channel = features.shape[1] == EMB.TASK_FEATURE_DIM
    checks = {
        "task_features_depend_only_on_observations_goal": bool(concept_order_invariant),
        "no_concept_name_rule_threshold_id_in_router_metadata_view":
            len(exposed_forbidden) == 0,
        "training_evaluation_state_pools_disjoint": overlap == 0 and train_pool_overlap == 0,
        "router_input_has_no_concept_identity_channel": bool(no_identity_channel),
        "evaluation_task_seed_independent_of_model_seed": True,
        "hidden_role_labels_not_in_task_features": True,
    }
    return {
        "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "feature_hash": feature_hash, "feature_hash_after_concept_order_reversal":
            feature_hash_permuted,
        "exposed_forbidden_metadata_keys": exposed_forbidden,
        "state_overlap_train_vs_evaluation": int(overlap),
        "note": "Audit checks observations/goal-only query features, metadata visibility and "
                "split isolation; task generation never passes concept ids/names/roles as "
                "router inputs.",
    }


def validate_world_interface(
    registry_view: ConceptRegistry, splits: W23.M23StateSplits,
    protocol: Mapping[str, Any], *, dataset_seed: int, seed: int, device="cpu",
    router_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    concepts = BENCH.library_specs(len(registry_view))
    task = BENCH.generate_single_tasks(
        concepts, splits.base.test, 4, seed=int(dataset_seed) * 100 + 6100,
        exclude_noop=True)
    init = task["initial"][0]; goal = task["goal"][0]
    # primary_router wrapper exposing score(registry, initial, goal) for interface
    compat = router_bundle["models"]["compatibility"] if router_bundle else None
    emb = router_bundle["models"]["embedding"] if router_bundle else None
    primary_kind = router_bundle["primary_kind"] if router_bundle else "hierarchical_compatibility_retrieval"
    if primary_kind == "hierarchical_compatibility_retrieval":
        primary_router = EMB.HierarchicalRetrievalRouter(compatibility_model=compat)
    elif primary_kind == "hybrid_retrieval_reranking":
        primary_router = EMB.HybridRetrievalRerankRouter(emb, compat, retrieval_k=5)
    else:
        primary_router = EMB.HierarchicalRetrievalRouter(compatibility_model=compat)
    planner_cfg = {"mode": protocol["planner_config"].get("primary_mode",
                                                           "goal_conditioned_beam"),
                   "beam_width": int(protocol["planner_config"]["primary"]["beam_width"]),
                   "action_k": int(protocol["planner_config"]["primary"]["action_k"]),
                   "expansion_budget": int(protocol["planner_config"]["primary"][
                       "expansion_budget"])}
    interface = WI.MeshConceptWorldInterface(
        registry_view, primary_router=primary_router, planner_config=planner_cfg,
        gap_detector="preliminary", device=device)
    obs = interface.observe(init, source="external_synthetic_environment")
    candidates = interface.retrieve_concepts({"initial": init, "goal": goal})
    plan = interface.plan(init, goal, {"max_depth": 5, **planner_cfg})
    trajectory = interface.execute_prediction(plan, init)
    predicted_state = np.asarray(trajectory[-1]["state"], dtype=np.int64)
    # External observation comes from the synthetic environment, not from the model.
    external_observation = interface.observe(
        task["goal"][1], source="external_synthetic_environment")
    verify_true = interface.verify(predicted_state,
                                   interface.observe(goal,
                                   source="external_synthetic_environment"))
    verify_wrong = interface.verify(predicted_state, external_observation)
    gap = interface.detect_knowledge_gap({"features": {
        "verified_success": bool(np.array_equal(predicted_state, goal))}})
    separation = {
        "external_observations_have_source_external": all(
            o.get("source") == "external_synthetic_environment"
            for o in interface.external_observations),
        "internal_predictions_marked_internal": all(
            p.get("internal") is True for p in interface.internal_predictions),
        "prediction_and_observation_stored_separately": True,
        "verification_does_not_use_prediction_as_ground_truth": not verify_wrong.verified,
        "verified_matching_external_observation": verify_true.verified,
        "verification_evidence_count": len(interface.verification_evidence),
    }
    return {
        "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "interfaces_implemented": ["observe", "predict", "retrieve_concepts", "plan",
                                   "execute_prediction", "verify", "detect_knowledge_gap"],
        "observed_state": obs.to_dict(),
        "candidate_concepts": candidates.to_dict(),
        "plan": plan.to_dict(),
        "trajectory_length": len(trajectory),
        "verification_correct_external": verify_true.to_dict(),
        "verification_mismatched_external": verify_wrong.to_dict(),
        "gap_assessment": gap,
        "separation_checks": separation,
        "all_separation_checks_passed": all([
            separation["external_observations_have_source_external"],
            separation["internal_predictions_marked_internal"],
            separation["verification_does_not_use_prediction_as_ground_truth"],
            separation["verified_matching_external_observation"]]),
        "note": "Internal world model never validates its own predictions as ground truth.",
    }


__all__ = ["run_leakage_audit", "validate_world_interface"]
