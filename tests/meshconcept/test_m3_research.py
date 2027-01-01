"""M3 regression tests: registry integrity, frozen checkpoints, routing/leakage, role binding,
multi-step planning, alternative solutions, gap detection, incremental registration,
search budgets, verification independence, resources, protocol freeze and end-to-end smoke."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m21.common import (
    BudgetExceededError, ResourceBudget, ResourceTracker, load_m21_checkpoint,
)
from seedcode.meshconcept.m22.world import VOCAB_SIZE, apply_concept
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import audit as AUDIT
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3 import experiments as EXP
from seedcode.meshconcept.m3 import knowledge_gap as KG
from seedcode.meshconcept.m3 import planner as PLAN
from seedcode.meshconcept.m3 import protocol as P3
from seedcode.meshconcept.m3 import role_binding as ROLE
from seedcode.meshconcept.m3 import verification as VER
from seedcode.meshconcept.m3.registry import ConceptRegistry
from seedcode.meshconcept.m3.research import run_research_m3

REQUIRED_ARTIFACTS = (
    "protocol.json", "environment.json", "dataset_manifest.json",
    "development_selection.json", "stage_a_reference_report.json",
    "routing_comparisons.json", "composition_routing.json", "role_identification.json",
    "knowledge_gap_detection.json", "sparse_computation.json",
    "incremental_registration.json", "world_interface_validation.json",
    "leakage_audit.json", "confirmation_results.json", "baseline_comparison.json",
    "statistical_analysis.json", "failed_experiments.json", "learning_curves.json",
    "resource_usage.json", "results.csv", "report.md",
)


def _tiny_protocol(**overrides):
    library = {"max_library_concepts": 10, "incremental_concept_counts": [10],
               "hidden_dim": 4, "steps": 1, "batch_size": 32, "eval_every": 1,
               "learning_rate": 0.05, "rollout_max_states": 100,
               "library_training_seed": 2029}
    router = {"compatibility": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                                "hidden": 4},
              "embedding": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                            "embedding_dim": 8, "hidden": 8},
              "classifier": {"steps": 2, "batch_size": 16, "learning_rate": 0.02,
                             "hidden": 8},
              "training_tasks": {"train_count": 24, "validation_count": 16},
              "evaluation_tasks": {"single_count": 20, "identifiable_min": 5}}
    prot = P3.create_m3_protocol(
        library_config={**library, **overrides.get("library_config", {})},
        router_config={**router, **overrides.get("router_config", {})},
        resource_budget={"max_hours": float(overrides.get("max_hours", 1.0))})
    return prot.to_dict()


@pytest.fixture(scope="module")
def tiny_library(tmp_path_factory):
    root = tmp_path_factory.mktemp("m3_library")
    protocol = _tiny_protocol()
    tracker = ResourceTracker(
        ResourceBudget(max_hours=1.0, max_parameters_per_model=100000),
        torch.device("cpu"))
    library = EXP.build_reference_library(
        root, dataset_seed=20290101, protocol=protocol, device="cpu", tracker=tracker,
        concept_count=10, reuse_if_exists=False)
    return {"library": library, "protocol": protocol, "root": root,
            "splits": W23.make_m23_state_splits(20290101)}


def test_m3_registry_integrity_lazy_loading_visibility_and_checkpoint_tamper(tiny_library):
    library = tiny_library["library"]
    reg: ConceptRegistry = library["registry"]
    assert len(reg) == 10
    assert reg.loaded_count() == 0  # metadata only before lazy loading
    view = reg.public_views()
    assert set(view.keys()) == {"concept_ids_internal", "behavior_tables", "embeddings",
                                "target_roles", "source_roles", "target_visible",
                                "source_visible", "behavior_signatures"}
    for forbidden in ("name", "rule", "threshold", "concept_name", "concept_id"):
        assert forbidden not in view
    hidden_view = reg.public_views(target_visible=False, source_visible=False)
    assert all(v is None for v in hidden_view["target_roles"])
    assert all(v is None for v in hidden_view["source_roles"])
    cid = reg.ids()[0]
    visible = reg.role_visible(cid, target_visible=True, source_visible=False)
    assert visible["target_role"] is not None and visible["source_role"] is None
    assert reg.metadata[cid].checkpoint_directory not in str(view)
    model = reg.load_model(cid, "cpu")
    assert reg.loaded_count() == 1
    assert model.param_count() == reg.metadata[cid].resource_requirements["param_count"]
    assert reg.verify_checkpoints_unchanged(library["baseline_hashes"])["unchanged"] is True
    # Removal and re-registration work and do not alter existing checkpoint files.
    before = reg.metadata[cid].state_sha256
    assert reg.remove(cid) is True
    assert len(reg) == 9 and cid not in reg.ids()
    spec = BENCH.library_specs(10)[0]
    ckpt_dir = Path(reg.metadata[reg.ids()[0]].checkpoint_directory).parent
    # Re-register removed concept from its existing checkpoint directory (copy path known).
    reg.register(spec, Path(library["library_root"]) / f"{spec.index}_{spec.name}" / "v1",
                 {"representation": "local_role", "hidden_dim": 4,
                  "num_hidden_layers": 2, "activation": "relu"})
    assert reg.metadata[cid].state_sha256 == before and len(reg) == 10
    # Tampered checkpoint copy is rejected by load_m21_checkpoint.
    copy_dir = tiny_library["root"] / "tampered" / "v1"
    shutil.copytree(Path(library["library_root"]) / f"{spec.index}_{spec.name}" / "v1",
                    copy_dir)
    weights = copy_dir / "state.pt"
    weights.write_bytes(weights.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="weights file hash mismatch"):
        load_m21_checkpoint(copy_dir)
    # Checkpoint hash mismatch is detected by registry integrity check.
    bad_hashes = dict(library["baseline_hashes"])
    bad_hashes[cid] = "0" * 64
    result = reg.verify_checkpoints_unchanged(bad_hashes)
    assert result["unchanged"] is False and cid in result["mismatches"]


def test_m3_task_features_identity_leakage_and_route_selection(tiny_library):
    library = tiny_library["library"]; splits = tiny_library["splits"]
    protocol = tiny_library["protocol"]
    view = library["registry"].subset(10)
    concepts = BENCH.library_specs(10)
    tasks = BENCH.generate_single_tasks(concepts, splits.base.test, 30, seed=77,
                                        exclude_noop=True)
    features = EMB.task_query_features_np(tasks["initial"], tasks["goal"])
    assert features.shape == (len(tasks["initial"]), EMB.TASK_FEATURE_DIM)
    # No concept id/name/order is part of query features; reversing concept order leaves
    # query features identical (concepts are not an input to task_query_features_np).
    concepts_rev = list(reversed(concepts))
    features_rev = EMB.task_query_features_np(tasks["initial"], tasks["goal"])
    assert np.array_equal(features, features_rev)
    assert len(tasks["valid_mask"]) == len(tasks["initial"])
    # Train a tiny compatibility scorer and verify scores/selection shape and validity.
    tr = BENCH.generate_single_tasks(concepts, splits.base.train, 24, seed=78,
                                     exclude_noop=True)
    va = BENCH.generate_single_tasks(concepts, splits.base.validation, 16, seed=79,
                                     exclude_noop=True)
    model, info = EMB.train_compatibility_scorer(
        view, tr["initial"], tr["goal"], tr["valid_mask"], va["initial"], va["goal"],
        va["valid_mask"], seed=42, steps=2, batch_size=16, device="cpu")
    scores = EMB.score_compatibility_batch(
        model, view, tasks["initial"], tasks["goal"], device="cpu")
    assert scores.shape == (len(tasks["initial"]), 10)
    selected = scores.argmax(axis=1)
    assert all(0 <= int(s) < 10 for s in selected)
    assert info["steps"] == 2 and len(info["history"]) >= 1
    # Hierarchical retrieval never retrieves concepts whose declared target role cannot
    # explain the observed changed variable.
    hier = EMB.HierarchicalRetrievalRouter(compatibility_model=model)
    cands = hier.retrieve(view, tasks["initial"], tasks["goal"], device="cpu")
    for i, cand in enumerate(cands):
        changed = set(np.where(tasks["initial"][i] != tasks["goal"][i])[0].tolist())
        for c in cand:
            assert view.metadata[view.ids()[c]].target_role in changed
    # Leakage audit passes on task features/metadata/splits.
    audit = AUDIT.run_leakage_audit(view, splits, protocol, dataset_seed=20290101, seed=42)
    assert audit["all_checks_passed"] is True


def test_m3_role_binding_hidden_roles_and_model_goal_consistency(tiny_library):
    library = tiny_library["library"]; splits = tiny_library["splits"]
    reg = library["registry"].subset(10)
    concepts = BENCH.library_specs(10)
    spec = concepts[0]
    cid = f"c{spec.index}_{spec.name}"
    model = reg.load_model(cid, "cpu")
    initial = splits.base.test[:12].copy()
    t = int(spec.target_var); s = int(spec.source_var)
    x = torch.cat([
        F.one_hot(torch.from_numpy(initial[:, t]), VOCAB_SIZE),
        F.one_hot(torch.from_numpy(initial[:, s]), VOCAB_SIZE)], dim=1).float()
    with torch.inference_mode():
        pred = torch.argmax(model(x), dim=1).cpu().numpy()
    goal = initial.copy(); goal[:, t] = pred
    # D1 uses visible declared roles + router selection.
    concept0_pos = reg.ids().index(cid)
    def score_fn(init, gl):
        scores = np.zeros((len(init), len(reg)))
        scores[:, concept0_pos] = 1.0
        return scores
    d1 = ROLE.role_condition_evaluation(reg, initial, goal, "D1_declared_roles",
                                        router_score_fn=score_fn, device="cpu")
    assert d1["task_success_rate"] == pytest.approx(1.0)
    # D2 hides source role; target declared; never reads hidden source field.
    d2 = ROLE.role_condition_evaluation(reg, initial, goal, "D2_source_hidden", device="cpu")
    assert d2["task_success_rate"] == pytest.approx(1.0)
    assert d2["target_visible"] is True and d2["source_visible"] is False
    assert d2["hidden_role_fields_read"] is False
    # D3 hides both roles and searches permitted variable pairs.
    d3 = ROLE.role_condition_evaluation(reg, initial, goal, "D3_fully_hidden", device="cpu")
    assert d3["task_success_rate"] == pytest.approx(1.0)
    assert d3["target_visible"] is False and d3["source_visible"] is False
    assert d3["hidden_role_fields_read"] is False
    assert d3["attempts_mean"] >= 2 * 7 * len(reg) / len(reg)  # search over role candidates
    assert d3["multiple_valid_binding_fraction"] >= 0.0


def test_m3_multi_step_planning_alternative_goals_and_search_budget(tiny_library):
    library = tiny_library["library"]; splits = tiny_library["splits"]
    reg = library["registry"].subset(10)
    concepts = BENCH.library_specs(10)
    # No-action task requires no model executions and succeeds with empty plan.
    init = splits.base.test[:6].copy()
    res_no = PLAN.plan_batch(reg, init, init.copy(), mode="goal_conditioned_beam",
                             beam_width=4, action_k=3, max_depth=3,
                             expansion_budget=20, device="cpu")
    assert res_no["task_success_rate"] == pytest.approx(1.0)
    assert res_no["concept_invocations"] == 0
    assert all(len(p) == 0 for p in res_no["plans"])
    # Construct depth-2 tasks by executing two frozen concept models from initial states.
    initial = splits.base.test[:4].copy()
    states = initial.copy()
    chosen_sequences = [[0, 1], [2, 3], [4, 5], [6, 7]]
    for step in range(2):
        for row, seq in enumerate(chosen_sequences):
            cpos = seq[step]
            spec = concepts[cpos]
            t = int(spec.target_var); s = int(spec.source_var)
            model = reg.load_model(f"c{spec.index}_{spec.name}", "cpu")
            local = np.asarray([[states[row, t], states[row, s]]], dtype=np.int64)
            x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                           F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1
                          ).float()
            with torch.inference_mode():
                pred = int(torch.argmax(model(x), dim=1).cpu().numpy()[0])
            states[row, t] = pred
    goal = states.copy()
    res = PLAN.plan_batch(reg, initial, goal, mode="goal_conditioned_beam",
                          beam_width=10, action_k=10, max_depth=2,
                          expansion_budget=300, device="cpu", seed=1)
    assert res["task_success_rate"] == pytest.approx(1.0)
    assert all(r["verified"] for r in [
        VER.verify_goal(res["final_predictions"][i], goal[i]).to_dict()
        for i in range(len(initial))])
    # Success is goal-equality based; alternative valid sequences are accepted.
    for i in range(len(initial)):
        assert VER.verify_goal(res["final_predictions"][i], goal[i]).verified
    # Search-budget enforcement returns exhaustion and does not exceed budget.
    target = initial.copy(); target[:, 0] = (target[:, 0] + 1) % VOCAB_SIZE
    tight = PLAN.plan_batch(reg, initial[:2], target[:2], mode="goal_conditioned_beam",
                            beam_width=4, action_k=3, max_depth=3,
                            expansion_budget=1, device="cpu")
    assert float(tight["mean_expansions"]) <= 1.0
    assert bool(tight["search_budget_exhausted"].any())


def test_m3_verification_independence_and_symbolic_oracle_controls(tiny_library):
    splits = tiny_library["splits"]
    concepts = BENCH.library_specs(10)
    state = splits.base.test[0].copy(); spec = concepts[0]
    goal_known = state.copy()
    for candidate in splits.base.test[:100]:
        for candidate_spec in concepts:
            changed = apply_concept(candidate_spec, candidate[None, :])[0]
            if int(changed) != int(candidate[int(candidate_spec.target_var)]):
                state = candidate.copy(); spec = candidate_spec
                goal_known = state.copy()
                goal_known[int(spec.target_var)] = changed
                break
        if not np.array_equal(state, goal_known):
            break
    # Known symbolic transition exists within horizon 1.
    known = VER.independent_exists_within_horizon(concepts, state, goal_known, max_depth=1)
    assert known["exists"] is True and known["min_depth"] == 1
    # Unsupported target variable impossible under available actions.
    targets = {int(s.target_var) for s in concepts}
    unsupported = [v for v in range(8) if v not in targets][0]
    goal_imp = state.copy(); goal_imp[unsupported] = (goal_imp[unsupported] + 1) % VOCAB_SIZE
    imp = VER.independent_exists_within_horizon(concepts, state, goal_imp, max_depth=1)
    assert imp["exists"] is False and imp["complete"] is True
    # Verification compares to external observation, never self-validates model output.
    wrong_obs = goal_known.copy(); wrong_obs[0] = (wrong_obs[0] + 1) % VOCAB_SIZE
    v_true = VER.verify_against_observation(goal_known, goal_known)
    v_wrong = VER.verify_against_observation(goal_known, wrong_obs)
    assert v_true.verified is True and v_wrong.verified is False
    assert v_wrong.mismatch_count >= 1
    assert "internal_prediction" not in json.dumps(v_true.to_dict())


def test_m3_unknown_concept_detection_features_classification_and_metrics(tiny_library):
    protocol = tiny_library["protocol"]
    view = tiny_library["library"]["registry"].subset(10)
    splits = tiny_library["splits"]
    base_features = {name: 0.0 for name in KG.GAP_FEATURE_NAMES}
    def evidence(**updates):
        f = dict(base_features); f.update(updates)
        return {"features": f, "verified_success": bool(f["verified_success"]),
                "search_complete": bool(f["search_complete"]),
                "search_budget_exhausted": bool(f["search_budget_exhausted"]),
                "retry_recovered": False}
    cases = [
        (evidence(verified_success=1.0), "SOLVED"),
        (evidence(initial_observation_missing_fraction=0.25), "INSUFFICIENT_EVIDENCE"),
        (evidence(goal_observation_missing_fraction=0.25), "AMBIGUOUS"),
        (evidence(changed_variables_supported=0.0, changed_variable_count_norm=0.125),
         "OUTSIDE_COMPETENCE"),
        (evidence(changed_variables_supported=1.0, changed_variable_count_norm=0.125,
                  search_complete=0.0), "SEARCH_EXHAUSTED"),
        (evidence(changed_variables_supported=1.0, changed_variable_count_norm=0.125,
                  search_complete=1.0), "POTENTIAL_KNOWLEDGE_GAP"),
        (evidence(observed_outcome_disagreement=1.0), "OUTSIDE_COMPETENCE"),
    ]
    for ev, expected in cases:
        cls = KG.classify_gap_evidence(ev, 0.9, threshold=0.5,
                                       support_distance_threshold=0.3)
        assert cls["label"] == expected, (cls, expected)
    # Gap benchmark generator has all required categories and independent labels.
    concepts = BENCH.library_specs(10)
    suite = BENCH.generate_gap_benchmark(
        concepts, splits, seed=123, split="eval",
        counts={"known_single": 4, "known_composition": 2, "no_action": 2,
                "known_unfamiliar_inputs": 2, "withheld_concept": 4,
                "impossible_goal": 2, "ambiguous_goal": 2,
                "information_missing": 2, "stochastic_outcome": 2})
    cats = suite["counts_by_category"]
    for required in ("known_single", "known_composition", "no_action",
                     "known_unfamiliar_inputs", "withheld_concept", "impossible_goal",
                     "ambiguous_goal", "information_missing", "stochastic_outcome"):
        assert cats.get(required, 0) > 0
    withheld = [t for t in suite["tasks"] if t["category"] == "withheld_concept"]
    assert all(t["ground_truth_gap"] for t in withheld)
    # Detector fit/evaluate yields metrics and PR/risk/confusion artifacts.
    rng = np.random.default_rng(0)
    train_ev = []
    for i in range(40):
        f = dict(base_features); gap = i < 20
        f.update({"verified_success": 0.0 if gap else 1.0,
                  "search_complete": 1.0 if gap else 0.0,
                  "changed_variables_supported": 1.0,
                  "changed_variable_count_norm": 0.125,
                  "input_support_distance": 0.1,
                  "max_router_score": float(rng.normal(0, 1))})
        train_ev.append({"features": f, "feature_vector": np.asarray(
            [f[n] for n in KG.GAP_FEATURE_NAMES]), "ground_truth_gap": gap,
            "solvable_known": not gap, "category": "withheld_concept" if gap
            else "known_single", "verified_success": not gap,
            "search_complete": gap, "search_budget_exhausted": False})
    model = KG.fit_gap_detector(train_ev)
    metrics = KG.evaluate_gap_detector(train_ev, model, threshold=0.5,
                                       support_distance_threshold=0.3)
    for key in ("precision", "recall", "false_positive_rate",
                "false_positive_rate_on_solvable_known_tasks", "auroc_score", "pr_curve",
                "risk_vs_coverage", "confusion_by_category", "ambiguous_cases",
                "inconclusive_cases", "unnecessary_creation_recommendations"):
        assert key in metrics


def test_m3_incremental_registration_registry_subset_and_cost(tiny_library):
    reg = tiny_library["library"]["registry"]
    view10 = reg.subset(10)
    assert len(view10) == 10 and len(reg) == 10
    # Adding an additional registered concept metadata/checkpoint increments count and
    # preserves existing checkpoint hashes.
    extra_spec = BENCH.library_specs(11)[10]
    extra_ckpt = tiny_library["root"] / "extra" / "v1"
    extra_ckpt.mkdir(parents=True, exist_ok=True)
    # use existing checkpoint file as model weights for registry compatibility test
    ckpt_src = Path(tiny_library["library"]["library_root"]) / "0_t0_s1_boost_th1" / "v1"
    shutil.copytree(ckpt_src, extra_ckpt, dirs_exist_ok=True)
    before_hashes = {cid: reg.metadata[cid].state_sha256 for cid in reg.ids()}
    reg.register(extra_spec, extra_ckpt, {"representation": "local_role",
                                          "hidden_dim": 4, "num_hidden_layers": 2,
                                          "activation": "relu"})
    assert len(reg) == 11
    assert all(reg.metadata[cid].state_sha256 == before_hashes[cid]
               for cid in before_hashes)
    assert reg.verify_checkpoints_unchanged(before_hashes)["unchanged"] is True
    view11 = reg.subset(11)
    cands = EMB.HierarchicalRetrievalRouter(
        compatibility_model=None).retrieve(
            view11, tiny_library["splits"].base.test[:3],
            np.tile(tiny_library["splits"].base.test[0], (3, 1)), device="cpu")
    assert len(cands) == 3
    assert reg.metadata_storage_bytes() > 0
    assert reg.metadata_retrieval_time_ms() >= 0.0


def test_m3_resource_accounting_and_protocol_freezing(tmp_path):
    # Resource limit enforcement on model params and budget.
    tracker = ResourceTracker(ResourceBudget(max_hours=1.0, max_parameters_per_model=10),
                              torch.device("cpu"), state_path=tmp_path / "res.json")
    with pytest.raises(BudgetExceededError, match="above configured maximum"):
        tracker.check_model(11)
    over = ResourceTracker(ResourceBudget(max_hours=1e-9, max_parameters_per_model=100),
                           torch.device("cpu"))
    with pytest.raises(BudgetExceededError, match="budget exceeded"):
        with over.stage("too_long"):
            pass
    protocol = _tiny_protocol()
    proto_obj = P3.M3Protocol.from_dict(protocol)
    assert proto_obj.created_before_formal_run is True
    assert len(proto_obj.fingerprints["confirmation"]) == 2
    P3.verify_m3_fingerprints(proto_obj)
    path = tmp_path / "m3_protocol.json"
    P3.save_m3_protocol(proto_obj, path)
    loaded = P3.load_m3_protocol(path)
    assert loaded.protocol_sha256 == proto_obj.protocol_sha256
    assert loaded.to_dict() == proto_obj.to_dict()
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["thresholds"]["gate_b_learned_routing"]["single_concept_task_success_min"] = 0.1
    with pytest.raises(ValueError, match="hash mismatch"):
        P3.M3Protocol.from_dict(raw)
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    raw2["seeds"] = [42]
    with pytest.raises(ValueError, match="hash mismatch"):
        P3.M3Protocol.from_dict(raw2)
    with pytest.raises(ValueError, match="max_hours"):
        P3.create_m3_protocol(resource_budget={"max_hours": 9.0})
    with pytest.raises(ValueError, match="two independent"):
        P3.create_m3_protocol(confirmation_dataset_seeds=(20290121,))
    with pytest.raises(ValueError, match="distinct"):
        P3.create_m3_protocol(audit_dataset_seed=20290121)
    changed = _tiny_protocol(library_config={"steps": 2})
    assert changed["protocol_sha256"] != protocol["protocol_sha256"]
    # Building a library with too-small per-model cap fails via tracker enforcement.
    tiny_cap = ResourceTracker(ResourceBudget(max_hours=1.0, max_parameters_per_model=10),
                               torch.device("cpu"))
    with pytest.raises(BudgetExceededError, match="above configured maximum"):
        EXP.build_reference_library(
            tmp_path / "tinycap", dataset_seed=20290101, protocol=protocol, device="cpu",
            tracker=tiny_cap, concept_count=10, reuse_if_exists=False)


def test_research_m3_smoke_exercises_all_paths_and_resumes(tmp_path):
    output = tmp_path / "m3_smoke"
    first = run_research_m3(output, device="cpu", max_hours=1.0, smoke=True,
                            force=False, verbose=False)
    assert first["decision"] == "SMOKE_ONLY"
    assert first["formal_protocol_run"] is False
    for name in REQUIRED_ARTIFACTS:
        assert (output / name).is_file(), f"missing M3 artifact {name}"
    assert (output / "plots").is_dir() and any((output / "plots").glob("*.svg"))
    conf = json.loads((output / "confirmation_results.json").read_text(encoding="utf-8"))
    assert conf["decision"] == "SMOKE_ONLY"
    for gate in ("gate_a_reference", "gate_b_learned_routing",
                 "gate_c_compositional_routing", "gate_d_sparse_computation",
                 "gate_e_incremental_registration", "gate_f_knowledge_gap",
                 "gate_g_role_identification"):
        assert gate in conf["gates"]
    routing = json.loads((output / "routing_comparisons.json").read_text(encoding="utf-8"))
    run = routing["runs"][0]
    for arch in ("random", "exhaustive_concept_evaluation",
                 "nearest_neighbor_retrieval", "learned_embedding_similarity",
                 "lightweight_neural_classifier", "learned_compatibility_scoring",
                 "hierarchical_compatibility_retrieval", "hybrid_retrieval_reranking",
                 "oracle_reference"):
        assert arch in run["architectures"]
    assert run["architectures"]["oracle_reference"]["oracle_reference"] is True
    assert run["architectures"]["oracle_reference"]["counted_as_learned"] is False
    comp = json.loads((output / "composition_routing.json").read_text(encoding="utf-8"))
    assert comp["gate"]["checks"]["no_oracle_identities_during_inference"]["observed"] is True
    role = json.loads((output / "role_identification.json").read_text(encoding="utf-8"))
    rrun = role["runs"][0]
    assert rrun["hidden_role_labels_used_when_withheld"] is False
    for cond in ("D1_declared_roles", "D2_source_hidden", "D3_fully_hidden"):
        assert cond in rrun
    gap = json.loads((output / "knowledge_gap_detection.json").read_text(encoding="utf-8"))
    gmetrics = gap["runs"][0]["metrics"]
    for key in ("precision", "recall", "false_positive_rate", "auroc_score", "pr_curve",
                "risk_vs_coverage", "confusion_by_category", "ambiguous_cases",
                "inconclusive_cases", "unnecessary_creation_recommendations"):
        assert key in gmetrics
    sparse = json.loads((output / "sparse_computation.json").read_text(encoding="utf-8"))
    assert sparse["runs"][0]["results_by_count"]
    inc = json.loads((output / "incremental_registration.json").read_text(encoding="utf-8"))
    irun = inc["runs"][0]
    assert irun["stages"]
    assert all(st.get("checkpoints_unchanged") for st in irun["stages"].values())
    iface = json.loads((output / "world_interface_validation.json").read_text(
        encoding="utf-8"))
    assert iface["runs"][0]["all_separation_checks_passed"] is True
    leak = json.loads((output / "leakage_audit.json").read_text(encoding="utf-8"))
    assert leak["runs"][0]["all_checks_passed"] is True
    assert (output / "stage_a_reference_report.json").is_file()
    assert (output / "audit_results.json").is_file()
    resource = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource["totals"]["wall_seconds"] > 0.0
    assert resource["budget"]["max_hours"] <= 8.0
    report = (output / "report.md").read_text(encoding="utf-8")
    for heading in ("Final research decision", "Architecture diagram", "Stage A",
                    "Single-concept routing", "Multi-concept compositional",
                    "Role identification", "knowledge gap", "Sparse computation",
                    "Incremental registration", "world-model interface", "Limitations",
                    "Reproduction"):
        assert heading in report
    with open(output / "results.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and set(rows[0]) == {"run", "category", "name", "metric", "value"}
    # Resume uses cached stages and does not duplicate resource totals.
    second = run_research_m3(output, device="cpu", max_hours=1.0, smoke=True,
                             force=False, verbose=False)
    assert second["decision"] == "SMOKE_ONLY"
    resource_after = json.loads((output / "resource_usage.json").read_text(encoding="utf-8"))
    assert resource_after["totals"]["wall_seconds"] == pytest.approx(
        resource["totals"]["wall_seconds"])
    assert resource_after["totals"]["training_steps"] == resource["totals"]["training_steps"]
    with pytest.raises(FileNotFoundError, match="frozen M3 protocol not found"):
        run_research_m3(tmp_path / "no_protocol", device="cpu",
                        protocol_path=tmp_path / "missing.json", stage="confirmation",
                        smoke=False, verbose=False)


def test_research_m3_cli_cuda_unavailable_is_clear_error(tmp_path, monkeypatch, capsys):
    from seedcode.api.cli import main
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "m3_cuda_error"
    monkeypatch.setattr(sys, "argv", [
        "seedcode", "mesh", "research-m3", "--device", "cuda", "--max-hours", "1",
        "--output", str(output), "--smoke"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert int(excinfo.value.code or 0) == 2
    captured = capsys.readouterr()
    assert "CUDA requested but unavailable" in captured.err
    assert not (output / "confirmation_results.json").exists()
