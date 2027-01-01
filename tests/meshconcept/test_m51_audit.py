"""CPU regressions for M5.1 prediction and transfer boundaries."""
import copy

import pytest

from seedcode.meshconcept.m4.observation import Observation
from seedcode.meshconcept.m5.candidate_training import _state_hash, train_neural_candidate
from seedcode.meshconcept.m5.world_model import ExpandableWorldModel
from seedcode.meshconcept.m5.report import _ci, evaluate_m5_gates
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.rollback import RollbackManager
from seedcode.meshconcept.m5.symbolic_concept import SymbolicConcept
from seedcode.meshconcept.m51.external_planning import (
    commit_intervention_plan, execute_and_verify_plan,
)
from seedcode.meshconcept.m51.resource_accounting import (
    BASELINES, COUNT_FIELDS, MEMORY_FIELDS, TIME_FIELDS, audit_matrix,
)
from seedcode.meshconcept.m51.independent_promotion import score_external_rows
from types import SimpleNamespace
import json
from pathlib import Path


def test_transfer_precedes_optimization_and_rejects_semantic_mismatch():
    schema = {"x": {"kind": "continuous"}}
    output = {"y": {"kind": "continuous"}}
    rows = [{"x": float(i), "y": float(2*i+1)} for i in range(10)]
    kwargs = dict(rows=rows, input_schema=schema, output_schema=output,
                  output_var="y", steps=8)
    source, _ = train_neural_candidate(**kwargs, seed=3)
    source_hash = _state_hash(source.model)
    target, info = train_neural_candidate(**kwargs, seed=9,
        related_concept=source, selection_rows=rows[::2])
    assert info["initializer_sha256"] == source_hash
    assert info["checkpoint_sha256"] == _state_hash(target.model)
    assert info["checkpoint_sha256"] != source_hash
    assert _state_hash(source.model) == source_hash
    assert info["selected_step"] in [h["step"] for h in info["history"]]
    assert target.metadata["checkpoint_sha256"] == info["checkpoint_sha256"]
    with pytest.raises(ValueError, match="feature order or semantics"):
        train_neural_candidate(**{**kwargs, "input_schema": {"z": {"kind": "continuous"}}},
                               related_concept=source)
    with pytest.raises(ValueError, match="normalization"):
        train_neural_candidate(**{**kwargs, "rows": rows[1:]}, related_concept=source)


class SpyConcept:
    input_schema = {"x": {"kind": "continuous"}}
    output_schema = {"y": {"kind": "continuous"}}

    def __init__(self):
        self.calls = []

    def predict(self, inputs):
        self.calls.append(copy.deepcopy(inputs))
        return {"y": inputs["x"] + 1}

    def manifest_fields(self):
        return {"schema": "spy"}


class Registry:
    def __init__(self, concept):
        self.concept = concept

    def get_concept(self, cid):
        assert cid == "spy"
        return self.concept


class Router:
    def route(self, query):
        return {"selected_concept_id": "spy"}


def test_prediction_commitment_excludes_future_fields_and_verifier_never_predicts():
    spy = SpyConcept()
    world = ExpandableWorldModel(Registry(spy), Router())
    record = world.predict_transition(
        {"x": 2, "y": 999, "target_alias": 999, "future_state": 999,
         "hidden_intermediate": 999}, target="y", input_variables=["x"],
        initial_observation_id="before", action={"set_x": 2})
    assert spy.calls == [{"x": 2}]
    assert record["predicted_outcome"] == 3
    assert record["inputs"] == {"x": 2}
    obs = Observation(observation_id="after", variables={"x": 2, "y": -7,
                      "hidden_intermediate": 999}, source="external")
    assert world.verify_transition(record["prediction_id"], obs)["verified"] is False
    assert spy.calls == [{"x": 2}]
    assert '"predicted_outcome": 3' in world.prediction_commitments[record["prediction_id"]]
    with pytest.raises(ValueError, match="missing pre-event"):
        world.predict_transition({}, target="y", input_variables=["x"],
                                 initial_observation_id="before", action={})
    with pytest.raises(ValueError, match="invalid prediction"):
        world.predict_transition({"x": 2, "y": 3}, target="y", input_variables=["x", "y"],
                                 initial_observation_id="before", action={})
    with pytest.raises(RuntimeError):
        world.evaluate_observed_transition({"x": 2}, obs, target="y")


def test_binary_success_interval_is_not_certain_for_finite_all_successes():
    interval = _ci([True] * 10)
    assert interval["ci95"][0] < 1.0
    assert interval["ci95"][1] == pytest.approx(1.0)


class PlanningWorld:
    prediction_commitments = {}

    def apply_concept(self, state, cid):
        result = dict(state)
        if cid == "c1":
            result["y"] = (result["x"] + 1) % 4
        elif cid == "c2":
            result["z"] = (3 - result["y"]) % 4
        else:
            return SimpleNamespace(transition_status="UNKNOWN", values=result)
        return SimpleNamespace(transition_status="PREDICTED", values=result)


class PlanningClient:
    def __init__(self, *, changed=False, reject=False):
        self.changed = changed
        self.reject = reject
        self.actions = []

    def experiment(self, action):
        self.actions.append(dict(action))
        if self.reject:
            raise ValueError("environmental constraint violated")
        actual = (2 - action["x"]) % 4 if not self.changed else 0
        return Observation(observation_id="executed", variables={"x": action["x"],
                           "z": actual}, source="external")


def test_external_planning_executes_committed_action_and_rejects_negative_controls():
    world = PlanningWorld()
    args = dict(initial={"x": 0}, initial_observation_id="initial", goal={"z": 1},
                controllable="x", values=[0, 1, 2, 3], fixed_inputs=["x"],
                concept_ids=["c1", "c2"], endogenous_targets=["y", "z"])
    plan = commit_intervention_plan(world, **args)
    client = PlanningClient()
    result = execute_and_verify_plan(plan, client, permitted_actions=["x"])
    assert result["verified"] and result["executed"]
    assert client.actions == [plan["action"]]
    changed = execute_and_verify_plan(plan, PlanningClient(changed=True),
                                      permitted_actions=["x"])
    assert changed["status"] == "GOAL_MISMATCH"
    rejected = execute_and_verify_plan(plan, PlanningClient(reject=True),
                                       permitted_actions=["x"])
    assert rejected["status"] == "ACTION_FAILED"
    invalid = execute_and_verify_plan(plan, PlanningClient(), permitted_actions=[])
    assert invalid["status"] == "INVALID_ACTION"
    unreachable = commit_intervention_plan(world, **{**args, "goal": {"z": 9}})
    assert execute_and_verify_plan(unreachable, PlanningClient(),
                                   permitted_actions=["x"])["status"] == "NO_PLAN"
    tampered = dict(plan); tampered["goal"] = {"z": 2}
    with pytest.raises(ValueError, match="commitment changed"):
        execute_and_verify_plan(tampered, PlanningClient(), permitted_actions=["x"])


def test_m5_world_gate_reads_executed_outcome_not_planner_success_flag():
    protocol = json.loads(Path("configs/meshconcept/m5_protocol_v1.json").read_text())
    checks = {name: True for name in (
        "pre_acquisition_unknown", "post_acquisition_multi_step_correct",
        "composition_predictions_externally_verified", "counterfactual_correct",
        "planning_success", "planning_external_goal_verified",
        "unknown_transition_explicit", "failure_recognized",
        "internal_not_independent_evidence")}
    plan = {"status": "COMMITTED", "kind": "environmental_intervention",
            "action": {"x": 1}, "goal": {"z": 1}, "plan_id": "p",
            "commitment_sha256": "sha"}
    outcome = {"executed": True, "verified": True, "plan_id": "p",
               "commitment_sha256": "sha", "actual_goal_fields": {"z": 1},
               "observation_id": "external"}
    row = {"checks": checks, "world_model": {"planning": plan,
           "planning_external_outcome": outcome}}
    assert evaluate_m5_gates(protocol, {"stage_j_outputs": [row]})[
        "gates"]["gate_j_world_model"]["checks"]["planning_success"]["satisfied"]
    row["world_model"]["planning_external_outcome"] = {**outcome,
                                                   "actual_goal_fields": {"z": 2}}
    assert not evaluate_m5_gates(protocol, {"stage_j_outputs": [row]})[
        "gates"]["gate_j_world_model"]["checks"]["planning_success"]["satisfied"]


def test_cost_gate_requires_comparable_measured_units_and_full_baselines():
    assert not audit_matrix({"symbolic": {}})["valid"]
    rows = []
    for name in BASELINES:
        for cold in (True, False):
            row = {key: 1 for key in COUNT_FIELDS + TIME_FIELDS + MEMORY_FIELDS}
            row.update(baseline=name, cold_start=cold, estimated_flops=1,
                       accuracy=1.0, information_access_hash="same",
                       budget_id="same", acquisition_included=True,
                       wall_seconds=2.0 if name == "mesh_full" else 3.0,
                       acquisition_seconds=1.0, reuse_seconds=0.5)
            rows.append(row)
    assert audit_matrix(rows)["valid"]
    assert audit_matrix(rows)["advantage"]
    rows[0]["external_queries"] = None
    assert not audit_matrix(rows)["valid"]
    rows[0]["external_queries"] = 1
    rows[0]["information_access_hash"] = "different"
    assert not audit_matrix(rows)["valid"]


def test_rollback_requires_actual_contradictory_external_observation(tmp_path):
    registry = UnifiedConceptRegistry(tmp_path / "registry")
    concept = SymbolicConcept(expression_kind="constant",
        expression_spec={"value": 0},
        input_schema={"x": {"kind": "categorical", "values": [0, 1]}},
        output_schema={"y": {"kind": "categorical", "values": [0, 1]}})
    rec = registry.register(concept, lifecycle_status="ACTIVE")
    rollback = RollbackManager(registry)
    good = Observation(observation_id="good", variables={"x": 0, "y": 0})
    assert rollback.handle_observation(rec.concept_id, good, target="y") is None
    assert registry.get_record(rec.concept_id).lifecycle_status == "ACTIVE"
    with pytest.raises(ValueError, match="external evidence"):
        rollback.handle_observation(rec.concept_id,
            Observation(observation_id="internal", variables={"x": 0, "y": 1},
                        source="internal"), target="y")
    bad = Observation(observation_id="bad", variables={"x": 0, "y": 1},
                      intervention={"x": 0})
    result = rollback.handle_observation(rec.concept_id, bad, target="y")
    assert result.quarantined
    assert registry.get_record(rec.concept_id).lifecycle_status == "QUARANTINED"
    assert registry.get_record(rec.concept_id).provenance["quarantine_evidence"][
        "observation_id"] == "bad"


def test_statistical_intervals_are_finite_for_all_success_and_clustered():
    from seedcode.meshconcept.m51.statistical_analysis import (
        cluster_bootstrap_interval, exact_binomial_interval,
        paired_bootstrap_interval, summarize_binary, wilson_interval,
    )
    wilson = wilson_interval(4, 4)
    assert wilson[0] < 1.0 and wilson[1] == pytest.approx(1.0)
    exact = exact_binomial_interval(4, 4)
    assert exact[0] == pytest.approx(0.025 ** 0.25)
    assert exact[1] == 1.0
    exact_mid = exact_binomial_interval(5, 6)
    assert 0.35 < exact_mid[0] < 0.37 and 0.99 < exact_mid[1] < 1.0
    paired = paired_bootstrap_interval([0.1, 0.2, -0.05, 0.3], n_boot=200)
    assert paired["ci95"][0] <= paired["mean"] <= paired["ci95"][1]
    clustered = cluster_bootstrap_interval(
        [{"family": "a", "success": True}, {"family": "a", "success": False},
         {"family": "b", "success": True}, {"family": "b", "success": True}],
        n_boot=200)
    assert clustered["n_clusters"] == 2
    assert set(clustered["per_cluster"]) == {"a", "b"}
    summary = summarize_binary([True] * 4, families=["a"] * 4)
    assert summary["wilson_95"][0] < 1.0
    assert summary["exact_binomial_95"][0] < 1.0


def test_adversarial_client_transforms_public_schema_and_ignores_decoys():
    from seedcode.meshconcept.m51.adversarial_client import make_adversarial_client
    client = make_adversarial_client(
        "m51_adv_confounding_relationship", scenario_seed=510001,
        max_experiments=12)
    try:
        desc = client.describe()
        names = desc.variable_names()
        assert "sigma_decoy" in names
        assert "delta_irrelevant_a" in names
        initial = client.reset()
        assert all("sigma_decoy" in o.variables for o in initial)
        action = {name: 0 for name in names if name not in
                  ("sigma_decoy", "delta_irrelevant_a", "delta_irrelevant_b")}
        action["sigma_decoy"] = 3
        action["delta_irrelevant_a"] = 2
        after = client.experiment(action)
        assert "sigma_decoy" in after.variables
        assert "hidden_latent" not in after.variables
    finally:
        client.close()
    hidden_client = make_adversarial_client(
        "m51_adv_hidden_intermediate", scenario_seed=510001, max_experiments=4)
    try:
        hdesc = hidden_client.describe()
        assert "hidden_latent" not in hdesc.variable_names()
        hidden_client.reset()
        first = hidden_client.experiment({name: 0 for name in
                                          hdesc.variable_names()})
        assert "hidden_latent" in first.variables
    finally:
        hidden_client.close()


def test_leakage_canaries_and_adversarial_probes():
    from seedcode.meshconcept.m51.leakage_audit import audit
    from seedcode.meshconcept.m51.adversarial_benchmarks import (
        context_incompatible_probe, impossible_goal_probe,
    )
    result = audit(".")
    assert result["all_canaries_passed"] is True
    assert result["permission_isolation_proven"] is False
    assert impossible_goal_probe()["expected_behavior_satisfied"] is True
    probe = context_incompatible_probe(510003, 560002)
    assert probe["public_context_similarity"] is not None


def test_adversarial_benchmark_acquisition_integration(tmp_path):
    from seedcode.meshconcept.m51.adversarial_benchmarks import (
        run_family_case,
    )
    protocol = json.loads(Path("configs/meshconcept/m51_protocol_v1.json").read_text())
    case = run_family_case(family="unfamiliar_variables", scenario_seed=510003,
                           output_dir=tmp_path, protocol=protocol,
                           max_experiments=60)
    assert case["expected_behavior_satisfied"] is True
    assert case["concepts_created"] >= 1
    assert case["false_promotion"] is False


def test_freeze_manifest_detects_hash_changes(tmp_path):
    from seedcode.meshconcept.m51.protocol import (
        build_freeze_manifest, verify_freeze_manifest,
    )
    manifest = build_freeze_manifest(".")
    assert verify_freeze_manifest(manifest, ".")["valid"] is True
    tampered = copy.deepcopy(manifest)
    first = next(iter(tampered["implementation_file_hashes"]))
    tampered["implementation_file_hashes"][first] = "0" * 64
    assert verify_freeze_manifest(tampered, ".")["valid"] is False
    tampered2 = copy.deepcopy(manifest)
    tampered2["protocol_sha256"] = "0" * 64
    assert verify_freeze_manifest(tampered2, ".")["valid"] is False


def test_confirmation_seed_manifest_requires_valid_freeze(tmp_path):
    from seedcode.meshconcept.m51.protocol import build_freeze_manifest
    from seedcode.meshconcept.m51.confirmation import (
        generate_confirmation_manifest,
    )
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(build_freeze_manifest(".")))
    bad = copy.deepcopy(build_freeze_manifest("."))
    bad["manifest_sha256"] = "0" * 64
    bad_path = tmp_path / "bad_freeze.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="freeze verification failed"):
        generate_confirmation_manifest(
            bad_path, tmp_path / "seeds.json", families=("unfamiliar_variables",),
            paired_seeds=1)
    manifest = generate_confirmation_manifest(
        freeze_path, tmp_path / "seeds.json",
        families=("unfamiliar_variables", "unidentifiable_relationship"),
        paired_seeds=1, forbidden_seeds=(510001,))
    assert manifest["generated_after_freeze"] is True
    assert len(manifest["seeds"]) == 2
    assert {row["expected_behavior"] for row in manifest["seeds"]} == {
        "acquire", "abstain"}


def test_nondeterminism_check_detects_latent_unidentifiable_target():
    from seedcode.meshconcept.m4.hypotheses import Hypothesis
    from seedcode.meshconcept.m4.investigator import Investigator

    class FlipClient:
        def __init__(self):
            self.calls = {}

        def experiment(self, action):
            key = tuple(sorted(dict(action).items()))
            count = self.calls.get(key, 0)
            self.calls[key] = count + 1
            variables = {**dict(action), "y": count % 2}
            return Observation(observation_id=f"flip-{count}",
                               variables=variables,
                               intervention=dict(action), source="external")

    investigator = Investigator(max_experiments=200)
    hypothesis = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "y",
        "input_vars": ["x"],
        "primitive": {"name": "gate_set", "t": 1, "v": 1}})
    report = investigator._categorical_nondeterminism_check(
        FlipClient(), "y", ["x", "z", "y"], hypothesis)
    assert report is not None
    assert report["unidentifiable_nondeterminism_detected"] is True
    assert len(set(report["observed_values"])) > 1


def test_post_promotion_scorer_excludes_target_and_deduplicates_inputs():
    class FalseConcept:
        input_schema = {"x": {"kind": "categorical"}}
        output_schema = {"y": {"kind": "categorical"}}
        def predict(self, inputs):
            assert set(inputs) == {"x"}
            return {"y": 0}
    scored = score_external_rows(FalseConcept(), [
        {"x": 1, "y": 1, "future": 99},
        {"x": 1, "y": 1, "future": -99},
        {"x": 2, "y": 1}], target="y")
    assert scored["n_unique"] == 2
    assert scored["accuracy"] == 0.0
    assert not scored["all_correct"]
