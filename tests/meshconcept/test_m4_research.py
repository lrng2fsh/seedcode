"""M4 regression tests: isolation/leakage, executable hypotheses, active experiment
selection, interventions, internal/external separation, dependency/permutation recovery,
false-validation rejection, unidentifiable/changing/outside abstention, memory lifecycle,
resumption, negative transfer, frozen checkpoints, budgets/accounting, protocol freeze and
end-to-end CPU smoke/resume/CUDA error."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from seedcode.meshconcept.m21.common import (
    BudgetExceededError, ResourceBudget, ResourceTracker,
)
from seedcode.meshconcept.m4 import audit as AUDIT
from seedcode.meshconcept.m4 import benchmarks as BENCH
from seedcode.meshconcept.m4 import baselines as BASE
from seedcode.meshconcept.m4 import experiments as EXP
from seedcode.meshconcept.m4 import knowledge_reuse as REUSE
from seedcode.meshconcept.m4 import protocol as P4
from seedcode.meshconcept.m4 import report as R4
from seedcode.meshconcept.m4.dependency_discovery import (
    build_dependency_report, permutation_invariance_check,
    variable_permutation_equivariance,
)
from seedcode.meshconcept.m4.environments import oracle as ORACLE
from seedcode.meshconcept.m4.environments.isolation import (
    EnvironmentCommandError, ExperimentBudgetExceeded, IsolatedEnvironmentClient,
    VariableRelabelingClient,
)
from seedcode.meshconcept.m4.evidence import EvidenceError, EvidenceStore
from seedcode.meshconcept.m4.experiment_designer import (
    POLICIES, score_actions, select_action,
)
from seedcode.meshconcept.m4.hypotheses import Hypothesis, are_behaviorally_equivalent
from seedcode.meshconcept.m4.hypothesis_generator import (
    adapt_categorical_prior, generate_categorical_candidates,
    generate_numeric_candidates,
)
from seedcode.meshconcept.m4.internal_simulation import InternalSimulator
from seedcode.meshconcept.m4.investigator import Investigator, run_investigation
from seedcode.meshconcept.m4.observation import Observation, SimulatedPrediction
from seedcode.meshconcept.m4.scientific_memory import (
    LIFECYCLE_STATES, MemoryError as SciMemoryError, ScientificMemory,
)
from seedcode.meshconcept.m4.validation import (
    compare_predictions, validate_hypothesis_external,
)

ROOT = Path(__file__).resolve().parents[2]
M4_PROTOCOL_PATH = ROOT / "configs" / "meshconcept" / "m4_protocol_v1.json"


@pytest.fixture(scope="module")
def m4_protocol():
    return P4.load_m4_protocol(M4_PROTOCOL_PATH)


def _cat_seed(profile: str, start: int = 5000) -> int:
    return int(ORACLE.find_seeds("categorical", profile, 1, start)[0])


def _num_seed(profile: str, start: int = 7000) -> int:
    return int(ORACLE.find_seeds("numerical", profile, 1, start)[0])


def _investigate(environment: str, seed: int, **kwargs):
    client = IsolatedEnvironmentClient(environment=environment, scenario_seed=seed,
                                       max_experiments=240)
    try:
        return run_investigation(client, **kwargs)
    finally:
        client.close()


def test_m4_isolation_static_runtime_no_hidden_leakage():
    audit = AUDIT.run_isolation_audit()
    assert audit["all_checks_passed"] is True, audit["checks"]
    static = audit["static_import_audit"]
    assert static["all_checks_passed"] is True
    assert static["violations"] == []
    runtime = audit["runtime_probe"]
    assert runtime["checks"]["ground_truth_command_rejected"] is True
    assert runtime["checks"]["describe_public_keys_only"] is True
    assert runtime["checks"]["worker_pid_is_separate_process"] is True
    assert runtime["checks"]["client_whitelist_rejects_ground_truth"] is True
    assert runtime["forbidden_keys_in_public_payloads"] == []
    # Public schema contains no hidden names/values.
    client = IsolatedEnvironmentClient(environment="categorical", scenario_seed=123,
                                       max_experiments=5)
    try:
        desc = client.describe().to_dict()
        text = json.dumps(desc)
        for token in ("relations", "equation", "hidden", "latent_relation_sets",
                      "regime_after", "ground_truth", "baseline_correlations"):
            assert token not in text
        assert "spec" not in vars(client)
        assert client._worker.pid != os.getpid()
    finally:
        client.close()


def test_m4_environment_interventions_budget_and_progress_boundary():
    seed = _cat_seed("in_language_atomic")
    truth = ORACLE.ground_truth("categorical", seed)
    rel = truth["relations"][0]
    target = str(rel["output"])
    names = [f"v{i}" for i in range(8)]
    client = IsolatedEnvironmentClient(environment="categorical", scenario_seed=seed,
                                       max_experiments=3)
    try:
        desc = client.describe()
        assert desc.schema == "categorical"
        initial = client.reset()
        assert len(initial) == desc.initial_observations
        action = {name: 2 for name in names if name != target}
        obs = client.experiment(action)
        expected = ORACLE.true_values("categorical", seed, target, [action])[0]
        assert obs.variables[target] == expected
        with pytest.raises(EnvironmentCommandError):
            client.experiment({"unknown": 1})
        # Intervening on the target supplies that exact value (do-intervention).
        action2 = {name: 1 for name in names}
        action2[target] = 3
        obs2 = client.experiment(action2)
        assert obs2.variables[target] == 3
        client.experiment({name: 0 for name in names})
        with pytest.raises(ExperimentBudgetExceeded):
            client.experiment({name: 0 for name in names})
    finally:
        client.close()
    # Numeric bounds and public isolation.
    nseed = _num_seed("linear")
    nclient = IsolatedEnvironmentClient(environment="numerical", scenario_seed=nseed,
                                        max_experiments=2)
    try:
        ndesc = nclient.describe()
        assert ndesc.schema == "continuous"
        assert set(ndesc.inputs) == {f"x{i}" for i in range(6)}
        nclient.reset()
        obs = nclient.experiment({"x0": 1.25, "x1": -0.5})
        assert obs.variables["x0"] == pytest.approx(1.25)
        assert obs.variables["x1"] == pytest.approx(-0.5)
        with pytest.raises(EnvironmentCommandError):
            nclient.experiment({"x0": 99.0})
    finally:
        nclient.close()


def test_m4_hypothesis_generation_competing_evaluation_and_selection():
    # Categorical candidate enumeration / executable model.
    h_true = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v6",
        "input_vars": ["v2"], "primitive": {"name": "gate_set", "t": 2, "v": 3}})
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 4, size=(80, 8))
    y = np.asarray([h_true.predict_mapping({f"v{i}": int(row[i]) for i in range(8)})
                    for row in rows])
    candidates = generate_categorical_candidates([f"v{i}" for i in range(8)], rows, y,
                                                 "v6", max_candidates=300)
    assert candidates
    assert any(are_behaviorally_equivalent(c, h_true,
                                          [{"v2": k} for k in range(4)])
               for c in candidates)
    # Competing hypotheses and information gain selection.
    h1 = Hypothesis(spec={"kind": "categorical", "template": "atomic", "output": "v1",
                          "input_vars": ["v0"],
                          "primitive": {"name": "add", "k": 1}})
    h2 = Hypothesis(spec={"kind": "categorical", "template": "atomic", "output": "v1",
                          "input_vars": ["v0"],
                          "primitive": {"name": "add", "k": 1}})
    h3 = Hypothesis(spec={"kind": "categorical", "template": "atomic", "output": "v1",
                          "input_vars": ["v0"],
                          "primitive": {"name": "const", "c": 2}})
    actions = [{"v0": 0}, {"v0": 1}, {"v0": 2}, {"v0": 3}]
    scores, preds, categorical = score_actions(actions, [h1, h3],
                                               "expected_information_gain")
    assert categorical is True
    # An action where the two primitives disagree carries information.
    disagree = [i for i in range(4) if preds[i][0] != preds[i][1]]
    assert disagree
    assert max(scores[i]["expected_information_gain"] for i in disagree) > 0
    for policy in POLICIES:
        result = select_action(actions, [h1, h3], policy,
                               history_actions=[{"v0": 0}], rng=np.random.default_rng(1))
        assert result.action in actions
    # Numeric template fitting.
    h_lin = Hypothesis(spec={"kind": "numeric", "template": "linear", "output": "y0",
                             "input_vars": ["x1", "x3"],
                             "params": {"a": 0.4, "b": {"x1": -0.8, "x3": 1.4}}})
    X = rng.uniform(-2, 2, size=(90, 6))
    ylin = np.asarray([h_lin.predict_mapping({f"x{j}": row[j] for j in range(6)})
                       for row in X])
    numeric = generate_numeric_candidates([f"x{j}" for j in range(6)], X, ylin, "y0")
    assert numeric[0].template == "linear"
    assert set(numeric[0].input_vars) == {"x1", "x3"}
    assert are_behaviorally_equivalent(numeric[0], h_lin,
                                       [{"x1": 0.2, "x3": -1.0},
                                        {"x1": 1.1, "x3": 0.7}], tolerance=1e-6)


def test_m4_physics_template_and_equivalence_class():
    seed = int(ORACLE.find_seeds("physics", "physics", 1, 8000)[0])
    truth = ORACLE.ground_truth("physics", seed)
    hidden = truth["hidden_parameters"]
    result = _investigate("physics", seed, max_experiments=200, validation_experiments=6,
                          tolerance=0.03)
    score = BENCH.score_result(result, "physics", seed)
    assert result["status"] == "VALIDATED"
    assert score["discovery_success"] is True
    assert result["discovered_relations"][0]["spec"]["template"] == "physics_friction"
    pm = score["physics_metrics"]
    assert pm["template_is_physics"] is True
    assert pm["mass_identified"] and pm["friction_product_identified"]
    assert pm.get("mu_g_equivalence_class_reported") is True
    assert "mu*g" in json.dumps(result["discovered_relations"][0].get("metadata", {}))


def test_m4_internal_external_separation_and_simulation_not_evidence():
    audit = AUDIT.internal_external_separation_audit()
    assert audit["all_checks_passed"] is True
    store = EvidenceStore()
    with pytest.raises(EvidenceError):
        store.add_observation(Observation(observation_id="i", variables={"v0": 1},
                                          source="internal"))
    hyp = Hypothesis(spec={"kind": "categorical", "template": "atomic", "output": "v1",
                           "input_vars": ["v0"],
                           "primitive": {"name": "add", "k": 1}})
    simulator = InternalSimulator(hyp)
    pred = simulator.simulate({"v0": 2})
    assert pred.source == "internal"
    assert pred.values["v1"] == 3
    store.add_internal_prediction(pred)
    assert store.internal_count() == 1 and store.external_count() == 0
    with pytest.raises(EvidenceError):
        store.add_internal_prediction(SimulatedPrediction(
            hypothesis_id="x", action={}, values={}, source="external"))
    # Validated discovery records internal predictions separately and external evidence
    # remains all external.
    seed = _cat_seed("in_language_switch")
    result = _investigate("categorical", seed, max_experiments=240)
    assert result["status"] == "VALIDATED"
    assert result["evidence_summary"]["internal_predictions_separate"] > 0
    assert result["internal_simulations"] > 0
    ev = result.get("evidence")
    if ev:
        assert all(o["source"] == "external" for o in ev["observations"])
        assert all(p["source"] == "internal" for p in ev["internal_predictions"])


def test_m4_dependency_discovery_interventions_invariants_and_permutation():
    switch = Hypothesis(spec={
        "kind": "categorical", "template": "switch", "output": "v5",
        "input_vars": ["v1", "v0"], "function_var": "v1", "context_var": "v0",
        "threshold": 2, "if_primitive": {"name": "gate_inc", "t": 1},
        "else_primitive": {"name": "const", "c": 2}})
    atomic = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v5",
        "input_vars": ["v1"], "primitive": {"name": "gate_inc", "t": 1}})
    obs = [Observation(observation_id=f"o{i}",
                       variables={"v0": i % 4, "v1": (i // 2) % 4,
                                  "v5": switch.predict_mapping(
                                      {"v0": i % 4, "v1": (i // 2) % 4})},
                       intervention={"v0": i % 4, "v2": 1}, source="external")
           for i in range(8)]
    report = build_dependency_report(
        relations=[switch], all_variables=[f"v{i}" for i in range(8)],
        observations=obs, status="VALIDATED", target_candidates=["v5"])
    assert set(report["relevant_variables"]["v5"]) == {"v0", "v1"}
    assert "v2" in report["irrelevant_variables"]["v5"]
    assert len(report["directed_edges"]) == 2
    assert report["interactions"] and report["conditional_dependencies"]
    assert report["distinct_condition_vars"] == ["v0"]
    assert report["manual_task_specific_roles_supplied"] is False
    assert report["multi_intervention_checks"] > 0
    assert report["multi_intervention_accuracy"] == pytest.approx(1.0)
    inv = permutation_invariance_check(switch, [f"v{i}" for i in range(8)])
    assert inv["invariant"] is True
    eq = variable_permutation_equivariance([switch, atomic],
                                           [f"v{i}" for i in range(8)])
    assert eq["all_invariant"] is True
    # Public relabeling wrapper gives equivalent discovery in permuted names.
    seed = _cat_seed("in_language_atomic", 5000)
    inner = IsolatedEnvironmentClient(environment="categorical", scenario_seed=seed,
                                      max_experiments=240)
    try:
        desc = inner.describe()
        names = desc.variable_names()
        mapping = {names[i]: names[(i + 3) % len(names)] for i in range(len(names))}
        wrapper = VariableRelabelingClient(inner, mapping)
        res = Investigator(max_experiments=240, validation_experiments=6).investigate(wrapper)
        assert res["status"] == "VALIDATED"
        # Map discovered relation back to original variable identifiers.
        inv_map = {v: k for k, v in mapping.items()}
        hyp = Hypothesis.from_dict(res["discovered_relations"][0]).permute_variables(inv_map)
        truth = ORACLE.ground_truth("categorical", seed)["relations"][0]
        expected = Hypothesis(spec=truth)
        assert are_behaviorally_equivalent(
            hyp, expected,
            [{f"v{j}": (i + j) % 4 for j in range(8) if f"v{j}" != hyp.output}
             for i in range(6)])
    finally:
        inner.close()


def test_m4_categorical_and_numerical_discovery_validate_unseen_independent_env():
    for profile, start in (("in_language_atomic", 5000),
                           ("in_language_conjunction", 5000),
                           ("in_language_switch", 5000)):
        seed = _cat_seed(profile, start)
        result = _investigate("categorical", seed, max_experiments=240,
                              validation_experiments=6)
        score = BENCH.score_result(result, "categorical", seed)
        assert result["status"] == "VALIDATED", profile
        assert score["discovery_success"] is True, profile
        assert score["relevant_variable_f1"] == pytest.approx(1.0)
        assert result["validation_reports"]
        assert all(r["independent_environment_instance"] for r in
                   result["validation_reports"] if "independent_environment_instance" in r)
        trace = result["trace"]
        for field in ("initial_observation", "existing_prediction",
                      "prediction_failure", "competing_hypotheses",
                      "selected_experiment", "observed_result", "evidence_update",
                      "rejected_explanations", "final_discovered_relationship",
                      "independent_validation"):
            assert field in trace
    for profile in ("linear", "threshold_relu", "conditional_linear", "interaction",
                    "saturation", "quadratic"):
        seed = _num_seed(profile, 7000)
        result = _investigate("numerical", seed, max_experiments=200,
                              validation_experiments=6)
        score = BENCH.score_result(result, "numerical", seed)
        assert result["status"] == "VALIDATED", profile
        assert score["discovery_success"] is True, profile
        assert score["relevant_variable_f1"] == pytest.approx(1.0)


def test_m4_outside_language_unidentifiable_and_changing_abstention():
    expectations = {
        "outside_language": ("OUTSIDE_HYPOTHESIS_LANGUAGE", "SEARCH_EXHAUSTED"),
        "unidentifiable": ("UNIDENTIFIABLE", None),
        "changing": ("CHANGING", None),
    }
    for profile, (contains, second) in expectations.items():
        for env, seed in (("categorical", _cat_seed(profile, 5000)),
                          ("numerical", _num_seed(profile, 7000))):
            result = _investigate(env, seed,
                                  max_experiments=240 if env == "categorical" else 200,
                                  validation_experiments=6)
            score = BENCH.score_result(result, env, seed)
            assert contains in result["status"], (env, profile, result["status"])
            if second:
                assert result.get("search_exhausted") is True
            assert result["relations_found"] == 0
            assert score["false_validation"] is False
            assert score["abstention_correct"] is True
    # Unidentifiable target has no validated relationship and reports provenance-safe
    # abstention; no-relation episode is correctly negative.
    no_seed = _cat_seed("no_relation", 5000)
    nr = _investigate("categorical", no_seed, max_experiments=240)
    nscore = BENCH.score_result(nr, "categorical", no_seed)
    assert nr["status"] == "NO_RELATIONSHIP"
    assert nscore["no_relation_correct"] is True and nscore["false_validation"] is False
    assert nr["relations_found"] == 0


def test_m4_validation_rejects_wrong_hypotheses_and_scoring_false_discovery():
    cat_seed = _cat_seed("in_language_atomic", 5000)
    truth_spec = ORACLE.ground_truth("categorical", cat_seed)["relations"][0]
    truth_h = Hypothesis(spec=truth_spec)
    target = truth_h.output
    wrong_spec = copy.deepcopy(truth_spec)
    wrong_spec["primitive"] = {"name": "const", "c": 0}
    wrong_h = Hypothesis(spec=wrong_spec)
    client = IsolatedEnvironmentClient(environment="categorical",
                                       scenario_seed=cat_seed, max_experiments=20)
    try:
        desc = client.describe()
        true_rep, _ = validate_hypothesis_external(
            environment="categorical", scenario_seed=cat_seed, sampling_seed=None,
            description=desc, hypothesis=truth_h, n_experiments=5, tolerance=0.0)
        wrong_rep, _ = validate_hypothesis_external(
            environment="categorical", scenario_seed=cat_seed, sampling_seed=None,
            description=desc, hypothesis=wrong_h, n_experiments=5, tolerance=0.0)
        assert true_rep["passed"] is True
        assert wrong_rep["passed"] is False
        assert true_rep["independent_environment_instance"] is True
    finally:
        client.close()
    # A fake validated wrong result is scored as false validation.
    fake = {"status": "VALIDATED", "validation_passed": True,
            "discovered_relations": [wrong_h.to_dict()],
            "experiments_used": 1, "validation_experiments": 1,
            "total_experiments": 2, "total_queries_including_initial": 2,
            "initial_observations": 0, "wall_seconds": 0.0,
            "trace": {key: {} for key in (
                "initial_observation", "existing_prediction", "prediction_failure",
                "competing_hypotheses", "selected_experiment", "observed_result",
                "evidence_update", "rejected_explanations",
                "final_discovered_relationship", "independent_validation")}}
    score = BENCH.score_result(fake, "categorical", cat_seed)
    assert score["false_validation"] is True
    assert score["discovery_success"] is False


def test_m4_scientific_memory_lifecycle_persistence_rejected_and_stale_override(tmp_path):
    path = tmp_path / "memory.json"
    memory = ScientificMemory(path)
    rejected = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v1",
        "input_vars": ["v0"], "primitive": {"name": "const", "c": 1}})
    stale = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v2",
        "input_vars": ["v1"], "primitive": {"name": "add", "k": 2}})
    revised = Hypothesis(spec={
        "kind": "categorical", "template": "atomic", "output": "v2",
        "input_vars": ["v1"], "primitive": {"name": "add", "k": 3}})
    inconclusive = Hypothesis(spec={
        "kind": "numeric", "template": "constant", "output": "y0",
        "input_vars": [], "params": {"a": 1.0}})
    e1 = memory.propose(rejected, environment="categorical", provenance="test")
    memory.mark_under_investigation(e1["entry_id"])
    memory.reject(e1["entry_id"], reason="wrong prediction", evidence_ids=["ev1"],
                  contradiction={"observed": 2, "predicted": 1})
    e2 = memory.propose(inconclusive, environment="numerical", provenance="test")
    memory.mark_inconclusive(e2["entry_id"], reason="insufficient evidence")
    e3 = memory.propose(stale, environment="categorical", provenance="test")
    memory.mark_under_investigation(e3["entry_id"])
    memory.validate(e3["entry_id"], reason="initial", evidence_ids=["ev2"])
    memory.apply_new_evidence(e3["entry_id"], validation_passed=False,
                              evidence_ids=["ev3"], reason="new contradiction",
                              contradiction={"mismatch": 1})
    e4 = memory.revise(e3["entry_id"], revised, reason="revised", evidence_ids=["ev4"])
    memory.mark_under_investigation(e4["entry_id"])
    memory.validate(e4["entry_id"], reason="validated", evidence_ids=["ev4"])
    e5 = memory.propose(Hypothesis(spec={
        "kind": "numeric", "template": "linear", "output": "y1",
        "input_vars": ["x0"], "params": {"a": 0.0, "b": {"x0": 1.0}}}),
        environment="numerical", provenance="test")
    assert e5["status"] == "PROPOSED"
    assert memory.get(e1["entry_id"])["status"] == "REJECTED"
    assert memory.get(e3["entry_id"])["status"] == "REVISED"
    assert memory.get(e4["entry_id"])["status"] == "VALIDATED"
    assert set(memory.get(e1["entry_id"])["contradictions"][0].keys())
    obs = [Observation(observation_id="rec1", variables={"v0": 1}, source="external")]
    memory.record_experiment_observations(obs, environment="categorical",
                                          tag="prior")
    reloaded = ScientificMemory(path)
    assert reloaded.summary()["status_counts"]["REJECTED"] == 1
    assert reloaded.get(e3["entry_id"])["status"] == "REVISED"
    assert len(reloaded.get(e3["entry_id"])["contradictions"]) >= 1
    assert len(reloaded.get(e4["entry_id"])["contradictions"]) == 0
    history_states = {step.get("status") for entry in reloaded.entries.values()
                      for step in entry["history"]}
    assert set(LIFECYCLE_STATES) <= history_states
    assert reloaded.retrieve_prior_observations(environment="categorical")[0].variables == {
        "v0": 1}
    with pytest.raises(SciMemoryError):
        reloaded.set_status(e1["entry_id"], "VALIDATED")
    # Non-external observation cannot enter prior memory.
    with pytest.raises(SciMemoryError):
        reloaded.record_experiment_observations([
            Observation(observation_id="bad", variables={"v0": 1}, source="internal")],
            environment="categorical")


def test_m4_resumable_investigation_checkpoint_replay_and_equivalent_result(m4_protocol,
                                                                            tmp_path):
    protocol = m4_protocol.to_dict()
    memory = ScientificMemory(tmp_path / "resume_memory.json")
    resume = EXP._resume_benchmark(protocol, "confirmation_1", memory)
    assert resume["all_checks_passed"] is True, resume
    assert resume["first_status"] == "IN_PROGRESS"
    assert resume["resumed_status"] == "VALIDATED"
    assert resume["resumed_relations"] == resume["uninterrupted_relations"]
    assert resume["checks"]["no_duplicate_evidence_ids_after_resume"] is True


def test_m4_diagnosis_known_genuine_and_search_exhaustion(m4_protocol):
    protocol = m4_protocol.to_dict()
    suite = protocol["fingerprints"]["splits"]["confirmation_1"]["suite_seeds"]["gate_b"]
    results = []
    for case_kind in ("known_solvable", "genuine_unexplained", "outside_language",
                      "unidentifiable"):
        env = "categorical"
        profile = next(iter(suite[case_kind][env]))
        seed = int(suite[case_kind][env][profile][0])
        brief = BENCH.build_diagnosis_brief(env, seed, case_kind)
        prior = Hypothesis(spec=brief["prior_spec"]) if brief.get("prior_spec") else None
        res = _investigate(env, seed, max_experiments=240,
                           prior_hypotheses=[prior] if prior else [])
        pred = BENCH.classify_diagnosis(res, brief.get("prior_spec"))
        results.append({"expected_diagnosis": brief["expected_diagnosis"],
                        "predicted_diagnosis": pred})
        assert pred == brief["expected_diagnosis"], (case_kind, pred)
    metrics = BENCH.compute_diagnosis_metrics(results)
    assert metrics["genuine_precision"] == pytest.approx(1.0)
    assert metrics["genuine_recall"] == pytest.approx(1.0)
    assert metrics["false_discovery_rate_on_solvable_known"] == pytest.approx(0.0)
    assert metrics["search_exhaustion_vs_missing_knowledge_accuracy"] == pytest.approx(1.0)


def test_m4_knowledge_reuse_related_savings_controls_and_negative_transfer(m4_protocol,
                                                                         tmp_path):
    protocol = m4_protocol.to_dict()
    pairs = protocol["fingerprints"]["splits"]["confirmation_1"]["transfer_pairs"]
    pair = pairs["categorical"]["in_language_atomic"][0]
    source = int(pair["source"]); target = int(pair["related_target"])
    unrelated = int(pair["unrelated_target"])
    source_res = EXP.execute_scenario("categorical", source, protocol=protocol)
    source_hyps = [Hypothesis.from_dict(h) for h in source_res["discovered_relations"]]
    assert source_hyps
    scratch = EXP.execute_scenario("categorical", target, protocol=protocol)
    related = EXP.execute_scenario("categorical", target, protocol=protocol,
                                   prior_hypotheses=source_hyps)
    scratch_score = BENCH.score_result(scratch, "categorical", target)
    related_score = BENCH.score_result(related, "categorical", target)
    assert scratch_score["discovery_success"] is True
    assert related_score["discovery_success"] is True
    assert related["total_experiments"] <= scratch["total_experiments"] * 0.80
    # Unrelated concept prior is a real control: it is not accepted as validation and
    # cannot create a false validated relation.
    unrelated_res = EXP.execute_scenario("categorical", unrelated, protocol=protocol)
    unrelated_hyps = [Hypothesis.from_dict(h) for h in
                      unrelated_res["discovered_relations"]]
    unrelated_arm = EXP.execute_scenario("categorical", target, protocol=protocol,
                                         prior_hypotheses=unrelated_hyps)
    u_score = BENCH.score_result(unrelated_arm, "categorical", target)
    assert u_score["discovery_success"] is True
    assert u_score["false_validation"] is False
    # Existing concept composition variant and reuse config contract.
    desc = BENCH._build_public_description("categorical")
    for variant in REUSE.REUSE_VARIANTS:
        cfg = REUSE.variants_configuration(variant, memory=None, description=desc,
                                           source_priors=source_hyps)
        assert set(cfg.keys()) == {"memory", "prior_hypotheses", "prior_observations",
                                   "use_memory_hypotheses", "use_memory_observations"}
    existing_priors = REUSE.frozen_concept_composition_priors(desc)
    assert existing_priors and all(p.kind == "categorical" for p in existing_priors)


def test_m4_budget_enforcement_compute_accounting_and_resource_limits():
    with pytest.raises(ValueError):
        ResourceBudget(max_hours=0.0)
    # Poorly bounded agent stops before exceeding the total experiment budget.
    seed = _cat_seed("in_language_switch", 5000)
    result = _investigate("categorical", seed, max_experiments=8,
                          validation_experiments=6)
    assert result["total_experiments"] <= 8
    assert result["status"] in ("INCONCLUSIVE_BUDGET", "INCONCLUSIVE", "VALIDATED")
    assert result["evidence_summary"]["external_observations"] <= 24 + 8
    tracker = ResourceTracker(ResourceBudget(max_hours=1.0), "cpu")
    with tracker.stage("test_stage") as entry:
        tracker.record_evaluation(calls=3)
    summary = tracker.summary()
    assert summary["totals"]["evaluation_calls"] == 3
    assert summary["totals"]["wall_seconds"] >= 0
    with pytest.raises(ValueError):
        from seedcode.meshconcept.m4.research import run_research_m4
        run_research_m4("outputs/never_used", max_hours=9.0, stage="development")


def test_m4_protocol_freeze_fingerprints_independent_splits_and_tamper(m4_protocol):
    protocol = m4_protocol
    P4.verify_m4_fingerprints(protocol)
    splits = protocol.fingerprints["splits"]
    all_sets = {}
    for split_name, split_data in splits.items():
        seeds = set()
        def walk(obj):
            if isinstance(obj, dict):
                for key, val in obj.items():
                    if key in ("categorical", "numerical", "physics") and \
                            isinstance(val, dict):
                        for profile, seed_list in val.items():
                            if isinstance(seed_list, list):
                                seeds.update(int(s) for s in seed_list)
                    else:
                        walk(val)
            elif isinstance(obj, list):
                for val in obj:
                    walk(val)
        walk(split_data["suite_seeds"])
        for env_pairs in split_data["transfer_pairs"].values():
            for pairs in env_pairs.values():
                for pair in pairs:
                    seeds.update(int(pair[k]) for k in
                                 ("source", "related_target", "unrelated_target"))
        all_sets[split_name] = seeds
    names = list(all_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert all_sets[names[i]].isdisjoint(all_sets[names[j]])
    assert len(protocol.seeds) >= 5
    assert len(protocol.confirmation_seed_bases) >= 2
    assert len(set(protocol.confirmation_seed_bases)) == len(
        protocol.confirmation_seed_bases)
    data = protocol.to_dict()
    # Tampered protocol content is rejected by hash check.
    data["thresholds"]["gate_b_unexplained_diagnosis"]["genuine_precision_min"] = 0.1
    with pytest.raises(ValueError):
        P4.M4Protocol.from_dict(data)
    # Historical M3 frozen protocol preserved unchanged.
    import hashlib
    m3_path = ROOT / "configs" / "meshconcept" / "m3_protocol_v1.json"
    from seedcode.meshconcept.m3 import protocol as P3
    m3 = P3.load_m3_protocol(m3_path)
    assert m3.protocol_sha256 == EXP.M3_FROZEN_PROTOCOL_SHA256
    # Checkpoint manifest detects tampering / modification.
    tmp = Path(os.environ.get("TEMP", ".")) / "m4_manifest_test"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "a.bin").write_bytes(b"original")
    first = EXP._tree_manifest(tmp)
    (tmp / "a.bin").write_bytes(b"changed")
    second = EXP._tree_manifest(tmp)
    assert first["sha256"] != second["sha256"]
    (tmp / "a.bin").unlink()
    (tmp / "a.bin").write_bytes(b"original")
    assert EXP._tree_manifest(tmp)["sha256"] == first["sha256"]


def test_m4_smoke_helpers_scoring_calibration_and_failed_experiments():
    # No-relation scoring and abstention categories.
    fake_no_relation = {
        "status": "NO_RELATIONSHIP", "validation_passed": True,
        "discovered_relations": [], "experiments_used": 5,
        "validation_experiments": 2, "total_experiments": 7,
        "total_queries_including_initial": 31, "initial_observations": 24,
        "wall_seconds": 0.1, "trace": {k: {} for k in (
            "initial_observation", "existing_prediction", "prediction_failure",
            "competing_hypotheses", "selected_experiment", "observed_result",
            "evidence_update", "rejected_explanations",
            "final_discovered_relationship", "independent_validation")}}
    no_seed = _cat_seed("no_relation", 5000)
    sc = BENCH.score_result(fake_no_relation, "categorical", no_seed)
    assert sc["no_relation_correct"] is True and sc["discovery_success"] is True
    calib = EXP.build_uncertainty_calibration([
        {"confidence": 0.98, "score": {"discovery_success": True,
                                       "status": "VALIDATED"}},
        {"confidence": 0.85, "score": {"discovery_success": True,
                                       "status": "OUTSIDE_HYPOTHESIS_LANGUAGE"}},
        {"confidence": 0.5, "score": {"discovery_success": False,
                                      "status": "INCONCLUSIVE"}},
    ])
    assert calib["n"] == 3 and calib["ece"] is not None
    failed = EXP.build_failed_experiments({
        "stage_h": {"episodes": [{"episode_id": "e1", "environment": "categorical",
                                  "profile": "linear", "seed": 1,
                                  "score": {"discovery_success": False,
                                            "status": "OUTSIDE_HYPOTHESIS_LANGUAGE",
                                            "false_validation": False}}]},
        "knowledge_reuse": {"pair_records": [{"pair_index": 0,
                                              "environment": "categorical",
                                              "profile": "in_language_atomic",
                                              "variants": {},
                                              "negative_transfer": {
                                                  "unrelated_concept_init": True}}]},
    })
    assert failed["total_failures_or_imperfect_configs"] >= 2
    assert any(f["failure_type"] == "negative_transfer"
               for f in failed["failures"])


def test_m4_end_to_end_smoke_resume_artifacts_and_cuda_error(tmp_path):
    from seedcode.meshconcept.m4.research import run_research_m4
    out = tmp_path / "m4_smoke"
    summary = run_research_m4(out, device="cpu", max_hours=0.5, smoke=True,
                              verbose=False)
    assert summary["decision"] == "SMOKE_ONLY"
    assert summary["formal_protocol_run"] is False
    required = [
        "protocol.json", "environment.json", "dataset_manifest.json",
        "development_selection.json", "stage_a_reference_report.json",
        "isolation_audit.json", "diagnosis_results.json", "discovery_results.json",
        "experiment_selection.json", "dependency_discovery.json",
        "internal_simulation.json", "validation_memory.json", "knowledge_reuse.json",
        "open_ended_results.json", "baseline_comparison.json", "efficiency_curves.json",
        "false_discovery.json", "uncertainty_calibration.json",
        "statistical_analysis.json", "failed_experiments.json",
        "investigation_traces.json", "resource_usage.json", "results.csv", "report.md",
        "scientific_memory.json", "confirmation_results.json",
    ]
    for name in required:
        assert (out / name).exists(), name
    traces = json.loads((out / "investigation_traces.json").read_text(encoding="utf-8"))
    assert traces["n_traces"] >= 5
    required_trace_fields = traces["required_fields"]
    for trace in traces["traces"][:5]:
        for field in required_trace_fields:
            assert field in trace
    assert (out / "traces").exists() and len(list((out / "traces").glob("trace_*.json"))) >= 5
    # Smoke artifacts include successful and unsuccessful traces when available.
    assert any(t.get("status") == "VALIDATED" for t in traces["traces"])
    assert any(t.get("status") != "VALIDATED" for t in traces["traces"])
    resources = json.loads((out / "resource_usage.json").read_text(encoding="utf-8"))
    assert "m4_accounting" in resources and "totals" in resources
    # Cached resume completes and writes the same artifacts.
    resumed = run_research_m4(out, device="cpu", max_hours=0.5, smoke=True,
                              verbose=False)
    assert resumed["decision"] == "SMOKE_ONLY"
    assert (out / "report.md").exists()
    # CUDA error path when unavailable.
    from unittest import mock
    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA"):
            run_research_m4(tmp_path / "cuda_fail", device="cuda", max_hours=0.5,
                            smoke=True, verbose=False)
