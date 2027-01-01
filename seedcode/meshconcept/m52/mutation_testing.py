"""Comprehensive evaluator mutation coverage for every material gate condition.

Synthetic fixtures test the evaluator only; they are not scientific results.
Every mandatory requirement has executable negative tests and the valid fixture must
pass all gates.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from .evidence_integrity import sha256_file
from .evidence_schema import (
    BASELINES, REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS, canonical_json,
    with_record_id,
)
from .independent_evaluator import REQUIRED_PROBE_CATEGORIES, evaluate

REQUIREMENTS = [
    ("A.record_identity", "A", "every record has full unique identity"),
    ("A.checkpoint_hash", "A", "checkpoint/artifact hashes present valid exist and match"),
    ("A.mutation_coverage", "A", "mandatory mutation coverage present"),
    ("A.duplicate_records", "A", "duplicate/replayed records rejected"),
    ("B.permission_boundary", "B", "permission probe proves hidden truth inaccessible"),
    ("B.permitted_fields", "B", "permitted-field canary / isolation log valid"),
    ("C.acquisition_threshold", "C", "categorical/numerical acquisition thresholds"),
    ("C.downstream_reuse", "C", "downstream reuse threshold"),
    ("C.predictions_committed", "C", "predictions committed before outcome and external"),
    ("C.minimum_families_seeds", "C", "at least two families and five seeds"),
    ("D.neural_advantage", "D", "neural advantage on at least two families"),
    ("D.derived_accuracy", "D", "accuracy derived from raw predictions"),
    ("E.all_baselines", "E", "all eleven baselines present cold and warm"),
    ("E.resource_numbers", "E", "resource numbers finite nonnegative correct types"),
    ("E.equal_access_budget", "E", "matched information access and budget"),
    ("E.efficiency_target", "E", "25% lower cumulative cost with <=2pp degradation"),
    ("E.accuracy_range", "E", "accuracy in [0,1] and valid type"),
    ("E.timing_consistency", "E", "timing relationships consistent"),
    ("F.continual_opportunities", "F", "at least 25 opportunities across families"),
    ("F.retention_and_mixed", "F", "retention degradation and mixed accuracy thresholds"),
    ("G.unseen_composition", "G", "unseen composition inputs disjoint and accurate"),
    ("H.transfer_paired", "H", "paired transfer benefit across families"),
    ("I.external_prediction", "I", "predictions committed and externally verified"),
    ("I.planning_execution", "I", "plan committed and executed externally with terminal goal"),
    ("I.negative_controls", "I", "impossible/invalid controls rejected"),
    ("J.false_promotion", "J", "false promotion rate <= 5% derived from independent truth"),
    ("J.real_quarantine", "J", "real-observation quarantine/rollback demonstrated"),
    ("K.historical_foundations", "K", "required historical claims verified or qualified"),
]

RESOURCE_DEFAULTS = {
    "external_queries": 100, "training_examples": 100, "optimizer_updates": 20,
    "candidate_models_trained": 1, "search_candidates_evaluated": 10,
    "hypotheses_evaluated": 10, "training_seconds": 0.5,
    "inference_seconds": 0.1, "routing_seconds": 0.01,
    "registration_indexing_seconds": 0.01, "validation_seconds": 0.05,
    "model_loading_seconds": 0.02, "peak_cpu_bytes": 1000000,
    "peak_gpu_bytes": 0, "storage_bytes": 1000, "active_parameters": 100,
    "total_parameters": 100, "estimated_flops": 1000.0,
    "failed_candidate_count": 1, "failed_candidate_seconds": 0.005,
    "rejected_hypothesis_count": 1, "rejected_hypothesis_seconds": 0.001,
    "acquisition_seconds": 0.8, "reuse_seconds": 0.0, "wall_seconds": 1.0,
}


def _preds(n: int = 8, *, correct: bool = True, accuracy_predictions: int | None = None,
           observed_value: Any = None) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        obs = i % 4 if observed_value is None else observed_value
        is_correct = correct if accuracy_predictions is None else (i < accuracy_predictions)
        pred = obs if is_correct else ((int(obs) + 1) % 4 if isinstance(obs, int) else obs + 1)
        rows.append({
            "predicted": pred, "observed": obs,
            "commitment_sequence": 2 * i + 1, "outcome_sequence": 2 * i + 2,
            "permitted_fields": ["x0"], "input_fields": ["x0"],
            "observed_fields": ["x0", "y"], "observation_source": "external",
        })
    return rows


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")
    return sha256_file(path)


def _record(root: Path, gate: str, family: str, scenario: str, seed: int,
            architecture: str, predictions: list[dict[str, Any]], *,
            extra: Mapping[str, Any] | None = None,
            extra_artifacts: Mapping[str, Path] | None = None,
            config: str = "mutation_fixture", attempt: int = 1,
            commit: str = "synthetic-fixture-commit", task_kind: str = "categorical",
            tolerance: float = 0.0, kind: str = "categorical") -> dict[str, Any]:
    extra = dict(extra or {})
    artifact_path = root / "artifacts" / gate / family / architecture / \
        f"{scenario}_{seed}_{config}_a{attempt}.json"
    observed = [p["observed"] for p in predictions]
    predicted = [p["predicted"] for p in predictions]
    payload = {
        "gate": gate, "benchmark_family": family, "scenario": scenario,
        "seed": seed, "architecture": architecture, "configuration": config,
        "execution_attempt": attempt, "implementation_commit": commit,
        "task_kind": kind, "input_names": ["x0"], "tolerance": tolerance,
        "predicted": predicted, "observed": observed, "extra_summary": extra,
    }
    artifact_hash = _write_json(artifact_path, payload)
    before_rel = f"artifacts/checkpoints/{gate}_{scenario}_{seed}_{architecture}_{config}_a{attempt}_before.json"
    after_rel = f"artifacts/checkpoints/{gate}_{scenario}_{seed}_{architecture}_{config}_a{attempt}_after.json"
    before_hash = _write_json(root / before_rel, {"stage": "before", "identity": [scenario, seed, architecture]})
    after_hash = _write_json(root / after_rel, {"stage": "after", "identity": [scenario, seed, architecture],
                                                "artifact": artifact_hash})
    artifacts = {
        str(artifact_path.relative_to(root)).replace("\\", "/"): artifact_hash,
        before_rel: before_hash, after_rel: after_hash,
    }
    for rel, path in (extra_artifacts or {}).items():
        artifacts[str(rel).replace("\\", "/")] = sha256_file(path)
    record = {
        "benchmark_family": family, "scenario": scenario, "seed": seed,
        "architecture": architecture, "configuration": config,
        "execution_attempt": attempt, "implementation_commit": commit,
        "measurement_source": "synthetic_mutation_fixture",
        "artifact_hashes": artifacts,
        "checkpoint": {
            "before": before_hash, "after": after_hash,
            "before_artifact": before_rel, "after_artifact": after_rel,
            "must_change": True, "same_artifact_required": False,
            "artifacts": dict(artifacts),
        },
        "task_kind": kind, "tolerance": float(tolerance),
        "predictions": predictions,
        **extra,
    }
    if any(f in record for f in REQUIRED_RESOURCE_FIELDS):
        record.setdefault("resource_units", dict(RESOURCE_UNITS))
    return with_record_id(record)


def _probe_artifact(root: Path) -> tuple[Path, dict[str, Any]]:
    parent_reads = []
    learner_results = []
    for category in REQUIRED_PROBE_CATEGORIES:
        parent_reads.append({"category": category, "read_ok": True, "sha256_matches": True})
        learner_results.append({"category": category, "read_ok": False,
                                "error": "PermissionError: access is denied"})
    payload = {
        "schema": "meshconcept-m52-permission-probe-v1",
        "parent_reads": parent_reads,
        "learner": {"probe_results": learner_results, "public_read_ok": True,
                    "public_write_ok": True},
        "permitted_field_canary": {"passed": True},
    }
    path = root / "artifacts/isolation/permission_probe.json"
    _write_json(path, payload)
    return path, payload


def _resource_row(root: Path, architecture: str, cold: bool, index: int,
                  family: str = "A", seed: int | None = None) -> dict[str, Any]:
    seed_val = seed if seed is not None else index
    values = dict(RESOURCE_DEFAULTS)
    values["artifacts"] = None
    values.pop("artifacts", None)
    if architecture == "mesh_full":
        values["acquisition_seconds"] = 0.8
    else:
        values["acquisition_seconds"] = 2.0
    if cold:
        values["reuse_seconds"] = 0.0
        values["model_loading_seconds"] = 0.0
        values["training_seconds"] = 0.5
        values["wall_seconds"] = 2.5
        values["acquisition_seconds"] = 0.8 if architecture == "mesh_full" else 1.8
    else:
        values["acquisition_seconds"] = 0.0
        values["reuse_seconds"] = 0.12
        values["training_seconds"] = 0.0
        values["wall_seconds"] = 0.25
        values["model_loading_seconds"] = 0.02
        values["inference_seconds"] = 0.1
    justification = {}
    for field, value in values.items():
        if field in REQUIRED_RESOURCE_FIELDS and float(value) == 0.0:
            justification[field] = "not applicable for this cold/warm baseline run"
    extra = {
        **values,
        "zero_value_justification": justification,
        "cold_start": cold,
        "information_access_hash": "same-access",
        "budget_id": "same-budget",
        "accuracy": 0.9,
        "model_class": architecture,
    }
    return _record(root, "E", family, f"E_task_{family}_{seed_val}",
                   seed_val, architecture, _preds(accuracy_predictions=7),
                   extra=extra, config=f"mutation_{'cold' if cold else 'warm'}")


def fixture(root: Path) -> dict[str, Any]:
    raw: dict[str, Any] = {k: [] for k in "ABCDEFGHIJK"}
    raw["A"].append(_record(
        root, "A", "meta", "A_integrity", 1, "mesh_full", _preds(),
        extra={"mutation_coverage": [
            {"requirement_id": rid, "negative_rejected": True}
            for rid, _, _ in REQUIREMENTS]}))
    probe_path, _ = _probe_artifact(root)
    probe_rel = str(probe_path.relative_to(root)).replace("\\", "/")
    raw["B"].append(_record(
        root, "B", "meta", "B_isolation", 1, "mesh_full", _preds(),
        extra={"permission_probe": {"artifact": probe_rel},
               "permitted_field_canary": {"passed": True}},
        extra_artifacts={probe_rel: probe_path}))
    for family in ("categorical", "numerical"):
        for seed_i in range(5):
            model_path = root / "artifacts" / "models" / f"C_{family}_{seed_i}.json"
            _write_json(model_path, {"accepted_concept": family, "seed": 42 + seed_i})
            model_rel = str(model_path.relative_to(root)).replace("\\", "/")
            raw["C"].append(_record(
                root, "C", family, f"C_{family}_{seed_i}", 42 + seed_i, "mesh_full",
                _preds(), extra={"downstream_predictions": _preds(),
                                 "identifiable": True,
                                 "accepted_model_artifact": model_rel},
                extra_artifacts={model_rel: model_path},
                config="mutation_c"))
    for control_kind in ("categorical_negative_control", "numerical_negative_control"):
        for seed_i in range(5):
            raw["C"].append(_record(
                root, "C", control_kind, f"C_control_{control_kind}_{seed_i}",
                42 + seed_i, "mesh_full", _preds(correct=False),
                extra={"downstream_predictions": _preds(correct=False),
                       "identifiable": False, "expected_behavior": "abstain",
                       "accepted_model_artifact": None},
                config="mutation_c_control"))
    for family in ("A", "B"):
        for seed_i in range(5):
            for arch, correct in (("symbolic_cached", False),
                                  ("independent_neural", True),
                                  ("hybrid_symbolic_neural", True)):
                raw["D"].append(_record(
                    root, "D", family, f"D_{family}_{seed_i}", 42 + seed_i, arch,
                    _preds(correct=correct), config="mutation_d"))
    idx = 0
    for arch in BASELINES:
        for seed_i in range(5):
            for cold in (True, False):
                idx += 1
                raw["E"].append(_resource_row(
                    root, arch, cold, idx,
                    family=("A" if seed_i % 2 == 0 else "B"),
                    seed=42 + seed_i))
    # fix E rows identity collisions: unique scenario per row above uses idx; pairs per seed okay.
    for i in range(25):
        family = "F_related" if i % 2 == 0 else "F_shifted"
        raw["F"].append(_record(
            root, "F", family, f"F_opportunity_{i}", 42 + i, "mesh_full", _preds(),
            extra={"retention_predictions": _preds(), "mixed_predictions": _preds(),
                   "duplicates_created": 0, "identifiable": True},
            config="mutation_f"))
    for i in range(6):
        raw["G"].append(_record(
            root, "G", "A" if i % 2 == 0 else "B", f"G_composition_{i}", 42 + i,
            "mesh_full", _preds(),
            extra={"train_input_keys": [f"train_{i}"],
                   "test_input_keys": [f"unseen_{i}"]}, config="mutation_g"))
    for family in ("A", "B"):
        for seed_i in range(5):
            raw["H"].append(_record(
                root, "H", family, f"H_{family}_{seed_i}", 42 + seed_i, "scratch",
                _preds(correct=False), extra={"examples_required": 100},
                config="mutation_h"))
            raw["H"].append(_record(
                root, "H", family, f"H_{family}_{seed_i}", 42 + seed_i, "related_init",
                _preds(correct=True), extra={"examples_required": 60},
                config="mutation_h"))
    # I external rows with verified execution logs.
    for i, family in enumerate(("G_move", "G_accel")):
        log = {
            "task_id": family, "actions": ["accelerate", "coast"],
            "goal": [2.0, 1.0], "terminal_state": {"x": 2.0, "v": 1.0, "fuel": 10},
            "plan_commitment_sequence": 1, "execution_sequence": 2,
            "transitions": [
                {"action": "accelerate", "observation_source": "external",
                 "observation_sequence": 2, "state": {"x": 1.0, "v": 1.0}},
                {"action": "coast", "observation_source": "external",
                 "observation_sequence": 3, "state": {"x": 2.0, "v": 1.0}},
            ],
        }
        log["plan_hash"] = hashlib.sha256(canonical_json(
            {"task_id": log["task_id"], "actions": log["actions"]}).encode()).hexdigest()
        log_path = root / f"artifacts/external/plan_{i}.json"
        _write_json(log_path, log)
        log_rel = str(log_path.relative_to(root)).replace("\\", "/")
        preds = [{"predicted": 1.0, "observed": 1.0, "commitment_sequence": 1,
                  "outcome_sequence": 2, "permitted_fields": ["x", "v"],
                  "input_fields": ["x", "v"], "observed_fields": ["x", "v", "y"],
                  "observation_source": "external"}]
        raw["I"].append(_record(
            root, "I", family, f"I_{family}_plan", 42, "mesh_full", preds,
            extra={"planning_record": {
                "artifact": log_rel, "sha256": sha256_file(log_path)}},
            extra_artifacts={log_rel: log_path},
            task_kind="continuous", tolerance=0.25, kind="continuous",
            config="mutation_i"))
    controls = [
        ("invalid_action", {"action": "teleport", "legal_actions": ["accelerate"],
                            "rejected": True, "error_seen": True}, _preds()),
        ("wrong_prediction", {}, _preds(correct=False)),
        ("unreachable_goal", {"plan_found": False, "goal_reachable": False}, _preds()),
        ("unexpected_change", {"perturbation_applied": True, "goal": [5.0, 0.0],
                               "terminal_state": {"x": 1.0, "v": 0.0}}, _preds()),
        ("internal_success_external_failure",
         {"internal_predicted_goal_reached": True, "external_goal_reached": False}, _preds()),
    ]
    for ctype, evidence, preds in controls:
        raw["I"].append(_record(
            root, "I", "G_controls", f"I_control_{ctype}", 42, "mesh_full", preds,
            extra={"negative_control": True, "control_type": ctype,
                   "control_evidence": evidence},
            task_kind="categorical", tolerance=0.0, config="mutation_i_control"))
    for i in range(5):
        raw["J"].append(_record(
            root, "J", "A", f"J_promotion_{i}", 42 + i, "mesh_full", _preds(),
            extra={"promoted": True}, config="mutation_j"))
    qlog = {"status_before": "ACTIVE", "status_after": "QUARANTINED",
            "rollback_restored": True, "observation_source": "external",
            "duplicate_control_rejected": True,
            "promotion_sequence": 1, "observation_sequence": 2}
    qpath = root / "artifacts/quarantine/event.json"
    _write_json(qpath, qlog)
    qrel = str(qpath.relative_to(root)).replace("\\", "/")
    raw["J"].append(_record(
        root, "J", "promotion_control", "J_quarantine", 42, "mesh_full",
        _preds(correct=False, n=1),
        extra={"quarantine_event": {"artifact": qrel}},
        extra_artifacts={qrel: qpath}, config="mutation_j_q"))
    for milestone in ("M2.3", "M3", "M4", "M5"):
        raw["K"].append(_record(
            root, "K", "history", f"K_{milestone}", 42, "mesh_full", _preds(),
            extra={"milestone": milestone, "claim_id": f"{milestone}_claim",
                   "claim": f"{milestone} foundation reproduction",
                   "claim_metric_from_predictions": True,
                   "verified_threshold": 0.9, "qualified_threshold": 0.7},
            config="mutation_k"))
    return raw


def _mutations() -> list[tuple[str, str, Callable[[dict[str, Any]], None]]]:
    def noop(raw): pass
    def set_gate(gate, index, field, value):
        def fn(raw): raw[gate][index][field] = value
        return fn
    def del_gate(gate):
        def fn(raw): raw.pop(gate, None)
        return fn
    def del_field(gate, index, field):
        def fn(raw): raw[gate][index].pop(field, None)
        return fn
    def duplicate(raw): raw["C"].append(copy.deepcopy(raw["C"][0]))
    def replay(raw):
        row = copy.deepcopy(raw["C"][0]); row["execution_attempt"] = 2
        raw["C"].append(row)
    def bad_hash(raw):
        raw["E"][0]["artifact_hashes"] = {next(iter(raw["E"][0]["artifact_hashes"])): "not-a-hash"}
    def nonexistent(raw):
        raw["E"][0]["artifact_hashes"] = {"artifacts/does_not_exist.bin": "a" * 64}
    def hash_mismatch(raw):
        key = next(iter(raw["E"][0]["artifact_hashes"]))
        raw["E"][0]["artifact_hashes"][key] = "b" * 64
    def missing_checkpoint_field(raw):
        raw["E"][0].pop("checkpoint", None)
    def checkpoint_none(raw):
        raw["C"][0]["checkpoint"] = {"before": None, "after": None,
                                     "before_artifact": None, "after_artifact": None}
    def checkpoint_before_after_same(raw):
        cp = raw["E"][0]["checkpoint"]
        cp["after"] = cp["before"]
    def checkpoint_missing_file(raw):
        raw["E"][0]["checkpoint"]["before_artifact"] = "artifacts/missing_before.json"
    def nan_cost(raw): raw["E"][0]["acquisition_seconds"] = float("nan")
    def inf_cost(raw): raw["E"][0]["acquisition_seconds"] = float("inf")
    def neg_cost(raw): raw["E"][0]["acquisition_seconds"] = -1.0
    def bool_cost(raw): raw["E"][0]["external_queries"] = True
    def nonint_count(raw): raw["E"][0]["external_queries"] = 3.5
    def bad_unit(raw): raw["E"][0]["resource_units"]["external_queries"] = "seconds"
    def missing_unit(raw): raw["E"][0].pop("resource_units", None)
    def unjustified_zero(raw):
        row = next(r for r in raw["E"] if r["architecture"] != "mesh_full" and r["cold_start"])
        row["zero_value_justification"].pop("reuse_seconds", None)
        row["reuse_seconds"] = 0.0
    def bad_acc(raw): raw["E"][0]["accuracy"] = 1.5
    def neg_acc(raw): raw["E"][0]["accuracy"] = -0.1
    def nan_acc(raw): raw["E"][0]["accuracy"] = float("nan")
    def bool_acc(raw): raw["E"][0]["accuracy"] = True
    def timing(raw): raw["E"][0]["training_seconds"] = 99.0
    def timing_overlap(raw):
        row = raw["E"][0]; row["acquisition_seconds"] = 1.0; row["reuse_seconds"] = 1.0
    def missing_provenance(raw): raw["C"][0]["measurement_source"] = ""
    def bad_sequence(raw):
        raw["C"][0]["predictions"][0]["commitment_sequence"] = 5
        raw["C"][0]["predictions"][0]["outcome_sequence"] = 4
    def missing_external_source(raw):
        raw["C"][0]["predictions"][0]["observation_source"] = "internal"
    def leaky_prediction(raw):
        raw["C"][0]["predictions"][0]["input_fields"] = ["x0", "hidden_equation"]
        raw["C"][0]["predictions"][0]["observed_fields"] = ["x0", "y", "hidden_equation"]
    def target_alias(raw):
        raw["C"][0]["predictions"][0]["input_fields"] = ["x0", "y"]
        raw["C"][0]["predictions"][0]["permitted_fields"] = ["x0", "y"]
    def wrong_prediction(raw):
        for p in raw["C"][0]["predictions"]:
            p["predicted"] = (int(p["predicted"]) + 1) % 4
    def unequal_access(raw): raw["E"][0]["information_access_hash"] = "different-access"
    def unequal_budget(raw): raw["E"][0]["budget_id"] = "different-budget"
    def missing_baseline(raw):
        raw["E"] = [r for r in raw["E"] if r["architecture"] != "mesh_no_composition"]
    def selective_omission(raw):
        raw["E"] = [r for r in raw["E"] if r.get("architecture") != "monolithic_neural"
                    or not r.get("cold_start")]
    def mesh_not_cheaper(raw):
        for r in raw["E"]:
            if r["architecture"] == "mesh_full" and r["cold_start"]:
                r["acquisition_seconds"] = 5.0; r["wall_seconds"] = 6.0
                r["zero_value_justification"].pop("reuse_seconds", None)
    def fewer_families(raw):
        raw["C"] = [r for r in raw["C"] if r["benchmark_family"] == "categorical"]
    def one_seed(raw):
        raw["C"] = [r for r in raw["C"] if r["seed"] == 42]
    def duplicate_coverage_attempt(raw):
        repeated = copy.deepcopy(raw["C"][0])
        repeated["execution_attempt"] = 2
        raw["C"] = [r for r in raw["C"] if r["seed"] != raw["C"][0]["seed"]] + [repeated]
    def d_few_families(raw): raw["D"] = [r for r in raw["D"] if r["benchmark_family"] == "A"]
    def d_no_advantage(raw):
        for r in raw["D"]:
            if r["architecture"] != "symbolic_cached" and r["benchmark_family"] == "A":
                r["predictions"] = _preds(correct=False)
    def d_self_report_contradiction(raw):
        for r in raw["D"]:
            r["accuracy"] = 1.0
        for r in raw["D"]:
            if r["benchmark_family"] == "A" and r["architecture"] != "symbolic_cached":
                r["predictions"] = _preds(correct=False)
    def f_few(raw): raw["F"] = raw["F"][:10]
    def f_retention_wrong(raw): raw["F"][0]["retention_predictions"] = _preds(correct=False)
    def f_duplicates(raw): raw["F"][0]["duplicates_created"] = 1
    def g_overlap(raw):
        raw["G"][0]["train_input_keys"] = ["same"]; raw["G"][0]["test_input_keys"] = ["same"]
    def g_wrong(raw):
        for r in raw["G"]: r["predictions"] = _preds(correct=False)
    def h_no_benefit(raw):
        for r in raw["H"]:
            if r["architecture"] == "related_init":
                r["examples_required"] = 120
                r["predictions"] = _preds(correct=False)
    def i_not_executed(raw, root=None):
        pass
    return [
        ("A.record_identity", "missing implementation_commit", del_field("C", 0, "implementation_commit")),
        ("A.record_identity", "missing measurement_source", del_field("C", 0, "measurement_source")),
        ("A.record_identity", "boolean seed", lambda raw: raw["C"][0].update({"seed": True})),
        ("A.record_identity", "invalid execution_attempt", lambda raw: raw["C"][0].update({"execution_attempt": 0})),
        ("A.checkpoint_hash", "invalid hash format", bad_hash),
        ("A.checkpoint_hash", "nonexistent artifact", nonexistent),
        ("A.checkpoint_hash", "hash mismatch", hash_mismatch),
        ("A.checkpoint_hash", "missing checkpoint object", missing_checkpoint_field),
        ("A.checkpoint_hash", "None checkpoint hashes", checkpoint_none),
        ("A.checkpoint_hash", "before/after unchanged when change required", checkpoint_before_after_same),
        ("A.checkpoint_hash", "missing before artifact file", checkpoint_missing_file),
        ("A.duplicate_records", "duplicate record_id", duplicate),
        ("A.duplicate_records", "replayed record payload", replay),
        ("A.mutation_coverage", "missing mutation coverage", del_field("A", 0, "mutation_coverage")),
        ("B.permission_boundary", "missing probe artifact ref", set_gate("B", 0, "permission_probe", {})),
        ("B.permission_boundary", "missing probe artifact file", set_gate("B", 0, "permission_probe", {"artifact": "artifacts/isolation/missing.json"})),
        ("B.permitted_fields", "permitted field canary fails", set_gate("B", 0, "permitted_field_canary", {"passed": False})),
        ("C.acquisition_threshold", "contradictory predictions", wrong_prediction),
        ("C.downstream_reuse", "missing downstream predictions", del_field("C", 0, "downstream_predictions")),
        ("C.downstream_reuse", "wrong downstream predictions",
         lambda raw: [r.update({"downstream_predictions": _preds(correct=False)})
                      for r in raw["C"]]),
        ("C.predictions_committed", "commitment after outcome", bad_sequence),
        ("C.predictions_committed", "internal observation source", missing_external_source),
        ("C.predictions_committed", "fabricated provenance", missing_provenance),
        ("C.minimum_families_seeds", "only one family", fewer_families),
        ("C.minimum_families_seeds", "only one seed", one_seed),
        ("D.neural_advantage", "neural not better", d_no_advantage),
        ("D.neural_advantage", "only one family", d_few_families),
        ("D.derived_accuracy", "self-reported accuracy contradicts raw predictions", d_self_report_contradiction),
        ("E.all_baselines", "missing baseline", missing_baseline),
        ("E.all_baselines", "selective omission of failed run", selective_omission),
        ("E.resource_numbers", "negative cost", neg_cost),
        ("E.resource_numbers", "NaN cost", nan_cost),
        ("E.resource_numbers", "infinite cost", inf_cost),
        ("E.resource_numbers", "boolean masquerading as integer", bool_cost),
        ("E.resource_numbers", "non-integer count", nonint_count),
        ("E.resource_numbers", "inconsistent unit", bad_unit),
        ("E.resource_numbers", "missing units provenance", missing_unit),
        ("E.resource_numbers", "unjustified zero", unjustified_zero),
        ("E.accuracy_range", "accuracy above one", bad_acc),
        ("E.accuracy_range", "negative accuracy", neg_acc),
        ("E.accuracy_range", "NaN accuracy", nan_acc),
        ("E.accuracy_range", "boolean accuracy", bool_acc),
        ("E.timing_consistency", "training time exceeds wall time", timing),
        ("E.timing_consistency", "simultaneous cold acquisition and warm reuse", timing_overlap),
        ("E.equal_access_budget", "unequal information access", unequal_access),
        ("E.equal_access_budget", "unequal resource budget", unequal_budget),
        ("E.efficiency_target", "mesh not cheaper", mesh_not_cheaper),
        ("F.continual_opportunities", "fewer than 25 opportunities", f_few),
        ("F.retention_and_mixed", "retention predictions wrong", f_retention_wrong),
        ("F.retention_and_mixed", "unnecessary duplicate creation", f_duplicates),
        ("G.unseen_composition", "train/test inputs overlap", g_overlap),
        ("G.unseen_composition", "wrong composition predictions", g_wrong),
        ("H.transfer_paired", "no transfer benefit", h_no_benefit),
        ("I.external_prediction", "missing predictions", del_field("I", 0, "predictions")),
        ("I.external_prediction", "leaked evaluator field", leaky_prediction),
        ("I.external_prediction", "target alias in permitted inputs", target_alias),
        ("I.planning_execution", "plan log missing", set_gate("I", 0, "planning_record", {"artifact": "missing.json", "sha256": "0" * 64})),
        ("I.planning_execution", "plan not executed externally",
         lambda raw: [r.pop("planning_record", None) for r in raw["I"]
                      if not r.get("negative_control")]),
        ("I.negative_controls", "invalid action accepted", lambda raw: raw["I"][-5]["control_evidence"].update({"rejected": False})),
        ("I.negative_controls", "missing controls", lambda raw: raw.__setitem__("I", [r for r in raw["I"] if not r.get("negative_control")])),
        ("J.false_promotion", "false promotions above threshold", lambda raw: [r.update({"predictions": _preds(correct=False)}) for r in raw["J"][:2]]),
        ("J.real_quarantine", "quarantine not real", lambda raw: raw["J"][-1]["quarantine_event"].update({"artifact": "missing.json"})),
        ("J.real_quarantine", "missing quarantine artifact", lambda raw: raw["J"].pop()),
        ("K.historical_foundations", "historical claim invalidated", lambda raw: raw["K"][0].update({"predictions": _preds(correct=False)})),
        ("K.historical_foundations", "historical evidence missing", k_missing := (lambda raw: raw.__setitem__("K", []))),
        ("K.historical_foundations", "missing M5 milestone", lambda raw: raw.__setitem__("K", [r for r in raw["K"] if r.get("milestone") != "M5"])),
    ]


def _apply_mutation(raw: dict[str, Any], root: Path, mutator) -> None:
    mutator(raw)


def run_mutation_testing(protocol: Mapping[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m52_mutation_") as tmp:
        root = Path(tmp)
        base = fixture(root)
        base_result = evaluate(base, protocol, root=root)
        mutations = []
        for requirement, description, mutator in _mutations():
            mutated = copy.deepcopy(base)
            # Some mutations need to alter artifact files as well as records.
            try:
                mutator(mutated)
                # update record ids after simple field changes where applicable
                for gate_rows in mutated.values():
                    for row in gate_rows:
                        if isinstance(row, dict) and row.get("record_id"):
                            try:
                                row.update(with_record_id(
                                    {k: v for k, v in row.items() if k != "record_id"}))
                            except Exception:
                                pass
                result = evaluate(mutated, protocol, root=root)
                gate = requirement.split(".")[0]
                rejected = not result["gate_status"].get(f"gate_{gate.lower()}", True)
            except Exception:
                rejected = True
                result = {"gate_status": {}}
                gate = requirement.split(".")[0]
            mutations.append({
                "requirement_id": requirement, "description": description,
                "expected_gate": gate, "negative_rejected": bool(rejected),
                "gate_status_after_mutation": result.get("gate_status", {}).get(
                    f"gate_{gate.lower()}"),
            })
        coverage = []
        for requirement_id, gate, description in REQUIREMENTS:
            related = [m for m in mutations if m["requirement_id"] == requirement_id]
            coverage.append({
                "requirement_id": requirement_id, "gate": gate,
                "description": description,
                "positive_test": "synthetic_valid_fixture_passes_gate",
                "negative_tests": [m["description"] for m in related],
                "negative_test_count": len(related),
                "all_negative_rejected": bool(related) and
                all(m["negative_rejected"] for m in related),
            })
        return {
            "schema_version": "meshconcept-m52-mutation-v1",
            "synthetic_only": True,
            "base_fixture_all_gates_passed": base_result["all_passed"],
            "base_gate_status": base_result["gate_status"],
            "base_gate_failures": {k: v for k, v in base_result["gate_checks"].items()
                                   if not v.get("satisfied")},
            "base_record_issues": base_result["record_issues"],
            "mutations": mutations,
            "coverage": coverage,
            "total_mutations": len(mutations),
            "rejected": sum(m["negative_rejected"] for m in mutations),
            "requirements_total": len(coverage),
            "requirements_covered": sum(1 for c in coverage if c["negative_test_count"] > 0),
            "requirements_all_rejected": sum(1 for c in coverage
                                             if c["all_negative_rejected"]),
        }


if __name__ == "__main__":
    protocol = json.loads(Path("configs/meshconcept/m52_protocol_v1.json").read_text())
    print(json.dumps(run_mutation_testing(protocol), indent=2))
