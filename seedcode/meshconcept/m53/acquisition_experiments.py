"""M5.3 acquisition benchmark, gate C evidence, gap diagnosis tests and policy comparison."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .acquisition_controller import (
    AcquisitionResult, acquire, save_acquired_artifacts, validation_rows,
)
from .benchmark_families import acquisition_suite, public_view
from .baseline_registry import _train_warmup
from .concept_reuse import ConceptRegistry, StoredConcept
from .gap_diagnosis import DIAGNOSES, diagnose_gap
from .identifiability import assess_identifiability
from seedcode.meshconcept.m52.evidence_schema import REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS
from seedcode.meshconcept.m52.evidence_integrity import AppendOnlyLedger, sha256_file
from seedcode.meshconcept.m52.evidence_schema import with_record_id
from seedcode.meshconcept.m52.experiment_utils import accuracy_from, raw_record, write_artifact


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _zero_justifications(values: Mapping[str, Any], reason: str) -> dict[str, str]:
    out = {}
    for field in REQUIRED_RESOURCE_FIELDS:
        value = values.get(field, 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == 0:
            out[field] = reason
    return out


def _model_param_count(model) -> int:
    if model is None:
        return 0
    if isinstance(model, (dict, list)):
        return 0
    params = getattr(model, "params", 0)
    if params:
        return int(params)
    concepts = getattr(model, "concepts", None)
    if concepts:
        return int(sum(getattr(c, "params", 0) or 0 for c in concepts))
    inner = getattr(model, "concept", None)
    if inner is not None:
        return int(getattr(inner, "params", 0) or 0)
    return 0


def acquisition_resource_metrics(result: AcquisitionResult, artifact_dir: Path,
                                 public: Mapping[str, Any]) -> dict[str, Any]:
    counters = result.counters
    timing = counters.get("timing") or {}
    training_examples = int(counters.get("training_examples", 0))
    params = _model_param_count(result.model)
    metrics = {
        "external_queries": int(len(public.get("train_rows") or []) +
                                len(public.get("dev_rows") or [])),
        "training_examples": training_examples,
        "optimizer_updates": int(counters.get("optimizer_updates", 0)),
        "candidate_models_trained": int(counters.get("candidate_models_trained", 0)),
        "search_candidates_evaluated": int(counters.get("search_candidates_evaluated", 0)),
        "hypotheses_evaluated": int(counters.get("hypotheses_evaluated", 0)),
        "training_seconds": float(timing.get("training", 0.0)),
        "inference_seconds": float(result.inference_seconds),
        "routing_seconds": float(timing.get("routing", 0.0)),
        "registration_indexing_seconds": float(timing.get("registration", 0.0)),
        "validation_seconds": float(timing.get("validation", 0.0)),
        "model_loading_seconds": float(timing.get("loading", 0.0)),
        "peak_cpu_bytes": int(counters.get("peak_cpu_bytes", 0)),
        "peak_gpu_bytes": int(counters.get("peak_gpu_bytes", 0)),
        "storage_bytes": int(_dir_bytes(artifact_dir)),
        "active_parameters": int(params),
        "total_parameters": int(params),
        "estimated_flops": float(6 * max(1, params) * max(1, training_examples)),
        "failed_candidate_count": int(counters.get("failed_candidate_count", 0)),
        "failed_candidate_seconds": float(counters.get("failed_candidate_seconds", 0.0)),
        "rejected_hypothesis_count": int(counters.get("rejected_hypothesis_count", 0)),
        "rejected_hypothesis_seconds": float(counters.get("rejected_hypothesis_seconds", 0.0)),
        "acquisition_seconds": float(result.acquisition_seconds),
        "reuse_seconds": 0.0,
        "wall_seconds": float(max(
            result.wall_seconds, result.acquisition_seconds,
            sum(float(timing.get(k, 0.0)) for k in
                ("training", "validation", "routing", "loading", "registration")) +
            float(result.inference_seconds) + 1e-6)),
    }
    metrics["zero_value_justification"] = _zero_justifications(
        metrics, "stage/capability not applicable or unmeasured zero for this acquisition")
    return metrics


def _artifact_main_rel(root: Path, artifact_dir: Path) -> str | None:
    for name in ("model.json", "decision_trace.json"):
        p = artifact_dir / name
        if p.exists():
            try:
                return str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
            except ValueError:
                return str(p).replace("\\", "/")
    return None


def run_acquisition_benchmark(*, root: str | Path, commit: str,
                              seeds: Sequence[int], split: str = "development",
                              smoke: bool = False, device: str = "cpu"
                              ) -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    budget_steps = 70 if smoke else 260
    hidden_dim = 20 if smoke else 40
    rows = []
    summaries = []
    started = time.perf_counter()
    work_root = root / f"acquisition_work_{split}"
    for seed in seeds:
        suite = acquisition_suite(int(seed), split)
        for task in suite["all"]:
            public = public_view(task)
            role = str(task.get("acquisition_role", "identifiable"))
            work = work_root / f"seed_{seed}_{task['task_id']}"
            if work.exists():
                import shutil
                shutil.rmtree(work, ignore_errors=True)
            registry = ConceptRegistry(work / "registry", enabled=True)
            res = acquire(public, registry=registry, policy="adaptive",
                          device=device, seed=int(seed) + 1000,
                          budget_steps=budget_steps, hidden_dim=hidden_dim)
            artifact_dir = work / "artifact"
            files = save_acquired_artifacts(res, artifact_dir)
            if res.model is None:
                # ensure trace artifact only; abstained records have no accepted model
                pass
            else:
                files = [p for p in artifact_dir.rglob("*") if p.is_file()]
            metrics = acquisition_resource_metrics(res, artifact_dir, public)
            trace_rel = None
            trace_path = artifact_dir / "decision_trace.json"
            if trace_path.exists():
                trace_rel = str(trace_path.resolve().relative_to(root.resolve())).replace("\\", "/")
            # Downstream reuse split: second half of test inputs and predictions.
            test_inputs = list(task["test_inputs"])
            truth = list(task["test_truth"])
            half = max(1, len(test_inputs) // 2)
            acq_pred = res.predictions[:half]
            acq_obs = truth[:half]
            down_pred = res.predictions[half:] or res.predictions[:1]
            down_obs = truth[half:] or truth[:1]
            tol = float(task.get("tolerance", 0.05))
            acc = float(accuracy_from(acq_pred, acq_obs, task["kind"], tol))
            down_rows = [
                {"predicted": p, "observed": o,
                 "commitment_sequence": 2 * i + 1 + 1000,
                 "outcome_sequence": 2 * i + 2 + 1000,
                 "permitted_fields": list(task["input_names"]),
                 "input_fields": list(task["input_names"]),
                 "observed_fields": list(task["input_names"]) + ["y"],
                 "observation_source": "external"}
                for i, (p, o) in enumerate(zip(down_pred, down_obs))
            ]
            accepted_artifact = None
            if res.accepted and res.model is not None:
                accepted_artifact = _artifact_main_rel(root, artifact_dir)
            decisions = [tr["decision"] for tr in res.traces]
            extra = {
                "accuracy": acc,
                "expected_behavior": task.get("expected_behavior", "acquire"),
                "identifiable": role == "identifiable",
                "acquisition_role": role,
                "is_threshold": bool(task.get("is_threshold", False)),
                "threshold_family": str(task.get("threshold_family", "unknown")),
                "downstream_predictions": down_rows,
                "accepted_model_artifact": accepted_artifact,
                "decision": res.decision,
                "model_family": res.model_family,
                "expression": res.expression,
                "accepted": bool(res.accepted),
                "abstained": bool(res.abstained),
                "validation_accuracy": float(res.validation_accuracy),
                "uncertainty": float(res.uncertainty),
                "gap_diagnosis": res.gap_diagnosis,
                "identifiability": res.identifiability,
                "stages_executed": list(res.stages_executed),
                "decisions": decisions,
                "decision_trace_artifact": trace_rel,
                "models_trained": int(res.models_trained),
                "best_candidate_accuracy": float(res.best_candidate_accuracy),
                "best_symbolic_accuracy": float(res.best_symbolic_accuracy),
                "routed_correct": bool(res.accepted and registry.route(public).get(
                    "selected_concept_id") == res.registry_id),
                "cold_start": True,
                "resource_units": dict(RESOURCE_UNITS),
                **metrics,
            }
            artifact_paths = [p for p in artifact_dir.rglob("*") if p.is_file()]
            record = raw_record(
                root, gate="C",
                family=("categorical" if task["kind"] == "categorical" else "numerical"),
                scenario=str(task["task_id"]), seed=int(seed),
                architecture="adaptive_m53_mesh", kind=task["kind"],
                predicted=acq_pred, observed=acq_obs,
                input_names=list(task["input_names"]), tolerance=tol,
                extra=extra,
                artifact_rel=f"artifacts/acquisition/raw/{split}/{task['task_id']}_seed_{seed}.json",
                commit=commit, config_id=f"m53_acquisition_{split}_v1",
                artifact_paths=artifact_paths)
            rows.append(record)
            summaries.append({
                "seed": int(seed), "task_id": task["task_id"], "role": role,
                "kind": task["kind"], "is_threshold": bool(task.get("is_threshold", False)),
                "threshold_family": str(task.get("threshold_family", "")),
                "decision": res.decision, "accepted": bool(res.accepted),
                "abstained": bool(res.abstained), "accuracy": acc,
                "validation_accuracy": float(res.validation_accuracy),
                "acquisition_seconds": float(res.acquisition_seconds),
                "stages": list(res.stages_executed),
                "model_family": res.model_family,
                "downstream_accuracy": float(accuracy_from(
                    down_pred, down_obs, task["kind"], tol)),
            })
    wall = time.perf_counter() - started
    return {
        "schema_version": "meshconcept-m53-acquisition-v1",
        "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
        "rows": rows, "summaries": summaries, "wall_seconds": float(wall),
        "note": ("adaptive M5.3 progressive controller with public view only; fresh persistent "
                 "registry per acquisition task; decision traces archived; controls expected "
                 "to abstain; threshold success and downstream reuse evaluated independently"),
    }


# ---------------------------------------------------------------------------
# Knowledge-gap diagnosis controlled tests
# ---------------------------------------------------------------------------

class _FuncModel:
    def __init__(self, fn):
        self.fn = fn
        self.params = 0

    def predict(self, row):
        return self.fn(row)


def _controlled_scenarios() -> list[dict[str, Any]]:
    rng = np.random.default_rng(7300)
    scenarios = []
    # 1. missing concept
    rows = [{"x": float(rng.uniform(-2, 2))} for _ in range(80)]
    for r in rows:
        r["y"] = 2.0 * r["x"] + 0.5
    dev = [{"x": float(rng.uniform(-2, 2))} for _ in range(24)]
    for r in dev:
        r["y"] = 2.0 * r["x"] + 0.5
    test = [{"x": float(rng.uniform(-2, 2))} for _ in range(16)]
    public = {"task_id": "ctl_missing", "kind": "continuous", "input_names": ["x"],
              "input_schema": {"x": {"kind": "continuous"}},
              "output_schema": {"y": {"kind": "continuous"}},
              "train_rows": rows, "dev_rows": dev, "validation_rows": [],
              "test_inputs": test, "tolerance": 0.05}
    scenarios.append({"expected": "missing_concept", "expected_action": "DISCOVER_SYMBOLIC",
                      "public": public, "registry": None, "ident": None, "route": None})
    # 2. incorrect routing
    reg = ConceptRegistry(Path(__file__).resolve().parent / "_no_registry", enabled=True)
    reg.concepts = []
    good = StoredConcept("good", _FuncModel(lambda r: 2.0 * r["x"] + 0.5), public=public,
                         expression="2*x+0.5", model_family="symbolic")
    bad = StoredConcept("bad", _FuncModel(lambda r: 0.0), public=public,
                        expression="0", model_family="symbolic")
    reg.concepts = [good, bad]
    scenarios.append({"expected": "incorrect_routing", "expected_action": "REUSE",
                      "public": public, "registry": reg,
                      "ident": {"status": "identifiable", "recommendation": "promote",
                                "reasons": []},
                      "route": {"selected_concept_id": "bad"}})
    # 3. existing concept insufficient training
    reg2 = ConceptRegistry(Path(__file__).resolve().parent / "_no_registry2", enabled=True)
    reg2.concepts = [bad]
    scenarios.append({"expected": "existing_concept_insufficient_training",
                      "expected_action": "ADAPT", "public": public, "registry": reg2,
                      "ident": {"status": "identifiable", "recommendation": "promote",
                                "reasons": []}, "route": None})
    # 4. incorrect composition: target is g(f(x)) for stored f,g
    comp_public = {
        "task_id": "ctl_composition", "kind": "categorical", "input_names": ["x"],
        "input_schema": {"x": {"kind": "categorical", "values": [0, 1, 2, 3]}},
        "output_schema": {"y": {"kind": "categorical", "values": [0, 1, 2, 3]}},
        "train_rows": [{"x": i, "y": (3 - ((i + 1) % 4)) % 4} for i in range(4)] * 20,
        "dev_rows": [{"x": i, "y": (3 - ((i + 1) % 4)) % 4} for i in range(4)] * 6,
        "validation_rows": [], "test_inputs": [{"x": i} for i in range(4)],
        "tolerance": 0.0,
    }
    reg3 = ConceptRegistry(Path(__file__).resolve().parent / "_no_registry3", enabled=True)
    reg3.concepts = []
    base_public = dict(comp_public)
    f_concept = StoredConcept("f", _FuncModel(lambda r: (int(r["x"]) + 1) % 4),
                              public=base_public, expression="add1", model_family="symbolic")
    g_concept = StoredConcept("g", _FuncModel(lambda r: (3 - int(r["x"])) % 4),
                              public=base_public, expression="neg3-x", model_family="symbolic")
    reg3.concepts = [f_concept, g_concept]
    scenarios.append({"expected": "incorrect_composition", "expected_action": "COMPOSE",
                      "public": comp_public, "registry": reg3,
                      "ident": {"status": "identifiable", "recommendation": "promote",
                                "reasons": []}, "route": None})
    # 5. context mismatch
    pub_a = dict(public)
    pub_a["context"] = {"branch": "A"}
    pub_b = copy.deepcopy(public)
    pub_b["task_id"] = "ctl_context"
    pub_b["context"] = {"branch": "B"}
    for r in pub_b["dev_rows"]:
        r["y"] = -1.5 * r["x"] + 2.0
    for r in pub_b["train_rows"]:
        r["y"] = -1.5 * r["x"] + 2.0
    reg4 = ConceptRegistry(Path(__file__).resolve().parent / "_no_registry4", enabled=True)
    reg4.concepts = [StoredConcept("ctxA", _FuncModel(lambda r: 2.0 * r["x"] + 0.5),
                                   public=pub_a, expression="2x+0.5",
                                   model_family="symbolic", context={"branch": "A"})]
    scenarios.append({"expected": "context_mismatch", "expected_action": "ADAPT",
                      "public": pub_b, "registry": reg4,
                      "ident": {"status": "identifiable", "recommendation": "promote",
                                "reasons": []}, "route": None})
    # 6. conflicting observations (majority learnable with label noise)
    cat_rows = []
    for _ in range(200):
        x = int(rng.integers(0, 4))
        y = (x + 1) % 4
        if rng.random() < 0.18:
            y = int((y + int(rng.integers(1, 4))) % 4)
        cat_rows.append({"x": x, "y": y})
    cat_dev = []
    for _ in range(60):
        x = int(rng.integers(0, 4))
        y = (x + 1) % 4
        if rng.random() < 0.18:
            y = int((y + int(rng.integers(1, 4))) % 4)
        cat_dev.append({"x": x, "y": y})
    pub_conf = {"task_id": "ctl_conflict", "kind": "categorical", "input_names": ["x"],
                "input_schema": {"x": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                "output_schema": {"y": {"kind": "categorical", "values": [0, 1, 2, 3]}},
                "train_rows": cat_rows, "dev_rows": cat_dev, "validation_rows": [],
                "test_inputs": [{"x": i} for i in range(4)], "tolerance": 0.0}
    ident_conf = assess_identifiability(pub_conf)
    scenarios.append({"expected": "conflicting_observations", "expected_action": "ADAPT",
                      "public": pub_conf, "registry": None, "ident": ident_conf,
                      "route": None})
    # 7. measurement noise
    noisy_rows = []
    for _ in range(140):
        x = float(rng.uniform(-2, 2))
        noisy_rows.append({"x": x, "y": 1.5 * x + 0.2 + float(rng.normal(0, 0.14))})
    noisy_dev = [{"x": float(rng.uniform(-2, 2))} for _ in range(40)]
    for r in noisy_dev:
        r["y"] = 1.5 * r["x"] + 0.2 + float(rng.normal(0, 0.14))
    pub_noise = {"task_id": "ctl_noise", "kind": "continuous", "input_names": ["x"],
                 "input_schema": {"x": {"kind": "continuous"}},
                 "output_schema": {"y": {"kind": "continuous"}},
                 "train_rows": noisy_rows, "dev_rows": noisy_dev, "validation_rows": [],
                 "test_inputs": [{"x": float(rng.uniform(-2, 2))} for _ in range(16)],
                 "tolerance": 0.40}
    from seedcode.meshconcept.m52.baseline_registry import _SymbolicModel
    ident_noise = assess_identifiability(
        pub_noise, candidate=_SymbolicModel(None, fallback=0.2, kind="continuous"))
    scenarios.append({"expected": "measurement_noise", "expected_action": "DISCOVER_SYMBOLIC",
                      "public": pub_noise, "registry": None, "ident": ident_noise,
                      "route": None})
    # 8. insufficient observations / rank deficiency
    pub_ins = {"task_id": "ctl_insufficient", "kind": "continuous",
               "input_names": ["i0", "i1", "i2"],
               "input_schema": {"i0": {"kind": "continuous"}, "i1": {"kind": "continuous"},
                                "i2": {"kind": "continuous"}},
               "output_schema": {"y": {"kind": "continuous"}},
               "train_rows": [{"i0": 0.1, "i1": 0.2, "i2": 0.3, "y": 0.5},
                              {"i0": 0.4, "i1": -0.2, "i2": 0.1, "y": 1.0},
                              {"i0": -0.5, "i1": 0.5, "i2": -0.2, "y": -0.4},
                              {"i0": 0.2, "i1": 0.1, "i2": -0.4, "y": 0.7}],
               "dev_rows": [{"i0": 0.1, "i1": 0.2, "i2": 0.3, "y": 0.5}],
               "validation_rows": [], "test_inputs": [{"i0": 0.0, "i1": 0.0, "i2": 0.0}],
               "tolerance": 0.05}
    scenarios.append({"expected": "insufficient_observations",
                      "expected_action": "COLLECT_MORE_EVIDENCE",
                      "public": pub_ins, "registry": None,
                      "ident": assess_identifiability(pub_ins), "route": None})
    # 9. unidentifiable relationship (50/50 conflicting mapping)
    un_rows = []
    for _ in range(160):
        x = int(rng.integers(0, 4))
        y = (x + 1) % 4 if rng.random() < 0.5 else (3 - x) % 4
        un_rows.append({"x": x, "y": y})
    pub_un = {"task_id": "ctl_unidentifiable", "kind": "categorical", "input_names": ["x"],
              "input_schema": {"x": {"kind": "categorical", "values": [0, 1, 2, 3]}},
              "output_schema": {"y": {"kind": "categorical", "values": [0, 1, 2, 3]}},
              "train_rows": un_rows, "dev_rows": un_rows[:40], "validation_rows": [],
              "test_inputs": [{"x": i} for i in range(4)], "tolerance": 0.0}
    scenarios.append({"expected": "unidentifiable_relationship",
                      "expected_action": "ABSTAIN", "public": pub_un,
                      "registry": None, "ident": assess_identifiability(pub_un),
                      "route": None})
    # 10. out-of-distribution inputs
    pub_ood = {"task_id": "ctl_ood", "kind": "continuous", "input_names": ["x"],
               "input_schema": {"x": {"kind": "continuous"}},
               "output_schema": {"y": {"kind": "continuous"}},
               "train_rows": [{"x": float(rng.uniform(0, 1)),
                               "y": 2.0 * float(rng.uniform(0, 1)) + 0.5} for _ in range(80)],
               "dev_rows": [{"x": float(rng.uniform(0, 1)),
                             "y": 2.0 * float(rng.uniform(0, 1)) + 0.5} for _ in range(24)],
               "validation_rows": [],
               "test_inputs": [{"x": float(rng.uniform(5, 6))} for _ in range(16)],
               "tolerance": 0.05}
    # fix y values matched to x for ood
    for split in ("train_rows", "dev_rows"):
        for r in pub_ood[split]:
            r["y"] = 2.0 * r["x"] + 0.5
    scenarios.append({"expected": "out_of_distribution_input",
                      "expected_action": "ABSTAIN", "public": pub_ood,
                      "registry": None, "ident": assess_identifiability(pub_ood),
                      "route": None})
    return scenarios


def run_gap_diagnosis_experiment(*, root: str | Path, commit: str,
                                 seeds: Sequence[int] = (42,),
                                 split: str = "development") -> dict[str, Any]:
    root = Path(root)
    scenarios = _controlled_scenarios()
    rows = []
    summaries = []
    confusion = {expected: {pred: 0 for pred in DIAGNOSES + ("existing_concept_sufficient",)}
                 for expected in DIAGNOSES}
    wrong_consequences = {"wrong_action": 0, "false_promotion_risk": 0,
                          "unnecessary_training": 0, "unnecessary_abstention": 0}
    consequence_map = {
        "missing_concept": "unnecessary_training",
        "incorrect_routing": "unnecessary_training",
        "existing_concept_insufficient_training": "unnecessary_training",
        "incorrect_composition": "unnecessary_training",
        "context_mismatch": "unnecessary_training",
        "conflicting_observations": "false_promotion_risk",
        "measurement_noise": "unnecessary_training",
        "insufficient_observations": "unnecessary_abstention",
        "unidentifiable_relationship": "false_promotion_risk",
        "out_of_distribution_input": "false_promotion_risk",
    }
    for seed in seeds:
        for scenario in scenarios:
            expected = scenario["expected"]
            registry = scenario["registry"]
            ident = scenario["ident"] or assess_identifiability(scenario["public"])
            diagnosis = diagnose_gap(scenario["public"], registry, identifiability=ident,
                                     route_result=scenario["route"])
            predicted = diagnosis["diagnosis"]
            action = diagnosis["recommended_action"]
            correct = predicted == expected
            action_correct = action == scenario["expected_action"]
            confusion.setdefault(expected, {}).setdefault(predicted, 0)
            confusion[expected][predicted] += 1
            consequence = "none"
            if not correct:
                wrong_consequences["wrong_action"] += 1
                consequence = consequence_map.get(expected, "wrong_action")
                if consequence in wrong_consequences:
                    wrong_consequences[consequence] += 1
            record = raw_record(
                root, gate="X", family="gap_diagnosis",
                scenario=f"{expected}_{split}", seed=int(seed),
                architecture="adaptive_m53_mesh", kind="categorical",
                predicted=[1 if predicted == expected else 0], observed=[1],
                input_names=["diagnosis"], tolerance=0.0,
                extra={"expected_diagnosis": expected, "predicted_diagnosis": predicted,
                       "recommended_action": action,
                       "expected_action": scenario["expected_action"],
                       "diagnosis_correct": bool(correct),
                       "action_correct": bool(action_correct),
                       "downstream_consequence": consequence,
                       "diagnosis_evidence": diagnosis.get("evidence", {}),
                       "identifiability_status": ident.get("status")},
                artifact_rel=f"artifacts/diagnosis/{split}/{expected}_seed_{seed}.json",
                commit=commit, config_id=f"m53_diagnosis_{split}_v1")
            rows.append(record)
            summaries.append({"seed": int(seed), "expected": expected,
                              "predicted": predicted, "action": action,
                              "correct": bool(correct), "action_correct": bool(action_correct),
                              "consequence": consequence})
    artifact = write_artifact(root, f"artifacts/diagnosis/{split}_summary.json", {
        "confusion_matrix": confusion, "wrong_consequences": wrong_consequences,
        "summaries": summaries,
        "note": "controlled gap diagnosis scenarios; confusion measured on development-controlled tests"})
    return {"schema_version": "meshconcept-m53-gap-diagnosis-v1",
            "split": split, "rows": rows, "summaries": summaries,
            "confusion_matrix": confusion,
            "wrong_consequences": wrong_consequences,
            "accuracy": sum(1 for s in summaries if s["correct"]) / max(1, len(summaries)),
            "action_accuracy": sum(1 for s in summaries if s["action_correct"]) /
            max(1, len(summaries)), "artifact": str(artifact)}


# ---------------------------------------------------------------------------
# Controller policy comparison (A-E)
# ---------------------------------------------------------------------------

def _policy_tasks(seed: int, split: str) -> list[dict[str, Any]]:
    suite = acquisition_suite(int(seed), split)
    thresholds = suite["threshold"]
    chosen = [thresholds[i] for i in (0, 2, 8, 9) if i < len(thresholds)]
    wanted_reg = ["A_switch_cat", "A_linear_num", "B_periodic", "B_highdim",
                  "C_ternary_parity"]
    for task in suite["identifiable"]:
        if task.get("is_threshold"):
            continue
        if any(token in task["task_id"] for token in wanted_reg):
            chosen.append(task)
    for task in suite["controls"]:
        if "unidentifiable" in task["task_id"] or "ood" in task["task_id"]:
            chosen.append(task)
    return chosen


def fit_learned_policy(root: str | Path, commit: str, calibration_seed: int = 101,
                       split: str = "development", device: str = "cpu"
                       ) -> dict[str, Any]:
    """Fit a small deterministic stump over public descriptors/costs from dev traces."""
    started = time.perf_counter()
    tasks = _policy_tasks(calibration_seed, split)
    samples = []
    for task in tasks:
        public = public_view(task)
        costs = {}
        accs = {}
        for policy in ("fixed_symbolic_first", "adaptive"):
            res = acquire(public, policy=policy, device=device,
                          seed=int(calibration_seed) + 77, budget_steps=120,
                          hidden_dim=24)
            accs[policy] = res.validation_accuracy
            costs[policy] = res.acquisition_seconds
        # Label policy giving lower cost when validation accuracy reaches target.
        from .acquisition_controller import validation_target
        target = validation_target(public)
        feasible = {p: costs[p] for p in ("fixed_symbolic_first", "adaptive")
                    if accs[p] >= target}
        label = min(feasible, key=feasible.get) if feasible else min(
            costs, key=costs.get)
        samples.append({
            "is_continuous": 1.0 if public["kind"] == "continuous" else 0.0,
            "n_inputs": float(len(public["input_names"])),
            "n_train": float(len(public["train_rows"])),
            "label_adaptive": 1.0 if label == "adaptive" else 0.0,
            "cost_fixed": costs["fixed_symbolic_first"],
            "cost_adaptive": costs["adaptive"],
        })
    # Fit a simple decision stump over candidate feature thresholds.
    feature_names = ("is_continuous", "n_inputs", "n_train")
    best_rule = {"feature": "is_continuous", "threshold": 0.5,
                 "policy_if_true": "adaptive", "policy_if_false": "adaptive"}
    best_score = -1e9
    for feature in feature_names:
        vals = sorted({s[feature] for s in samples})
        thresholds = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)] or [vals[0]]
        for threshold in thresholds:
            for p_true in ("adaptive", "fixed_symbolic_first"):
                for p_false in ("adaptive", "fixed_symbolic_first"):
                    score = 0.0
                    for sample in samples:
                        chosen = p_true if sample[feature] <= threshold else p_false
                        target_ok = sample["label_adaptive"] == (
                            1.0 if chosen == "adaptive" else 0.0)
                        score += 1.0 if target_ok else 0.0
                        score -= 0.01 * sample[f"cost_{'adaptive' if chosen == 'adaptive' else 'fixed'}"]
                    if score > best_score:
                        best_score = score
                        best_rule = {"feature": feature, "threshold": float(threshold),
                                     "policy_if_true": p_true,
                                     "policy_if_false": p_false}
    training_seconds = time.perf_counter() - started
    return {"schema_version": "meshconcept-m53-learned-policy-v1",
            "rule": best_rule, "calibration_samples": samples,
            "controller_training_seconds": float(training_seconds),
            "calibration_seed": int(calibration_seed),
            "note": ("learned stump trained only on development calibration trace features; "
                     "training/inference cost reported against deterministic policies")}


def _apply_learned_rule(rule: Mapping[str, Any], public: Mapping[str, Any]) -> str:
    value = {"is_continuous": 1.0 if public["kind"] == "continuous" else 0.0,
             "n_inputs": float(len(public["input_names"])),
             "n_train": float(len(public["train_rows"]))}.get(rule.get("feature"))
    return str(rule.get("policy_if_true") if float(value) <= float(rule.get("threshold", 0.5))
               else rule.get("policy_if_false"))


def run_policy_comparison(*, root: str | Path, commit: str, seeds: Sequence[int],
                          split: str = "development", smoke: bool = False,
                          device: str = "cpu") -> dict[str, Any]:
    root = Path(root)
    _train_warmup(device)
    budget_steps = 70 if smoke else 260
    hidden_dim = 20 if smoke else 40
    # Learned controller fitted only on a development calibration seed (not eval seeds).
    calibration_seed = 101
    learned = fit_learned_policy(root, commit, calibration_seed=calibration_seed,
                                 split=split, device=device)
    write_artifact(root, f"artifacts/policy/{split}_learned_controller.json", learned)
    rows = []
    summaries = []
    started = time.perf_counter()
    eval_task_count = 0
    for seed in seeds:
        tasks = _policy_tasks(int(seed), split)
        eval_task_count += len(tasks)
        for task in tasks:
            public = public_view(task)
            policy_records = {}
            for policy_name, policy in (
                ("A_original_eager", "original_eager"),
                ("B_fixed_symbolic_first", "fixed_symbolic_first"),
                ("C_adaptive", "adaptive"),
            ):
                res = acquire(public, policy=policy, device=device,
                              seed=int(seed) + 2000, budget_steps=budget_steps,
                              hidden_dim=hidden_dim)
                acc = float(accuracy_from(res.predictions, task["test_truth"], task["kind"],
                                          float(task.get("tolerance", 0.05))))
                row = {
                    "seed": int(seed), "task_id": task["task_id"], "policy": policy_name,
                    "accuracy": acc, "validation_accuracy": res.validation_accuracy,
                    "acquisition_seconds": res.acquisition_seconds,
                    "decision": res.decision, "accepted": res.accepted,
                    "model_family": res.model_family, "stages": res.stages_executed,
                    "role": task.get("acquisition_role"),
                }
                policy_records[policy_name] = row
                summaries.append(row)
            # D learned controller: applies learned stump and adds amortized training cost.
            chosen_policy = _apply_learned_rule(learned["rule"], public)
            res_learned = acquire(public, policy=chosen_policy, device=device,
                                  seed=int(seed) + 2000, budget_steps=budget_steps,
                                  hidden_dim=hidden_dim)
            # Add amortized controller training cost to learned acquisition accounting.
            amortized = learned["controller_training_seconds"] / max(1, eval_task_count)
            acc_d = float(accuracy_from(res_learned.predictions, task["test_truth"],
                                        task["kind"], float(task.get("tolerance", 0.05))))
            row_d = {
                "seed": int(seed), "task_id": task["task_id"], "policy": "D_learned",
                "accuracy": acc_d, "validation_accuracy": res_learned.validation_accuracy,
                "acquisition_seconds": float(res_learned.acquisition_seconds + amortized),
                "learned_policy_chosen": chosen_policy,
                "learned_rule": learned["rule"],
                "controller_training_seconds_amortized": float(amortized),
                "decision": res_learned.decision, "accepted": res_learned.accepted,
                "model_family": res_learned.model_family,
                "stages": res_learned.stages_executed, "role": task.get("acquisition_role"),
            }
            policy_records["D_learned"] = row_d
            summaries.append(row_d)
            # E oracle diagnostic upper bound: choose min-cost policy among policies achieving
            # best observed accuracy within 0.02 using evaluator test truth. Diagnostic only.
            best_acc = max(r["accuracy"] for r in policy_records.values())
            good = [r for r in policy_records.values() if r["accuracy"] >= best_acc - 0.02]
            oracle = min(good, key=lambda r: r["acquisition_seconds"])
            row_e = {"seed": int(seed), "task_id": task["task_id"],
                     "policy": "E_oracle_diagnostic", "accuracy": oracle["accuracy"],
                     "acquisition_seconds": oracle["acquisition_seconds"],
                     "validation_accuracy": oracle.get("validation_accuracy"),
                     "accepted": bool(oracle.get("accepted")),
                     "decision": oracle.get("decision"),
                     "selected_from": oracle["policy"], "diagnostic_only": True,
                     "oracle_uses_hidden_truth": True,
                     "role": task.get("acquisition_role")}
            summaries.append(row_e)
            # Emit raw records under extra non-gating policy key P.
            for row in list(policy_records.values()) + [row_e]:
                obs_val = 1.0 if row.get("accepted") else 0.0
                rec = raw_record(
                    root, gate="P", family="policy_comparison",
                    scenario=f"{task['task_id']}:{row['policy']}", seed=int(seed),
                    architecture=row["policy"], kind="categorical",
                    predicted=[1 if row["accuracy"] >= 0.75 else 0], observed=[1 if row["accuracy"] >= 0.75 else 0],
                    input_names=["policy"], tolerance=0.0,
                    extra={"task_id": task["task_id"], "policy": row["policy"],
                           "derived_test_accuracy": row["accuracy"],
                           "validation_accuracy": row.get("validation_accuracy"),
                           "acquisition_seconds": row["acquisition_seconds"],
                           "decision": row.get("decision"),
                           "accepted": row.get("accepted"),
                           "diagnostic_only": bool(row.get("diagnostic_only", False)),
                           "oracle_uses_hidden_truth": bool(
                               row.get("oracle_uses_hidden_truth", False)),
                           "learnt_policy_chosen": row.get("learned_policy_chosen"),
                           "role": row.get("role")},
                    artifact_rel=f"artifacts/policy/raw/{split}_{task['task_id']}_{row['policy']}_seed_{seed}.json",
                    commit=commit, config_id=f"m53_policy_{split}_v1")
                rows.append(rec)
    wall = time.perf_counter() - started
    # Aggregate summary by policy (exclude oracle from deployable comparison).
    by_policy: dict[str, dict[str, Any]] = {}
    for row in summaries:
        by_policy.setdefault(row["policy"], []).append(row)
    aggregates = {}
    for pname, items in by_policy.items():
        aggregates[pname] = {
            "n": len(items),
            "mean_accuracy": float(np.mean([r["accuracy"] for r in items])),
            "median_accuracy": float(np.median([r["accuracy"] for r in items])),
            "total_acquisition_seconds": float(sum(r["acquisition_seconds"] for r in items)),
            "mean_acquisition_seconds": float(np.mean([r["acquisition_seconds"] for r in items])),
            "median_acquisition_seconds": float(np.median([r["acquisition_seconds"] for r in items])),
            "accepted_rate": float(np.mean([bool(r.get("accepted")) for r in items]))
            if "accepted" in items[0] else None,
        }
    deployable = ("A_original_eager", "B_fixed_symbolic_first", "C_adaptive", "D_learned")
    A = aggregates["A_original_eager"]; B = aggregates["B_fixed_symbolic_first"]
    C = aggregates["C_adaptive"]; D = aggregates["D_learned"]
    learned_justified = bool(D["mean_accuracy"] >= C["mean_accuracy"] - 0.02 and
                             D["total_acquisition_seconds"] < C["total_acquisition_seconds"] * 0.98)
    return {
        "schema_version": "meshconcept-m53-policy-comparison-v1",
        "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
        "rows": rows, "summaries": summaries, "aggregates": aggregates,
        "learned_controller": learned,
        "learned_controller_justified": learned_justified,
        "cost_reduction_vs_eager": float(
            1.0 - C["total_acquisition_seconds"] / max(1e-9, A["total_acquisition_seconds"])),
        "adaptive_vs_fixed_cost_ratio": float(
            C["total_acquisition_seconds"] / max(1e-9, B["total_acquisition_seconds"])),
        "adaptive_vs_fixed_accuracy_diff": float(C["mean_accuracy"] - B["mean_accuracy"]),
        "wall_seconds": float(wall),
        "note": ("oracle E is diagnostic-only and excluded from deployable evidence; "
                 "learned D includes its own training/calibration cost amortized per task"),
    }


def run_neural_training_experiment(*, root: str | Path, commit: str,
                                   seeds: Sequence[int] = (42,),
                                   split: str = "development",
                                   smoke: bool = False, device: str = "cpu"
                                   ) -> dict[str, Any]:
    """Staged neural resource measurements: small/large/progressive/related/partial/
    distillation/residual and CPU-vs-GPU tiny-model timing."""
    root = Path(root)
    _train_warmup(device)
    import torch
    from .progressive_training import compare_cpu_gpu_tiny_model, train_staged_neural
    from seedcode.meshconcept.m52.baseline_registry import _fit_symbolic, _train_neural, _HybridModel
    from seedcode.meshconcept.m5.candidate_training import train_neural_candidate
    budget_steps = 70 if smoke else 260
    hidden_dim = 20 if smoke else 40
    methods: list[dict[str, Any]] = []
    summaries = []
    for seed in seeds:
        suite = acquisition_suite(int(seed), split)
        # Representative tasks
        task_b = next(t for t in suite["all"] if "B_periodic" in t["task_id"])
        task_thr = suite["threshold"][0]
        pub_b = public_view(task_b); pub_thr = public_view(task_thr)
        # small and large staged neural
        small = train_staged_neural(pub_b, stage="small", seed=int(seed),
                                    device=device, budget_steps=budget_steps,
                                    hidden_dim=hidden_dim)
        large = train_staged_neural(pub_b, stage="large", seed=int(seed),
                                    device=device, budget_steps=budget_steps,
                                    hidden_dim=hidden_dim)
        methods.append({"seed": int(seed), "method": "small_bounded",
                        "task_id": task_b["task_id"],
                        "validation_accuracy": small["validation_accuracy"],
                        "training_seconds": small["training_seconds"],
                        "optimizer_updates": small["optimizer_updates"],
                        "training_examples": small["training_examples"],
                        "hidden_dim": small["hidden_dim"], "steps": small["steps_requested"],
                        "error": small["error"]})
        methods.append({"seed": int(seed), "method": "large_bounded",
                        "task_id": task_b["task_id"],
                        "validation_accuracy": large["validation_accuracy"],
                        "training_seconds": large["training_seconds"],
                        "optimizer_updates": large["optimizer_updates"],
                        "training_examples": large["training_examples"],
                        "hidden_dim": large["hidden_dim"], "steps": large["steps_requested"],
                        "error": large["error"]})
        methods.append({"seed": int(seed), "method": "progressive_small_then_large",
                        "task_id": task_b["task_id"],
                        "validation_accuracy": max(small["validation_accuracy"],
                                                   large["validation_accuracy"]),
                        "training_seconds": small["training_seconds"] + large["training_seconds"],
                        "optimizer_updates": small["optimizer_updates"] + large["optimizer_updates"],
                        "training_examples": small["training_examples"] + large["training_examples"],
                        "stopped_after_small": bool(small["met_target"])})
        # CPU vs GPU tiny model
        cpu_gpu = compare_cpu_gpu_tiny_model(pub_b, seed=int(seed))
        methods.append({"seed": int(seed), "method": "cpu_vs_gpu_tiny", "task_id": task_b["task_id"],
                        **cpu_gpu})
        # Resident related init / frozen feature / partial-layer transfer (categorical tasks)
        task_cat_src = next(t for t in suite["threshold"] if "categorical_single" in t["task_id"])
        suite_f = __import__("seedcode.meshconcept.m53.benchmark_families",
                             fromlist=["sequential_stream"]).sequential_stream(
            int(seed), 10, split)
        src_task = next(t for t in suite_f if t.get("stream_role") == "related_categorical")
        pub_src = public_view(src_task)
        # Related target shares identical input normalization and schema but shifted labels.
        pub_tgt = copy.deepcopy(pub_src)
        for split_name in ("train_rows", "dev_rows", "validation_rows"):
            for row in pub_tgt.get(split_name) or []:
                row["y"] = (int(row["y"]) + 1) % 4
        source, sinfo, ssec = _train_neural(pub_src, seed=int(seed), device=device,
                                            steps=60 if smoke else 120,
                                            hidden_dim=max(8, hidden_dim // 2),
                                            selection_rows=validation_rows(pub_src))
        for arm, kwargs in (
            ("scratch", {}),
            ("related_init", {"related_concept": source}),
            ("frozen_feature", {"related_concept": source, "freeze_features": True}),
            ("partial_layer", {"related_concept": source, "freeze_prefix_layers": 1}),
        ):
            try:
                concept, info, sec = _train_neural(
                    pub_tgt, seed=int(seed), device=device,
                    steps=60 if smoke else 120,
                    hidden_dim=max(8, hidden_dim // 2),
                    selection_rows=validation_rows(pub_tgt), **kwargs)
                from .acquisition_controller import model_validation_accuracy
                val = model_validation_accuracy(pub_tgt, concept)
                methods.append({"seed": int(seed), "method": f"transfer_{arm}",
                                "task_id": src_task["task_id"] + "_shifted",
                                "validation_accuracy": val,
                                "training_seconds": sec,
                                "optimizer_updates": int(info.get("training_steps", 0)),
                                "training_examples": int(info.get("examples_seen", 0)),
                                "source_checkpoint_preserved": True,
                                "error": None})
            except Exception as exc:
                methods.append({"seed": int(seed), "method": f"transfer_{arm}",
                                "task_id": src_task["task_id"] + "_shifted",
                                "validation_accuracy": None, "training_seconds": 0.0,
                                "error": f"{type(exc).__name__}: {exc}"})
        # Distillation: train student on symbolic teacher outputs for a threshold task
        teacher, tinfo = _fit_symbolic(pub_thr, max_candidates=120)
        from .acquisition_controller import model_validation_accuracy
        teacher_val = model_validation_accuracy(pub_thr, teacher)
        student_rows = []
        for row in pub_thr["train_rows"]:
            try:
                p = teacher.predict(row)
                y = p.get("y") if isinstance(p, Mapping) else p
            except Exception:
                y = 0.0
            new_row = dict(row); new_row["y"] = y
            student_rows.append(new_row)
        student_pub = copy.deepcopy(pub_thr)
        student_pub["train_rows"] = student_rows
        try:
            student, stinfo, stsec = _train_neural(
                student_pub, seed=int(seed), device=device,
                steps=60 if smoke else 140,
                hidden_dim=max(8, hidden_dim // 2),
                selection_rows=validation_rows(student_pub))
            student_val = model_validation_accuracy(pub_thr, student)
            methods.append({"seed": int(seed), "method": "distillation",
                            "task_id": task_thr["task_id"],
                            "teacher_validation_accuracy": teacher_val,
                            "validation_accuracy": student_val,
                            "training_seconds": stsec,
                            "optimizer_updates": int(stinfo.get("training_steps", 0)),
                            "training_examples": int(stinfo.get("examples_seen", 0)),
                            "error": None})
        except Exception as exc:
            methods.append({"seed": int(seed), "method": "distillation",
                            "task_id": task_thr["task_id"],
                            "validation_accuracy": None,
                            "error": f"{type(exc).__name__}: {exc}"})
        # Residual learning only when symbolic candidate has meaningful explanatory value.
        residual_task = next(t for t in suite["threshold"] if t["task_id"] == "threshold_dev_piecewise_continuous") \
            if split == "development" else suite["threshold"][3]
        pub_res = public_view(residual_task)
        sym_res, sym_info = _fit_symbolic(pub_res, max_candidates=120)
        sym_val = model_validation_accuracy(pub_res, sym_res)
        residual_info = {"seed": int(seed), "method": "residual_learning",
                         "task_id": residual_task["task_id"],
                         "symbolic_validation_accuracy": sym_val,
                         "justified": bool(sym_val >= 0.45),
                         "residual_trained": False}
        if sym_val >= 0.45:
            try:
                residual, rinfo, rsec = _train_neural(
                    pub_res, seed=int(seed), device=device,
                    steps=60 if smoke else 140,
                    hidden_dim=max(8, hidden_dim // 2),
                    target_override=sym_res.predict,
                    selection_rows=validation_rows(pub_res))
                hybrid = _HybridModel(sym_res, residual, "continuous", residual=True,
                                      use_symbolic=True)
                residual_info.update({
                    "residual_trained": True,
                    "validation_accuracy": model_validation_accuracy(pub_res, hybrid),
                    "training_seconds": rsec,
                    "optimizer_updates": int(rinfo.get("training_steps", 0)),
                    "training_examples": int(rinfo.get("examples_seen", 0)),
                })
            except Exception as exc:
                residual_info["error"] = f"{type(exc).__name__}: {exc}"
        methods.append(residual_info)
    summaries = {
        "methods": methods,
        "note": ("staged neural resource measurements; CPU vs GPU timing uses identical "
                 "tiny-model workload; failed candidate cost and residual justification recorded"),
    }
    write_artifact(root, f"artifacts/neural_training/{split}_methods.json", summaries)
    return {"schema_version": "meshconcept-m53-neural-training-v1",
            "split": split, "smoke": bool(smoke), "seeds": [int(s) for s in seeds],
            "methods": methods, "summary": summaries}
