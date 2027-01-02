"""Resumable M5.3 adaptive acquisition research driver (stages A-I)."""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .acquisition_controller import acquire
from .acquisition_experiments import (
    run_acquisition_benchmark, run_gap_diagnosis_experiment, run_policy_comparison,
    run_neural_training_experiment,
)
from .ablation_experiments import run_ablation_experiments
from .baseline_experiments import run_baseline_experiments
from .baseline_registry import _train_warmup
from .benchmark_families import acquisition_suite, public_view
from .composition_experiments import run_composition_experiments
from .continual_experiments import run_continual_experiments
from .external_regression import run_external_regression
from .independent_evaluator import evaluate as evaluate_m53
from seedcode.meshconcept.m52.historical_reproduction import run_historical_reproduction
from .isolation_m53 import isolation_evidence
from .mutation_testing import run_mutation_testing
from .promotion_experiment import run_promotion_experiment
from .protocol import (
    PROTOCOL_PATH, ROOT, build_freeze_manifest, sha256_file, verify_freeze_manifest,
)
from .report import write_report
from .resource_accounting import BudgetTracker
from seedcode.meshconcept.m52.evidence_integrity import (
    AppendOnlyLedger, verify_integrity_manifest, write_integrity_manifest,
)
from seedcode.meshconcept.m52.experiment_utils import raw_record, write_artifact
from seedcode.meshconcept.m52.research import reproduce_evaluator_defects

STAGES = tuple("ABCDEFGHI")
GATE_NAMES = tuple("ABCDEFGHIJK")


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def _git_head(root: Path = ROOT) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True).strip()
    except Exception:
        return "UNKNOWN"


def decide_m53(gate_status: Mapping[str, bool],
               gate_checks: Mapping[str, Any]) -> tuple[str, list[str], str]:
    reasons = []
    if not gate_status.get("gate_a") or not gate_status.get("gate_b"):
        if not gate_status.get("gate_a"):
            reasons.append("Gate A evaluator integrity/mutation coverage not satisfied")
        if not gate_status.get("gate_b"):
            reasons.append("Gate B actual restricted-context learner isolation not established")
        return "BLOCKED", reasons, "infrastructure_unavailable"
    if str((gate_checks.get("K") or {}).get("status", "")) == "BLOCKED":
        reasons.append("Gate K historical/regression evidence BLOCKED")
        return "BLOCKED", reasons, "historical_evidence_blocked"
    if all(bool(v) for v in gate_status.values()) and len(gate_status) >= 11:
        return "PROCEED", ["All independent gates A-K satisfied"], "all_gates_passed"
    for gate, ok in sorted(gate_status.items()):
        if not ok:
            reasons.append(f"{gate.upper()} not satisfied")
    if not gate_status.get("gate_c") and not gate_status.get("gate_g"):
        return "STOP", reasons + [
            "both autonomous acquisition reliability and reuse benefit failed"], \
            "central_adaptive_hypotheses_unsupported"
    if not gate_status.get("gate_e"):
        e = gate_checks.get("E") or {}
        am = (e.get("architecture_metrics") or {}).get("adaptive_m53_mesh")
        if am is not None:
            for arch in e.get("accuracy_qualified_baselines") or []:
                m = (e.get("architecture_metrics") or {}).get(arch)
                if m is not None and m.get("total_acquisition_seconds") is not None and \
                        am.get("total_acquisition_seconds") is not None and \
                        float(m["total_acquisition_seconds"]) <= \
                        float(am["total_acquisition_seconds"]) + 1e-9:
                    return "PIVOT", reasons + [
                        f"accuracy-qualified conventional baseline {arch} matches or beats "
                        f"adaptive MeshConcept total acquisition cost"], \
                        f"conventional_baseline_{arch}_equivalent_or_better"
    return "REVISE", reasons, "specific_tractable_deficiencies"


def run_m52_weakness_reproduction(*, root: Path, commit: str, device: str = "cpu"
                                  ) -> dict[str, Any]:
    """Rerun original M5.2 eager policy on known M5.2 threshold/identifiability failures."""
    from seedcode.meshconcept.m52.benchmark_families import family_a, family_d, apply_observation_noise
    threshold_seeds = [44, 46, 881296191, 941569442, 1035605988]
    results = []
    for seed in threshold_seeds:
        task = family_a(int(seed))[3]
        pub = public_view(task)
        res = acquire(pub, registry=None, policy="original_eager", device=device,
                      seed=int(seed), budget_steps=260, hidden_dim=40)
        from seedcode.meshconcept.m52.experiment_utils import accuracy_from
        acc = accuracy_from(res.predictions, task["test_truth"], task["kind"],
                            float(task.get("tolerance", 0.05)))
        results.append({"seed": int(seed), "task": "M5.2_A_threshold",
                        "decision": res.decision, "accepted": bool(res.accepted),
                        "test_accuracy": float(acc),
                        "validation_accuracy": float(res.validation_accuracy)})
    # Identifiability weakness: old D_unidentifiable seed 45 (dev)
    fd = family_d(45)
    unid = apply_observation_noise(fd[4], 45) if False else fd[4]
    pub_unid = public_view(unid)
    res_u = acquire(pub_unid, registry=None, policy="original_eager", device=device,
                    seed=45, budget_steps=260, hidden_dim=40)
    from seedcode.meshconcept.m52.experiment_utils import accuracy_from
    acc_u = accuracy_from(res_u.predictions, unid["test_truth"], unid["kind"], 0.0)
    results.append({"seed": 45, "task": "M5.2_D_unidentifiable",
                    "decision": res_u.decision, "accepted": bool(res_u.accepted),
                    "test_accuracy": float(acc_u),
                    "validation_accuracy": float(res_u.validation_accuracy),
                    "identifiability_status": res_u.identifiability.get("status")})
    threshold_failures = sum(1 for r in results if r["task"] == "M5.2_A_threshold" and
                             (not r["accepted"] or r["test_accuracy"] < 0.85))
    false_control = any(r["task"] == "M5.2_D_unidentifiable" and r["accepted"]
                        for r in results)
    archived_summary = ROOT / "docs/evidence/meshconcept-m52/formal_summary.json"
    archived_gates = ROOT / "docs/evidence/meshconcept-m52/independent_gate_results.json"
    archived = None
    if archived_summary.exists():
        try:
            data = json.loads(archived_summary.read_text(encoding="utf-8-sig"))
            gate_data = json.loads(archived_gates.read_text(encoding="utf-8-sig")) \
                if archived_gates.exists() else {}
            archived = {
                "path": str(archived_summary.relative_to(ROOT)).replace("\\", "/"),
                "gate_status": data.get("gate_status"),
                "decision": data.get("decision"),
                "gate_c": (gate_data.get("gate_checks") or {}).get("C"),
                "gate_e_failure": "efficiency target failed in preserved evidence",
            }
        except Exception:
            archived = {"path": str(archived_summary), "readable": False}
    return {
        "schema_version": "meshconcept-m53-m52-weakness-reproduction-v1",
        "rerun_original_eager": results,
        "threshold_failure_count": int(threshold_failures),
        "threshold_attempts": len(threshold_seeds),
        "unidentifiable_false_acquisition": bool(false_control),
        "archived_m52_evidence": archived,
        "note": ("original M5.2 eager policy rerun on preserved failing threshold seeds and "
                 "unidentifiable dev control; archived M5.2 report is referenced, not trusted blindly"),
    }


def benchmark_leakage_audit() -> dict[str, Any]:
    allowed = {"task_id", "kind", "input_names", "output_name", "input_schema",
               "output_schema", "train_rows", "dev_rows", "validation_rows",
               "test_inputs", "tolerance", "context"}
    issues = []
    checked = 0
    for split in ("development", "confirmation"):
        suite = acquisition_suite(54, split)
        for task in suite["all"]:
            pub = public_view(task)
            checked += 1
            extra_keys = set(pub) - allowed
            if extra_keys:
                issues.append(f"public_view exposes extra keys {sorted(extra_keys)}")
            if pub["task_id"] == task["task_id"]:
                issues.append("public task_id is not opaque")
            for forbidden in ("test_truth", "hidden_description", "expected_behavior",
                              "family", "acquisition_role", "is_threshold"):
                if forbidden in pub:
                    issues.append(f"public_view exposes {forbidden}")
            for row in pub.get("train_rows") or []:
                if "y" not in row:
                    issues.append("train row missing y")
                for key in row:
                    if key != "y" and key not in task["input_names"]:
                        issues.append(f"train row exposes {key}")
            for row in pub.get("dev_rows") or []:
                for key in row:
                    if key != "y" and key not in task["input_names"]:
                        issues.append(f"dev row exposes {key}")
            for row in pub.get("test_inputs") or []:
                for key in row:
                    if key not in task["input_names"]:
                        issues.append(f"test input exposes {key}")
            if "y" in (pub.get("test_inputs") or [{}])[0]:
                issues.append("test input includes target")
    return {"schema_version": "meshconcept-m53-benchmark-leakage-v1",
            "checked_tasks": checked, "issues": issues[:50],
            "passed": not issues, "allowed_public_keys": sorted(allowed),
            "note": ("opaque task identifiers, hidden truth/family/expected behavior stripped; "
                     "test inputs contain no target values")}


def record_stage_a(root: Path, commit: str, protocol: Mapping[str, Any],
                   mutation: Mapping[str, Any], defects: Mapping[str, Any],
                   weaknesses: Mapping[str, Any], leakage: Mapping[str, Any],
                   *, config_id: str) -> dict[str, Any]:
    art1 = write_artifact(root, f"artifacts/raw/A/{config_id}_mutation.json", mutation)
    art2 = write_artifact(root, f"artifacts/raw/A/{config_id}_defects.json", defects)
    art3 = write_artifact(root, f"artifacts/raw/A/{config_id}_weaknesses.json", weaknesses)
    art4 = write_artifact(root, f"artifacts/raw/A/{config_id}_leakage.json", leakage)
    coverage = [{"requirement_id": c["requirement_id"],
                 "negative_rejected": c["all_negative_rejected"],
                 "negative_test_count": c.get("negative_test_count")}
                for c in mutation["coverage"]]
    return raw_record(
        root, gate="A", family="meta", scenario="evaluator_integrity", seed=1,
        architecture="adaptive_m53_mesh", kind="categorical",
        predicted=[0], observed=[0], input_names=["x0"], tolerance=0.0,
        extra={"mutation_coverage": coverage,
               "mutation_total": mutation["total_mutations"],
               "mutation_rejected": mutation["rejected"],
               "requirements_all_rejected": mutation["requirements_all_rejected"],
               "requirements_total": mutation["requirements_total"],
               "evaluator_defects": defects,
               "weakness_reproduction": {
                   "threshold_failure_count": weaknesses["threshold_failure_count"],
                   "threshold_attempts": weaknesses["threshold_attempts"],
                   "unidentifiable_false_acquisition":
                       weaknesses["unidentifiable_false_acquisition"]},
               "benchmark_leakage_audit_passed": leakage["passed"]},
        artifact_rel=f"artifacts/raw/A/{config_id}_record.json",
        commit=commit, config_id=config_id,
        artifact_paths=[art1, art2, art3, art4])


def record_stage_b(root: Path, commit: str, isolation: Mapping[str, Any],
                   *, config_id: str) -> dict[str, Any]:
    payload = isolation.get("permission_probe_payload") or {}
    probe_path = write_artifact(
        root, f"artifacts/isolation/{config_id}_workload_probe.json", payload)
    rel = str(probe_path.relative_to(root)).replace("\\", "/")
    return raw_record(
        root, gate="B", family="meta", scenario="actual_learner_isolation", seed=1,
        architecture="adaptive_m53_mesh", kind="categorical",
        predicted=[0], observed=[0], input_names=["x0"], tolerance=0.0,
        extra={"permission_probe": {"artifact": rel,
                                    "sha256": sha256_file(probe_path)},
               "permitted_field_canary": payload.get("permitted_field_canary") or {},
               "actual_workload": payload.get("actual_workload")},
        artifact_rel=f"artifacts/raw/B/{config_id}_record.json",
        commit=commit, config_id=config_id, artifact_paths=[probe_path])


def _statistical_summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    checks = evaluation.get("gate_checks") or {}
    return {
        "gate_status": evaluation.get("gate_status"),
        "gate_d": {k: v for k, v in (checks.get("D") or {}).items()
                   if k != "record_issues"},
        "gate_e_pareto": {
            "architecture_metrics": (checks.get("E") or {}).get("architecture_metrics"),
            "pareto_frontier": (checks.get("E") or {}).get("pareto_frontier"),
            "accuracy_qualified_baselines":
                (checks.get("E") or {}).get("accuracy_qualified_baselines"),
        },
        "gate_h_false_promotion_interval":
            (checks.get("H") or {}).get("false_promotion_interval"),
        "methods": {"binary": "Wilson 95% + exact binomial 95%",
                    "paired": "paired percentile bootstrap 2000 resamples seed 5100",
                    "grouping": "family:scenario:seed paired"},
    }


def run(output: str | Path, *, stage: str = "all", device: str = "cpu",
        smoke: bool = False, max_hours: float = 8.0,
        seeds: Sequence[int] | None = None,
        freeze_manifest: str | Path | None = None,
        confirmation_manifest: str | Path | None = None,
        max_experiments: int = 240) -> dict[str, Any]:
    started = time.perf_counter()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8-sig"))
    if max_hours < float(protocol.get("budgets", {}).get("research_wall_hours_max", 24)):
        protocol.setdefault("budgets", {})["research_wall_hours_max"] = float(max_hours)
    selected = list(STAGES) if stage == "all" else [stage.upper().replace("STAGE_", "")]
    if selected[0] not in STAGES:
        raise ValueError(f"unknown M5.3 stage: {stage}")
    if seeds is None:
        seeds = [53] if smoke else list(protocol.get("seeds", [53, 54, 55, 56, 57]))
    seeds = [int(s) for s in seeds]
    commit = _git_head(ROOT)
    source_paths = sorted((ROOT / "seedcode/meshconcept").rglob("*.py"))
    fingerprint = {
        "protocol": _hash_file(PROTOCOL_PATH),
        "sources": {str(p.relative_to(ROOT)): _hash_file(p) for p in source_paths},
        "seeds": seeds, "smoke": bool(smoke), "selected": selected,
        "freeze_manifest": _hash_file(Path(freeze_manifest)) if freeze_manifest else None,
        "confirmation_manifest": _hash_file(Path(confirmation_manifest))
        if confirmation_manifest else None,
    }
    prior = output / "audit_summary.json"
    if prior.exists():
        try:
            cached = json.loads(prior.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint and not smoke:
                return {**cached, "cache_hit": True}
        except Exception:
            pass
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_requested": device, "max_hours": float(max_hours),
        "commit": commit, "starting_commit": "9e0e1a2",
        "branch": "research/meshconcept-m53-adaptive",
    }
    _write(output / "environment.json", environment)
    tracker = BudgetTracker(protocol, device, output / "budget_state.json")
    raw: dict[str, list[dict[str, Any]]] = {k: [] for k in GATE_NAMES}
    raw["P"] = []
    raw["X"] = []
    outcomes: dict[str, Any] = {}
    root = output
    split = "development"
    mutation = None
    baseline_result = None
    resource_summary = None
    # Stage A
    if "A" in selected:
        tracker.start_stage("A")
        defects = reproduce_evaluator_defects(protocol)
        _write(output / "evaluator_defects.json", defects)
        mutation = run_mutation_testing(protocol)
        _write(output / "mutation_coverage.json", mutation)
        weaknesses = run_m52_weakness_reproduction(root=root, commit=commit, device=device)
        _write(output / "m52_weakness_reproduction.json", weaknesses)
        leakage = benchmark_leakage_audit()
        _write(output / "benchmark_leakage_audit.json", leakage)
        raw["A"].append(record_stage_a(
            root, commit, protocol, mutation, defects, weaknesses, leakage,
            config_id="m53_integrity_v1"))
        outcomes["A"] = {
            "status": "COMPLETE" if mutation["base_fixture_all_gates_passed"] else "FAILED",
            "mutation_rejected": mutation["rejected"],
            "mutation_total": mutation["total_mutations"],
            "requirements_all_rejected": mutation["requirements_all_rejected"],
            "requirements_total": mutation["requirements_total"],
            "threshold_weakness_reproduced": weaknesses["threshold_failure_count"],
            "benchmark_leakage_passed": leakage["passed"],
        }
        tracker.end_stage("A")
    else:
        outcomes["A"] = {"status": "NOT_EXECUTED"}
    # Stage B
    if "B" in selected:
        tracker.start_stage("B")
        isolation = isolation_evidence(split=split)
        _write(output / "isolation.json", isolation)
        raw["B"].append(record_stage_b(root, commit, isolation,
                                      config_id="m53_isolation_v1"))
        outcomes["B"] = {
            "status": "PASSED" if isolation["permission_probe_passed"] else "BLOCKED",
            "actual_workload_accuracy": isolation.get("actual_workload_accuracy"),
            "protected_files_hashed": isolation.get("protected_files_hashed"),
        }
        tracker.end_stage("B")
    else:
        outcomes["B"] = {"status": "NOT_EXECUTED"}
    # Stage C: acquisition, gap diagnosis, promotion/identifiability
    if "C" in selected:
        tracker.start_stage("C")
        acq = run_acquisition_benchmark(root=root, commit=commit, seeds=seeds,
                                        split=split, smoke=smoke, device=device)
        _write(output / "acquisition_experiments.json", acq)
        raw["C"].extend(acq["rows"])
        gaps = run_gap_diagnosis_experiment(root=root, commit=commit, seeds=seeds,
                                            split=split)
        _write(output / "gap_diagnosis.json", gaps)
        raw["X"].extend(gaps["rows"])
        promo = run_promotion_experiment(root=root, commit=commit, seeds=seeds,
                                         split=split, smoke=smoke, device=device)
        _write(output / "promotion_experiments.json", promo)
        raw["H"].extend(promo["rows"])
        outcomes["C"] = {
            "status": "COMPLETE", "acquisition_rows": len(acq["rows"]),
            "gap_diagnosis_accuracy": gaps["accuracy"],
            "gap_diagnosis_action_accuracy": gaps["action_accuracy"],
            "promotion_rows": len(promo["rows"]),
            "promoted": promo["promoted_count"],
            "false_promotions": promo["false_promotions"],
        }
        tracker.end_stage("C")
    else:
        outcomes["C"] = {"status": "NOT_EXECUTED"}
    # Stage D: baselines, policy comparison, neural training methods
    if "D" in selected:
        tracker.start_stage("D")
        baseline_result = run_baseline_experiments(
            root=root, commit=commit, seeds=seeds, split=split, smoke=smoke,
            device=device)
        _write(output / "baseline_experiments.json", baseline_result)
        raw["E"].extend(baseline_result["rows"])
        resource_summary = baseline_result.get("resource_summary")
        policy = run_policy_comparison(root=root, commit=commit, seeds=seeds,
                                       split=split, smoke=smoke, device=device)
        _write(output / "policy_comparison.json", policy)
        raw["P"].extend(policy["rows"])
        neural = run_neural_training_experiment(root=root, commit=commit, seeds=seeds,
                                                split=split, smoke=smoke, device=device)
        _write(output / "neural_training_methods.json", neural)
        outcomes["D"] = {
            "status": "COMPLETE",
            "baseline_rows": len(baseline_result["rows"]),
            "baseline_wall_seconds": baseline_result["wall_seconds"],
            "policy_rows": len(policy["rows"]),
            "adaptive_cost_reduction_vs_eager":
                policy["cost_reduction_vs_eager"],
            "adaptive_vs_fixed_cost_ratio": policy["adaptive_vs_fixed_cost_ratio"],
            "learned_controller_justified": policy["learned_controller_justified"],
            "neural_methods": len(neural["methods"]),
        }
        tracker.end_stage("D")
    else:
        outcomes["D"] = {"status": "NOT_EXECUTED"}
    # Stage E: continual, ablations, composition
    if "E" in selected:
        tracker.start_stage("E")
        continual = run_continual_experiments(
            root=root, commit=commit, seeds=seeds, split=split, smoke=smoke,
            device=device)
        _write(output / "continual_experiments.json", continual)
        raw["F"].extend(continual["rows"])
        ablation = run_ablation_experiments(
            root=root, commit=commit, seeds=seeds, split=split, smoke=smoke,
            device=device)
        _write(output / "ablation_experiments.json", ablation)
        raw["G"].extend(ablation["rows"])
        composition = run_composition_experiments(
            root=root, commit=commit, seeds=seeds, split=split, smoke=smoke,
            device=device)
        _write(output / "composition_experiments.json", composition)
        raw["I"].extend(composition["rows"])
        outcomes["E"] = {
            "status": "COMPLETE", "continual_rows": len(continual["rows"]),
            "ablation_rows": len(ablation["rows"]),
            "composition_rows": len(composition["rows"]),
            "adaptive_own_composition_accuracy": composition["adaptive_own_accuracy"],
            "sizes": continual["sizes"],
            "ablation_reuse_cost_ratios": ablation["reuse_cost_ratios"],
        }
        tracker.end_stage("E")
    else:
        outcomes["E"] = {"status": "NOT_EXECUTED"}
    # Stage F: external regression + historical reproduction (Gate J/K)
    if "F" in selected:
        tracker.start_stage("F")
        external = run_external_regression(
            root=root, commit=commit, seeds=seeds, split=split, smoke=smoke,
            device=device)
        _write(output / "external_regression.json", external)
        raw["J"].extend(external["rows"])
        historical = run_historical_reproduction(
            root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
        _write(output / "historical_reproduction.json", historical)
        raw["K"].extend(historical["rows"])
        outcomes["F"] = {
            "status": "COMPLETE", "external_rows": len(external["rows"]),
            "external_plan_success_rate": external.get("plan_success_rate_all_eligible"),
            "historical_errors": historical.get("errors"),
            "historical_rows": len(historical["rows"]),
        }
        tracker.end_stage("F")
    else:
        outcomes["F"] = {"status": "NOT_EXECUTED"}
    # Stage G: freeze verification (freeze itself is a committed external step)
    if "G" in selected:
        tracker.start_stage("G")
        freeze_check = None
        if freeze_manifest:
            manifest = json.loads(Path(freeze_manifest).read_text(encoding="utf-8-sig"))
            freeze_check = verify_freeze_manifest(manifest)
            _write(output / "freeze_verification.json", {
                "manifest_path": str(freeze_manifest), **freeze_check})
        outcomes["G"] = {
            "status": "COMPLETE",
            "freeze_manifest": str(freeze_manifest) if freeze_manifest else None,
            "freeze_verified": bool(freeze_check["valid"]) if freeze_check else None,
            "note": ("freeze manifest is committed externally before untouched confirmation; "
                     "confirmation verifies hashes before executing any module"),
        }
        tracker.end_stage("G")
    else:
        outcomes["G"] = {"status": "NOT_EXECUTED"}
    # Stage H: post-freeze confirmation
    confirmation: dict[str, Any] | None = None
    if "H" in selected:
        if freeze_manifest and confirmation_manifest:
            from .confirmation import run_confirmation
            tracker.start_stage("H")
            confirmation = run_confirmation(
                freeze_manifest, confirmation_manifest, output / "confirmation",
                protocol_path=PROTOCOL_PATH, device=device, smoke=smoke,
                max_hours=max_hours)
            outcomes["H"] = {
                "status": "COMPLETE", "decision": confirmation["decision"],
                "decision_reasons": confirmation["decision_reasons"],
                "decision_rule": confirmation.get("decision_rule"),
                "gate_status": confirmation["gate_status"],
                "seeds": confirmation["seeds"],
                "freeze_manifest_sha256": confirmation["freeze_manifest_sha256"],
                "confirmation_manifest_sha256":
                    confirmation["confirmation_manifest_sha256"],
            }
            tracker.end_stage("H")
        else:
            outcomes["H"] = {"status": "NOT_EXECUTED",
                             "reason": "no post-freeze confirmation manifest supplied"}
    else:
        outcomes["H"] = {"status": "NOT_EXECUTED"}
    # Stage I: independent evaluator, decision, report, integrity
    tracker.start_stage("I")
    _write(output / "raw_evidence.json", raw)
    evaluation = evaluate_m53(raw, protocol, root=root)
    _write(output / "independent_gate_results.json", evaluation)
    development_statistical_summary = _statistical_summary(evaluation)
    _write(output / "development_statistical_summary.json",
           development_statistical_summary)
    statistical_summary = development_statistical_summary
    development_decision, development_reasons, development_rule = decide_m53(
        evaluation["gate_status"], evaluation["gate_checks"])
    decision = development_decision
    reasons = development_reasons
    decision_rule = development_rule
    decision_source = "development_evidence"
    final_gate_status = evaluation["gate_status"]
    final_gate_checks = evaluation["gate_checks"]
    final_record_issues = evaluation.get("record_issues") or []
    if outcomes.get("H", {}).get("status") == "COMPLETE" and confirmation is not None:
        decision = str(outcomes["H"].get("decision") or development_decision)
        reasons = list(outcomes["H"].get("decision_reasons") or development_reasons)
        decision_rule = str(outcomes["H"].get("decision_rule") or development_rule)
        decision_source = "post_freeze_confirmation"
        final_gate_status = confirmation["gate_status"]
        final_gate_checks = confirmation["gate_checks"]
        final_record_issues = confirmation.get("record_issues") or []
        statistical_summary = (confirmation.get("statistical_summary") or
                               development_statistical_summary)
    _write(output / "statistical_summary.json", statistical_summary)
    final_evaluation = {
        "gate_checks": final_gate_checks,
        "gate_status": final_gate_status,
        "record_issues": final_record_issues,
        "all_passed": all(bool(v) for v in final_gate_status.values()),
        "decision": decision,
    }
    ledger_check = AppendOnlyLedger(root / "evidence_ledger.jsonl").verify()
    _write(output / "evidence_ledger_verification.json", ledger_check)
    outcomes["I"] = {"status": "COMPLETE", "decision": decision,
                     "rule": decision_rule,
                     "gate_scope": decision_source,
                     "all_gates_passed": bool(final_evaluation["all_passed"]),
                     "ledger_valid": ledger_check["valid"]}
    environment["elapsed_wall_seconds"] = float(time.perf_counter() - started)
    _write(output / "environment.json", environment)
    budget_summary = tracker.end_stage("I")
    _write(output / "budget_summary.json", budget_summary)
    result = {
        "schema_version": "meshconcept-m53-audit-v1",
        "fingerprint": fingerprint, "selected_stages": selected,
        "stage_outcomes": outcomes,
        "gate_status": final_gate_status,
        "development_gate_status": evaluation["gate_status"],
        "confirmation_gate_status": outcomes.get("H", {}).get("gate_status"),
        "decision": decision, "decision_reasons": reasons,
        "decision_rule": decision_rule,
        "decision_source": decision_source,
        "development_decision": development_decision,
        "development_decision_reasons": development_reasons,
        "development_decision_rule": development_rule,
        "decision_preliminary": not (freeze_manifest and confirmation_manifest and
                                     outcomes.get("H", {}).get("status") == "COMPLETE"),
        "statistical_summary": statistical_summary,
        "resource_matrix_path": ("baseline_experiments.json" if baseline_result else None),
        "budget_summary": budget_summary,
        "ledger_verification": ledger_check,
        "cache_hit": False,
    }
    _write(prior, result)
    _write(output / "final_decision.json", {
        "schema_version": "meshconcept-m53-final-decision-v1",
        "decision": decision, "decision_reasons": reasons, "rule": decision_rule,
        "decision_source": decision_source,
        "development_decision": development_decision,
        "development_decision_rule": development_rule,
        "development_gate_status": evaluation["gate_status"],
        "confirmation_decision": outcomes.get("H", {}).get("decision"),
        "confirmation_decision_rule": outcomes.get("H", {}).get("decision_rule"),
        "confirmation_gate_status": outcomes.get("H", {}).get("gate_status"),
    })
    write_report(output, result, final_evaluation, resource_summary,
                 statistical_summary)
    write_integrity_manifest(
        output, output / "evidence_integrity_manifest.json",
        exclude=(output / "evidence_integrity_manifest.json",))
    result["integrity_manifest_verification"] = verify_integrity_manifest(
        output / "evidence_integrity_manifest.json", output)
    _write(output / "evidence_integrity_verification.json",
           result["integrity_manifest_verification"])
    return result
