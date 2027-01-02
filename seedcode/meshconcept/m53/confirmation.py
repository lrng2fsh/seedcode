"""Formal post-freeze untouched confirmation for M5.3 with structural holdout scenarios."""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

from .ablation_experiments import run_ablation_experiments
from .acquisition_experiments import (
    run_acquisition_benchmark, run_gap_diagnosis_experiment, run_neural_training_experiment,
    run_policy_comparison,
)
from .baseline_experiments import run_baseline_experiments
from .baseline_registry import _train_warmup
from .benchmark_families import acquisition_suite, public_view
from .composition_experiments import run_composition_experiments
from .continual_experiments import run_continual_experiments
from .external_regression import run_external_regression
from .independent_evaluator import evaluate
from .isolation_m53 import isolation_evidence
from .mutation_testing import run_mutation_testing
from .promotion_experiment import run_promotion_experiment
from .protocol import PROTOCOL_PATH, ROOT, sha256_file, verify_freeze_manifest
from .report import write_report
from .research import (
    _statistical_summary, benchmark_leakage_audit, decide_m53, record_stage_a,
    record_stage_b, reproduce_evaluator_defects, run_m52_weakness_reproduction,
)
from .resource_accounting import BudgetTracker
from seedcode.meshconcept.m52.evidence_integrity import (
    AppendOnlyLedger, verify_integrity_manifest, write_integrity_manifest,
)
from seedcode.meshconcept.m52.historical_reproduction import run_historical_reproduction


def generate_confirmation_manifest(freeze_path: str | Path, output_path: str | Path,
                                   *, families: tuple[str, ...] = ("threshold", "control",
                                                                   "baseline", "continual",
                                                                   "composition", "external"),
                                   paired_seeds: int = 5,
                                   forbidden_seeds: tuple[int, ...] = ()) -> dict[str, Any]:
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8-sig"))
    verification = verify_freeze_manifest(freeze)
    if not verification["valid"]:
        raise RuntimeError(f"freeze verification failed: {verification}")
    seed_rows = []
    used = set(int(s) for s in forbidden_seeds)
    for index in range(int(paired_seeds)):
        base = int(secrets.randbelow(500_000_000)) + 700_000_000
        while base in used:
            base = int(secrets.randbelow(500_000_000)) + 700_000_000
        used.add(base)
        seed_rows.append({"paired_seed_index": index + 1, "seed": base,
                          "families": list(families),
                          "scenario_split": "confirmation_structural_holdout"})
    manifest = {
        "schema_version": "meshconcept-m53-confirmation-seeds-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "implementation_commit": freeze.get("implementation_commit"),
        "generated_after_freeze": True,
        "generated_at_epoch": time.time(),
        "seed_source": "secrets.randbelow in a separate evaluator process",
        "paired_seeds": int(paired_seeds),
        "forbidden_development_seeds": sorted(used - {r["seed"] for r in seed_rows}),
        "structural_holdout_scenarios": True,
        "seeds": seed_rows,
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return manifest


def run_confirmation(freeze_path: str | Path, manifest_path: str | Path,
                     output_dir: str | Path, *, protocol_path: str | Path | None = None,
                     device: str = "cpu", smoke: bool = False,
                     max_hours: float = 8.0) -> dict[str, Any]:
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8-sig"))
    verification = verify_freeze_manifest(freeze)
    if not verification["valid"]:
        raise RuntimeError(f"frozen implementation changed: {verification}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    stored = dict(manifest); stored_hash = stored.pop("manifest_sha256", None)
    payload = json.dumps(stored, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(payload.encode()).hexdigest() != stored_hash:
        raise RuntimeError("confirmation manifest hash mismatch")
    if manifest.get("freeze_manifest_sha256") != freeze.get("manifest_sha256"):
        raise RuntimeError("confirmation seeds were not generated for this freeze")
    protocol_file = Path(protocol_path) if protocol_path else PROTOCOL_PATH
    protocol = json.loads(protocol_file.read_text(encoding="utf-8-sig"))
    if max_hours < float(protocol.get("budgets", {}).get("research_wall_hours_max", 24)):
        protocol.setdefault("budgets", {})["research_wall_hours_max"] = float(max_hours)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    seeds = [int(row["seed"]) for row in manifest["seeds"]]
    forbidden = {int(x) for x in manifest.get("forbidden_development_seeds") or []}
    if forbidden & set(seeds):
        raise RuntimeError("confirmation seed overlaps forbidden development seed")
    commit = str(freeze.get("implementation_commit"))
    root = output
    split = "confirmation"
    tracker = BudgetTracker(protocol, device, output / "budget_state.json")
    started = time.perf_counter()
    _train_warmup(device)
    raw: dict[str, list[dict[str, Any]]] = {k: [] for k in "ABCDEFGHIJK"}
    raw["P"] = []; raw["X"] = []
    outcomes: dict[str, Any] = {}
    # A/B
    tracker.start_stage("A")
    defects = reproduce_evaluator_defects(protocol)
    mutation = run_mutation_testing(protocol)
    weaknesses = run_m52_weakness_reproduction(root=root, commit=commit, device=device)
    leakage = benchmark_leakage_audit()
    raw["A"].append(record_stage_a(
        root, commit, protocol, mutation, defects, weaknesses, leakage,
        config_id="m53_confirmation_integrity"))
    outcomes["A"] = {"status": "COMPLETE",
                     "mutation_rejected": mutation["rejected"],
                     "mutation_total": mutation["total_mutations"],
                     "requirements_all_rejected": mutation["requirements_all_rejected"]}
    tracker.end_stage("A")
    tracker.start_stage("B")
    isolation = isolation_evidence(split=split)
    raw["B"].append(record_stage_b(root, commit, isolation,
                                  config_id="m53_confirmation_isolation"))
    outcomes["B"] = {"status": "PASSED" if isolation["permission_probe_passed"] else "BLOCKED",
                     "actual_workload_accuracy": isolation.get("actual_workload_accuracy")}
    tracker.end_stage("B")
    # C
    tracker.start_stage("C")
    acq = run_acquisition_benchmark(root=root, commit=commit, seeds=seeds,
                                    split=split, smoke=smoke, device=device)
    raw["C"].extend(acq["rows"])
    gaps = run_gap_diagnosis_experiment(root=root, commit=commit, seeds=seeds, split=split)
    raw["X"].extend(gaps["rows"])
    promo = run_promotion_experiment(root=root, commit=commit, seeds=seeds, split=split,
                                     smoke=smoke, device=device)
    raw["H"].extend(promo["rows"])
    outcomes["C"] = {"status": "COMPLETE", "acquisition_rows": len(acq["rows"]),
                     "promotion_rows": len(promo["rows"]),
                     "promoted": promo["promoted_count"],
                     "false_promotions": promo["false_promotions"]}
    tracker.end_stage("C")
    # D
    tracker.start_stage("D")
    baseline = run_baseline_experiments(root=root, commit=commit, seeds=seeds, split=split,
                                        smoke=smoke, device=device)
    raw["E"].extend(baseline["rows"])
    policy = run_policy_comparison(root=root, commit=commit, seeds=seeds, split=split,
                                   smoke=smoke, device=device)
    raw["P"].extend(policy["rows"])
    neural = run_neural_training_experiment(root=root, commit=commit, seeds=seeds,
                                            split=split, smoke=smoke, device=device)
    resource_summary = baseline.get("resource_summary")
    outcomes["D"] = {"status": "COMPLETE", "baseline_rows": len(baseline["rows"]),
                     "policy_rows": len(policy["rows"]),
                     "adaptive_cost_reduction_vs_eager":
                         policy["cost_reduction_vs_eager"]}
    tracker.end_stage("D")
    # E
    tracker.start_stage("E")
    continual = run_continual_experiments(root=root, commit=commit, seeds=seeds,
                                          split=split, smoke=smoke, device=device)
    raw["F"].extend(continual["rows"])
    ablation = run_ablation_experiments(root=root, commit=commit, seeds=seeds,
                                        split=split, smoke=smoke, device=device)
    raw["G"].extend(ablation["rows"])
    composition = run_composition_experiments(root=root, commit=commit, seeds=seeds,
                                              split=split, smoke=smoke, device=device)
    raw["I"].extend(composition["rows"])
    outcomes["E"] = {"status": "COMPLETE", "continual_rows": len(continual["rows"]),
                     "ablation_rows": len(ablation["rows"]),
                     "composition_rows": len(composition["rows"])}
    tracker.end_stage("E")
    # F
    tracker.start_stage("F")
    external = run_external_regression(root=root, commit=commit, seeds=seeds, split=split,
                                       smoke=smoke, device=device)
    raw["J"].extend(external["rows"])
    historical = run_historical_reproduction(root=root, commit=commit, seeds=seeds,
                                             smoke=smoke, device=device)
    raw["K"].extend(historical["rows"])
    outcomes["F"] = {"status": "COMPLETE", "external_rows": len(external["rows"]),
                     "historical_errors": historical.get("errors")}
    tracker.end_stage("F")
    # I
    tracker.start_stage("I")
    (output / "raw_evidence.json").write_text(
        json.dumps(raw, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    evaluation = evaluate(raw, protocol, root=root)
    decision, reasons, rule = decide_m53(evaluation["gate_status"],
                                         evaluation["gate_checks"])
    ledger_check = AppendOnlyLedger(root / "evidence_ledger.jsonl").verify()
    budget_summary = tracker.end_stage("I")
    results = {
        "schema_version": "meshconcept-m53-confirmation-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "confirmation_manifest_sha256": manifest.get("manifest_sha256"),
        "implementation_commit": commit,
        "freeze_verification": verification,
        "seeds": seeds,
        "scenario_split": split,
        "protocol_sha256": sha256_file(protocol_file),
        "gate_status": evaluation["gate_status"],
        "gate_checks": evaluation["gate_checks"],
        "record_issues": evaluation["record_issues"],
        "decision": decision, "decision_reasons": reasons, "decision_rule": rule,
        "decision_source": "post_freeze_confirmation",
        "statistical_summary": _statistical_summary(evaluation),
        "resource_summary": {k: v for k, v in (resource_summary or {}).items()
                             if k != "rows"},
        "baseline_architecture_summary": baseline.get("architecture_summary"),
        "promotion_summary": {k: v for k, v in promo.items() if k != "rows"},
        "external_summary": external,
        "composition_summary": {k: v for k, v in composition.items() if k != "rows"},
        "continual_summary": continual.get("comparisons"),
        "ablation_summary": {k: v for k, v in ablation.items() if k != "rows"},
        "historical_errors": historical.get("errors"),
        "ledger_verification": ledger_check,
        "budget_summary": budget_summary,
        "stage_outcomes": outcomes,
        "wall_seconds": float(time.perf_counter() - started),
        "note": ("fresh post-freeze confirmation seeds with structural holdout scenarios; "
                 "development seeds and all prior confirmation seeds forbidden"),
    }
    (output / "confirmation_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    write_report(output, results, evaluation, resource_summary,
                 results["statistical_summary"])
    write_integrity_manifest(
        output, output / "evidence_integrity_manifest.json",
        exclude=(output / "evidence_integrity_manifest.json",))
    results["integrity_manifest_verification"] = verify_integrity_manifest(
        output / "evidence_integrity_manifest.json", output)
    (output / "evidence_integrity_verification.json").write_text(
        json.dumps(results["integrity_manifest_verification"], indent=2,
                   sort_keys=True) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir")
    parser.add_argument("--protocol")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--paired-seeds", type=int, default=5)
    parser.add_argument("--forbidden-seeds", default="53,54,55,56,57")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.generate:
        if not args.manifest:
            raise SystemExit("--manifest required")
        forbidden = tuple(int(x) for x in args.forbidden_seeds.split(",") if x)
        result = generate_confirmation_manifest(
            args.freeze, args.manifest, paired_seeds=args.paired_seeds,
            forbidden_seeds=forbidden)
        print(json.dumps({"seeds": len(result["seeds"]),
                          "manifest_sha256": result["manifest_sha256"]}, indent=2))
    else:
        if not args.manifest or not args.output_dir:
            raise SystemExit("--manifest and --output-dir required")
        result = run_confirmation(
            args.freeze, args.manifest, args.output_dir,
            protocol_path=args.protocol, device=args.device, smoke=args.smoke)
        print(json.dumps({"gate_status": result["gate_status"],
                          "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
