"""Formal post-freeze confirmation for M5.2 with fresh evaluator seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

from .protocol import (
    ROOT, build_freeze_manifest, sha256_file, verify_freeze_manifest,
)
from .neural_contribution import run_baseline_matrix
from .acquisition_experiments import run_acquisition_experiments
from .transfer_experiments import run_transfer_experiments
from .continual_learning import run_continual_experiments
from .composition_experiments import run_composition_experiments
from .external_verification import run_external_experiments
from .promotion_experiment import run_promotion_experiments
from .historical_reproduction import run_historical_reproduction
from .experiment_utils import raw_record, write_artifact
from .evidence_integrity import (
    AppendOnlyLedger, verify_integrity_manifest, write_integrity_manifest,
)
from .independent_evaluator import evaluate
from .mutation_testing import run_mutation_testing
from .isolation import isolation_evidence
from .benchmark_families import verify_out_of_language_definitions
from .resource_accounting import BudgetTracker, summarize_resource_matrix
from .report import write_report
from .research import _record_mutation, _record_isolation, decide, _statistical_summary


def generate_confirmation_manifest(freeze_path: str | Path, output_path: str | Path,
                                   *, families: tuple[str, ...] = (
                                       "A", "B", "C", "D", "E", "F", "G"),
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
                          "families": list(families)})
    manifest = {
        "schema_version": "meshconcept-m52-confirmation-seeds-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "implementation_commit": freeze.get("implementation_commit"),
        "generated_after_freeze": True,
        "generated_at_epoch": time.time(),
        "seed_source": "secrets.randbelow in a separate evaluator process",
        "paired_seeds": int(paired_seeds),
        "forbidden_development_seeds": sorted(used - {r["seed"] for r in seed_rows}),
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
    protocol_file = Path(protocol_path) if protocol_path else \
        ROOT / "configs/meshconcept/m52_protocol_v1.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8-sig"))
    if max_hours < float(protocol.get("budgets", {}).get("research_wall_hours_max", 24)):
        protocol.setdefault("budgets", {})["research_wall_hours_max"] = float(max_hours)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    seeds = [int(row["seed"]) for row in manifest["seeds"]]
    forbidden = {int(x) for x in manifest.get("forbidden_development_seeds") or []}
    if forbidden & set(seeds):
        raise RuntimeError("confirmation seed overlaps development seed")
    commit = str(freeze.get("implementation_commit"))
    root = output
    tracker = BudgetTracker(protocol, device, output / "budget_state.json")
    raw: dict[str, list[dict[str, Any]]] = {k: [] for k in "ABCDEFGHIJK"}
    started = time.perf_counter()
    # A/B integrity and isolation re-verified under freeze.
    tracker.start_stage("A")
    mutation = run_mutation_testing(protocol)
    defects = json.loads((ROOT / "docs/evidence/meshconcept-m52/evaluator_defects.json")
                         .read_text(encoding="utf-8-sig")) \
        if (ROOT / "docs/evidence/meshconcept-m52/evaluator_defects.json").exists() \
        else {"note": "see independent evaluator mutation coverage"}
    raw["A"].append(_record_mutation(root, commit, protocol, mutation, defects,
                                     config_id="confirmation_integrity"))
    tracker.end_stage("A")
    tracker.start_stage("B")
    isolation = isolation_evidence()
    raw["B"].append(_record_isolation(root, commit, isolation,
                                     config_id="confirmation_isolation"))
    tracker.end_stage("B")
    tracker.start_stage("C")
    acquisition = run_acquisition_experiments(
        root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
    raw["C"].extend(acquisition["rows"])
    tracker.end_stage("C")
    tracker.start_stage("D")
    baseline = run_baseline_matrix(
        root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
    resource_summary = summarize_resource_matrix(baseline["rows_cold_warm"])
    raw["E"].extend(baseline["rows_cold_warm"])
    raw["D"].extend(baseline["gate_d_rows"])
    tracker.end_stage("D")
    tracker.start_stage("E")
    transfer = run_transfer_experiments(root=root, commit=commit, seeds=seeds,
                                        smoke=smoke, device=device)
    raw["H"].extend(transfer["rows"])
    tracker.end_stage("E")
    tracker.start_stage("F")
    continual = run_continual_experiments(root=root, commit=commit, seeds=seeds,
                                          smoke=smoke, device=device)
    raw["F"].extend(continual["rows"])
    composition = run_composition_experiments(root=root, commit=commit, seeds=seeds,
                                              smoke=smoke, device=device)
    raw["G"].extend(composition["rows"])
    tracker.end_stage("F")
    tracker.start_stage("G")
    external = run_external_experiments(root=root, commit=commit, seeds=seeds)
    raw["I"].extend(external["rows"])
    promotion = run_promotion_experiments(root=root, commit=commit, seeds=seeds)
    raw["J"].extend(promotion["rows"])
    tracker.end_stage("G")
    tracker.start_stage("H")
    historical = run_historical_reproduction(
        root=root, commit=commit, seeds=seeds, smoke=smoke, device=device)
    raw["K"].extend(historical["rows"])
    tracker.end_stage("H")
    tracker.start_stage("J")
    (output / "raw_evidence.json").write_text(
        json.dumps(raw, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    evaluation = evaluate(raw, protocol, root=root)
    decision, reasons = decide(evaluation["gate_status"], evaluation["gate_checks"],
                               protocol)
    ledger_check = AppendOnlyLedger(root / "evidence_ledger.jsonl").verify()
    budget_summary = tracker.end_stage("J")
    results = {
        "schema_version": "meshconcept-m52-confirmation-v1",
        "freeze_manifest_sha256": freeze.get("manifest_sha256"),
        "confirmation_manifest_sha256": manifest.get("manifest_sha256"),
        "implementation_commit": commit,
        "freeze_verification": verification,
        "seeds": seeds,
        "protocol_sha256": sha256_file(protocol_file),
        "gate_status": evaluation["gate_status"],
        "gate_checks": evaluation["gate_checks"],
        "record_issues": evaluation["record_issues"],
        "decision": decision,
        "decision_reasons": reasons,
        "statistical_summary": _statistical_summary(evaluation),
        "baseline_tasks": baseline["tasks"],
        "resource_matrix_summary": {k: v for k, v in resource_summary.items()
                                    if k != "by_family"},
        "promotion_summary": {k: v for k, v in promotion.items() if k != "rows"},
        "external_summary": external["task_summaries"],
        "transfer_summaries": transfer["summaries"],
        "acquisition_summary_count": len(acquisition["summaries"]),
        "continual_summary_count": len(continual["summaries"]),
        "historical_errors": historical.get("errors"),
        "ledger_verification": ledger_check,
        "budget_summary": budget_summary,
        "wall_seconds": float(time.perf_counter() - started),
        "note": ("fresh post-freeze confirmation suite under frozen hashes; "
                 "development seeds not reused"),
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
    parser.add_argument("--forbidden-seeds", default="42,43,44,45,46")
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
