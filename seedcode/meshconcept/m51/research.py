"""Resumable M5.1 audit driver with explicit incomplete-stage reporting."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from .gate_mutation import run as run_mutations
from .independent_evaluator import evaluate
from .leakage_audit import audit as run_leakage_audit
from .resource_accounting import audit_matrix
from .historical_audit import audit as run_historical_audit


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "configs/meshconcept/m51_protocol_v1.json"
STAGES = tuple("ABCDEFGHIJ")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")


def run(output: str | Path, *, stage: str = "all", device: str = "cpu",
        smoke: bool = False, max_hours: float = 8.0,
        independent_raw: str | Path | None = None,
        freeze_manifest: str | Path | None = None,
        confirmation_manifest: str | Path | None = None,
        max_experiments: int = 120) -> dict:
    started = time.perf_counter()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this Python environment")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    selected = list(STAGES) if stage == "all" else [stage.upper().replace("STAGE_", "")]
    if selected[0] not in STAGES:
        raise ValueError(f"unknown M5.1 stage: {stage}")
    source_paths = sorted((ROOT / "seedcode/meshconcept").rglob("*.py"))
    checkpoint_paths = sorted(p for p in (ROOT / "outputs/meshconcept/m5").rglob("*")
                              if p.is_file() and p.suffix in
                              (".pt", ".pth", ".ckpt", ".safetensors"))
    fingerprint = {"protocol": _hash(PROTOCOL),
                   "historical_protocol": _hash(ROOT / "configs/meshconcept/m5_protocol_v1.json"),
                   "sources": {str(p.relative_to(ROOT)): _hash(p) for p in source_paths},
                   "checkpoints": {str(p.relative_to(ROOT)): _hash(p)
                                   for p in checkpoint_paths},
                   "independent_raw": _hash(Path(independent_raw)) if independent_raw else None,
                   "freeze_manifest": _hash(Path(freeze_manifest)) if freeze_manifest else None,
                   "confirmation_manifest": (_hash(Path(confirmation_manifest))
                                              if confirmation_manifest else None)}
    prior = output / "audit_summary.json"
    if prior.exists():
        cached = json.loads(prior.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint and cached.get("selected_stages") == selected:
            return {**cached, "cache_hit": True}
    environment = {"python": sys.version, "platform": platform.platform(),
                   "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "device_requested": device, "max_hours": max_hours,
                   "elapsed_wall_seconds": 0.0}
    _write(output / "environment.json", environment)
    outcomes = {key: {"status": "NOT_EXECUTED", "reason": "independent research stage not completed"}
                for key in selected}
    if "A" in selected:
        historical = ROOT / "docs/evidence/meshconcept-m51/historical_smoke"
        outcomes["A"] = {
            "status": "PARTIAL",
            "reason": ("original M5 CPU smoke preserved in historical_smoke; full "
                       "formal historical reproduction not rerun"),
            "historical_smoke_present": historical.exists(),
        }
    if "B" in selected:
        from .defect_reproduction import reproduce
        after = reproduce()
        outcomes["B"] = {
            "status": "PARTIAL",
            "reason": "defect reproductions on corrected source and before evidence",
            "defects_after": after,
            "defects_before_present": (
                ROOT / "docs/evidence/meshconcept-m51/defects_before.json").exists(),
        }
    if "C" in selected:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q",
             "tests/meshconcept/test_m51_audit.py"],
            cwd=ROOT, capture_output=True, text=True)
        _write(output / "remediation_tests.json",
               {"exit_code": proc.returncode, "stdout": proc.stdout,
                "stderr": proc.stderr})
        outcomes["C"] = {
            "status": "PASSED" if proc.returncode == 0 else "FAILED",
            "reason": "M5.1 regression tests executed",
            "exit_code": proc.returncode,
        }
    if "D" in selected:
        mutation = run_mutations(protocol)
        _write(output / "gate_mutation.json", mutation)
        outcomes["D"] = {"status": "PARTIAL", "mutation_rejected": mutation["rejected"],
                         "mutation_total": mutation["total"],
                         "reason": "synthetic gate tests only; no formal confirmation"}
    if "E" in selected:
        leakage = run_leakage_audit(ROOT)
        _write(output / "leakage_audit.json", leakage)
        outcomes["E"] = {
            "status": "PARTIAL" if not leakage["permission_isolation_proven"] else "PASSED",
            "all_canaries_passed": leakage["all_canaries_passed"],
            "permission_isolation_proven": leakage["permission_isolation_proven"],
            "reason": "permitted-field canaries pass; OS permission isolation unproven",
        }
    if "F" in selected:
        from .adversarial_benchmarks import run as run_adversarial
        families = tuple(__import__(
            "seedcode.meshconcept.m51.adversarial_benchmarks",
            fromlist=["FAMILIES"]).FAMILIES)
        if smoke:
            families = ("unfamiliar_variables", "unidentifiable_relationship")
        adversarial = run_adversarial(
            seeds=(510001,), output_dir=output / "adversarial_dev",
            protocol=protocol, device=device, max_experiments=max_experiments,
            families=families)
        outcomes["F"] = {
            "status": "PARTIAL",
            "reason": "adversarial benchmark development run; formal confirmation separate",
            "families": {k: v["satisfied"] for k, v in adversarial["families"].items()},
        }
    if "G" in selected:
        historical_matrix = ROOT / "docs/evidence/meshconcept-m51/corrected_smoke/baseline_comparison.json"
        matrix_audit = {"valid": False, "issues": ["baseline comparison not found"]}
        if historical_matrix.exists():
            raw = json.loads(historical_matrix.read_text(encoding="utf-8-sig"))
            rows = raw if isinstance(raw, list) else raw.get("baseline_matrix", [])
            matrix_audit = audit_matrix(rows)
        _write(output / "resource_matrix_audit.json", matrix_audit)
        outcomes["G"] = {
            "status": "PARTIAL",
            "reason": "strict resource validator; eleven-baseline measured matrix absent",
            "historical_matrix_valid": matrix_audit.get("valid"),
        }
    if "H" in selected:
        historical_audit = run_historical_audit()
        _write(output / "historical_foundation_audit.json", historical_audit)
        outcomes["H"] = {
            "status": "PARTIAL",
            "reason": "targeted source checks and recorded test runs; not full reproduction",
            "classifications": {k: v["classification"] for k, v in
                                historical_audit["findings"].items()},
        }
    if "I" in selected:
        if freeze_manifest and confirmation_manifest:
            from .confirmation import run_confirmation
            confirmation = run_confirmation(
                confirmation_manifest, freeze_manifest, output / "confirmation",
                protocol_path=PROTOCOL, device=device,
                max_experiments=max_experiments)
            outcomes["I"] = {
                "status": "COMPLETED",
                "overall_satisfied": confirmation["overall_satisfied"],
                "overall_n": confirmation["overall_n"],
                "families": {k: v["satisfied"] for k, v in
                             confirmation["families"].items()},
            }
        else:
            outcomes["I"] = {
                "status": "NOT_EXECUTED",
                "reason": "no post-freeze confirmation manifest supplied",
            }
    independent_result = None
    if independent_raw:
        independent_result = evaluate(
            json.loads(Path(independent_raw).read_text(encoding="utf-8-sig")), protocol)
        _write(output / "independent_gate_results.json", independent_result)
    if "J" in selected:
        decision = "REVISE"
        reasons = []
        if outcomes.get("I", {}).get("status") != "COMPLETED":
            reasons.append("fresh post-freeze confirmation incomplete")
        if outcomes.get("E", {}).get("status") != "PASSED":
            reasons.append("OS-level hidden-ground-truth isolation unproven")
        if outcomes.get("G", {}).get("status") != "PASSED":
            reasons.append("eleven matched baseline resource matrix absent")
        if independent_result and not independent_result.get("all_passed"):
            reasons.append("independent raw-evidence gates do not all pass")
        if not reasons:
            reasons.append("independent review required")
        outcomes["J"] = {"status": "PARTIAL", "decision": decision,
                         "reason": "; ".join(reasons)}
    if smoke:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                               "tests/meshconcept/test_m51_audit.py"],
                              cwd=ROOT, capture_output=True, text=True)
        _write(output / "cpu_smoke.json", {"exit_code": proc.returncode,
                                           "stdout": proc.stdout, "stderr": proc.stderr})
    environment["elapsed_wall_seconds"] = float(time.perf_counter() - started)
    _write(output / "environment.json", environment)
    result = {"schema_version": "meshconcept-m51-audit-v1",
              "fingerprint": fingerprint, "selected_stages": selected,
              "stage_outcomes": outcomes,
              "formal_confirmation_complete": (
                  outcomes.get("I", {}).get("status") == "COMPLETED"),
              "decision": "REVISE",
              "decision_reason": ("formal confirmation of corrected M5 implementation "
                                  "remains incomplete" if outcomes.get(
                                      "I", {}).get("status") != "COMPLETED" else
                                  "independent review required"),
              "cache_hit": False}
    _write(prior, result)
    return result
