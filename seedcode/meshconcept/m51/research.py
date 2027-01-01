"""Resumable M5.1 audit driver with explicit incomplete-stage reporting."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

from .gate_mutation import run as run_mutations
from .independent_evaluator import evaluate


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
        independent_raw: str | Path | None = None) -> dict:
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
                   "independent_raw": _hash(Path(independent_raw)) if independent_raw else None}
    prior = output / "audit_summary.json"
    if prior.exists():
        cached = json.loads(prior.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint and cached.get("selected_stages") == selected:
            return {**cached, "cache_hit": True}
    environment = {"python": sys.version, "platform": platform.platform(),
                   "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "device_requested": device, "max_hours": max_hours}
    _write(output / "environment.json", environment)
    outcomes = {key: {"status": "NOT_EXECUTED", "reason": "independent research stage not completed"}
                for key in selected}
    if "D" in selected:
        mutation = run_mutations(protocol)
        _write(output / "gate_mutation.json", mutation)
        outcomes["D"] = {"status": "PARTIAL", "mutation_rejected": mutation["rejected"],
                         "mutation_total": mutation["total"],
                         "reason": "synthetic gate tests only; no formal confirmation"}
    if independent_raw:
        result = evaluate(json.loads(Path(independent_raw).read_text(encoding="utf-8-sig")), protocol)
        _write(output / "independent_gate_results.json", result)
    if smoke:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                               "tests/meshconcept/test_m51_audit.py"],
                              cwd=ROOT, capture_output=True, text=True)
        _write(output / "cpu_smoke.json", {"exit_code": proc.returncode,
                                           "stdout": proc.stdout, "stderr": proc.stderr})
    result = {"schema_version": "meshconcept-m51-audit-v1",
              "fingerprint": fingerprint, "selected_stages": selected,
              "stage_outcomes": outcomes, "formal_confirmation_complete": False,
              "decision": "REVISE",
              "decision_reason": "independent research stages and formal confirmation incomplete",
              "cache_hit": False}
    _write(prior, result)
    return result
