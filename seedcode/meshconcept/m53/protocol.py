"""Freeze manifest and hash verification for M5.3 confirmation."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT / "configs/meshconcept/m53_protocol_v1.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_files(root: Path = ROOT) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.glob("seedcode/meshconcept/**/*.py")):
        if "__pycache__" in path.parts:
            continue
        files[str(path.relative_to(root)).replace("\\", "/")] = sha256_file(path)
    files["configs/meshconcept/m53_protocol_v1.json"] = sha256_file(
        root / "configs/meshconcept/m53_protocol_v1.json")
    return files


def _git_head(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True).strip()
    except Exception:
        return "UNKNOWN"


def build_freeze_manifest(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    generators = (
        "seedcode/meshconcept/m53/benchmark_families.py",
        "seedcode/meshconcept/m53/independent_evaluator.py",
        "seedcode/meshconcept/m53/threshold_discovery.py",
        "seedcode/meshconcept/m53/acquisition_controller.py",
        "seedcode/meshconcept/m53/baseline_registry.py",
        "seedcode/meshconcept/m53/identifiability.py",
        "seedcode/meshconcept/m53/protocol.py",
        "configs/meshconcept/m53_protocol_v1.json",
    )
    manifest = {
        "schema_version": "meshconcept-m53-freeze-v1",
        "implementation_commit": _git_head(root),
        "protocol_sha256": sha256_file(root / "configs/meshconcept/m53_protocol_v1.json"),
        "benchmark_generator_hashes": {
            path: sha256_file(root / path) for path in generators},
        "implementation_file_hashes": implementation_files(root),
        "evaluation_methodology": (
            "strict corrected M5.3 independent evaluator from raw committed predictions, "
            "measured resources, verified artifacts/logs and corrected gate semantics"),
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    return manifest


def verify_freeze_manifest(manifest: Mapping[str, Any],
                           root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    stored = dict(manifest)
    expected = stored.pop("manifest_sha256", None)
    payload = json.dumps(stored, sort_keys=True, separators=(",", ":"))
    manifest_hash_ok = hashlib.sha256(payload.encode()).hexdigest() == expected
    current = implementation_files(root)
    recorded = dict(stored.get("implementation_file_hashes") or {})
    changed = sorted(p for p, h in recorded.items() if current.get(p) != h)
    added = sorted(p for p in current if p not in recorded)
    protocol_ok = sha256_file(root / "configs/meshconcept/m53_protocol_v1.json") == \
        stored.get("protocol_sha256")
    gen_ok = all(sha256_file(root / p) == h for p, h in
                 (stored.get("benchmark_generator_hashes") or {}).items())
    return {"manifest_hash_ok": bool(manifest_hash_ok),
            "implementation_hashes_unchanged": bool(not changed and not added),
            "changed_files": changed, "added_files": added,
            "protocol_hash_unchanged": bool(protocol_ok),
            "benchmark_generator_hashes_unchanged": bool(gen_ok),
            "valid": bool(manifest_hash_ok and not changed and not added and
                          protocol_ok and gen_ok)}


if __name__ == "__main__":
    print(json.dumps(build_freeze_manifest(), indent=2))
