"""Freeze manifests and hash verification for M5.1 formal confirmation."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT / "configs/meshconcept/m51_protocol_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_files(root: Path = ROOT) -> dict[str, str]:
    files: dict[str, str] = {}
    for pattern in ("seedcode/meshconcept/**/*.py",):
        for path in sorted(root.glob(pattern)):
            if "__pycache__" in path.parts:
                continue
            files[str(path.relative_to(root)).replace("\\", "/")] = sha256_file(path)
    files["configs/meshconcept/m51_protocol_v1.json"] = sha256_file(
        root / "configs/meshconcept/m51_protocol_v1.json")
    return files


def _git_head(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                       text=True).strip()
    except Exception:
        return "UNKNOWN"


def build_freeze_manifest(root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    files = implementation_files(root)
    manifest = {
        "schema_version": "meshconcept-m51-freeze-v1",
        "implementation_commit": _git_head(root),
        "protocol_sha256": sha256_file(root / "configs/meshconcept/m51_protocol_v1.json"),
        "benchmark_generator_sha256": {
            "seedcode/meshconcept/m51/adversarial_client.py":
                sha256_file(root / "seedcode/meshconcept/m51/adversarial_client.py"),
            "seedcode/meshconcept/m51/adversarial_benchmarks.py":
                sha256_file(root / "seedcode/meshconcept/m51/adversarial_benchmarks.py"),
            "seedcode/meshconcept/m4/environments/hidden_specs.py":
                sha256_file(root / "seedcode/meshconcept/m4/environments/hidden_specs.py"),
        },
        "implementation_file_hashes": files,
        "evaluation_methodology": (
            "independent_evaluator raw-evidence contract; adversarial benchmark "
            "families use public transformed clients and evaluator-side hidden seeds"),
        "thresholds_source": "configs/meshconcept/m51_protocol_v1.json",
        "resource_budget": {
            "additional_gpu_hours_max": 8,
            "research_wall_hours_max": 24,
            "paid_apis_allowed": False,
        },
    }
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    return manifest


def verify_freeze_manifest(manifest: Mapping[str, Any],
                           root: str | Path = ROOT) -> dict[str, Any]:
    root = Path(root)
    stored = dict(manifest)
    expected_manifest_hash = stored.pop("manifest_sha256", None)
    payload = json.dumps(stored, sort_keys=True, separators=(",", ":"))
    manifest_hash_ok = (hashlib.sha256(payload.encode()).hexdigest() ==
                        expected_manifest_hash)
    current = implementation_files(root)
    recorded = dict(stored.get("implementation_file_hashes") or {})
    changed = sorted(path for path, digest in recorded.items()
                     if current.get(path) != digest)
    added = sorted(path for path in current if path not in recorded)
    protocol_ok = (sha256_file(root / "configs/meshconcept/m51_protocol_v1.json") ==
                   stored.get("protocol_sha256"))
    generator_ok = all(
        sha256_file(root / path) == digest for path, digest in
        (stored.get("benchmark_generator_sha256") or {}).items())
    return {
        "manifest_hash_ok": bool(manifest_hash_ok),
        "implementation_hashes_unchanged": bool(not changed and not added),
        "changed_implementation_files": changed,
        "added_implementation_files": added,
        "protocol_hash_unchanged": bool(protocol_ok),
        "benchmark_generator_hashes_unchanged": bool(generator_ok),
        "valid": bool(manifest_hash_ok and not changed and not added and
                      protocol_ok and generator_ok),
    }


if __name__ == "__main__":
    print(json.dumps(build_freeze_manifest(), indent=2))
