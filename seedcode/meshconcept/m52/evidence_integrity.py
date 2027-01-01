"""Append-only hash-chained evidence ledger, hashing and integrity manifests."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

from .evidence_schema import canonical_json


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_hex_hash(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
        return True
    except ValueError:
        return False


class AppendOnlyLedger:
    """JSONL ledger with previous-record hash chaining.

    Appends are sequence ordered.  Verification recomputes every chain link
    and rejects replayed or rewritten records.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cached_count = None
        self._cached_last_hash = None

    def _load_tail(self) -> None:
        if self._cached_count is not None:
            return
        if not self.path.exists():
            self._cached_count = 0
            self._cached_last_hash = "GENESIS"
            return
        count = 0
        last = "GENESIS"
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    count += 1
                    last = json.loads(line)["entry_hash"]
        self._cached_count = count
        self._cached_last_hash = last

    @property
    def _last_hash(self) -> str:
        self._load_tail()
        return self._cached_last_hash

    def _count(self) -> int:
        self._load_tail()
        return self._cached_count

    def append(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        previous = self._last_hash
        sequence = self._count() + 1
        entry = {"sequence": sequence, "timestamp": time.time(),
                 "previous_hash": previous, "payload": dict(payload)}
        entry_hash = hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()
        entry["entry_hash"] = entry_hash
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        self._cached_count = sequence
        self._cached_last_hash = entry_hash
        return entry

    def verify(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"valid": True, "entries": 0, "issues": []}
        previous = "GENESIS"
        issues = []
        entries = 0
        expected_sequence = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entries += 1
            expected_sequence += 1
            entry = json.loads(line)
            stored_hash = entry.pop("entry_hash", None)
            expected = hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()
            if entry.get("sequence") != expected_sequence:
                issues.append(f"sequence break at entry {entries}")
            if entry.get("previous_hash") != previous:
                issues.append(f"chain break at entry {entries}")
            if stored_hash != expected:
                issues.append(f"entry hash mismatch at entry {entries}")
            previous = stored_hash
        return {"valid": bool(not issues), "entries": entries, "issues": issues}

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in
                self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_integrity_manifest(root: str | Path, output: str | Path,
                             patterns: tuple[str, ...] = ("**/*",),
                             exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    root = Path(root)
    files = {}
    skip = {Path(x) for x in exclude}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file() and path not in skip and path.name != Path(output).name:
                files[str(path.relative_to(root)).replace("\\", "/")] = sha256_file(path)
    manifest = {"schema_version": "meshconcept-m52-integrity-v1",
                "created_at": time.time(), "root": str(root),
                "files": files}
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return manifest


def verify_integrity_manifest(manifest_path: str | Path, root: str | Path) -> dict[str, Any]:
    root = Path(root)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    issues = []
    for relative, expected in (manifest.get("files") or {}).items():
        path = root / relative
        if not path.exists() or not path.is_file():
            issues.append(f"missing: {relative}")
        elif sha256_file(path) != expected:
            issues.append(f"hash mismatch: {relative}")
    return {"valid": not issues, "issues": issues,
            "files": len(manifest.get("files") or {})}


def artifact_hashes(paths: list[str | Path], root: str | Path | None = None) -> dict[str, str]:
    root = Path(root) if root else None
    out = {}
    for path in paths:
        p = Path(path)
        key = str(p.relative_to(root)).replace("\\", "/") if root and p.is_absolute() \
            else str(path).replace("\\", "/")
        out[key] = sha256_file(p)
    return out
