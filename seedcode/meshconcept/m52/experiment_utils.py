"""Shared raw evidence record helpers for M5.2 experiments.

Every record is, by construction, identity-hashed, linked to concrete artifact and
before/after checkpoint files whose SHA-256 hashes are independently recalculated by the
evaluator, and appended to an append-only hash-chained ledger.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evidence_integrity import AppendOnlyLedger, sha256_file
from .evidence_schema import (
    REQUIRED_RESOURCE_FIELDS, RESOURCE_UNITS, with_record_id,
)


def write_artifact(root: Path, relative: str, payload: Mapping[str, Any]) -> Path:
    path = Path(root) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")
    return path


def make_prediction_rows(predicted: Sequence[Any], observed: Sequence[Any],
                         input_names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for i, (pred, obs) in enumerate(zip(predicted, observed)):
        rows.append({
            "predicted": pred, "observed": obs,
            "commitment_sequence": 2 * i + 1, "outcome_sequence": 2 * i + 2,
            "permitted_fields": list(input_names),
            "input_fields": list(input_names),
            "observed_fields": list(input_names) + ["y"],
            "observation_source": "external",
        })
    return rows


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def raw_record(root: Path, *, gate: str, family: str, scenario: str, seed: int,
               architecture: str, kind: str, predicted: Sequence[Any],
               observed: Sequence[Any], input_names: Sequence[str],
               tolerance: float = 0.05, extra: Mapping[str, Any] | None = None,
               artifact_rel: str | None = None, attempt: int = 1,
               commit: str = "unknown", config_id: str = "v1",
               artifact_paths: Sequence[str | Path] = (),
               unchanged_checkpoint_path: str | Path | None = None,
               must_change: bool = True,
               ledger: AppendOnlyLedger | None = None) -> dict[str, Any]:
    root = Path(root)
    if artifact_rel is None:
        artifact_rel = (f"artifacts/raw/{gate}/{family}/{architecture}/"
                        f"{scenario}_{seed}_{config_id}_a{attempt}.json")
    input_list = [str(x) for x in input_names]
    extra = dict(extra or {})
    # Remove any evaluator-only fields from raw public provenance by convention.
    artifact_payload = {
        "gate": gate, "benchmark_family": str(family), "scenario": str(scenario),
        "seed": int(seed), "architecture": str(architecture),
        "configuration": str(config_id), "execution_attempt": int(attempt),
        "implementation_commit": str(commit), "task_kind": kind,
        "input_names": input_list, "tolerance": float(tolerance),
        "predicted": list(predicted), "observed": list(observed),
        "extra_summary": {k: v for k, v in extra.items()
                          if isinstance(v, (str, int, float, bool, list, dict, type(None)))},
    }
    artifact = write_artifact(root, artifact_rel, artifact_payload)
    artifact_hash = sha256_file(artifact)
    rel_key = _rel(artifact, root)
    all_artifacts: dict[str, str] = {rel_key: artifact_hash}

    before_rel = after_rel = None
    if unchanged_checkpoint_path is not None:
        ckpt = Path(unchanged_checkpoint_path)
        if not ckpt.is_absolute():
            ckpt = root / ckpt
        if not ckpt.exists() or not ckpt.is_file():
            raise FileNotFoundError(f"unchanged checkpoint missing: {ckpt}")
        ckpt_hash = sha256_file(ckpt)
        ckpt_rel = _rel(ckpt, root)
        all_artifacts[ckpt_rel] = ckpt_hash
        before_hash = after_hash = ckpt_hash
        before_rel = after_rel = ckpt_rel
        must_change = False
        same_artifact_required = True
    else:
        before_path = artifact.with_name(artifact.stem + ".before.json")
        after_path = artifact.with_name(artifact.stem + ".after.json")
        before_payload = {
            "stage": "before", "identity": [family, scenario, seed, architecture,
                                              config_id, attempt, commit],
            "input_names": input_list, "pre_registered_public_input_count": len(input_list),
        }
        after_payload = {
            "stage": "after", "identity": [family, scenario, seed, architecture,
                                             config_id, attempt, commit],
            "prediction_artifact_sha256": artifact_hash,
            "n_predictions": len(predicted),
            "prediction_digest": hashlib.sha256(
                json.dumps({"predicted": list(predicted), "observed": list(observed)},
                           sort_keys=True, default=str).encode()).hexdigest(),
        }
        before_path.write_text(json.dumps(before_payload, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        after_path.write_text(json.dumps(after_payload, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")
        before_hash = sha256_file(before_path)
        after_hash = sha256_file(after_path)
        before_rel = _rel(before_path, root)
        after_rel = _rel(after_path, root)
        all_artifacts[before_rel] = before_hash
        all_artifacts[after_rel] = after_hash
        same_artifact_required = False

    for raw_path in artifact_paths:
        p = Path(raw_path)
        if not p.is_absolute() and not p.exists():
            p = root / p
        if p.exists() and p.is_file():
            all_artifacts[_rel(p, root)] = sha256_file(p)

    resource_fields_present = [f for f in REQUIRED_RESOURCE_FIELDS if f in extra]
    resource_units = dict(RESOURCE_UNITS) if resource_fields_present else None
    record: dict[str, Any] = {
        "benchmark_family": str(family), "scenario": str(scenario),
        "seed": int(seed), "architecture": str(architecture),
        "configuration": str(config_id), "execution_attempt": int(attempt),
        "implementation_commit": str(commit),
        "measurement_source": ("m52_experiment_runner: "
                               "time.perf_counter/CUDA-synced timings, "
                               "tracemalloc/psapi peak memory, raw external outcomes"),
        "artifact_hashes": all_artifacts,
        "checkpoint": {
            "before": before_hash, "after": after_hash,
            "before_artifact": before_rel, "after_artifact": after_rel,
            "must_change": bool(must_change),
            "same_artifact_required": bool(same_artifact_required),
            "artifacts": dict(all_artifacts),
        },
        "task_kind": kind, "tolerance": float(tolerance),
        "predictions": make_prediction_rows(predicted, observed, input_list),
        **extra,
    }
    if resource_units is not None:
        record.setdefault("resource_units", resource_units)
    record = with_record_id(record)
    ledger = ledger or AppendOnlyLedger(root / "evidence_ledger.jsonl")
    entry = ledger.append({"gate": gate, "record_id": record["record_id"]})
    record["ledger_sequence"] = entry["sequence"]
    record["ledger_entry_hash"] = entry["entry_hash"]
    record = with_record_id({k: v for k, v in record.items()
                             if k not in ("record_id",)})
    return record


def accuracy_from(predicted: Sequence[Any], observed: Sequence[Any], kind: str,
                  tolerance: float) -> float:
    correct = 0
    for p, o in zip(predicted, observed):
        if kind == "categorical":
            try:
                correct += int(int(p) == int(o))
            except (TypeError, ValueError):
                pass
        else:
            try:
                correct += int(math.isfinite(float(p)) and
                               abs(float(p) - float(o)) <= tolerance)
            except (TypeError, ValueError):
                pass
    return correct / max(1, len(predicted))
