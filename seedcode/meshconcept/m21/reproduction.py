"""Stage A: reproduce the Phase 1 benchmark for seed 42 in a separate workspace."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.experiments.benchmark import run_benchmark
from seedcode.meshconcept.experiments.protocol import load_protocol as load_phase1_protocol
from seedcode.meshconcept.experiments.report import mean_std, summarize_arm, summarize_retention_arm
from seedcode.meshconcept.m21.common import ResourceTracker, read_json, write_json

ROOT = Path(__file__).resolve().parents[3]
PHASE1_PROTOCOL = ROOT / "configs" / "meshconcept" / "protocol_v1.json"
PHASE1_SUMMARY = ROOT / "docs" / "evidence" / "meshconcept-v01" / "summary.json"
PHASE1_FULL_METRICS = ROOT / "outputs" / "meshconcept" / "v01" / "metrics.json"

REPRODUCED_KEYS = (
    "add_sub_in_domain_exact_match", "primitive_test_exact_match",
    "heldout_composition_exact_match", "composition_extrapolation_exact_match",
    "primitive_extrapolation_exact_match", "m1_communication_exact_match",
)
RETENTION_KEYS = (
    "old_capability_retention", "retention_combined_exact_match", "new_capability_exact_match",
    "old_before_exact_match", "old_after_exact_match",
)


def _seed42_reference() -> dict[str, Any]:
    reference: dict[str, Any] = {}
    if PHASE1_SUMMARY.exists():
        summary = read_json(PHASE1_SUMMARY)
        mesh = summary.get("arms", {}).get("mesh", {})
        reference["mesh_arm"] = {
            key: mesh.get("per_seed", {}).get("42", {}).get(key) for key in REPRODUCED_KEYS}
        reference["mesh_arm"]["mul_exact_match"] = (
            summary.get("arms", {}).get("mesh", {}).get("primitive_by_op", {})
            .get("mul", {}).get("test_exact_match", {}).get("per_seed", {}).get("42"))
        reference["mesh_retention"] = {
            key: summary.get("retention", {}).get("mesh", {}).get("per_seed", {}).get(
                "42", {}).get(key) for key in RETENTION_KEYS}
        reference["source"] = str(PHASE1_SUMMARY.relative_to(ROOT)).replace("\\", "/")
    return reference


def run_phase1_reproduction(
    output_dir: str | Path, *, device: str | Path, tracker: ResourceTracker,
    smoke: bool = False, steps: int = 1000, composition_steps: int = 250,
    batch_size: int = 256, eval_every: int = 100, matched_examples_multiplier: int = 10,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    repro_dir = output_dir / "phase1_reproduction"
    phase1_protocol = load_phase1_protocol(PHASE1_PROTOCOL)
    config = phase1_protocol.run_config(device=str(device), name="m21-repro-seed42")
    config = replace(
        config, seeds=(42,), steps=int(steps), composition_steps=int(composition_steps),
        batch_size=int(batch_size), eval_every=int(eval_every),
        matched_examples_multiplier=int(matched_examples_multiplier))
    metrics_path = repro_dir / "metrics.json"
    reuse = False
    if metrics_path.exists():
        try:
            existing = read_json(metrics_path)
            existing_config = existing.get("config", {})
            reuse = bool(
                existing_config.get("seeds") == [42]
                and int(existing_config.get("steps", -1)) == int(steps)
                and int(existing_config.get("composition_steps", -1)) == int(composition_steps)
                and int(existing_config.get("batch_size", -1)) == int(batch_size)
                and int(existing_config.get("matched_examples_multiplier", -1))
                == int(matched_examples_multiplier)
                and "42" in existing.get("per_seed", {}))
        except Exception:
            reuse = False
    if not reuse:
        run_benchmark(repro_dir, config=config, protocol=phase1_protocol, overwrite=True)
    metrics = read_json(metrics_path)
    environment = read_json(repro_dir / "environment.json")
    manifest = read_json(repro_dir / "dataset_manifest.json")
    seed_payload = metrics["per_seed"]["42"]
    mesh_summary = summarize_arm(seed_payload["arms"]["mesh"])
    retention_summary = summarize_retention_arm(seed_payload["retention"]["arms"]["mesh"])
    reproduced = {
        "mesh_arm": {key: mesh_summary.get(key) for key in REPRODUCED_KEYS},
        "mesh_retention": {key: retention_summary.get(key) for key in RETENTION_KEYS},
        "checkpoint_hashes": {
            op: {
                "manifest_sha256": data.get("manifest_sha256"),
                "tensor_sha256": data.get("tensor_sha256"),
                "weights_sha256": data.get("weights_sha256"),
            } for op, data in seed_payload["arms"]["mesh"]["checkpoint_hashes"].items()},
        "reproducibility": seed_payload.get("reproducibility", {}),
    }
    reproduced["mesh_arm"]["mul_exact_match"] = (
        mesh_summary.get("_primitive_by_op", {}).get("mul", {}).get("test_exact_match"))
    reference = _seed42_reference()
    differences: dict[str, Any] = {}
    discrepancies: list[str] = []
    tolerance = 1e-6
    if not smoke and reference:
        for group in ("mesh_arm", "mesh_retention"):
            differences[group] = {}
            for key, reference_value in reference.get(group, {}).items():
                reproduced_value = reproduced[group].get(key)
                if reference_value is None or reproduced_value is None:
                    difference = None
                else:
                    difference = abs(float(reproduced_value) - float(reference_value))
                differences[group][key] = {
                    "reference": reference_value, "reproduced": reproduced_value,
                    "absolute_difference": difference}
                if difference is None or difference > tolerance:
                    discrepancies.append(
                        f"{group}.{key}: reference={reference_value}, "
                        f"reproduced={reproduced_value}, diff={difference}")
    checkpoint_reference_match: dict[str, bool] = {}
    checkpoint_weights_match: dict[str, bool] = {}
    if not smoke and PHASE1_FULL_METRICS.exists():
        full = read_json(PHASE1_FULL_METRICS)
        old_hashes = full.get("per_seed", {}).get("42", {}).get("arms", {}).get(
            "mesh", {}).get("checkpoint_hashes", {})
        for op, data in reproduced["checkpoint_hashes"].items():
            old = old_hashes.get(op, {})
            # Manifest hashes include creation timestamps and are therefore expected to differ.
            # Tensor state hashes check weight reproducibility; weights-file byte hashes can
            # differ when safetensors headers are serialized differently.
            checkpoint_reference_match[op] = bool(
                old and old.get("tensor_sha256") == data.get("tensor_sha256"))
            checkpoint_weights_match[op] = bool(
                old and old.get("weights_sha256") == data.get("weights_sha256"))
    reproduced_ok = (bool(reference) and not discrepancies) if not smoke else None
    return {
        "stage": "A_phase1_reproduction",
        "smoke": bool(smoke),
        "purpose": "Re-run the existing Phase 1 benchmark for seed 42 in a separate workspace "
                   "and compare with the recorded evidence; existing artifacts are not overwritten.",
        "workspace": str(repro_dir),
        "benchmark_command_config": config.to_dict(),
        "phase1_protocol_sha256": phase1_protocol.protocol_sha256,
        "environment": {
            "git_commit": environment.get("git_commit"),
            "git_branch": environment.get("git_branch"),
            "git_dirty": environment.get("git_dirty"),
            "python_version": environment.get("python_version"),
            "torch_version": environment.get("torch_version"),
            "torch_cuda_version": environment.get("torch_cuda_version"),
            "cuda_available": environment.get("cuda_available"),
            "cuda_device_name": environment.get("cuda_device_name"),
            "resolved_device": environment.get("resolved_device"),
            "platform": environment.get("platform"),
        },
        "dataset_fingerprints": manifest.get("dataset_fingerprints"),
        "suite_fingerprints": manifest.get("suite_fingerprints"),
        "runtime_seconds": metrics.get("resources", {}).get("wall_seconds"),
        "resources": metrics.get("resources"),
        "formal_protocol_run": metrics.get("formal_protocol_run"),
        "reproduced": reproduced,
        "reference": reference,
        "differences": differences,
        "max_absolute_difference": max(
            [item["absolute_difference"] for group in differences.values()
             for item in group.values() if item["absolute_difference"] is not None],
            default=None),
        "checkpoint_tensor_hash_matches_recorded_formal_run": checkpoint_reference_match,
        "checkpoint_weights_file_hash_matches_recorded_formal_run": checkpoint_weights_match,
        "reproduced_within_tolerance": reproduced_ok,
        "discrepancies": discrepancies,
        "tolerance": tolerance,
    }
