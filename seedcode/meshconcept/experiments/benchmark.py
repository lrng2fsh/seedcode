"""Phase 1 controlled benchmark orchestration and artifact generation."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.baselines.monolithic import build_dense_baseline
from seedcode.meshconcept.baselines.symbolic import SymbolicBaseline
from seedcode.meshconcept.baselines.training import (
    evaluate_dense_primitive_model, evaluate_dense_suite, measure_dense_latency_ms,
    train_dense_composition_stage, train_dense_primitive_stage,
)
from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, build_primitive_datasets, op_spec, primitive_target,
)
from seedcode.meshconcept.datasets.expressions import (
    generate_standard_suites, suites_manifest,
)
from seedcode.meshconcept.evaluator import (
    evaluate_mesh_suite, evaluate_primitive_model, measure_model_latency_ms,
)
from seedcode.meshconcept.experiments.mesh_models import (
    directory_size_bytes, mesh_training_seed, train_registered_mesh_models,
)
from seedcode.meshconcept.experiments.protocol import (
    MeshProtocol, protocol_mismatches, verify_protocol_fingerprints,
)
from seedcode.meshconcept.experiments.report import (
    compute_aggregate, render_report, summarize_arm, write_results_csv,
)
from seedcode.meshconcept.experiments.retention import run_retention_seed
from seedcode.meshconcept.mesh import Mesh
from seedcode.meshconcept.model import build_micro_model
from seedcode.meshconcept.persistence import (
    load_dense_checkpoint_state, save_dense_checkpoint, state_dict_sha256,
)
from seedcode.meshconcept.registry import JsonRegistryStore, ModelRegistry
from seedcode.meshconcept.trainer import MicroModelTrainer
from seedcode.core.runtime import get_device

METRICS_SCHEMA_VERSION = "meshconcept-metrics-v1"
ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Environment / resources
# ---------------------------------------------------------------------------

def _git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"git_commit": "unknown", "git_branch": "unknown", "git_dirty": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=5)
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=5)
        if branch.returncode == 0:
            info["git_branch"] = branch.stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=5)
        if status.returncode == 0:
            info["git_dirty"] = bool(status.stdout.strip())
    except Exception:
        pass
    return info


def _package_version(name: str) -> str | None:
    try:
        import importlib.metadata
        return importlib.metadata.version(name)
    except Exception:
        return None


def collect_environment(device: torch.device) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "resolved_device": str(device),
        "numpy_version": np.__version__,
        "safetensors_version": _package_version("safetensors"),
        "psutil_version": _package_version("psutil"),
        "working_directory": str(Path.cwd()),
        **_git_info(),
    }
    return env


class _ResourceMonitor:
    """Tracks wall time, peak process RSS and (when CUDA) peak GPU memory."""

    def __init__(self, device: torch.device):
        self.device = device
        self._process = None
        try:
            import psutil
            self._process = psutil.Process()
        except Exception:
            self._process = None
        self._peak_rss = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0

    def _rss_bytes(self) -> int:
        if self._process is None:
            return 0
        try:
            return int(self._process.memory_info().rss)
        except Exception:
            return 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            self._peak_rss = max(self._peak_rss, self._rss_bytes())
            self._stop.wait(0.05)

    def start(self) -> None:
        self._start = time.perf_counter()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_rss = self._rss_bytes()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        wall = time.perf_counter() - self._start
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._peak_rss = max(self._peak_rss, self._rss_bytes())
        result: dict[str, Any] = {
            "wall_seconds": float(wall),
            "peak_cpu_memory_mb": self._peak_rss / (1024.0 * 1024.0) if self._peak_rss else None,
            "peak_gpu_memory_allocated_mb": None,
            "peak_gpu_memory_reserved_mb": None,
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            result["peak_gpu_memory_allocated_mb"] = (
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))
            result["peak_gpu_memory_reserved_mb"] = (
                torch.cuda.max_memory_reserved(self.device) / (1024.0 * 1024.0))
        return result


# ---------------------------------------------------------------------------
# Dataset and suite manifests
# ---------------------------------------------------------------------------

def _build_datasets_and_suites(protocol: MeshProtocol):
    domain = protocol.domain
    counts = protocol.suite_counts
    datasets = build_primitive_datasets(
        protocol.dataset_seed,
        train_min=int(domain["train_min"]), train_max=int(domain["train_max"]),
        train_fraction=float(counts["primitive_train_fraction"]),
        val_fraction=float(counts["primitive_val_fraction"]),
        extrapolation_count=int(counts["extrapolation_count_per_op"]),
        extrapolation_min=int(domain["extrapolation_min"]),
        extrapolation_max=int(domain["extrapolation_max"]),
    )
    suites = generate_standard_suites(
        suite_seed=protocol.suite_seed,
        comp_suite_count=int(counts["comp_suite_count"]),
        depth_suite_count=int(counts["depth_suite_count"]),
        retention_suite_count=int(counts["retention_suite_count"]),
        m1_suite_count=int(counts["m1_suite_count"]),
        m1_diamond_count=int(counts["m1_diamond_count"]),
        train_min=int(domain["train_min"]), train_max=int(domain["train_max"]),
        extrapolation_min=int(domain["extrapolation_min"]),
        extrapolation_max=int(domain["extrapolation_max"]),
        min_abs_denominator=float(domain["min_abs_denominator"]),
    )
    return datasets, suites


def _build_dataset_manifest(protocol: MeshProtocol, datasets, suites,
                            suites_verified: Mapping[str, Any]) -> dict[str, Any]:
    symbolic = SymbolicBaseline()
    primitive_entries: dict[str, Any] = {}
    primitive_verified: dict[str, bool] = {}
    for op_name in PRIMITIVE_OPS:
        dataset = datasets[op_name]
        split_checks = {}
        for split_name in ("train", "val", "test", "extrapolation"):
            split = getattr(dataset, split_name)
            check = symbolic.evaluate_primitive_split(op_name, split)
            split_checks[split_name] = bool(check["verifies_dataset_targets"])
        primitive_verified[op_name] = all(split_checks.values())
        primitive_entries[op_name] = {
            "fingerprint": dataset.fingerprint,
            "splits": {
                "train": {"size": len(dataset.train), "fingerprint": dataset.train.fingerprint},
                "val": {"size": len(dataset.val), "fingerprint": dataset.val.fingerprint},
                "test": {"size": len(dataset.test), "fingerprint": dataset.test.fingerprint},
                "extrapolation": {
                    "size": len(dataset.extrapolation),
                    "fingerprint": dataset.extrapolation.fingerprint},
            },
            "targets_verified_by_symbolic": split_checks,
        }
    if not all(primitive_verified.values()):
        raise RuntimeError("symbolic verification of primitive dataset targets failed")
    suite_entries = suites_manifest(suites)
    suite_match = {name: float(fraction) for name, fraction in suites_verified.items()}
    if not suite_match or min(suite_match.values()) < 1.0:
        raise RuntimeError("symbolic verification of expression suite targets failed")
    return {
        "schema_version": "meshconcept-dataset-manifest-v1",
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "dataset_seed": protocol.dataset_seed,
        "suite_seed": protocol.suite_seed,
        "domain": dict(protocol.domain),
        "primitives": primitive_entries,
        "suites": suite_entries,
        "dataset_fingerprints": dict(protocol.dataset_fingerprints),
        "suite_fingerprints": dict(protocol.suite_fingerprints),
        "symbolic_verification": {
            "primitive_targets_all_verified": True,
            "suite_match_fractions": suite_match,
            "min_suite_match_fraction": float(min(suite_match.values())),
        },
    }


# ---------------------------------------------------------------------------
# Arm evaluation helpers
# ---------------------------------------------------------------------------

def _stage_summary(stages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "total_steps": int(sum(int(stage.get("steps", 0)) for stage in stages)),
        "examples_seen": int(sum(int(stage.get("examples_seen", 0)) for stage in stages)),
        "train_seconds": float(sum(float(stage.get("train_seconds", 0.0)) for stage in stages)),
        "estimated_training_flops": float(
            sum(float(stage.get("estimated_training_flops", 0.0)) for stage in stages)),
    }


def _strip_traces(suite_results: dict[str, Any]) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    for result in suite_results.values():
        traces.extend(result.pop("example_traces", []) or [])
    return traces


def _run_mesh_arm(seed: int, datasets, suites, config: MeshConceptConfig,
                  device: torch.device, output_dir: Path, protocol: MeshProtocol,
                  progress) -> tuple[dict[str, Any], dict[str, Any]]:
    registry = ModelRegistry(
        JsonRegistryStore(output_dir / f"registry_seed{seed}.json"))
    train_config = config.training_config()
    prefix = f"models/seed{seed}/mesh"
    progress(f"[seed {seed}] training 10 independent micro-models...")
    training_results = train_registered_mesh_models(
        output_dir, registry, seed=seed, op_names=PRIMITIVE_OPS, datasets=datasets,
        config=config, device=device, checkpoint_prefix=prefix)
    model_ids = {op: f"primitive.{op}" for op in PRIMITIVE_OPS}
    primitive: dict[str, Any] = {}
    latency_by_op: dict[str, Any] = {}
    checkpoint_hashes: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        result = training_results[op_name]
        primitive[op_name] = result["evaluation"]
        model = registry.load(model_ids[op_name], device=device)
        latency_by_op[op_name] = measure_model_latency_ms(
            model, datasets[op_name].test.x, device=device)
        registry.unload(model_ids[op_name])
        checkpoint_hashes[op_name] = {
            "checkpoint_relative": result["checkpoint_relative"],
            "manifest_sha256": result["manifest_sha256"],
            "tensor_sha256": result["tensor_sha256"],
            "weights_sha256": result["weights_sha256"],
            "param_count": int(result["manifest"]["param_count"]),
            "checkpoint_size_bytes": int(result["checkpoint_size_bytes"]),
            "checkpoint_load_ms": float(result["checkpoint_load_ms"]),
        }
    registry_accounting_after_primitive = registry.parameter_accounting()

    progress(f"[seed {seed}] evaluating MeshConcept suites with oracle routing...")
    mesh = Mesh(registry, device=str(device))
    suite_results: dict[str, Any] = {}
    first_suite_newly_loaded: list[str] | None = None
    for suite_name, suite in suites.items():
        trace_examples = 2 if suite.category == "m1" else 0
        result = evaluate_mesh_suite(
            mesh, suite, model_ids, trace_examples=trace_examples,
            trace_id_prefix=f"seed{seed}:")
        if first_suite_newly_loaded is None:
            templates = result.get("per_template", [])
            loaded: set[str] = set()
            for template in templates:
                loaded.update(template.get("info", {}).get("newly_loaded_model_ids", []))
            first_suite_newly_loaded = sorted(loaded)
        suite_results[suite_name] = result
    traces = _strip_traces(suite_results)
    trace_filename = f"execution_traces/seed{seed}_m1.json"
    trace_payload = {
        "schema_version": "meshconcept-execution-traces-v1",
        "seed": seed,
        "kind": "m1_communication_traces",
        "description": "Single-sample M1 executions with intermediate values, "
                       "ConceptMessage payloads, activated models and latency.",
        "traces": traces,
    }
    (output_dir / trace_filename).write_text(
        json.dumps(trace_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    stages = [training_results[op]["training"] for op in PRIMITIVE_OPS]
    training_summary = _stage_summary(stages)
    training_summary["mesh_models"] = {op: training_results[op]["training"]
                                       for op in PRIMITIVE_OPS}
    total_params = sum(checkpoint_hashes[op]["param_count"] for op in PRIMITIVE_OPS)
    active_per_call = int(checkpoint_hashes["add"]["param_count"])
    if total_params != registry.total_parameter_count():
        raise RuntimeError("mesh parameter accounting mismatch")
    latency_summary = {
        "mean_primitive_ms_per_sample": float(np.mean(
            [latency_by_op[op]["latency_ms_per_sample"] for op in PRIMITIVE_OPS])),
        "mean_suite_ms_per_sample": float(np.mean(
            [result["latency_ms_per_sample"] for result in suite_results.values()])),
        "primitive": latency_by_op,
    }
    arm_result: dict[str, Any] = {
        "arm": "mesh",
        "kind": "mesh",
        "model_ids": model_ids,
        "total_parameters": int(total_params),
        "active_parameters_per_call": active_per_call,
        "checkpoint_size_bytes_total": int(sum(
            item["checkpoint_size_bytes"] for item in checkpoint_hashes.values())),
        "checkpoint_load_ms_mean": float(np.mean(
            [item["checkpoint_load_ms"] for item in checkpoint_hashes.values()])),
        "checkpoint_hashes": checkpoint_hashes,
        "training": training_summary,
        "primitive": primitive,
        "suites": suite_results,
        "latency": latency_summary,
        "registry_accounting_after_primitive_eval": registry_accounting_after_primitive,
        "registry_accounting_after_suites": registry.parameter_accounting(),
        "sparse_activation_evidence": {
            "first_suite": next(iter(suites)),
            "newly_loaded_model_ids": first_suite_newly_loaded or [],
            "total_registered_models": len(PRIMITIVE_OPS),
            "note": "Executor lazy-loads only models referenced by the executed graph.",
        },
        "training_seeds": {op: training_results[op]["training_seed"]
                           for op in PRIMITIVE_OPS},
        "checkpoint_manifest_fields": {
            op: {"metadata": training_results[op]["manifest"]["metadata"],
                 "capabilities": training_results[op]["manifest"]["capabilities"],
                 "capability_source": training_results[op]["manifest"]["capability_source"],
                 "version": training_results[op]["manifest"]["version"]}
            for op in PRIMITIVE_OPS},
    }
    trace_info = {"file": trace_filename, "traces": len(traces)}
    return arm_result, trace_info


def _evaluate_dense_bundle(model, datasets, suites, device: torch.device) -> dict[str, Any]:
    primitive = evaluate_dense_primitive_model(model, datasets, device=device)
    latency_by_op = {
        op_name: measure_dense_latency_ms(model, op_name, datasets[op_name].test.x,
                                          device=device)
        for op_name in PRIMITIVE_OPS
    }
    suite_results = {name: evaluate_dense_suite(model, suite, device=device)
                     for name, suite in suites.items()}
    _strip_traces(suite_results)
    latency_summary = {
        "mean_primitive_ms_per_sample": float(np.mean(
            [latency_by_op[op]["latency_ms_per_sample"] for op in PRIMITIVE_OPS])),
        "mean_suite_ms_per_sample": float(np.mean(
            [result["latency_ms_per_sample"] for result in suite_results.values()])),
        "primitive": latency_by_op,
    }
    return {"primitive": primitive, "suites": suite_results, "latency": latency_summary}


def _check_protocol_baseline_architecture(protocol: MeshProtocol, kind: str,
                                          model) -> None:
    expected = protocol.baselines.get(kind)
    actual = model.architecture_dict()
    if expected != actual:
        raise RuntimeError(
            f"dense baseline architecture for {kind!r} differs from the protocol: "
            f"expected {expected}, got {actual}")


def _run_dense_arm(seed: int, kind: str, base_name: str, arm_final_name: str, *,
                   datasets, suites, config: MeshConceptConfig, device: torch.device,
                   output_dir: Path, protocol: MeshProtocol,
                   steps_multiplier: int, include_no_composition: bool,
                   progress) -> dict[str, dict[str, Any]]:
    train_config = config.training_config()
    model = build_dense_baseline(kind, seed=seed, device=device)
    _check_protocol_baseline_architecture(protocol, kind, model)
    domain = protocol.domain
    results: dict[str, dict[str, Any]] = {}
    architecture = model.architecture_dict()
    param_count = int(model.param_count())
    active_per_call = int(model.active_parameter_count_per_call())

    progress(f"[seed {seed}] training {base_name} primitives "
             f"({config.steps * steps_multiplier} steps)...")
    stage1 = train_dense_primitive_stage(
        model, datasets, op_names=PRIMITIVE_OPS, train_config=train_config, seed=seed,
        device=device, steps=config.steps * steps_multiplier, rng_salt=0)

    if include_no_composition:
        arm_name = f"{base_name}_no_composition"
        checkpoint_rel = f"models/seed{seed}/{arm_name}/v1"
        checkpoint_dir = output_dir / checkpoint_rel
        manifest = save_dense_checkpoint(
            model, checkpoint_dir, model_id=f"{arm_name}.seed{seed}",
            architecture=architecture, seed=seed, training_history=stage1["history"],
            metadata={"stage": "primitive_only", "arm": arm_name},
            tags=["meshconcept", "phase1", "baseline", kind, arm_name])
        load_start = time.perf_counter()
        _, verified = load_dense_checkpoint_state(checkpoint_dir)
        load_ms = (time.perf_counter() - load_start) * 1000.0
        assert verified["manifest_sha256"] == manifest["manifest_sha256"]
        bundle = _evaluate_dense_bundle(model, datasets, suites, device)
        training_summary = _stage_summary([stage1])
        training_summary["stages"] = {"primitives": stage1}
        results[arm_name] = {
            "arm": arm_name,
            "kind": kind,
            "architecture": architecture,
            "total_parameters": param_count,
            "active_parameters_per_call": active_per_call,
            "checkpoint_size_bytes_total": directory_size_bytes(checkpoint_dir),
            "checkpoint_load_ms_mean": load_ms,
            "checkpoint_hashes": {"final": {
                "checkpoint_relative": checkpoint_rel,
                "manifest_sha256": manifest["manifest_sha256"],
                "tensor_sha256": manifest["tensor_sha256"],
                "weights_sha256": manifest["weights_sha256"],
            }},
            "training": training_summary,
            **bundle,
        }

    progress(f"[seed {seed}] composition fine-tuning {arm_final_name} "
             f"({config.composition_steps * steps_multiplier} steps)...")
    stage2 = train_dense_composition_stage(
        model, train_config=train_config, seed=seed, device=device,
        steps=config.composition_steps * steps_multiplier,
        train_min=int(domain["train_min"]), train_max=int(domain["train_max"]),
        min_abs_denominator=float(domain["min_abs_denominator"]), rng_salt=1)
    checkpoint_rel = f"models/seed{seed}/{arm_final_name}/v1"
    checkpoint_dir = output_dir / checkpoint_rel
    manifest = save_dense_checkpoint(
        model, checkpoint_dir, model_id=f"{arm_final_name}.seed{seed}",
        architecture=architecture, seed=seed, training_history=stage2["history"],
        metadata={"stage": "after_composition", "arm": arm_final_name,
                  "steps_multiplier": steps_multiplier,
                  "primitive_state_sha256": stage1["state_sha256"]},
        tags=["meshconcept", "phase1", "baseline", kind, arm_final_name])
    load_start = time.perf_counter()
    _, verified = load_dense_checkpoint_state(checkpoint_dir)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    assert verified["manifest_sha256"] == manifest["manifest_sha256"]
    bundle = _evaluate_dense_bundle(model, datasets, suites, device)
    training_summary = _stage_summary([stage1, stage2])
    training_summary["stages"] = {"primitives": stage1, "composition": stage2}
    results[arm_final_name] = {
        "arm": arm_final_name,
        "kind": kind,
        "architecture": architecture,
        "total_parameters": param_count,
        "active_parameters_per_call": active_per_call,
        "checkpoint_size_bytes_total": directory_size_bytes(checkpoint_dir),
        "checkpoint_load_ms_mean": load_ms,
        "checkpoint_hashes": {"final": {
            "checkpoint_relative": checkpoint_rel,
            "manifest_sha256": manifest["manifest_sha256"],
            "tensor_sha256": manifest["tensor_sha256"],
            "weights_sha256": manifest["weights_sha256"],
        }},
        "training": training_summary,
        "primitive_before_composition_state_sha256": stage1["state_sha256"],
        "final_state_sha256": stage2["state_sha256"],
        "composition_training_changed_weights": bool(
            stage1["state_sha256"] != stage2["state_sha256"]),
        **bundle,
    }
    return results


def _build_symbolic_reference(datasets, suites, protocol: MeshProtocol) -> dict[str, Any]:
    symbolic = SymbolicBaseline()
    primitive: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        dataset = datasets[op_name]
        train = symbolic.evaluate_primitive_split(op_name, dataset.train)
        val = symbolic.evaluate_primitive_split(op_name, dataset.val)
        test = symbolic.evaluate_primitive_split(op_name, dataset.test)
        extrap = symbolic.evaluate_primitive_split(op_name, dataset.extrapolation)
        primitive[op_name] = {
            "op": op_name,
            "dataset_fingerprint": dataset.fingerprint,
            "train": train, "validation": val, "test": test, "extrapolation": extrap,
            "generalization_gap": test["exact_match_accuracy"] - extrap["exact_match_accuracy"],
            "num_activations": 0,
        }
    suite_results = {
        name: symbolic.evaluate_suite(
            suite, min_abs_denominator=float(protocol.domain["min_abs_denominator"]))
        for name, suite in suites.items()
    }
    latency_summary = {
        "mean_primitive_ms_per_sample": 0.0,
        "mean_suite_ms_per_sample": float(np.mean(
            [result["latency_ms_per_sample"] for result in suite_results.values()])),
    }
    return {
        "arm": "symbolic",
        "kind": "symbolic",
        "learned": False,
        "total_parameters": 0,
        "active_parameters_per_call": 0,
        "checkpoint_size_bytes_total": 0,
        "checkpoint_load_ms_mean": 0.0,
        "training": {"total_steps": 0, "examples_seen": 0, "train_seconds": 0.0,
                     "estimated_training_flops": 0.0},
        "primitive": primitive,
        "suites": suite_results,
        "latency": latency_summary,
    }


# ---------------------------------------------------------------------------
# Public benchmark entry point
# ---------------------------------------------------------------------------

def _prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    resolved = output_dir.resolve()
    if resolved in (Path.cwd().resolve(), Path.home().resolve(), resolved.parent):
        raise ValueError(f"refusing to use unsafe output directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"output directory is not empty: {output_dir} (pass overwrite=True / "
                "--overwrite to replace it)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "execution_traces").mkdir(parents=True, exist_ok=True)


def run_benchmark(
    output_dir: str | Path,
    *,
    config: MeshConceptConfig,
    protocol: MeshProtocol,
    overwrite: bool = False,
    progress: callable | None = None,
) -> dict[str, Any]:
    """Run the complete Phase 1 benchmark and write all required artifacts."""
    progress = progress or (lambda message: None)
    output_dir = Path(output_dir)
    # Resolve device first: an explicit CUDA request on a CPU-only machine errors clearly.
    device = get_device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    _prepare_output_dir(output_dir, overwrite)

    progress("verifying frozen protocol fingerprints and generating datasets...")
    verify_protocol_fingerprints(protocol)
    mismatches = protocol_mismatches(protocol, config)
    formal_protocol_run = not mismatches
    datasets, suites = _build_datasets_and_suites(protocol)
    symbolic = SymbolicBaseline()
    suites_verified = {
        name: symbolic.evaluate_expression_targets(
            suite, min_abs_denominator=float(protocol.domain["min_abs_denominator"]))
        for name, suite in suites.items()
    }
    dataset_manifest = _build_dataset_manifest(protocol, datasets, suites, suites_verified)

    environment = collect_environment(device)
    (output_dir / "config.json").write_text(
        json.dumps({
            "config": config.to_dict(),
            "resolved_device": str(device),
            "formal_protocol_run": formal_protocol_run,
            "protocol_mismatches": mismatches,
        }, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    (output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")

    monitor = _ResourceMonitor(device)
    monitor.start()
    seed_results: dict[int, dict[str, Any]] = {}
    trace_files: list[str] = []
    try:
        for seed in config.seeds:
            progress(f"=== seed {seed} ===")
            arms: dict[str, Any] = {}
            mesh_arm, trace_info = _run_mesh_arm(
                seed, datasets, suites, config, device, output_dir, protocol, progress)
            arms["mesh"] = mesh_arm
            trace_files.append(trace_info["file"])

            monolithic = _run_dense_arm(
                seed, "monolithic", "monolithic", "monolithic", datasets=datasets,
                suites=suites, config=config, device=device, output_dir=output_dir,
                protocol=protocol, steps_multiplier=1, include_no_composition=True,
                progress=progress)
            arms.update(monolithic)
            modular = _run_dense_arm(
                seed, "modular", "modular", "modular", datasets=datasets, suites=suites,
                config=config, device=device, output_dir=output_dir, protocol=protocol,
                steps_multiplier=1, include_no_composition=True, progress=progress)
            arms.update(modular)
            arms["monolithic_matched_examples"] = _run_dense_arm(
                seed, "monolithic", "monolithic_matched_examples",
                "monolithic_matched_examples", datasets=datasets, suites=suites,
                config=config, device=device, output_dir=output_dir, protocol=protocol,
                steps_multiplier=config.matched_examples_multiplier,
                include_no_composition=False,
                progress=progress)["monolithic_matched_examples"]
            arms["modular_matched_examples"] = _run_dense_arm(
                seed, "modular", "modular_matched_examples",
                "modular_matched_examples", datasets=datasets, suites=suites,
                config=config, device=device, output_dir=output_dir, protocol=protocol,
                steps_multiplier=config.matched_examples_multiplier,
                include_no_composition=False,
                progress=progress)["modular_matched_examples"]

            progress(f"[seed {seed}] retention experiment (5 old + 5 new capabilities)...")
            retention = run_retention_seed(
                output_dir, seed=seed, datasets=datasets, suites=suites,
                config=config, device=device)

            reproducibility: dict[str, Any] = {}
            if seed == 42:
                progress("[seed 42] reproducibility retrain check for add micro-model...")
                retrain_seed = mesh_training_seed(42, "add")
                retrain_model = build_micro_model(config.architecture, seed=retrain_seed)
                trainer = MicroModelTrainer(retrain_model, config.training_config(),
                                            device=device, seed=retrain_seed)
                trainer.train(datasets["add"].train.x, datasets["add"].train.y,
                              datasets["add"].val.x, datasets["add"].val.y)
                retrained_hash = state_dict_sha256(retrain_model.state_dict())
                original_hash = arms["mesh"]["checkpoint_hashes"]["add"]["tensor_sha256"]
                reproducibility = {
                    "mesh_add_retrain_state_hash_match": bool(retrained_hash == original_hash),
                    "retrained_state_sha256": retrained_hash,
                    "original_state_sha256": original_hash,
                }
            seed_results[int(seed)] = {
                "seed": int(seed),
                "arms": arms,
                "retention": retention,
                "reproducibility": reproducibility,
            }
            progress(f"[seed {seed}] done.")
    finally:
        resources = monitor.stop()

    environment["resources"] = resources
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dataset_manifest["trace_files"] = trace_files
    (output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")

    progress("building symbolic reference and aggregating results...")
    symbolic_full = _build_symbolic_reference(datasets, suites, protocol)
    symbolic_summary = summarize_arm(symbolic_full)
    aggregate = compute_aggregate(
        seed_results, protocol, config, formal_protocol_run=formal_protocol_run,
        mismatches=mismatches, symbolic_summary=symbolic_summary)
    metrics = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "formal_protocol_run": formal_protocol_run,
        "protocol_mismatches": mismatches,
        "config": config.to_dict(),
        "resolved_device": str(device),
        "resources": resources,
        **aggregate,
        "per_seed": {str(seed): seed_results[seed] for seed in sorted(seed_results)},
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    write_results_csv(output_dir / "results.csv", aggregate, seed_results)
    report = render_report(protocol, config, aggregate, seed_results, environment,
                           dataset_manifest, symbolic_summary)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "formal_protocol_run": formal_protocol_run,
        "protocol_sha256": protocol.protocol_sha256,
        "decision": aggregate["decision"],
        "criteria": aggregate["criteria"],
        "resources": resources,
        "artifacts": [
            "config.json", "environment.json", "dataset_manifest.json", "protocol.json",
            "metrics.json", "results.csv", "report.md", "models/", "execution_traces/",
        ],
    }
