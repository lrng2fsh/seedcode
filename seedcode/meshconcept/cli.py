"""CLI commands for MeshConcept: ``seedcode mesh ...``."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from seedcode.meshconcept.config import MeshConceptConfig
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS, build_primitive_datasets
from seedcode.meshconcept.datasets.expressions import generate_standard_suites
from seedcode.meshconcept.evaluator import evaluate_mesh_suite, evaluate_primitive_model
from seedcode.meshconcept.experiments.benchmark import (
    _build_datasets_and_suites, run_benchmark,
)
from seedcode.meshconcept.experiments.mesh_models import train_registered_mesh_models
from seedcode.meshconcept.experiments.protocol import (
    load_protocol, save_protocol, verify_protocol_fingerprints,
)
from seedcode.meshconcept.experiments.report import (
    compute_aggregate, render_report,
)
from seedcode.meshconcept.mesh import Mesh
from seedcode.meshconcept.persistence import verify_checkpoint
from seedcode.meshconcept.registry import JsonRegistryStore, ModelRegistry
from seedcode.core.runtime import get_device

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = ROOT / "configs" / "meshconcept" / "protocol_v1.json"


def _protocol_path(args: argparse.Namespace) -> Path:
    path = Path(getattr(args, "protocol", None) or DEFAULT_PROTOCOL_PATH)
    if not path.is_absolute() and not path.exists():
        candidate = ROOT / path
        if candidate.exists():
            path = candidate
    return path


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _effective_config(protocol, args: argparse.Namespace) -> MeshConceptConfig:
    if getattr(args, "config", None):
        config_path = Path(args.config)
        if not config_path.is_absolute() and not config_path.exists():
            config_path = ROOT / config_path
        config = MeshConceptConfig.load_json(config_path)
    else:
        config = protocol.run_config(device=args.device or "cpu", name=protocol.protocol_id)
    overrides: dict[str, Any] = {}
    if getattr(args, "device", None):
        overrides["device"] = args.device
    if getattr(args, "seeds", None):
        overrides["seeds"] = tuple(args.seeds)
    if getattr(args, "steps", None) is not None:
        overrides["steps"] = args.steps
    if getattr(args, "composition_steps", None) is not None:
        overrides["composition_steps"] = args.composition_steps
    if getattr(args, "batch_size", None) is not None:
        overrides["batch_size"] = args.batch_size
    if getattr(args, "name", None):
        overrides["name"] = args.name
    return replace(config, **overrides) if overrides else config


def cmd_mesh_init(args: argparse.Namespace) -> int:
    protocol = load_protocol(_protocol_path(args))
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        print(f"error: output directory is not empty: {output} (use --overwrite)",
              file=sys.stderr)
        return 1
    output.mkdir(parents=True, exist_ok=True)
    config = protocol.run_config(device=args.device or "cpu", name=protocol.protocol_id)
    config.save_json(output / "config.json")
    save_protocol(protocol, output / "protocol.json")
    _print_json({
        "workspace": str(output),
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "config": str(output / "config.json"),
        "protocol": str(output / "protocol.json"),
        "note": "Use `seedcode mesh benchmark --config <workspace>/config.json ...` or "
                "run the default formal benchmark without --config.",
    })
    return 0


def cmd_mesh_train(args: argparse.Namespace) -> int:
    protocol = load_protocol(_protocol_path(args))
    config = _effective_config(protocol, args)
    device = get_device(config.device)
    workspace = Path(args.output)
    workspace.mkdir(parents=True, exist_ok=True)
    datasets = build_primitive_datasets(
        config.dataset_seed,
        train_min=int(protocol.domain["train_min"]), train_max=int(protocol.domain["train_max"]),
        train_fraction=float(protocol.suite_counts["primitive_train_fraction"]),
        val_fraction=float(protocol.suite_counts["primitive_val_fraction"]),
        extrapolation_count=int(protocol.suite_counts["extrapolation_count_per_op"]),
        extrapolation_min=int(protocol.domain["extrapolation_min"]),
        extrapolation_max=int(protocol.domain["extrapolation_max"]),
    )
    summaries: dict[str, Any] = {}
    for seed in config.seeds:
        registry_path = workspace / f"registry_seed{seed}.json"
        seed_model_root = workspace / "models" / f"seed{seed}" / "mesh"
        if registry_path.exists() or seed_model_root.exists():
            if not args.overwrite:
                print(f"error: seed {seed} already has checkpoints in {workspace} "
                      "(use --overwrite)", file=sys.stderr)
                return 1
            if seed_model_root.exists():
                import shutil
                shutil.rmtree(seed_model_root)
            if registry_path.exists():
                registry_path.unlink()
        registry = ModelRegistry(JsonRegistryStore(registry_path))
        results = train_registered_mesh_models(
            workspace, registry, seed=seed, op_names=PRIMITIVE_OPS, datasets=datasets,
            config=config, device=device,
            checkpoint_prefix=f"models/seed{seed}/mesh")
        summaries[str(seed)] = {
            op: {
                "model_id": results[op]["model_id"],
                "version": results[op]["version"],
                "training_seed": results[op]["training_seed"],
                "checkpoint": results[op]["checkpoint_relative"],
                "manifest_sha256": results[op]["manifest_sha256"],
                "tensor_sha256": results[op]["tensor_sha256"],
                "test_exact_match": results[op]["evaluation"]["test"]["exact_match_accuracy"],
                "extrapolation_exact_match": results[op]["evaluation"]["extrapolation"][
                    "exact_match_accuracy"],
                "train_seconds": results[op]["training"]["train_seconds"],
            }
            for op in PRIMITIVE_OPS
        }
    summary = {
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "config": config.to_dict(),
        "resolved_device": str(device),
        "seeds": summaries,
    }
    (workspace / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _print_json({
        "workspace": str(workspace),
        "seeds": list(summaries),
        "summary": str(workspace / "train_summary.json"),
    })
    return 0


def cmd_mesh_evaluate(args: argparse.Namespace) -> int:
    protocol = load_protocol(_protocol_path(args))
    config = _effective_config(protocol, args)
    device = get_device(config.device)
    workspace = Path(args.workspace)
    seed = args.seed if args.seed is not None else config.seeds[0]
    registry_path = workspace / f"registry_seed{seed}.json"
    if not registry_path.exists():
        print(f"error: registry not found: {registry_path} (run `seedcode mesh train` first)",
              file=sys.stderr)
        return 1
    verify_protocol_fingerprints(protocol)
    datasets, suites = _build_datasets_and_suites(protocol)
    registry = ModelRegistry(JsonRegistryStore(registry_path))
    model_ids = {op: f"primitive.{op}" for op in PRIMITIVE_OPS}
    primitive: dict[str, Any] = {}
    for op_name in PRIMITIVE_OPS:
        model = registry.load(model_ids[op_name], device=device)
        primitive[op_name] = evaluate_primitive_model(model, datasets[op_name], device=device)
        registry.unload(model_ids[op_name])
    mesh = Mesh(registry, device=str(device))
    suite_results = {
        name: evaluate_mesh_suite(mesh, suite, model_ids, trace_examples=0)
        for name, suite in suites.items()
    }
    for result in suite_results.values():
        result.pop("example_traces", None)
    payload = {
        "seed": seed,
        "protocol_id": protocol.protocol_id,
        "protocol_sha256": protocol.protocol_sha256,
        "registry": registry.parameter_accounting(),
        "primitive": primitive,
        "suites": suite_results,
    }
    output = workspace / f"evaluation_seed{seed}.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    _print_json({
        "evaluation": str(output),
        "seed": seed,
        "primitive_test_exact_match": {
            op: primitive[op]["test"]["exact_match_accuracy"] for op in PRIMITIVE_OPS},
        "heldout_composition_exact_match": sum(
            suite_results[name]["metrics"]["exact_match_accuracy"]
            for name in ("comp_observed_combos", "comp_unseen_combos", "comp_unseen_structures")
        ) / 3.0,
    })
    return 0


def cmd_mesh_benchmark(args: argparse.Namespace) -> int:
    protocol = load_protocol(_protocol_path(args))
    config = _effective_config(protocol, args)
    try:
        result = run_benchmark(
            args.output, config=config, protocol=protocol,
            overwrite=bool(args.overwrite), progress=_progress)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print_json({
        "output_dir": result["output_dir"],
        "formal_protocol_run": result["formal_protocol_run"],
        "protocol_sha256": result["protocol_sha256"],
        "recommendation": result["decision"]["recommendation"],
        "reasons": result["decision"].get("reasons", []),
        "report": str(Path(result["output_dir"]) / "report.md"),
        "metrics": str(Path(result["output_dir"]) / "metrics.json"),
    })
    return 0


def cmd_mesh_inspect(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace)
    if not workspace.exists():
        print(f"error: workspace not found: {workspace}", file=sys.stderr)
        return 1
    output: dict[str, Any] = {"workspace": str(workspace)}
    if args.seed is not None:
        registry_path = workspace / f"registry_seed{args.seed}.json"
        if not registry_path.exists():
            print(f"error: registry not found: {registry_path}", file=sys.stderr)
            return 1
        registry = ModelRegistry(JsonRegistryStore(registry_path))
        models = []
        for record in registry.list_models():
            checkpoint_path = Path(record.checkpoint)
            if not checkpoint_path.is_absolute():
                checkpoint_path = registry_path.parent / checkpoint_path
            verification = "missing"
            if checkpoint_path.exists():
                try:
                    verify_checkpoint(checkpoint_path, verify_tensors=bool(args.verify))
                    verification = "verified"
                except Exception as exc:  # pragma: no cover - diagnostic path
                    verification = f"failed: {exc}"
            models.append({
                "model_id": record.model_id,
                "version": record.version,
                "capabilities": record.capabilities,
                "capability_source": record.capability_source,
                "param_count": record.param_count,
                "status": record.status,
                "lifecycle_active": record.is_active,
                "input_schema": record.input_contract.schema_id,
                "input_arity": record.input_contract.arity,
                "checkpoint": record.checkpoint,
                "checkpoint_verification": verification,
                "manifest_sha256": record.checkpoint_sha256,
                "tensor_sha256": record.tensor_sha256,
                "training_steps": record.metadata.get("training_steps"),
                "seed": record.seed,
            })
        output["seed"] = args.seed
        output["parameter_accounting"] = registry.parameter_accounting()
        output["models"] = models
    else:
        files = sorted(str(path.relative_to(workspace)).replace("\\", "/")
                       for path in workspace.glob("*") if path.is_file())
        output["files"] = files
        metrics_path = workspace / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            output["formal_protocol_run"] = metrics.get("formal_protocol_run")
            output["recommendation"] = metrics.get("decision", {}).get("recommendation")
            output["protocol_sha256"] = metrics.get("protocol_sha256")
        registries = sorted(workspace.glob("registry*_seed*.json"))
        output["registries"] = [path.name for path in registries]
    _print_json(output)
    return 0


def cmd_mesh_report(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace)
    metrics_path = workspace / "metrics.json"
    if not metrics_path.exists():
        print(f"error: metrics.json not found in {workspace}", file=sys.stderr)
        return 1
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    protocol = load_protocol(workspace / "protocol.json")
    config = MeshConceptConfig.from_dict(metrics["config"])
    environment = json.loads((workspace / "environment.json").read_text(encoding="utf-8"))
    dataset_manifest = json.loads(
        (workspace / "dataset_manifest.json").read_text(encoding="utf-8"))
    seed_results = {int(seed): payload for seed, payload in metrics["per_seed"].items()}
    aggregate = compute_aggregate(
        seed_results, protocol, config,
        formal_protocol_run=bool(metrics.get("formal_protocol_run")),
        mismatches=metrics.get("protocol_mismatches", []),
        symbolic_summary=metrics.get("symbolic_reference"))
    report = render_report(protocol, config, aggregate, seed_results, environment,
                           dataset_manifest, metrics.get("symbolic_reference"))
    output = Path(args.output) if args.output else workspace / "report.md"
    output.write_text(report, encoding="utf-8")
    _print_json({
        "report": str(output),
        "recommendation": aggregate["decision"]["recommendation"],
        "protocol_compliant": aggregate["decision"]["protocol_compliant"],
        "all_criteria_satisfied": aggregate["criteria"]["all_criteria_satisfied"],
    })
    return 0


def add_mesh_commands(subparsers) -> None:
    """Register the nested ``mesh`` subcommands on an argparse subparsers object."""
    p_mesh = subparsers.add_parser(
        "mesh", help="MeshConcept: independent micro-models, Phase 1 (M0-M2 + retention)")
    mesh_sub = p_mesh.add_subparsers(dest="mesh_command")

    def common(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--protocol", default=None,
                            help="Frozen protocol JSON (default configs/meshconcept/protocol_v1.json)")
        parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)

    p_init = mesh_sub.add_parser("init", help="Initialize a MeshConcept workspace")
    common(p_init)
    p_init.add_argument("--output", required=True)
    p_init.add_argument("--overwrite", action="store_true")

    p_train = mesh_sub.add_parser("train", help="Train independent micro-models for primitives")
    common(p_train)
    p_train.add_argument("--output", required=True, help="Workspace/output directory")
    p_train.add_argument("--config", default=None, help="Optional MeshConceptConfig JSON")
    p_train.add_argument("--seeds", type=int, nargs="+", default=None)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--name", default=None)
    p_train.add_argument("--overwrite", action="store_true")

    p_eval = mesh_sub.add_parser("evaluate", help="Evaluate trained micro-models on M0-M2 suites")
    common(p_eval)
    p_eval.add_argument("--workspace", required=True)
    p_eval.add_argument("--config", default=None)
    p_eval.add_argument("--seed", type=int, default=None)
    p_eval.add_argument("--seeds", type=int, nargs="+", default=None)
    p_eval.add_argument("--steps", type=int, default=None)
    p_eval.add_argument("--name", default=None)

    p_bench = mesh_sub.add_parser("benchmark", help="Run the controlled Phase 1 benchmark")
    common(p_bench)
    p_bench.add_argument("--output", required=True)
    p_bench.add_argument("--config", default=None,
                         help="Optional MeshConceptConfig JSON (for example smoke.json)")
    p_bench.add_argument("--seeds", type=int, nargs="+", default=None)
    p_bench.add_argument("--steps", type=int, default=None)
    p_bench.add_argument("--composition-steps", type=int, default=None)
    p_bench.add_argument("--batch-size", type=int, default=None)
    p_bench.add_argument("--name", default=None)
    p_bench.add_argument("--overwrite", action="store_true")

    p_inspect = mesh_sub.add_parser("inspect", help="Inspect registry metadata and checkpoints")
    p_inspect.add_argument("--workspace", required=True)
    p_inspect.add_argument("--seed", type=int, default=None)
    p_inspect.add_argument("--verify", action="store_true",
                           help="Also verify tensor hashes (slower)")

    p_report = mesh_sub.add_parser("report", help="Regenerate report.md from recorded metrics")
    p_report.add_argument("--workspace", required=True)
    p_report.add_argument("--output", default=None)


def run_mesh_cli(args: argparse.Namespace) -> int:
    handlers = {
        "init": cmd_mesh_init,
        "train": cmd_mesh_train,
        "evaluate": cmd_mesh_evaluate,
        "benchmark": cmd_mesh_benchmark,
        "inspect": cmd_mesh_inspect,
        "report": cmd_mesh_report,
    }
    command = getattr(args, "mesh_command", None)
    if command not in handlers:
        print("usage: seedcode mesh {init,train,evaluate,benchmark,inspect,report} ...",
              file=sys.stderr)
        return 2
    return int(handlers[command](args) or 0)
