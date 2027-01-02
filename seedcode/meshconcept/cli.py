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

    # M2.1 research commands
    p_diag = mesh_sub.add_parser("diagnose", help="M2.1 Stage B primitive failure diagnostics")
    p_diag.add_argument("--workspace", default="outputs/meshconcept/m21")
    p_diag.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_diag.add_argument("--smoke", action="store_true")

    p_rep = mesh_sub.add_parser("representation-sweep", help="M2.1 representation screening/confirmation")
    p_rep.add_argument("--workspace", default="outputs/meshconcept/m21")
    p_rep.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_rep.add_argument("--protocol", default=None)
    p_rep.add_argument("--confirm", action="store_true")
    p_rep.add_argument("--smoke", action="store_true")

    p_cap = mesh_sub.add_parser("capacity-sweep", help="M2.1 capacity/layer/activation/loss sweep")
    p_cap.add_argument("--workspace", default="outputs/meshconcept/m21")
    p_cap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_cap.add_argument("--representation", default="C2")
    p_cap.add_argument("--protocol", default=None)
    p_cap.add_argument("--confirm", action="store_true")
    p_cap.add_argument("--smoke", action="store_true")

    p_prop = mesh_sub.add_parser("propagation-test", help="M2.1 Stage F error propagation diagnostics")
    p_prop.add_argument("--workspace", default="outputs/meshconcept/m21")
    p_prop.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_prop.add_argument("--protocol", default=None)
    p_prop.add_argument("--smoke", action="store_true")

    p_concept = mesh_sub.add_parser("concept-test", help="M2.1 Stage G concept prediction experiment")
    p_concept.add_argument("--workspace", default="outputs/meshconcept/m21")
    p_concept.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_concept.add_argument("--protocol", default=None)
    p_concept.add_argument("--smoke", action="store_true")

    def add_research_parser(name: str, help_text: str, require_stage: bool) -> None:
        parser = mesh_sub.add_parser(name, help=help_text)
        parser.add_argument("--output", "--workspace", dest="workspace",
                            default="outputs/meshconcept/m21",
                            help="Output workspace (alias: --workspace)")
        parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
        parser.add_argument("--max-hours", type=float, default=8.0)
        parser.add_argument("--protocol", default=None,
                            help="Frozen M2.1 protocol (default configs/meshconcept/m21_protocol_v1.json)")
        parser.add_argument("--smoke", action="store_true",
                            help="Minimal-compute smoke run exercising all paths")
        parser.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
        parser.add_argument("--quiet", action="store_true")
        if require_stage:
            parser.add_argument("--stage", choices=["development", "confirmation", "all"],
                                default="all")

    add_research_parser("confirm", "Run M2.1 confirmation using the frozen protocol", False)
    add_research_parser("research-m21", "Orchestrate M2.1 development/confirmation research", True)

    p_m22 = mesh_sub.add_parser(
        "research-m22",
        help="Orchestrate M2.2 development screening and frozen confirmation (A-F gates)")
    p_m22.add_argument("--output", "--workspace", dest="workspace",
                       default="outputs/meshconcept/m22",
                       help="Output workspace (alias: --workspace)")
    p_m22.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_m22.add_argument("--max-hours", type=float, default=8.0)
    p_m22.add_argument("--stage", choices=["development", "confirmation", "all"],
                       default="all")
    p_m22.add_argument("--protocol", default=None,
                       help="Frozen M2.2 protocol (default configs/meshconcept/m22_protocol_v1.json)")
    p_m22.add_argument("--smoke", action="store_true",
                       help="Minimal-compute CPU smoke run exercising every experimental path")
    p_m22.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
    p_m22.add_argument("--quiet", action="store_true")

    p_m23 = mesh_sub.add_parser(
        "research-m23",
        help="Orchestrate M2.3 development screening, frozen protocol audit and confirmation")
    p_m23.add_argument("--output", "--workspace", dest="workspace",
                       default="outputs/meshconcept/m23",
                       help="Output workspace (alias: --workspace)")
    p_m23.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_m23.add_argument("--max-hours", type=float, default=8.0)
    p_m23.add_argument("--stage",
                       choices=["development", "audit", "confirmation", "all"],
                       default="all")
    p_m23.add_argument("--protocol", default=None,
                       help="Frozen M2.3 protocol (default configs/meshconcept/m23_protocol_v1.json)")
    p_m23.add_argument("--smoke", action="store_true",
                       help="Minimal-compute CPU smoke run exercising every experimental path")
    p_m23.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
    p_m23.add_argument("--quiet", action="store_true")

    p_m3 = mesh_sub.add_parser(
        "research-m3",
        help="Orchestrate M3 learned routing, role binding and knowledge-gap detection")
    p_m3.add_argument("--output", "--workspace", dest="workspace",
                      default="outputs/meshconcept/m3",
                      help="Output workspace (alias: --workspace)")
    p_m3.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_m3.add_argument("--max-hours", type=float, default=8.0)
    p_m3.add_argument("--stage",
                      choices=["development", "audit", "confirmation", "all"],
                      default="all")
    p_m3.add_argument("--protocol", default=None,
                      help="Frozen M3 protocol (default configs/meshconcept/m3_protocol_v1.json)")
    p_m3.add_argument("--smoke", action="store_true",
                      help="Minimal-compute CPU smoke run exercising all experimental paths")
    p_m3.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
    p_m3.add_argument("--quiet", action="store_true")

    p_m4 = mesh_sub.add_parser(
        "research-m4",
        help="Orchestrate M4 autonomous knowledge-gap investigation and discovery")
    p_m4.add_argument("--output", "--workspace", dest="workspace",
                      default="outputs/meshconcept/m4",
                      help="Output workspace (alias: --workspace)")
    p_m4.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_m4.add_argument("--max-hours", type=float, default=8.0)
    p_m4.add_argument("--stage",
                      choices=["development", "audit", "confirmation", "all",
                               "stage_a", "stage_b", "stage_c", "stage_d",
                               "stage_e", "stage_f", "stage_g", "stage_h"],
                      default="all")
    p_m4.add_argument("--protocol", default=None,
                      help="Frozen M4 protocol (default configs/meshconcept/m4_protocol_v1.json)")
    p_m4.add_argument("--smoke", action="store_true",
                      help="Minimal-compute CPU smoke run exercising all experimental paths")
    p_m4.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
    p_m4.add_argument("--quiet", action="store_true")

    p_m5 = mesh_sub.add_parser(
        "research-m5",
        help="Orchestrate M5 autonomous concept creation and dynamic knowledge expansion")
    p_m5.add_argument("--output", "--workspace", dest="workspace",
                      default="outputs/meshconcept/m5")
    p_m5.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p_m5.add_argument("--max-hours", type=float, default=8.0)
    p_m5.add_argument("--stage",
                      choices=["development", "audit", "confirmation", "all",
                               "stage_a", "stage_b", "stage_c", "stage_d",
                               "stage_e", "stage_f", "stage_g", "stage_h",
                               "stage_j"], default="all")
    p_m5.add_argument("--protocol", default=None,
                      help="Frozen M5 protocol (default configs/meshconcept/m5_protocol_v1.json)")
    p_m5.add_argument("--smoke", action="store_true",
                      help="Minimal-compute CPU smoke run exercising all paths")
    p_m5.add_argument("--demo", action="store_true",
                      help="Run reproducible autonomous acquisition demonstration")
    p_m5.add_argument("--force", action="store_true", help="Ignore stage cache and rerun")
    p_m5.add_argument("--quiet", action="store_true")

    p_m51 = mesh_sub.add_parser("research-m51", help="Independent MeshConcept M5.1 audit")
    p_m51.add_argument("--output", default="outputs/meshconcept/m51")
    p_m51.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p_m51.add_argument("--max-hours", type=float, default=8.0)
    p_m51.add_argument("--stage", choices=["all"] + list("ABCDEFGHIJ") +
                       [f"stage_{k.lower()}" for k in "ABCDEFGHIJ"], default="all")
    p_m51.add_argument("--smoke", action="store_true")
    p_m51.add_argument("--independent-raw", default=None)
    p_m51.add_argument("--freeze-manifest", default=None)
    p_m51.add_argument("--confirmation-manifest", default=None)
    p_m51.add_argument("--max-experiments", type=int, default=120)

    p_m52 = mesh_sub.add_parser("research-m52", help="MeshConcept M5.2 independent validation")
    p_m52.add_argument("--output", default="outputs/meshconcept/m52")
    p_m52.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p_m52.add_argument("--max-hours", type=float, default=8.0)
    p_m52.add_argument("--stage", choices=["all"] + list("ABCDEFGHIJ") +
                       [f"stage_{k.lower()}" for k in "ABCDEFGHIJ"], default="all")
    p_m52.add_argument("--smoke", action="store_true")
    p_m52.add_argument("--seeds", default=None)
    p_m52.add_argument("--freeze-manifest", default=None)
    p_m52.add_argument("--confirmation-manifest", default=None)
    p_m52.add_argument("--max-experiments", type=int, default=240)

    p_m53 = mesh_sub.add_parser("research-m53", help="MeshConcept M5.3 adaptive acquisition")
    p_m53.add_argument("--output", default="outputs/meshconcept/m53")
    p_m53.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p_m53.add_argument("--max-hours", type=float, default=8.0)
    p_m53.add_argument("--stage", choices=["all"] + list("ABCDEFGHI") +
                       [f"stage_{k.lower()}" for k in "ABCDEFGHI"], default="all")
    p_m53.add_argument("--smoke", action="store_true")
    p_m53.add_argument("--seeds", default=None)
    p_m53.add_argument("--freeze-manifest", default=None)
    p_m53.add_argument("--confirmation-manifest", default=None)
    p_m53.add_argument("--max-experiments", type=int, default=240)


# ---------------------------------------------------------------------------
# M2.1 commands
# ---------------------------------------------------------------------------

def _m21_tracker(workspace: Path, device: str, max_hours: float = 8.0, force: bool = False):
    from seedcode.core.runtime import get_device
    from seedcode.meshconcept.m21.common import ResourceBudget, ResourceTracker
    target = get_device(device)
    state_path = workspace / "stages" / "resource_state.json"
    workspace.mkdir(parents=True, exist_ok=True)
    if force and state_path.exists():
        state_path.unlink()
    tracker = ResourceTracker(ResourceBudget(max_hours=float(max_hours),
                                             max_parameters_per_model=25000),
                              target, state_path=state_path)
    return target, tracker


def cmd_mesh_diagnose(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21.diagnostics import run_primitive_diagnostics
    from seedcode.meshconcept.m21.reproduction import run_phase1_reproduction
    from seedcode.meshconcept.m21.common import write_json, DEV_DATASET_SEED
    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    target, tracker = _m21_tracker(workspace, args.device or "cpu", max_hours=8.0)
    checkpoint_root = workspace / "phase1_reproduction" / "models" / "seed42" / "mesh"
    if not (checkpoint_root / "add" / "v1" / "manifest.json").exists():
        with tracker.stage("A_phase1_reproduction"):
            run_phase1_reproduction(
                workspace, device=str(target), tracker=tracker, smoke=bool(args.smoke),
                steps=2 if args.smoke else 1000, composition_steps=1 if args.smoke else 250,
                batch_size=16 if args.smoke else 256, eval_every=2 if args.smoke else 100,
                matched_examples_multiplier=1 if args.smoke else 10)
    with tracker.stage("B_primitive_diagnostics"):
        diagnostics = run_primitive_diagnostics(
            workspace, device=target, tracker=tracker, checkpoint_root=checkpoint_root,
            dataset_seed=DEV_DATASET_SEED, ablation_steps=2 if args.smoke else 1000)
    write_json(workspace / "primitive_diagnostics.json", diagnostics)
    write_json(workspace / "stages" / "primitive_diagnostics.json", diagnostics)
    _print_json({"artifact": str(workspace / "primitive_diagnostics.json"),
                 "summary": diagnostics.get("summary", {}),
                 "plots": diagnostics.get("plots", [])})
    return 0


def cmd_mesh_representation_sweep(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21 import representation_experiments as rep_module
    from seedcode.meshconcept.m21.common import DEV_DATASET_SEED, DEV_SUITE_SEED, write_json
    workspace = Path(args.workspace)
    target, tracker = _m21_tracker(workspace, args.device or "cpu", max_hours=8.0)
    with tracker.stage("C_representation_screening"):
        screening = rep_module.run_representation_screening(
            workspace, device=target, tracker=tracker, dataset_seed=DEV_DATASET_SEED,
            suite_seed=DEV_SUITE_SEED, seed=42, steps=2 if args.smoke else 1000)
    result: dict[str, Any] = {
        "selected_representation": screening["selected_by_validation"],
        "screening": screening,
    }
    write_json(workspace / "stages" / "representation_screening.json", screening)
    if args.confirm and args.protocol:
        from seedcode.meshconcept.m21.protocol import load_m21_protocol
        protocol = load_m21_protocol(args.protocol)
        with tracker.stage("C_representation_confirmation"):
            confirmation = rep_module.run_representation_confirmation(
                workspace, device=target, tracker=tracker, protocol=protocol.to_dict(),
                dataset_pairs=protocol.confirmation_pairs(), seeds=protocol.seeds,
                steps=3 if args.smoke else 1000)
        result["confirmation"] = confirmation
        write_json(workspace / "stages" / "representation_confirmation.json", confirmation)
    write_json(workspace / "representation_results.json", result)
    _print_json({"artifact": str(workspace / "representation_results.json"),
                 "validation_ranking": screening["validation_ranking"]})
    return 0


def cmd_mesh_capacity_sweep(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21 import capacity as capacity_module
    from seedcode.meshconcept.m21.common import DEV_DATASET_SEED, DEV_SUITE_SEED, write_json
    from seedcode.meshconcept.m21.protocol import DEFAULT_M21_THRESHOLDS
    workspace = Path(args.workspace)
    target, tracker = _m21_tracker(workspace, args.device or "cpu", max_hours=8.0)
    if args.smoke:
        budgets, layers, activations, losses = (100,), (1,), ("relu",), ("mse",)
    else:
        budgets = capacity_module.PARAMETER_BUDGETS
        layers = capacity_module.LAYER_OPTIONS
        activations = capacity_module.ACTIVATION_OPTIONS
        losses = capacity_module.LOSS_OPTIONS
    with tracker.stage("D_capacity_screening"):
        screening = capacity_module.run_capacity_screening(
            workspace, device=target, tracker=tracker,
            representation_name=args.representation, dataset_seed=DEV_DATASET_SEED,
            suite_seed=DEV_SUITE_SEED, seed=42,
            steps=2 if args.smoke else capacity_module.CAPACITY_SCREEN_STEPS,
            thresholds=DEFAULT_M21_THRESHOLDS["gate_a"]["per_op_reliability"],
            budgets=budgets, layers_options=layers, activation_options=activations,
            loss_options=losses)
    result: dict[str, Any] = {"selected_configs": screening["selected_configs"],
                              "screening": screening}
    write_json(workspace / "stages" / "capacity_screening.json", screening)
    if args.confirm and args.protocol:
        from seedcode.meshconcept.m21.protocol import load_m21_protocol
        protocol = load_m21_protocol(args.protocol)
        with tracker.stage("D_capacity_confirmation"):
            confirmation = capacity_module.run_capacity_confirmation(
                workspace, device=target, tracker=tracker, protocol=protocol.to_dict(),
                dataset_pairs=protocol.confirmation_pairs(), seeds=protocol.seeds,
                steps=3 if args.smoke else capacity_module.CAPACITY_CONFIRM_STEPS)
        result["confirmation"] = confirmation
        write_json(workspace / "stages" / "capacity_confirmation.json", confirmation)
    write_json(workspace / "capacity_results.json", result)
    _print_json({"artifact": str(workspace / "capacity_results.json"),
                 "selected_configs": screening["selected_configs"]})
    return 0


def cmd_mesh_propagation_test(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21.common import write_json
    from seedcode.meshconcept.m21.protocol import load_m21_protocol, verify_m21_fingerprints
    from seedcode.meshconcept.m21.propagation import run_propagation_test
    from seedcode.meshconcept.m21.research import _load_pretrained_runs
    workspace = Path(args.workspace)
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_PROTOCOL_PATH.parent / "m21_protocol_v1.json"
    if not protocol_path.exists():
        print(f"error: frozen M2.1 protocol not found: {protocol_path}", file=sys.stderr)
        return 1
    protocol = load_m21_protocol(protocol_path)
    verify_m21_fingerprints(protocol)
    target, tracker = _m21_tracker(workspace, args.device or "cpu",
                                   max_hours=protocol.resource_budget["max_hours"])
    pairs = protocol.confirmation_pairs() if not args.smoke else protocol.confirmation_pairs()[:1]
    seeds = protocol.seeds if not args.smoke else protocol.seeds[:1]
    stages_dir = workspace / "stages"
    try:
        pretrained = _load_pretrained_runs(workspace, protocol.to_dict(), pairs, seeds, target)
    except Exception as exc:
        print(f"error: confirmed mesh checkpoints are unavailable ({exc}); run "
              "`seedcode mesh confirm` or `seedcode mesh research-m21` first", file=sys.stderr)
        return 1
    with tracker.stage("F_propagation"):
        result, _ = run_propagation_test(
            workspace, protocol=protocol.to_dict(), dataset_pairs=pairs, seeds=seeds,
            device=target, tracker=tracker, steps=3 if args.smoke else 1000,
            pretrained=pretrained)
    write_json(workspace / "propagation_results.json", result)
    stages_dir.mkdir(parents=True, exist_ok=True)
    write_json(stages_dir / "propagation_results.json", result)
    _print_json({"artifact": str(workspace / "propagation_results.json"),
                 "failure_attribution": result.get("failure_attribution")})
    return 0


def cmd_mesh_concept_test(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21 import concepts as concept_module
    from seedcode.meshconcept.m21.common import DEV_DATASET_SEED, write_json
    from seedcode.meshconcept.m21.protocol import load_m21_protocol
    workspace = Path(args.workspace)
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_PROTOCOL_PATH.parent / "m21_protocol_v1.json"
    target, tracker = _m21_tracker(workspace, args.device or "cpu", max_hours=8.0)
    if protocol_path.exists():
        protocol = load_m21_protocol(protocol_path)
        pairs = protocol.confirmation_pairs() if not args.smoke else protocol.confirmation_pairs()[:1]
        seeds = protocol.seeds if not args.smoke else protocol.seeds[:1]
        with tracker.stage("G_concept"):
            joint, retention = concept_module.run_concept_experiment(
                workspace, protocol=protocol.to_dict(), dataset_pairs=pairs, seeds=seeds,
                device=target, tracker=tracker)
        write_json(workspace / "concept_results.json", joint)
        write_json(workspace / "retention_results.json", retention)
        stages_dir = workspace / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        write_json(stages_dir / "concept_joint.json", joint)
        write_json(stages_dir / "concept_retention.json", retention)
        _print_json({"concept_results": str(workspace / "concept_results.json"),
                     "retention_results": str(workspace / "retention_results.json"),
                     "aggregate": joint.get("aggregate", {}).get("sequences", {}).get(
                         "mesh", {}).get("seq5_heldout", {})})
        return 0
    with tracker.stage("G_concept_screening"):
        screening = concept_module.run_concept_screening(
            workspace, device=target, tracker=tracker, dataset_seed=DEV_DATASET_SEED,
            seed=42, steps=2 if args.smoke else 400)
    write_json(workspace / "concept_results.json", {"screening": screening})
    _print_json({"artifact": str(workspace / "concept_results.json"),
                 "selected_hidden_dim": screening["selected_hidden_dim"]})
    return 0


def cmd_mesh_confirm(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m21.research import run_research_m21
    try:
        summary = run_research_m21(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=args.protocol or (DEFAULT_PROTOCOL_PATH.parent / "m21_protocol_v1.json"),
            stage=getattr(args, "stage", "all"), smoke=bool(args.smoke),
            force=bool(args.force), verbose=not bool(args.quiet))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    _print_json(summary)
    return 0


def cmd_mesh_research_m22(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m22.research import DEFAULT_M22_PROTOCOL, run_research_m22
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_M22_PROTOCOL
    try:
        summary = run_research_m22(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=protocol_path, stage=getattr(args, "stage", "all"),
            smoke=bool(args.smoke), force=bool(args.force), verbose=not bool(args.quiet))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    _print_json(summary)
    return 0


def cmd_mesh_research_m23(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m23.research import DEFAULT_M23_PROTOCOL, run_research_m23
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_M23_PROTOCOL
    try:
        summary = run_research_m23(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=protocol_path, stage=getattr(args, "stage", "all"),
            smoke=bool(args.smoke), force=bool(args.force), verbose=not bool(args.quiet))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    _print_json(summary)
    return 0


def cmd_mesh_research_m3(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m3.research import DEFAULT_M3_PROTOCOL, run_research_m3
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_M3_PROTOCOL
    try:
        summary = run_research_m3(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=protocol_path, stage=getattr(args, "stage", "all"),
            smoke=bool(args.smoke), force=bool(args.force), verbose=not bool(args.quiet))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    _print_json(summary)
    return 0


def cmd_mesh_research_m4(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m4.research import DEFAULT_M4_PROTOCOL, run_research_m4
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_M4_PROTOCOL
    try:
        summary = run_research_m4(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=protocol_path, stage=getattr(args, "stage", "all"),
            smoke=bool(args.smoke), force=bool(args.force), verbose=not bool(args.quiet))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    _print_json(summary)
    return 0


def cmd_mesh_research_m5(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m5.research import DEFAULT_M5_PROTOCOL, run_research_m5
    protocol_path = Path(args.protocol) if args.protocol else DEFAULT_M5_PROTOCOL
    try:
        summary = run_research_m5(
            args.workspace, device=args.device or "cpu", max_hours=float(args.max_hours),
            protocol_path=protocol_path, stage=getattr(args, "stage", "all"),
            smoke=bool(args.smoke), force=bool(args.force), verbose=not bool(args.quiet),
            demo=bool(getattr(args, "demo", False)))
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "CUDA" in str(exc) else 1
    if not getattr(args, "demo", False):
        _print_json(summary)
    return 0


def cmd_mesh_research_m52(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m52.research import run
    try:
        seeds = ([int(x) for x in args.seeds.split(",") if x]
                 if getattr(args, "seeds", None) else None)
        summary = run(args.output, stage=args.stage, device=args.device,
                      smoke=args.smoke, max_hours=args.max_hours, seeds=seeds,
                      freeze_manifest=getattr(args, "freeze_manifest", None),
                      confirmation_manifest=getattr(args, "confirmation_manifest", None),
                      max_experiments=getattr(args, "max_experiments", 240))
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_json(summary)
    return 0


def cmd_mesh_research_m53(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m53.research import run
    try:
        seeds = ([int(x) for x in args.seeds.split(",") if x]
                 if getattr(args, "seeds", None) else None)
        summary = run(args.output, stage=args.stage, device=args.device,
                      smoke=args.smoke, max_hours=args.max_hours, seeds=seeds,
                      freeze_manifest=getattr(args, "freeze_manifest", None),
                      confirmation_manifest=getattr(args, "confirmation_manifest", None),
                      max_experiments=getattr(args, "max_experiments", 240))
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_json(summary)
    return 0


def cmd_mesh_research_m51(args: argparse.Namespace) -> int:
    from seedcode.meshconcept.m51.research import run
    try:
        summary = run(args.output, stage=args.stage, device=args.device,
                      smoke=args.smoke, max_hours=args.max_hours,
                      independent_raw=args.independent_raw,
                      freeze_manifest=getattr(args, "freeze_manifest", None),
                      confirmation_manifest=getattr(args, "confirmation_manifest", None),
                      max_experiments=getattr(args, "max_experiments", 120))
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_json(summary)
    return 0


def run_mesh_cli(args: argparse.Namespace) -> int:
    handlers = {
        "init": cmd_mesh_init,
        "train": cmd_mesh_train,
        "evaluate": cmd_mesh_evaluate,
        "benchmark": cmd_mesh_benchmark,
        "inspect": cmd_mesh_inspect,
        "report": cmd_mesh_report,
        "diagnose": cmd_mesh_diagnose,
        "representation-sweep": cmd_mesh_representation_sweep,
        "capacity-sweep": cmd_mesh_capacity_sweep,
        "propagation-test": cmd_mesh_propagation_test,
        "concept-test": cmd_mesh_concept_test,
        "confirm": cmd_mesh_confirm,
        "research-m21": cmd_mesh_confirm,
        "research-m22": cmd_mesh_research_m22,
        "research-m23": cmd_mesh_research_m23,
        "research-m3": cmd_mesh_research_m3,
        "research-m4": cmd_mesh_research_m4,
        "research-m5": cmd_mesh_research_m5,
        "research-m51": cmd_mesh_research_m51,
        "research-m52": cmd_mesh_research_m52,
        "research-m53": cmd_mesh_research_m53,
    }
    command = getattr(args, "mesh_command", None)
    if command not in handlers:
        print("usage: seedcode mesh {init,train,evaluate,benchmark,inspect,report} ...",
              file=sys.stderr)
        return 2
    return int(handlers[command](args) or 0)
