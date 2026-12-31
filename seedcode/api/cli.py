"""SeedCode CLI interface."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from seedcode.core.config import ExperimentConfig
from seedcode.core.experiment import ExperimentManager
from seedcode.evolution.engine import EvolutionEngine
from seedcode.lineage.tracker import LineageTracker
from seedcode.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def cmd_examine(args: argparse.Namespace) -> None:
    """Examine an existing trusted checkpoint without retraining."""
    from seedcode.models.transformer import TinyCodeModel
    from seedcode.datasets.tokenizer import CharTokenizer
    from seedcode.evaluation.examination import examine, model_generator, write_report
    # Reconstruct optional adapters from the original experiment config.
    import torch
    from seedcode.models.adapter import inject_adapters
    config_path = Path(args.config) if args.config else Path(args.checkpoint).parent.parent / "config.yaml"
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = TinyCodeModel(data["config"])
    if config_path.is_file():
        config = ExperimentConfig.from_yaml(config_path)
        if (args.purpose == "audit" and config.evaluation.execution_enabled
                and args.seed == config.evaluation.exam_seed):
            raise ValueError("Audit seed must differ from the development exam seed")
        model = inject_adapters(model, model.config, config.adapter)
    elif args.config:
        raise FileNotFoundError(config_path)
    model.load_state_dict(data["state_dict"])
    tokenizer = CharTokenizer.load(args.tokenizer)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint and tokenizer vocabulary sizes differ")
    parent = json.loads(Path(args.parent).read_text(encoding="utf-8")) if args.parent else None
    report = examine(model_generator(model, tokenizer, args.max_tokens),
                     seed=args.seed, variants=args.variants, threshold=args.threshold,
                     parent=parent, purpose=args.purpose, protocol=f"greedy-v1:{args.max_tokens}")
    report.update(model=Path(args.checkpoint).parent.parent.name,
                  params=model.param_count(), checkpoint=args.checkpoint)
    write_report(report, args.output)
    print(json.dumps(report, indent=2))


def cmd_exam_report(args: argparse.Namespace) -> None:
    from seedcode.evaluation.examination import leaderboard
    rows = leaderboard(args.path)
    if args.html:
        from seedcode.ui.exam_dashboard import export_dashboard
        print(export_dashboard(rows, args.html))
    else:
        print(json.dumps(rows, indent=2))


def cmd_research_init(args):
    from seedcode.research.controller import initialize
    print(json.dumps(initialize(ExperimentConfig.from_yaml(args.config), args.workspace), indent=2))


def cmd_research_run(args):
    from seedcode.research.controller import run_research
    proposals = json.loads(Path(args.proposals).read_text()) if args.proposals else None
    if isinstance(proposals, dict):
        proposals = [proposals]
    print(json.dumps(run_research(ExperimentConfig.from_yaml(args.config), args.workspace,
        args.rounds, args.generations, args.episodes, args.queries, args.seed, proposals), indent=2))


def cmd_research_status(args):
    from seedcode.research.controller import status
    print(json.dumps(status(args.workspace, args.context), indent=2))


def cmd_research_rollback(args):
    from seedcode.research.controller import rollback
    print(json.dumps(rollback(args.workspace, args.version), indent=2))


def cmd_research_apply(args):
    from seedcode.research.controller import apply_research
    print(json.dumps(apply_research(ExperimentConfig.from_yaml(args.config), args.workspace,
        args.meta_workspace, args.generations, args.seed), indent=2))


def cmd_meta_init(args):
    from seedcode.meta.controller import initialize
    print(json.dumps(initialize(ExperimentConfig.from_yaml(args.config), args.workspace), indent=2))


def cmd_meta_run(args):
    from seedcode.meta.controller import run_meta
    cfg = ExperimentConfig.from_yaml(args.config)
    proposals = json.loads(Path(args.proposals).read_text()) if args.proposals else None
    if isinstance(proposals, dict):
        proposals = [proposals]
    print(json.dumps(run_meta(cfg, args.workspace, args.rounds, args.generations,
                              args.seed, proposals), indent=2))


def cmd_meta_status(args):
    from seedcode.meta.controller import status, proposal_context
    print(json.dumps(proposal_context(args.workspace) if args.context else
                     status(args.workspace), indent=2))


def cmd_meta_rollback(args):
    from seedcode.meta.controller import rollback
    print(json.dumps(rollback(args.workspace, args.version), indent=2))


def cmd_meta_stage_code(args):
    from seedcode.meta.policy import stage_code
    proposal = json.loads(Path(args.proposal).read_text())
    print(stage_code(proposal, args.repo, Path(args.workspace) / "code-proposals"))


def cmd_init(args: argparse.Namespace) -> None:
    """Initialize a new experiment config."""
    config = ExperimentConfig(name=args.name or "new_experiment")
    out = Path(args.output or f"configs/{config.name}.yaml")
    config.save_yaml(out)
    print(f"Config created: {out}")


def cmd_hierarchy(args):
    from seedcode.training.hierarchy import run_hierarchy
    settings = vars(args).copy()
    for key in ("command", "require_qualified"):
        settings.pop(key, None)
    report = run_hierarchy(**settings)
    print(json.dumps({"qualified": report["qualified"], "arms": report["arm_qualified"],
                      "report": str(Path(args.output) / "hierarchy.json")}, indent=2))
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)


def cmd_compose(args):
    from seedcode.training.composition import run_composition
    settings = vars(args).copy()
    for key in ("command", "require_qualified"):
        settings.pop(key, None)
    report = run_composition(**settings)
    print(json.dumps({"qualified": report["qualified"], "arms": report["arm_qualified"],
                      "report": str(Path(args.output) / "composition.json")}, indent=2))
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)


def _graph_init_settings(args):
    """Collect explicitly provided protocol settings from argparse namespace."""
    from seedcode.neural_graph.budgets import ResourceBudget
    fields = (
        "seeds", "max_steps", "interval_steps", "eval_every", "context_length",
        "batch_size", "hidden_size", "num_layers", "num_heads", "growth_blocks",
        "max_parameters", "learning_rate", "weight_decay", "dropout", "warmup_steps",
        "min_lr", "tokenizer_type", "data_seed", "train_doc_count",
        "validation_doc_count", "development_doc_count", "audit_doc_count",
        "final_doc_count", "functional_variants", "functional_max_tokens",
        "composition_count", "deep_count", "development_suite_seed",
        "audit_suite_seed", "final_suite_seed", "device", "gate_min_relative_improvement",
        "gate_min_paired_seed_fraction", "gate_max_retention_regression",
        "gate_zero_baseline_absolute_loss_reduction", "gate_compute_cap_reference_arm",
        "gate_compute_cap_multiplier", "matched_compute_fractions",
        "matched_compute_max_mismatch_fraction",
    )
    settings = {}
    for name in fields:
        value = getattr(args, name, None)
        if value is not None:
            settings[name] = value
    budget_fields = (
        "max_wall_seconds", "max_disk_mb", "max_memory_mb", "max_tokens",
        "max_parameter_tokens", "max_estimated_flops",
    )
    budget = {name: getattr(args, name, None) for name in budget_fields}
    if any(value is not None for value in budget.values()):
        settings["budget"] = ResourceBudget(**budget)
    return settings


def cmd_graph_init(args):
    from seedcode.experiments.adaptive_graph import initialize_experiment
    settings = _graph_init_settings(args)
    result = initialize_experiment(args.workspace, **settings)
    print(json.dumps(result, indent=2))


def cmd_graph_run(args):
    from seedcode.experiments.adaptive_graph import run_experiment
    result = run_experiment(args.workspace, device=args.device)
    print(json.dumps(result, indent=2))


def cmd_graph_resume(args):
    from seedcode.experiments.adaptive_graph import resume_experiment
    result = resume_experiment(args.workspace, device=args.device)
    print(json.dumps(result, indent=2))


def cmd_graph_report(args):
    from seedcode.experiments.adaptive_graph import build_report
    report = build_report(args.workspace, output_path=args.output)
    path = Path(args.output) if args.output else Path(args.workspace) / "report.json"
    print(json.dumps({
        "report": str(path),
        "protocol_sha256": report["protocol_sha256"],
        "strongest_accuracy_baseline_arm":
            report["screening_gate"]["strongest_accuracy_baseline_arm"],
        "strongest_efficiency_baseline_arm":
            report["screening_gate"]["strongest_efficiency_baseline_arm"],
        "screening_gate_qualified": report["screening_gate"]["qualified"],
    }, indent=2))


def cmd_structure(args):
    from seedcode.training.structured import run_structured
    report = run_structured(args.output, steps=args.steps, seeds=args.seeds,
        hidden=args.hidden, layers=args.layers, heads=args.heads, context=args.context,
        batch_size=args.batch_size, max_tokens=args.max_tokens, variants=args.variants,
        device=args.device, learning_rate=args.learning_rate, log_every=args.log_every,
        audit_seed=args.audit_seed, tokenizer=args.tokenizer)
    print(json.dumps({"qualified": report["qualified"], "arms": report["arm_qualified"],
                      "report": str(Path(args.output) / "structured.json")}, indent=2))
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)


def cmd_recover(args):
    from seedcode.training.recovery import run_recovery
    report = run_recovery(args.output, experiment=args.experiment, steps=args.steps,
        seeds=args.seeds, hidden=args.hidden, layers=args.layers, heads=args.heads,
        context=args.context, batch_size=args.batch_size, max_tokens=args.max_tokens,
        variants=args.variants, device=args.device, learning_rate=args.learning_rate,
        log_every=args.log_every, patience=args.patience, audit_seed=args.audit_seed)
    print(json.dumps({"qualified": report["qualified"], "memorized": report.get("memorized"),
                      "arms": report.get("arm_qualified"),
                      "report": str(Path(args.output) / "recovery.json")}, indent=2))
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)
    if args.require_memorized and not report.get("memorized", False):
        raise SystemExit(2)


def cmd_calibrate(args):
    from seedcode.training.calibration import run_calibration
    report = run_calibration(args.output, steps=args.steps, seeds=args.seeds,
        hidden=args.hidden, layers=args.layers, heads=args.heads, context=args.context,
        batch_size=args.batch_size, max_tokens=args.max_tokens, variants=args.variants,
        device=args.device, learning_rate=args.learning_rate, audit_seed=args.audit_seed,
        log_every=args.log_every)
    print(json.dumps({"qualified": report["qualified"], "arms": report["arm_qualified"],
                      "report": str(Path(args.output) / "calibration.json")}, indent=2))
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)


def cmd_train(args: argparse.Namespace) -> None:
    """Train a single model from config."""
    config = ExperimentConfig.from_yaml(args.config)
    if args.name:
        config.name = args.name
    manager = ExperimentManager(config)
    results = manager.run()
    print(f"Training complete. Fitness: {results['fitness']['total_score']:.4f}")


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate an existing model."""
    config = ExperimentConfig.from_yaml(args.config)
    manager = ExperimentManager(config)
    results = manager.run()
    print(json.dumps(results["eval"], indent=2))


def cmd_evolve(args: argparse.Namespace) -> None:
    """Run evolutionary loop."""
    config = ExperimentConfig.from_yaml(args.config)
    engine = EvolutionEngine(config, output_dir=args.output or config.output_dir)
    generations = args.generations or config.evolution.num_generations
    individuals = engine.run(num_generations=generations)
    best = max(individuals, key=lambda i: i.fitness_score)
    print(f"Evolution complete. Best: {best.id} fitness={best.fitness_score:.4f}")


def cmd_lineage(args: argparse.Namespace) -> None:
    """Inspect lineage data."""
    path = Path(args.path)
    if not path.exists():
        print(f"Lineage file not found: {path}")
        sys.exit(1)
    tracker = LineageTracker.load_json(path)
    if args.individual:
        record = tracker.get(args.individual)
        if record:
            print(json.dumps(record, indent=2))
        else:
            print(f"Individual {args.individual} not found")
    elif args.best:
        best = tracker.get_best(args.best)
        for b in best:
            print(f"{b['id']}: fitness={b.get('fitness_score', 0):.4f} gen={b.get('generation', '?')}")
    else:
        print(json.dumps(tracker.summary(), indent=2))


def cmd_mesh(args: argparse.Namespace) -> None:
    """Dispatch MeshConcept research commands (`seedcode mesh ...`)."""
    from seedcode.meshconcept.cli import run_mesh_cli
    code = run_mesh_cli(args)
    if code:
        raise SystemExit(code)


def cmd_report(args: argparse.Namespace) -> None:
    """Generate summary report."""
    path = Path(args.path)
    if not path.exists():
        print(f"Lineage file not found: {path}")
        sys.exit(1)
    tracker = LineageTracker.load_json(path)
    summary = tracker.summary()
    print("=== SeedCode Report ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nTop 5 individuals:")
    for b in tracker.get_best(5):
        print(f"  {b['id']}: fitness={b.get('fitness_score', 0):.4f} "
              f"gen={b.get('generation', '?')} mutations={b.get('mutation_history', [])}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Launch interactive terminal dashboard."""
    from seedcode.ui.dashboard import run_dashboard
    run_dashboard(lineage_path=args.path, db_path=args.db)


def cmd_dag(args: argparse.Namespace) -> None:
    """View or export lineage DAG."""
    from seedcode.lineage.dag_viewer import render_ascii_dag, export_html_dag
    path = Path(args.path)
    if not path.exists():
        print(f"Lineage file not found: {path}")
        sys.exit(1)
    tracker = LineageTracker.load_json(path)
    if args.html:
        out = export_html_dag(tracker, args.html)
        print(f"HTML DAG exported to {out}")
    else:
        print(render_ascii_dag(tracker))


def cmd_pareto(args: argparse.Namespace) -> None:
    """Show Pareto frontier from lineage data."""
    from seedcode.evolution.pareto import compute_pareto_front, render_pareto_ascii
    from seedcode.evolution.individual import Individual
    path = Path(args.path)
    if not path.exists():
        print(f"Lineage file not found: {path}")
        sys.exit(1)
    tracker = LineageTracker.load_json(path)
    individuals = _reconstruct_individuals(tracker)
    objectives = args.objectives.split(",") if args.objectives else ["fitness", "param_count"]
    directions = args.directions.split(",") if args.directions else ["max", "min"]
    front = compute_pareto_front(individuals, objectives, directions)
    print(render_pareto_ascii(individuals, front, obj_x=objectives[-1], obj_y=objectives[0]))
    print(f"\nPareto front: {len(front)} / {len(individuals)} individuals")
    for ind in front:
        print(f"  {ind.id[:10]}: fitness={ind.fitness_score:.4f}")


def cmd_landscape(args: argparse.Namespace) -> None:
    """Show fitness landscape from lineage data."""
    from seedcode.evolution.landscape import map_landscape, render_landscape_ascii
    path = Path(args.path)
    if not path.exists():
        print(f"Lineage file not found: {path}")
        sys.exit(1)
    tracker = LineageTracker.load_json(path)
    individuals = _reconstruct_individuals(tracker)
    landscape = map_landscape(individuals)
    print(render_landscape_ascii(landscape))


def cmd_distill(args: argparse.Namespace) -> None:
    """Distill a teacher model into a smaller student."""
    from seedcode.training.distillation import DistillationTrainer
    from seedcode.models.transformer import TinyCodeModel
    from seedcode.datasets.code_dataset import build_dataloaders

    config = ExperimentConfig.from_yaml(args.config)
    teacher = TinyCodeModel.load(args.teacher)

    dcfg = config.distillation
    student_cfg = config.model
    student_cfg.hidden_size = dcfg.student_hidden_size
    student_cfg.num_layers = dcfg.student_num_layers
    student_cfg.num_heads = dcfg.student_num_heads
    student_cfg.vocab_size = teacher.config.vocab_size
    student_cfg.context_length = teacher.config.context_length
    student = TinyCodeModel(student_cfg)

    train_loader, val_loader, _, _ = build_dataloaders(config.data)
    trainer = DistillationTrainer(
        teacher=teacher, student=student,
        train_loader=train_loader, val_loader=val_loader,
        train_config=config.training,
        temperature=dcfg.temperature, alpha=dcfg.alpha,
        output_dir=args.output,
    )
    result = trainer.distill()
    print(f"Distillation complete: {result['compression_ratio']:.1f}x compression, "
          f"student_val_loss={result['student_val_loss']:.4f}")


def _reconstruct_individuals(tracker: LineageTracker) -> list:
    """Reconstruct Individual objects from lineage tracker records."""
    from seedcode.evolution.individual import Individual
    individuals = []
    for record in tracker.records.values():
        ind = Individual(
            id=record["id"],
            generation=record.get("generation", 0),
            fitness_score=record.get("fitness_score", 0),
            eval_metrics=record.get("eval_metrics", {}),
        )
        if "config" in record:
            try:
                ind.config = ExperimentConfig._from_dict(record["config"])
            except Exception:
                pass
        individuals.append(ind)
    return individuals


def main() -> None:
    """SeedCode CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="seedcode",
        description="SeedCode: Evolutionary lab for tiny code models",
    )
    sub = parser.add_subparsers(dest="command")

    # init
    p_init = sub.add_parser("init", help="Initialize experiment config")
    p_init.add_argument("--name", type=str, default=None)
    p_init.add_argument("--output", type=str, default=None)

    # train
    p_train = sub.add_parser("train", help="Train a model")
    p_train.add_argument("--config", type=str, required=True)
    p_train.add_argument("--name", type=str, default=None)

    p_cal = sub.add_parser("calibrate", help="Compare uniform and progressive baseline learning")
    p_cal.add_argument("--output", required=True, help="New evidence directory")
    p_cal.add_argument("--steps", type=int, default=1000)
    p_cal.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_cal.add_argument("--hidden", type=int, default=128)
    p_cal.add_argument("--layers", type=int, default=4)
    p_cal.add_argument("--heads", type=int, default=4)
    p_cal.add_argument("--context", type=int, default=128)
    p_cal.add_argument("--batch-size", type=int, default=16)
    p_cal.add_argument("--max-tokens", type=int, default=128)
    p_cal.add_argument("--variants", type=int, default=4)
    p_cal.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_cal.add_argument("--learning-rate", type=float, default=.001)
    p_cal.add_argument("--audit-seed", type=int, help="Reproduce an existing audit, otherwise fresh")
    p_cal.add_argument("--log-every", type=int, default=100)
    p_cal.add_argument("--require-qualified", action="store_true", help="Exit 2 if learning gate fails")

    p_rec = sub.add_parser("recover", help="V2 learning recovery and controlled ablations")
    p_rec.add_argument("--output", required=True)
    p_rec.add_argument("--experiment", choices=["memorize", "termination", "tokenizer", "data",
                                              "regularization", "selection"], default="memorize")
    p_rec.add_argument("--steps", type=int, default=300)
    p_rec.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_rec.add_argument("--hidden", type=int, default=64)
    p_rec.add_argument("--layers", type=int, default=2)
    p_rec.add_argument("--heads", type=int, default=2)
    p_rec.add_argument("--context", type=int, default=192)
    p_rec.add_argument("--batch-size", type=int, default=8)
    p_rec.add_argument("--max-tokens", type=int, default=128)
    p_rec.add_argument("--variants", type=int, default=4)
    p_rec.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_rec.add_argument("--learning-rate", type=float, default=.001)
    p_rec.add_argument("--log-every", type=int, default=50)
    p_rec.add_argument("--patience", type=int, default=0, help="Validation checks without improvement; 0 uses full budget")
    p_rec.add_argument("--audit-seed", type=int, help="Reproduce a previous audit; otherwise fresh")
    p_rec.add_argument("--require-qualified", action="store_true")
    p_rec.add_argument("--require-memorized", action="store_true", help="Exit 2 unless all memory examples match and stop")

    p_hierarchy = sub.add_parser("hierarchy", help="V4 hierarchical skill learning")
    p_hierarchy.add_argument("--output", required=True)
    p_hierarchy.add_argument("--steps", type=int, default=400)
    p_hierarchy.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_hierarchy.add_argument("--hidden", type=int, default=64)
    p_hierarchy.add_argument("--layers", type=int, default=2)
    p_hierarchy.add_argument("--heads", type=int, default=2)
    p_hierarchy.add_argument("--context", type=int, default=192)
    p_hierarchy.add_argument("--batch-size", type=int, default=8)
    p_hierarchy.add_argument("--max-tokens", type=int, default=128)
    p_hierarchy.add_argument("--variants", type=int, default=4)
    p_hierarchy.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_hierarchy.add_argument("--learning-rate", type=float, default=.001)
    p_hierarchy.add_argument("--log-every", type=int, default=100)
    p_hierarchy.add_argument("--audit-seed", type=int, help="Replay an existing audit, otherwise fresh")
    p_hierarchy.add_argument("--require-qualified", action="store_true")
    p_hierarchy.add_argument("--procedural-count", type=int, default=1200)

    p_compose = sub.add_parser("compose", help="V3 compositional learning")
    p_compose.add_argument("--output", required=True)
    p_compose.add_argument("--steps", type=int, default=400)
    p_compose.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_compose.add_argument("--hidden", type=int, default=64)
    p_compose.add_argument("--layers", type=int, default=2)
    p_compose.add_argument("--heads", type=int, default=2)
    p_compose.add_argument("--context", type=int, default=192)
    p_compose.add_argument("--batch-size", type=int, default=8)
    p_compose.add_argument("--max-tokens", type=int, default=128)
    p_compose.add_argument("--variants", type=int, default=4)
    p_compose.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_compose.add_argument("--learning-rate", type=float, default=.001)
    p_compose.add_argument("--log-every", type=int, default=100)
    p_compose.add_argument("--audit-seed", type=int, help="Replay an existing audit, otherwise fresh")
    p_compose.add_argument("--require-qualified", action="store_true")
    p_compose.add_argument("--procedural-count", type=int, default=1200)

    # M4 adaptive neural graph matched-budget benchmark (opt-in)
    p_gi = sub.add_parser("graph-init", help="Initialize a fresh frozen M4 benchmark workspace")
    p_gi.add_argument("--workspace", required=True)
    p_gi.add_argument("--seeds", type=int, nargs="+", default=None)
    p_gi.add_argument("--max-steps", type=int, default=None)
    p_gi.add_argument("--interval-steps", type=int, default=None)
    p_gi.add_argument("--eval-every", type=int, default=None)
    p_gi.add_argument("--context", dest="context_length", type=int, default=None)
    p_gi.add_argument("--batch-size", type=int, default=None)
    p_gi.add_argument("--hidden", dest="hidden_size", type=int, default=None)
    p_gi.add_argument("--layers", dest="num_layers", type=int, default=None)
    p_gi.add_argument("--heads", dest="num_heads", type=int, default=None)
    p_gi.add_argument("--growth-blocks", type=int, default=None)
    p_gi.add_argument("--max-parameters", type=int, default=None)
    p_gi.add_argument("--learning-rate", type=float, default=None)
    p_gi.add_argument("--weight-decay", type=float, default=None)
    p_gi.add_argument("--dropout", type=float, default=None)
    p_gi.add_argument("--warmup-steps", type=int, default=None)
    p_gi.add_argument("--min-lr", type=float, default=None)
    p_gi.add_argument("--data-seed", type=int, default=None)
    p_gi.add_argument("--train-doc-count", type=int, default=None)
    p_gi.add_argument("--validation-doc-count", type=int, default=None)
    p_gi.add_argument("--development-doc-count", type=int, default=None)
    p_gi.add_argument("--audit-doc-count", type=int, default=None)
    p_gi.add_argument("--final-doc-count", type=int, default=None)
    p_gi.add_argument("--functional-variants", type=int, default=None)
    p_gi.add_argument("--functional-max-tokens", type=int, default=None)
    p_gi.add_argument("--composition-count", type=int, default=None)
    p_gi.add_argument("--deep-count", type=int, default=None)
    p_gi.add_argument("--development-suite-seed", type=int, default=None)
    p_gi.add_argument("--audit-seed", dest="audit_suite_seed", type=int, default=None)
    p_gi.add_argument("--final-seed", dest="final_suite_seed", type=int, default=None)
    p_gi.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p_gi.add_argument("--max-wall-seconds", type=float, default=None)
    p_gi.add_argument("--max-disk-mb", type=float, default=None)
    p_gi.add_argument("--max-memory-mb", type=float, default=None)
    p_gi.add_argument("--max-tokens", type=int, default=None)
    p_gi.add_argument("--max-parameter-tokens", type=float, default=None)
    p_gi.add_argument("--max-estimated-flops", type=float, default=None)
    p_gi.add_argument("--gate-min-relative-improvement", type=float, default=None)
    p_gi.add_argument("--gate-min-paired-seed-fraction", type=float, default=None)
    p_gi.add_argument("--gate-max-retention-regression", type=float, default=None)
    p_gi.add_argument("--gate-zero-baseline-absolute-loss-reduction", type=float, default=None)
    p_gi.add_argument("--gate-compute-cap-reference-arm", choices=list("ABCEF"), default=None)
    p_gi.add_argument("--gate-compute-cap-multiplier", type=float, default=None)
    p_gi.add_argument("--matched-compute-fractions", type=float, nargs="+", default=None)
    p_gi.add_argument("--matched-compute-max-mismatch-fraction", type=float, default=None)
    p_gr = sub.add_parser("graph-run", help="Run/train/evaluate the frozen M4 benchmark")
    p_gr.add_argument("--workspace", required=True)
    p_gr.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p_gres = sub.add_parser("graph-resume", help="Resume an incomplete M4 benchmark workspace")
    p_gres.add_argument("--workspace", required=True)
    p_gres.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p_grep = sub.add_parser("graph-report", help="Build machine-readable M4 benchmark report")
    p_grep.add_argument("--workspace", required=True)
    p_grep.add_argument("--output", default=None)

    p_structure = sub.add_parser("structure", help="V2.5 matched neural-symbolic experiment")
    p_structure.add_argument("--output", required=True)
    p_structure.add_argument("--steps", type=int, default=300)
    p_structure.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_structure.add_argument("--hidden", type=int, default=64)
    p_structure.add_argument("--layers", type=int, default=2)
    p_structure.add_argument("--heads", type=int, default=2)
    p_structure.add_argument("--context", type=int, default=192)
    p_structure.add_argument("--batch-size", type=int, default=8)
    p_structure.add_argument("--max-tokens", type=int, default=128)
    p_structure.add_argument("--variants", type=int, default=4)
    p_structure.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_structure.add_argument("--learning-rate", type=float, default=.001)
    p_structure.add_argument("--log-every", type=int, default=100)
    p_structure.add_argument("--audit-seed", type=int, help="Replay an existing audit, otherwise fresh")
    p_structure.add_argument("--tokenizer", choices=["python","opcode"], default="opcode")
    p_structure.add_argument("--require-qualified", action="store_true")

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate a model")
    p_eval.add_argument("--config", type=str, required=True)

    # examination of an existing model
    p_exam = sub.add_parser("examine", help="Functionally examine a trusted checkpoint")
    p_exam.add_argument("--checkpoint", required=True)
    p_exam.add_argument("--tokenizer", required=True)
    p_exam.add_argument("--config", help="Original experiment config for adapter checkpoints")
    p_exam.add_argument("--seed", type=int, required=True)
    p_exam.add_argument("--variants", type=int, default=4)
    p_exam.add_argument("--max-tokens", type=int, default=128)
    p_exam.add_argument("--threshold", type=float, default=.75)
    p_exam.add_argument("--purpose", choices=["development", "audit"], default="audit")
    p_exam.add_argument("--parent", default=None, help="Comparable parent examination JSON")
    p_exam.add_argument("--output", required=True)
    p_exam_report = sub.add_parser("exam-report", help="List persisted model examination reports")
    p_exam_report.add_argument("--path", default="outputs")
    p_exam_report.add_argument("--html", help="Export standalone examination dashboard")

    # recursive research
    p_ri = sub.add_parser("research-init", help="Initialize a research workspace")
    p_ri.add_argument("--config", required=True)
    p_ri.add_argument("--workspace", required=True)
    p_rr = sub.add_parser("research-run", help="Compare and evolve bounded research programs")
    p_rr.add_argument("--config", required=True)
    p_rr.add_argument("--workspace", required=True)
    p_rr.add_argument("--rounds", type=int, default=1)
    p_rr.add_argument("--generations", type=int, default=3)
    p_rr.add_argument("--episodes", type=int, default=3)
    p_rr.add_argument("--queries", type=int, default=2)
    p_rr.add_argument("--seed", type=int, default=42)
    p_rr.add_argument("--proposals", help="JSON source proposal or list")
    p_rs = sub.add_parser("research-status", help="Inspect research evidence and versions")
    p_rs.add_argument("--workspace", required=True)
    p_rs.add_argument("--context", action="store_true", help="Export aggregate model context")
    p_rb = sub.add_parser("research-rollback", help="Restore a research strategy version")
    p_rb.add_argument("--workspace", required=True)
    p_rb.add_argument("--version", required=True)
    p_ra = sub.add_parser("research-apply", help="Use active research strategy in meta-evolution")
    p_ra.add_argument("--config", required=True)
    p_ra.add_argument("--workspace", required=True)
    p_ra.add_argument("--meta-workspace", required=True)
    p_ra.add_argument("--generations", type=int, default=3)
    p_ra.add_argument("--seed", type=int, default=42)

    # outer-loop evolution
    p_mi = sub.add_parser("meta-init", help="Initialize a policy workspace without training")
    p_mi.add_argument("--config", required=True)
    p_mi.add_argument("--workspace", required=True)
    p_meta = sub.add_parser("meta-run", help="Test and retain improved learning policies")
    p_meta.add_argument("--config", required=True)
    p_meta.add_argument("--workspace", required=True)
    p_meta.add_argument("--rounds", type=int, default=1)
    p_meta.add_argument("--generations", type=int, default=3)
    p_meta.add_argument("--seed", type=int, default=42)
    p_meta.add_argument("--proposals", help="JSON proposal or one proposal per round")
    p_ms = sub.add_parser("meta-status", help="Show active policy and trial history")
    p_ms.add_argument("--workspace", required=True)
    p_ms.add_argument("--context", action="store_true", help="JSON context for a meta-agent")
    p_mr = sub.add_parser("meta-rollback", help="Restore a previously accepted policy")
    p_mr.add_argument("--workspace", required=True)
    p_mr.add_argument("--version", required=True)
    p_mc = sub.add_parser("meta-stage-code", help="Archive a source proposal for review; never execute")
    p_mc.add_argument("--workspace", required=True)
    p_mc.add_argument("--repo", required=True)
    p_mc.add_argument("--proposal", required=True)

    # evolve
    p_evolve = sub.add_parser("evolve", help="Run evolution")
    p_evolve.add_argument("--config", type=str, required=True)
    p_evolve.add_argument("--generations", type=int, default=None)
    p_evolve.add_argument("--output", type=str, default=None)

    # lineage
    p_lineage = sub.add_parser("lineage", help="Inspect lineage")
    p_lineage.add_argument("--path", type=str, required=True)
    p_lineage.add_argument("--individual", type=str, default=None)
    p_lineage.add_argument("--best", type=int, default=None)

    # report
    p_report = sub.add_parser("report", help="Generate report")
    p_report.add_argument("--path", type=str, required=True)

    # dashboard
    p_dash = sub.add_parser("dashboard", help="Interactive terminal dashboard")
    p_dash.add_argument("--path", type=str, default=None, help="Lineage JSON path")
    p_dash.add_argument("--db", type=str, default=None, help="SQLite registry path")

    # dag
    p_dag = sub.add_parser("dag", help="View lineage DAG")
    p_dag.add_argument("--path", type=str, required=True, help="Lineage JSON path")
    p_dag.add_argument("--html", type=str, default=None, help="Export HTML to this path")

    # pareto
    p_pareto = sub.add_parser("pareto", help="Show Pareto frontier")
    p_pareto.add_argument("--path", type=str, required=True, help="Lineage JSON path")
    p_pareto.add_argument("--objectives", type=str, default=None, help="Comma-separated objectives")
    p_pareto.add_argument("--directions", type=str, default=None, help="Comma-separated max/min")

    # landscape
    p_land = sub.add_parser("landscape", help="Show fitness landscape")
    p_land.add_argument("--path", type=str, required=True, help="Lineage JSON path")

    # distill
    p_distill = sub.add_parser("distill", help="Distill best model into smaller student")
    p_distill.add_argument("--config", type=str, required=True)
    p_distill.add_argument("--teacher", type=str, required=True, help="Path to teacher checkpoint")
    p_distill.add_argument("--output", type=str, default="outputs/distill")

    # MeshConcept Phase 1 research commands (additive; existing commands unchanged)
    from seedcode.meshconcept.cli import add_mesh_commands
    add_mesh_commands(sub)

    args = parser.parse_args()
    setup_logging()

    commands = {
        "init": cmd_init,
        "train": cmd_train,
        "calibrate": cmd_calibrate,
        "recover": cmd_recover,
        "graph-init": cmd_graph_init,
        "graph-run": cmd_graph_run,
        "graph-resume": cmd_graph_resume,
        "graph-report": cmd_graph_report,
        "structure": cmd_structure,
        "compose": cmd_compose,
        "hierarchy": cmd_hierarchy,
        "eval": cmd_eval,
        "examine": cmd_examine,
        "exam-report": cmd_exam_report,
        "evolve": cmd_evolve,
        "research-init": cmd_research_init,
        "research-run": cmd_research_run,
        "research-status": cmd_research_status,
        "research-rollback": cmd_research_rollback,
        "research-apply": cmd_research_apply,
        "meta-init": cmd_meta_init,
        "meta-run": cmd_meta_run,
        "meta-status": cmd_meta_status,
        "meta-rollback": cmd_meta_rollback,
        "meta-stage-code": cmd_meta_stage_code,
        "lineage": cmd_lineage,
        "mesh": cmd_mesh,
        "report": cmd_report,
        "dashboard": cmd_dashboard,
        "dag": cmd_dag,
        "pareto": cmd_pareto,
        "landscape": cmd_landscape,
        "distill": cmd_distill,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
