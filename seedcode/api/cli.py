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


def cmd_init(args: argparse.Namespace) -> None:
    """Initialize a new experiment config."""
    config = ExperimentConfig(name=args.name or "new_experiment")
    out = Path(args.output or f"configs/{config.name}.yaml")
    config.save_yaml(out)
    print(f"Config created: {out}")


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

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate a model")
    p_eval.add_argument("--config", type=str, required=True)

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

    args = parser.parse_args()
    setup_logging()

    commands = {
        "init": cmd_init,
        "train": cmd_train,
        "eval": cmd_eval,
        "evolve": cmd_evolve,
        "lineage": cmd_lineage,
        "report": cmd_report,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
