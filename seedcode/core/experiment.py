"""Experiment manager — orchestrates train/eval runs."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from dataclasses import asdict

from seedcode.core.config import ExperimentConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.models.adapter import inject_adapters
from seedcode.datasets.tokenizer import CharTokenizer
from seedcode.datasets.code_dataset import build_dataloaders, load_code_files
from seedcode.training.trainer import Trainer, set_seed, get_device, TrainMetrics
from seedcode.evaluation.evaluator import Evaluator, EvalMetrics
from seedcode.evaluation.fitness import compute_fitness, FitnessResult
from seedcode.utils.logging import setup_logging

logger = logging.getLogger(__name__)


class ExperimentManager:
    """Run a single model train+eval cycle from config."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.run_dir = Path(config.output_dir) / config.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(log_file=self.run_dir / "experiment.log")

    def run(self) -> dict:
        """Execute full train → eval → fitness pipeline."""
        cfg = self.config
        set_seed(cfg.training.seed)
        logger.info(f"=== Experiment: {cfg.name} ===")

        # Save config snapshot
        cfg.save_yaml(self.run_dir / "config.yaml")

        # Data
        train_loader, val_loader, test_loader, tokenizer = build_dataloaders(cfg.data)
        tokenizer.save(self.run_dir / "tokenizer.json")

        # Adjust vocab size to match tokenizer
        model_cfg = cfg.model
        model_cfg.vocab_size = tokenizer.vocab_size
        model_cfg.context_length = cfg.data.max_seq_length

        # Model
        model = TinyCodeModel(model_cfg)
        logger.info(f"Model: {model.param_count():,} params, {model.footprint_mb():.2f} MB")

        # Inject adapters if enabled
        if cfg.adapter.enabled:
            model = inject_adapters(model, model_cfg, cfg.adapter)

        # Train
        trainer = Trainer(
            model=model,
            train_config=cfg.training,
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=self.run_dir / "checkpoints",
            early_stop_config=cfg.early_stop,
        )
        train_metrics = trainer.train()

        # Eval
        device = get_device()
        evaluator = Evaluator(model, tokenizer, cfg.evaluation, device)
        snippets = self._load_snippets()
        eval_metrics = evaluator.evaluate(val_loader, snippets)

        # Fitness
        fitness = compute_fitness(
            eval_metrics,
            cfg.fitness,
            param_count=model.param_count(),
            train_seconds=train_metrics.elapsed_seconds,
        )

        # Save results
        results = {
            "name": cfg.name,
            "params": model.param_count(),
            "footprint_mb": model.footprint_mb(),
            "train": {
                "best_val_loss": train_metrics.best_val_loss,
                "total_steps": train_metrics.total_steps,
                "elapsed_seconds": train_metrics.elapsed_seconds,
                "tokens_per_sec": train_metrics.tokens_per_sec,
            },
            "eval": asdict(eval_metrics),
            "fitness": asdict(fitness),
        }
        with open(self.run_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Experiment complete. Fitness={fitness.total_score:.4f}")
        return results

    def _load_snippets(self) -> list[str]:
        """Load code snippets for completion evaluation."""
        text = load_code_files(self.config.data.dataset_path)
        # Split into function-level snippets
        snippets = []
        current: list[str] = []
        for line in text.split("\n"):
            if line.startswith("def ") or line.startswith("class "):
                if current:
                    snippets.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            snippets.append("\n".join(current))
        return [s for s in snippets if len(s) > 20]
