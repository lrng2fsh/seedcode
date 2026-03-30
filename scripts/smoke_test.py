"""Smoke test: run a single train+eval cycle end-to-end."""
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seedcode.core.config import ExperimentConfig
from seedcode.core.experiment import ExperimentManager
from seedcode.utils.logging import setup_logging


def main():
    setup_logging()
    config = ExperimentConfig(
        name="smoke_test",
        output_dir="outputs",
    )
    # Small and fast for smoke test
    config.model.hidden_size = 32
    config.model.num_layers = 1
    config.model.num_heads = 2
    config.data.dataset_path = "data/sample"
    config.data.max_seq_length = 64
    config.training.epochs = 2
    config.training.max_steps = 50
    config.training.log_every = 10
    config.training.checkpoint_every = 25
    config.evaluation.completion_samples = 5
    config.evaluation.syntax_check_enabled = True

    manager = ExperimentManager(config)
    results = manager.run()

    print("\n=== Smoke Test Results ===")
    print(f"  Params: {results['params']:,}")
    print(f"  Best val loss: {results['train']['best_val_loss']:.4f}")
    print(f"  Perplexity: {results['eval']['perplexity']:.2f}")
    print(f"  Syntax rate: {results['eval']['syntax_valid_rate']:.2%}")
    print(f"  Fitness: {results['fitness']['total_score']:.4f}")
    print(f"  Time: {results['train']['elapsed_seconds']:.1f}s")
    print("Smoke test passed!")


if __name__ == "__main__":
    main()
