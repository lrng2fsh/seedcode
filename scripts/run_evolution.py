"""Run a small evolutionary experiment end-to-end."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seedcode.core.config import ExperimentConfig
from seedcode.evolution.engine import EvolutionEngine
from seedcode.lineage.tracker import LineageTracker
from seedcode.utils.logging import setup_logging


def main():
    setup_logging()
    config = ExperimentConfig(name="evo_test", output_dir="outputs/evolution")

    # Keep it small and fast
    config.model.hidden_size = 32
    config.model.num_layers = 1
    config.model.num_heads = 2
    config.data.dataset_path = "data/sample"
    config.data.max_seq_length = 64
    config.training.epochs = 1
    config.training.max_steps = 30
    config.training.log_every = 10
    config.training.checkpoint_every = 30
    config.evaluation.completion_samples = 3
    config.evaluation.syntax_check_enabled = False  # faster

    # Small population, few generations
    config.evolution.population_size = 3
    config.evolution.num_generations = 2
    config.evolution.elitism_count = 1
    config.evolution.mutation_rate = 0.5

    engine = EvolutionEngine(config, output_dir="outputs/evolution")
    individuals = engine.run()

    # Load and report lineage
    tracker = LineageTracker()
    tracker.add_all(individuals)
    print("\n=== Evolution Summary ===")
    summary = tracker.summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nTop individuals:")
    for b in tracker.get_best(3):
        print(f"  {b['id']}: fitness={b.get('fitness_score', 0):.4f} "
              f"gen={b.get('generation', '?')}")


if __name__ == "__main__":
    main()
