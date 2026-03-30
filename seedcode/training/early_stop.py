"""Early stopping for unpromising individuals during training."""
from __future__ import annotations

import logging
from seedcode.core.config import EarlyStopConfig

logger = logging.getLogger(__name__)


class EarlyStopChecker:
    """Monitors training loss and decides whether to kill an unpromising run."""

    def __init__(self, config: EarlyStopConfig):
        self.config = config
        self.best_loss: float = float("inf")
        self.checks_without_improvement: int = 0

    def should_stop(self, step: int, current_loss: float) -> bool:
        """Check if training should be stopped early.

        Returns True if the individual is unpromising and should be killed.
        """
        if not self.config.enabled:
            return False

        if step < self.config.min_steps_before_check:
            return False

        # Absolute threshold check
        if current_loss > self.config.loss_threshold:
            logger.info(
                f"Early stop: loss {current_loss:.4f} > threshold {self.config.loss_threshold} "
                f"at step {step}"
            )
            return True

        # Patience check
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.checks_without_improvement = 0
        else:
            self.checks_without_improvement += 1

        if self.checks_without_improvement >= self.config.patience:
            logger.info(
                f"Early stop: no improvement for {self.checks_without_improvement} checks "
                f"at step {step}, best_loss={self.best_loss:.4f}"
            )
            return True

        return False

    def reset(self) -> None:
        self.best_loss = float("inf")
        self.checks_without_improvement = 0
