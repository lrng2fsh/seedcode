"""Tests for early stopping."""
from seedcode.core.config import EarlyStopConfig
from seedcode.training.early_stop import EarlyStopChecker


def test_disabled():
    checker = EarlyStopChecker(EarlyStopConfig(enabled=False))
    assert checker.should_stop(100, 10.0) is False


def test_threshold_stop():
    checker = EarlyStopChecker(EarlyStopConfig(
        enabled=True, min_steps_before_check=5, loss_threshold=5.0
    ))
    assert checker.should_stop(3, 10.0) is False  # too early
    assert checker.should_stop(10, 10.0) is True  # above threshold


def test_patience_stop():
    checker = EarlyStopChecker(EarlyStopConfig(
        enabled=True, min_steps_before_check=1, loss_threshold=100.0, patience=2
    ))
    checker.should_stop(5, 3.0)  # sets best_loss=3.0
    checker.should_stop(10, 3.5)  # no improvement, count=1
    assert checker.should_stop(15, 3.5) is True  # count=2 >= patience


def test_improvement_resets_patience():
    checker = EarlyStopChecker(EarlyStopConfig(
        enabled=True, min_steps_before_check=1, loss_threshold=100.0, patience=3
    ))
    checker.should_stop(5, 3.0)
    checker.should_stop(10, 3.5)  # no improvement
    checker.should_stop(15, 2.5)  # improvement, resets
    assert checker.should_stop(20, 2.6) is False  # only 1 check without improvement
