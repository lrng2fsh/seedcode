"""Reserved for M3 optimizer-state migration/training intervals. Not implemented in M1."""
from __future__ import annotations


class OptimizerMigrationNotImplementedError(NotImplementedError):
    pass


def migrate_optimizer_state(*args, **kwargs):
    raise OptimizerMigrationNotImplementedError("Optimizer migration is planned for M3 and is not implemented in M1")
