"""Reserved for M2 function-preserving growth operators. M1 does not implement mutation."""
from __future__ import annotations


class GrowthNotImplementedError(NotImplementedError):
    pass


def insert_identity_block(*args, **kwargs):
    raise GrowthNotImplementedError("Structural growth is planned for M2 and is not implemented in M1")


def add_residual_adapter(*args, **kwargs):
    raise GrowthNotImplementedError("Structural growth is planned for M2 and is not implemented in M1")
