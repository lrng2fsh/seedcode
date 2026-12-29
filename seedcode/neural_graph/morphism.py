"""Reserved for M2 morphism records. M1 does not implement structural growth."""
from __future__ import annotations


class MorphismNotImplementedError(NotImplementedError):
    pass


def build_morphism_record(*args, **kwargs):
    raise MorphismNotImplementedError("Morphism records are planned for M2 and are not implemented in M1")
