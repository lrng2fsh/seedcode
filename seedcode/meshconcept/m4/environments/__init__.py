"""Process-isolated benchmark environments for MeshConcept M4.

Agent-facing code must import only :mod:`isolation` (the JSON-lines client).  Hidden
world implementations, scenario specs and the evaluator oracle are deliberately not
re-exported here so that importing this package never exposes hidden equations.
"""
from __future__ import annotations

__all__ = ["isolation"]
