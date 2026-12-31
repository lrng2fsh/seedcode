"""Routing interfaces.  Phase 1 implements deterministic oracle routing only.

Learned routing (M3) is intentionally not implemented.  The ``OracleRouter``
is given the capability->model assignment by the experimenter; it is an
oracle-routing control, not evidence of learned reasoning.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

from seedcode.meshconcept.contracts import ModelRecord
from seedcode.meshconcept.registry import ModelRegistry


class RoutingError(ValueError):
    """Raised when a capability cannot be routed to a compatible model."""


@dataclass(frozen=True)
class RouteDecision:
    capability: str
    model_id: str
    strategy: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "model_id": self.model_id,
            "strategy": self.strategy,
            "reason": self.reason,
        }


class Router(ABC):
    """Interface for selecting a micro-model for a requested capability."""

    @abstractmethod
    def select(self, capability: str, *, context: Any = None) -> str:
        """Return the model id that should serve ``capability``."""

    def decide(self, capability: str, *, context: Any = None) -> RouteDecision:
        model_id = self.select(capability, context=context)
        return RouteDecision(capability=capability, model_id=model_id,
                             strategy="oracle", reason="deterministic capability assignment")


class OracleRouter(Router):
    """Deterministic capability->model assignment (oracle-routing control)."""

    def __init__(self, registry: ModelRegistry,
                 assignments: Mapping[str, str] | None = None):
        self.registry = registry
        self._assignments: dict[str, str] = {}
        for capability, model_id in dict(assignments or {}).items():
            self.bind(capability, model_id)

    def bind(self, capability: str, model_id: str) -> None:
        record = self.registry.get(model_id)
        self._check_compatible(record, capability)
        existing = self._assignments.get(capability)
        if existing is not None and existing != model_id:
            raise RoutingError(
                f"capability {capability!r} already bound to {existing!r}; cannot bind {model_id!r}")
        self._assignments[capability] = model_id

    @staticmethod
    def _check_compatible(record: ModelRecord, capability: str) -> None:
        if record.status == "retired":
            raise RoutingError(f"model {record.model_id} is retired")
        if capability not in record.capabilities:
            raise RoutingError(
                f"model {record.model_id} does not declare capability {capability!r} "
                "(capabilities are manually assigned in Phase 1)")
        if record.input_contract.schema_id != record.output_contract.schema_id:
            raise RoutingError(
                f"model {record.model_id} has incompatible input/output schemas")
        expected_arity = 1 if capability in UNARY_CAPABILITIES else 2
        if record.input_contract.arity != expected_arity:
            raise RoutingError(
                f"capability {capability!r} requires arity {expected_arity}, "
                f"but model {record.model_id} has arity {record.input_contract.arity}")

    def select(self, capability: str, *, context: Any = None) -> str:
        if capability in self._assignments:
            model_id = self._assignments[capability]
            record = self.registry.get(model_id)
            self._check_compatible(record, capability)
            return model_id
        candidates = self.registry.discover(capability=capability)
        if not candidates:
            raise RoutingError(f"no registered model declares capability {capability!r}")
        if len(candidates) > 1:
            ids = ", ".join(record.model_id for record in candidates)
            raise RoutingError(
                f"ambiguous capability {capability!r}: multiple models ({ids}); bind explicitly")
        self._check_compatible(candidates[0], capability)
        self._assignments[capability] = candidates[0].model_id
        return candidates[0].model_id

    def assignment_dict(self) -> dict[str, str]:
        return dict(sorted(self._assignments.items()))


# Manually assigned Phase 1 capability arities.
UNARY_CAPABILITIES = frozenset({"abs", "neg"})
BINARY_CAPABILITIES = frozenset({"add", "sub", "mul", "div", "min", "max", "gt", "lt"})
