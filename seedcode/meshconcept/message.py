"""Standard message envelope for communication between micro-models."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from seedcode.meshconcept.contracts import (
    VECTOR8_DIM, VECTOR8_SCHEMA_ID, ContractViolationError, InterfaceContract,
)

# Explicit schema registry.  Unknown schema ids are rejected rather than guessed.
SCHEMA_CONTRACTS: dict[str, InterfaceContract] = {
    VECTOR8_SCHEMA_ID: InterfaceContract(
        schema_id=VECTOR8_SCHEMA_ID, dimension=VECTOR8_DIM, value_slot=0,
        operand_slots=(0, 1), normalization="identity"),
}


def get_schema_contract(schema_id: str) -> InterfaceContract:
    if not isinstance(schema_id, str) or schema_id not in SCHEMA_CONTRACTS:
        raise ContractViolationError(f"unknown schema_id: {schema_id!r}")
    return SCHEMA_CONTRACTS[schema_id]


@dataclass
class ConceptMessage:
    """Message passed between micro-models.

    ``payload`` is a numerical tensor; ``confidence`` is optional and remains
    uncalibrated in Phase 1 (it is never required by the protocol).
    """

    message_id: str
    source_model_id: str
    payload: torch.Tensor
    schema_id: str
    confidence: float | None
    trace_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.message_id, str) or not self.message_id:
            raise ContractViolationError("message_id must be a non-empty string")
        if not isinstance(self.source_model_id, str) or not self.source_model_id:
            raise ContractViolationError("source_model_id must be a non-empty string")
        if not isinstance(self.trace_id, str) or not self.trace_id:
            raise ContractViolationError("trace_id must be a non-empty string")
        contract = get_schema_contract(self.schema_id)
        if not isinstance(self.payload, torch.Tensor):
            raise ContractViolationError("payload must be a torch.Tensor")
        if self.payload.dim() != 1:
            raise ContractViolationError(
                f"ConceptMessage payload must be rank 1, got shape {tuple(self.payload.shape)}")
        contract.validate_payload(self.payload, allow_batch=False)
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise ContractViolationError("confidence must be a float or None")
            value = float(self.confidence)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ContractViolationError("confidence must be finite and within [0, 1]")
            self.confidence = value

    @property
    def contract(self) -> InterfaceContract:
        return get_schema_contract(self.schema_id)

    @property
    def value(self) -> torch.Tensor:
        """Canonical scalar value stored in the contract's value slot."""
        return self.payload[self.contract.value_slot]

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "source_model_id": self.source_model_id,
            "payload": [float(v) for v in self.payload.detach().cpu().tolist()],
            "schema_id": self.schema_id,
            "confidence": self.confidence,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConceptMessage":
        return cls(
            message_id=data["message_id"],
            source_model_id=data["source_model_id"],
            payload=torch.tensor(data["payload"], dtype=torch.float32),
            schema_id=data["schema_id"],
            confidence=data.get("confidence"),
            trace_id=data["trace_id"],
        )

    def to_input_operands(self, other_operands: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        """Return this message's scalar value followed by any extra operands.

        The consumer assembles its input vector from the returned operands via
        its input contract, so schema compatibility is checked by construction.
        """
        operands = [self.value]
        if other_operands:
            operands.extend(other_operands)
        return operands


def make_message(
    source_model_id: str,
    payload: torch.Tensor,
    *,
    schema_id: str = VECTOR8_SCHEMA_ID,
    trace_id: str | None = None,
    confidence: float | None = None,
    message_id: str | None = None,
) -> ConceptMessage:
    """Build a validated ConceptMessage (confidence is optional)."""
    return ConceptMessage(
        message_id=message_id or uuid.uuid4().hex,
        source_model_id=source_model_id,
        payload=payload,
        schema_id=schema_id,
        confidence=confidence,
        trace_id=trace_id or uuid.uuid4().hex,
    )


def send_vector_payload(model_id: str, payload: torch.Tensor, *, trace_id: str,
                        schema_id: str = VECTOR8_SCHEMA_ID,
                        confidence: float | None = None) -> ConceptMessage:
    """Create a message from a model output vector, validating the contract."""
    contract = get_schema_contract(schema_id)
    contract.validate_payload(payload, allow_batch=False)
    return make_message(model_id, payload, schema_id=schema_id, trace_id=trace_id,
                        confidence=confidence)


def receive_as_input(message: ConceptMessage, contract: InterfaceContract, *,
                     extra_operands: list[torch.Tensor] | None = None,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert a ConceptMessage into a consumer input vector under ``contract``."""
    if message.schema_id != contract.schema_id:
        raise ContractViolationError(
            f"schema mismatch: message {message.schema_id!r} cannot feed contract "
            f"{contract.schema_id!r}")
    if contract.dimension != message.contract.dimension:
        raise ContractViolationError("message and consumer contract dimensions differ")
    operands = message.to_input_operands(extra_operands)
    if len(operands) != contract.arity:
        raise ContractViolationError(
            f"consumer contract requires {contract.arity} operand(s), got {len(operands)}")
    vector = contract.assemble_input(operands, batch_size=1, dtype=dtype)
    return vector
