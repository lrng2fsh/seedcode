"""Standardized numerical interfaces and metadata contracts for micro-models."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import torch

CONTRACT_SCHEMA_VERSION = "meshconcept-contract-v1"

# Phase 1 uses one explicit, unnormalized vector representation.
# Slot 0 is the canonical scalar value.  Binary models read slots (0, 1);
# unary models read slot (0) only.  Remaining slots are zero in canonical
# messages.  No input/output normalization is applied in Phase 1.
VECTOR8_SCHEMA_ID = "mesh.vector8.scalar.v1"
VECTOR8_DIM = 8

LIFECYCLE_STATUSES = ("registered", "loaded", "unloaded", "retired")


class ContractViolationError(ValueError):
    """Raised when data, a message or a graph violates a declared contract."""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class InterfaceContract:
    """An explicit tensor interface with dimension and normalization rules."""

    schema_id: str = VECTOR8_SCHEMA_ID
    dimension: int = VECTOR8_DIM
    value_slot: int = 0
    operand_slots: tuple[int, ...] = (0, 1)
    normalization: str = "identity"
    description: str = (
        "Raw numerical vector. Slot 0 is the canonical scalar value; binary "
        "micro-models read slots (0, 1); unary micro-models read slot 0 and "
        "ignore slot 1. No normalization is applied in Phase 1."
    )

    def __post_init__(self) -> None:
        if not isinstance(self.schema_id, str) or not self.schema_id:
            raise ContractViolationError("schema_id must be a non-empty string")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension < 1:
            raise ContractViolationError("dimension must be a positive integer")
        if not 0 <= self.value_slot < self.dimension:
            raise ContractViolationError("value_slot must be inside the tensor dimension")
        slots = tuple(self.operand_slots)
        if not slots:
            raise ContractViolationError("operand_slots must be non-empty")
        if any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < self.dimension for s in slots):
            raise ContractViolationError("operand_slots must be valid indices")
        if len(set(slots)) != len(slots):
            raise ContractViolationError("operand_slots must be unique")
        object.__setattr__(self, "operand_slots", slots)
        if self.normalization != "identity":
            raise ContractViolationError(
                "Phase 1 supports only the 'identity' normalization rule; "
                f"got {self.normalization!r}")

    @property
    def arity(self) -> int:
        return len(self.operand_slots)

    def validate_payload(self, tensor: torch.Tensor, *, allow_batch: bool = True) -> None:
        """Validate shape, dtype and finiteness of a vector payload."""
        if not isinstance(tensor, torch.Tensor):
            raise ContractViolationError("payload must be a torch.Tensor")
        if not tensor.is_floating_point():
            raise ContractViolationError("payload must have a floating-point dtype")
        if tensor.dim() == 1:
            if tensor.shape[0] != self.dimension:
                raise ContractViolationError(
                    f"expected payload dimension {self.dimension}, got {tuple(tensor.shape)}")
        elif tensor.dim() == 2 and allow_batch:
            if tensor.shape[1] != self.dimension:
                raise ContractViolationError(
                    f"expected payload dimension {self.dimension}, got {tuple(tensor.shape)}")
        else:
            raise ContractViolationError(
                "payload must be rank 1 [dim]" + (" or rank 2 [batch, dim]" if allow_batch else "")
                + f", got shape {tuple(tensor.shape)}")
        if not torch.isfinite(tensor).all():
            raise ContractViolationError("payload contains non-finite values")

    def assemble_input(self, operands: Sequence[torch.Tensor], *, batch_size: int | None = None,
                       device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Assemble a canonical input vector from scalar operand tensors.

        Each operand is placed in order into ``operand_slots``.  All other slots
        (including the unused slot of a unary model) are zero.
        """
        if len(operands) != self.arity:
            raise ContractViolationError(
                f"contract requires {self.arity} operand(s), got {len(operands)}")
        scalar_operands: list[torch.Tensor] = []
        inferred_batch: int | None = None
        for operand in operands:
            if not isinstance(operand, torch.Tensor):
                raise ContractViolationError("operand must be a torch.Tensor")
            if operand.dim() == 0:
                tensor = operand.reshape(1)
                if inferred_batch is not None and inferred_batch != 1:
                    raise ContractViolationError("cannot mix scalar and batched operands")
                inferred_batch = 1
            elif operand.dim() == 1:
                tensor = operand
                if inferred_batch is not None and inferred_batch != tensor.shape[0]:
                    raise ContractViolationError("operand batch sizes differ")
                inferred_batch = tensor.shape[0]
            else:
                raise ContractViolationError(
                    f"operand must be scalar or rank 1, got shape {tuple(operand.shape)}")
            if not tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype)
            scalar_operands.append(tensor.to(device=device, dtype=dtype))
        n = batch_size if batch_size is not None else int(inferred_batch or 1)
        if inferred_batch is not None and inferred_batch != n:
            raise ContractViolationError("operand batch size does not match requested batch_size")
        vector = torch.zeros((n, self.dimension), device=device, dtype=dtype)
        for slot, tensor in zip(self.operand_slots, scalar_operands):
            vector[:, slot] = tensor
        return vector

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["operand_slots"] = list(self.operand_slots)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterfaceContract":
        payload = dict(data)
        payload["operand_slots"] = tuple(payload.get("operand_slots", (0, 1)))
        return cls(**payload)


INPUT_CONTRACT = InterfaceContract(
    schema_id=VECTOR8_SCHEMA_ID,
    dimension=VECTOR8_DIM,
    value_slot=0,
    operand_slots=(0, 1),
    normalization="identity",
)
UNARY_INPUT_CONTRACT = InterfaceContract(
    schema_id=VECTOR8_SCHEMA_ID,
    dimension=VECTOR8_DIM,
    value_slot=0,
    operand_slots=(0,),
    normalization="identity",
    description=(
        "Raw numerical vector input for a unary micro-model. Only slot 0 is an "
        "operand; the remaining slots are zero. No normalization is applied."
    ),
)


def input_contract_for_arity(arity: int) -> InterfaceContract:
    if arity == 1:
        return UNARY_INPUT_CONTRACT
    if arity == 2:
        return INPUT_CONTRACT
    raise ContractViolationError("Phase 1 input contracts support arity 1 or 2")
OUTPUT_CONTRACT = InterfaceContract(
    schema_id=VECTOR8_SCHEMA_ID,
    dimension=VECTOR8_DIM,
    value_slot=0,
    operand_slots=(0, 1),
    normalization="identity",
)


@dataclass(frozen=True)
class CapabilitySpec:
    """A manually assigned capability label with its numerical contract."""

    name: str
    arity: int
    description: str
    input_contract_id: str = VECTOR8_SCHEMA_ID
    output_contract_id: str = VECTOR8_SCHEMA_ID
    capability_source: str = "manual"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ContractViolationError("capability name must be a non-empty string")
        if self.arity not in (1, 2):
            raise ContractViolationError("Phase 1 capability arity must be 1 or 2")
        if self.capability_source != "manual":
            raise ContractViolationError(
                "Phase 1 capabilities are assigned manually; "
                "emergent specialization is not implemented")
        if not self.input_contract_id or not self.output_contract_id:
            raise ContractViolationError("capability requires input and output contract ids")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CapabilitySpec":
        return cls(**dict(data))


@dataclass
class ModelRecord:
    """Registry metadata for one independently versioned micro-model."""

    model_id: str
    version: str
    architecture: dict[str, Any]
    input_contract: InterfaceContract
    output_contract: InterfaceContract
    capabilities: list[str]
    capability_source: str = "manual"
    status: str = "registered"
    checkpoint: str | None = None
    checkpoint_sha256: str | None = None
    tensor_sha256: str | None = None
    param_count: int = 0
    training_history: list[dict[str, Any]] = field(default_factory=list)
    evaluation_metrics: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)
    updated_at: str = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("version must be a non-empty string")
        if isinstance(self.input_contract, Mapping):
            self.input_contract = InterfaceContract.from_dict(self.input_contract)
        if isinstance(self.output_contract, Mapping):
            self.output_contract = InterfaceContract.from_dict(self.output_contract)
        if self.status not in LIFECYCLE_STATUSES:
            raise ValueError(f"invalid lifecycle status: {self.status!r}")
        if self.capability_source != "manual":
            raise ValueError("Phase 1 supports only manually assigned capabilities")
        self.capabilities = list(self.capabilities)
        self.tags = list(self.tags)
        if isinstance(self.param_count, bool) or not isinstance(self.param_count, int) or self.param_count < 0:
            raise ValueError("param_count must be a non-negative integer")
        if self.input_contract.schema_id != self.output_contract.schema_id:
            raise ValueError("Phase 1 micro-models use a shared input/output vector schema")

    @property
    def is_active(self) -> bool:
        """A model is active when its checkpoint is loaded in memory."""
        return self.status == "loaded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "architecture": dict(self.architecture),
            "input_contract": self.input_contract.to_dict(),
            "output_contract": self.output_contract.to_dict(),
            "capabilities": list(self.capabilities),
            "capability_source": self.capability_source,
            "status": self.status,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "tensor_sha256": self.tensor_sha256,
            "param_count": self.param_count,
            "training_history": list(self.training_history),
            "evaluation_metrics": dict(self.evaluation_metrics),
            "seed": self.seed,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelRecord":
        payload = dict(data)
        payload["input_contract"] = InterfaceContract.from_dict(payload["input_contract"])
        payload["output_contract"] = InterfaceContract.from_dict(payload["output_contract"])
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in payload.items() if key in allowed})
