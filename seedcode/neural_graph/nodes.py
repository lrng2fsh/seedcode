"""Allowlisted neural graph node modules for hidden-state computation."""
from __future__ import annotations

import torch
import torch.nn as nn

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TransformerBlock
from seedcode.neural_graph.schema import NodeSpec
from seedcode.neural_graph.validation import GraphValidationError


class IdentityNode(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ResidualAdapterNode(nn.Module):
    """Bottleneck residual adapter with zero-initialized output projection."""

    def __init__(self, hidden_size: int, width: int, activation: str = "gelu"):
        super().__init__()
        if hidden_size < 1 or width < 1:
            raise GraphValidationError("Residual adapter dimensions must be positive")
        self.down = nn.Linear(hidden_size, width)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.up = nn.Linear(width, hidden_size)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))


class SumNode(nn.Module):
    def forward(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        if not isinstance(tensors, (list, tuple)) or not tensors:
            raise ValueError("Sum node requires inputs")
        if not all(torch.is_tensor(tensor) for tensor in tensors):
            raise ValueError("Sum node inputs must be tensors")
        first = tensors[0]
        total = first
        for tensor in tensors[1:]:
            if tensor.shape != first.shape:
                raise ValueError("Sum node shape mismatch")
            if tensor.dtype != first.dtype:
                raise ValueError("Sum node dtype mismatch")
            if tensor.device != first.device:
                raise ValueError("Sum node device mismatch")
            total = total + tensor
        return total


def build_node_module(node: NodeSpec, config: ModelConfig) -> nn.Module:
    if node.type in ("input", "output", "identity"):
        return IdentityNode()
    if node.type == "transformer_block":
        return TransformerBlock(config)
    if node.type == "sum":
        return SumNode()
    if node.type == "residual_adapter":
        return ResidualAdapterNode(config.hidden_size, node.params_dict()["width"], config.activation)
    raise GraphValidationError(f"Unsupported node type: {node.type}")
