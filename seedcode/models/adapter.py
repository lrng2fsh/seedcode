"""Lightweight adapter modules for adapter evolution."""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from seedcode.core.config import AdapterConfig, ModelConfig

logger = logging.getLogger(__name__)


class BottleneckAdapter(nn.Module):
    """Simple bottleneck adapter: down-project → nonlinearity → up-project."""

    def __init__(self, hidden_size: int, adapter_size: int, dropout: float = 0.05):
        super().__init__()
        self.down = nn.Linear(hidden_size, adapter_size)
        self.act = nn.GELU()
        self.up = nn.Linear(adapter_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        # Init near-identity
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, std=0.01)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.up(self.act(self.down(x))))


def inject_adapters(
    model: nn.Module,
    model_config: ModelConfig,
    adapter_config: AdapterConfig,
) -> nn.Module:
    """Inject adapter layers into a TinyCodeModel's transformer blocks.

    Freezes the base model and only leaves adapters trainable.
    """
    if not adapter_config.enabled:
        return model

    # Freeze base model
    for param in model.parameters():
        param.requires_grad = False

    # Determine which layers get adapters
    target_layers = adapter_config.adapter_layers
    if not target_layers:
        target_layers = list(range(model_config.num_layers))

    adapter_count = 0
    for i, block in enumerate(model.blocks):
        if i in target_layers:
            adapter = BottleneckAdapter(
                model_config.hidden_size,
                adapter_config.adapter_size,
                adapter_config.adapter_dropout,
            )
            # Wrap the block's forward to include adapter
            original_forward = block.forward

            def make_adapted_forward(orig_fn, adapt):
                def adapted_forward(x):
                    return adapt(orig_fn(x))
                return adapted_forward

            block.forward = make_adapted_forward(original_forward, adapter)
            # Register adapter params so they're part of the model
            block.add_module(f"adapter_{i}", adapter)
            adapter_count += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Adapters injected: {adapter_count} layers, "
        f"{trainable:,} trainable / {total:,} total params"
    )
    return model
