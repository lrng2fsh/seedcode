"""Configurable miniature neural network (micro-model) with independent weights."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.contracts import ContractViolationError


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Restore global CPU/CUDA RNG state on exit (including on errors)."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def _activation(name: str):
    if name == "relu":
        return F.relu
    if name == "tanh":
        return torch.tanh
    if name == "gelu":
        return F.gelu
    if name == "silu":
        return F.silu
    raise ValueError(f"unknown activation: {name}")


class MicroModel(nn.Module):
    """A small fully connected MLP that owns all of its trainable weights.

    The reference configuration is 8 -> 16 -> 16 -> 8 with ReLU activations
    and 552 trainable parameters.  Input and output dimensions, hidden width
    and hidden layer count are configurable.  No parameters are shared with
    any other instance.
    """

    def __init__(self, config: MicroArchitectureConfig | None = None):
        super().__init__()
        self.config = config or MicroArchitectureConfig()
        self._activation_name = self.config.activation
        layers: list[nn.Module] = []
        in_features = self.config.input_dim
        for _ in range(self.config.num_hidden_layers):
            layers.append(nn.Linear(in_features, self.config.hidden_dim))
            in_features = self.config.hidden_dim
        layers.append(nn.Linear(in_features, self.config.output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ContractViolationError("micro-model input must be a torch.Tensor")
        if x.dim() != 2:
            raise ContractViolationError(
                f"micro-model input must have shape [batch, {self.config.input_dim}], "
                f"got {tuple(x.shape)}")
        if x.shape[1] != self.config.input_dim:
            raise ContractViolationError(
                f"micro-model expected input dimension {self.config.input_dim}, "
                f"got {x.shape[1]}")
        out = x
        # Apply activation after every linear layer except the final output layer.
        for layer in self.layers[:-1]:
            out = layer(out)
            out = _activation(self._activation_name)(out)
        return self.layers[-1](out)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_dict(self) -> dict:
        return self.config.to_dict()

    def clone_detached(self) -> "MicroModel":
        """Deep copy of architecture and CPU weights (used for model snapshots)."""
        clone = MicroModel(self.config)
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        clone.load_state_dict(state, strict=True)
        return clone


def build_micro_model(config: MicroArchitectureConfig | None = None, *, seed: int | None = None,
                      device: str | torch.device = "cpu") -> MicroModel:
    """Construct a micro-model, optionally seeding initialization locally."""
    cfg = config or MicroArchitectureConfig()
    if seed is None:
        model = MicroModel(cfg)
    else:
        with preserve_rng_state():
            torch.manual_seed(int(seed))
            model = MicroModel(cfg)
    return model.to(device=device)


def architecture_parameter_count(config: MicroArchitectureConfig) -> int:
    """Analytic trainable parameter count for an architecture configuration."""
    total = 0
    in_features = config.input_dim
    for _ in range(config.num_hidden_layers):
        total += in_features * config.hidden_dim + config.hidden_dim
        in_features = config.hidden_dim
    total += in_features * config.output_dim + config.output_dim
    return total
