"""Dense neural baselines: monolithic op-conditioned MLP and shared-trunk MoE."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from seedcode.meshconcept.contracts import VECTOR8_DIM
from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS, op_spec
from seedcode.meshconcept.datasets.expressions import Call, Expr, Variable


def _activation(name: str):
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unknown activation: {name}")


class MonolithicNet(nn.Module):
    """Baseline A: one network conditioned on an explicit operation one-hot.

    It consumes exactly the same operand vector and oracle operation identity
    as the MeshConcept oracle-routed control.  It is a single network: all
    parameters are active on every call.
    """

    def __init__(self, *, op_names: Sequence[str] = PRIMITIVE_OPS,
                 input_dim: int = VECTOR8_DIM, output_dim: int = VECTOR8_DIM,
                 hidden_dim: int = 62, num_hidden_layers: int = 2,
                 activation: str = "relu"):
        super().__init__()
        self.op_names = tuple(op_names)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.activation = activation
        self._op_index = {name: i for i, name in enumerate(self.op_names)}
        layers: list[nn.Module] = []
        in_features = self.input_dim + len(self.op_names)
        for _ in range(self.num_hidden_layers):
            layers.append(nn.Linear(in_features, self.hidden_dim))
            layers.append(_activation(activation))
            in_features = self.hidden_dim
        layers.append(nn.Linear(in_features, self.output_dim))
        self.layers = nn.Sequential(*layers)

    def forward_conditioned(self, op_ids: torch.Tensor, x_vector: torch.Tensor) -> torch.Tensor:
        if x_vector.dim() != 2 or x_vector.shape[1] != self.input_dim:
            raise ValueError(f"x_vector must have shape [B, {self.input_dim}]")
        if op_ids.dim() != 1 or op_ids.shape[0] != x_vector.shape[0]:
            raise ValueError("op_ids must have shape [B]")
        one_hot = nn.functional.one_hot(op_ids, num_classes=len(self.op_names)).to(
            dtype=x_vector.dtype, device=x_vector.device)
        return self.layers(torch.cat([x_vector, one_hot], dim=1))

    def call_op(self, op_name: str, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        spec = op_spec(op_name)
        if not a.is_floating_point():
            a = a.float()
        batch = a.shape[0]
        vector = torch.zeros((batch, self.input_dim), dtype=a.dtype, device=a.device)
        vector[:, 0] = a
        if spec.arity == 2:
            if b is None:
                raise ValueError(f"operation {op_name!r} requires two operands")
            if not b.is_floating_point():
                b = b.float()
            vector[:, 1] = b.to(device=a.device, dtype=a.dtype)
        op_ids = torch.full((batch,), self._op_index[op_name], dtype=torch.long,
                            device=a.device)
        return self.forward_conditioned(op_ids, vector)[:, 0]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameter_count_per_call(self) -> int:
        return self.param_count()

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "kind": "monolithic",
            "op_names": list(self.op_names),
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_dim": self.hidden_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "activation": self.activation,
        }


class ModularMoENet(nn.Module):
    """Baseline D: jointly trained shared trunk plus operation-selected expert heads.

    The shared trunk (8 -> 16 -> 16) is trained across all operations.  Each
    operation has its own small head (16 -> 20 -> 8) selected by the oracle
    operation identity (no learned router).  Only the shared trunk and the
    selected head are active on any sample.
    """

    def __init__(self, *, op_names: Sequence[str] = PRIMITIVE_OPS,
                 input_dim: int = VECTOR8_DIM, output_dim: int = VECTOR8_DIM,
                 trunk_hidden: int = 16, trunk_layers: int = 2,
                 head_hidden: int = 20, activation: str = "relu"):
        super().__init__()
        self.op_names = tuple(op_names)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.trunk_hidden = int(trunk_hidden)
        self.trunk_layers = int(trunk_layers)
        self.head_hidden = int(head_hidden)
        self.activation = activation
        self._op_index = {name: i for i, name in enumerate(self.op_names)}
        trunk_layers_list: list[nn.Module] = []
        in_features = self.input_dim
        for _ in range(self.trunk_layers):
            trunk_layers_list.append(nn.Linear(in_features, self.trunk_hidden))
            trunk_layers_list.append(_activation(activation))
            in_features = self.trunk_hidden
        self.trunk = nn.Sequential(*trunk_layers_list)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.trunk_hidden, self.head_hidden),
                _activation(activation),
                nn.Linear(self.head_hidden, self.output_dim),
            )
            for _ in self.op_names
        ])

    def forward_conditioned(self, op_ids: torch.Tensor, x_vector: torch.Tensor) -> torch.Tensor:
        if x_vector.dim() != 2 or x_vector.shape[1] != self.input_dim:
            raise ValueError(f"x_vector must have shape [B, {self.input_dim}]")
        if op_ids.dim() != 1 or op_ids.shape[0] != x_vector.shape[0]:
            raise ValueError("op_ids must have shape [B]")
        hidden = self.trunk(x_vector)
        output = torch.zeros((x_vector.shape[0], self.output_dim),
                             dtype=hidden.dtype, device=hidden.device)
        for index in range(len(self.op_names)):
            mask = op_ids == index
            if bool(mask.any()):
                positions = mask.nonzero(as_tuple=True)[0]
                output = output.index_copy(0, positions, self.heads[index](hidden[mask]))
        return output

    def call_op(self, op_name: str, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        spec = op_spec(op_name)
        if not a.is_floating_point():
            a = a.float()
        batch = a.shape[0]
        vector = torch.zeros((batch, self.input_dim), dtype=a.dtype, device=a.device)
        vector[:, 0] = a
        if spec.arity == 2:
            if b is None:
                raise ValueError(f"operation {op_name!r} requires two operands")
            if not b.is_floating_point():
                b = b.float()
            vector[:, 1] = b.to(device=a.device, dtype=a.dtype)
        op_ids = torch.full((batch,), self._op_index[op_name], dtype=torch.long,
                            device=a.device)
        return self.forward_conditioned(op_ids, vector)[:, 0]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameter_count_per_call(self) -> int:
        trunk = sum(p.numel() for p in self.trunk.parameters())
        head = sum(p.numel() for p in self.heads[0].parameters())
        return trunk + head

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "kind": "modular_moe",
            "op_names": list(self.op_names),
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "trunk_hidden": self.trunk_hidden,
            "trunk_layers": self.trunk_layers,
            "head_hidden": self.head_hidden,
            "activation": self.activation,
        }


def build_dense_baseline(kind: str, *, op_names: Sequence[str] = PRIMITIVE_OPS,
                         seed: int = 42, device: str | torch.device = "cpu") -> nn.Module:
    """Build Baseline A (``monolithic``) or Baseline D (``modular``) with seeded init."""
    from seedcode.meshconcept.model import preserve_rng_state

    with preserve_rng_state():
        torch.manual_seed(int(seed))
        if kind == "monolithic":
            model = MonolithicNet(op_names=op_names)
        elif kind == "modular":
            model = ModularMoENet(op_names=op_names)
        else:
            raise ValueError(f"unknown dense baseline kind: {kind!r}")
    return model.to(device=device)


def unroll_expression(expr: Expr, env: Mapping[str, torch.Tensor],
                      call_op: Callable[[str, torch.Tensor, torch.Tensor | None], torch.Tensor]
                      ) -> torch.Tensor:
    """Differentiable unrolled evaluation of an expression tree (for dense baselines)."""
    def evaluate(node: Expr) -> torch.Tensor:
        if isinstance(node, Variable):
            return env[node.name]
        args = [evaluate(arg) for arg in node.args]
        if len(args) == 1:
            return call_op(node.op, args[0], None)
        return call_op(node.op, args[0], args[1])

    return evaluate(expr)
