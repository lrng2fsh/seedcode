"""GraphCodeModel: TinyCodeModel-compatible wrapper around a compiled GraphSpec."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph.compiler import compile_graph
from seedcode.neural_graph.schema import EdgeSpec, GraphSpec, NodeSpec
from seedcode.neural_graph.validation import MAX_GRAPH_PARAMETERS, validate_graph_spec


def _copy_module(dst: nn.Module, src: nn.Module) -> None:
    src_params = dict(src.named_parameters())
    dst_params = dict(dst.named_parameters())
    if set(src_params) != set(dst_params):
        raise ValueError("Module parameter names differ during graph copy")
    dst.load_state_dict(src.state_dict(), strict=True)
    for name, parameter in dst_params.items():
        parameter.requires_grad_(src_params[name].requires_grad)


class GraphCodeModel(nn.Module):
    """Decoder-only wrapper with embedding/head in the wrapper and hidden ops in the graph."""

    def __init__(self, graph: GraphSpec, *, max_parameters: int = MAX_GRAPH_PARAMETERS):
        super().__init__()
        compiled = compile_graph(graph, max_parameters=max_parameters)
        self.graph = compiled.spec
        self.spec = compiled.spec
        self.config: ModelConfig = compiled.config
        self._order = compiled.order
        self._incoming = compiled.incoming
        self._node_types = compiled.node_types
        self.node_modules = compiled.modules
        self.tok_emb = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.pos_emb = nn.Embedding(self.config.context_length, self.config.hidden_size)
        self.drop = nn.Dropout(self.config.dropout)
        self.ln_f = nn.LayerNorm(self.config.hidden_size)
        self.head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for node in self.graph.nodes:
            if node.type == "residual_adapter":
                adapter = self.node_modules[node.id]
                nn.init.zeros_(adapter.up.weight)
                nn.init.zeros_(adapter.up.bias)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _run_hidden(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.size(-1) != self.config.hidden_size:
            raise ValueError("Hidden tensor must have shape [B, T, hidden_size]")
        values: dict[str, torch.Tensor] = {}
        for node_id in self._order:
            node_type = self._node_types[node_id]
            edges = self._incoming[node_id]
            if node_type == "input":
                values[node_id] = x
            elif node_type == "output":
                values[node_id] = values[edges[0].source]
            else:
                tensors = [values[edge.source] for edge in edges]
                if node_type == "sum":
                    values[node_id] = self.node_modules[node_id](tensors)
                else:
                    values[node_id] = self.node_modules[node_id](tensors[0])
        output_id = next(node_id for node_id, kind in self._node_types.items() if kind == "output")
        return values[output_id]

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.shape
        assert T <= self.config.context_length, f"Sequence {T} > context {self.config.context_length}"
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(tok + pos)
        x = self._run_hidden(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def footprint_mb(self) -> float:
        return sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 * 1024)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.config.context_length:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

    def save(self, path: str | Path) -> None:
        from seedcode.neural_graph.persistence import save_graph_model
        save_graph_model(self, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "GraphCodeModel":
        from seedcode.neural_graph.persistence import load_graph_model
        return load_graph_model(path, device=device)

    @classmethod
    def from_transformer(cls, parent: TinyCodeModel, *,
                         max_parameters: int = MAX_GRAPH_PARAMETERS) -> "GraphCodeModel":
        """Build an equivalent sequential graph model without mutating parent."""
        if not isinstance(parent, TinyCodeModel):
            raise TypeError("parent must be a TinyCodeModel")
        if parent.param_count() > max_parameters:
            raise ValueError("Parent exceeds graph parameter budget")
        blocks = list(parent.blocks)
        ids = ["input"] + [f"block_{i}" for i in range(len(blocks))] + ["output"]
        nodes = [NodeSpec("input", "input")]
        nodes += [NodeSpec(f"block_{i}", "transformer_block") for i in range(len(blocks))]
        nodes.append(NodeSpec("output", "output"))
        edges = [EdgeSpec(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
        spec = GraphSpec.create(asdict(parent.config), nodes, edges)
        validate_graph_spec(spec, max_parameters=max_parameters)
        model = cls(spec, max_parameters=max_parameters)
        reference = next(parent.parameters())
        model.to(device=reference.device, dtype=reference.dtype)
        with torch.no_grad():
            _copy_module(model.tok_emb, parent.tok_emb)
            _copy_module(model.pos_emb, parent.pos_emb)
            _copy_module(model.ln_f, parent.ln_f)
            for i, block in enumerate(blocks):
                _copy_module(model.node_modules[f"block_{i}"], block)
        # Preserve tying explicitly after all copying.
        model.head.weight = model.tok_emb.weight
        model.train(parent.training)
        return model
