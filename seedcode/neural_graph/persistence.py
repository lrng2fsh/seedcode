"""M1 graph checkpoint persistence (portable graph spec + PyTorch state dict)."""
from __future__ import annotations

from pathlib import Path

import torch

from seedcode.neural_graph.schema import GraphSpec
from seedcode.neural_graph.validation import validate_graph_spec

CHECKPOINT_SCHEMA_VERSION = "adaptive-neural-graph-checkpoint-v1"


def save_graph_model(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "graph": model.graph.to_dict(),
        "graph_sha256": model.graph.sha256,
        "state_dict": model.state_dict(),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_graph_model(path: str | Path, *, device: str = "cpu"):
    from seedcode.neural_graph.model import GraphCodeModel
    try:
        data = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        # Older PyTorch versions do not expose weights_only.
        data = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(data, dict) or data.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported graph checkpoint schema")
    if not {"graph", "graph_sha256", "state_dict"} <= set(data):
        raise ValueError("Incomplete graph checkpoint")
    spec = GraphSpec.from_dict(data["graph"])
    if spec.sha256 != data["graph_sha256"]:
        raise ValueError("Graph specification hash mismatch")
    validate_graph_spec(spec)
    state = data["state_dict"]
    dtype = next((t.dtype for t in state.values() if torch.is_tensor(t) and t.is_floating_point()),
                 torch.float32)
    model = GraphCodeModel(spec).to(device=device, dtype=dtype)
    model.load_state_dict(state, strict=True)
    model.head.weight = model.tok_emb.weight
    return model
