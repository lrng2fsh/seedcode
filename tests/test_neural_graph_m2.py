import json
from dataclasses import asdict

import pytest
import torch

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import (
    GRAPH_SCHEMA_VERSION, MAX_GRAPH_PARAMETERS, EdgeSpec, GraphCodeModel, GraphSpec,
    GraphValidationError, GrowthNotImplementedError, MorphismRecord, NodeSpec,
    add_residual_adapter, apply_morphism, insert_identity_block, mutate_graph,
    state_dict_sha256, validate_graph_spec,
)


def make_tiny_parent(device="cpu", seed=211):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=32, context_length=12, hidden_size=16, num_layers=2,
                      num_heads=2, dropout=0.0)
    return TinyCodeModel(cfg).to(device=device)


def fixed_batch(seed=311, B=2, T=6, V=32, device="cpu"):
    torch.manual_seed(seed)
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)
    return x, y


def train_parent_tiny(parent, steps=8, lr=0.02):
    x, y = fixed_batch(seed=312, V=parent.config.vocab_size, device=next(parent.parameters()).device)
    parent.train()
    opt = torch.optim.AdamW(parent.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        _, loss = parent(x, y)
        losses.append(float(loss))
        loss.backward()
        opt.step()
    parent.eval()
    assert losses[-1] < losses[0]
    return x, y


def keys_of_node(state, node_id):
    return sorted(k for k in state if k.startswith(f"node_modules.{node_id}."))


def test_identity_block_growth_on_trained_parent():
    tiny = make_tiny_parent(seed=401)
    x, y = train_parent_tiny(tiny, steps=8)
    tiny_snapshot = {k: v.detach().clone() for k, v in tiny.state_dict().items()}
    parent = GraphCodeModel.from_transformer(tiny).eval()
    parent_snapshot = {k: v.detach().clone() for k, v in parent.state_dict().items()}
    assert torch.allclose(parent.head.weight, parent.tok_emb.weight)
    edge = next(e for e in parent.graph.edges if e.source == "input")
    with torch.no_grad():
        p_logits, p_loss = parent(x, y)
    child, record = insert_identity_block(parent, edge.id, seed=7)
    child.eval()
    assert isinstance(record, MorphismRecord)
    assert record.operation == "insert_identity_block" and record.seed == 7
    assert record.parent_graph_sha256 == parent.graph.sha256
    assert record.parent_checkpoint_sha256 == state_dict_sha256(parent)
    assert record.parent_checkpoint_sha256 != state_dict_sha256(child)
    new_id = record.added_nodes[0]
    assert child._node_types[new_id] == "transformer_block"
    assert record.parameter_delta == child.param_count() - parent.param_count() == 3280
    assert child.graph.sha256 != parent.graph.sha256
    assert child.config.num_layers == 3
    assert child.head.weight is child.tok_emb.weight
    for key, tensor in parent_snapshot.items():
        assert torch.equal(tensor, parent.state_dict()[key])
    for key, tensor in tiny_snapshot.items():
        assert torch.equal(tensor, tiny.state_dict()[key])
    with torch.no_grad():
        c_logits, c_loss = child(x, y)
    assert torch.allclose(c_logits, p_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(c_loss, p_loss, atol=1e-6, rtol=1e-5)
    # Unchanged tensors are copied by stable node ID; new block projections are zero.
    old_children_state = child.state_dict()
    new_keys = set(keys_of_node(old_children_state, new_id))
    mapping = dict(record.tensor_mapping)
    for child_key in new_keys:
        assert child_key in mapping and mapping[child_key] is None
    for key, tensor in parent_snapshot.items():
        assert torch.equal(old_children_state[key], tensor)
        assert mapping[key] == key
    new_module = child.node_modules[new_id]
    assert torch.count_nonzero(new_module.attn.proj.weight) == 0
    assert torch.count_nonzero(new_module.attn.proj.bias) == 0
    assert torch.count_nonzero(new_module.mlp[2].weight) == 0
    assert torch.count_nonzero(new_module.mlp[2].bias) == 0
    assert new_module.attn.qkv.weight.abs().sum() > 0
    assert new_module.mlp[0].weight.abs().sum() > 0

    # Gradient flow into the new output projections at initialization.
    child.train(); child.zero_grad()
    _, loss = child(x, y)
    loss.backward()
    for param in (new_module.attn.proj.weight, new_module.attn.proj.bias,
                  new_module.mlp[2].weight, new_module.mlp[2].bias):
        assert param.grad is not None and param.grad.abs().max() > 0

    # Deterministic record and deterministic seeded initialization.
    child_b, record_b = insert_identity_block(parent, edge.id, seed=7)
    assert record_b == record and record_b.sha256 == record.sha256
    assert MorphismRecord.from_dict(json.loads(record.canonical_json())) == record
    for key, tensor in child.state_dict().items():
        assert torch.equal(tensor, child_b.state_dict()[key])
    child_c, record_c = insert_identity_block(parent, edge.id, seed=8)
    assert record_c.seed == 8 and record_c.sha256 != record.sha256
    assert not torch.equal(child.node_modules[new_id].attn.qkv.weight,
                           child_c.node_modules[new_id].attn.qkv.weight)

    # Freeze old parameters; the new block alone must learn and reduce loss.
    old_before = {k: v.detach().clone() for k, v in child.state_dict().items() if k not in new_keys}
    for name, param in child.named_parameters():
        param.requires_grad_(name.startswith(f"node_modules.{new_id}."))
    optimizer = torch.optim.AdamW([p for p in child.parameters() if p.requires_grad], lr=0.05)
    before = float(loss.detach())
    for _ in range(30):
        optimizer.zero_grad()
        _, train_loss = child(x, y)
        train_loss.backward()
        optimizer.step()
    after = float(train_loss.detach())
    assert after < before
    assert torch.count_nonzero(new_module.attn.proj.weight) > 0
    assert torch.count_nonzero(new_module.mlp[2].weight) > 0
    for key, tensor in old_before.items():
        assert torch.equal(tensor, child.state_dict()[key])
    with torch.no_grad():
        learned_logits, _ = child(x, y)
    assert not torch.allclose(learned_logits, p_logits, atol=1e-6)


def test_residual_adapter_growth_on_trained_parent():
    tiny = make_tiny_parent(seed=501)
    x, y = train_parent_tiny(tiny, steps=6)
    parent = GraphCodeModel.from_transformer(tiny).eval()
    parent_snapshot = {k: v.detach().clone() for k, v in parent.state_dict().items()}
    edge = next(e for e in parent.graph.edges if e.source == "block_0")
    with torch.no_grad():
        p_logits, p_loss = parent(x, y)
    child, record = add_residual_adapter(parent, edge.id, 8, seed=13)
    child.eval()
    assert record.operation == "add_residual_adapter" and record.seed == 13
    assert record.parent_graph_sha256 == parent.graph.sha256
    assert record.parent_checkpoint_sha256 == state_dict_sha256(parent)
    new_id = record.added_nodes[0]
    assert child._node_types[new_id] == "residual_adapter"
    assert record.parameter_delta == child.param_count() - parent.param_count() == 280
    assert child.config.num_layers == 2
    assert child.head.weight is child.tok_emb.weight
    with torch.no_grad():
        c_logits, c_loss = child(x, y)
    assert torch.allclose(c_logits, p_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(c_loss, p_loss, atol=1e-6, rtol=1e-5)
    for key, tensor in parent_snapshot.items():
        assert torch.equal(parent.state_dict()[key], tensor)
    new_module = child.node_modules[new_id]
    assert torch.count_nonzero(new_module.up.weight) == 0
    assert torch.count_nonzero(new_module.up.bias) == 0
    assert new_module.down.weight.abs().sum() > 0
    assert dict(record.tensor_mapping)[f"node_modules.{new_id}.up.weight"] is None
    child.train(); child.zero_grad()
    _, loss = child(x, y)
    loss.backward()
    assert new_module.up.weight.grad is not None and new_module.up.weight.grad.abs().max() > 0
    assert new_module.up.bias.grad is not None and new_module.up.bias.grad.abs().max() > 0

    child_b, record_b = add_residual_adapter(parent, edge.id, 8, seed=13)
    assert record_b == record and record_b.sha256 == record.sha256
    for key, tensor in child.state_dict().items():
        assert torch.equal(tensor, child_b.state_dict()[key])

    new_keys = set(keys_of_node(child.state_dict(), new_id))
    old_before = {k: v.detach().clone() for k, v in child.state_dict().items() if k not in new_keys}
    for name, param in child.named_parameters():
        param.requires_grad_(name.startswith(f"node_modules.{new_id}."))
    optimizer = torch.optim.AdamW([p for p in child.parameters() if p.requires_grad], lr=0.05)
    before = float(loss.detach())
    for _ in range(30):
        optimizer.zero_grad()
        _, train_loss = child(x, y)
        train_loss.backward()
        optimizer.step()
    after = float(train_loss.detach())
    assert after < before
    assert torch.count_nonzero(new_module.up.weight) > 0
    for key, tensor in old_before.items():
        assert torch.equal(tensor, child.state_dict()[key])


def test_repeated_growth_parent_immutability_and_budget():
    tiny = make_tiny_parent(seed=601)
    x, y = train_parent_tiny(tiny, steps=4)
    parent = GraphCodeModel.from_transformer(tiny).eval()
    original = {k: v.detach().clone() for k, v in parent.state_dict().items()}
    with torch.no_grad():
        base_logits, _ = parent(x, y)
    edge0 = next(e for e in parent.graph.edges if e.source == "input")
    first, record1 = insert_identity_block(parent.graph, edge0.id, seed=1)
    assert isinstance(first, GraphSpec)
    assert record1.tensor_mapping == ()
    child1, record1_model = apply_morphism(parent, "insert_identity_block", edge0.id, seed=1)
    assert record1_model.tensor_mapping
    child1.eval()
    with torch.no_grad():
        assert torch.allclose(child1(x, y)[0], base_logits, atol=1e-6, rtol=1e-5)
    # Grow again from the child: identity block then residual adapter.
    edge_for_adapter = next(e for e in child1.graph.edges
                            if e.target == record1_model.added_nodes[0])
    child2, record2 = insert_identity_block(child1, edge_for_adapter.id, seed=2)
    child2.eval()
    assert record2.parent_graph_sha256 == child1.graph.sha256
    assert record2.parent_checkpoint_sha256 == state_dict_sha256(child1)
    assert child2.config.num_layers == 4
    with torch.no_grad():
        assert torch.allclose(child2(x, y)[0], base_logits, atol=1e-6, rtol=1e-5)
    edge_for_adapter2 = next(e for e in child2.graph.edges
                             if e.target == record2.added_nodes[0])
    child3, record3 = add_residual_adapter(child2, edge_for_adapter2.id, 4, seed=3)
    child3.eval()
    assert len(child3.graph.nodes) == len(parent.graph.nodes) + 3  # two blocks + one adapter
    assert child3.config.num_layers == 4
    assert len({e.id for e in child3.graph.edges}) == len(child3.graph.edges)
    with torch.no_grad():
        assert torch.allclose(child3(x, y)[0], base_logits, atol=1e-6, rtol=1e-5)
    for key, tensor in original.items():
        assert torch.equal(parent.state_dict()[key], tensor)
    assert parent.graph.sha256 == record1_model.parent_graph_sha256
    assert parent.head.weight is parent.tok_emb.weight

    # Invalid edge and unsupported operations are rejected.
    with pytest.raises(GraphValidationError):
        insert_identity_block(parent.graph, "missing_edge")
    with pytest.raises(GraphValidationError):
        add_residual_adapter(parent.graph, edge0.id, 0)
    with pytest.raises(GrowthNotImplementedError):
        apply_morphism(parent, "change_heads", edge0.id)
    with pytest.raises(GrowthNotImplementedError):
        mutate_graph(parent.graph, "remove_node", edge0.id)

    # Parameter budget enforcement near the 5M cap.
    cfg = asdict(tiny.config)
    cfg["vocab_size"] = 312_480  # base 4,999,904 params; adding a 3,280-param block exceeds 5M
    nodes = [NodeSpec("input", "input"), NodeSpec("output", "output")]
    edges = [EdgeSpec("input", "output")]
    near_cap = validate_graph_spec(GraphSpec.create(cfg, nodes, edges))
    with pytest.raises(GraphValidationError):
        insert_identity_block(near_cap, near_cap.edges[0].id)
    with pytest.raises(GraphValidationError):
        add_residual_adapter(near_cap, near_cap.edges[0].id, 32)
    assert near_cap.sha256 == near_cap.sha256


def test_growth_preserves_global_rng_state():
    tiny = make_tiny_parent(seed=701)
    parent = GraphCodeModel.from_transformer(tiny)
    edge = next(e for e in parent.graph.edges if e.source == "input")
    torch.manual_seed(999)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    insert_identity_block(parent, edge.id, seed=5)
    assert torch.equal(cpu_before, torch.get_rng_state())
    if cuda_before is not None:
        assert all(torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_m2_cuda_growth_smoke():
    tiny = make_tiny_parent(device="cuda", seed=801)
    x, y = train_parent_tiny(tiny, steps=2)
    parent = GraphCodeModel.from_transformer(tiny).eval()
    assert all(p.device.type == "cuda" for p in parent.parameters())
    with torch.no_grad():
        base_logits, base_loss = parent(x, y)
    edge = next(e for e in parent.graph.edges if e.source == "input")
    child, record = insert_identity_block(parent, edge.id, seed=9)
    child.eval()
    assert record.parent_checkpoint_sha256 == state_dict_sha256(parent)
    assert all(p.device.type == "cuda" for p in child.parameters())
    assert child.node_modules[record.added_nodes[0]].attn.proj.weight.device.type == "cuda"
    with torch.no_grad():
        logits, loss = child(x, y)
    assert torch.allclose(logits, base_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(loss, base_loss, atol=1e-6, rtol=1e-5)
    edge2 = next(e for e in child.graph.edges if e.source == record.added_nodes[0])
    child2, record2 = add_residual_adapter(child, edge2.id, 4, seed=10)
    child2.eval()
    assert all(p.device.type == "cuda" for p in child2.parameters())
    with torch.no_grad():
        logits2, loss2 = child2(x, y)
    assert torch.allclose(logits2, base_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(loss2, base_loss, atol=1e-6, rtol=1e-5)
