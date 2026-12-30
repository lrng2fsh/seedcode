import json
from dataclasses import asdict, FrozenInstanceError

import pytest
import torch

from seedcode.core.config import ModelConfig
from seedcode.models.transformer import TinyCodeModel
from seedcode.neural_graph import (
    GRAPH_SCHEMA_VERSION, EdgeSpec, GraphCodeModel, GraphSpec, GraphValidationError,
    NodeSpec, canonical_json, spec_sha256, topological_order, validate_graph_spec,
)


def make_parent(seed=123, dropout=0.0, device="cpu", dtype=torch.float32):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=37, context_length=12, hidden_size=16, num_layers=2,
                      num_heads=2, dropout=dropout)
    return TinyCodeModel(cfg).to(device=device, dtype=dtype)


def make_batch(seed=999, B=2, T=8, V=37, device="cpu"):
    torch.manual_seed(seed)
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)
    return x, y


def base_spec(parent=None):
    parent = parent or make_parent()
    nodes = [NodeSpec("input", "input")]
    nodes += [NodeSpec(f"block_{i}", "transformer_block") for i in range(len(parent.blocks))]
    nodes.append(NodeSpec("output", "output"))
    ids = [node.id for node in nodes]
    edges = [EdgeSpec(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
    return GraphSpec.create(asdict(parent.config), nodes, edges), parent


def mapped_parent_name(name):
    if name.startswith("blocks."):
        parts = name.split(".")
        return "node_modules.block_" + parts[1] + "".join("." + part for part in parts[2:])
    return name


def test_parent_unchanged_and_forward_parity():
    parent = make_parent()
    snapshot = {k: v.detach().clone() for k, v in parent.state_dict().items()}
    model = GraphCodeModel.from_transformer(parent)
    assert model is not parent
    assert model.graph.schema_version == GRAPH_SCHEMA_VERSION
    assert sum(node.type == "transformer_block" for node in model.graph.nodes) == len(parent.blocks)
    assert {node.id for node in model.graph.nodes} == {"input", "block_0", "block_1", "output"}
    assert model.param_count() == parent.param_count()
    assert model.config.hidden_size == parent.config.hidden_size
    assert model.head.weight is model.tok_emb.weight
    assert parent.head.weight is parent.tok_emb.weight
    for key, tensor in parent.state_dict().items():
        assert torch.equal(snapshot[key], tensor)
    parent.eval(); model.eval()
    x, y = make_batch()
    with torch.no_grad():
        p_logits, p_loss = parent(x, y)
        g_logits, g_loss = model(x, y)
    assert torch.allclose(g_logits, p_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(g_loss, p_loss, atol=1e-6, rtol=1e-5)
    for parameter in list(model.parameters()) + list(model.buffers()):
        assert parameter.dtype == torch.float32 and parameter.device.type == "cpu"


def test_gradient_parity_and_optimizer_step_parity():
    parent = make_parent(seed=17)
    model = GraphCodeModel.from_transformer(parent)
    parent.train(); model.train()
    x, y = make_batch(seed=18)
    parent.zero_grad(); model.zero_grad()
    _, p_loss = parent(x, y)
    _, g_loss = model(x, y)
    p_loss.backward(); g_loss.backward()
    p_params = dict(parent.named_parameters())
    g_params = dict(model.named_parameters())
    assert {mapped_parent_name(k) for k in p_params} == set(g_params)
    nonzero = False
    for pname, pparam in p_params.items():
        gparam = g_params[mapped_parent_name(pname)]
        assert pparam.grad is not None and gparam.grad is not None
        assert torch.allclose(gparam.grad, pparam.grad, atol=1e-6, rtol=1e-5)
        nonzero = nonzero or bool(pparam.grad.abs().max() > 0)
    assert nonzero

    parent2 = make_parent(seed=29)
    model2 = GraphCodeModel.from_transformer(parent2)
    p_opt = torch.optim.AdamW(parent2.parameters(), lr=1e-3)
    g_opt = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    p_opt.zero_grad(); g_opt.zero_grad()
    _, p_loss2 = parent2(x, y)
    _, g_loss2 = model2(x, y)
    p_loss2.backward(); g_loss2.backward()
    p_opt.step(); g_opt.step()
    p2_params = dict(parent2.named_parameters())
    g2_params = dict(model2.named_parameters())
    for pname, pparam in p2_params.items():
        gparam = g2_params[mapped_parent_name(pname)]
        assert torch.allclose(gparam, pparam, atol=1e-6, rtol=1e-5)
    parent2.eval(); model2.eval()
    with torch.no_grad():
        assert torch.allclose(model2(x, y)[0], parent2(x, y)[0], atol=1e-6, rtol=1e-5)


def test_causal_prefix_invariance_and_context_bounds():
    parent = make_parent(seed=31)
    model = GraphCodeModel.from_transformer(parent)
    parent.eval(); model.eval()
    x, _ = make_batch(seed=32)
    prefix = x[:, :5]
    with torch.no_grad():
        full_logits, _ = model(x)
        prefix_logits, _ = model(prefix)
    assert torch.allclose(full_logits[:, :5], prefix_logits, atol=1e-6, rtol=1e-5)
    too_long = torch.zeros((1, parent.config.context_length + 1), dtype=torch.long)
    with pytest.raises((AssertionError, ValueError)):
        model(too_long)


def test_deterministic_serialization_and_immutability():
    spec, _ = base_spec()
    reordered = GraphSpec.create(spec.config_dict(), list(reversed(spec.nodes)),
                                 list(reversed(spec.edges)))
    assert reordered == spec
    assert reordered.sha256 == spec.sha256
    assert canonical_json(spec.to_dict()) == spec.canonical_json()
    assert spec_sha256(spec) == spec.sha256
    roundtrip = GraphSpec.from_dict(json.loads(spec.canonical_json()))
    assert roundtrip == spec and roundtrip.sha256 == spec.sha256
    with pytest.raises(FrozenInstanceError):
        spec.schema_version = "x"
    with pytest.raises(FrozenInstanceError):
        spec.nodes[0].id = "x"
    with pytest.raises(FrozenInstanceError):
        spec.edges[0].source = "x"
    assert topological_order(spec) == ("input", "block_0", "block_1", "output")


def test_checkpoint_roundtrip(tmp_path):
    parent = make_parent(seed=41)
    model = GraphCodeModel.from_transformer(parent)
    model.eval(); parent.eval()
    x, y = make_batch(seed=42)
    path = tmp_path / "graph_model.pt"
    model.save(path)
    loaded = GraphCodeModel.load(path)
    loaded.eval()
    assert loaded.graph.sha256 == model.graph.sha256
    assert loaded.graph == model.graph
    assert loaded.config.vocab_size == model.config.vocab_size
    assert loaded.config.context_length == model.config.context_length
    assert loaded.param_count() == model.param_count()
    assert loaded.head.weight is loaded.tok_emb.weight
    with torch.no_grad():
        expected_logits, expected_loss = model(x, y)
        got_logits, got_loss = loaded(x, y)
    assert torch.allclose(got_logits, expected_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(got_loss, expected_loss, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_parity_smoke():
    parent = make_parent(seed=51, device="cuda", dtype=torch.float32)
    model = GraphCodeModel.from_transformer(parent)
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert model.tok_emb.weight.dtype == torch.float32
    assert model.head.weight is model.tok_emb.weight
    parent.eval(); model.eval()
    x, y = make_batch(seed=52, device="cuda")
    with torch.no_grad():
        p_logits, p_loss = parent(x, y)
        g_logits, g_loss = model(x, y)
    assert torch.allclose(g_logits, p_logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(g_loss, p_loss, atol=1e-6, rtol=1e-5)


def test_multinode_identity_sum_adapter_graph_executes():
    cfg = asdict(make_parent().config)
    nodes = [
        NodeSpec("input", "input"), NodeSpec("ident", "identity"),
        NodeSpec("adapter", "residual_adapter", {"width": 4}),
        NodeSpec("sum", "sum"), NodeSpec("output", "output"),
    ]
    edges = [
        EdgeSpec("input", "ident"), EdgeSpec("input", "adapter"),
        EdgeSpec("ident", "sum", target_port="in0"),
        EdgeSpec("adapter", "sum", target_port="in1"),
        EdgeSpec("sum", "output"),
    ]
    spec = validate_graph_spec(GraphSpec.create(cfg, nodes, edges))
    model = GraphCodeModel(spec)
    assert model._order.index("input") < model._order.index("sum") < model._order.index("output")
    # Execute hidden graph directly with a hidden tensor to verify all node types.
    hidden = torch.randn(2, 3, cfg["hidden_size"])
    out = model._run_hidden(hidden)
    assert torch.allclose(out, 2 * hidden, atol=1e-6, rtol=1e-5)


def invalid_specs():
    parent = make_parent()
    cfg = asdict(parent.config)

    def spec(nodes, edges, config=None, version=GRAPH_SCHEMA_VERSION):
        return GraphSpec(version, config if config is not None else cfg, tuple(nodes), tuple(edges))

    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("b", "transformer_block"), NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("a", "b"), EdgeSpec("b", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("a", "transformer_block"), NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")],
               version="unsupported-v0")
    yield spec([NodeSpec("a", "transformer_block"), NodeSpec("output", "output")],
               [EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block")],
               [EdgeSpec("input", "a")])
    yield spec([NodeSpec("input", "input"), NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "conv"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("input", "missing"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")],
               [EdgeSpec("input", "a", source_port="bad"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("a", "input"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("a", "output"), EdgeSpec("output", "a")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("b", "identity"), NodeSpec("output", "output")],
               [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("s", "sum"),
                NodeSpec("output", "output")], [EdgeSpec("input", "s", target_port="in0"),
                                                 EdgeSpec("s", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("ident", "identity"), NodeSpec("s", "sum"),
                NodeSpec("output", "output")],
               [EdgeSpec("input", "ident"), EdgeSpec("ident", "s", target_port="in0"),
                EdgeSpec("ident", "s", target_port="in2"), EdgeSpec("s", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")],
               config={**cfg, "num_heads": 3})
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")],
               config={**cfg, "activation": "tanh"})
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "residual_adapter"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block", {"extra": 1}),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    yield spec([NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                NodeSpec("output", "output")], [EdgeSpec("input", "a"), EdgeSpec("a", "output")],
               config={**cfg, "vocab_size": "37"})


def test_invalid_graph_cases_rejected():
    for spec in invalid_specs():
        with pytest.raises(GraphValidationError):
            validate_graph_spec(spec)
    parent = make_parent()
    spec, _ = base_spec(parent)
    with pytest.raises(GraphValidationError):
        validate_graph_spec(spec, max_parameters=10)
    huge_cfg = {**asdict(parent.config), "vocab_size": 50000, "hidden_size": 256, "num_heads": 2}
    huge = GraphSpec.create(huge_cfg, [NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
                                       NodeSpec("output", "output")],
                            [EdgeSpec("input", "a"), EdgeSpec("a", "output")])
    with pytest.raises(GraphValidationError):
        validate_graph_spec(huge)


def test_review_finding_node_ids_reject_dots_and_reserved_names():
    parent = make_parent()
    cfg = asdict(parent.config)
    for bad_id in ("block.0", "parameters", "training", "modules", "state_dict", "class", "_hidden"):
        nodes = [NodeSpec("input", "input"), NodeSpec(bad_id, "identity"),
                 NodeSpec("output", "output")]
        edges = [EdgeSpec("input", bad_id), EdgeSpec(bad_id, "output")]
        with pytest.raises(GraphValidationError):
            validate_graph_spec(GraphSpec.create(cfg, nodes, edges))


def test_review_finding_from_transformer_preserves_global_rng_state():
    parent = make_parent(seed=61)
    torch.manual_seed(1234)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    model = GraphCodeModel.from_transformer(parent)
    assert model.param_count() == parent.param_count()
    assert torch.equal(cpu_before, torch.get_rng_state())
    if cuda_before is not None:
        assert all(torch.equal(a, b) for a, b in zip(cuda_before, torch.cuda.get_rng_state_all()))


def test_review_finding_duplicate_keys_rejected_before_serialization():
    parent = make_parent()
    cfg = asdict(parent.config)
    dup_cfg = list(cfg.items()) + [("hidden_size", cfg["hidden_size"])]
    nodes = [NodeSpec("input", "input"), NodeSpec("a", "transformer_block"),
             NodeSpec("output", "output")]
    edges = [EdgeSpec("input", "a"), EdgeSpec("a", "output")]
    with pytest.raises(ValueError):
        GraphSpec(GRAPH_SCHEMA_VERSION, dup_cfg, tuple(nodes), tuple(edges))
    with pytest.raises(ValueError):
        NodeSpec("a", "residual_adapter", [("width", 4), ("width", 5)])
    with pytest.raises(ValueError):
        GraphSpec(GRAPH_SCHEMA_VERSION, [(1, "x")], tuple(nodes), tuple(edges))
    spec = GraphSpec.create(cfg, nodes, edges)
    edge = spec.edges[0]
    dup_id_edges = [EdgeSpec("input", "a", id="same"), EdgeSpec("a", "output", id="same")]
    with pytest.raises(GraphValidationError):
        validate_graph_spec(GraphSpec.create(cfg, nodes, dup_id_edges))
    with pytest.raises(GraphValidationError):
        validate_graph_spec(GraphSpec.create(
            cfg, nodes, [EdgeSpec("input", "a", id="bad.id"), EdgeSpec("a", "output")]))
    assert edge.id and edge.edge_id == edge.id


def test_review_finding_topology_is_authoritative_for_num_layers():
    parent = make_parent()
    cfg = asdict(parent.config)
    cfg["num_layers"] = 99
    nodes = [NodeSpec("input", "input"), NodeSpec("only", "transformer_block"),
             NodeSpec("output", "output")]
    edges = [EdgeSpec("input", "only"), EdgeSpec("only", "output")]
    spec = GraphSpec.create(cfg, nodes, edges)
    model = GraphCodeModel(spec)
    assert model.config.num_layers == 1
    assert sum(node.type == "transformer_block" for node in model.graph.nodes) == 1
    x, y = make_batch(V=cfg["vocab_size"])
    logits, loss = model(x, y)
    assert logits.shape == (x.size(0), x.size(1), cfg["vocab_size"])
    assert loss is not None


def test_review_finding_sum_node_validates_dtype_and_device():
    from seedcode.neural_graph.nodes import SumNode
    sum_node = SumNode()
    with pytest.raises(ValueError):
        sum_node([])
    with pytest.raises(ValueError):
        sum_node([torch.ones(2, 2), torch.ones(2, 2, dtype=torch.float64)])
    with pytest.raises(ValueError):
        sum_node([torch.ones(2, 2), torch.ones(3, 2)])
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            sum_node([torch.ones(2, 2), torch.ones(2, 2, device="cuda")])
        out = sum_node([torch.ones(2, 2, device="cuda"), torch.ones(2, 2, device="cuda")])
        assert out.device.type == "cuda"


def test_review_finding_checkpoint_is_weights_only_safe(tmp_path):
    parent = make_parent(seed=71)
    model = GraphCodeModel.from_transformer(parent)
    path = tmp_path / "graph_weights_only.pt"
    model.save(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["graph_sha256"] == model.graph.sha256
    loaded = GraphCodeModel.load(path)
    model.eval(); loaded.eval()
    x, y = make_batch(seed=72)
    with torch.no_grad():
        assert torch.allclose(model(x, y)[0], loaded(x, y)[0], atol=1e-6, rtol=1e-5)


def test_review_finding_graph_execution_is_consolidated(monkeypatch):
    parent = make_parent(seed=81)
    model = GraphCodeModel.from_transformer(parent)
    calls = []
    original = model._compiled.execute_hidden

    def wrapped(x):
        calls.append(tuple(x.shape))
        return original(x)

    monkeypatch.setattr(model._compiled, "execute_hidden", wrapped)
    hidden = torch.randn(2, 5, parent.config.hidden_size)
    out = model._run_hidden(hidden)
    assert calls == [(2, 5, parent.config.hidden_size)]
    assert out.shape == hidden.shape


def test_m3_optimizer_state_module_is_implemented():
    from seedcode.neural_graph import optimizer_state
    assert callable(optimizer_state.migrate_optimizer_state)
    assert callable(optimizer_state.rebuild_adamw_optimizer)
