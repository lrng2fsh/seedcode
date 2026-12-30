"""Frozen experimental protocol for M4 matched-budget graph benchmarking."""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.core.config import ModelConfig
from seedcode.neural_graph.budgets import ResourceBudget
from seedcode.neural_graph.mutation import insert_identity_block
from seedcode.neural_graph.schema import EdgeSpec, GraphSpec, NodeSpec, canonical_json

PROTOCOL_SCHEMA_VERSION = "adaptive-neural-graph-m4-protocol-v1"
ARMS = ("A", "B", "C", "D", "E", "F")
ARM_DEFINITIONS: dict[str, dict[str, str]] = {
    "A": {"name": "fixed_small_transformer",
          "description": "TinyCodeModel at the base (small) topology fixed for the full budget."},
    "B": {"name": "fixed_large_transformer",
          "description": "TinyCodeModel at the final grown capacity fixed from initialization."},
    "C": {"name": "conventional_layer_growth_weight_inheritance",
          "description": (
              "Conventional TinyCodeModel layer-count growth with existing exact-shape "
              "weight inheritance (controlled layer-growth baseline; NOT full SeedCode "
              "population evolution, mutation/crossover/selection search).")},
    "D": {"name": "graph_growth_function_preserving",
          "description": "GraphCodeModel with function-preserving identity-block growth and optimizer migration."},
    "E": {"name": "graph_growth_random_init",
          "description": "Same graph growth schedule as D with freshly random-initialized child models (init control)."},
    "F": {"name": "graph_wrapper_fixed",
          "description": "GraphCodeModel fixed at final capacity (wrapper overhead control for B and growth control for D)."},
}


def _require_positive_int(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_finite(name, value, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class AdaptiveGraphProtocol:
    seeds: tuple[int, ...] = (42, 43, 44)
    max_steps: int = 120
    interval_steps: int = 40
    eval_every: int = 10
    context_length: int = 128
    batch_size: int = 8
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    growth_blocks: int = 2
    max_parameters: int = 5_000_000
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    dropout: float = 0.0
    warmup_steps: int = 0
    min_lr: float = 0.0
    tokenizer_type: str = "training_only_char"
    data_seed: int = 20261230
    train_doc_count: int = 64
    validation_doc_count: int = 16
    development_doc_count: int = 8
    audit_doc_count: int = 8
    final_doc_count: int = 16
    functional_variants: int = 4
    functional_max_tokens: int = 32
    composition_count: int = 8
    deep_count: int = 8
    development_suite_seed: int = 20260101
    audit_suite_seed: int | None = None
    final_suite_seed: int | None = None
    device: str = "cpu"
    budget: ResourceBudget = field(default_factory=ResourceBudget)
    primary_metric: str = "matched_token_validation_loss"
    efficiency_metric: str = "validation_loss_reduction_per_billion_parameter_tokens"
    gate_min_relative_improvement: float = 0.05
    gate_min_paired_seed_fraction: float = 2 / 3
    gate_max_retention_regression: float = 0.05
    gate_zero_baseline_absolute_loss_reduction: float = 0.05
    gate_compute_cap_reference_arm: str = "B"
    gate_compute_cap_multiplier: float = 1.0
    matched_compute_fractions: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    matched_compute_max_mismatch_fraction: float = 0.10
    growth_template: tuple[tuple[int, tuple[dict[str, Any], ...]], ...] = ()
    data_fingerprints: tuple[tuple[str, str], ...] = ()
    suite_fingerprints: tuple[tuple[str, str], ...] = ()
    protocol_sha256: str = ""

    def __post_init__(self):
        seeds = tuple(self.seeds)
        if not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError("seeds must be a non-empty sequence of non-negative integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)
        _require_positive_int("max_steps", self.max_steps)
        _require_positive_int("interval_steps", self.interval_steps)
        _require_positive_int("eval_every", self.eval_every)
        _require_positive_int("context_length", self.context_length)
        _require_positive_int("batch_size", self.batch_size)
        _require_positive_int("hidden_size", self.hidden_size)
        _require_positive_int("num_layers", self.num_layers)
        _require_positive_int("num_heads", self.num_heads)
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        _require_positive_int("growth_blocks", self.growth_blocks, minimum=0)
        if self.growth_blocks > 0 and self.growth_blocks * self.interval_steps >= self.max_steps:
            raise ValueError("Every growth boundary must be before max_steps")
        _require_positive_int("max_parameters", self.max_parameters)
        if self.max_parameters > 5_000_000:
            raise ValueError("The specification caps graph parameters at 5M")
        object.__setattr__(self, "learning_rate",
                           _require_finite("learning_rate", self.learning_rate, positive=True))
        object.__setattr__(self, "weight_decay",
                           _require_finite("weight_decay", self.weight_decay, nonnegative=True))
        object.__setattr__(self, "dropout",
                           _require_finite("dropout", self.dropout, nonnegative=True))
        if self.dropout > 1:
            raise ValueError("dropout must be <= 1")
        _require_positive_int("warmup_steps", self.warmup_steps, minimum=0)
        object.__setattr__(self, "min_lr",
                           _require_finite("min_lr", self.min_lr, nonnegative=True))
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr cannot exceed learning_rate")
        if self.tokenizer_type != "training_only_char":
            raise ValueError("Only training_only_char tokenizer is supported in M4")
        _require_positive_int("data_seed", self.data_seed, minimum=0)
        for name in ("train_doc_count", "validation_doc_count", "development_doc_count",
                     "audit_doc_count", "final_doc_count"):
            _require_positive_int(name, getattr(self, name))
        _require_positive_int("functional_variants", self.functional_variants)
        if self.functional_variants > 32:
            raise ValueError("functional_variants must be <= 32")
        _require_positive_int("functional_max_tokens", self.functional_max_tokens)
        if self.functional_max_tokens > 512:
            raise ValueError("functional_max_tokens must be <= 512")
        _require_positive_int("composition_count", self.composition_count, minimum=4)
        _require_positive_int("deep_count", self.deep_count, minimum=4)
        _require_positive_int("development_suite_seed", self.development_suite_seed, minimum=0)
        for name in ("audit_suite_seed", "final_suite_seed"):
            value = getattr(self, name)
            if value is not None:
                _require_positive_int(name, value, minimum=0)
        if self.audit_suite_seed is not None and self.final_suite_seed is not None:
            if len({self.development_suite_seed, self.audit_suite_seed,
                    self.final_suite_seed}) != 3:
                raise ValueError("Development, audit and final suite seeds must be distinct")
        if self.audit_suite_seed is not None and self.audit_suite_seed == self.development_suite_seed:
            raise ValueError("Audit seed must differ from development suite seed")
        if self.final_suite_seed is not None and self.final_suite_seed == self.development_suite_seed:
            raise ValueError("Final seed must differ from development suite seed")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        budget = self.budget
        if isinstance(budget, Mapping):
            budget = ResourceBudget.from_dict(dict(budget))
        if not isinstance(budget, ResourceBudget):
            raise TypeError("budget must be a ResourceBudget")
        object.__setattr__(self, "budget", budget)
        if self.primary_metric not in ("matched_token_validation_loss",):
            raise ValueError("Unsupported primary metric")
        if self.efficiency_metric not in (
                "validation_loss_reduction_per_billion_parameter_tokens",):
            raise ValueError("Unsupported efficiency metric")
        for name in ("gate_min_relative_improvement", "gate_min_paired_seed_fraction",
                     "gate_max_retention_regression", "gate_compute_cap_multiplier"):
            value = _require_finite(name, getattr(self, name), nonnegative=True)
            object.__setattr__(self, name, value)
        _require_finite("gate_zero_baseline_absolute_loss_reduction",
                        self.gate_zero_baseline_absolute_loss_reduction, nonnegative=True)
        if self.gate_compute_cap_reference_arm not in ARMS:
            raise ValueError("Unknown gate compute cap reference arm")
        fractions = tuple(float(value) for value in self.matched_compute_fractions)
        if (not fractions or any(value <= 0.0 or value > 1.0 for value in fractions)
                or len(set(fractions)) != len(fractions)):
            raise ValueError("matched_compute_fractions must be unique values in (0, 1]")
        object.__setattr__(self, "matched_compute_fractions", tuple(sorted(fractions)))
        tolerance = _require_finite(
            "matched_compute_max_mismatch_fraction",
            self.matched_compute_max_mismatch_fraction, nonnegative=True)
        if tolerance > 1.0:
            raise ValueError("matched_compute_max_mismatch_fraction must be <= 1")
        object.__setattr__(self, "matched_compute_max_mismatch_fraction", tolerance)
        # Normalize frozen structures.
        growth = tuple(
            (int(boundary), tuple(dict(op) for op in ops))
            for boundary, ops in self.growth_template
        )
        object.__setattr__(self, "growth_template", growth)
        data_fps = tuple((str(key), str(value)) for key, value in self.data_fingerprints)
        suite_fps = tuple((str(key), str(value)) for key, value in self.suite_fingerprints)
        object.__setattr__(self, "data_fingerprints", data_fps)
        object.__setattr__(self, "suite_fingerprints", suite_fps)
        if self.protocol_sha256 and self.protocol_sha256 != compute_protocol_sha256(self):
            raise ValueError("Protocol hash mismatch")

    def data_fingerprints_dict(self) -> dict[str, str]:
        return {key: value for key, value in self.data_fingerprints}

    def suite_fingerprints_dict(self) -> dict[str, str]:
        return {key: value for key, value in self.suite_fingerprints}

    def growth_schedule_for_seed(self, seed: int) -> dict[int, tuple[dict[str, Any], ...]]:
        if seed not in self.seeds:
            raise ValueError(f"Seed {seed} is not in the frozen protocol")
        schedule: dict[int, tuple[dict[str, Any], ...]] = {}
        for boundary, ops in self.growth_template:
            clean_ops = []
            for index, op in enumerate(ops):
                item = dict(op)
                item["seed"] = int(seed) * 1000 + int(boundary) + int(index)
                clean_ops.append(item)
            schedule[int(boundary)] = tuple(clean_ops)
        return schedule

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "seeds": list(self.seeds),
            "max_steps": self.max_steps,
            "interval_steps": self.interval_steps,
            "eval_every": self.eval_every,
            "context_length": self.context_length,
            "batch_size": self.batch_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "growth_blocks": self.growth_blocks,
            "max_parameters": self.max_parameters,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "tokenizer_type": self.tokenizer_type,
            "data_seed": self.data_seed,
            "train_doc_count": self.train_doc_count,
            "validation_doc_count": self.validation_doc_count,
            "development_doc_count": self.development_doc_count,
            "audit_doc_count": self.audit_doc_count,
            "final_doc_count": self.final_doc_count,
            "functional_variants": self.functional_variants,
            "functional_max_tokens": self.functional_max_tokens,
            "composition_count": self.composition_count,
            "deep_count": self.deep_count,
            "development_suite_seed": self.development_suite_seed,
            "audit_suite_seed": self.audit_suite_seed,
            "final_suite_seed": self.final_suite_seed,
            "device": self.device,
            "budget": self.budget.to_dict(),
            "primary_metric": self.primary_metric,
            "efficiency_metric": self.efficiency_metric,
            "gate_min_relative_improvement": self.gate_min_relative_improvement,
            "gate_min_paired_seed_fraction": self.gate_min_paired_seed_fraction,
            "gate_max_retention_regression": self.gate_max_retention_regression,
            "gate_zero_baseline_absolute_loss_reduction":
                self.gate_zero_baseline_absolute_loss_reduction,
            "gate_compute_cap_reference_arm": self.gate_compute_cap_reference_arm,
            "gate_compute_cap_multiplier": self.gate_compute_cap_multiplier,
            "matched_compute_fractions": list(self.matched_compute_fractions),
            "matched_compute_max_mismatch_fraction":
                self.matched_compute_max_mismatch_fraction,
            "growth_template": [
                [boundary, [dict(op) for op in ops]]
                for boundary, ops in self.growth_template
            ],
            "data_fingerprints": [[key, value] for key, value in self.data_fingerprints],
            "suite_fingerprints": [[key, value] for key, value in self.suite_fingerprints],
            "protocol_sha256": self.protocol_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdaptiveGraphProtocol":
        if not isinstance(data, Mapping) or data.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
            raise ValueError("Unsupported M4 protocol schema")
        payload = dict(data)
        payload.pop("schema_version", None)
        growth = tuple(
            (int(pair[0]), tuple(dict(op) for op in pair[1]))
            for pair in payload.get("growth_template", ())
        )
        data_fps = tuple((str(pair[0]), str(pair[1]))
                         for pair in payload.get("data_fingerprints", ()))
        suite_fps = tuple((str(pair[0]), str(pair[1]))
                          for pair in payload.get("suite_fingerprints", ()))
        protocol = cls(
            seeds=tuple(payload["seeds"]),
            max_steps=payload["max_steps"],
            interval_steps=payload["interval_steps"],
            eval_every=payload["eval_every"],
            context_length=payload["context_length"],
            batch_size=payload["batch_size"],
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            num_heads=payload["num_heads"],
            growth_blocks=payload["growth_blocks"],
            max_parameters=payload["max_parameters"],
            learning_rate=payload["learning_rate"],
            weight_decay=payload["weight_decay"],
            dropout=payload["dropout"],
            warmup_steps=payload["warmup_steps"],
            min_lr=payload["min_lr"],
            tokenizer_type=payload["tokenizer_type"],
            data_seed=payload["data_seed"],
            train_doc_count=payload["train_doc_count"],
            validation_doc_count=payload["validation_doc_count"],
            development_doc_count=payload["development_doc_count"],
            audit_doc_count=payload["audit_doc_count"],
            final_doc_count=payload["final_doc_count"],
            functional_variants=payload["functional_variants"],
            functional_max_tokens=payload["functional_max_tokens"],
            composition_count=payload["composition_count"],
            deep_count=payload["deep_count"],
            development_suite_seed=payload["development_suite_seed"],
            audit_suite_seed=payload.get("audit_suite_seed"),
            final_suite_seed=payload.get("final_suite_seed"),
            device=payload["device"],
            budget=ResourceBudget.from_dict(payload.get("budget")),
            primary_metric=payload.get("primary_metric", "matched_token_validation_loss"),
            efficiency_metric=payload.get(
                "efficiency_metric",
                "validation_loss_reduction_per_billion_parameter_tokens"),
            gate_min_relative_improvement=payload.get("gate_min_relative_improvement", 0.05),
            gate_min_paired_seed_fraction=payload.get("gate_min_paired_seed_fraction", 2 / 3),
            gate_max_retention_regression=payload.get("gate_max_retention_regression", 0.05),
            gate_zero_baseline_absolute_loss_reduction=payload.get(
                "gate_zero_baseline_absolute_loss_reduction", 0.05),
            gate_compute_cap_reference_arm=payload.get("gate_compute_cap_reference_arm", "B"),
            gate_compute_cap_multiplier=payload.get("gate_compute_cap_multiplier", 1.0),
            matched_compute_fractions=tuple(payload.get(
                "matched_compute_fractions", (0.2, 0.4, 0.6, 0.8, 1.0))),
            matched_compute_max_mismatch_fraction=payload.get(
                "matched_compute_max_mismatch_fraction", 0.10),
            growth_template=growth,
            data_fingerprints=data_fps,
            suite_fingerprints=suite_fps,
            protocol_sha256=payload.get("protocol_sha256", ""),
        )
        if payload.get("protocol_sha256") != compute_protocol_sha256(protocol):
            raise ValueError("Protocol content hash mismatch")
        return protocol


def protocol_payload(protocol: AdaptiveGraphProtocol) -> dict[str, Any]:
    payload = protocol.to_dict()
    payload.pop("protocol_sha256", None)
    payload.pop("schema_version", None)
    return payload


def compute_protocol_sha256(protocol: AdaptiveGraphProtocol) -> str:
    payload = protocol_payload(protocol)
    payload_sha = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    schema_prefix = hashlib.sha256(PROTOCOL_SCHEMA_VERSION.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{schema_prefix}:{payload_sha}".encode("utf-8")).hexdigest()


def _growth_template(protocol: AdaptiveGraphProtocol) -> tuple[tuple[int, tuple[dict[str, Any], ...]], ...]:
    cfg = ModelConfig(
        vocab_size=1, context_length=protocol.context_length,
        hidden_size=protocol.hidden_size, num_layers=protocol.num_layers,
        num_heads=protocol.num_heads, dropout=protocol.dropout, activation="gelu")
    nodes = [NodeSpec("input", "input")]
    nodes += [NodeSpec(f"block_{i}", "transformer_block") for i in range(protocol.num_layers)]
    nodes.append(NodeSpec("output", "output"))
    ids = [node.id for node in nodes]
    edges = [EdgeSpec(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
    graph = GraphSpec.create(
        {"vocab_size": cfg.vocab_size, "context_length": cfg.context_length,
         "hidden_size": cfg.hidden_size, "num_layers": cfg.num_layers,
         "num_heads": cfg.num_heads, "dropout": cfg.dropout,
         "activation": cfg.activation},
        nodes, edges)
    template = []
    for block_index in range(protocol.growth_blocks):
        boundary = (block_index + 1) * protocol.interval_steps
        edge = next(edge for edge in graph.edges if edge.source == "input")
        new_graph, _record = insert_identity_block(graph, edge.id, seed=0)
        template.append((boundary, ({"operation": "insert_identity_block",
                                     "edge_id": edge.id, "seed": 0},)))
        graph = new_graph
    return tuple(template)


def create_protocol(**settings: Any) -> AdaptiveGraphProtocol:
    """Create and freeze a complete protocol, including data and suite hashes."""
    from seedcode.experiments.adaptive_graph.data import build_dataset_bundle
    from seedcode.experiments.adaptive_graph.evaluation import suite_fingerprints

    settings = dict(settings)
    # Freeze audit/final seeds before any evaluation; random fresh seeds when absent.
    used = set(settings.get("seeds", (42, 43, 44)))
    dev_seed = int(settings.get("development_suite_seed", 20260101))
    audit_seed = settings.get("audit_suite_seed")
    final_seed = settings.get("final_suite_seed")
    if audit_seed is None:
        audit_seed = secrets.randbelow(2 ** 31 - 2) + 1
        while audit_seed in (dev_seed, final_seed):
            audit_seed = secrets.randbelow(2 ** 31 - 2) + 1
        settings["audit_suite_seed"] = audit_seed
    if final_seed is None:
        final_seed = secrets.randbelow(2 ** 31 - 2) + 1
        while final_seed in (dev_seed, audit_seed):
            final_seed = secrets.randbelow(2 ** 31 - 2) + 1
        settings["final_suite_seed"] = final_seed
    provisional = AdaptiveGraphProtocol(**settings)
    template = _growth_template(provisional)
    provisional = replace(provisional, growth_template=template)
    bundle = build_dataset_bundle(provisional, verify=False)
    suite_fps = suite_fingerprints(provisional)
    finalized = replace(
        provisional,
        data_fingerprints=tuple(sorted(bundle.fingerprints.items())),
        suite_fingerprints=tuple(sorted(suite_fps.items())),
    )
    sha = compute_protocol_sha256(finalized)
    return replace(finalized, protocol_sha256=sha)


def save_protocol(protocol: AdaptiveGraphProtocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(protocol.to_dict(), indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def load_protocol(workspace_or_path: str | Path) -> AdaptiveGraphProtocol:
    path = Path(workspace_or_path)
    if path.is_dir():
        path = path / "protocol.json"
    if not path.exists():
        raise FileNotFoundError(f"Protocol file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return AdaptiveGraphProtocol.from_dict(data)
