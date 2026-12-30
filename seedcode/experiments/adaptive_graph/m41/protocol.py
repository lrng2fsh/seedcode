"""Frozen M4.1 protocol configuration."""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.neural_graph.budgets import ResourceBudget
from seedcode.neural_graph.schema import canonical_json

M41_PROTOCOL_SCHEMA_VERSION = "adaptive-neural-graph-m4.1-protocol-v1"
M41_ARMS = (
    "fixed_arch",
    "fixed_migration",
    "scheduled_graph",
    "plateau_graph",
    "targeted_adapter_graph",
    "scheduled_conventional",
)
M41_ARM_DEFINITIONS = {
    "fixed_arch": {
        "name": "fixed_architecture",
        "description": "Fixed small TinyCodeModel; no structural growth and no boundary optimizer rebuild.",
    },
    "fixed_migration": {
        "name": "fixed_optimizer_migration_control",
        "description": "Fixed small TinyCodeModel with interval optimizer rebuild+migration only (no growth).",
    },
    "scheduled_graph": {
        "name": "scheduled_graph_growth",
        "description": "GraphCodeModel scheduled function-preserving identity-block growth + optimizer migration.",
    },
    "plateau_graph": {
        "name": "plateau_graph_growth",
        "description": "GraphCodeModel plateau-triggered function-preserving identity-block growth + optimizer migration.",
    },
    "targeted_adapter_graph": {
        "name": "targeted_adapter_graph_growth",
        "description": "GraphCodeModel plateau-triggered targeted residual-adapter growth + optimizer migration.",
    },
    "scheduled_conventional": {
        "name": "scheduled_conventional_function_preserving",
        "description": "TinyCodeModel conventional function-preserving zero-output block growth without graph execution.",
    },
}


def _int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _num(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not (value == value) or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class M41Protocol:
    seeds: tuple[int, ...] = (52, 53, 54)
    max_difficulty: int = 3
    train_examples_per_level: int = 24
    development_examples_per_level: int = 8
    audit_examples_per_level: int = 8
    final_examples_per_level: int = 8
    data_seed: int = 20270101
    development_seed: int = 20270102
    audit_seed: int | None = None
    final_seed: int | None = None
    context_length: int = 128
    batch_size: int = 8
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.0
    max_parameters: int = 5_000_000
    max_steps: int = 300
    eval_every: int = 25
    mastery_threshold: float = 0.80
    retention_floor: float = 0.50
    plateau_patience: int = 3
    plateau_min_improvement: float = 0.01
    scheduled_growth_steps: tuple[int, ...] = (100, 200)
    adapter_width: int = 8
    max_growth_events: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 10
    min_lr: float = 0.0
    functional_max_tokens: int = 16
    budget: ResourceBudget = field(default_factory=lambda: ResourceBudget(
        max_parameter_tokens=1_000_000_000,
        max_estimated_flops=10_000_000_000,
        max_wall_seconds=3600.0,
        max_disk_mb=256.0,
        max_memory_mb=4096.0,
    ))
    device: str = "cpu"
    data_fingerprints: tuple[tuple[str, str], ...] = ()
    protocol_sha256: str = ""

    def __post_init__(self):
        seeds = tuple(self.seeds)
        if not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError("seeds must be non-negative integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)
        for name in ("max_difficulty", "train_examples_per_level",
                     "development_examples_per_level", "audit_examples_per_level",
                     "final_examples_per_level", "context_length", "batch_size",
                     "hidden_size", "num_layers", "num_heads", "max_parameters",
                     "max_steps", "eval_every", "plateau_patience",
                     "adapter_width", "max_growth_events"):
            _int(getattr(self, name), name)
        _int(self.max_growth_events, "max_growth_events", minimum=0)
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        for name in ("dropout", "mastery_threshold", "retention_floor",
                     "plateau_min_improvement"):
            value = _num(getattr(self, name), name, nonnegative=True)
            object.__setattr__(self, name, value)
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be in [0, 1]")
        if not 0 < self.mastery_threshold <= 1 or not 0 <= self.retention_floor <= 1:
            raise ValueError("Invalid mastery/retention thresholds")
        for name in ("data_seed", "development_seed"):
            _int(getattr(self, name), name, minimum=0)
        for name in ("audit_seed", "final_seed"):
            value = getattr(self, name)
            if value is not None:
                _int(value, name, minimum=0)
        if self.audit_seed is not None and self.final_seed is not None:
            if len({self.data_seed, self.development_seed, self.audit_seed,
                    self.final_seed}) != 4:
                raise ValueError("M4.1 data split seeds must be distinct")
        schedule = tuple(int(v) for v in self.scheduled_growth_steps)
        if (not schedule or any(v <= 0 or v >= self.max_steps for v in schedule)
                or len(schedule) != len(set(schedule)) or list(schedule) != sorted(schedule)):
            raise ValueError("scheduled_growth_steps must be sorted unique positive steps < max_steps")
        object.__setattr__(self, "scheduled_growth_steps", schedule)
        object.__setattr__(self, "learning_rate",
                           _num(self.learning_rate, "learning_rate", positive=True))
        object.__setattr__(self, "weight_decay",
                           _num(self.weight_decay, "weight_decay", nonnegative=True))
        _int(self.warmup_steps, "warmup_steps", minimum=0)
        object.__setattr__(self, "min_lr", _num(self.min_lr, "min_lr", nonnegative=True))
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr must not exceed learning_rate")
        _int(self.functional_max_tokens, "functional_max_tokens")
        budget = self.budget
        if isinstance(budget, Mapping):
            budget = ResourceBudget.from_dict(dict(budget))
        if not isinstance(budget, ResourceBudget):
            raise TypeError("budget must be a ResourceBudget")
        object.__setattr__(self, "budget", budget)
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")
        fps = tuple((str(k), str(v)) for k, v in self.data_fingerprints)
        object.__setattr__(self, "data_fingerprints", fps)
        if self.protocol_sha256 and self.protocol_sha256 != compute_m41_protocol_sha256(self):
            raise ValueError("M4.1 protocol hash mismatch")

    def data_fingerprints_dict(self) -> dict[str, str]:
        return {key: value for key, value in self.data_fingerprints}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": M41_PROTOCOL_SCHEMA_VERSION,
            "seeds": list(self.seeds),
            "max_difficulty": self.max_difficulty,
            "train_examples_per_level": self.train_examples_per_level,
            "development_examples_per_level": self.development_examples_per_level,
            "audit_examples_per_level": self.audit_examples_per_level,
            "final_examples_per_level": self.final_examples_per_level,
            "data_seed": self.data_seed,
            "development_seed": self.development_seed,
            "audit_seed": self.audit_seed,
            "final_seed": self.final_seed,
            "context_length": self.context_length,
            "batch_size": self.batch_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "max_parameters": self.max_parameters,
            "max_steps": self.max_steps,
            "eval_every": self.eval_every,
            "mastery_threshold": self.mastery_threshold,
            "retention_floor": self.retention_floor,
            "plateau_patience": self.plateau_patience,
            "plateau_min_improvement": self.plateau_min_improvement,
            "scheduled_growth_steps": list(self.scheduled_growth_steps),
            "adapter_width": self.adapter_width,
            "max_growth_events": self.max_growth_events,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "functional_max_tokens": self.functional_max_tokens,
            "budget": self.budget.to_dict(),
            "device": self.device,
            "data_fingerprints": [[k, v] for k, v in self.data_fingerprints],
            "protocol_sha256": self.protocol_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M41Protocol":
        if not isinstance(data, Mapping) or data.get("schema_version") != M41_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("Unsupported M4.1 protocol schema")
        payload = dict(data)
        protocol = cls(
            seeds=tuple(payload["seeds"]),
            max_difficulty=payload["max_difficulty"],
            train_examples_per_level=payload["train_examples_per_level"],
            development_examples_per_level=payload["development_examples_per_level"],
            audit_examples_per_level=payload["audit_examples_per_level"],
            final_examples_per_level=payload["final_examples_per_level"],
            data_seed=payload["data_seed"],
            development_seed=payload["development_seed"],
            audit_seed=payload.get("audit_seed"),
            final_seed=payload.get("final_seed"),
            context_length=payload["context_length"],
            batch_size=payload["batch_size"],
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            num_heads=payload["num_heads"],
            dropout=payload["dropout"],
            max_parameters=payload["max_parameters"],
            max_steps=payload["max_steps"],
            eval_every=payload["eval_every"],
            mastery_threshold=payload["mastery_threshold"],
            retention_floor=payload["retention_floor"],
            plateau_patience=payload["plateau_patience"],
            plateau_min_improvement=payload["plateau_min_improvement"],
            scheduled_growth_steps=tuple(payload["scheduled_growth_steps"]),
            adapter_width=payload["adapter_width"],
            max_growth_events=payload["max_growth_events"],
            learning_rate=payload["learning_rate"],
            weight_decay=payload["weight_decay"],
            warmup_steps=payload["warmup_steps"],
            min_lr=payload["min_lr"],
            functional_max_tokens=payload["functional_max_tokens"],
            budget=ResourceBudget.from_dict(payload.get("budget")),
            device=payload["device"],
            data_fingerprints=tuple((p[0], p[1]) for p in payload.get("data_fingerprints", ())),
            protocol_sha256=payload.get("protocol_sha256", ""),
        )
        if payload.get("protocol_sha256") != compute_m41_protocol_sha256(protocol):
            raise ValueError("M4.1 protocol hash mismatch")
        return protocol


def compute_m41_protocol_sha256(protocol: M41Protocol) -> str:
    payload = protocol.to_dict()
    payload.pop("protocol_sha256", None)
    payload.pop("schema_version", None)
    body = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    prefix = hashlib.sha256(M41_PROTOCOL_SCHEMA_VERSION.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{prefix}:{body}".encode("utf-8")).hexdigest()


def create_m41_protocol(**settings: Any) -> M41Protocol:
    from seedcode.experiments.adaptive_graph.m41.tasks import build_m41_data
    settings = dict(settings)
    used = set(settings.get("seeds", (52, 53, 54)))
    dev_seed = int(settings.get("development_seed", 20270102))
    data_seed = int(settings.get("data_seed", 20270101))
    audit_seed = settings.get("audit_seed")
    final_seed = settings.get("final_seed")
    used_seeds = {data_seed, dev_seed}
    if audit_seed is None:
        audit_seed = secrets.randbelow(2 ** 31 - 2) + 1
        while audit_seed in used_seeds:
            audit_seed = secrets.randbelow(2 ** 31 - 2) + 1
        settings["audit_seed"] = audit_seed
        used_seeds.add(audit_seed)
    if final_seed is None:
        final_seed = secrets.randbelow(2 ** 31 - 2) + 1
        while final_seed in used_seeds:
            final_seed = secrets.randbelow(2 ** 31 - 2) + 1
        settings["final_seed"] = final_seed
    provisional = M41Protocol(**settings)
    data = build_m41_data(provisional)
    finalized = replace(
        provisional,
        data_fingerprints=(
            ("dataset", data.dataset_sha256),
            ("split", data.split_sha256),
            ("tokenizer", data.tokenizer_sha256),
        ))
    sha = compute_m41_protocol_sha256(finalized)
    return replace(finalized, protocol_sha256=sha)


def save_m41_protocol(protocol: M41Protocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(protocol.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_m41_protocol(path: str | Path) -> M41Protocol:
    path = Path(path)
    if path.is_dir():
        path = path / "protocol.json"
    return M41Protocol.from_dict(json.loads(path.read_text(encoding="utf-8")))
