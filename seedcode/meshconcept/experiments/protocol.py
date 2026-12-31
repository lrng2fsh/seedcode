"""Frozen, pre-registered Phase 1 research protocol (M0–M2 + retention).

The protocol fixes numerical domains, rounding, suite definitions, training
budgets, evaluation thresholds and the promotion decision rule before any
formal benchmark is executed.  It embeds dataset and suite fingerprints and a
content hash.  Thresholds must not be changed after observing results.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.config import MeshConceptConfig, MicroArchitectureConfig
from seedcode.meshconcept.datasets.arithmetic import (
    PRIMITIVE_OPS, build_primitive_datasets, primitive_dataset_fingerprints,
)
from seedcode.meshconcept.datasets.expressions import (
    MIN_ABS_DENOMINATOR, generate_standard_suites, suite_fingerprints,
)
from seedcode.meshconcept.persistence import canonical_json, sha256_bytes

PROTOCOL_SCHEMA_VERSION = "meshconcept-protocol-v1"

DEFAULT_ARCHITECTURE = {
    "input_dim": 8, "hidden_dim": 16, "output_dim": 8,
    "num_hidden_layers": 2, "activation": "relu",
}
DEFAULT_BASELINE_ARCHITECTURES = {
    "monolithic": {
        "kind": "monolithic", "op_names": list(PRIMITIVE_OPS),
        "input_dim": 8, "output_dim": 8, "hidden_dim": 62,
        "num_hidden_layers": 2, "activation": "relu",
    },
    "modular": {
        "kind": "modular_moe", "op_names": list(PRIMITIVE_OPS),
        "input_dim": 8, "output_dim": 8, "trunk_hidden": 16,
        "trunk_layers": 2, "head_hidden": 20, "activation": "relu",
    },
}
DEFAULT_DOMAIN = {
    "train_min": -10, "train_max": 10,
    "extrapolation_min": -20, "extrapolation_max": 20,
    "min_abs_denominator": 0.5,
    "rounding": "round_half_away_from_zero",
    "division_primitive_min_abs_denominator": 1.0,
}
DEFAULT_SUITE_COUNTS = {
    "comp_suite_count": 300,
    "depth_suite_count": 300,
    "retention_suite_count": 300,
    "m1_suite_count": 200,
    "m1_diamond_count": 300,
    "extrapolation_count_per_op": 500,
    "primitive_train_fraction": 0.6,
    "primitive_val_fraction": 0.15,
}
DEFAULT_DEFINITIONS = {
    "add_sub_in_domain_exact_match": (
        "Mean exact-match accuracy (after round-half-away-from-zero) on the held-out "
        "in-domain test split of the add and sub primitives."),
    "heldout_composition_exact_match": (
        "Unweighted mean exact-match accuracy over suites comp_observed_combos, "
        "comp_unseen_combos and comp_unseen_structures (in-domain, held-out operands)."),
    "heldout_unseen_combination_and_structure_exact_match": (
        "Unweighted mean exact-match accuracy over comp_unseen_combos and "
        "comp_unseen_structures."),
    "depth_curve": "Per-depth exact-match accuracy over depth_2, depth_3, depth_4 suites.",
    "extrapolation_exact_match": (
        "Exact-match accuracy on held-out operands outside the training range "
        "(primitive extrapolation and comp_extrapolation suites)."),
    "generalization_gap_primitive": (
        "Mean over primitives of (in-domain test exact-match - extrapolation exact-match)."),
    "generalization_gap_composition": (
        "comp_observed_combos exact-match - comp_unseen_structures exact-match."),
    "old_capability_retention": (
        "For each old primitive: held-out in-domain exact-match after new-capability "
        "learning divided by exact-match before (undefined if before == 0); system "
        "retention is the unweighted mean over the five old primitives."),
    "retention_combined_exact_match": (
        "Exact-match on suite retention_combined, whose expressions mix old and new "
        "capabilities (system-level composition after adding the new capabilities)."),
    "active_parameters_per_call": (
        "Trainable parameters whose weights participate in one model invocation. "
        "MeshConcept: 552 (one micro-model). Monolithic: all parameters. Modular: "
        "shared trunk + one selected head."),
    "primary_advantage_composition": (
        "Mesh heldout_composition_exact_match minus the strongest non-mesh neural "
        "baseline mean on the same suite, paired by seed."),
    "primary_advantage_retention": (
        "Mesh old_capability_retention minus the strongest sequential monolithic "
        "baseline retention, paired by seed."),
    "primary_advantage_active_parameters": (
        "Mesh active parameters per call divided by Baseline A active parameters per "
        "call, with total parameter budgets within the pre-registered tolerance."),
}
DEFAULT_THRESHOLDS = {
    "add_sub_in_domain_exact_match_min": 0.99,
    "heldout_composition_exact_match_min": 0.95,
    "frozen_checkpoint_unchanged": True,
    "max_isolated_frozen_degradation": 0.0,
    "reproducibility": {
        "require_all_seeds_meet_accuracy_thresholds": True,
        "require_seed42_retrain_hash_match": True,
    },
    "advantage": {
        "rule": "at_least_one_primary_metric",
        "composition": {
            "min_absolute_improvement": 0.05,
            "min_positive_seed_fraction": 0.8,
            "comparator": "strongest_non_mesh_neural_baseline_mean",
        },
        "retention": {
            "min_absolute_improvement": 0.05,
            "min_positive_seed_fraction": 0.8,
            "comparator": "strongest_sequential_monolithic_mean",
        },
        "active_parameters": {
            "max_fraction_of_baseline_a_active_params": 0.25,
            "max_total_parameter_budget_difference_fraction": 0.10,
            "comparator": "monolithic",
        },
    },
}


def _require_int(name: str, value: Any, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class MeshProtocol:
    protocol_id: str = "meshconcept-phase1-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    steps: int = 1000
    composition_steps: int = 250
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    eval_every: int = 100
    dataset_seed: int = 20261231
    suite_seed: int = 20261232
    matched_examples_multiplier: int = 10
    retention_old_ops: tuple[str, ...] = ("add", "sub", "mul", "abs", "neg")
    retention_new_ops: tuple[str, ...] = ("div", "min", "max", "gt", "lt")
    architecture: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_ARCHITECTURE))
    baselines: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_BASELINE_ARCHITECTURES)))
    domain: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_DOMAIN))
    suite_counts: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_SUITE_COUNTS))
    thresholds: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_THRESHOLDS)))
    definitions: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_DEFINITIONS))
    dataset_fingerprints: dict[str, str] = field(default_factory=dict)
    suite_fingerprints: dict[str, str] = field(default_factory=dict)
    protocol_sha256: str = ""

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError("seeds must be non-negative integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)
        for name in ("steps", "batch_size", "eval_every", "dataset_seed", "suite_seed",
                     "matched_examples_multiplier"):
            _require_int(name, getattr(self, name), minimum=0 if name in (
                "dataset_seed", "suite_seed") else 1)
        _require_int("composition_steps", self.composition_steps, minimum=0)
        if self.optimizer not in ("adamw", "adam", "sgd"):
            raise ValueError("unsupported optimizer")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("unsupported scheduler")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid learning rate or weight decay")
        old = tuple(self.retention_old_ops)
        new = tuple(self.retention_new_ops)
        if set(old) & set(new) or set(old) | set(new) != set(PRIMITIVE_OPS):
            raise ValueError("retention old/new operation sets must partition the primitives")
        object.__setattr__(self, "retention_old_ops", old)
        object.__setattr__(self, "retention_new_ops", new)
        if self.domain.get("rounding") != "round_half_away_from_zero":
            raise ValueError("protocol requires round_half_away_from_zero rounding")
        if self.domain.get("min_abs_denominator") != MIN_ABS_DENOMINATOR:
            raise ValueError("protocol denominator guard does not match implementation")
        if self.domain.get("division_primitive_min_abs_denominator") != 1.0:
            raise ValueError("protocol primitive denominator guard must be 1.0")
        for key in ("add_sub_in_domain_exact_match_min", "heldout_composition_exact_match_min"):
            value = float(self.thresholds[key])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"threshold {key} must be within [0, 1]")
        if self.protocol_sha256 and self.protocol_sha256 != compute_protocol_sha256(self):
            raise ValueError("protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["retention_old_ops"] = list(self.retention_old_ops)
        data["retention_new_ops"] = list(self.retention_new_ops)
        data["schema_version"] = PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MeshProtocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported MeshConcept protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("protocol is missing protocol_sha256")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["retention_old_ops"] = tuple(kwargs.get("retention_old_ops", ()))
        kwargs["retention_new_ops"] = tuple(kwargs.get("retention_new_ops", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_protocol_sha256(protocol):
            raise ValueError("protocol content hash mismatch")
        return protocol

    def architecture_config(self) -> MicroArchitectureConfig:
        return MicroArchitectureConfig.from_dict(self.architecture)

    def run_config(self, *, device: str = "cpu", name: str | None = None) -> MeshConceptConfig:
        old = list(self.retention_old_ops)
        new = list(self.retention_new_ops)
        return MeshConceptConfig(
            name=name or self.protocol_id,
            seeds=self.seeds,
            device=device,
            steps=self.steps,
            composition_steps=self.composition_steps,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            eval_every=self.eval_every,
            dataset_seed=self.dataset_seed,
            suite_seed=self.suite_seed,
            architecture=self.architecture_config(),
            matched_examples_multiplier=self.matched_examples_multiplier,
            retention_old_ops=tuple(old),
            retention_new_ops=tuple(new),
            protocol_id=self.protocol_id,
        )


def protocol_payload(protocol: MeshProtocol) -> dict[str, Any]:
    payload = protocol.to_dict()
    payload.pop("protocol_sha256", None)
    payload.pop("schema_version", None)
    return payload


def compute_protocol_sha256(protocol: MeshProtocol) -> str:
    prefix = sha256_bytes(PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(canonical_json(protocol_payload(protocol)).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


def compute_fingerprints(protocol: MeshProtocol) -> tuple[dict[str, str], dict[str, str]]:
    domain = protocol.domain
    counts = protocol.suite_counts
    datasets = build_primitive_datasets(
        protocol.dataset_seed,
        train_min=int(domain["train_min"]), train_max=int(domain["train_max"]),
        train_fraction=float(counts["primitive_train_fraction"]),
        val_fraction=float(counts["primitive_val_fraction"]),
        extrapolation_count=int(counts["extrapolation_count_per_op"]),
        extrapolation_min=int(domain["extrapolation_min"]),
        extrapolation_max=int(domain["extrapolation_max"]),
    )
    suites = generate_standard_suites(
        suite_seed=protocol.suite_seed,
        comp_suite_count=int(counts["comp_suite_count"]),
        depth_suite_count=int(counts["depth_suite_count"]),
        retention_suite_count=int(counts["retention_suite_count"]),
        m1_suite_count=int(counts["m1_suite_count"]),
        m1_diamond_count=int(counts["m1_diamond_count"]),
        train_min=int(domain["train_min"]), train_max=int(domain["train_max"]),
        extrapolation_min=int(domain["extrapolation_min"]),
        extrapolation_max=int(domain["extrapolation_max"]),
        min_abs_denominator=float(domain["min_abs_denominator"]),
    )
    return primitive_dataset_fingerprints(datasets), suite_fingerprints(suites)


def verify_protocol_fingerprints(protocol: MeshProtocol) -> None:
    dataset_fps, suite_fps = compute_fingerprints(protocol)
    if dataset_fps != protocol.dataset_fingerprints:
        raise ValueError("dataset fingerprints do not match the pre-registered protocol")
    if suite_fps != protocol.suite_fingerprints:
        raise ValueError("suite fingerprints do not match the pre-registered protocol")


def create_protocol(**overrides: Any) -> MeshProtocol:
    """Create a complete frozen protocol, including dataset/suite fingerprints and hash."""
    defaults: dict[str, Any] = {
        "protocol_id": "meshconcept-phase1-v1",
        "version": "0.1.0",
        "created_before_formal_run": True,
        "seeds": (42, 43, 44, 45, 46),
        "steps": 1000,
        "composition_steps": 250,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "eval_every": 100,
        "dataset_seed": 20261231,
        "suite_seed": 20261232,
        "matched_examples_multiplier": 10,
        "retention_old_ops": ("add", "sub", "mul", "abs", "neg"),
        "retention_new_ops": ("div", "min", "max", "gt", "lt"),
        "architecture": dict(DEFAULT_ARCHITECTURE),
        "baselines": json.loads(json.dumps(DEFAULT_BASELINE_ARCHITECTURES)),
        "domain": dict(DEFAULT_DOMAIN),
        "suite_counts": dict(DEFAULT_SUITE_COUNTS),
        "thresholds": json.loads(json.dumps(DEFAULT_THRESHOLDS)),
        "definitions": dict(DEFAULT_DEFINITIONS),
    }
    defaults.update(overrides)
    provisional = MeshProtocol(**defaults)
    dataset_fps, suite_fps = compute_fingerprints(provisional)
    provisional = replace(provisional, dataset_fingerprints=dataset_fps,
                          suite_fingerprints=suite_fps)
    sha = compute_protocol_sha256(provisional)
    return replace(provisional, protocol_sha256=sha)


def save_protocol(protocol: MeshProtocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True, allow_nan=False)
                    + "\n", encoding="utf-8")


def load_protocol(path: str | Path) -> MeshProtocol:
    path = Path(path)
    return MeshProtocol.from_dict(json.loads(path.read_text(encoding="utf-8")))


def protocol_mismatches(protocol: MeshProtocol, config: MeshConceptConfig) -> list[str]:
    """Return settings that differ between the formal protocol and a runtime config."""
    expected = protocol.run_config(device=config.device, name=config.name)
    mismatches: list[str] = []
    for field_name in (
        "seeds", "steps", "composition_steps", "batch_size", "learning_rate",
        "weight_decay", "optimizer", "scheduler", "eval_every", "dataset_seed",
        "suite_seed", "matched_examples_multiplier", "retention_old_ops",
        "retention_new_ops", "protocol_id",
    ):
        if getattr(expected, field_name) != getattr(config, field_name):
            mismatches.append(field_name)
    if expected.architecture != config.architecture:
        mismatches.append("architecture")
    return mismatches
