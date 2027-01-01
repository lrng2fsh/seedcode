"""Frozen M2.1 research protocol (selection inputs, thresholds, fingerprints)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m21.common import (
    CONFIRMATION_DATASET_SEEDS, DEV_DATASET_SEED, DEV_SUITE_SEED, M21_SEEDS,
    build_evaluation_bundle, canonical_json, sha256_bytes,
)
from seedcode.meshconcept.m21.concepts import (
    NEW_CONCEPTS, OLD_CONCEPTS, generate_sequence_suites, state_splits,
)

M21_PROTOCOL_SCHEMA_VERSION = "meshconcept-m21-protocol-v1"
DEFAULT_M21_THRESHOLDS: dict[str, Any] = {
    "gate_a": {
        "add_sub_exact_min": 0.99,
        "mul_exact_min": 0.95,
        "comparisons_exact_min": 0.99,
        "other_ops_exact_min": 0.99,
        "division_mae_max": 0.10,
        "division_rmse_max": 0.25,
        "per_op_reliability": {
            "add": {"min_exact_match": 0.99}, "sub": {"min_exact_match": 0.99},
            "mul": {"min_exact_match": 0.95}, "gt": {"min_exact_match": 0.99},
            "lt": {"min_exact_match": 0.99}, "min": {"min_exact_match": 0.99},
            "max": {"min_exact_match": 0.99}, "abs": {"min_exact_match": 0.99},
            "neg": {"min_exact_match": 0.99},
            "div": {"max_mae": 0.10, "max_rmse": 0.25},
        },
    },
    "gate_b": {
        "heldout_composition_exact_min": 0.95,
        "meaningful_improvement_over_phase1_min": 0.05,
        "phase1_reference_heldout_composition": 0.3889,
    },
    "gate_c": {
        "individual_transition_min": 0.99,
        "seq5_heldout_min": 0.95,
        "seq10_heldout_min": 0.90,
        "frozen_checkpoints_unchanged": True,
        "max_isolated_degradation": 0.0,
    },
    "gate_d": {
        "accuracy_min_absolute_improvement": 0.05,
        "min_positive_seed_fraction": 0.8,
        "arithmetic_composition_comparator": "strongest non-mesh learned baseline on "
                                             "heldout composition",
        "concept_sequence_comparator": "strongest of the monolithic and modular joint "
                                       "concept baselines (symbolic execution is a correctness "
                                       "reference, not a learned baseline)",
        "retention_comparator": "strongest of monolithic_sequential, monolithic_replay and "
                                "modular_frozen_experts",
        "symbolic_controls_are_not_learned_baselines": True,
    },
    "decision_rule": {
        "proceed": "Gate C (concept reliability, composition and retention integrity) passes "
                   "AND a concept-sequence accuracy or retention advantage of at least 5 "
                   "percentage points over the strongest relevant learned baseline is "
                   "demonstrated; OR Gate A and Gate B pass AND an arithmetic advantage is "
                   "demonstrated.",
        "revise": "No full PROCEED path is satisfied but at least one gate passes with a "
                  "specific, experimentally isolated bottleneck and a narrowly defined "
                  "follow-up experiment.",
        "stop": "MeshConcept demonstrates no meaningful advantage over conventional "
                "alternatives within the research budget, or integrity checks fail.",
    },
}
DEFAULT_PHASE1_REFERENCE: dict[str, Any] = {
    "phase1_evidence": "docs/evidence/meshconcept-v01/report.md",
    "phase1_protocol_sha256": "e17b629b34f998a676db0dbce7b4c6ce80611b4404e148733d81043a326977c2",
    "heldout_composition_exact_match": 0.3889,
    "add_sub_in_domain_exact_match": 0.9730,
    "primitive_test_exact_match": 0.8210,
    "primitive_extrapolation_exact_match": 0.5270,
    "composition_extrapolation_exact_match": 0.0573,
    "mul_exact_match": 0.0631,
    "retention": 1.0,
    "total_parameters": 5520,
    "active_parameters_per_call": 552,
    "strongest_phase1_neural_baseline_heldout_composition": 0.3760,
    "phase1_baseline_name": "modular_matched_examples",
    "phase1_monolithic_active_parameters": 5588,
    "phase1_modular_active_parameters": 924,
    "phase1_monolithic_total_parameters": 5588,
}
DEFAULT_CONCEPT_CONFIG: dict[str, Any] = {
    "hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
    "individual_steps": 800, "baseline_steps": 1000,
    "monolithic": {"hidden_dim": 114, "num_hidden_layers": 2, "activation": "relu"},
    "modular": {"trunk_hidden": 44, "trunk_layers": 2, "head_hidden": 34,
                "activation": "relu"},
}


def compute_fingerprints(selected_representation: str, selected_capacity_configs: Mapping[str, Any],
                         selected_concept_config: Mapping[str, Any],
                         selected_domain_condition: str, seeds: tuple[int, ...],
                         confirmation_dataset_seeds: tuple[int, ...],
                         dev_dataset_seed: int, dev_suite_seed: int) -> dict[str, Any]:
    dev_bundle = build_evaluation_bundle(dev_dataset_seed, dev_suite_seed)
    fingerprints: dict[str, Any] = {
        "development": {
            "dataset_seed": int(dev_dataset_seed), "suite_seed": int(dev_suite_seed),
            "bundle_fingerprint": dev_bundle.fingerprint(),
            "concept_split_fingerprints": {
                name: sha256_bytes(values.astype("int64").tobytes())
                for name, values in state_splits(dev_dataset_seed).items()},
            "concept_sequence_suite_fingerprints": {
                name: suite.fingerprint() for name, suite in
                generate_sequence_suites(dev_dataset_seed).items()},
        },
        "confirmation": {},
        "selection": {
            "selected_representation": selected_representation,
            "capacity_configs_fingerprint": sha256_bytes(
                canonical_json(dict(selected_capacity_configs)).encode("utf-8")),
            "selected_concept_config": dict(selected_concept_config),
            "selected_domain_condition": selected_domain_condition,
            "seeds": list(seeds),
            "confirmation_dataset_seeds": list(confirmation_dataset_seeds),
        },
    }
    for dataset_seed in confirmation_dataset_seeds:
        suite_seed = int(dataset_seed) + 1
        bundle = build_evaluation_bundle(int(dataset_seed), suite_seed)
        splits = state_splits(int(dataset_seed))
        fingerprints["confirmation"][str(int(dataset_seed))] = {
            "dataset_seed": int(dataset_seed), "suite_seed": suite_seed,
            "bundle_fingerprint": bundle.fingerprint(),
            "concept_split_fingerprints": {
                name: sha256_bytes(values.astype("int64").tobytes())
                for name, values in splits.items()},
            "concept_sequence_suite_fingerprints": {
                name: suite.fingerprint() for name, suite in
                generate_sequence_suites(int(dataset_seed), split=splits).items()},
        }
    return fingerprints


def _require_positive_int(name: str, value: Any, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class M21Protocol:
    protocol_id: str = "meshconcept-m21-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = M21_SEEDS
    confirmation_dataset_seeds: tuple[int, ...] = CONFIRMATION_DATASET_SEEDS
    dev_dataset_seed: int = DEV_DATASET_SEED
    dev_suite_seed: int = DEV_SUITE_SEED
    selected_representation: str = "C2"
    selected_capacity_configs: dict[str, Any] = field(default_factory=dict)
    selected_concept_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_CONCEPT_CONFIG)))
    selected_domain_condition: str = "E0"
    thresholds: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_M21_THRESHOLDS)))
    phase1_reference: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PHASE1_REFERENCE))
    resource_budget: dict[str, Any] = field(default_factory=lambda: {
        "max_hours": 8.0, "max_parameters_per_model": 25000,
        "max_gpu_memory_mb": None, "max_stage_seconds": None})
    fingerprints: dict[str, Any] = field(default_factory=dict)
    protocol_sha256: str = ""

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be non-empty and unique")
        object.__setattr__(self, "seeds", seeds)
        datasets = tuple(self.confirmation_dataset_seeds)
        if len(datasets) < 2:
            raise ValueError("M2.1 confirmation requires multiple independent dataset seeds")
        if len(set(datasets)) != len(datasets):
            raise ValueError("confirmation dataset seeds must be unique")
        object.__setattr__(self, "confirmation_dataset_seeds", datasets)
        if self.selected_representation not in ("C0", "C0s", "C1", "C2", "C3", "C4"):
            raise ValueError("invalid selected representation")
        if self.selected_domain_condition not in ("E0", "E1", "E2"):
            raise ValueError("selected_domain_condition must be E0, E1 or E2")
        if self.selected_capacity_configs:
            from seedcode.meshconcept.datasets.arithmetic import PRIMITIVE_OPS
            if set(self.selected_capacity_configs) != set(PRIMITIVE_OPS):
                raise ValueError("selected_capacity_configs must cover all 10 primitives")
        if self.resource_budget.get("max_hours", 8.0) > 8.0:
            raise ValueError("M2.1 max_hours may not exceed the 8-hour default without approval")
        if self.protocol_sha256 and self.protocol_sha256 != compute_protocol_sha256(self):
            raise ValueError("M2.1 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_dataset_seeds"] = list(self.confirmation_dataset_seeds)
        data["schema_version"] = M21_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M21Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M21_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M2.1 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M2.1 protocol missing hash")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_dataset_seeds"] = tuple(
            kwargs.get("confirmation_dataset_seeds", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_protocol_sha256(protocol):
            raise ValueError("M2.1 protocol content hash mismatch")
        return protocol

    def resource_budget_object(self):
        from seedcode.meshconcept.m21.common import ResourceBudget
        return ResourceBudget(**dict(self.resource_budget))

    def confirmation_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple((int(seed), int(seed) + 1) for seed in self.confirmation_dataset_seeds)

    def development_pair(self) -> tuple[int, int]:
        return int(self.dev_dataset_seed), int(self.dev_suite_seed)


def protocol_payload(protocol: M21Protocol) -> dict[str, Any]:
    payload = protocol.to_dict()
    payload.pop("protocol_sha256", None)
    payload.pop("schema_version", None)
    return payload


def compute_protocol_sha256(protocol: M21Protocol) -> str:
    prefix = sha256_bytes(M21_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(canonical_json(protocol_payload(protocol)).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


def create_m21_protocol(
    *, selected_representation: str, selected_capacity_configs: Mapping[str, Any],
    selected_concept_config: Mapping[str, Any] | None = None,
    selected_domain_condition: str = "E0",
    seeds: tuple[int, ...] = M21_SEEDS,
    confirmation_dataset_seeds: tuple[int, ...] = CONFIRMATION_DATASET_SEEDS,
    dev_dataset_seed: int = DEV_DATASET_SEED, dev_suite_seed: int = DEV_SUITE_SEED,
    thresholds: Mapping[str, Any] | None = None,
    resource_budget: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> M21Protocol:
    concept_config = json.loads(json.dumps(DEFAULT_CONCEPT_CONFIG))
    if selected_concept_config:
        concept_config.update(json.loads(json.dumps(dict(selected_concept_config))))
    thresholds_value = json.loads(json.dumps(DEFAULT_M21_THRESHOLDS))
    if thresholds:
        thresholds_value.update(json.loads(json.dumps(dict(thresholds))))
    budget = {"max_hours": 8.0, "max_parameters_per_model": 25000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None}
    if resource_budget:
        budget.update(dict(resource_budget))
    fingerprints = compute_fingerprints(
        selected_representation, selected_capacity_configs, concept_config,
        selected_domain_condition, tuple(seeds), tuple(confirmation_dataset_seeds),
        int(dev_dataset_seed), int(dev_suite_seed))
    provisional = M21Protocol(
        protocol_id=overrides.pop("protocol_id", "meshconcept-m21-v1"),
        version=overrides.pop("version", "0.1.0"),
        created_before_formal_run=True,
        seeds=tuple(seeds), confirmation_dataset_seeds=tuple(confirmation_dataset_seeds),
        dev_dataset_seed=int(dev_dataset_seed), dev_suite_seed=int(dev_suite_seed),
        selected_representation=selected_representation,
        selected_capacity_configs=json.loads(json.dumps(dict(selected_capacity_configs))),
        selected_concept_config=concept_config,
        selected_domain_condition=selected_domain_condition,
        thresholds=thresholds_value, phase1_reference=dict(DEFAULT_PHASE1_REFERENCE),
        resource_budget=budget, fingerprints=fingerprints, **overrides)
    sha = compute_protocol_sha256(provisional)
    return replace(provisional, protocol_sha256=sha)


def save_m21_protocol(protocol: M21Protocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True, allow_nan=False)
                    + "\n", encoding="utf-8")


def load_m21_protocol(path: str | Path) -> M21Protocol:
    return M21Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m21_fingerprints(protocol: M21Protocol) -> None:
    recomputed = compute_fingerprints(
        protocol.selected_representation, protocol.selected_capacity_configs,
        protocol.selected_concept_config, protocol.selected_domain_condition,
        protocol.seeds, protocol.confirmation_dataset_seeds,
        protocol.dev_dataset_seed, protocol.dev_suite_seed)
    if recomputed != protocol.fingerprints:
        raise ValueError("M2.1 dataset/suite fingerprints do not match the frozen protocol")
