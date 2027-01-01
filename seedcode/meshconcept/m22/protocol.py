"""M2.2 frozen protocol: environments, matched-budget definitions, gates and fingerprints."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from seedcode.meshconcept.m21.common import sha256_bytes
from seedcode.meshconcept.m22 import world as m22world
from seedcode.meshconcept.m21 import concepts as m21concepts

M22_PROTOCOL_SCHEMA_VERSION = "meshconcept-m22-protocol-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_DEV_DATASET_SEED = 20271231
DEFAULT_CONFIRMATION_DATASET_SEEDS = (20280101, 20280111)

DEFAULT_M22_CONCEPT_CONFIG: dict[str, Any] = {
    "hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
    "learning_rate": 0.01, "batch_size": 1024, "steps": 100, "eval_every": 20,
    "stop_on_mastery": True, "mastery_threshold": 0.99,
    "min_steps_before_mastery": 20,
}
DEFAULT_TRANSFER_CONFIG: dict[str, Any] = {
    "new_steps": 80, "batch_size": 1024, "learning_rate": 0.01,
    "distill_weight": 0.5, "distill_temperature": 1.0,
    "shared_encoder_old_steps": 100,
    "dense_batch_size": 512, "dense_learning_rate": 0.005,
    "dense_eval_every": 200, "dense_matched_steps": 2000,
}
DEFAULT_M22_THRESHOLDS: dict[str, Any] = {
    "gate_a_reproduction": {
        "mesh_seq5_seq10_final_state_min": 0.98,
        "matched_baseline_seq5_seq10_final_state_min": 0.98,
        "m21_reference_mesh_seq5_seq10": 1.0,
        "m21_reference_matched_monolithic_seq5_seq10": 1.0,
        "m21_reference_matched_modular_seq5_seq10": 1.0,
        "m21_reference_monolithic_flops_ratio": 10.06,
        "m21_reference_modular_flops_ratio": 2.39,
        "flops_ratio_relative_tolerance": 0.20,
        "reproduction_accuracy_tolerance": 0.02,
    },
    "gate_b_efficiency": {
        "primary_condition": "matched_example_training_budget",
        "mastery_condition_reported_separately": True,
        "flops_reduction_vs_strongest_modular_min": 2.0,
        "min_wall_clock_efficiency_ratio": 1.0,
        "max_accuracy_regression": 0.01,
        "min_paired_seed_fraction": 0.80,
        "require_independent_dataset_consistency": True,
    },
    "gate_c_continual": {
        "new_concept_accuracy_min": 0.95,
        "max_old_accuracy_degradation": 0.02,
        "mixed_old_new_sequence_accuracy_min": 0.90,
        "cumulative_flops_vs_best_replay_max_ratio": 1.25,
        "max_old_checkpoint_modification": 0,
    },
    "gate_d_transfer": {
        "min_examples_or_flops_reduction": 0.25,
        "min_paired_seed_fraction": 0.80,
        "must_beat_random_init": True,
        "must_beat_unrelated_transfer": True,
        "max_old_knowledge_regression": 0.0,
    },
    "gate_e_composition": {
        "heldout_composition_accuracy_min": 0.90,
        "depth_5_min": 0.90, "depth_10_min": 0.90,
        "ood_initial_state_min": 0.80,
        "compare_against_strongest_conventional_baseline": True,
    },
    "gate_f_scalability": {
        "required_concept_counts": [10, 25, 50, 100],
        "min_concepts": 100,
        "active_parameter_ratio_max": 1.01,
        "measured_latency_ratio_100_vs_10_max": 1.50,
        "min_individual_accuracy_at_100": 0.90,
        "min_composition_accuracy_at_100": 0.90,
        "require_oracle_routing_limitation_documented": True,
    },
    "decision_rule": {
        "PROCEED": "Gate A reproduction and Gate B efficiency are satisfied AND Gates C "
                   "(continual), D (transfer), E (composition) and F (scalability) are "
                   "satisfied under the frozen thresholds. Recommend a separately reviewed "
                   "M3 learned-routing experiment; never start M3 automatically.",
        "REVISE": "At least one gate shows a meaningful positive signal but not all essential "
                  "hypotheses are proven; identify the smallest scientifically justified "
                  "follow-up under a new frozen protocol.",
        "STOP": "No meaningful advantage survives matched comparison, or architecture "
                "limitations outweigh demonstrated benefits.",
        "BLOCKED": "Environmental or resource constraints prevent credible evaluation; no "
                   "results are fabricated.",
    },
}
DEFAULT_DEFINITIONS: dict[str, str] = {
    "matched_examples": "Every concept receives the same expected number of training examples "
                        "or optimizer updates; joint baselines sample concepts uniformly so "
                        "their step budget is concept_steps * n_trained_concepts. Primary "
                        "Gate B efficiency arms train to the full matched example budget "
                        "without early stopping so actual examples and estimated FLOPs are "
                        "matched; mastery curves are recorded during the same runs.",
    "matched_estimated_flops": "6 * active_parameters * training_examples (teacher inference "
                               "cost added for distillation). This is a proxy, not hardware FLOPs. "
                               "Gate B primary FLOPs are matched-example-budget FLOPs; "
                               "estimated FLOPs to mastery are reported separately as a secondary "
                               "compute-to-mastery condition.",
    "matched_total_parameters": "Dense baseline hidden widths are searched to minimize |actual "
                                "params - mesh total params| for the same number of concepts.",
    "matched_target_accuracy": "Training compute/examples/wall time until validation accuracy "
                               "reaches the mastery threshold (0.99 unless stated) or the budget "
                               "is exhausted; budget-exhausted runs are reported as not mastered.",
    "mastery": "First evaluation step where clean validation-rule accuracy >= 0.99; test data "
               "never used for mastery or checkpoint selection.",
    "transfer_variants": {
        "from_scratch": "random initialization (Arm D)",
        "related_weight_init": "initialize new concept model from related old model weights then "
                               "fine-tune (Arm F)",
        "unrelated_weight_init": "initialize from an unrelated old model weights control",
        "distillation": "related old model as soft teacher on the new concept training inputs",
        "shared_encoder": "train shared modular trunk on old concepts, freeze trunk and old "
                          "heads, add/train only new concept heads (reusable representation)",
    },
    "environments": {
        "A": "M2.1 discrete concept world reproduction with corrected matched-example budgets "
             "on new confirmation datasets; Gate A.",
        "B": "M2.2 8-variable categorical world: matched-budget efficiency (Gate B) and related "
             "concept transfer with random/unrelated controls (Gate D).",
        "C": "Held-out composition suites: seq5/seq10/seq15, unseen combinations, unseen initial "
             "states, OOD initial states, step-boundary error propagation; Gate E.",
        "D": "Continual acquisition over three 10-concept stages: sequential/replay monolithic, "
             "modular sequential/replay, frozen mesh; Gate C.",
        "E": "Isolated complexity axes: stochastic transitions, context-dependent rules, "
             "partially observable states, distractor concepts.",
        "F": "Scaling 10/25/50/100 concepts: total/active memory, storage, loading, latency, "
             "composition accuracy under bounded oracle routing.",
    },
}


def compute_m22_fingerprints(concepts_config: Mapping[str, Any],
                             transfer_config: Mapping[str, Any],
                             seeds: tuple[int, ...], confirmation_dataset_seeds: tuple[int, ...],
                             dev_dataset_seed: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "selection": {
            "concept_config": dict(concepts_config),
            "transfer_config": dict(transfer_config),
            "seeds": list(seeds),
            "confirmation_dataset_seeds": list(confirmation_dataset_seeds),
            "dev_dataset_seed": int(dev_dataset_seed),
        },
        "development": {},
        "confirmation": {},
        "m21_reproduction": {"confirmation": {}},
    }
    base = m22world.base_concept_set(10)
    related = m22world.reindex([replace(s, index=10 + i) for i, s in
                                enumerate(m22world.related_concept_set(base))])
    unrelated = m22world.reindex([replace(s, index=20 + i) for i, s in
                                  enumerate(m22world.unrelated_concept_set(base))])
    result["selection"]["base_concepts"] = [s.to_dict() for s in base]
    result["selection"]["related_concepts"] = [s.to_dict() for s in related]
    result["selection"]["unrelated_concepts"] = [s.to_dict() for s in unrelated]
    result["selection"]["catalog_100"] = [s.to_dict() for s in
                                          m22world.catalog_concepts(100)]
    def world_fp(dataset_seed: int) -> dict[str, Any]:
        splits = m22world.make_state_splits(dataset_seed)
        suites = m22world.generate_standard_suites(base, splits, dataset_seed=dataset_seed)
        return {
            "dataset_seed": int(dataset_seed),
            "splits_fingerprint": splits.fingerprint(),
            "suite_fingerprints": {name: suite.fingerprint() for name, suite in suites.items()},
            "concept_dataset_fingerprint": m22world.concept_dataset_fingerprint(
                base, splits, suites),
        }
    result["development"]["world"] = world_fp(dev_dataset_seed)
    # M2.1 world reproduction fingerprints.
    dev_splits_m21 = m21concepts.state_splits(dev_dataset_seed)
    dev_suites_m21 = m21concepts.generate_sequence_suites(dev_dataset_seed,
                                                           split=dev_splits_m21)
    result["development"]["m21_world"] = {
        "dataset_seed": int(dev_dataset_seed),
        "split_fingerprints": {
            name: sha256_bytes(values.astype("int64").tobytes())
            for name, values in dev_splits_m21.items()},
        "suite_fingerprints": {name: suite.fingerprint() for name, suite in
                               dev_suites_m21.items()},
    }
    for dataset_seed in confirmation_dataset_seeds:
        result["confirmation"][str(int(dataset_seed))] = world_fp(int(dataset_seed))
        splits = m21concepts.state_splits(int(dataset_seed))
        suites = m21concepts.generate_sequence_suites(int(dataset_seed), split=splits)
        result["m21_reproduction"]["confirmation"][str(int(dataset_seed))] = {
            "dataset_seed": int(dataset_seed),
            "split_fingerprints": {
                name: sha256_bytes(values.astype("int64").tobytes())
                for name, values in splits.items()},
            "suite_fingerprints": {name: suite.fingerprint() for name, suite in suites.items()},
        }
    return result


def _payload(protocol: "M22Protocol") -> dict[str, Any]:
    data = protocol.to_dict()
    data.pop("protocol_sha256", None)
    data.pop("schema_version", None)
    return data


def compute_m22_protocol_sha256(protocol: "M22Protocol") -> str:
    prefix = sha256_bytes(M22_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(json.dumps(_payload(protocol), sort_keys=True,
                                   separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


@dataclass(frozen=True)
class M22Protocol:
    protocol_id: str = "meshconcept-m22-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS
    dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED
    concept_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_M22_CONCEPT_CONFIG)))
    transfer_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_TRANSFER_CONFIG)))
    thresholds: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_M22_THRESHOLDS)))
    definitions: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_DEFINITIONS)))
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
        if len(datasets) < 2 or len(set(datasets)) != len(datasets):
            raise ValueError("two independent confirmation dataset seeds are required")
        object.__setattr__(self, "confirmation_dataset_seeds", datasets)
        for key in ("hidden_dim", "num_hidden_layers", "batch_size", "steps", "eval_every"):
            value = self.concept_config.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"concept_config.{key} must be a positive integer")
        if self.concept_config.get("activation") not in ("relu", "gelu", "silu"):
            raise ValueError("invalid activation")
        if float(self.resource_budget.get("max_hours", 8.0)) > 8.0:
            raise ValueError("M2.2 max_hours may not exceed 8 without approval")
        if self.protocol_sha256 and self.protocol_sha256 != compute_m22_protocol_sha256(self):
            raise ValueError("M2.2 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_dataset_seeds"] = list(self.confirmation_dataset_seeds)
        data["schema_version"] = M22_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M22Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M22_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M2.2 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M2.2 protocol missing hash")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_dataset_seeds"] = tuple(
            kwargs.get("confirmation_dataset_seeds", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_m22_protocol_sha256(protocol):
            raise ValueError("M2.2 protocol content hash mismatch")
        return protocol

    def pairs(self) -> tuple[tuple[int, int], ...]:
        # (dataset_seed, model/confirmation pair index) - second value kept for compatible
        # reporting; world suites are derived deterministically from dataset_seed.
        return tuple((int(seed), i) for i, seed in enumerate(self.confirmation_dataset_seeds))

    def resource_budget_object(self):
        from seedcode.meshconcept.m21.common import ResourceBudget
        return ResourceBudget(**dict(self.resource_budget))


def create_m22_protocol(*, concept_config: Mapping[str, Any] | None = None,
                        transfer_config: Mapping[str, Any] | None = None,
                        seeds: tuple[int, ...] = DEFAULT_SEEDS,
                        confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS,
                        dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED,
                        thresholds: Mapping[str, Any] | None = None,
                        resource_budget: Mapping[str, Any] | None = None) -> M22Protocol:
    concept = json.loads(json.dumps(DEFAULT_M22_CONCEPT_CONFIG))
    if concept_config:
        concept.update(json.loads(json.dumps(dict(concept_config))))
    transfer = json.loads(json.dumps(DEFAULT_TRANSFER_CONFIG))
    if transfer_config:
        transfer.update(json.loads(json.dumps(dict(transfer_config))))
    # The dense joint baseline step budget is always derived from the frozen concept
    # example budget for 10 concepts, so matched-example accounting cannot drift.
    transfer["dense_matched_steps"] = int(round(
        int(concept["steps"]) * int(concept["batch_size"]) * 10
        / int(transfer["dense_batch_size"])))
    threshold_value = json.loads(json.dumps(DEFAULT_M22_THRESHOLDS))
    if thresholds:
        threshold_value.update(json.loads(json.dumps(dict(thresholds))))
    budget = {"max_hours": 8.0, "max_parameters_per_model": 25000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None}
    if resource_budget:
        budget.update(dict(resource_budget))
    fingerprints = compute_m22_fingerprints(
        concept, transfer, tuple(seeds), tuple(confirmation_dataset_seeds),
        int(dev_dataset_seed))
    provisional = M22Protocol(
        seeds=tuple(seeds), confirmation_dataset_seeds=tuple(confirmation_dataset_seeds),
        dev_dataset_seed=int(dev_dataset_seed), concept_config=concept,
        transfer_config=transfer, thresholds=threshold_value,
        resource_budget=budget, fingerprints=fingerprints)
    return replace(provisional, protocol_sha256=compute_m22_protocol_sha256(provisional))


def save_m22_protocol(protocol: M22Protocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True, allow_nan=False)
                    + "\n", encoding="utf-8")


def load_m22_protocol(path: str | Path) -> M22Protocol:
    return M22Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m22_fingerprints(protocol: M22Protocol) -> None:
    recomputed = compute_m22_fingerprints(
        protocol.concept_config, protocol.transfer_config, protocol.seeds,
        protocol.confirmation_dataset_seeds, protocol.dev_dataset_seed)
    if recomputed != protocol.fingerprints:
        raise ValueError("M2.2 dataset/suite fingerprints do not match the frozen protocol")
