"""M2.3 frozen protocol: dataset fingerprints, selected intervention arms and gates."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m21.common import sha256_bytes
from seedcode.meshconcept.m23 import world as m23world

M23_PROTOCOL_SCHEMA_VERSION = "meshconcept-m23-protocol-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_DEV_DATASET_SEED = m23world.M23_DEV_DATASET_SEED
DEFAULT_AUDIT_DATASET_SEED = m23world.M23_AUDIT_DATASET_SEED
DEFAULT_CONFIRMATION_DATASET_SEEDS = m23world.M23_CONFIRMATION_DATASET_SEEDS

DEFAULT_BASE_CONFIG: dict[str, Any] = {
    "hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu",
    "learning_rate": 0.01, "batch_size": 1024, "steps": 140, "eval_every": 20,
    "stop_on_mastery": False, "mastery_threshold": 0.99,
    "min_steps_before_mastery": 20,
}
DEFAULT_TRANSFER_CONFIG: dict[str, Any] = {
    "new_steps": 80, "batch_size": 1024, "learning_rate": 0.01,
    "distill_weight": 0.5, "distill_temperature": 1.0,
    "eval_every": 5, "min_steps_before_mastery": 5,
    "dense_batch_size": 512, "dense_learning_rate": 0.005,
    "dense_eval_every": 200,
}
DEFAULT_EVALUATION_CONFIG: dict[str, Any] = {
    "diagnostic_model_seeds": [42],
    "audit_model_seeds": [42, 43],
    "scaling_dataset_seeds": [20290121],
    "scaling_model_seeds": [42, 43],
    "scaling_concept_counts": [10, 25, 50, 100],
    "composition_depths": [1, 5, 10, 15, 20],
    "develop_model_seeds": [42, 43],
}

DEFAULT_M23_THRESHOLDS: dict[str, Any] = {
    "gate_a_diagnosis": {
        "mesh_individual_id_min": 0.98,
        "mesh_seq10_reference": 0.8907,
        "mesh_seq10_absolute_tolerance": 0.20,
        "mesh_ood_reference": 0.3707,
        "mesh_ood_reproduction_max": 0.85,
        "modular_ood_reproduction_min": 0.80,
        "required_diagnostic_controls": [
            "fully_learned_composition", "perfect_intermediate_inputs",
            "one_learned_concept_oracle_rest", "one_oracle_transition_learned_rest",
            "controlled_state_perturbations", "intermediate_state_evaluation",
            "identical_training_coverage",
        ],
    },
    "gate_b_generalization": {
        "ood_initial_state_accuracy_min": 0.80,
        "heldout_composition_accuracy_min": 0.90,
        "seq5_accuracy_min": 0.95,
        "seq10_accuracy_min": 0.90,
        "seq15_accuracy_min": 0.90,
        "max_accuracy_regression_vs_strongest_modular": 0.01,
        "seq20_is_exploratory": True,
    },
    "gate_c_continual": {
        "new_concept_accuracy_min": 0.95,
        "max_old_accuracy_degradation": 0.02,
        "mixed_old_new_sequence_accuracy_min": 0.90,
        "cumulative_flops_vs_best_replay_max_ratio": 1.25,
        "require_old_checkpoints_unchanged": True,
    },
    "gate_d_transfer": {
        "min_examples_or_flops_reduction": 0.25,
        "min_paired_seed_fraction": 0.80,
        "max_old_knowledge_regression": 0.0,
        "must_beat_unrelated": True,
        "require_old_checkpoints_unchanged": True,
        "report_conventional_transfer_baselines": True,
    },
    "gate_e_efficiency": {
        "primary_condition": "matched_example_training_budget_with_all_intervention_costs",
        "max_accuracy_regression": 0.01,
        "flops_reduction_vs_strongest_modular_min": 2.0,
        "min_wall_clock_efficiency_ratio": 1.0,
        "min_paired_seed_fraction": 0.80,
        "require_independent_dataset_consistency": True,
    },
    "gate_f_preservation": {
        "required_concept_counts": [10, 25, 50, 100],
        "min_concepts": 100,
        "active_parameter_ratio_max": 1.01,
        "measured_latency_ratio_max": 1.50,
        "min_individual_accuracy_at_100": 0.90,
        "min_composition_accuracy_at_100": 0.90,
        "require_oracle_routing_limitation_documented": True,
        "require_independently_addressable_models": True,
        "require_unrelated_retraining_avoidance": True,
    },
    "decision_rule": {
        "PROCEED": "Gates A-F are all satisfied by the pre-registered primary candidate; "
                   "recommend a separately reviewed M3 learned-routing experiment (never "
                   "started automatically).",
        "PIVOT": "Evidence indicates a shared-representation hybrid or conventional modular "
                 "architecture is materially more promising than the fully independent "
                 "primary candidate: either Gate F preservation fails, or the primary "
                 "candidate fails Gate B/E while a hybrid/conventional baseline meets the "
                 "generalization thresholds with a material advantage. State which original "
                 "MeshConcept properties should be preserved and which abandoned.",
        "REVISE": "A meaningful reproducible signal exists but essential gates remain "
                  "unsatisfied and no PIVOT condition holds; identify the smallest "
                  "scientifically justified follow-up under a new frozen protocol.",
        "STOP": "No meaningful architectural advantage survives fair comparison, or the "
                "research direction is no longer justified by the evidence.",
        "BLOCKED": "Environmental or resource constraints prevent credible evaluation; no "
                   "results are fabricated.",
    },
}

DEFAULT_DEFINITIONS: dict[str, Any] = {
    "world": "M2.2 8-variable x 4-class categorical world reused unchanged; M2.3 adds "
             "disjoint evaluation pools and training-coverage pools without altering M2.2.",
    "splits": "Every dataset seed generates disjoint validation, ID test, OOD test (>=3 "
              "boundary values), unseen initial states, boundary (exactly 2 values==3), "
              "structural shift (all values<=2) and extrapolation (>=5 values==3) pools. "
              "Training-coverage pools exclude all evaluation states.",
    "representation_invariance": "Role-based representations (canonical_all, local_role, "
                                 "local_relative) use only the declared target/source variable "
                                 "roles from the concept specification; no transition rule, "
                                 "threshold or answer is supplied. Role-aware conventional "
                                 "modular baselines receive the same representation.",
    "matched_examples": "Mesh concepts receive concept_steps * batch_size examples each; "
                        "joint baselines sample concepts uniformly with dense step budget "
                        "concept_steps * batch_size * n_concepts / dense_batch_size.",
    "matched_parameters": "Dense baseline widths are searched to match actual mesh total "
                          "parameters within the frozen per-model cap. M2.3 raises the cap to "
                          "100,000 to correct the M2.2 30/40-concept capacity confound.",
    "estimated_flops": "6 * active_parameters * training_examples for model training; "
                       "teacher inference 2 * teacher_parameters * examples; rollouts use exact "
                       "rule transitions and are reported with measured generation time and a "
                       "conservative proxy (8 * states). Estimated FLOPs are a proxy, not "
                       "hardware counters.",
    "mastery": "First validation evaluation with clean validation accuracy >=0.99 after the "
               "minimum steps. Test/OOD/audit/final states are never used for mastery or "
               "checkpoint selection.",
    "training_coverage": "B1 coverage uses stratified k=0,1,2 boundary-count states or a 50/50 "
                         "ID+boundary mixture, generated from an independent RNG excluding all "
                         "evaluation states; confirmation OOD states (>=3 boundary values) are "
                         "never exposed. Support diagnostics classify covered shift vs "
                         "extrapolation.",
    "rollout_training": "B3 rollouts are generated by exact rule transitions from training "
                        "initial states only (training-only concept sequences); rollout states "
                        "overlapping any evaluation pool are removed before training.",
    "uncertainty": "Confidence/entropy calibration, input-distance OOD score, learned logistic "
                   "error estimator fit on validation features only, and selective prediction "
                   "risk/coverage are reported. Abstention never replaces full-coverage gate "
                   "accuracy.",
    "oracle_controls": "Oracle diagnostic controls are for failure diagnosis only and are "
                       "never counted as learned capability.",
}

DEFAULT_SELECTED_ARMS: dict[str, dict[str, Any]] = {
    "A": {"name": "original_m22_mesh", "kind": "mesh", "representation": "flat",
          "coverage": "standard", "composition_training": "none",
          "model_config": {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu"}},
    "B": {"name": "conventional_monolithic", "kind": "monolithic", "representation": "flat",
          "coverage": "standard"},
    "C": {"name": "conventional_modular", "kind": "modular", "representation": "flat",
          "coverage": "standard"},
    "D": {"name": "mesh_coverage", "kind": "mesh", "representation": "flat",
          "coverage": "stratified", "composition_training": "none",
          "model_config": {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu"}},
    "E": {"name": "mesh_abstraction", "kind": "mesh", "representation": "local_role",
          "coverage": "standard", "composition_training": "none",
          "model_config": {"hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu"}},
    "F": {"name": "mesh_composition_training", "kind": "mesh", "representation": "flat",
          "coverage": "standard", "composition_training": "rollout",
          "model_config": {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu"}},
    "G": {"name": "mesh_shared_representation", "kind": "shared_hybrid",
          "representation": "flat", "coverage": "standard",
          "encoder_config": {"trunk_hidden": 16, "trunk_layers": 2, "head_hidden": 8,
                             "activation": "relu"},
          "head_config": {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu"}},
    "H": {"name": "mesh_best_combination", "kind": "mesh", "representation": "flat",
          "coverage": "stratified", "composition_training": "rollout",
          "model_config": {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu"}},
    "C_role": {"name": "conventional_modular_role_aware", "kind": "modular",
               "representation": "local_role", "coverage": "standard",
               "is_conventional_baseline": True, "role_aware_baseline": True},
    "symbolic": {"name": "symbolic_reference", "kind": "symbolic",
                 "counted_as_learned": False},
}


def compute_m23_fingerprints(base_config: Mapping[str, Any],
                             transfer_config: Mapping[str, Any],
                             selected_arms: Mapping[str, Any],
                             seeds: tuple[int, ...], audit_dataset_seed: int,
                             confirmation_dataset_seeds: tuple[int, ...],
                             dev_dataset_seed: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "selection": {
            "base_config": dict(base_config),
            "transfer_config": dict(transfer_config),
            "selected_arms": dict(selected_arms),
            "seeds": list(seeds), "dev_dataset_seed": int(dev_dataset_seed),
            "audit_dataset_seed": int(audit_dataset_seed),
            "confirmation_dataset_seeds": [int(s) for s in confirmation_dataset_seeds],
            "base_concepts": [s.to_dict() for s in m23world.W.base_concept_set(10)],
            "catalog_100": [s.to_dict() for s in m23world.catalog_concepts(100)],
        },
        "development": {}, "audit": {}, "confirmation": {},
    }
    base = m23world.W.base_concept_set(10)

    def world_fp(seed: int) -> dict[str, Any]:
        splits = m23world.make_m23_state_splits(seed)
        suites = m23world.generate_m23_suites(base, splits, dataset_seed=seed)
        return {
            "dataset_seed": int(seed),
            "split_fingerprint": splits.fingerprint(),
            "base_split_fingerprint": splits.base.fingerprint(),
            "suite_fingerprints": {name: suite.fingerprint()
                                   for name, suite in sorted(suites.items())},
            "concept_dataset_fingerprint": m23world.concept_dataset_fingerprint(
                base, splits, suites),
            "pool_fingerprints": {
                name: sha256_bytes(np.ascontiguousarray(splits.evaluation_states()[name],
                                                        dtype="int64").tobytes())
                for name in sorted(splits.evaluation_states())},
        }

    import numpy as np
    result["development"]["world"] = world_fp(dev_dataset_seed)
    result["audit"]["world"] = world_fp(audit_dataset_seed)
    for seed in confirmation_dataset_seeds:
        result["confirmation"][str(int(seed))] = world_fp(int(seed))
    return result


def _payload(protocol: "M23Protocol") -> dict[str, Any]:
    data = protocol.to_dict()
    data.pop("protocol_sha256", None)
    data.pop("schema_version", None)
    return data


def compute_m23_protocol_sha256(protocol: "M23Protocol") -> str:
    prefix = sha256_bytes(M23_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(json.dumps(_payload(protocol), sort_keys=True,
                                   separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


@dataclass(frozen=True)
class M23Protocol:
    protocol_id: str = "meshconcept-m23-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED
    audit_dataset_seed: int = DEFAULT_AUDIT_DATASET_SEED
    confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS
    base_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_BASE_CONFIG)))
    transfer_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_TRANSFER_CONFIG)))
    evaluation_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_EVALUATION_CONFIG)))
    selected_arms: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_SELECTED_ARMS)))
    primary_candidate_arm: str = "H"
    thresholds: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_M23_THRESHOLDS)))
    definitions: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_DEFINITIONS)))
    resource_budget: dict[str, Any] = field(default_factory=lambda: {
        "max_hours": 6.25, "max_parameters_per_model": 100000,
        "max_gpu_memory_mb": None, "max_stage_seconds": None,
        "prior_m22_recorded_gpu_hours": 1.7481870032500268,
        "cumulative_program_cap_gpu_hours": 8.0})
    fingerprints: dict[str, Any] = field(default_factory=dict)
    protocol_sha256: str = ""

    def __post_init__(self) -> None:
        seeds = tuple(int(s) for s in self.seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be non-empty and unique")
        object.__setattr__(self, "seeds", seeds)
        datasets = tuple(int(s) for s in self.confirmation_dataset_seeds)
        if len(datasets) < 2 or len(set(datasets)) != len(datasets):
            raise ValueError("two independent confirmation dataset seeds are required")
        if len({self.dev_dataset_seed, self.audit_dataset_seed, *datasets}) != \
                2 + len(datasets):
            raise ValueError("development, audit and confirmation dataset seeds must be distinct")
        object.__setattr__(self, "confirmation_dataset_seeds", datasets)
        if float(self.resource_budget.get("max_hours", 8.0)) > 8.0:
            raise ValueError("M2.3 max_hours may not exceed 8 without approval")
        prior = float(self.resource_budget.get("prior_m22_recorded_gpu_hours", 0.0))
        if prior + float(self.resource_budget.get("max_hours", 0.0)) > 8.0 + 1e-9:
            raise ValueError("cumulative M2.2 + M2.3 GPU-hour budget exceeds 8 hours")
        if self.primary_candidate_arm not in self.selected_arms:
            raise ValueError("primary_candidate_arm must name a selected arm")
        if self.protocol_sha256 and self.protocol_sha256 != compute_m23_protocol_sha256(self):
            raise ValueError("M2.3 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_dataset_seeds"] = list(self.confirmation_dataset_seeds)
        data["schema_version"] = M23_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M23Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M23_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M2.3 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M2.3 protocol missing hash")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_dataset_seeds"] = tuple(
            kwargs.get("confirmation_dataset_seeds", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_m23_protocol_sha256(protocol):
            raise ValueError("M2.3 protocol content hash mismatch")
        return protocol

    def confirmation_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple((int(seed), i) for i, seed in enumerate(self.confirmation_dataset_seeds))

    def resource_budget_object(self):
        from seedcode.meshconcept.m21.common import ResourceBudget
        return ResourceBudget(
            max_hours=float(self.resource_budget["max_hours"]),
            max_parameters_per_model=int(self.resource_budget["max_parameters_per_model"]),
            max_gpu_memory_mb=self.resource_budget.get("max_gpu_memory_mb"),
            max_stage_seconds=self.resource_budget.get("max_stage_seconds"))


def create_m23_protocol(*, base_config: Mapping[str, Any] | None = None,
                        transfer_config: Mapping[str, Any] | None = None,
                        evaluation_config: Mapping[str, Any] | None = None,
                        selected_arms: Mapping[str, Any] | None = None,
                        primary_candidate_arm: str = "H",
                        seeds: tuple[int, ...] = DEFAULT_SEEDS,
                        dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED,
                        audit_dataset_seed: int = DEFAULT_AUDIT_DATASET_SEED,
                        confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS,
                        thresholds: Mapping[str, Any] | None = None,
                        resource_budget: Mapping[str, Any] | None = None) -> M23Protocol:
    base = json.loads(json.dumps(DEFAULT_BASE_CONFIG))
    if base_config:
        base.update(json.loads(json.dumps(dict(base_config))))
    transfer = json.loads(json.dumps(DEFAULT_TRANSFER_CONFIG))
    if transfer_config:
        transfer.update(json.loads(json.dumps(dict(transfer_config))))
    transfer["dense_matched_steps"] = int(round(
        int(base["steps"]) * int(base["batch_size"]) * 10
        / int(transfer["dense_batch_size"])))
    evaluation = json.loads(json.dumps(DEFAULT_EVALUATION_CONFIG))
    if evaluation_config:
        evaluation.update(json.loads(json.dumps(dict(evaluation_config))))
    arms = json.loads(json.dumps(DEFAULT_SELECTED_ARMS))
    if selected_arms:
        arms = json.loads(json.dumps(dict(selected_arms)))
    threshold_value = json.loads(json.dumps(DEFAULT_M23_THRESHOLDS))
    if thresholds:
        for gate, values in dict(thresholds).items():
            if isinstance(values, Mapping) and isinstance(threshold_value.get(gate), Mapping):
                threshold_value[gate].update(json.loads(json.dumps(dict(values))))
            else:
                threshold_value[gate] = json.loads(json.dumps(values))
    budget = {"max_hours": 6.25, "max_parameters_per_model": 100000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None,
              "prior_m22_recorded_gpu_hours": 1.7481870032500268,
              "cumulative_program_cap_gpu_hours": 8.0}
    if resource_budget:
        budget.update(dict(resource_budget))
    fingerprints = compute_m23_fingerprints(
        base, transfer, arms, tuple(seeds), int(audit_dataset_seed),
        tuple(confirmation_dataset_seeds), int(dev_dataset_seed))
    provisional = M23Protocol(
        seeds=tuple(seeds), dev_dataset_seed=int(dev_dataset_seed),
        audit_dataset_seed=int(audit_dataset_seed),
        confirmation_dataset_seeds=tuple(confirmation_dataset_seeds),
        base_config=base, transfer_config=transfer, evaluation_config=evaluation,
        selected_arms=arms, primary_candidate_arm=primary_candidate_arm,
        thresholds=threshold_value, resource_budget=budget, fingerprints=fingerprints)
    return replace(provisional, protocol_sha256=compute_m23_protocol_sha256(provisional))


def save_m23_protocol(protocol: M23Protocol, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_m23_protocol(path: str | Path) -> M23Protocol:
    return M23Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m23_fingerprints(protocol: M23Protocol) -> None:
    recomputed = compute_m23_fingerprints(
        protocol.base_config, protocol.transfer_config, protocol.selected_arms,
        protocol.seeds, protocol.audit_dataset_seed,
        protocol.confirmation_dataset_seeds, protocol.dev_dataset_seed)
    if recomputed != protocol.fingerprints:
        raise ValueError("M2.3 dataset/suite fingerprints do not match the frozen protocol")
