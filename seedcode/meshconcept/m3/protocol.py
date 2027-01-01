"""M3 frozen protocol: task/dataset fingerprints, router/planner selection, gates and budget."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m21.common import sha256_bytes
from seedcode.meshconcept.m23 import world as W23

M3_PROTOCOL_SCHEMA_VERSION = "meshconcept-m3-protocol-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_DEV_DATASET_SEED = 20290101
DEFAULT_AUDIT_DATASET_SEED = 20290111
DEFAULT_CONFIRMATION_DATASET_SEEDS = (20290121, 20290131)

DEFAULT_LIBRARY_CONFIG: dict[str, Any] = {
    "representation": "local_role", "hidden_dim": 32, "num_hidden_layers": 2,
    "activation": "relu", "learning_rate": 0.01, "batch_size": 1024, "steps": 140,
    "eval_every": 20, "stop_on_mastery": False, "mastery_threshold": 0.99,
    "min_steps_before_mastery": 20, "coverage": "boundary_mixture",
    "composition_training": "rollout", "rollout_length": 5, "rollout_max_states": 3000,
    "library_training_seed": 2029,
    "incremental_concept_counts": [10, 25, 50, 100, 250],
    "max_library_concepts": 250,
}
DEFAULT_ROUTER_CONFIG: dict[str, Any] = {
    "primary_router": "hierarchical_compatibility_retrieval",
    "compatibility": {"steps": 260, "batch_size": 512, "learning_rate": 0.002,
                      "hidden": 40},
    "embedding": {"steps": 300, "batch_size": 512, "learning_rate": 0.003,
                  "embedding_dim": 32, "hidden": 64},
    "classifier": {"steps": 260, "batch_size": 512, "learning_rate": 0.003,
                   "hidden": 64},
    "knn": {"k": 7, "metric": "cosine"},
    "hybrid": {"retrieval_k": 5},
    "hierarchical": {"use_role_retrieval": True, "top_k": 1},
    "training_tasks": {"train_count": 1200, "validation_count": 320},
    "evaluation_tasks": {"single_count": 400, "identifiable_min": 120},
    "gap": {"library_size": 10, "detector_threshold": 0.5,
            "support_distance_threshold": 0.30,
            "planner": {"mode": "goal_conditioned_beam", "beam_width": 8,
                        "action_k": 4, "expansion_budget": 300, "retrieval_k": 10}},
    "role": {"library_size": 10, "task_count": 120,
             "conditions": ["D1_declared_roles", "D2_source_hidden",
                            "D3_fully_hidden"]},
}
DEFAULT_PLANNER_CONFIG: dict[str, Any] = {
    "primary_mode": "goal_conditioned_beam",
    "primary": {"beam_width": 24, "action_k": 8, "expansion_budget": 900},
    "compare_modes": ["greedy", "beam", "bounded_graph", "learned_sequential",
                      "retrieval_planning", "goal_conditioned_greedy",
                      "goal_conditioned_beam", "hybrid_retrieval_planning"],
    "depths": [1, 3, 5, 10, 15, 20],
    "tasks_per_depth": {"1": 100, "3": 100, "5": 100, "10": 100, "15": 50, "20": 50},
    "distractor_pool_size": 30,
    "primary_noise_diagnostic_prob": 0.05,
}
DEFAULT_EVALUATION_CONFIG: dict[str, Any] = {
    "audit_model_seeds": [42, 43],
    "audit_library_concepts": 100,
    "confirmation_library_concepts": 250,
    "development_model_seeds": [42],
    "gap_counts": {"known_single": 80, "known_composition": 40, "no_action": 20,
                   "known_unfamiliar_inputs": 40, "withheld_concept": 80,
                   "impossible_goal": 40, "ambiguous_goal": 40,
                   "information_missing": 40, "stochastic_outcome": 40},
}

DEFAULT_M3_THRESHOLDS: dict[str, Any] = {
    "gate_a_reference": {
        "mesh_individual_id_min": 0.98,
        "mesh_heldout_composition_min": 0.90,
        "mesh_ood_initial_state_min": 0.90,
        "m23_reference_accuracy_tolerance": 0.05,
        "checkpoint_integrity_required": True,
        "continual_new_accuracy_min": 0.95,
        "continual_old_degradation_max": 0.02,
        "continual_mixed_sequence_min": 0.90,
        "sparse_active_parameter_ratio_max": 1.01,
        "scaling_100_individual_accuracy_min": 0.90,
        "scaling_100_composition_accuracy_min": 0.90,
        "no_evaluation_leakage_required": True,
    },
    "gate_b_learned_routing": {
        "single_concept_task_success_min": 0.95,
        "identifiable_selection_accuracy_min": 0.95,
        "max_gap_below_oracle": 0.05,
        "require_independent_dataset_consistency": True,
        "no_concept_identity_leakage_required": True,
    },
    "gate_c_compositional_routing": {
        "seq5_success_min": 0.90,
        "seq10_success_min": 0.85,
        "seq15_reported_separately": True,
        "seq20_reported_separately": True,
        "alternative_valid_solutions_goal_verified": True,
        "min_alternative_solution_fraction_among_successes": 0.05,
        "no_oracle_identities_during_inference": True,
    },
    "gate_d_sparse_computation": {
        "min_registered_concepts": 100,
        "p95_concept_model_executions_max": 5.0,
        "mean_candidate_retrieval_fraction_max": 0.35,
        "min_inference_cost_reduction_vs_exhaustive": 2.0,
        "require_no_exhaustive_model_execution_for_routine_queries": True,
    },
    "gate_e_incremental_registration": {
        "min_registered_concepts": 100,
        "new_concept_routing_accuracy_min": 0.90,
        "max_existing_routing_degradation": 0.02,
        "require_checkpoints_unchanged": True,
        "cumulative_registration_cost_ratio_max": 0.99,
    },
    "gate_f_knowledge_gap": {
        "missing_concept_precision_min": 0.90,
        "missing_concept_recall_min": 0.80,
        "false_positive_rate_solvable_known_max": 0.05,
        "fpr_unfamiliar_known_inputs_max": 0.10,
        "require_ambiguous_and_inconclusive_reported_separately": True,
    },
    "gate_g_role_identification": {
        "declared_roles_task_success_min": 0.90,
        "partial_hidden_roles_task_success_min": 0.85,
        "fully_hidden_roles_formal_gate": False,
        "no_hidden_role_labels_during_inference": True,
        "report_role_binding_vs_causal_discovery": True,
    },
    "decision_rule": {
        "PROCEED": "Gates A-G are satisfied (D3 fully hidden roles is exploratory and not a "
                   "formal gate); recommend separately reviewed M4 Knowledge Gap Detection "
                   "and Discovery, never started automatically.",
        "REVISE": "Meaningful progress exists but essential gates remain insufficient; "
                  "identify the smallest scientifically justified follow-up.",
        "PIVOT": "Evidence favors a substantially different routing or knowledge architecture; "
                 "explain which MeshConcept properties remain valuable.",
        "STOP": "No meaningful advantage survives fair comparison.",
        "BLOCKED": "Environmental or resource constraints prevent credible evaluation.",
    },
}

DEFAULT_DEFINITIONS: dict[str, Any] = {
    "reference_library": "Frozen M2.3 H architecture (local-role 8-d input, hidden 32, 2 layers, "
                         "140 steps, boundary_mixture + training-only exact-rule rollouts) used "
                         "as the frozen concept checkpoint library; checkpoints are registered "
                         "lazily and never modified by routing experiments.",
    "task_information": "Router inference receives only initial state, desired outcome/goal, "
                        "observations/masks, permitted horizon/constraints and interaction "
                        "history where applicable. Concept ids, names, indices, ordering, "
                        "rules/thresholds and hidden role labels are never inference inputs.",
    "ambiguous_tasks": "Task success is verified by goal equality, accepting any valid concept "
                       "or plan; arbitrary reference concept identity is never required.",
    "role_conditions": {
        "D1_declared_roles": "Declared source/target roles available to router/executor.",
        "D2_source_hidden": "Source variable role withheld; target role declared; system must "
                            "bind source through permitted variable candidates and model/goal "
                            "verification; hidden fields are not read.",
        "D3_fully_hidden": "Both roles withheld; exploratory role-binding search over permitted "
                           "variable pairs; no manual task-specific role assignment during "
                           "inference; not formal qualification gate.",
    },
    "knowledge_gap": "POTENTIAL_KNOWLEDGE_GAP is a hypothesis, not proof of a missing concept; "
                     "SEARCH_EXHAUSTED, INSUFFICIENT_EVIDENCE, AMBIGUOUS and OUTSIDE_COMPETENCE "
                     "are reported separately and never collapsed into gap positives.",
    "verification": "Independent symbolic verifier uses exact world rules/concept specs only "
                    "for benchmark ground-truth labels; router/planner inference uses only "
                    "external goals and frozen model predictions; models never validate their "
                    "own predictions as ground truth.",
    "cost_accounting": "All router parameters, concept descriptors/embeddings, indexes, "
                       "retrieval/search expansions, model loading, verification and planning "
                       "overhead are recorded; estimated FLOPs proxies are separate from "
                       "measured wall-clock. Sparse claims require lower cost than exhaustive "
                       "concept evaluation.",
    "resource_budget": "M3 compute budget 8 GPU-hours tracked separately from historical M2 "
                       "research; persistent ResourceTracker, per-step enforcement, stage "
                       "cache/resume, checkpointing and CPU smoke mode.",
}


def compute_m3_fingerprints(library_config: Mapping[str, Any],
                            router_config: Mapping[str, Any],
                            planner_config: Mapping[str, Any],
                            seeds: tuple[int, ...], dev_dataset_seed: int,
                            audit_dataset_seed: int,
                            confirmation_dataset_seeds: tuple[int, ...]) -> dict[str, Any]:
    from seedcode.meshconcept.m22 import world as W22
    concepts = W22.catalog_concepts(int(library_config.get("max_library_concepts", 250)))
    payload = {
        "library_config": dict(library_config),
        "router_config": dict(router_config),
        "planner_config": dict(planner_config),
        "seeds": list(seeds), "dev_dataset_seed": int(dev_dataset_seed),
        "audit_dataset_seed": int(audit_dataset_seed),
        "confirmation_dataset_seeds": [int(s) for s in confirmation_dataset_seeds],
        "library_concepts": [s.to_dict() for s in concepts],
    }
    result = {"selection": payload, "development": {}, "audit": {}, "confirmation": {}}

    def world_fp(seed: int) -> dict[str, Any]:
        splits = W23.make_m23_state_splits(seed)
        return {"dataset_seed": int(seed), "split_fingerprint": splits.fingerprint(),
                "base_split_fingerprint": splits.base.fingerprint()}

    result["development"]["world"] = world_fp(dev_dataset_seed)
    result["audit"]["world"] = world_fp(audit_dataset_seed)
    for seed in confirmation_dataset_seeds:
        result["confirmation"][str(int(seed))] = world_fp(int(seed))
    return result


def _payload(protocol: "M3Protocol") -> dict[str, Any]:
    data = protocol.to_dict()
    data.pop("protocol_sha256", None); data.pop("schema_version", None)
    return data


def compute_m3_protocol_sha256(protocol: "M3Protocol") -> str:
    prefix = sha256_bytes(M3_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(json.dumps(_payload(protocol), sort_keys=True,
                                   separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


@dataclass(frozen=True)
class M3Protocol:
    protocol_id: str = "meshconcept-m3-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED
    audit_dataset_seed: int = DEFAULT_AUDIT_DATASET_SEED
    confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS
    library_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_LIBRARY_CONFIG)))
    router_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_ROUTER_CONFIG)))
    planner_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_PLANNER_CONFIG)))
    evaluation_config: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_EVALUATION_CONFIG)))
    thresholds: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_M3_THRESHOLDS)))
    definitions: dict[str, Any] = field(default_factory=lambda: json.loads(
        json.dumps(DEFAULT_DEFINITIONS)))
    resource_budget: dict[str, Any] = field(default_factory=lambda: {
        "max_hours": 8.0, "max_parameters_per_model": 100000,
        "max_gpu_memory_mb": None, "max_stage_seconds": None,
        "tracked_separately_from_m2": True})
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
            raise ValueError("M3 max_hours may not exceed 8 without approval")
        if self.protocol_sha256 and self.protocol_sha256 != compute_m3_protocol_sha256(self):
            raise ValueError("M3 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_dataset_seeds"] = list(self.confirmation_dataset_seeds)
        data["schema_version"] = M3_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M3Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M3_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M3 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M3 protocol missing hash")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_dataset_seeds"] = tuple(
            kwargs.get("confirmation_dataset_seeds", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_m3_protocol_sha256(protocol):
            raise ValueError("M3 protocol content hash mismatch")
        return protocol

    def resource_budget_object(self):
        from seedcode.meshconcept.m21.common import ResourceBudget
        return ResourceBudget(max_hours=float(self.resource_budget["max_hours"]),
                              max_parameters_per_model=int(
                                  self.resource_budget["max_parameters_per_model"]),
                              max_gpu_memory_mb=self.resource_budget.get("max_gpu_memory_mb"),
                              max_stage_seconds=self.resource_budget.get("max_stage_seconds"))


def create_m3_protocol(*, library_config: Mapping[str, Any] | None = None,
                       router_config: Mapping[str, Any] | None = None,
                       planner_config: Mapping[str, Any] | None = None,
                       evaluation_config: Mapping[str, Any] | None = None,
                       thresholds: Mapping[str, Any] | None = None,
                       seeds: tuple[int, ...] = DEFAULT_SEEDS,
                       dev_dataset_seed: int = DEFAULT_DEV_DATASET_SEED,
                       audit_dataset_seed: int = DEFAULT_AUDIT_DATASET_SEED,
                       confirmation_dataset_seeds: tuple[int, ...] = DEFAULT_CONFIRMATION_DATASET_SEEDS,
                       resource_budget: Mapping[str, Any] | None = None) -> M3Protocol:
    def merge(default, update):
        out = json.loads(json.dumps(default))
        if update:
            out.update(json.loads(json.dumps(dict(update))))
        return out
    lib = merge(DEFAULT_LIBRARY_CONFIG, library_config)
    router = merge(DEFAULT_ROUTER_CONFIG, router_config)
    planner = merge(DEFAULT_PLANNER_CONFIG, planner_config)
    evaluation = merge(DEFAULT_EVALUATION_CONFIG, evaluation_config)
    threshold_value = json.loads(json.dumps(DEFAULT_M3_THRESHOLDS))
    if thresholds:
        for gate, values in dict(thresholds).items():
            if isinstance(values, Mapping) and isinstance(threshold_value.get(gate), Mapping):
                threshold_value[gate].update(json.loads(json.dumps(dict(values))))
            else:
                threshold_value[gate] = json.loads(json.dumps(values))
    budget = {"max_hours": 8.0, "max_parameters_per_model": 100000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None,
              "tracked_separately_from_m2": True}
    if resource_budget:
        budget.update(dict(resource_budget))
    fingerprints = compute_m3_fingerprints(
        lib, router, planner, tuple(seeds), int(dev_dataset_seed),
        int(audit_dataset_seed), tuple(confirmation_dataset_seeds))
    provisional = M3Protocol(
        seeds=tuple(seeds), dev_dataset_seed=int(dev_dataset_seed),
        audit_dataset_seed=int(audit_dataset_seed),
        confirmation_dataset_seeds=tuple(confirmation_dataset_seeds),
        library_config=lib, router_config=router, planner_config=planner,
        evaluation_config=evaluation, thresholds=threshold_value,
        resource_budget=budget, fingerprints=fingerprints)
    return replace(provisional, protocol_sha256=compute_m3_protocol_sha256(provisional))


def save_m3_protocol(protocol: M3Protocol, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_m3_protocol(path: str | Path) -> M3Protocol:
    return M3Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m3_fingerprints(protocol: M3Protocol) -> None:
    recomputed = compute_m3_fingerprints(
        protocol.library_config, protocol.router_config, protocol.planner_config,
        protocol.seeds, protocol.dev_dataset_seed, protocol.audit_dataset_seed,
        protocol.confirmation_dataset_seeds)
    if recomputed != protocol.fingerprints:
        raise ValueError("M3 dataset/split fingerprints do not match the frozen protocol")
