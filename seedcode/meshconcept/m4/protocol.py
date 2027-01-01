"""M4 frozen protocol: scenario suites, language/config, gates, vetoes and budget."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m21.common import sha256_bytes
from seedcode.meshconcept.persistence import canonical_json

M4_PROTOCOL_SCHEMA_VERSION = "meshconcept-m4-protocol-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_DEV_SEED_BASE = 11_000_000
DEFAULT_AUDIT_SEED_BASE = 22_000_000
DEFAULT_CONFIRMATION_SEED_BASES = (33_000_000, 44_000_000)
DEFAULT_MAX_HOURS = 8.0

DEFAULT_STAGE_COUNTS: dict[str, Any] = {
    "gate_b": {
        "known_solvable": {
            "categorical": {"in_language_atomic": 2, "in_language_conjunction": 1,
                            "in_language_switch": 1},
            "numerical": {"linear": 2, "quadratic": 1, "threshold_relu": 1},
        },
        "genuine_unexplained": {
            "categorical": {"in_language_switch": 2, "in_language_conjunction": 2,
                            "composition": 1},
            "numerical": {"threshold_relu": 2, "saturation": 1,
                          "conditional_linear": 1, "interaction": 1},
        },
        "outside_language": {
            "categorical": {"outside_language": 3},
            "numerical": {"outside_language": 3},
        },
        "unidentifiable": {
            "categorical": {"unidentifiable": 2},
            "numerical": {"unidentifiable": 2},
        },
    },
    "gate_c": {
        "categorical": {"in_language_atomic": 5, "in_language_conjunction": 5,
                        "in_language_switch": 5, "composition": 2, "misleading": 2},
        "numerical": {"linear": 4, "quadratic": 4, "threshold_relu": 4,
                      "interaction": 4, "saturation": 4, "conditional_linear": 4,
                      "misleading": 2},
        "physics": {"physics": 4},
    },
    "gate_d_selection": {"n_tasks": 16, "budget": 20},
    "gate_d_discovery_contrast": {
        "categorical": {"in_language_atomic": 2, "in_language_conjunction": 2,
                        "in_language_switch": 2},
    },
    "gate_e_permutation": {
        "categorical": {"in_language_atomic": 2, "in_language_conjunction": 2,
                        "in_language_switch": 1, "composition": 1},
        "numerical": {"linear": 2, "quadratic": 1, "threshold_relu": 1,
                      "interaction": 1, "saturation": 1, "conditional_linear": 1},
    },
    "gate_f_abstention": {
        "categorical": {"outside_language": 2, "unidentifiable": 2, "changing": 2},
        "numerical": {"outside_language": 2, "unidentifiable": 2, "changing": 2},
    },
    "gate_g_reuse": {
        "categorical": {"in_language_atomic": 6},
        "numerical": {"linear": 2},
    },
    "gate_h_open_ended": {
        "categorical": {"in_language_atomic": 2, "in_language_conjunction": 2,
                        "in_language_switch": 2, "composition": 2,
                        "multiple_in_language": 2, "misleading": 2,
                        "no_relation": 2, "outside_language": 1,
                        "unidentifiable": 1, "changing": 1},
        "numerical": {"linear": 2, "quadratic": 2, "threshold_relu": 2,
                      "interaction": 2, "saturation": 2, "conditional_linear": 2,
                      "no_relation": 2, "outside_language": 1,
                      "unidentifiable": 1, "changing": 1},
    },
}

DEFAULT_ENVIRONMENT_CONFIG: dict[str, Any] = {
    "categorical": {"initial_observations": 24, "max_experiments": 240,
                    "variables": 8, "domain": [0, 1, 2, 3]},
    "numerical": {"initial_observations": 28, "max_experiments": 200,
                  "inputs": 6, "outputs": 2, "input_bounds": [-2.0, 2.0]},
    "physics": {"initial_observations": 24, "max_experiments": 200,
                "inputs": 2, "outputs": 1},
    "isolation": {
        "process_boundary": "separate_python_subprocess_json_lines",
        "whitelisted_agent_commands": ["describe", "reset", "experiment", "close"],
        "hidden_specs_in_worker_only": True,
        "evaluator_separate_from_agent": True,
        "ground_truth_command_requires_evaluator_flag": True,
        "agent_modules_forbidden_from_hidden_imports": True,
    },
    "initial_observations_not_counted_as_active_experiments": True,
}

DEFAULT_LANGUAGE_CONFIG: dict[str, Any] = {
    "language_version": "meshconcept-m4-hypothesis-language-v1",
    "categorical_templates": ["atomic", "conjunction_gated", "switch"],
    "categorical_primitive_families": ["const", "add", "neg", "gate_inc", "gate_dec",
                                       "gate_set"],
    "numeric_templates": ["constant", "linear", "quadratic", "threshold_relu",
                          "interaction", "saturation", "conditional_linear",
                          "physics_friction"],
    "physics_template_supplied_inductive_bias": "one_dimensional_coulomb_friction",
    "learning_inside_supplied_language": True,
    "genuinely_new_representation_claimed": False,
    "outside_language_policy": "SEARCH_EXHAUSTED / OUTSIDE_HYPOTHESIS_LANGUAGE abstention",
    "equivalence_classes_allowed": True,
}

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "gate_a_reference_isolation": {
        "m3_reproduction_accuracy_min": 0.90,
        "m3_frozen_protocol_preserved": True,
        "checkpoint_integrity_required": True,
        "isolation_and_leakage_audit_pass": True,
        "inconclusive_allowed": True,
    },
    "gate_b_unexplained_diagnosis": {
        "genuine_precision_min": 0.90,
        "genuine_recall_min": 0.80,
        "false_discovery_rate_solvable_known_max": 0.05,
        "distinguish_search_exhaustion_vs_missing_knowledge": True,
        "expected_abstain_outside_language": "SEARCH_EXHAUSTED",
    },
    "gate_c_relationship_discovery": {
        "categorical_discovery_success_min": 0.85,
        "numerical_discovery_success_min": 0.80,
        "validate_unseen_interventions": True,
        "validate_independent_environment_instances": True,
        "physics_reported_separately": True,
        "no_hidden_equation_or_label_access": True,
    },
    "gate_d_experiment_efficiency": {
        "adaptive_experiment_reduction_vs_random_min": 0.25,
        "equivalent_discovery_accuracy_required": True,
        "compare_strong_active_learning_and_information_gain_baselines": True,
        "include_total_compute": True,
        "architectural_advantage_not_from_random_only": True,
    },
    "gate_e_dependency_roles": {
        "relevant_variable_f1_min": 0.90,
        "variable_permutation_predictive_success_min": 0.85,
        "no_manual_task_specific_roles": True,
        "correct_unidentifiable_handling": True,
    },
    "gate_f_validation_and_memory": {
        "false_validation_rate_max": 0.05,
        "preserve_rejected_and_contradictions": True,
        "abstain_when_insufficient": True,
        "independent_verification_rejects_wrong_predictions": True,
    },
    "gate_g_knowledge_reuse": {
        "related_experiment_or_cost_reduction_vs_scratch_min": 0.20,
        "frozen_checkpoints_intact": True,
        "compare_unrelated_and_conventional_transfer_controls": True,
        "report_negative_transfer": True,
    },
    "gate_h_open_ended": {
        "identifiable_episode_success_min": 0.75,
        "no_missing_relationship_correctness": True,
        "no_supplied_identity_or_experiment_sequence": True,
        "stay_within_budget": True,
    },
    "decision_rule": {
        "PROCEED": "All pre-registered Gates A-H pass under the frozen protocol.",
        "REVISE": "Meaningful progress exists but one or more gates remain insufficient; "
                  "identify the smallest scientifically justified follow-up.",
        "PIVOT": "Core discovery/reuse/open-ended gates fail together, indicating the "
                 "architecture is not the right direction; explain preserved properties.",
        "STOP": "No meaningful advantage survives fair comparison against strong "
                "baselines.",
        "BLOCKED": "Environmental, isolation, or resource constraints prevent credible "
                   "evaluation (e.g. failed isolation/leakage audit or missing data).",
    },
}

DEFAULT_DEFINITIONS: dict[str, Any] = {
    "environment_separation": "Agent-facing modules receive only public schema and external "
                              "observations through a subprocess JSON-lines worker; hidden "
                              "specs, RNG, equations, latent variants and ground truth live "
                              "only in the worker/evaluator. Agent static imports are audited.",
    "hypothesis_language": "Machine-readable executable JSON specs: three categorical "
                           "templates over a declared primitive bank, continuous equation "
                           "templates, and one supplied 1-D friction template. No new "
                           "representation is claimed; outside-language episodes require "
                           "abstention.",
    "competing_hypotheses": "All in-language hypotheses consistent with external evidence are "
                            "maintained explicitly; active experiments discriminate behaviour "
                            "classes; independent fresh-instance validation is required.",
    "initial_and_active_experiments": "Every environment reset provides a fixed passive "
                                      "initial batch. Active experiments are interventions; "
                                      "reported experiment counts include main + validation "
                                      "queries and are compared fairly across baselines.",
    "internal_simulation_separation": "Simulated predictions are source='internal', stored "
                                      "separately, and can never enter the external evidence "
                                      "store or independent validation.",
    "scientific_memory": "Persistent JSON memory records hypotheses with lifecycle states "
                         "PROPOSED/UNDER_INVESTIGATION/REJECTED/INCONCLUSIVE/REVISED/"
                         "VALIDATED. Rejected entries and contradictions are retained; stale "
                         "validated memory is overridden by new external evidence; "
                         "investigation checkpoints support deterministic resumption.",
    "reuse": "Knowledge reuse adapts/validates prior executable hypotheses or prior external "
             "experimental records before full discovery. Relatedness is not supplied to the "
             "agent; the investigator retrieves by schema and must verify against current "
             "external evidence.",
    "frozen_reference": "Historical M2.1-M3 protocols, code, evidence and frozen concept "
                        "checkpoints are preserved unchanged. M4 compute is tracked separately.",
    "resource_budget": "M4 budget 8 GPU-hours separate from historical M2/M3; CLI rejects "
                       "higher limits; persistent ResourceTracker enforces aggregate budget; "
                       "stage cache/resume and CPU smoke mode are supported.",
}


def _smoke_stage_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically thin counts for CPU smoke runs while exercising every path."""
    smoke: dict[str, Any] = {
        "gate_b": {
            "known_solvable": {"categorical": {}, "numerical": {}},
            "genuine_unexplained": {"categorical": {}, "numerical": {}},
            "outside_language": {"categorical": {}, "numerical": {}},
            "unidentifiable": {"categorical": {}, "numerical": {}},
        },
        "gate_c": {"categorical": {}, "numerical": {}, "physics": {}},
        "gate_d_selection": {"n_tasks": 3, "budget": 8},
        "gate_d_discovery_contrast": {"categorical": {}},
        "gate_e_permutation": {"categorical": {}, "numerical": {}},
        "gate_f_abstention": {"categorical": {}, "numerical": {}},
        "gate_g_reuse": {"categorical": {}, "numerical": {}},
        "gate_h_open_ended": {"categorical": {}, "numerical": {}},
    }
    # Keep one seed per selected profile so hidden branches/variants are all exercised.
    for case_kind, env_map in smoke["gate_b"].items():
        for env, source_profiles in counts.get("gate_b", {}).get(case_kind, {}).items():
            if source_profiles:
                first = next(iter(source_profiles))
                env_map[env][first] = 1
    for env in ("categorical", "numerical"):
        source_profiles = counts.get("gate_c", {}).get(env, {})
        keep = ["in_language_atomic", "in_language_conjunction", "in_language_switch",
                "linear", "threshold_relu", "conditional_linear"]
        selected = [p for p in source_profiles if p in keep][:3]
        for profile in selected:
            smoke["gate_c"][env][profile] = 1
    smoke["gate_c"]["physics"]["physics"] = 1
    for env in ("categorical", "numerical"):
        for profile in list(counts.get("gate_d_discovery_contrast", {}).get(env, {}))[:2]:
            smoke["gate_d_discovery_contrast"]["categorical"].setdefault(
                profile, 1) if env == "categorical" else None
        for profile in list(counts.get("gate_e_permutation", {}).get(env, {}))[:2]:
            smoke["gate_e_permutation"][env][profile] = 1
        for profile in list(counts.get("gate_f_abstention", {}).get(env, {}))[:2]:
            smoke["gate_f_abstention"][env][profile] = 1
        for profile in list(counts.get("gate_g_reuse", {}).get(env, {}))[:1]:
            smoke["gate_g_reuse"][env][profile] = 1
    for profile in ("in_language_atomic", "composition", "no_relation",
                    "outside_language", "unidentifiable", "changing"):
        if profile in counts.get("gate_h_open_ended", {}).get("categorical", {}):
            smoke["gate_h_open_ended"]["categorical"][profile] = 1
    for profile in ("linear", "no_relation", "outside_language", "unidentifiable",
                    "changing"):
        if profile in counts.get("gate_h_open_ended", {}).get("numerical", {}):
            smoke["gate_h_open_ended"]["numerical"][profile] = 1
    return smoke


def _build_seed_suites(base: int, counts: Mapping[str, Any], *,
                       smoke: bool = False) -> dict[str, Any]:
    from seedcode.meshconcept.m4.environments import oracle
    counts = _smoke_stage_counts(counts) if smoke else copy.deepcopy(dict(counts))
    used: set[tuple[str, int]] = set()
    suite_seeds: dict[str, Any] = {}
    stage_offsets = {
        "gate_b": 0, "gate_c": 100000, "gate_d_discovery_contrast": 200000,
        "gate_e_permutation": 250000, "gate_f_abstention": 300000,
        "gate_h_open_ended": 350000, "gate_g_reuse": 500000,
    }
    for stage, stage_cfg in counts.items():
        if stage in ("gate_d_selection", "gate_g_reuse"):
            continue
        if stage == "gate_b":
            stage_map: dict[str, Any] = {}
            case_counter = 0
            for case_kind in sorted(stage_cfg):
                env_map = stage_cfg[case_kind]
                case_map: dict[str, Any] = {}
                for env in sorted(env_map):
                    profile_counts = env_map[env]
                    env_map_out: dict[str, list[int]] = {}
                    for profile in sorted(profile_counts):
                        count = profile_counts[profile]
                        start = base + stage_offsets[stage] + case_counter * 2000
                        seeds = oracle.find_seeds(
                            env, profile, int(count), start,
                            exclude=[s for e, s in used if e == env])
                        used.update((env, int(s)) for s in seeds)
                        env_map_out[profile] = [int(s) for s in seeds]
                        case_counter += 1
                    case_map[env] = env_map_out
                stage_map[case_kind] = case_map
            suite_seeds[stage] = stage_map
        else:
            stage_map = {}
            env_counter = 0
            for env in sorted(stage_cfg):
                profile_counts = stage_cfg[env]
                if not isinstance(profile_counts, Mapping):
                    continue
                env_map_out = {}
                for profile in sorted(profile_counts):
                    count = profile_counts[profile]
                    start = base + stage_offsets[stage] + env_counter * 2000
                    seeds = oracle.find_seeds(
                        env, profile, int(count), start,
                        exclude=[s for e, s in used if e == env])
                    used.update((env, int(s)) for s in seeds)
                    env_map_out[profile] = [int(s) for s in seeds]
                    env_counter += 1
                stage_map[env] = env_map_out
            suite_seeds[stage] = stage_map
    # Transfer pairs for Stage G: source seed, related-structure parameter-shift target,
    # and an unrelated-structure control target.
    reuse_cfg = counts.get("gate_g_reuse", {})
    transfer_pairs: dict[str, Any] = {}
    pair_counter = 0
    for env in sorted(reuse_cfg):
        profile_counts = reuse_cfg[env]
        env_pairs: dict[str, list[dict[str, int]]] = {}
        for profile in sorted(profile_counts):
            count = profile_counts[profile]
            pairs = []
            for idx in range(int(count)):
                start_src = base + stage_offsets["gate_g_reuse"] + pair_counter * 3000
                source = oracle.find_seeds(
                    env, profile, 1, start_src,
                    exclude=[s for e, s in used if e == env])[0]
                used.add((env, int(source)))
                start_rel = base + 800000 + pair_counter * 3000
                related = oracle.find_structurally_related_seeds(
                    env, source, 1, start_rel,
                    exclude=[s for e, s in used if e == env])[0]
                used.add((env, int(related)))
                start_unrel = base + 1100000 + pair_counter * 3000
                unrelated = oracle.find_unrelated_seeds(
                    env, source, 1, start_unrel,
                    exclude=[s for e, s in used if e == env])[0]
                used.add((env, int(unrelated)))
                pairs.append({"source": int(source), "related_target": int(related),
                              "unrelated_target": int(unrelated), "pair_index": pair_counter})
                pair_counter += 1
            env_pairs[profile] = pairs
        transfer_pairs[env] = env_pairs
    return {"suite_seeds": suite_seeds, "transfer_pairs": transfer_pairs}


def compute_m4_fingerprints(*, dev_seed_base: int, audit_seed_base: int,
                            confirmation_seed_bases: Sequence[int],
                            stage_counts: Mapping[str, Any],
                            smoke: bool = False) -> dict[str, Any]:
    from seedcode.meshconcept.m4.environments import oracle
    suites: dict[str, Any] = {}
    splits = {
        "development": _build_seed_suites(int(dev_seed_base), stage_counts, smoke=smoke),
        "audit": _build_seed_suites(int(audit_seed_base), stage_counts, smoke=smoke),
    }
    for idx, base in enumerate(confirmation_seed_bases):
        splits[f"confirmation_{idx + 1}"] = _build_seed_suites(
            int(base), stage_counts, smoke=smoke)
    scenario_fps: dict[str, str] = {}
    for split_data in splits.values():
        seeds_by_env: dict[str, set[int]] = {}
        for stage_map in split_data["suite_seeds"].values():
            def walk(obj):
                if isinstance(obj, Mapping):
                    if set(obj.keys()) <= {"categorical", "numerical", "physics"} and \
                            all(isinstance(v, Mapping) for v in obj.values()):
                        for env, env_map in obj.items():
                            for prof, seeds in env_map.items():
                                if isinstance(seeds, list):
                                    seeds_by_env.setdefault(env, set()).update(
                                        int(s) for s in seeds)
                    else:
                        for v in obj.values():
                            walk(v)
            walk(stage_map)
        for env_pairs in split_data["transfer_pairs"].values():
            for pairs in env_pairs.values():
                for pair in pairs:
                    env = None
                    for e, env_pairs2 in split_data["transfer_pairs"].items():
                        if any(pair in plist for plist in env_pairs2.values()):
                            env = e
                            break
                    if env:
                        seeds_by_env.setdefault(env, set()).update(
                            int(pair[k]) for k in ("source", "related_target",
                                                   "unrelated_target"))
        for env, seeds in seeds_by_env.items():
            for seed in sorted(seeds):
                scenario_fps[f"{env}:{seed}"] = oracle.scenario_fingerprint(env, seed)
    return {"splits": splits, "scenario_spec_fingerprints": scenario_fps}


def _payload(protocol: "M4Protocol") -> dict[str, Any]:
    data = protocol.to_dict()
    data.pop("protocol_sha256", None)
    data.pop("schema_version", None)
    return data


def compute_m4_protocol_sha256(protocol: "M4Protocol") -> str:
    prefix = sha256_bytes(M4_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(canonical_json(_payload(protocol)).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


@dataclass(frozen=True)
class M4Protocol:
    protocol_id: str = "meshconcept-m4-v1"
    version: str = "0.1.0"
    created_before_formal_run: bool = True
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    dev_seed_base: int = DEFAULT_DEV_SEED_BASE
    audit_seed_base: int = DEFAULT_AUDIT_SEED_BASE
    confirmation_seed_bases: tuple[int, ...] = DEFAULT_CONFIRMATION_SEED_BASES
    stage_counts: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_STAGE_COUNTS))
    environment_config: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_ENVIRONMENT_CONFIG))
    language_config: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_LANGUAGE_CONFIG))
    thresholds: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_THRESHOLDS))
    definitions: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_DEFINITIONS))
    resource_budget: dict[str, Any] = field(default_factory=lambda: {
        "max_hours": DEFAULT_MAX_HOURS, "max_parameters_per_model": 100000,
        "max_gpu_memory_mb": None, "max_stage_seconds": None,
        "tracked_separately_from_m2": True, "tracked_separately_from_m3": True,
    })
    fingerprints: dict[str, Any] = field(default_factory=dict)
    protocol_sha256: str = ""

    def __post_init__(self) -> None:
        seeds = tuple(int(s) for s in self.seeds)
        if len(seeds) < 5 or len(set(seeds)) != len(seeds):
            raise ValueError("M4 protocol requires at least five unique paired seeds")
        object.__setattr__(self, "seeds", seeds)
        bases = tuple(int(b) for b in self.confirmation_seed_bases)
        if len(bases) < 2 or len(set(bases)) != len(bases):
            raise ValueError("M4 requires at least two independent confirmation bases")
        if len({int(self.dev_seed_base), int(self.audit_seed_base), *bases}) != 2 + len(bases):
            raise ValueError("development, audit and confirmation seed bases must be distinct")
        object.__setattr__(self, "confirmation_seed_bases", bases)
        if float(self.resource_budget.get("max_hours", DEFAULT_MAX_HOURS)) > DEFAULT_MAX_HOURS:
            raise ValueError("M4 max_hours may not exceed 8 without approval")
        if self.protocol_sha256 and self.protocol_sha256 != compute_m4_protocol_sha256(self):
            raise ValueError("M4 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_seed_bases"] = list(self.confirmation_seed_bases)
        data["schema_version"] = M4_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M4Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M4_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M4 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M4 protocol missing hash")
        kwargs = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_seed_bases"] = tuple(kwargs.get("confirmation_seed_bases", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_m4_protocol_sha256(protocol):
            raise ValueError("M4 protocol content hash mismatch")
        return protocol

    def resource_budget_object(self):
        from seedcode.meshconcept.m21.common import ResourceBudget
        return ResourceBudget(max_hours=float(self.resource_budget["max_hours"]),
                              max_parameters_per_model=int(
                                  self.resource_budget["max_parameters_per_model"]),
                              max_gpu_memory_mb=self.resource_budget.get("max_gpu_memory_mb"),
                              max_stage_seconds=self.resource_budget.get("max_stage_seconds"))


def create_m4_protocol(*, stage_counts: Mapping[str, Any] | None = None,
                       thresholds: Mapping[str, Any] | None = None,
                       environment_config: Mapping[str, Any] | None = None,
                       language_config: Mapping[str, Any] | None = None,
                       seeds: tuple[int, ...] = DEFAULT_SEEDS,
                       dev_seed_base: int = DEFAULT_DEV_SEED_BASE,
                       audit_seed_base: int = DEFAULT_AUDIT_SEED_BASE,
                       confirmation_seed_bases: Sequence[int] = DEFAULT_CONFIRMATION_SEED_BASES,
                       resource_budget: Mapping[str, Any] | None = None,
                       smoke: bool = False) -> M4Protocol:
    def merge(default, update):
        out = copy.deepcopy(default)
        if update:
            for key, value in dict(update).items():
                if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
                    out[key].update(copy.deepcopy(dict(value)))
                else:
                    out[key] = copy.deepcopy(value)
        return out
    counts = merge(DEFAULT_STAGE_COUNTS, stage_counts)
    thr = merge(DEFAULT_THRESHOLDS, thresholds)
    env_cfg = merge(DEFAULT_ENVIRONMENT_CONFIG, environment_config)
    lang_cfg = merge(DEFAULT_LANGUAGE_CONFIG, language_config)
    budget = {"max_hours": DEFAULT_MAX_HOURS, "max_parameters_per_model": 100000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None,
              "tracked_separately_from_m2": True, "tracked_separately_from_m3": True}
    if resource_budget:
        budget.update(dict(resource_budget))
    fingerprints = compute_m4_fingerprints(
        dev_seed_base=int(dev_seed_base), audit_seed_base=int(audit_seed_base),
        confirmation_seed_bases=tuple(confirmation_seed_bases),
        stage_counts=counts, smoke=bool(smoke))
    provisional = M4Protocol(
        seeds=tuple(seeds), dev_seed_base=int(dev_seed_base),
        audit_seed_base=int(audit_seed_base),
        confirmation_seed_bases=tuple(confirmation_seed_bases),
        stage_counts=counts, environment_config=env_cfg,
        language_config=lang_cfg, thresholds=thr, resource_budget=budget,
        fingerprints=fingerprints)
    return replace(provisional, protocol_sha256=compute_m4_protocol_sha256(provisional))


def save_m4_protocol(protocol: M4Protocol, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_m4_protocol(path: str | Path) -> M4Protocol:
    return M4Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m4_fingerprints(protocol: M4Protocol) -> None:
    recomputed = compute_m4_fingerprints(
        dev_seed_base=protocol.dev_seed_base, audit_seed_base=protocol.audit_seed_base,
        confirmation_seed_bases=protocol.confirmation_seed_bases,
        stage_counts=protocol.stage_counts, smoke=False)
    if recomputed != protocol.fingerprints:
        raise ValueError("M4 scenario suite/split fingerprints do not match frozen protocol")
