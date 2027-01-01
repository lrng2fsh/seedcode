"""M5 frozen protocol: suite seeds, gates, representation/context/world settings, budget."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m21.common import sha256_bytes
from seedcode.meshconcept.persistence import canonical_json

M5_PROTOCOL_SCHEMA_VERSION = "meshconcept-m5-protocol-v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_DEV_SEED_BASE = 60_000_000
DEFAULT_AUDIT_SEED_BASE = 70_000_000
DEFAULT_CONFIRMATION_SEED_BASES = (120_000_000, 130_000_000)
DEFAULT_MAX_HOURS = 8.0

DEFAULT_STAGE_COUNTS: dict[str, Any] = {
    "stage_a": {"integration_m4_categorical_atomic": 1},
    "stage_b": {
        "categorical": {"in_language_atomic": 2, "in_language_conjunction": 2,
                        "in_language_switch": 2, "composition": 1,
                        "multiple_in_language": 1, "misleading": 1},
        "numerical": {"linear": 2, "quadratic": 2, "threshold_relu": 2,
                      "interaction": 2, "saturation": 2, "conditional_linear": 2,
                      "misleading": 1},
        "physics": {"physics": 2},
        "negative_controls": {
            "categorical": {"no_relation": 1, "unidentifiable": 1,
                            "changing": 1, "outside_language": 1},
            "numerical": {"no_relation": 1, "unidentifiable": 1, "changing": 1},
        },
        "noisy": {"numerical": {"linear_noisy": 1}},
    },
    "stage_c_representation": {
        "symbolic_friendly": {
            "categorical": {"in_language_atomic": 1, "in_language_switch": 1},
            "numerical": {"linear": 1, "threshold_relu": 1},
            "physics": {"physics": 1},
        },
        "neural_friendly": {
            "numerical": {"outside_language": 2, "linear_noisy": 1},
        },
    },
    "stage_d_compositional": {
        "m5_compositional": {
            "nested_affine": 1, "nested_product": 1, "bilinear_shift": 1,
            "conditional_product": 1, "conditional_plus_repeat": 1,
            "nested_conditional": 1, "repeated_transform": 1, "deep_gate": 1,
            "ternary_mix": 1, "conditional_bilinear": 1,
        },
        "out_of_language_controls": {"numerical": {"outside_language": 1}},
    },
    "stage_e_context_memory": {
        "pairs": {"categorical": {"in_language_atomic": 1},
                  "numerical": {"linear": 1}},
    },
    "stage_f_promotion": {
        "duplicate_pairs": {"categorical": {"in_language_atomic": 1}},
        "rollback": {"categorical": {"in_language_atomic": 1}},
    },
    "stage_g_routing": {
        "new_concepts": {"categorical": {"in_language_atomic": 2,
                                         "in_language_switch": 1},
                         "numerical": {"linear": 1, "threshold_relu": 1,
                                       "linear_noisy": 1}},
        "existing_tasks": 4, "queries_per_concept": 4,
    },
    "stage_h_lifelong": {
        "opportunities": {
            "confirmation_1": 13, "confirmation_2": 12,
            "default": 3,
        }
    },
    "stage_j_world_model": {"composition": {"categorical": {"composition": 1}}},
}

DEFAULT_ENVIRONMENT_CONFIG: dict[str, Any] = {
    "categorical": {"max_experiments": 240, "initial_observations": 24},
    "numerical": {"max_experiments": 200, "initial_observations": 28},
    "physics": {"max_experiments": 200, "initial_observations": 24},
    "m5_compositional": {"max_experiments": 240, "initial_observations": 24},
    "factory": {"neural_steps": 50, "hybrid_steps": 24, "hidden_dim": 16,
                "max_model_params": 100000, "max_candidates": 5},
    "validation": {"queries": 16, "budget": 20},
    "compositional_search": {"max_search_cost": 30000, "time_budget_seconds": 8.0},
    "context_memory": {"compatibility_threshold": 0.72,
                       "observation_compatibility_threshold": 0.93},
    "isolation": {
        "m4_worker_process_boundary_preserved": True,
        "m5_worker_process_boundary_required": True,
        "agent_modules_forbidden_hidden_imports": True,
        "evaluator_separate": True,
    },
}

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "gate_a_reference_integrity": {
        "m3_reproduction_accuracy_min": 0.90,
        "m4_relation_discovery_functional": True,
        "checkpoint_integrity_required": True,
        "isolation_and_leakage_audit_pass": True,
        "m4_integrity_audit_resolved_or_qualified": True,
        "historical_protocol_fingerprints_preserved": True,
        "memory_persistent": True,
    },
    "gate_b_autonomous_acquisition": {
        "categorical_complete_acquisition_min": 0.85,
        "numerical_complete_acquisition_min": 0.80,
        "downstream_reuse_success_min": 0.85,
        "no_human_supplied_identity_or_representation": True,
    },
    "gate_c_representation_reliability": {
        "automatic_within_best_fixed_ratio_max": 0.02,
        "report_total_resource_cost_and_complexity": True,
        "symbolic_neural_hybrid_candidate_construction_demonstrated": True,
        "no_forced_neural_when_unsupported": True,
    },
    "gate_d_compositional_discovery": {
        "novel_composition_success_min": 0.75,
        "reusable_abstractions_demonstrated": True,
        "heldout_validation_required": True,
        "report_search_cost_and_out_of_language": True,
    },
    "gate_e_context_memory": {
        "incompatible_negative_transfer_reduced_vs_unfiltered": True,
        "incompatible_degradation_vs_scratch_max": 0.05,
        "compatible_savings_required": True,
        "contradictory_evidence_preserved": True,
    },
    "gate_f_safe_promotion": {
        "false_promotion_rate_max": 0.05,
        "unnecessary_creation_rate_max": 0.05,
        "correct_abstention_on_unidentifiable": True,
        "quarantine_and_rollback_demonstrated": True,
    },
    "gate_g_routing_integration": {
        "new_concept_routing_success_min": 0.90,
        "existing_routing_degradation_max": 0.02,
        "checkpoints_unchanged": True,
        "report_total_integration_cost": True,
    },
    "gate_h_lifelong_acquisition": {
        "min_opportunities": 25,
        "acquisition_success_min": 0.80,
        "existing_degradation_max": 0.02,
        "mixed_downstream_success_min": 0.85,
        "report_registry_growth_and_duplication": True,
    },
    "gate_i_architectural_contribution": {
        "measurable_advantage_required": True,
        "compare_strong_conventional_alternatives": True,
        "report_symbolic_only_if_matching_or_exceeding": True,
    },
    "gate_j_world_model": {
        "improved_external_transition_prediction_after_acquisition": True,
        "multi_step_composition_predictions_verified": True,
        "explicit_uncertainty_and_unknown_handling": True,
        "internal_never_independent_evidence": True,
    },
    "decision_rule": {
        "PROCEED": "All pre-registered Gates A-J pass under the frozen protocol; "
                   "recommend M6 MeshWorld separately reviewed.",
        "REVISE": "Meaningful progress exists but essential acquisition, integration or "
                  "reliability capabilities remain insufficient.",
        "PIVOT": "Evidence favors a substantially different architecture (e.g. "
                 "symbolic-first/hybrid); explain preserved MeshConcept capabilities.",
        "STOP": "No meaningful architectural advantage survives fair comparison.",
        "BLOCKED": "Environment/isolation/resource constraints prevent credible evaluation.",
    },
}

DEFAULT_DEFINITIONS: dict[str, Any] = {
    "concept": "Unified heterogeneous executable knowledge unit with symbolic/neural/hybrid/"
               "compositional representation, schemas, roles, dependencies, applicability, "
               "context, evidence, competence, uncertainty, cost, provenance, lifecycle.",
    "acquisition": "Autonomous cycle: gap detection -> M4/M5 investigation -> competing "
                   "hypotheses -> experiments -> discovery -> factory candidates -> "
                   "representation selection -> independent validation -> promotion -> "
                   "registry/routing -> downstream reuse.",
    "representation_selection": "Held-out selection accuracy within 2 percentage points of "
                                "best candidate, then MDL/Pareto cost; symbolic preferred "
                                "when equivalent; neural/hybrid when symbolic inadequate.",
    "compositional_discovery": "Typed expression library and genetic program search over "
                               "small primitive vocabulary; no complete target template "
                               "is supplied. Novel composition is distinguished from "
                               "parameter discovery, learned neural approximation and "
                               "genuine unrestricted invention (not claimed).",
    "context_memory": "General vs context-specific vs episodic vs hypothetical vs rejected "
                      "knowledge with compatibility filtering and preserved contradictions.",
    "safe_promotion": "Independent external held-out evidence, budgeted validation queries, "
                      "schema/applicability/uncertainty/resource/regression/duplicate checks, "
                      "quarantine and snapshot rollback.",
    "routing": "Automatic descriptor construction (schema, roles, behavior, applicability, "
               "dependencies, embedding) from acquired concept metadata; no manual task map.",
    "world_model": "Observed/predicted/hypothetical/validated/uncertain/unknown transitions; "
                   "internal simulation never admitted as independent external evidence.",
    "resource_budget": "8 GPU-hours tracked separately from M2.1-M4; CPU smoke, CUDA "
                       "validation, stage cache/resume, deterministic seeds and budgets.",
}


def _smoke_counts() -> dict[str, Any]:
    return {
        "stage_a": {"integration_m4_categorical_atomic": 1},
        "stage_b": {
            "categorical": {"in_language_atomic": 1, "in_language_switch": 1},
            "numerical": {"linear": 1, "threshold_relu": 1},
            "physics": {"physics": 1},
            "negative_controls": {
                "categorical": {"no_relation": 1, "unidentifiable": 1},
                "numerical": {"outside_language": 1},
            },
            "noisy": {"numerical": {"linear_noisy": 1}},
        },
        "stage_c_representation": {
            "symbolic_friendly": {
                "categorical": {"in_language_atomic": 1},
                "numerical": {"linear": 1},
            },
            "neural_friendly": {"numerical": {"linear_noisy": 1}},
        },
        "stage_d_compositional": {
            "m5_compositional": {"nested_affine": 1, "nested_product": 1,
                                 "conditional_product": 1},
            "out_of_language_controls": {"numerical": {"outside_language": 1}},
        },
        "stage_e_context_memory": {
            "pairs": {"categorical": {"in_language_atomic": 1}}
        },
        "stage_f_promotion": {
            "duplicate_pairs": {"categorical": {"in_language_atomic": 1}},
            "rollback": {"categorical": {"in_language_atomic": 1}},
        },
        "stage_g_routing": {
            "new_concepts": {"categorical": {"in_language_atomic": 1},
                         "numerical": {"linear_noisy": 1}},
            "existing_tasks": 2, "queries_per_concept": 2,
        },
        "stage_h_lifelong": {"opportunities": {"confirmation_1": 2, "default": 2}},
        "stage_j_world_model": {"composition": {"categorical": {"composition": 1}}},
    }


def _generate_suites(base: int, counts: Mapping[str, Any], *, split: str,
                     smoke: bool = False) -> dict[str, Any]:
    from seedcode.meshconcept.m4.environments import oracle as m4o
    from seedcode.meshconcept.m5 import environment_oracle as m5o
    counts = _smoke_counts() if smoke else copy.deepcopy(dict(counts))
    used: set[tuple[str, int]] = set()
    cursor = {"offset": 0}

    def find(env: str, profile: str, count: int) -> list[int]:
        start = int(base) + cursor["offset"] * 1000
        cursor["offset"] += 1
        if env == "m5_compositional":
            seeds = m5o.find_seeds(profile, int(count), start,
                                   exclude=[s for e, s in used if e == env])
        else:
            seeds = m4o.find_seeds(env, profile, int(count), start,
                                   exclude=[s for e, s in used if e == env])
        used.update((env, int(s)) for s in seeds)
        return [int(s) for s in seeds]
    suites: dict[str, Any] = {}
    # Stage A
    suites["stage_a"] = {
        "integration_m4_categorical_atomic":
            find("categorical", "in_language_atomic", int(
                counts["stage_a"].get("integration_m4_categorical_atomic", 1)))[0]
    }
    # Stage B
    sb_cfg = counts["stage_b"]
    sb: dict[str, Any] = {"positive": {}, "negative": {}, "noisy": [], "physics": []}
    for env in ("categorical", "numerical"):
        sb["positive"][env] = {}
        for profile, cnt in sorted(sb_cfg.get(env, {}).items()):
            sb["positive"][env][profile] = ["_".join([env, profile, str(s)])
                for s in find(env, profile, int(cnt))] if False else find(env, profile, int(cnt))
    sb["physics"] = find("physics", "physics", int(
        sb_cfg.get("physics", {}).get("physics", 0)))
    for env, prof_map in sorted(sb_cfg.get("negative_controls", {}).items()):
        sb["negative"][env] = {}
        for profile, cnt in sorted(prof_map.items()):
            sb["negative"][env][profile] = find(env, profile, int(cnt))
    for env, prof_map in sorted(sb_cfg.get("noisy", {}).items()):
        for profile, cnt in sorted(prof_map.items()):
            base_profile = "linear" if profile.startswith("linear") else profile
            seeds = find(env, base_profile, int(cnt))
            for s in seeds:
                sb["noisy"].append({"environment": env, "profile": profile,
                                    "seed": int(s), "noisy": True})
    suites["stage_b"] = sb
    # Stage C
    sc: dict[str, Any] = {"symbolic_friendly": {}, "neural_friendly": {}}
    for group in ("symbolic_friendly", "neural_friendly"):
        for env, prof_map in sorted(counts["stage_c_representation"].get(group, {}).items()):
            sc[group][env] = {}
            for profile, cnt in sorted(prof_map.items()):
                if profile == "linear_noisy":
                    seeds = find("numerical", "linear", int(cnt))
                    sc[group][env][profile] = [
                        {"environment": "numerical", "profile": "linear_noisy",
                         "seed": int(s), "noisy": True} for s in seeds]
                else:
                    sc[group][env][profile] = find(env, profile, int(cnt))
    suites["stage_c"] = sc
    # Stage D
    sd: dict[str, Any] = {"m5_compositional": {}, "out_of_language_controls": {}}
    for prof, cnt in sorted(counts["stage_d_compositional"].get("m5_compositional", {}).items()):
        sd["m5_compositional"][prof] = find("m5_compositional", prof, int(cnt))
    for env, prof_map in sorted(counts["stage_d_compositional"].get(
            "out_of_language_controls", {}).items()):
        sd["out_of_language_controls"][env] = {}
        for prof, cnt in sorted(prof_map.items()):
            sd["out_of_language_controls"][env][prof] = find(env, prof, int(cnt))
    suites["stage_d"] = sd
    # Stage E memory pairs: source/related/unrelated/incompatible seeds.
    se: dict[str, Any] = {}
    for env, prof_map in sorted(counts["stage_e_context_memory"].get("pairs", {}).items()):
        se[env] = {}
        for profile, cnt in sorted(prof_map.items()):
            pairs = []
            for _ in range(int(cnt)):
                source = find(env, profile, 1)[0]
                if env == "m4":
                    pass
                related_pool = m4o.find_structurally_related_seeds(
                    env, source, 1, int(base) + cursor["offset"] * 1000,
                    exclude=[s for e, s in used if e == env])
                cursor["offset"] += 1
                related = int(related_pool[0]); used.add((env, related))
                # Incompatible control: same public target/output variable as source but
                # unrelated structure/parameters, so unfiltered memory actually conflicts.
                source_truth = m4o.ground_truth(env, source)
                source_target = None
                if source_truth.get("relations"):
                    source_target = str(source_truth["relations"][0]["output"])
                source_sig = m4o.structure_key(env, source)
                unrelated = None
                if env == "categorical":
                    incompatible_pool_profiles = ("composition",
                                                  "multiple_in_language")
                else:
                    incompatible_pool_profiles = ("quadratic", "threshold_relu",
                                                  "interaction", "saturation",
                                                  "conditional_linear")
                scan = int(base) + 2_000_000 + cursor["offset"] * 1000
                cursor["offset"] += 1
                for _ in range(60000):
                    if scan in {s for e, s in used if e == env}:
                        scan += 1; continue
                    prof = m4o.scenario_profile(env, scan)
                    if prof in incompatible_pool_profiles:
                        truth = m4o.ground_truth(env, scan)
                        rels = truth.get("relations", [])
                        outputs = {str(r["output"]) for r in rels}
                        # Skip identity-like add(0) composition relations whose M4
                        # investigator candidate search is pathologically expensive.
                        skip_slow = False
                        if env == "categorical":
                            for rel in rels:
                                prim = rel.get("primitive") or {}
                                if prim.get("name") == "add" and int(
                                        prim.get("k", -1)) == 0:
                                    skip_slow = True; break
                        if rels and not skip_slow and \
                                m4o.structure_key(env, scan) != source_sig and \
                                (source_target is None or source_target in outputs):
                            unrelated = int(scan); break
                    scan += 1
                if unrelated is None:
                    # Relax target-variable match but keep multi-relation/different-profile
                    # incompatible context so negative transfer is still exercised.
                    scan = int(base) + 2_000_000 + cursor["offset"] * 1000
                    cursor["offset"] += 1
                    for _ in range(60000):
                        if scan in {s for e, s in used if e == env}:
                            scan += 1; continue
                        prof = m4o.scenario_profile(env, scan)
                        if prof in incompatible_pool_profiles:
                            truth = m4o.ground_truth(env, scan)
                            rels = truth.get("relations", [])
                            skip_slow = bool(env == "categorical" and any(
                                (r.get("primitive") or {}).get("name") == "add" and
                                int((r.get("primitive") or {}).get("k", -1)) == 0
                                for r in rels))
                            if rels and not skip_slow and \
                                    m4o.structure_key(env, scan) != source_sig:
                                unrelated = int(scan); break
                        scan += 1
                if unrelated is None:
                    unrelated = int(m4o.find_unrelated_seeds(
                        env, source, 1, int(base) + cursor["offset"] * 1000,
                        exclude=[s for e, s in used if e == env])[0])
                used.add((env, unrelated))
                # Compatible identical-context episode reuses the same public scenario
                # seed (and thus same worker sampling seed); related/incompatible use
                # distinct untouched scenario seeds.
                pairs.append({"source": int(source), "identical_sampling_seed":
                              int(source),
                              "related_target": int(related),
                              "unrelated_target": int(unrelated)})
            se[env][profile] = pairs
    suites["stage_e"] = se
    # Stage F
    sf: dict[str, Any] = {"duplicates": [], "rollback": []}
    for env, prof_map in sorted(counts["stage_f_promotion"].get(
            "duplicate_pairs", {}).items()):
        for prof, cnt in sorted(prof_map.items()):
            for s in find(env, prof, int(cnt)):
                sf["duplicates"].append({"environment": env, "profile": prof,
                                         "seed": int(s)})
    for env, prof_map in sorted(counts["stage_f_promotion"].get("rollback", {}).items()):
        for prof, cnt in sorted(prof_map.items()):
            for s in find(env, prof, int(cnt)):
                sf["rollback"].append({"environment": env, "profile": prof,
                                       "seed": int(s)})
    suites["stage_f"] = sf
    # Stage G
    sg: dict[str, Any] = {"new_concepts": {}, "existing_tasks":
        int(counts["stage_g_routing"].get("existing_tasks", 3)),
        "queries_per_concept": int(counts["stage_g_routing"].get(
            "queries_per_concept", 3))}
    for env, prof_map in sorted(counts["stage_g_routing"].get("new_concepts", {}).items()):
        sg["new_concepts"][env] = {}
        sg.setdefault("noisy_cases", {})
        for prof, cnt in sorted(prof_map.items()):
            if prof == "linear_noisy":
                seeds = find("numerical", "linear", int(cnt))
                sg["noisy_cases"][env] = [
                    {"environment": "numerical", "profile": "linear_noisy",
                     "seed": int(s), "noisy": True, "noisy_config": {
                         "continuous_output_vars": ["y0", "y1"], "noise_std": 0.05,
                         "seed": int(s) + 777}} for s in seeds]
            else:
                sg["new_concepts"][env][prof] = find(env, prof, int(cnt))
    suites["stage_g"] = sg
    # Stage H opportunities (fresh identifiable acquisitions across both envs)
    life_cfg = counts["stage_h_lifelong"].get("opportunities", {})
    if isinstance(life_cfg, Mapping):
        n_life = int(life_cfg.get(split, life_cfg.get("default", 3)))
    else:
        n_life = int(life_cfg)
    opps = []
    profiles_cat = ["in_language_atomic", "in_language_conjunction",
                    "in_language_switch"]
    profiles_num = ["linear", "threshold_relu", "interaction", "saturation"]
    for i in range(n_life):
        if i % 2 == 0:
            prof = profiles_cat[(i // 2) % len(profiles_cat)]
            seeds = find("categorical", prof, 1)
            opps.append({"environment": "categorical", "profile": prof,
                         "seed": int(seeds[0]), "identifiable": True})
        else:
            prof = profiles_num[(i // 2) % len(profiles_num)]
            seeds = find("numerical", prof, 1)
            opps.append({"environment": "numerical", "profile": prof,
                         "seed": int(seeds[0]), "identifiable": True})
    suites["stage_h"] = {"opportunities": opps}
    # Stage J world model composition episodes
    sj: dict[str, Any] = {}
    for env, prof_map in sorted(counts["stage_j_world_model"].get("composition", {}).items()):
        sj[env] = {}
        for prof, cnt in sorted(prof_map.items()):
            sj[env][prof] = find(env, prof, int(cnt))
    suites["stage_j"] = sj
    return suites


def compute_m5_fingerprints(*, dev_seed_base: int, audit_seed_base: int,
                            confirmation_seed_bases: Sequence[int],
                            stage_counts: Mapping[str, Any], smoke: bool = False
                            ) -> dict[str, Any]:
    from seedcode.meshconcept.m4.environments import oracle as m4o
    from seedcode.meshconcept.m5 import environment_oracle as m5o
    suites = {
        "development": _generate_suites(dev_seed_base, stage_counts,
                                        split="development", smoke=smoke),
        "audit": _generate_suites(audit_seed_base, stage_counts, split="audit",
                                  smoke=smoke),
    }
    for idx, base in enumerate(confirmation_seed_bases):
        split = f"confirmation_{idx + 1}"
        suites[split] = _generate_suites(base, stage_counts, split=split, smoke=smoke)
    fps = {}
    for split, suite in suites.items():
        envs: dict[str, set[int]] = {}
        def walk(obj):
            if isinstance(obj, Mapping):
                if "environment" in obj and "seed" in obj:
                    envs.setdefault(str(obj["environment"]), set()).add(int(obj["seed"]))
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)
        walk(suite)
        # stage suites store env profile seed lists without env label; recover keys
        if "stage_a" in suite:
            envs.setdefault("categorical", set()).add(int(
                suite["stage_a"]["integration_m4_categorical_atomic"]))
        if "stage_b" in suite:
            sb = suite["stage_b"]
            for env, prof_map in sb.get("positive", {}).items():
                for seeds in prof_map.values():
                    envs.setdefault(env, set()).update(int(s) for s in seeds)
            for env, prof_map in sb.get("negative", {}).items():
                for seeds in prof_map.values():
                    envs.setdefault(env, set()).update(int(s) for s in seeds)
            envs.setdefault("physics", set()).update(int(s) for s in sb.get("physics", []))
            for item in sb.get("noisy", []):
                envs.setdefault(item["environment"], set()).add(int(item["seed"]))
        if "stage_c" in suite:
            for group in suite["stage_c"].values():
                for env, prof_map in group.items():
                    for val in prof_map.values():
                        for item in val:
                            if isinstance(item, Mapping):
                                envs.setdefault(item["environment"], set()).add(
                                    int(item["seed"]))
                            else:
                                envs.setdefault(env, set()).add(int(item))
        if "stage_d" in suite:
            for seeds in suite["stage_d"]["m5_compositional"].values():
                envs.setdefault("m5_compositional", set()).update(int(s) for s in seeds)
            for env, pm in suite["stage_d"]["out_of_language_controls"].items():
                for seeds in pm.values():
                    envs.setdefault(env, set()).update(int(s) for s in seeds)
        if "stage_e" in suite:
            for env, pm in suite["stage_e"].items():
                for pairs in pm.values():
                    for p in pairs:
                        envs.setdefault(env, set()).update(
                            int(p[k]) for k in ("source", "related_target",
                                                "unrelated_target"))
        if "stage_f" in suite:
            for key in ("duplicates", "rollback"):
                for item in suite["stage_f"][key]:
                    envs.setdefault(item["environment"], set()).add(int(item["seed"]))
        if "stage_g" in suite:
            for env, pm in suite["stage_g"]["new_concepts"].items():
                for seeds in pm.values():
                    envs.setdefault(env, set()).update(int(s) for s in seeds)
        if "stage_h" in suite:
            for item in suite["stage_h"]["opportunities"]:
                envs.setdefault(item["environment"], set()).add(int(item["seed"]))
        if "stage_j" in suite:
            for env, pm in suite["stage_j"].items():
                for seeds in pm.values():
                    envs.setdefault(env, set()).update(int(s) for s in seeds)
        for env, seed_set in envs.items():
            for s in sorted(seed_set):
                if env == "m5_compositional":
                    fps[f"{env}:{s}"] = m5o.scenario_fingerprint(s)
                else:
                    fps[f"{env}:{s}"] = m4o.scenario_fingerprint(env, s)
    return {"suites": suites, "scenario_spec_fingerprints": fps}


def _payload(protocol: "M5Protocol") -> dict[str, Any]:
    data = protocol.to_dict()
    data.pop("protocol_sha256", None); data.pop("schema_version", None)
    return data


def compute_m5_protocol_sha256(protocol: "M5Protocol") -> str:
    prefix = sha256_bytes(M5_PROTOCOL_SCHEMA_VERSION.encode("utf-8"))
    body = sha256_bytes(canonical_json(_payload(protocol)).encode("utf-8"))
    return sha256_bytes(f"{prefix}:{body}".encode("utf-8"))


@dataclass(frozen=True)
class M5Protocol:
    protocol_id: str = "meshconcept-m5-v1"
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
    thresholds: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_THRESHOLDS))
    definitions: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(
        DEFAULT_DEFINITIONS))
    resource_budget: dict[str, Any] = field(default_factory=lambda: {
        "max_hours": DEFAULT_MAX_HOURS, "max_parameters_per_model": 100000,
        "max_gpu_memory_mb": None, "max_stage_seconds": None,
        "tracked_separately_from_m2": True, "tracked_separately_from_m3": True,
        "tracked_separately_from_m4": True,
    })
    fingerprints: dict[str, Any] = field(default_factory=dict)
    protocol_sha256: str = ""

    def __post_init__(self):
        seeds = tuple(int(s) for s in self.seeds)
        if len(seeds) < 5 or len(set(seeds)) != len(seeds):
            raise ValueError("M5 requires at least five unique paired seeds")
        object.__setattr__(self, "seeds", seeds)
        bases = tuple(int(b) for b in self.confirmation_seed_bases)
        if len(bases) < 2 or len(set(bases)) != len(bases):
            raise ValueError("M5 requires two independent confirmation bases")
        if len({int(self.dev_seed_base), int(self.audit_seed_base), *bases}) != 2 + len(bases):
            raise ValueError("dev/audit/confirmation bases must be distinct")
        object.__setattr__(self, "confirmation_seed_bases", bases)
        if float(self.resource_budget.get("max_hours", DEFAULT_MAX_HOURS)) > DEFAULT_MAX_HOURS:
            raise ValueError("M5 max_hours may not exceed 8 without approval")
        if self.protocol_sha256 and self.protocol_sha256 != compute_m5_protocol_sha256(self):
            raise ValueError("M5 protocol content hash mismatch")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["confirmation_seed_bases"] = list(self.confirmation_seed_bases)
        data["schema_version"] = M5_PROTOCOL_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M5Protocol":
        payload = dict(data)
        if payload.pop("schema_version", None) != M5_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported M5 protocol schema")
        if "protocol_sha256" not in payload:
            raise ValueError("M5 protocol missing hash")
        kwargs = {k: payload[k] for k in cls.__dataclass_fields__ if k in payload}
        kwargs["seeds"] = tuple(kwargs.get("seeds", ()))
        kwargs["confirmation_seed_bases"] = tuple(kwargs.get("confirmation_seed_bases", ()))
        protocol = cls(**kwargs)
        if protocol.protocol_sha256 != compute_m5_protocol_sha256(protocol):
            raise ValueError("M5 protocol content hash mismatch")
        return protocol


def create_m5_protocol(*, stage_counts=None, thresholds=None,
                       environment_config=None, seeds=DEFAULT_SEEDS,
                       dev_seed_base=DEFAULT_DEV_SEED_BASE,
                       audit_seed_base=DEFAULT_AUDIT_SEED_BASE,
                       confirmation_seed_bases=DEFAULT_CONFIRMATION_SEED_BASES,
                       resource_budget=None, smoke: bool = False) -> M5Protocol:
    def merge(default, update):
        out = copy.deepcopy(default)
        if update:
            for k, v in dict(update).items():
                if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
                    out[k].update(copy.deepcopy(dict(v)))
                else:
                    out[k] = copy.deepcopy(v)
        return out
    counts = merge(DEFAULT_STAGE_COUNTS, stage_counts)
    if smoke:
        counts = _smoke_counts()
        # Smoke uses a dedicated low seed family so it can never inspect formal
        # development/audit/confirmation seeds.
        dev_seed_base = 1_000_000
        audit_seed_base = 3_000_000
        confirmation_seed_bases = (4_000_000, 5_000_000)
    thr = merge(DEFAULT_THRESHOLDS, thresholds)
    env_cfg = merge(DEFAULT_ENVIRONMENT_CONFIG, environment_config)
    budget = {"max_hours": DEFAULT_MAX_HOURS, "max_parameters_per_model": 100000,
              "max_gpu_memory_mb": None, "max_stage_seconds": None,
              "tracked_separately_from_m2": True, "tracked_separately_from_m3": True,
              "tracked_separately_from_m4": True}
    if resource_budget:
        budget.update(dict(resource_budget))
    fps = compute_m5_fingerprints(
        dev_seed_base=int(dev_seed_base), audit_seed_base=int(audit_seed_base),
        confirmation_seed_bases=tuple(confirmation_seed_bases),
        stage_counts=counts, smoke=smoke)
    prov = M5Protocol(seeds=tuple(seeds), dev_seed_base=int(dev_seed_base),
                      audit_seed_base=int(audit_seed_base),
                      confirmation_seed_bases=tuple(confirmation_seed_bases),
                      stage_counts=counts, environment_config=env_cfg,
                      thresholds=thr, resource_budget=budget, fingerprints=fps)
    return replace(prov, protocol_sha256=compute_m5_protocol_sha256(prov))


def save_m5_protocol(protocol: M5Protocol, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol.to_dict(), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def load_m5_protocol(path: str | Path) -> M5Protocol:
    return M5Protocol.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def verify_m5_fingerprints(protocol: M5Protocol) -> None:
    rec = compute_m5_fingerprints(
        dev_seed_base=protocol.dev_seed_base, audit_seed_base=protocol.audit_seed_base,
        confirmation_seed_bases=protocol.confirmation_seed_bases,
        stage_counts=protocol.stage_counts, smoke=False)
    if rec != protocol.fingerprints:
        raise ValueError("M5 scenario suite/split fingerprints do not match frozen protocol")
