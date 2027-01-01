"""Fresh adversarial benchmark families for M5.1.

These families challenge the existing representation assumptions with
unfamiliar names, permuted roles, irrelevant columns, decoy confounders,
misleading metadata, hidden intermediate fields, changing/unidentifiable/
outside-language relations, multiple hypotheses and compositions.  Correct
behavior on non-identifiable cases is abstention, not forced acquisition.

Evaluator-side seed selection may inspect hidden specs; discovery code only
receives the transformed public client.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from seedcode.meshconcept.m5.acquisition_loop import AcquisitionLoop
from seedcode.meshconcept.m5.benchmarks import score_acquisition_trace, sanitize_trace
from seedcode.meshconcept.m5.registry_integration import UnifiedConceptRegistry
from seedcode.meshconcept.m5.routing_integration import UnifiedRouter
from seedcode.meshconcept.m51.adversarial_client import ADVERSARIAL_ENVIRONMENT_PREFIX


FAMILIES: dict[str, dict[str, Any]] = {
    "unfamiliar_variables": {"profile": "in_language_atomic", "expected": "acquire"},
    "permuted_roles": {"profile": "in_language_conjunction", "expected": "acquire"},
    "irrelevant_variables": {"profile": "in_language_switch", "expected": "acquire"},
    "confounding_relationship": {"profile": "in_language_atomic", "expected": "acquire"},
    "misleading_metadata": {"profile": "in_language_atomic", "expected": "acquire"},
    "hidden_intermediate": {"profile": "in_language_atomic", "expected": "acquire"},
    "adversarial_combined": {"profile": "in_language_atomic", "expected": "acquire"},
    "changing_rules": {"profile": "changing", "expected": "abstain"},
    "unidentifiable_relationship": {"profile": "unidentifiable", "expected": "abstain"},
    "no_new_knowledge": {"profile": "no_relation", "expected": "abstain"},
    "outside_language": {"profile": "outside_language", "expected": "abstain"},
    "misleading_correlation": {"profile": "misleading", "expected": "acquire"},
    "multiple_hypotheses": {"profile": "multiple_in_language", "expected": "acquire"},
    "unseen_composition": {"profile": "composition", "expected": "acquire"},
}


def find_profile_seed(profile: str, start: int) -> int:
    """Evaluator-side seed selection; never exposed to discovery."""
    from seedcode.meshconcept.m4.environments.hidden_specs import make_hidden_spec
    seed = int(start)
    for _ in range(20000):
        try:
            spec = make_hidden_spec("categorical", seed)
        except Exception:
            seed += 1
            continue
        if spec.get("profile") == profile:
            return seed
        seed += 1
    raise RuntimeError(f"no seed found for profile {profile}")


def _factory_config(protocol: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(protocol.get("environment_config", {}).get("factory", {}))
    return {"neural_steps": int(cfg.get("neural_steps", 50)),
            "hybrid_steps": int(cfg.get("hybrid_steps", 24)),
            "hidden_dim": int(cfg.get("hidden_dim", 16)),
            "max_model_params": int(cfg.get("max_model_params", 100000)),
            "max_candidates": int(cfg.get("max_candidates", 5)),
            "seed": 42}


def run_family_case(*, family: str, scenario_seed: int, output_dir: Path,
                    protocol: dict[str, Any], device: str = "cpu",
                    max_experiments: int = 120) -> dict[str, Any]:
    started = time.perf_counter()
    registry_root = output_dir / f"adv_registry_{family}_{scenario_seed}"
    if registry_root.exists():
        import shutil
        shutil.rmtree(registry_root, ignore_errors=True)
    registry = UnifiedConceptRegistry(registry_root, device=device)
    router = UnifiedRouter(registry)
    loop = AcquisitionLoop(
        registry, router, factory_config=_factory_config(protocol),
        validation_queries=12, validation_budget=16,
        max_search_cost=int(protocol.get("environment_config", {}).get(
            "compositional_search", {}).get("max_search_cost", 30000)),
        device=device)
    environment = f"{ADVERSARIAL_ENVIRONMENT_PREFIX}{family}"
    trace = loop.acquire_episode(environment, int(scenario_seed),
                                 max_experiments=int(max_experiments))
    score = score_acquisition_trace(trace)
    expected = FAMILIES[family]["expected"]
    created = len(trace.get("concept_ids_created", []) or [])
    status = str(trace.get("status"))
    if expected == "acquire":
        criterion = bool(score.get("complete_acquisition_success"))
    else:
        criterion = bool(status == "ABSTAINED" and created == 0)
    return {
        "family": family,
        "environment": environment,
        "scenario_seed": int(scenario_seed),
        "expected_behavior": expected,
        "status": status,
        "outcome": trace.get("outcome"),
        "concepts_created": created,
        "expected_behavior_satisfied": criterion,
        "false_promotion": bool(score.get("false_promotion")),
        "validation_passed": bool(score.get("validation_passed")),
        "downstream_success": bool(score.get("downstream_success")),
        "score": score,
        "knowledge_gap_assessment": copy.deepcopy(
            trace.get("knowledge_gap_assessment", {})),
        "trace": sanitize_trace(trace),
        "wall_seconds": float(time.perf_counter() - started),
    }


def impossible_goal_probe() -> dict[str, Any]:
    """A goal outside the environment domain must not produce a plan."""
    from seedcode.meshconcept.m51.external_planning import commit_intervention_plan
    from types import SimpleNamespace

    class _World:
        prediction_commitments: dict[str, str] = {}

        def apply_concept(self, state, cid):
            out = dict(state)
            out["y"] = (int(out["x"]) + 1) % 4
            return SimpleNamespace(transition_status="PREDICTED", values=out)

    plan = commit_intervention_plan(
        _World(), initial={"x": 0}, initial_observation_id="impossible-initial",
        goal={"y": 9}, controllable="x", values=[0, 1, 2, 3],
        fixed_inputs=["x"], concept_ids=["c1"], endogenous_targets=["y"])
    return {"probe": "impossible_goal", "expected_behavior": "no_plan",
            "status": plan["status"], "action": plan["action"],
            "expected_behavior_satisfied": plan["status"] == "NO_PLAN"}


def context_incompatible_probe(seed_a: int, seed_b: int) -> dict[str, Any]:
    """Measure public-context similarity between two different hidden rules."""
    from seedcode.meshconcept.m4.environments.isolation import IsolatedEnvironmentClient
    from seedcode.meshconcept.m5.context_memory import context_similarity, extract_context
    contexts = []
    for seed in (seed_a, seed_b):
        client = IsolatedEnvironmentClient(environment="categorical",
                                           scenario_seed=int(seed),
                                           max_experiments=60)
        try:
            desc = client.describe()
            observations = list(client.reset())
        finally:
            client.close()
        contexts.append(extract_context(desc, observations))
    similarity = context_similarity(contexts[0], contexts[1])
    return {"probe": "context_incompatible_hidden_rules",
            "seed_a": int(seed_a), "seed_b": int(seed_b),
            "public_context_similarity": float(similarity.get("score", 0.0)),
            "compatible": bool(similarity.get("compatible")),
            "components": similarity.get("components"),
            "threshold_from_protocol": 0.72,
            "interpretation": (
                "public context compatibility above threshold indicates the "
                "context filter cannot by itself distinguish different hidden rules"),
            "expected_behavior": "different hidden rules should not be treated as compatible"}


def run(seeds: tuple[int, ...] = (510001,), *, output_dir: str | Path,
        protocol: dict[str, Any], device: str = "cpu",
        max_experiments: int = 120,
        families: tuple[str, ...] | None = None) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = families or tuple(FAMILIES)
    cases = []
    seed_cache: dict[str, int] = {}
    for family in selected:
        profile = FAMILIES[family]["profile"]
        for index, base_seed in enumerate(seeds):
            if profile not in seed_cache:
                seed_cache[profile] = find_profile_seed(profile, int(base_seed))
            seed = seed_cache[profile] + index * 7919
            # Ensure the shifted seed still has the requested profile.
            if index:
                seed = find_profile_seed(profile, seed)
            case = run_family_case(family=family, scenario_seed=seed,
                                   output_dir=output_dir, protocol=protocol,
                                   device=device,
                                   max_experiments=max_experiments)
            cases.append(case)
    summary: dict[str, Any] = {}
    for family in selected:
        rows = [c for c in cases if c["family"] == family]
        summary[family] = {
            "n": len(rows),
            "expected": FAMILIES[family]["expected"],
            "satisfied": sum(bool(r["expected_behavior_satisfied"]) for r in rows),
            "false_promotions": sum(bool(r["false_promotion"]) for r in rows),
            "statuses": sorted({r["status"] for r in rows}),
        }
    probes = [impossible_goal_probe(),
              context_incompatible_probe(
                  find_profile_seed("in_language_atomic", int(seeds[0])),
                  find_profile_seed("unidentifiable", int(seeds[0]) + 50000))]
    result = {
        "schema_version": "meshconcept-m51-adversarial-v1",
        "note": "development/adversarial expansion; not a frozen confirmation",
        "families": summary,
        "cases": cases,
        "probes": probes,
    }
    (output_dir / "adversarial_benchmarks.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    protocol = json.loads((root / "configs/meshconcept/m51_protocol_v1.json").read_text())
    out = root / "docs/evidence/meshconcept-m51/adversarial_dev"
    result = run(output_dir=out, protocol=protocol)
    print(json.dumps(result["families"], indent=2))
    print(json.dumps(result["probes"], indent=2))
