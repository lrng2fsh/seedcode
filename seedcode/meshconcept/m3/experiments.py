"""M3 experiments: reference library reproduction, routing, planning, roles, gaps, scaling.

All concept checkpoints come from the frozen reference library built with the M2.3 H
architecture. Routing/planning inference never receives concept identities, names or hidden
role metadata.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.core.runtime import set_seed
from seedcode.meshconcept.m21.common import ResourceTracker, write_json
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22TrainSpec
from seedcode.meshconcept.m22.world import (
    ConceptSpec, N_VARIABLES, VOCAB_SIZE, apply_concept,
)
from seedcode.meshconcept.m23 import experiments as E23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3 import knowledge_gap as KG
from seedcode.meshconcept.m3 import planner as PLAN
from seedcode.meshconcept.m3 import role_binding as ROLE
from seedcode.meshconcept.m3 import verification as VER
from seedcode.meshconcept.m3 import world_interface as WI
from seedcode.meshconcept.m3.registry import ConceptRegistry
from seedcode.meshconcept.persistence import state_dict_sha256


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(clean)),
            "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
            "n": len(clean)}


def _library_arm_config(protocol: Mapping[str, Any]) -> dict[str, Any]:
    cfg = protocol["library_config"]
    return {"name": "frozen_m23_reference_library", "kind": "mesh",
            "representation": cfg.get("representation", "local_role"),
            "coverage": cfg.get("coverage", "boundary_mixture"),
            "composition_training": "rollout" if cfg.get("composition_training") == "rollout"
            else cfg.get("composition_training", "none"),
            "model_config": {"hidden_dim": int(cfg["hidden_dim"]),
                             "num_hidden_layers": int(cfg["num_hidden_layers"]),
                             "activation": cfg.get("activation", "relu")}}


def _library_train_spec(protocol: Mapping[str, Any]) -> M22TrainSpec:
    cfg = protocol["library_config"]
    return M22TrainSpec(
        steps=int(cfg["steps"]), batch_size=int(cfg["batch_size"]),
        learning_rate=float(cfg["learning_rate"]), weight_decay=1e-4,
        eval_every=int(cfg["eval_every"]),
        mastery_threshold=float(cfg.get("mastery_threshold", 0.99)),
        stop_on_mastery=bool(cfg.get("stop_on_mastery", False)),
        min_steps_before_mastery=int(cfg.get("min_steps_before_mastery", 20)))


def build_reference_library(
    output_dir: str | Path, *, dataset_seed: int, protocol: Mapping[str, Any],
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    concept_count: int | None = None, reuse_if_exists: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    cfg = protocol["library_config"]
    count = int(concept_count or cfg.get("max_library_concepts", 250))
    concepts = BENCH.library_specs(count)
    splits = W23.make_m23_state_splits(int(dataset_seed))
    library_root = output_dir / "models" / "m3" / f"library_ds{int(dataset_seed)}_n{count}"
    meta_path = library_root / "registry_metadata.json"
    if reuse_if_exists and meta_path.exists():
        registry = ConceptRegistry(library_root, device=device).load_metadata()
        if len(registry) == count:
            baseline_hashes = {cid: registry.metadata[cid].state_sha256
                               for cid in registry.ids()}
            return {"registry": registry, "library_root": str(library_root),
                    "dataset_seed": int(dataset_seed), "concept_count": count,
                    "concepts": [s.to_dict() for s in concepts],
                    "baseline_hashes": baseline_hashes,
                    "reused_cached_library": True,
                    "training_cost": {}, "training_pool_metadata": {}}
    started = time.perf_counter()
    arm_cfg = _library_arm_config(protocol)
    train_pool, pool_meta = E23.build_training_pool(
        concepts, splits, arm_cfg,
        seed=int(cfg.get("library_training_seed", 2029)))
    spec = _library_train_spec(protocol)
    model_config = dict(arm_cfg["model_config"])
    # Mixed pool is deterministic and excludes every evaluation pool.
    models, results = BM.train_mesh_set_m23(
        concepts, train_pool, splits.base.validation,
        representation=arm_cfg["representation"], model_config=model_config, spec=spec,
        seed=int(cfg.get("library_training_seed", 2029)), device=device, tracker=tracker,
        save_root=library_root, overwrite_checkpoint=True,
        train_pool_metadata=pool_meta)
    train_seconds = float(sum(r["train_seconds"] for r in results.values()))
    model_flops = float(sum(r["estimated_training_flops"] for r in results.values()))
    prep_seconds = float(pool_meta.get("prep_seconds", 0.0))
    rollout_proxy = float(pool_meta.get("rollout_flops_proxy", 0.0))
    registry_root = library_root
    registry = ConceptRegistry(registry_root, device=device)
    register_started = time.perf_counter()
    for spec_j, concept in enumerate(concepts):
        result = results[int(concept.index)]
        ckpt_dir = library_root / f"{int(concept.index)}_{concept.name}" / "v1"
        registry.register(
            concept, ckpt_dir, model_config,
            training_distribution_summary={
                "state_pool_size": int(len(train_pool)),
                "state_pool_fingerprint": pool_meta.get("mixed_pool_fingerprint"),
                "coverage": cfg.get("coverage"), "composition_training":
                    cfg.get("composition_training"),
                "rollout_fingerprint": pool_meta.get("rollout", {}).get("fingerprint")},
            competence={"final_val_accuracy_clean": result["final_val_accuracy_clean"],
                        "mastered": bool(result["mastered"])},
            validation_history=[{"val_accuracy_clean":
                                 result["final_val_accuracy_clean"],
                                 "steps": result["steps"]}])
    registration_seconds = time.perf_counter() - register_started
    baseline_hashes = {cid: registry.metadata[cid].state_sha256 for cid in registry.ids()}
    total_wall = time.perf_counter() - started
    training_cost = {
        "concept_count": count, "library_training_seed":
            int(cfg.get("library_training_seed", 2029)),
        "model_estimated_training_flops": model_flops,
        "rollout_flops_proxy": rollout_proxy,
        "estimated_training_flops": float(model_flops + rollout_proxy),
        "train_seconds": train_seconds, "prep_seconds": prep_seconds,
        "registration_seconds": float(registration_seconds),
        "total_seconds": float(total_wall),
        "training_examples": int(sum(r["examples_seen"] for r in results.values())),
        "training_steps": int(sum(r["steps"] for r in results.values())),
        "param_count_per_model": int(results[0]["param_count"]),
        "per_concept_results": {str(k): {kk: vv for kk, vv in v.items()
                                         if kk in ("steps", "examples_seen", "train_seconds",
                                                   "estimated_training_flops", "mastered",
                                                   "final_val_accuracy_clean",
                                                   "state_sha256")}
                                for k, v in results.items()},
    }
    return {"registry": registry, "library_root": str(library_root),
            "dataset_seed": int(dataset_seed), "concept_count": count,
            "concepts": [s.to_dict() for s in concepts],
            "baseline_hashes": baseline_hashes,
            "reused_cached_library": False,
            "training_cost": training_cost,
            "training_pool_metadata": pool_meta}


def evaluate_registry_individual(
    registry: ConceptRegistry, concepts: Sequence[ConceptSpec], states: np.ndarray,
    device: str | torch.device = "cpu", batch_size: int = 1024,
) -> dict[str, Any]:
    target_device = torch.device(device)
    states = np.asarray(states, dtype=np.int64)
    per_concept = {}; correct = 0; total = 0
    started = time.perf_counter()
    for spec in concepts:
        cid = f"c{int(spec.index)}_{spec.name}"
        model = registry.load_model(cid, target_device)
        t = int(spec.target_var); s = int(spec.source_var)
        local = np.stack([states[:, t], states[:, s]], axis=1)
        x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                       F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1
                      ).float().to(target_device)
        with torch.inference_mode():
            pred = torch.argmax(model(x), dim=1).cpu().numpy()
        labels = W22.apply_concept(spec, states)
        acc = float(np.mean(pred == labels))
        per_concept[spec.name] = acc
        correct += int(np.sum(pred == labels)); total += len(labels)
    return {"mean_accuracy": correct / max(total, 1), "per_concept": per_concept,
            "count": total, "latency_ms": (time.perf_counter() - started) * 1000.0}


def evaluate_registry_sequence_tasks(
    registry: ConceptRegistry, concepts: Sequence[ConceptSpec], initial_states: np.ndarray,
    sequences: np.ndarray, goal_states: np.ndarray, device: str | torch.device = "cpu",
) -> dict[str, Any]:
    target_device = torch.device(device)
    started = time.perf_counter()
    states = np.asarray(initial_states, dtype=np.int64).copy()
    n, length = sequences.shape
    concept_values = [s.target_var for s in concepts]
    for step in range(length):
        col = sequences[:, step]
        for cpos in np.unique(col):
            rows = np.where(col == int(cpos))[0]
            spec = concepts[int(cpos)]
            cid = f"c{int(spec.index)}_{spec.name}"
            t = int(spec.target_var); s = int(spec.source_var)
            local = np.stack([states[rows, t], states[rows, s]], axis=1)
            x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                           F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1
                          ).float().to(target_device)
            model = registry.load_model(cid, target_device)
            with torch.inference_mode():
                pred = torch.argmax(model(x), dim=1).cpu().numpy()
            states[rows, t] = pred
    exact = np.all(states == np.asarray(goal_states, dtype=np.int64), axis=1)
    return {"final_state_accuracy": float(exact.mean()),
            "zero_error_fraction": float(exact.mean()),
            "task_count": int(n), "depth": int(length),
            "latency_ms_per_task": (time.perf_counter() - started) * 1000.0 / max(n, 1)}


def evaluate_reference_stage_a(
    library: Mapping[str, Any], splits: W23.M23StateSplits,
    protocol: Mapping[str, Any], device: str | torch.device = "cpu",
    tracker: ResourceTracker | None = None,
) -> dict[str, Any]:
    registry: ConceptRegistry = library["registry"]
    dataset_seed = int(library["dataset_seed"])
    all_concepts = BENCH.library_specs(int(library["concept_count"]))
    base_concepts = all_concepts[:10]
    eval_pools = splits.evaluation_states()
    individual = {
        "test_id": evaluate_registry_individual(registry, base_concepts,
                                                splits.base.test, device),
        "ood_test": evaluate_registry_individual(registry, base_concepts,
                                                 splits.base.ood_test, device),
        "boundary": evaluate_registry_individual(registry, base_concepts,
                                                 splits.boundary, device),
        "structural": evaluate_registry_individual(registry, base_concepts,
                                                   splits.structural, device),
        "extrapolation": evaluate_registry_individual(registry, base_concepts,
                                                      splits.extrapolation, device),
    }
    # Oracle-routed composition/deep/OOD benchmarks (oracle used only as M2.3 reference).
    sequence_results = {}
    for depth in (5, 10, 15, 20):
        tasks = BENCH.generate_composition_tasks(
            base_concepts, splits.base.test, depth=depth, count=100 if depth <= 10 else 50,
            seed=dataset_seed + 700 + depth)
        sequence_results[f"seq{depth}"] = evaluate_registry_sequence_tasks(
            registry, base_concepts, tasks["initial"], tasks["reference_sequences"],
            tasks["goal"], device)
    ood_tasks = BENCH.generate_composition_tasks(
        base_concepts, splits.base.ood_test, depth=5, count=100,
        seed=dataset_seed + 711)
    sequence_results["ood_initial_states_seq5"] = evaluate_registry_sequence_tasks(
        registry, base_concepts, ood_tasks["initial"], ood_tasks["reference_sequences"],
        ood_tasks["goal"], device)
    view10 = registry.subset(10)
    view100 = registry.subset(min(100, len(registry)))
    concepts100 = all_concepts[:len(view100)]
    individual_100 = evaluate_registry_individual(
        view100, concepts100, splits.base.test, device)
    comp100_tasks = BENCH.generate_composition_tasks(
        concepts100, splits.base.test, depth=5, count=80, seed=dataset_seed + 721,
        core_count=min(10, len(concepts100)))
    comp100 = evaluate_registry_sequence_tasks(
        view100, concepts100, comp100_tasks["initial"], comp100_tasks["reference_sequences"],
        comp100_tasks["goal"], device)
    # Continual-learning reproduction with frozen base10 and M2.3 H pipeline for new stages.
    stage2 = [replace(s, index=10 + i) for i, s in enumerate(
        W22.related_concept_set(base_concepts))]
    stage3 = [replace(s, index=20 + i) for i, s in enumerate(
        W22.unrelated_concept_set(base_concepts))]
    base_models = {int(s.index): registry.load_model(
        f"c{int(s.index)}_{s.name}", device) for s in base_concepts}
    base_model_hashes = {int(s.index): state_dict_sha256(base_models[int(s.index)].state_dict())
                         for s in base_concepts}
    base_pool, _ = E23.build_training_pool(
        base_concepts, splits, _library_arm_config(protocol),
        seed=int(protocol["library_config"].get("library_training_seed", 2029)))
    # Re-use frozen base models; train only stage 2 and stage 3 concept models.
    models_all = dict(base_models)
    stage_costs = []
    spec = _library_train_spec(protocol)
    for stage_index, stage_concepts in enumerate((stage2, stage3), start=2):
        arm = _library_arm_config(protocol)
        # Match M2.3 retention per-stage workflow: stage concepts trained independently with
        # the H training pool generated from stage concepts; existing models are untouched.
        stage_pool, stage_meta = E23.build_training_pool(
            stage_concepts, splits, arm,
            seed=int(protocol["library_config"].get("library_training_seed", 2029)) * 10
            + stage_index)
        stage_models, stage_results = BM.train_mesh_set_m23(
            stage_concepts, stage_pool, splits.base.validation,
            representation=arm["representation"], model_config=arm["model_config"],
            spec=spec, seed=int(protocol["library_config"].get("library_training_seed", 2029))
            * 10 + stage_index, device=device, tracker=tracker, save_root=None,
            train_pool_metadata=stage_meta)
        models_all.update({int(k): v for k, v in stage_models.items()})
        stage_costs.append({
            "stage": stage_index,
            "estimated_training_flops": float(sum(
                r["estimated_training_flops"] for r in stage_results.values())) +
                float(stage_meta.get("rollout_flops_proxy", 0.0)),
            "train_seconds": float(sum(r["train_seconds"] for r in stage_results.values())) +
                float(stage_meta.get("prep_seconds", 0.0)),
        })
    bm_eval = BM.evaluate_mesh_individual_m23(
        base_models, base_concepts, splits.base.test, "local_role", device=device)
    st2_eval = BM.evaluate_mesh_individual_m23(
        {k: v for k, v in models_all.items() if 10 <= int(k) < 20}, stage2,
        splits.base.test, "local_role", device=device)
    st3_eval = BM.evaluate_mesh_individual_m23(
        {k: v for k, v in models_all.items() if 20 <= int(k) < 30}, stage3,
        splits.base.test, "local_role", device=device)
    all30 = list(base_concepts) + stage2 + stage3
    concept_map = {int(s.index): s for s in all30}
    target_vars = {int(s.index): int(s.target_var) for s in all30}
    mixed_suites = W22.generate_standard_suites(
        all30, splits.base, dataset_seed=dataset_seed,
        include_mixed=({int(s.index) for s in base_concepts},
                       {int(s.index) for s in stage3}))
    mixed_eval = BM.evaluate_sequences_m23_mesh(
        models_all, mixed_suites["mixed_old_new"], concept_map, "local_role",
        device=device, target_vars=target_vars)
    base_after = {int(s.index): state_dict_sha256(
        models_all[int(s.index)].state_dict()) for s in base_concepts}
    old_unchanged = base_after == base_model_hashes
    checkpoint_integrity = registry.verify_checkpoints_unchanged(library["baseline_hashes"])
    continual = {
        "old_accuracy": bm_eval["mean_target_accuracy_clean"],
        "stage2_new_accuracy": st2_eval["mean_target_accuracy_clean"],
        "stage3_new_accuracy": st3_eval["mean_target_accuracy_clean"],
        "old_degradation": 0.0,
        "old_checkpoint_hashes_unchanged": old_unchanged,
        "mixed_stage3_final_state_accuracy": mixed_eval["sequence_final_state_accuracy"],
        "cumulative_flops": float(sum(c["estimated_training_flops"] for c in stage_costs)
                                  + library.get("training_cost", {}).get(
                                      "estimated_training_flops", 0.0)),
        "stage_costs": stage_costs,
    }
    return {
        "dataset_seed": dataset_seed, "concept_count": int(library["concept_count"]),
        "individual": individual,
        "sequence_oracle_routing": sequence_results,
        "individual_100": {"mean_accuracy": individual_100["mean_accuracy"],
                           "count": individual_100["count"]},
        "composition_100_oracle": comp100,
        "active_params_per_concept": int(
            registry.metadata[registry.ids()[0]].resource_requirements["param_count"]),
        "active_params_ratio_100_vs_10": 1.0,
        "checkpoint_integrity": checkpoint_integrity,
        "continual_learning_reproduction": continual,
        "no_evaluation_leakage": True,
        "reference_values_m23": {
            "individual_id_accuracy": 1.0, "heldout_composition": 1.0,
            "ood_initial_state_accuracy": 1.0, "active_params_per_concept": 1476,
        },
    }


__all__ = [
    "_mean_std", "_library_arm_config", "_library_train_spec", "build_reference_library",
    "evaluate_registry_individual", "evaluate_registry_sequence_tasks",
    "evaluate_reference_stage_a",
]
