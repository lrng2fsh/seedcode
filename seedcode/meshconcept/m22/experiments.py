"""M2.2 experiments: Environments A-F with matched-budget accounting."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.config import MicroArchitectureConfig
from seedcode.meshconcept.m21 import concepts as m21concepts
from seedcode.meshconcept.m21.common import (
    ResourceTracker, load_m21_checkpoint, mean_std, save_m21_checkpoint,
)
from seedcode.meshconcept.m21.training import M21TrainingSpec
from seedcode.meshconcept.m22 import models as M
from seedcode.meshconcept.m22 import world as W
from seedcode.meshconcept.model import build_micro_model

TASK_ENV_KEYS = ("dataset_seed", "model_seed")


def _split_dict(splits: W.StateSplits) -> dict[str, np.ndarray]:
    return {"train": splits.train, "validation": splits.validation, "test": splits.test,
            "ood_test": splits.ood_test, "unseen_initial_pool": splits.unseen_initial_pool}


def _spec_from_protocol(protocol: Mapping[str, Any], *, steps: int | None = None,
                        batch_size: int | None = None, learning_rate: float | None = None,
                        eval_every: int | None = None, stop_on_mastery: bool | None = None,
                        distill_weight: float | None = None) -> M.M22TrainSpec:
    cfg = protocol["concept_config"]
    return M.M22TrainSpec(
        steps=int(steps if steps is not None else cfg["steps"]),
        batch_size=int(batch_size if batch_size is not None else cfg["batch_size"]),
        learning_rate=float(learning_rate if learning_rate is not None
                            else cfg.get("learning_rate", 1e-3)),
        eval_every=int(eval_every if eval_every is not None else cfg["eval_every"]),
        stop_on_mastery=bool(stop_on_mastery if stop_on_mastery is not None
                             else cfg.get("stop_on_mastery", False)),
        mastery_threshold=float(cfg.get("mastery_threshold", 0.99)),
        min_steps_before_mastery=int(cfg.get("min_steps_before_mastery", 20)),
        distill_weight=float(distill_weight if distill_weight is not None else 0.5))


def _mesh_config(protocol: Mapping[str, Any]) -> dict[str, Any]:
    cfg = protocol["concept_config"]
    return {"hidden_dim": int(cfg["hidden_dim"]), "num_hidden_layers": int(cfg["num_hidden_layers"]),
            "activation": cfg.get("activation", "relu")}


def _train_mesh_set(
    concepts: Sequence[W.ConceptSpec], splits: Mapping[str, np.ndarray],
    label_tables: Mapping[int, Any], *, protocol: Mapping[str, Any], seed: int,
    device: torch.device, tracker: ResourceTracker,
    observable_mask: Sequence[bool] | None = None,
    spec: M.M22TrainSpec | None = None,
    save_root: Path | None = None,
    input_dim: int = W.STATE_DIM,
) -> tuple[dict[int, Any], dict[int, dict[str, Any]]]:
    cfg = _mesh_config(protocol)
    spec = spec or _spec_from_protocol(protocol)
    models: dict[int, Any] = {}
    results: dict[int, dict[str, Any]] = {}
    for concept in concepts:
        save_dir = (save_root / f"{concept.index}_{concept.name}" / "v1") if save_root else None
        model, result = M.train_mesh_concept(
            concept, splits, label_tables, input_dim=input_dim,
            observable_mask=observable_mask, model_config=cfg, spec=spec,
            seed=int(seed) * 1000 + 100 + int(concept.index), device=device,
            tracker=tracker, save_directory=save_dir, overwrite_checkpoint=True)
        models[int(concept.index)] = model
        results[int(concept.index)] = result
    return models, results


def _aggregate_runs(runs: Sequence[Mapping[str, Any]], extractor) -> dict[str, Any]:
    values = [extractor(run) for run in runs]
    numeric = [float(v) for v in values
               if isinstance(v, (int, float)) and not isinstance(v, bool)
               and np.isfinite(float(v))]
    if not numeric:
        return {"mean": None, "std": None, "n": 0, "runs_total": len(values)}
    mean, std = mean_std(numeric)
    return {"mean": mean, "std": std, "n": len(numeric), "runs_total": len(values)}


# ---------------------------------------------------------------------------
# Environment A — M2.1 discrete concept reproduction with corrected budgets
# ---------------------------------------------------------------------------

def run_env_a_reproduction(output_dir: str | Path, *, protocol: Mapping[str, Any],
                           device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
                           smoke: bool = False) -> dict[str, Any]:
    target_device = torch.device(device)
    if smoke:
        pairs = [(int(protocol["confirmation_dataset_seeds"][0]), 0)]
        seeds = (int(protocol["seeds"][0]),)
        mesh_steps, baseline_steps, batch = 2, 20, 32
    else:
        pairs = [(int(seed), i) for i, seed in enumerate(protocol["confirmation_dataset_seeds"])]
        seeds = tuple(int(s) for s in protocol["seeds"])
        mesh_steps, baseline_steps, batch = 800, 8000, 256
    runs: list[dict[str, Any]] = []
    for dataset_seed, _pair_index in pairs:
        splits = m21concepts.state_splits(dataset_seed)
        suites = m21concepts.generate_sequence_suites(dataset_seed, split=splits)
        cache = m21concepts._StateCache(target_device)
        for seed in seeds:
            t0 = time.perf_counter()
            # Mesh: 10 independent concept models, 800 steps each.
            mesh_models: dict[int, Any] = {}
            mesh_results: dict[int, dict[str, Any]] = {}
            mesh_spec = M21TrainingSpec(steps=mesh_steps, eval_every=max(1, mesh_steps),
                                        batch_size=batch)
            for concept_index in range(len(m21concepts.CONCEPTS)):
                cfg = MicroArchitectureConfig(
                    input_dim=m21concepts.STATE_DIM,
                    output_dim=int(m21concepts.TARGET_VOCAB_SIZE[concept_index]),
                    hidden_dim=32, num_hidden_layers=2, activation="relu")
                model, result = m21concepts.train_concept_classifier(
                    concept_index, cache, splits, cfg, mesh_spec,
                    seed=int(seed) * 1000 + 100 + concept_index, device=target_device,
                    tracker=tracker)
                mesh_models[concept_index] = model
                mesh_results[concept_index] = result
            mesh_seconds = time.perf_counter() - t0
            mesh_individual = m21concepts.evaluate_individual_mesh(
                mesh_models, cache, splits)
            mesh_seq5 = m21concepts.evaluate_sequences_mesh(
                mesh_models, suites["seq5_heldout"], device=target_device)
            mesh_seq10 = m21concepts.evaluate_sequences_mesh(
                mesh_models, suites["seq10_heldout"], device=target_device)
            mesh_flops = float(sum(r["estimated_training_flops"] for r in mesh_results.values()))
            # Monolithic matched examples (8000 steps, batch 256, equivalent to 800/concept).
            mono = m21concepts.build_concept_monolithic(
                int(seed) * 1000 + 200, hidden_dim=114, num_hidden_layers=2,
                activation="relu", device=target_device)
            t1 = time.perf_counter()
            mono_result = m21concepts.train_monolithic_concepts(
                mono, cache, splits, train_concepts=tuple(range(10)),
                spec=M21TrainingSpec(steps=baseline_steps, eval_every=max(1, baseline_steps // 8),
                                     batch_size=batch),
                seed=int(seed), tracker=tracker)
            mono_seconds = time.perf_counter() - t1
            mono_individual = m21concepts.evaluate_individual_monolithic(mono, cache, splits)
            mono_seq5 = m21concepts.evaluate_sequences_monolithic(
                mono, suites["seq5_heldout"], device=target_device)
            mono_seq10 = m21concepts.evaluate_sequences_monolithic(
                mono, suites["seq10_heldout"], device=target_device)
            # Conventional modular matched examples.
            modular = m21concepts.build_concept_modular(
                int(seed) * 1000 + 300, trunk_hidden=44, trunk_layers=2, head_hidden=34,
                activation="relu", device=target_device)
            t2 = time.perf_counter()
            mod_result = m21concepts.train_modular_concepts(
                modular, cache, splits, train_concepts=tuple(range(10)),
                spec=M21TrainingSpec(steps=baseline_steps, eval_every=max(1, baseline_steps // 8),
                                     batch_size=batch),
                seed=int(seed), tracker=tracker)
            mod_seconds = time.perf_counter() - t2
            mod_individual = m21concepts.evaluate_individual_modular(modular, cache, splits)
            mod_seq5 = m21concepts.evaluate_sequences_modular(
                modular, suites["seq5_heldout"], device=target_device)
            mod_seq10 = m21concepts.evaluate_sequences_modular(
                modular, suites["seq10_heldout"], device=target_device)

            def arm_entry(individual, seq5, seq10, flops, seconds, params=None):
                metric = float(np.mean([seq5["sequence_final_state_accuracy"],
                                        seq10["sequence_final_state_accuracy"]]))
                return {
                    "individual_mean_accuracy": float(individual["mean_accuracy"]),
                    "seq5_final_state_accuracy": float(seq5["sequence_final_state_accuracy"]),
                    "seq10_final_state_accuracy": float(seq10["sequence_final_state_accuracy"]),
                    "seq5_seq10_final_state_accuracy": metric,
                    "estimated_training_flops": float(flops),
                    "train_seconds": float(seconds),
                    "param_count_total": params,
                }

            mesh_entry = arm_entry(
                mesh_individual, mesh_seq5, mesh_seq10, mesh_flops, mesh_seconds,
                int(sum(r["param_count"] for r in mesh_results.values())))
            mono_entry = arm_entry(
                mono_individual, mono_seq5, mono_seq10, mono_result["estimated_training_flops"],
                mono_seconds, int(mono.param_count()))
            mod_entry = arm_entry(
                mod_individual, mod_seq5, mod_seq10, mod_result["estimated_training_flops"],
                mod_seconds, int(modular.param_count()))
            mono_entry["flops_ratio_vs_mesh"] = mono_entry["estimated_training_flops"] / mesh_flops
            mod_entry["flops_ratio_vs_mesh"] = mod_entry["estimated_training_flops"] / mesh_flops
            runs.append({
                "dataset_seed": int(dataset_seed), "model_seed": int(seed),
                "mesh": mesh_entry, "monolithic_matched_examples": mono_entry,
                "modular_matched_examples": mod_entry,
                "mesh_checkpoint_hashes": {
                    str(c): {"tensor_sha256": r["state_sha256"],
                             "param_count": r["param_count"]}
                    for c, r in mesh_results.items()},
            })
    def summarize(arm: str, key: str) -> dict[str, Any]:
        return _aggregate_runs(runs, lambda run: run[arm].get(key))

    result = {
        "stage": "A_reproduction",
        "smoke": bool(smoke),
        "description": "M2.1 discrete world reproduction on new confirmation datasets with "
                       "corrected matched-example budgets: mesh 800 steps per concept; joint "
                       "monolithic/modular 8000 steps each at batch 256 (equal per-concept "
                       "expected examples).",
        "reference": {
            "m21_mesh_seq5_seq10_final_state_accuracy": 1.0,
            "m21_matched_monolithic_seq5_seq10_final_state_accuracy": 1.0,
            "m21_matched_modular_seq5_seq10_final_state_accuracy": 1.0,
            "m21_matched_monolithic_flops_ratio": 10.06,
            "m21_matched_modular_flops_ratio": 2.39,
        },
        "pairs": [list(pair) for pair in pairs],
        "seeds": list(seeds),
        "runs": runs,
        "aggregate": {
            arm: {key: summarize(arm, key) for key in (
                "individual_mean_accuracy", "seq5_final_state_accuracy",
                "seq10_final_state_accuracy", "seq5_seq10_final_state_accuracy",
                "estimated_training_flops", "train_seconds", "flops_ratio_vs_mesh")}
            for arm in ("mesh", "monolithic_matched_examples", "modular_matched_examples")},
    }
    return result


# ---------------------------------------------------------------------------
# Environment B — matched-budget efficiency + related concept transfer;
# Environment C — composition (same stage, in-memory models)
# ---------------------------------------------------------------------------

def _resource_param_cap(protocol: Mapping[str, Any]) -> int:
    return int(protocol.get("resource_budget", {}).get(
        "max_parameters_per_model", 10**9))


def _find_dense_architecture(
    kind: str, input_dim: int, n_concepts: int, requested_params: int,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Architecture search capped by the frozen per-model parameter budget."""
    cap = _resource_param_cap(protocol)
    effective_target = int(min(int(requested_params), cap))
    for _ in range(20):
        if kind == "monolithic":
            arch = M.find_monolithic_architecture(input_dim, n_concepts, effective_target)
        else:
            arch = M.find_modular_architecture(input_dim, n_concepts, effective_target)
        if int(arch["param_count"]) <= cap:
            break
        effective_target = max(1, effective_target - max(
            1, int(arch["param_count"]) - cap + 1))
    arch["target_params_requested"] = int(requested_params)
    arch["capped_by_resource_budget"] = bool(effective_target < int(requested_params))
    arch["resource_param_cap"] = cap
    return arch


def _train_dense_arm(
    kind: str, concepts: Sequence[W.ConceptSpec], splits: Mapping[str, np.ndarray],
    label_tables: Mapping[int, Any], *, n_concepts: int, target_params: int,
    protocol: Mapping[str, Any], seed: int, device: torch.device,
    tracker: ResourceTracker, steps: int, batch_size: int, learning_rate: float,
    eval_every: int, stop_on_mastery: bool,
    observable_mask: Sequence[bool] | None = None, input_dim: int = W.STATE_DIM,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    arch = _find_dense_architecture(kind, input_dim, n_concepts, target_params, protocol)
    if kind == "monolithic":
        model = M.build_monolithic_model(input_dim, n_concepts, int(seed) * 1000 + 200,
                                         hidden_dim=arch["hidden_dim"],
                                         num_hidden_layers=arch["num_hidden_layers"],
                                         activation=arch["activation"], device=device)
    else:
        model = M.build_modular_model(input_dim, n_concepts, int(seed) * 1000 + 300,
                                      trunk_hidden=arch["trunk_hidden"],
                                      trunk_layers=arch["trunk_layers"],
                                      head_hidden=arch["head_hidden"],
                                      activation=arch["activation"], device=device)
    spec = _spec_from_protocol(protocol, steps=steps, batch_size=batch_size,
                               learning_rate=learning_rate, eval_every=eval_every,
                               stop_on_mastery=stop_on_mastery)
    t0 = time.perf_counter()
    if kind == "monolithic":
        result = M.train_monolithic_concepts(
            model, concepts, splits, label_tables, observable_mask=observable_mask,
            spec=spec, seed=int(seed), device=device, tracker=tracker)
    else:
        result = M.train_modular_concepts(
            model, concepts, splits, label_tables, observable_mask=observable_mask,
            spec=spec, seed=int(seed), device=device, tracker=tracker)
    wall = time.perf_counter() - t0
    return model, result, {"architecture": arch, "wall_seconds": float(wall)}


def run_env_b_and_c(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    smoke: bool = False, progress=None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    progress = progress or (lambda message: None)
    cfg = protocol["concept_config"]
    tcfg = protocol["transfer_config"]
    if smoke:
        pairs = [(int(protocol["confirmation_dataset_seeds"][0]), 0)]
        seeds = (int(protocol["seeds"][0]),)
        concept_steps, concept_batch, learning_rate = 2, 32, 0.01
        dense_batch, dense_lr, dense_steps = 16, 0.01, 10
        dense_eval_every, transfer_steps = 5, 2
        smoke_mode = True
    else:
        pairs = [(int(seed), i) for i, seed in enumerate(protocol["confirmation_dataset_seeds"])]
        seeds = tuple(int(s) for s in protocol["seeds"])
        concept_steps = int(cfg["steps"])
        concept_batch = int(cfg["batch_size"])
        learning_rate = float(cfg.get("learning_rate", 0.005))
        dense_batch = int(tcfg.get("dense_batch_size", 512))
        dense_lr = float(tcfg.get("dense_learning_rate", 0.005))
        # Derive the matched-example step budget from the frozen concept budget so the
        # joint baseline consumes the same expected number of examples per concept.
        dense_steps = int(round(
            concept_steps * concept_batch * 10 / dense_batch))
        dense_eval_every = int(tcfg.get("dense_eval_every", 200))
        transfer_steps = int(tcfg["new_steps"])
        smoke_mode = False
    base = W.base_concept_set(10)
    related = [replace(s, index=10 + i) for i, s in
               enumerate(W.related_concept_set(base))]
    unrelated = [replace(s, index=20 + i) for i, s in
                 enumerate(W.unrelated_concept_set(base, count=10))]
    all_concepts = base + related + unrelated
    target_vars_all = {spec.index: spec.target_var for spec in all_concepts}
    base_target_vars = {spec.index: spec.target_var for spec in base}

    efficiency_runs: list[dict[str, Any]] = []
    composition_runs: list[dict[str, Any]] = []
    transfer_runs: list[dict[str, Any]] = []
    for dataset_seed, _pair_index in pairs:
        splits = W.make_state_splits(dataset_seed)
        sd = _split_dict(splits)
        suites = W.generate_standard_suites(base, splits, dataset_seed=dataset_seed)
        tables_all = M.make_label_tables(all_concepts, sd, seed=dataset_seed)
        for seed in seeds:
            progress(f"[envB] ds={dataset_seed} seed={seed} efficiency...")
            # Primary matched-example efficiency condition: both arms train for the
            # pre-registered matched example budget (no early stopping) so the
            # training-example budgets and estimated FLOPs are directly matched.
            # Mastery is still detected from validation curves during training.
            mesh_spec = _spec_from_protocol(
                protocol, steps=concept_steps, batch_size=concept_batch,
                learning_rate=learning_rate, eval_every=max(10, concept_steps // 4),
                stop_on_mastery=False)
            t0 = time.perf_counter()
            mesh_models, mesh_results = _train_mesh_set(
                base, sd, tables_all, protocol=protocol, seed=seed, device=target_device,
                tracker=tracker, spec=mesh_spec, save_root=None,
                input_dim=W.STATE_DIM)
            mesh_wall_total = time.perf_counter() - t0
            mesh_training_seconds = float(sum(r["train_seconds"] for r in mesh_results.values()))
            mesh_eval = M.evaluate_mesh_individual(
                mesh_models, base, splits.test, tables_all, "test",
                observable_mask=None, device=target_device)
            mesh_suites = {
                name: M.evaluate_sequences_mesh(mesh_models, suite, observable_mask=None,
                                                device=target_device,
                                                target_vars=base_target_vars)
                for name, suite in suites.items()}
            mesh_total_params = int(sum(r["param_count"] for r in mesh_results.values()))
            mesh_total_flops = float(sum(r["estimated_training_flops"]
                                         for r in mesh_results.values()))
            mesh_mastery_flops = float(sum(
                r["flops_to_mastery"] for r in mesh_results.values()
                if r["flops_to_mastery"] is not None))
            mesh_mastered = all(r["mastered"] for r in mesh_results.values())
            mesh_mastery_examples = sum(
                r["examples_to_mastery"] for r in mesh_results.values()
                if r["examples_to_mastery"] is not None)
            # Dense baselines at matched total parameters and matched examples.
            dense_entries: dict[str, Any] = {}
            dense_models: dict[str, Any] = {}
            for kind, arm_name in (("monolithic", "monolithic"), ("modular", "modular")):
                model, result, extra = _train_dense_arm(
                    kind, base, sd, tables_all, n_concepts=len(base),
                    target_params=mesh_total_params, protocol=protocol, seed=seed,
                    device=target_device, tracker=tracker, steps=dense_steps,
                    batch_size=dense_batch, learning_rate=dense_lr,
                    eval_every=dense_eval_every, stop_on_mastery=False,
                    input_dim=W.STATE_DIM)
                dense_models[kind] = model
                if kind == "monolithic":
                    ev = M.evaluate_monolithic(model, base, splits.test, tables_all, "test",
                                               observable_mask=None, device=target_device)
                    seqs = {name: M.evaluate_sequences_monolithic(
                        model, suite, observable_mask=None, device=target_device,
                        target_vars=base_target_vars) for name, suite in suites.items()}
                else:
                    ev = M.evaluate_modular(model, base, splits.test, tables_all, "test",
                                            observable_mask=None, device=target_device)
                    seqs = {name: M.evaluate_sequences_modular(
                        model, suite, observable_mask=None, device=target_device,
                        target_vars=base_target_vars) for name, suite in suites.items()}
                dense_entries[arm_name] = {
                    "individual_mean_accuracy": ev["mean_target_accuracy_clean"],
                    "seq5_seq10_final_state_accuracy": float(np.mean([
                        seqs["seq5_heldout"]["sequence_final_state_accuracy"],
                        seqs["seq10_heldout"]["sequence_final_state_accuracy"]])),
                    "sequences": {n: {k: v for k, v in m.items() if k != "per_concept"}
                                  for n, m in seqs.items()},
                    "training": result, "architecture": extra["architecture"],
                    "wall_seconds": extra["wall_seconds"],
                    "param_count_total": int(model.param_count()),
                    "active_params_per_call": int(model.active_parameter_count_per_call()),
                }
                # Matched-FLOPs control: same estimated FLOPs as mesh, from scratch.
                if smoke_mode:
                    matched_steps = 5
                else:
                    denom = 6.0 * max(int(model.active_parameter_count_per_call()), 1) * dense_batch
                    matched_steps = max(1, int(round(mesh_total_flops / denom)))
                ctrl_model, ctrl_result, ctrl_extra = _train_dense_arm(
                    kind, base, sd, tables_all, n_concepts=len(base),
                    target_params=mesh_total_params, protocol=protocol, seed=seed + 1000,
                    device=target_device, tracker=tracker, steps=matched_steps,
                    batch_size=dense_batch, learning_rate=dense_lr,
                    eval_every=max(1, min(dense_eval_every, matched_steps)),
                    stop_on_mastery=False, input_dim=W.STATE_DIM)
                if kind == "monolithic":
                    ctrl_ev = M.evaluate_monolithic(
                        ctrl_model, base, splits.test, tables_all, "test",
                        observable_mask=None, device=target_device)
                else:
                    ctrl_ev = M.evaluate_modular(
                        ctrl_model, base, splits.test, tables_all, "test",
                        observable_mask=None, device=target_device)
                dense_entries[f"{arm_name}_matched_flops"] = {
                    "individual_mean_accuracy": ctrl_ev["mean_target_accuracy_clean"],
                    "steps": matched_steps, "training": ctrl_result,
                    "estimated_training_flops": ctrl_result["estimated_training_flops"],
                    "wall_seconds": ctrl_extra["wall_seconds"],
                    "architecture": ctrl_extra["architecture"],
                }
            efficiency_runs.append({
                "dataset_seed": int(dataset_seed), "model_seed": int(seed),
                "mesh": {
                    "individual_mean_accuracy": mesh_eval["mean_target_accuracy_clean"],
                    "seq5_seq10_final_state_accuracy": float(np.mean([
                        mesh_suites["seq5_heldout"]["sequence_final_state_accuracy"],
                        mesh_suites["seq10_heldout"]["sequence_final_state_accuracy"]])),
                    "sequences": {n: {k: v for k, v in m.items() if k != "per_concept"}
                                  for n, m in mesh_suites.items()},
                    "training": {
                        "steps_per_concept": concept_steps, "batch_size": concept_batch,
                        "total_steps": int(sum(r["steps"] for r in mesh_results.values())),
                        "examples_total": int(sum(r["examples_seen"] for r in mesh_results.values())),
                        "estimated_training_flops": mesh_total_flops,
                        "mastered_all": bool(mesh_mastered),
                        "mastery_flops": (mesh_mastery_flops if mesh_mastered else None),
                        "mastery_examples": (mesh_mastery_examples if mesh_mastered else None),
                        "mastery_wall_seconds": (
                            float(sum(r["train_seconds"] * (
                                (r["steps_to_mastery"] or r["steps"]) / max(r["steps"], 1))
                                for r in mesh_results.values())) if mesh_mastered else None),
                        "train_seconds": mesh_training_seconds,
                        "wall_seconds_total_including_build_and_eval": float(mesh_wall_total),
                        "param_count_total": mesh_total_params,
                        "active_params_per_call": int(mesh_results[0]["param_count"]),
                    },
                    "per_concept_results": {str(k): v for k, v in mesh_results.items()},
                },
                "dense": dense_entries,
            })
            # Environment C: evaluate all suites for mesh/monolithic/modular (in-memory).
            comp_entry: dict[str, Any] = {"dataset_seed": int(dataset_seed),
                                          "model_seed": int(seed), "arms": {}}
            for arm, seq_dict in (("mesh", mesh_suites),
                                  ("monolithic", dense_entries["monolithic"]["sequences"]),
                                  ("modular", dense_entries["modular"]["sequences"])):
                comp_entry["arms"][arm] = seq_dict
            comp_entry["arms"]["symbolic"] = {
                name: M.evaluate_sequences_symbolic(suite, base_target_vars)
                for name, suite in suites.items()}
            composition_runs.append(comp_entry)

            # Environment B transfer sub-experiment.
            progress(f"[envB] ds={dataset_seed} seed={seed} transfer...")
            related_spec = _spec_from_protocol(
                protocol, steps=transfer_steps, batch_size=concept_batch,
                learning_rate=learning_rate, eval_every=max(1, min(5, transfer_steps)),
                stop_on_mastery=True, distill_weight=float(tcfg.get("distill_weight", 0.5)))
            family_to_base = {spec.family_key: i for i, spec in enumerate(base)}
            variant_results: dict[str, dict[int, dict[str, Any]]] = {
                "from_scratch": {}, "related_weight_init": {}, "unrelated_weight_init": {},
                "distillation": {}}
            transfer_models: dict[str, dict[int, Any]] = {v: {} for v in variant_results}
            variant_results["distillation_unrelated"] = {}
            transfer_models["distillation_unrelated"] = {}
            for rel in related:
                old_index = family_to_base[rel.family_key]
                old_model = mesh_models[old_index]
                old_state = {k: v.detach().cpu().clone() for k, v in old_model.state_dict().items()}
                unrelated_old_index = (old_index + 3) % len(base)
                unrelated_model = mesh_models[unrelated_old_index]
                unrelated_state = {k: v.detach().cpu().clone()
                                   for k, v in unrelated_model.state_dict().items()}
                for variant, init_state, teacher in (
                        ("from_scratch", None, None),
                        ("related_weight_init", old_state, None),
                        ("unrelated_weight_init", unrelated_state, None),
                        ("distillation", None, old_model),
                        ("distillation_unrelated", None, unrelated_model)):
                    model, result = M.train_mesh_concept(
                        rel, sd, tables_all, input_dim=W.STATE_DIM, observable_mask=None,
                        model_config=_mesh_config(protocol), spec=related_spec,
                        seed=int(seed) * 1000 + 500 + int(rel.index), device=target_device,
                        tracker=tracker, init_state=init_state, teacher_model=teacher)
                    variant_results[variant][rel.index] = result
                    transfer_models[variant][rel.index] = model
            # Shared-encoder variant: joint trunk on old concepts, freeze, new heads only.
            shared_target_requested = int(30 * mesh_results[0]["param_count"])
            shared_arch = _find_dense_architecture(
                "modular", W.STATE_DIM, len(all_concepts), shared_target_requested,
                protocol)
            shared_model = M.build_modular_model(
                W.STATE_DIM, len(all_concepts), int(seed) * 1000 + 700,
                trunk_hidden=shared_arch["trunk_hidden"],
                trunk_layers=shared_arch["trunk_layers"],
                head_hidden=shared_arch["head_hidden"],
                activation=shared_arch["activation"], device=target_device)
            old_train_spec = _spec_from_protocol(
                protocol, steps=dense_steps, batch_size=dense_batch,
                learning_rate=dense_lr, eval_every=dense_eval_every, stop_on_mastery=False)
            old_train_concepts = [replace(s, index=s.index) for s in base]
            shared_old_result = M.train_modular_concepts(
                shared_model, old_train_concepts, sd, tables_all, observable_mask=None,
                spec=old_train_spec, seed=int(seed), device=target_device, tracker=tracker)
            old_before = M.evaluate_modular(shared_model, base, splits.test, tables_all,
                                            "test", observable_mask=None, device=target_device)
            new_spec = _spec_from_protocol(
                protocol, steps=max(1, transfer_steps * len(related) * concept_batch
                                    // dense_batch),
                batch_size=dense_batch, learning_rate=dense_lr,
                eval_every=max(1, min(dense_eval_every, transfer_steps)), stop_on_mastery=False)
            shared_new_result = M.train_modular_concepts(
                shared_model, related, sd, tables_all, observable_mask=None, spec=new_spec,
                seed=int(seed), device=target_device, tracker=tracker, freeze_trunk=True,
                trainable_concept_indices=[s.index for s in related])
            new_after_shared = M.evaluate_modular(shared_model, related, splits.test,
                                                  tables_all, "test", observable_mask=None,
                                                  device=target_device)
            old_after_shared = M.evaluate_modular(shared_model, base, splits.test, tables_all,
                                                  "test", observable_mask=None,
                                                  device=target_device)

            def variant_summary(results_map):
                entries = list(results_map.values())
                return {
                    "mean_steps_to_mastery": mean_std(
                        [r["steps_to_mastery"] for r in entries
                         if r["steps_to_mastery"] is not None])[0],
                    "mastered_fraction": float(np.mean([r["mastered"] for r in entries])),
                    "mean_examples_to_mastery": mean_std(
                        [r["examples_to_mastery"] for r in entries
                         if r["examples_to_mastery"] is not None])[0],
                    "mean_flops_to_mastery": mean_std(
                        [r["flops_to_mastery"] for r in entries
                         if r["flops_to_mastery"] is not None])[0],
                    "mean_examples_seen": mean_std([r["examples_seen"] for r in entries])[0],
                    "mean_estimated_training_flops": mean_std(
                        [r["estimated_training_flops"] for r in entries])[0],
                    "mean_test_accuracy_clean": mean_std(
                        [r["final_test_accuracy_clean"] for r in entries])[0],
                    "mean_test_accuracy_labels": mean_std(
                        [r["final_test_accuracy_labels"] for r in entries])[0],
                    "per_concept": {str(k): v for k, v in results_map.items()},
                }

            old_hashes_before = {str(c): r["state_sha256"] for c, r in mesh_results.items()}
            old_after_reeval = M.evaluate_mesh_individual(
                mesh_models, base, splits.test, tables_all, "test", observable_mask=None,
                device=target_device)
            old_hashes_after = {str(c): M.state_dict_sha256(mesh_models[c].state_dict())
                                for c in mesh_models}
            transfer_runs.append({
                "dataset_seed": int(dataset_seed), "model_seed": int(seed),
                "variants": {name: variant_summary(res) for name, res in
                             variant_results.items()},
                "shared_encoder": {
                    "architecture": shared_arch,
                    "old_pretraining": shared_old_result,
                    "new_head_training": shared_new_result,
                    "new_concepts_accuracy": new_after_shared["mean_target_accuracy_clean"],
                    "old_concepts_accuracy_before": old_before["mean_target_accuracy_clean"],
                    "old_concepts_accuracy_after": old_after_shared["mean_target_accuracy_clean"],
                    "new_steps_to_mastery": shared_new_result.get("steps_to_mastery"),
                    "new_examples_to_mastery": shared_new_result.get("examples_to_mastery"),
                    "new_flops_to_mastery": shared_new_result.get("flops_to_mastery"),
                    "new_examples_seen": shared_new_result.get("examples_seen"),
                    "new_estimated_training_flops": shared_new_result.get(
                        "estimated_training_flops"),
                },
                "old_retention": {
                    "old_accuracy_before": mesh_eval["mean_target_accuracy_clean"],
                    "old_accuracy_after": old_after_reeval["mean_target_accuracy_clean"],
                    "max_degradation": float(max(
                        0.0,
                        mesh_eval["mean_target_accuracy_clean"]
                        - old_after_reeval["mean_target_accuracy_clean"])),
                    "old_checkpoint_hashes_before": old_hashes_before,
                    "old_checkpoint_hashes_after": old_hashes_after,
                    "old_checkpoints_unchanged": bool(old_hashes_before == old_hashes_after),
                },
            })

    # Aggregations.
    def _mesh_training(run):
        return run["mesh"]["training"]

    def _dense_training(run, arm):
        return run["dense"][arm]["training"]

    efficiency_summary: dict[str, Any] = {"runs": len(efficiency_runs)}
    mesh_entry: dict[str, Any] = {
        "individual_mean_accuracy": _aggregate_runs(
            efficiency_runs, lambda run: run["mesh"]["individual_mean_accuracy"]),
        "seq5_seq10_final_state_accuracy": _aggregate_runs(
            efficiency_runs, lambda run: run["mesh"]["seq5_seq10_final_state_accuracy"]),
        "param_count_total": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["param_count_total"]),
        "active_params_per_call": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["active_params_per_call"]),
        "estimated_training_flops": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["estimated_training_flops"]),
        "train_seconds": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["train_seconds"]),
        "examples_total": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["examples_total"]),
        "total_steps": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["total_steps"]),
        "mastered_all": _aggregate_runs(
            efficiency_runs, lambda run: float(_mesh_training(run)["mastered_all"])),
        "mastery_flops": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["mastery_flops"]),
        "mastery_wall_seconds": _aggregate_runs(
            efficiency_runs, lambda run: _mesh_training(run)["mastery_wall_seconds"]),
    }
    efficiency_summary["mesh"] = mesh_entry
    for arm in ("monolithic", "modular"):
        entry: dict[str, Any] = {
            "individual_mean_accuracy": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: run["dense"][arm][
                    "individual_mean_accuracy"]),
            "seq5_seq10_final_state_accuracy": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: run["dense"][arm][
                    "seq5_seq10_final_state_accuracy"]),
            "param_count_total": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: run["dense"][arm]["param_count_total"]),
            "active_params_per_call": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: run["dense"][arm][
                    "active_params_per_call"]),
            "estimated_training_flops": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: _dense_training(run, arm)[
                    "estimated_training_flops"]),
            "train_seconds": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: _dense_training(run, arm)[
                    "train_seconds"]),
            "examples_seen": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: _dense_training(run, arm)[
                    "examples_seen"]),
            "total_steps": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: _dense_training(run, arm)["steps"]),
            "mastered": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: float(
                    _dense_training(run, arm)["mastered"])),
            "mastery_flops": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: _dense_training(run, arm)[
                    "flops_to_mastery"]),
            "mastery_wall_seconds": _aggregate_runs(
                efficiency_runs, lambda run, arm=arm: (
                    run["dense"][arm]["wall_seconds"]
                    if _dense_training(run, arm)["mastered"] else None)),
        }
        efficiency_summary[arm] = entry
        ctrl_arm = f"{arm}_matched_flops"
        efficiency_summary[ctrl_arm] = {
            "individual_mean_accuracy": _aggregate_runs(
                efficiency_runs, lambda run, ctrl_arm=ctrl_arm: run["dense"][ctrl_arm][
                    "individual_mean_accuracy"]),
            "steps": _aggregate_runs(
                efficiency_runs, lambda run, ctrl_arm=ctrl_arm: run["dense"][ctrl_arm][
                    "steps"]),
            "estimated_training_flops": _aggregate_runs(
                efficiency_runs, lambda run, ctrl_arm=ctrl_arm: run["dense"][ctrl_arm][
                    "estimated_training_flops"]),
            "train_seconds": _aggregate_runs(
                efficiency_runs, lambda run, ctrl_arm=ctrl_arm: run["dense"][ctrl_arm][
                    "wall_seconds"]),
        }
    # Per-seed paired flops ratios.
    for arm in ("monolithic", "modular"):
        efficiency_summary[f"mesh_vs_{arm}_flops_ratio"] = _aggregate_runs(
            efficiency_runs, lambda run, arm=arm: (
                run["dense"][arm]["training"]["estimated_training_flops"]
                / max(run["mesh"]["training"]["estimated_training_flops"], 1e-9)))
        efficiency_summary[f"mesh_vs_{arm}_wall_ratio"] = _aggregate_runs(
            efficiency_runs, lambda run, arm=arm: (
                run["dense"][arm]["wall_seconds"]
                / max(run["mesh"]["training"]["train_seconds"], 1e-9)))
    env_b = {
        "stage": "B_efficiency_and_transfer", "smoke": bool(smoke),
        "description": "Environment B: matched-budget efficiency on 10 base concepts and "
                       "related-concept transfer with random/unrelated controls; Environment C "
                       "composition evaluated on independent held-out suites.",
        "dataset_pairs": [list(p) for p in pairs], "model_seeds": list(seeds),
        "efficiency": {"runs": efficiency_runs, "aggregate": efficiency_summary},
        "transfer": {"runs": transfer_runs},
    }
    # Composition aggregate.
    suite_names = list(W.generate_standard_suites(
        base, W.make_state_splits(int(pairs[0][0])), dataset_seed=int(pairs[0][0])).keys())
    composition_summary: dict[str, Any] = {}
    for arm in ("mesh", "monolithic", "modular", "symbolic"):
        composition_summary[arm] = {}
        for suite_name in suite_names:
            composition_summary[arm][suite_name] = {
                key: _aggregate_runs(
                    composition_runs,
                    lambda run, arm=arm, suite_name=suite_name, key=key:
                    run["arms"][arm][suite_name][key])
                for key in ("sequence_final_state_accuracy", "zero_error_sequence_fraction",
                            "step_full_state_accuracy", "step_target_variable_accuracy",
                            "mean_steps_before_first_error", "error_rate_at_step_boundaries",
                            "latency_ms_per_sequence", "mean_active_parameters_per_step",
                            "activated_parameter_work_per_sequence")}
    heldout_suites = ("seq5_heldout", "seq10_heldout", "seq15_heldout",
                      "unseen_combinations", "unseen_initial_states")
    for arm in composition_summary:
        for run in composition_runs:
            run["arms"][arm]["heldout_composition_mean"] = float(np.mean([
                run["arms"][arm][suite]["sequence_final_state_accuracy"]
                for suite in heldout_suites]))
        composition_summary[arm]["heldout_composition_mean"] = _aggregate_runs(
            composition_runs, lambda run, arm=arm: run["arms"][arm]["heldout_composition_mean"])
    env_c = {
        "stage": "C_composition", "smoke": bool(smoke),
        "description": "Environment C: held-out composition suites for base-concept models "
                       "trained by the efficiency experiment (seq5/10/15, unseen combinations, "
                       "unseen initial states, OOD initial states, boundary error propagation).",
        "dataset_pairs": [list(p) for p in pairs], "model_seeds": list(seeds),
        "heldout_suites": list(heldout_suites),
        "runs": composition_runs, "aggregate": composition_summary,
    }
    return {"output_dir": str(output_dir), "env_b": env_b, "env_c": env_c}


# ---------------------------------------------------------------------------
# Environment D — continual acquisition (3 stages x 10 concepts)
# ---------------------------------------------------------------------------

def run_env_d_continual(output_dir: str | Path, *, protocol: Mapping[str, Any],
                        device: str | torch.device = "cpu",
                        tracker: ResourceTracker | None = None, smoke: bool = False) -> dict[str, Any]:
    target_device = torch.device(device)
    cfg = protocol["concept_config"]
    tcfg = protocol["transfer_config"]
    if smoke:
        pairs = [(int(protocol["confirmation_dataset_seeds"][0]), 0)]
        seeds = (int(protocol["seeds"][0]),)
        concept_steps, concept_batch, lr = 2, 32, 0.01
        dense_batch, dense_lr, dense_steps = 16, 0.01, 12
        dense_eval = 6
    else:
        pairs = [(int(s), i) for i, s in enumerate(protocol["confirmation_dataset_seeds"])]
        seeds = tuple(int(s) for s in protocol["seeds"])
        concept_steps = int(cfg["steps"]); concept_batch = int(cfg["batch_size"])
        lr = float(cfg.get("learning_rate", 0.005))
        dense_batch = int(tcfg.get("dense_batch_size", 512))
        dense_lr = float(tcfg.get("dense_learning_rate", 0.005))
        dense_steps = int(round(concept_steps * concept_batch * 10 / dense_batch))
        dense_eval = int(tcfg.get("dense_eval_every", 200))
    base = W.base_concept_set(10)
    stage2 = [replace(s, index=10 + i) for i, s in enumerate(W.related_concept_set(base))]
    stage3 = [replace(s, index=20 + i) for i, s in
              enumerate(W.unrelated_concept_set(base, count=10))]
    all_concepts = base + stage2 + stage3
    target_vars_all = {s.index: s.target_var for s in all_concepts}
    stage_sets = [set(s.index for s in base), set(s.index for s in stage2),
                  set(s.index for s in stage3)]
    runs: list[dict[str, Any]] = []
    for dataset_seed, _pair_index in pairs:
        splits = W.make_state_splits(dataset_seed)
        sd = _split_dict(splits)
        tables = M.make_label_tables(all_concepts, sd, seed=dataset_seed)
        suites2 = W.generate_standard_suites(
            base + stage2, splits, dataset_seed=dataset_seed,
            include_mixed=(stage_sets[0], stage_sets[1]))
        suites3 = W.generate_standard_suites(
            all_concepts, splits, dataset_seed=dataset_seed,
            include_mixed=(stage_sets[0], stage_sets[2]))
        mixed2 = suites2["mixed_old_new"]
        mixed3 = suites3["mixed_old_new"]
        for seed in seeds:
            base_spec = _spec_from_protocol(
                protocol, steps=concept_steps, batch_size=concept_batch,
                learning_rate=lr, eval_every=max(10, concept_steps // 4),
                stop_on_mastery=bool(cfg.get("stop_on_mastery", False)))
            run_entry: dict[str, Any] = {"dataset_seed": int(dataset_seed),
                                         "model_seed": int(seed), "arms": {}}
            # Mesh frozen arm.
            mesh_root = (Path(output_dir) / "models" / "m22" / "continual" /
                         f"ds{dataset_seed}" / f"seed{seed}" / "mesh")
            models: dict[int, Any] = {}
            mesh_costs: list[dict[str, Any]] = []
            stage_states: dict[str, Any] = {}
            hashes_after_stage1: dict[int, str] = {}
            old_before: dict[str, Any] = {}
            old_after_stage2: dict[str, Any] | None = None
            stage2_after_s2: dict[str, Any] | None = None
            for stage_index, concepts in enumerate((base, stage2, stage3), start=1):
                t0 = time.perf_counter()
                stage_models, stage_results = _train_mesh_set(
                    concepts, sd, tables, protocol=protocol, seed=seed, device=target_device,
                    tracker=tracker, spec=base_spec,
                    save_root=mesh_root / f"stage{stage_index}")
                models.update(stage_models)
                stage_seconds = time.perf_counter() - t0
                mesh_costs.append({
                    "stage": stage_index, "steps_total": int(sum(r["steps"] for r in stage_results.values())),
                    "examples_total": int(sum(r["examples_seen"] for r in stage_results.values())),
                    "estimated_training_flops": float(sum(r["estimated_training_flops"]
                                                           for r in stage_results.values())),
                    "train_seconds": float(sum(r["train_seconds"] for r in stage_results.values())),
                    "wall_seconds_total_including_build_and_io": float(stage_seconds),
                    "parameter_growth": int(sum(r["param_count"] for r in stage_results.values())),
                })
                if stage_index == 1:
                    old_before = M.evaluate_mesh_individual(
                        models, base, splits.test, tables, "test", observable_mask=None,
                        device=target_device)
                    hashes_after_stage1 = {c: r["state_sha256"] for c, r in stage_results.items()}
                if stage_index == 2:
                    old_after_stage2 = M.evaluate_mesh_individual(
                        models, base, splits.test, tables, "test", observable_mask=None,
                        device=target_device)
                    stage2_after_s2 = M.evaluate_mesh_individual(
                        models, stage2, splits.test, tables, "test", observable_mask=None,
                        device=target_device)
                if stage_index == 3:
                    stage2_before_s3 = stage2_after_s2
            old_after = M.evaluate_mesh_individual(
                models, base, splits.test, tables, "test", observable_mask=None,
                device=target_device)
            new2_after = M.evaluate_mesh_individual(
                models, stage2, splits.test, tables, "test", observable_mask=None,
                device=target_device)
            new3_after = M.evaluate_mesh_individual(
                models, stage3, splits.test, tables, "test", observable_mask=None,
                device=target_device)
            mixed2_eval = M.evaluate_sequences_mesh(models, mixed2, observable_mask=None,
                                                    device=target_device,
                                                    target_vars=target_vars_all)
            mixed3_eval = M.evaluate_sequences_mesh(models, mixed3, observable_mask=None,
                                                    device=target_device,
                                                    target_vars=target_vars_all)
            hashes_now = {
                c: M.state_dict_sha256(models[c].state_dict()) for c in range(10)}
            run_entry["arms"]["mesh_frozen"] = {
                "stage1_old_before": old_before["mean_target_accuracy_clean"],
                "stage1_old_after_stage2": old_after_stage2["mean_target_accuracy_clean"],
                "stage1_old_after_stage3": old_after["mean_target_accuracy_clean"],
                "stage2_before_stage3": stage2_before_s3["mean_target_accuracy_clean"],
                "stage2_after_stage3": new2_after["mean_target_accuracy_clean"],
                "stage3_new_accuracy": new3_after["mean_target_accuracy_clean"],
                "old_accuracy_degradation": float(max(
                    0.0, old_before["mean_target_accuracy_clean"]
                    - old_after["mean_target_accuracy_clean"])),
                "old_checkpoints_unchanged": bool(hashes_after_stage1 == hashes_now),
                "mixed_stage2_final_state_accuracy": float(
                    mixed2_eval["sequence_final_state_accuracy"]),
                "mixed_stage3_final_state_accuracy": float(
                    mixed3_eval["sequence_final_state_accuracy"]),
                "mixed_stage3_step_accuracy": float(mixed3_eval["step_full_state_accuracy"]),
                "mixed_stage3_error_boundary_rate": float(
                    mixed3_eval["error_rate_at_step_boundaries"]),
                "stage_costs": mesh_costs,
                "cumulative_flops": float(sum(c["estimated_training_flops"] for c in mesh_costs)),
                "cumulative_train_seconds": float(sum(c["train_seconds"] for c in mesh_costs)),
                "cumulative_steps": int(sum(c["steps_total"] for c in mesh_costs)),
                "total_parameters": int(sum(m.param_count() for m in models.values())),
                "parameter_growth_by_stage": [c["parameter_growth"] for c in mesh_costs],
            }
            # Dense arms: monolithic/modular sequential and replay.
            mesh_total_params = int(sum(m.param_count() for m in models.values()))
            for kind in ("monolithic", "modular"):
                arch = _find_dense_architecture(
                    kind, W.STATE_DIM, len(all_concepts), mesh_total_params, protocol)
                for replay in (False, True):
                    arm_name = f"{kind}_{'replay' if replay else 'sequential'}"
                    if kind == "monolithic":
                        dense = M.build_monolithic_model(
                            W.STATE_DIM, len(all_concepts), int(seed) * 1000 + 200,
                            hidden_dim=arch["hidden_dim"], num_hidden_layers=arch["num_hidden_layers"],
                            activation=arch["activation"], device=target_device)
                    else:
                        dense = M.build_modular_model(
                            W.STATE_DIM, len(all_concepts), int(seed) * 1000 + 300,
                            trunk_hidden=arch["trunk_hidden"], trunk_layers=arch["trunk_layers"],
                            head_hidden=arch["head_hidden"], activation=arch["activation"],
                            device=target_device)
                    spec_dense = _spec_from_protocol(
                        protocol, steps=dense_steps, batch_size=dense_batch,
                        learning_rate=dense_lr, eval_every=max(1, min(dense_eval, dense_steps)),
                        stop_on_mastery=True)
                    stage_costs = []
                    old_before_d = None
                    old_after2_d = None
                    old_after3_d = None
                    stage2_before_d = None
                    stage2_after_d = None
                    new3_d = None
                    previous: list[W.ConceptSpec] = []
                    for stage_index, concepts in enumerate((base, stage2, stage3), start=1):
                        t0 = time.perf_counter()
                        if kind == "monolithic":
                            res = M.train_monolithic_concepts(
                                dense, concepts, sd, tables, observable_mask=None,
                                spec=spec_dense, seed=int(seed), device=target_device,
                                tracker=tracker, replay_concepts=previous if replay else None)
                        else:
                            res = M.train_modular_concepts(
                                dense, concepts, sd, tables, observable_mask=None,
                                spec=spec_dense, seed=int(seed), device=target_device,
                                tracker=tracker, replay_concepts=previous if replay else None)
                        elapsed = time.perf_counter() - t0
                        stage_costs.append({
                            "stage": stage_index, "steps": res["steps"],
                            "examples_seen": res["examples_seen"],
                            "estimated_training_flops": res["estimated_training_flops"],
                            "train_seconds": float(res["train_seconds"]),
                            "wall_seconds_total_including_eval": float(elapsed),
                        })
                        if kind == "monolithic":
                            ev_old = M.evaluate_monolithic(
                                dense, base, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            ev2 = M.evaluate_monolithic(
                                dense, stage2, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            ev3 = M.evaluate_monolithic(
                                dense, stage3, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            mix3 = M.evaluate_sequences_monolithic(
                                dense, mixed3, observable_mask=None, device=target_device,
                                target_vars=target_vars_all)
                        else:
                            ev_old = M.evaluate_modular(
                                dense, base, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            ev2 = M.evaluate_modular(
                                dense, stage2, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            ev3 = M.evaluate_modular(
                                dense, stage3, splits.test, tables, "test",
                                observable_mask=None, device=target_device)
                            mix3 = M.evaluate_sequences_modular(
                                dense, mixed3, observable_mask=None, device=target_device,
                                target_vars=target_vars_all)
                        if stage_index == 1:
                            old_before_d = ev_old["mean_target_accuracy_clean"]
                        if stage_index == 2:
                            old_after2_d = ev_old["mean_target_accuracy_clean"]
                            stage2_before_d = ev2["mean_target_accuracy_clean"]
                        if stage_index == 3:
                            old_after3_d = ev_old["mean_target_accuracy_clean"]
                            stage2_after_d = ev2["mean_target_accuracy_clean"]
                            new3_d = ev3["mean_target_accuracy_clean"]
                        previous = previous + list(concepts)
                    run_entry["arms"][arm_name] = {
                        "stage1_old_before": old_before_d,
                        "stage1_old_after_stage2": old_after2_d,
                        "stage1_old_after_stage3": old_after3_d,
                        "stage2_before_stage3": stage2_before_d,
                        "stage2_after_stage3": stage2_after_d,
                        "stage3_new_accuracy": new3_d,
                        "old_accuracy_degradation": float(max(0.0, (old_before_d or 0.0)
                                                              - (old_after3_d if old_after3_d is not None else 0.0))),
                        "old_checkpoints_unchanged": False,
                        "mixed_stage3_final_state_accuracy": float(
                            mix3["sequence_final_state_accuracy"]),
                        "mixed_stage3_step_accuracy": float(mix3["step_full_state_accuracy"]),
                        "mixed_stage3_error_boundary_rate": float(
                            mix3["error_rate_at_step_boundaries"]),
                        "stage_costs": stage_costs,
                        "cumulative_flops": float(sum(c["estimated_training_flops"] for c in stage_costs)),
                        "cumulative_train_seconds": float(sum(c["train_seconds"] for c in stage_costs)),
                        "cumulative_steps": int(sum(c["steps"] for c in stage_costs)),
                        "total_parameters": int(dense.param_count()),
                        "replay_used": bool(replay),
                        "architecture": arch,
                    }
            runs.append(run_entry)
    arms = ("mesh_frozen", "monolithic_sequential", "monolithic_replay",
            "modular_sequential", "modular_replay")
    aggregate: dict[str, Any] = {}
    for arm in arms:
        aggregate[arm] = {}
        for key in ("stage1_old_before", "stage1_old_after_stage2",
                    "stage1_old_after_stage3", "stage2_before_stage3",
                    "stage2_after_stage3", "stage3_new_accuracy",
                    "old_accuracy_degradation", "mixed_stage2_final_state_accuracy",
                    "mixed_stage3_final_state_accuracy", "mixed_stage3_step_accuracy",
                    "mixed_stage3_error_boundary_rate", "cumulative_flops",
                    "cumulative_train_seconds", "cumulative_steps", "total_parameters"):
            aggregate[arm][key] = _aggregate_runs(
                runs, lambda run, arm=arm, key=key: run["arms"][arm].get(key))
        aggregate[arm]["old_checkpoints_unchanged"] = all(
            bool(run["arms"][arm].get("old_checkpoints_unchanged")) for run in runs)
    return {
        "stage": "D_continual", "smoke": bool(smoke),
        "description": "Three sequential 10-concept stages (old base, related, unrelated) with "
                       "matched per-concept examples per stage. Arms: frozen independent mesh, "
                       "monolithic sequential/replay, conventional modular sequential/replay.",
        "dataset_pairs": [list(p) for p in pairs], "model_seeds": list(seeds),
        "aggregate": aggregate, "runs": runs,
    }


# ---------------------------------------------------------------------------
# Environment E — isolated complexity axes
# ---------------------------------------------------------------------------

def _complexity_axis_run(
    axis: str, *, protocol: Mapping[str, Any], dataset_seed: int, seed: int,
    device: torch.device, tracker: ResourceTracker, smoke: bool = False
) -> dict[str, Any]:
    cfg = protocol["concept_config"]
    tcfg = protocol["transfer_config"]
    if smoke:
        concept_steps, concept_batch, lr = 2, 32, 0.01
        dense_batch, dense_lr = 16, 0.01
    else:
        concept_steps = int(cfg["steps"]); concept_batch = int(cfg["batch_size"])
        lr = float(cfg.get("learning_rate", 0.005))
        dense_batch = int(tcfg.get("dense_batch_size", 512))
        dense_lr = float(tcfg.get("dense_learning_rate", 0.005))
    splits = W.make_state_splits(dataset_seed)
    sd = _split_dict(splits)
    noise_prob = 0.0
    observable_mask: Sequence[bool] | None = None
    input_dim = W.STATE_DIM
    distractors: list[W.ConceptSpec] = []
    base = W.base_concept_set(10)
    if axis == "stochastic":
        concepts = base
        noise_prob = 0.2
    elif axis == "context_dependent":
        concepts = W.context_dependent_concepts(base)
    elif axis == "partially_observable":
        concepts = base
        observable_mask = W.partial_observable_mask([0, 1, 2, 3, 4, 5])
        input_dim = W.observable_input_dim(observable_mask)
    elif axis == "distractor_concepts":
        concepts = base
        distractors = [replace(s, index=10 + i) for i, s in
                       enumerate(W.unrelated_concept_set(base, count=30, threshold=2))]
    else:
        raise ValueError(axis)
    target_concepts = concepts
    all_concepts = concepts + distractors
    tables = M.make_label_tables(all_concepts, sd, noise_prob=noise_prob, seed=dataset_seed)
    target_vars = {s.index: s.target_var for s in all_concepts}
    suites = W.generate_standard_suites(concepts, splits, dataset_seed=dataset_seed)
    # Mesh: train target concepts only (independent; distractors not relevant).
    mesh_spec = _spec_from_protocol(
        protocol, steps=concept_steps, batch_size=concept_batch, learning_rate=lr,
        eval_every=max(10, concept_steps // 4),
        stop_on_mastery=bool(cfg.get("stop_on_mastery", False)))
    t0 = time.perf_counter()
    mesh_models, mesh_results = _train_mesh_set(
        concepts, sd, tables, protocol=protocol, seed=seed, device=device, tracker=tracker,
        observable_mask=observable_mask, spec=mesh_spec, input_dim=input_dim,
        save_root=None)
    mesh_wall = time.perf_counter() - t0
    mesh_eval = M.evaluate_mesh_individual(
        mesh_models, concepts, splits.test, tables, "test", observable_mask=observable_mask,
        device=device)
    mesh_suites = {
        name: M.evaluate_sequences_mesh(mesh_models, suite, observable_mask=observable_mask,
                                        device=device, target_vars=target_vars)
        for name, suite in (("seq5_heldout", suites["seq5_heldout"]),
                            ("seq10_heldout", suites["seq10_heldout"]))}
    mesh_flops = float(sum(r["estimated_training_flops"] for r in mesh_results.values()))
    mesh_total_params = int(sum(r["param_count"] for r in mesh_results.values()))
    # Dense baselines matched total params to mesh target models and matched examples per
    # concept over the concepts actually trained by each arm.
    dense_concepts = all_concepts if axis == "distractor_concepts" else concepts
    n_dense = len(dense_concepts)
    dense_steps = max(1, int(round(concept_steps * concept_batch * n_dense / dense_batch)))
    dense_entries: dict[str, Any] = {}
    for kind in ("monolithic", "modular"):
        # Dense budget matches total params of the concepts it must serve (target models only
        # for distractor axis comparison uses target mesh budget while dense trains distractors;
        # this is deliberately documented as a sparse-relevance asymmetry).
        target_params = mesh_total_params * n_dense // max(len(concepts), 1)
        model, result, extra = _train_dense_arm(
            kind, dense_concepts, sd, tables, n_concepts=max(s.index for s in all_concepts) + 1,
            target_params=target_params, protocol=protocol, seed=seed, device=device,
            tracker=tracker, steps=dense_steps, batch_size=dense_batch,
            learning_rate=dense_lr, eval_every=max(1, min(200, dense_steps)),
            stop_on_mastery=True, observable_mask=observable_mask, input_dim=input_dim)
        if kind == "monolithic":
            ev = M.evaluate_monolithic(
                model, concepts, splits.test, tables, "test",
                observable_mask=observable_mask, device=device)
        else:
            ev = M.evaluate_modular(
                model, concepts, splits.test, tables, "test",
                observable_mask=observable_mask, device=device)
        dense_entries[kind] = {
            "individual_mean_accuracy_clean": ev["mean_target_accuracy_clean"],
            "individual_mean_accuracy_labels": ev["mean_target_accuracy_labels"],
            "training": result, "architecture": extra["architecture"],
            "wall_seconds": extra["wall_seconds"],
            "param_count_total": int(model.param_count()),
            "active_params_per_call": int(model.active_parameter_count_per_call()),
            "trained_concept_count": n_dense,
        }
    result: dict[str, Any] = {
        "axis": axis, "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "noise_prob": noise_prob,
        "input_dim": int(input_dim),
        "trainable_concept_count_mesh": len(concepts),
        "trainable_concept_count_dense": n_dense,
        "mesh": {
            "individual_mean_accuracy_clean": mesh_eval["mean_target_accuracy_clean"],
            "individual_mean_accuracy_labels": mesh_eval["mean_target_accuracy_labels"],
            "seq5_final_state_accuracy": mesh_suites["seq5_heldout"][
                "sequence_final_state_accuracy"],
            "seq10_final_state_accuracy": mesh_suites["seq10_heldout"][
                "sequence_final_state_accuracy"],
            "train_seconds": float(mesh_wall), "estimated_training_flops": mesh_flops,
            "param_count_total": mesh_total_params,
            "active_params_per_call": int(mesh_results[0]["param_count"]),
            "per_concept": {str(k): {"test_accuracy_clean": v["final_test_accuracy_clean"],
                                     "test_accuracy_labels": v["final_test_accuracy_labels"]}
                            for k, v in mesh_results.items()},
        },
        "dense": dense_entries,
    }
    if axis == "stochastic":
        result["bayes_accuracy_ceiling"] = float(1.0 - noise_prob)
    if axis == "partially_observable":
        hidden = [6, 7]
        bayes_values = []
        per_concept_bayes = {}
        for spec in concepts:
            acc, _ = W.bayes_partial_observable_accuracy(spec, splits.test[:400], hidden)
            per_concept_bayes[spec.name] = acc
            bayes_values.append(acc)
        result["bayes_accuracy_ceiling"] = float(np.mean(bayes_values))
        result["per_concept_bayes"] = per_concept_bayes
    if axis == "distractor_concepts":
        result["distractor_count"] = len(distractors)
    return result


def run_env_e_complexity(output_dir: str | Path, *, protocol: Mapping[str, Any],
                         device: str | torch.device = "cpu",
                         tracker: ResourceTracker | None = None, smoke: bool = False) -> dict[str, Any]:
    target_device = torch.device(device)
    if smoke:
        pairs = [(int(protocol["confirmation_dataset_seeds"][0]), 0)]
        seeds = (int(protocol["seeds"][0]),)
    else:
        pairs = [(int(seed), i) for i, seed in enumerate(protocol["confirmation_dataset_seeds"])]
        seeds = tuple(int(s) for s in protocol["seeds"])
    axes = ("stochastic", "context_dependent", "partially_observable", "distractor_concepts")
    results: dict[str, Any] = {}
    for axis in axes:
        runs = []
        for dataset_seed, _pair_index in pairs:
            for seed in seeds:
                runs.append(_complexity_axis_run(
                    axis, protocol=protocol, dataset_seed=int(dataset_seed), seed=int(seed),
                    device=target_device, tracker=tracker, smoke=smoke))
        aggregate: dict[str, Any] = {}
        for arm in ("mesh", "monolithic", "modular"):
            def get_metric(run, arm, key):
                if arm == "mesh":
                    return run["mesh"].get(key)
                return run["dense"].get(arm, {}).get(key)
            aggregate[arm] = {
                "individual_mean_accuracy_clean": _aggregate_runs(
                    runs, lambda run, arm=arm: get_metric(run, arm, "individual_mean_accuracy_clean")),
                "individual_mean_accuracy_labels": _aggregate_runs(
                    runs, lambda run, arm=arm: get_metric(run, arm, "individual_mean_accuracy_labels")),
                "train_seconds": _aggregate_runs(
                    runs, lambda run, arm=arm: (run["mesh"].get("train_seconds") if arm == "mesh"
                                                else run["dense"][arm].get("wall_seconds"))),
                "estimated_training_flops": _aggregate_runs(
                    runs, lambda run, arm=arm: (run["mesh"].get("estimated_training_flops")
                                                if arm == "mesh" else
                                                run["dense"][arm]["training"]["estimated_training_flops"])),
                "param_count_total": _aggregate_runs(
                    runs, lambda run, arm=arm: get_metric(run, arm, "param_count_total")),
                "active_params_per_call": _aggregate_runs(
                    runs, lambda run, arm=arm: get_metric(run, arm, "active_params_per_call")),
            }
        aggregate["bayes_accuracy_ceiling"] = mean_std(
            [run.get("bayes_accuracy_ceiling") for run in runs
             if run.get("bayes_accuracy_ceiling") is not None])[0]
        results[axis] = {"aggregate": aggregate, "runs": runs}
    return {
        "stage": "E_complexity", "smoke": bool(smoke),
        "description": "Environment E isolates stochastic transitions (noise 0.2), context-"
                       "dependent rules, two partially observable variables and 30 distractor "
                       "concepts for the 10 target concepts.",
        "dataset_pairs": [list(p) for p in pairs], "model_seeds": list(seeds),
        "axes": results,
    }


# ---------------------------------------------------------------------------
# Environment F — scaling 10/25/50/100 concepts under bounded oracle routing
# ---------------------------------------------------------------------------

def run_env_f_scaling(output_dir: str | Path, *, protocol: Mapping[str, Any],
                      device: str | torch.device = "cpu",
                      tracker: ResourceTracker | None = None, smoke: bool = False) -> dict[str, Any]:
    target_device = torch.device(device)
    cfg = protocol["concept_config"]
    if smoke:
        pairs = [(int(protocol["confirmation_dataset_seeds"][0]), 0)]
        seeds = (int(protocol["seeds"][0]),)
        counts = [10, 25]
        concept_steps, concept_batch, lr, eval_every = 2, 32, 0.01, 2
        stop_on_mastery = False
    else:
        pairs = [(int(seed), i) for i, seed in enumerate(protocol["confirmation_dataset_seeds"])]
        seeds = tuple(int(s) for s in protocol["seeds"])
        counts = [int(c) for c in protocol["thresholds"]["gate_f_scalability"][
            "required_concept_counts"]]
        concept_steps = int(cfg["steps"]); concept_batch = int(cfg["batch_size"])
        lr = float(cfg.get("learning_rate", 0.005))
        eval_every = int(cfg.get("eval_every", 50))
        stop_on_mastery = bool(cfg.get("stop_on_mastery", False))
    runs: list[dict[str, Any]] = []
    scaling_root = Path(output_dir) / "models" / "m22" / "scaling"
    for count_index, dataset_seed in enumerate([p[0] for p in pairs]):
        split_cache: dict[int, W.StateSplits] = {}
        for seed in seeds:
            splits = split_cache.setdefault(int(dataset_seed), W.make_state_splits(dataset_seed))
            sd = _split_dict(splits)
            for n_concepts in counts:
                concepts = W.catalog_concepts(int(n_concepts))
                target_vars = {s.index: s.target_var for s in concepts}
                tables = M.make_label_tables(
                    concepts, {"train": splits.train, "validation": splits.validation,
                               "test": splits.test, "ood_test": splits.ood_test},
                    seed=int(dataset_seed))
                mesh_spec = _spec_from_protocol(
                    protocol, steps=concept_steps, batch_size=concept_batch,
                    learning_rate=lr, eval_every=eval_every,
                    stop_on_mastery=stop_on_mastery)
                save_models = (count_index == 0 and int(seed) == int(seeds[0]))
                save_root = (scaling_root / f"n{n_concepts}" / f"ds{dataset_seed}" /
                             f"seed{seed}") if save_models else None
                t0 = time.perf_counter()
                models, results = _train_mesh_set(
                    concepts, sd, tables, protocol=protocol, seed=seed,
                    device=target_device, tracker=tracker, spec=mesh_spec,
                    save_root=save_root, input_dim=W.STATE_DIM)
                train_wall = time.perf_counter() - t0
                eval_acc = M.evaluate_mesh_individual(
                    models, concepts, splits.test, tables, "test",
                    observable_mask=None, device=target_device)
                # Fixed 5-step composition over the first five concepts (present for every N).
                fixed_suite = W.make_sequence_suite(
                    "fixed_seq5", concepts, length=5, count=200,
                    initial_states=splits.test,
                    rng=np.random.default_rng([int(dataset_seed), 2299]),
                    restrict_concept_indices=[0, 1, 2, 3, 4],
                    metadata={"dataset_seed": int(dataset_seed)})
                fixed_eval = M.evaluate_sequences_mesh(
                    models, fixed_suite, observable_mask=None, device=target_device,
                    target_vars=target_vars)
                # Composition suite over all N concepts (seq5 heldout and unseen combos).
                comp_suites = W.generate_standard_suites(
                    concepts, splits, dataset_seed=int(dataset_seed)) if not smoke else {}
                comp_results = {}
                if not smoke:
                    for suite_name in ("seq5_heldout", "unseen_combinations"):
                        comp_results[suite_name] = M.evaluate_sequences_mesh(
                            models, comp_suites[suite_name], observable_mask=None,
                            device=target_device, target_vars=target_vars)
                # Routing overhead: direct oracle dict lookup vs linear scan.
                index_map = {int(s.index): s.index for s in concepts}
                route_ids = fixed_suite.concepts[:50].reshape(-1).tolist()
                t_route = time.perf_counter()
                for concept_id in route_ids:
                    _ = index_map[int(concept_id)]
                oracle_route_ms = (time.perf_counter() - t_route) * 1000.0 / max(
                    len(route_ids), 1)
                ids_list = [int(s.index) for s in concepts]
                scan_ids = fixed_suite.concepts[:10].reshape(-1).tolist()
                t_scan = time.perf_counter()
                for concept_id in scan_ids:
                    _ = ids_list.index(int(concept_id))
                scan_route_ms = (time.perf_counter() - t_scan) * 1000.0 / max(
                    len(scan_ids), 1)
                storage_bytes = None
                load_one_ms = None
                load_all_ms = None
                bytes_per_model = None
                if save_models and save_root is not None:
                    storage_bytes = int(sum(p.stat().st_size for p in save_root.rglob("*")
                                            if p.is_file()))
                    bytes_per_model = float(storage_bytes / max(n_concepts, 1))
                    first_manifest = sorted(save_root.glob("*/v1/manifest.json"))[0]
                    t_load = time.perf_counter()
                    state, manifest = load_m21_checkpoint(first_manifest.parent, map_location="cpu")
                    load_one_ms = (time.perf_counter() - t_load) * 1000.0
                    t_load_all = time.perf_counter()
                    for manifest_path in sorted(save_root.glob("*/v1/manifest.json")):
                        load_m21_checkpoint(manifest_path.parent, map_location="cpu")
                    load_all_ms = (time.perf_counter() - t_load_all) * 1000.0
                runs.append({
                    "dataset_seed": int(dataset_seed), "model_seed": int(seed),
                    "n_concepts": int(n_concepts),
                    "individual_mean_accuracy": eval_acc["mean_target_accuracy_clean"],
                    "fixed_seq5_final_state_accuracy": fixed_eval[
                        "sequence_final_state_accuracy"],
                    "fixed_seq5_latency_ms_per_sequence": fixed_eval[
                        "latency_ms_per_sequence"],
                    "fixed_seq5_active_params_per_step": fixed_eval[
                        "mean_active_parameters_per_step"],
                    "fixed_seq5_activated_param_work": fixed_eval[
                        "activated_parameter_work_per_sequence"],
                    "composition_accuracy": {name: res["sequence_final_state_accuracy"]
                                             for name, res in comp_results.items()},
                    "composition_mean_accuracy": (float(np.mean(
                        [res["sequence_final_state_accuracy"] for res in comp_results.values()]))
                        if comp_results else None),
                    "training": {
                        "total_steps": int(sum(r["steps"] for r in results.values())),
                        "examples_total": int(sum(r["examples_seen"] for r in results.values())),
                        "estimated_training_flops": float(sum(
                            r["estimated_training_flops"] for r in results.values())),
                        "train_seconds": float(train_wall),
                        "param_count_total": int(sum(r["param_count"] for r in results.values())),
                        "param_count_per_model": int(results[0]["param_count"]),
                        "active_params_per_call": int(results[0]["param_count"]),
                        "mastered_fraction": float(np.mean(
                            [r["mastered"] for r in results.values()])),
                        "storage_bytes_total": storage_bytes,
                        "bytes_per_model": bytes_per_model,
                        "load_one_model_ms": load_one_ms,
                        "load_all_models_ms": load_all_ms,
                    },
                    "routing": {"oracle_dict_lookup_ms_per_step": oracle_route_ms,
                                "linear_scan_ms_per_step": scan_route_ms,
                                "oracle_routing_used": True,
                                "learned_routing": False},
                })
    aggregate: dict[str, Any] = {}
    for n in counts:
        subset = [run for run in runs if run["n_concepts"] == n]
        entry: dict[str, Any] = {}
        for key in ("individual_mean_accuracy", "fixed_seq5_final_state_accuracy",
                    "fixed_seq5_latency_ms_per_sequence",
                    "fixed_seq5_active_params_per_step", "fixed_seq5_activated_param_work",
                    "composition_mean_accuracy"):
            entry[key] = _aggregate_runs(subset, lambda run, key=key: run.get(key))
        for key in ("total_steps", "examples_total", "estimated_training_flops",
                    "train_seconds", "param_count_total", "param_count_per_model",
                    "active_params_per_call", "mastered_fraction", "storage_bytes_total",
                    "bytes_per_model", "load_one_model_ms", "load_all_models_ms"):
            entry[key] = _aggregate_runs(
                subset, lambda run, key=key: run["training"].get(key))
        entry["oracle_dict_lookup_ms_per_step"] = _aggregate_runs(
            subset, lambda run: run["routing"]["oracle_dict_lookup_ms_per_step"])
        entry["linear_scan_ms_per_step"] = _aggregate_runs(
            subset, lambda run: run["routing"]["linear_scan_ms_per_step"])
        aggregate[str(n)] = entry
    return {
        "stage": "F_scaling", "smoke": bool(smoke),
        "description": "Scaling 10/25/50/100 independent concept models under bounded oracle "
                       "routing. Active inference compute for a fixed 5-transition sequence "
                       "must remain bounded; router is an oracle dict lookup, not learned.",
        "dataset_pairs": [list(p) for p in pairs], "model_seeds": list(seeds),
        "counts": counts, "aggregate": aggregate, "runs": runs,
        "limitations": "Oracle routing only; no learned routing (M3 not implemented). "
                       "Linear capability scan grows with N and is reported separately.",
    }

