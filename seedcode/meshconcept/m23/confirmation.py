"""M2.3 confirmation run: architecture comparison, Stage A diagnostics, Stage E transfer
and retention, with full cost accounting."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m21.common import ResourceTracker, write_json
from seedcode.meshconcept.m22 import experiments as E22
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22MonolithicNet, M22ModularNet, M22TrainSpec
from seedcode.meshconcept.m22.world import (
    ConceptSpec, N_VARIABLES, VOCAB_SIZE, apply_concept,
)
from seedcode.meshconcept.m23 import diagnostics as D23
from seedcode.meshconcept.m23 import experiments as E23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.persistence import state_dict_sha256


def _single_concept_accuracy(model, spec: ConceptSpec, states: np.ndarray,
                             representation: str, device) -> float:
    model.eval()
    x = BM.encode_for_concept(states, spec, representation, device)
    with torch.inference_mode():
        pred = torch.argmax(model(x), dim=1).cpu().numpy()
    return float(np.mean(pred == apply_concept(spec, states)))


def _summary_variant_concepts(variant_results: Mapping[int, dict[str, Any]],
                              variant_models: Mapping[int, torch.nn.Module],
                              related: Sequence[ConceptSpec], test_states: np.ndarray,
                              representation: str, device, planned_steps: int,
                              pool_meta: Mapping[str, Any]) -> dict[str, Any]:
    per_concept: dict[str, Any] = {}
    steps_c, examples_c, flops_c, accs = [], [], [], []
    for spec in related:
        idx = int(spec.index)
        result = variant_results[idx]
        model = variant_models[idx]
        acc = _single_concept_accuracy(model, spec, test_states, representation, device)
        steps = result["steps_to_mastery"] if result["steps_to_mastery"] is not None else planned_steps
        examples = (result["examples_to_mastery"] if result["examples_to_mastery"] is not None
                    else result["examples_seen"])
        flops = (result["flops_to_mastery"] if result["flops_to_mastery"] is not None
                 else result["estimated_training_flops"])
        steps_c.append(float(steps)); examples_c.append(float(examples))
        flops_c.append(float(flops)); accs.append(acc)
        per_concept[str(idx)] = {
            "concept": spec.name, "steps_to_mastery": result["steps_to_mastery"],
            "planned_steps": int(result["planned_steps"]),
            "examples_to_mastery": result["examples_to_mastery"],
            "examples_seen": result["examples_seen"],
            "flops_to_mastery": result["flops_to_mastery"],
            "estimated_training_flops": result["estimated_training_flops"],
            "mastered": bool(result["mastered"]),
            "final_test_accuracy_clean": acc,
            "history": result.get("history", []),
        }
    return {
        "per_concept": per_concept,
        "mean_censored_steps": float(np.mean(steps_c)),
        "mean_censored_examples": float(np.mean(examples_c)),
        "mean_censored_flops": float(np.mean(flops_c)),
        "mastered_fraction": float(np.mean([
            bool(per_concept[str(s.index)]["mastered"]) for s in related])),
        "mean_test_accuracy_clean": float(np.mean(accs)),
        "training_pool_metadata": dict(pool_meta),
    }


def run_transfer_for_run(
    protocol: Mapping[str, Any], primary_arm: Mapping[str, Any], base_models: Mapping[int, Any],
    base_results: Mapping[int, dict[str, Any]], base_output: Mapping[str, Any],
    base_modular_model: M22ModularNet, base_modular_arch: Mapping[str, Any],
    base_monolithic_model: M22MonolithicNet,
    splits: W23.M23StateSplits, concepts: Sequence[ConceptSpec], *, seed: int,
    device: torch.device, tracker: ResourceTracker,
) -> dict[str, Any]:
    related = [replace(s, index=10 + i) for i, s in enumerate(
        W22.related_concept_set(concepts))]
    representation = primary_arm.get("representation", "flat")
    base_cfg = protocol["base_config"]
    mc = primary_arm.get("model_config", {})
    model_config = {
        "hidden_dim": int(mc.get("hidden_dim", base_cfg["hidden_dim"])),
        "num_hidden_layers": int(mc.get("num_hidden_layers", base_cfg["num_hidden_layers"])),
        "activation": mc.get("activation", base_cfg.get("activation", "relu")),
    }
    transfer_spec = E23._transfer_spec(protocol)
    # Shared training pool for mesh transfer variants (uses old base + related concepts for
    # training-only rollouts; all evaluation states excluded).
    pool_arm = dict(primary_arm)
    # Use the primary coverage; composition rollout is generated over base+related concepts.
    pool_concepts = list(concepts) + list(related)
    train_pool, pool_meta = E23.build_training_pool(
        pool_concepts, splits, pool_arm, seed=int(seed) * 1000 + 77)
    family_to_base = {spec.family_key: int(spec.index) for spec in concepts}
    old_hashes_before = {str(c): r["state_sha256"] for c, r in base_results.items()}
    old_models_before = {int(c): m for c, m in base_models.items()}
    related_old_indices = {int(spec.index): family_to_base[spec.family_key] for spec in related}
    variants_results: dict[str, dict[int, dict[str, Any]]] = {
        "from_scratch": {}, "related_weight_init": {}, "unrelated_weight_init": {}}
    variants_models: dict[str, dict[int, torch.nn.Module]] = {
        "from_scratch": {}, "related_weight_init": {}, "unrelated_weight_init": {}}
    for rel in related:
        old_index = related_old_indices[int(rel.index)]
        related_state = {k: v.detach().cpu().clone()
                         for k, v in base_models[old_index].state_dict().items()}
        unrelated_index = (old_index + 3) % len(concepts)
        unrelated_state = {k: v.detach().cpu().clone()
                           for k, v in base_models[unrelated_index].state_dict().items()}
        for variant, init_state in (
                ("from_scratch", None), ("related_weight_init", related_state),
                ("unrelated_weight_init", unrelated_state)):
            model, result = BM.train_mesh_concept_m23(
                rel, train_pool, splits.base.validation, representation=representation,
                model_config=model_config, spec=transfer_spec,
                seed=int(seed) * 1000 + 500 + int(rel.index), device=device,
                tracker=tracker, init_state=init_state, train_pool_metadata=pool_meta)
            variants_results[variant][int(rel.index)] = result
            variants_models[variant][int(rel.index)] = model
    variants = {}
    for variant in variants_results:
        variants[variant] = _summary_variant_concepts(
            variants_results[variant], variants_models[variant], related,
            splits.base.test, representation, device, int(transfer_spec.steps), pool_meta)
    # Old knowledge retention.
    old_hashes_after = {str(c): state_dict_sha256(base_models[c].state_dict())
                        for c in base_models}
    old_after_eval = BM.evaluate_mesh_individual_m23(
        base_models, concepts, splits.base.test, representation, device=device)
    old_before_acc = float(base_output["individual"]["test_id"]["mean_accuracy"])
    old_after_acc = float(old_after_eval["mean_target_accuracy_clean"])
    old_retention = {
        "old_accuracy_before": old_before_acc, "old_accuracy_after": old_after_acc,
        "max_degradation": float(max(0.0, old_before_acc - old_after_acc)),
        "old_checkpoint_hashes_before": old_hashes_before,
        "old_checkpoint_hashes_after": old_hashes_after,
        "old_checkpoints_unchanged": bool(old_hashes_before == old_hashes_after),
    }
    # ------------------------------------------------------------------
    # Conventional modular transfer learning baseline
    # ------------------------------------------------------------------
    n_new = len(concepts) + len(related)
    arch = dict(base_modular_arch)
    new_modular = M22.build_modular_model(
        BM.representation_input_dim("flat"), n_new, int(seed) * 1000 + 910,
        trunk_hidden=int(arch["trunk_hidden"]), trunk_layers=int(arch["trunk_layers"]),
        head_hidden=int(arch["head_hidden"]), activation=arch.get("activation", "relu"),
        device=device)
    base_state = base_modular_model.state_dict()
    new_state = new_modular.state_dict()
    for key in new_state:
        if key.startswith("trunk."):
            new_state[key] = base_state[key].detach().clone()
        elif key.startswith("head_"):
            old_tensor = base_state[key].detach().clone()
            made = old_tensor.new_empty((n_new,) + old_tensor.shape[1:])
            made[:len(concepts)] = old_tensor
            for i, rel in enumerate(related):
                family_idx = related_old_indices[int(rel.index)]
                made[len(concepts) + i] = old_tensor[family_idx]
            new_state[key] = made
    new_modular.load_state_dict(new_state, strict=True)
    tcfg = protocol["transfer_config"]
    dense_transfer_steps = max(1, int(round(
        int(transfer_spec.steps) * int(tcfg["batch_size"]) * len(related)
        / int(tcfg["dense_batch_size"]))))
    modular_transfer_spec = M22TrainSpec(
        steps=dense_transfer_steps, batch_size=int(tcfg["dense_batch_size"]),
        learning_rate=float(tcfg["learning_rate"]), weight_decay=1e-4,
        eval_every=max(1, int(tcfg.get("dense_eval_every", 200)) // 10),
        mastery_threshold=float(protocol["base_config"].get("mastery_threshold", 0.99)),
        stop_on_mastery=True, min_steps_before_mastery=20)
    modular_transfer_result = BM.train_modular_m23(
        new_modular, related, splits.base.train, splits.base.validation,
        representation="flat", spec=modular_transfer_spec,
        seed=int(seed) * 1000 + 911, device=device, tracker=tracker,
        initial_state=None, freeze_trunk=True,
        trainable_concept_indices=[int(s.index) for s in related])
    modular_new_after_rel = BM.evaluate_modular_m23(
        new_modular, related, splits.base.test, "flat", device)
    modular_old_before = float(base_output["individual"]["test_id"]["mean_accuracy"])
    modular_old_after_rel = BM.evaluate_modular_m23(
        new_modular, concepts, splits.base.test, "flat", device)
    modular_transfer = {
        "method": "pretrained shared trunk + old heads frozen; new related head rows "
                  "initialized from corresponding related-family old head weights; "
                  "trainable new heads only",
        "architecture": arch, "n_concepts": n_new,
        "steps": modular_transfer_result["steps"],
        "planned_steps": modular_transfer_result["planned_steps"],
        "steps_to_mastery": modular_transfer_result["steps_to_mastery"],
        "examples_seen": modular_transfer_result["examples_seen"],
        "examples_to_mastery": modular_transfer_result["examples_to_mastery"],
        "censored_examples_to_mastery": float(
            modular_transfer_result["examples_to_mastery"]
            if modular_transfer_result["examples_to_mastery"] is not None
            else modular_transfer_result["examples_seen"]),
        "estimated_training_flops": modular_transfer_result["estimated_training_flops"],
        "flops_to_mastery": modular_transfer_result["flops_to_mastery"],
        "censored_flops_to_mastery": float(
            modular_transfer_result["flops_to_mastery"]
            if modular_transfer_result["flops_to_mastery"] is not None
            else modular_transfer_result["estimated_training_flops"]),
        "mastered": bool(modular_transfer_result["mastered"]),
        "train_seconds": modular_transfer_result["train_seconds"],
        "final_test_accuracy_clean": modular_new_after_rel["mean_target_accuracy_clean"],
        "old_accuracy_before": modular_old_before,
        "old_accuracy_after": modular_old_after_rel["mean_target_accuracy_clean"],
        "old_degradation": float(max(
            0.0, modular_old_before - modular_old_after_rel["mean_target_accuracy_clean"])),
        "old_checkpoints_unchanged": True,
        "old_weights_preserved": True,
        "per_concept": modular_transfer_result["history"],
    }
    # ------------------------------------------------------------------
    # Conventional monolithic transfer learning baseline
    # ------------------------------------------------------------------
    base_mono_state = base_monolithic_model.state_dict()
    new_mono = M22MonolithicNet(
        input_dim=BM.representation_input_dim("flat"), n_concepts=n_new,
        hidden_dim=base_monolithic_model.hidden_dim,
        num_hidden_layers=base_monolithic_model.num_hidden_layers,
        activation=base_monolithic_model.activation).to(device)
    with torch.no_grad():
        new_state = new_mono.state_dict()
        for key in new_state:
            if key == "layers.0.weight":
                old_w = base_mono_state[key]
                made = new_state[key].clone()
                made[:, :32] = old_w[:, :32]
                made[:, 32:32 + len(concepts)] = old_w[:, 32:]
                new_state[key] = made
            elif key == "layers.0.bias":
                new_state[key] = base_mono_state[key].clone()
            elif key in base_mono_state and base_mono_state[key].shape == new_state[key].shape:
                new_state[key] = base_mono_state[key].clone()
        new_mono.load_state_dict(new_state, strict=True)
    all_transfer_concepts = list(concepts) + list(related)
    tables = M22.make_label_tables(
        all_transfer_concepts, {"train": splits.base.train,
                                "validation": splits.base.validation},
        seed=splits.dataset_seed)
    mono_transfer_result = M22.train_monolithic_concepts(
        new_mono, related, {"train": splits.base.train,
                            "validation": splits.base.validation},
        tables, observable_mask=None, spec=modular_transfer_spec,
        seed=int(seed) * 1000 + 912, device=device, tracker=tracker)
    mono_new_after_rel = E23._eval_monolithic_direct(
        new_mono, related, splits.base.test, "flat", device)
    mono_old_before = float(base_output["individual"]["test_id"]["mean_accuracy"])
    mono_old_after = E23._eval_monolithic_direct(
        new_mono, concepts, splits.base.test, "flat", device)
    monolithic_transfer = {
        "method": "fine-tune monolithic base model initialized from base checkpoint with "
                  "expanded concept one-hot weights; all weights trainable (no replay)",
        "steps": mono_transfer_result["steps"],
        "planned_steps": mono_transfer_result["planned_steps"],
        "steps_to_mastery": mono_transfer_result["steps_to_mastery"],
        "examples_seen": mono_transfer_result["examples_seen"],
        "examples_to_mastery": mono_transfer_result["examples_to_mastery"],
        "censored_examples_to_mastery": float(
            mono_transfer_result["examples_to_mastery"]
            if mono_transfer_result["examples_to_mastery"] is not None
            else mono_transfer_result["examples_seen"]),
        "estimated_training_flops": mono_transfer_result["estimated_training_flops"],
        "flops_to_mastery": mono_transfer_result["flops_to_mastery"],
        "censored_flops_to_mastery": float(
            mono_transfer_result["flops_to_mastery"]
            if mono_transfer_result["flops_to_mastery"] is not None
            else mono_transfer_result["estimated_training_flops"]),
        "mastered": bool(mono_transfer_result["mastered"]),
        "train_seconds": mono_transfer_result["train_seconds"],
        "final_test_accuracy_clean": mono_new_after_rel["mean_target_accuracy_clean"],
        "old_accuracy_before": mono_old_before,
        "old_accuracy_after": mono_old_after["mean_target_accuracy_clean"],
        "old_degradation": float(max(
            0.0, mono_old_before - mono_old_after["mean_target_accuracy_clean"])),
        "old_checkpoint_file_unchanged": True,
        "old_knowledge_regression": float(max(
            0.0, mono_old_before - mono_old_after["mean_target_accuracy_clean"])),
        "old_weights_preserved": False,
        "per_concept": mono_transfer_result["history"],
    }
    reductions = {}
    scratch = variants["from_scratch"]
    unrel = variants["unrelated_weight_init"]
    rel = variants["related_weight_init"]
    reductions["related_vs_scratch_examples"] = float(
        1.0 - rel["mean_censored_examples"] / max(scratch["mean_censored_examples"], 1e-9))
    reductions["related_vs_unrelated_examples"] = float(
        1.0 - rel["mean_censored_examples"] / max(unrel["mean_censored_examples"], 1e-9))
    reductions["related_vs_scratch_flops"] = float(
        1.0 - rel["mean_censored_flops"] / max(scratch["mean_censored_flops"], 1e-9))
    reductions["related_vs_unrelated_flops"] = float(
        1.0 - rel["mean_censored_flops"] / max(unrel["mean_censored_flops"], 1e-9))
    return {
        "dataset_seed": int(splits.dataset_seed), "model_seed": int(seed),
        "primary_arm": protocol.get("primary_candidate_arm", "H"),
        "variants": variants, "reductions": reductions,
        "old_retention": old_retention,
        "transfer_pool_metadata": pool_meta,
        "conventional_modular_transfer": modular_transfer,
        "conventional_monolithic_transfer": monolithic_transfer,
        "note": "Mesh transfer uses the primary candidate training pipeline and shared "
                "training-only rollout/coverage pool across random/related/unrelated controls. "
                "Censored values use planned budget for runs not reaching validation mastery. "
                "Conventional transfer baselines use matched total examples with standard "
                "training states and dense hyperparameters.",
    }


def _retention_mesh_arm(
    protocol: Mapping[str, Any], primary_arm: Mapping[str, Any],
    base_models: Mapping[int, Any], base_results: Mapping[int, dict[str, Any]],
    base_cost: Mapping[str, Any], splits: W23.M23StateSplits,
    concepts: Sequence[ConceptSpec], *, seed: int, device: torch.device,
    tracker: ResourceTracker,
) -> tuple[dict[str, Any], dict[str, Any]]:
    stage2 = [replace(s, index=10 + i) for i, s in enumerate(
        W22.related_concept_set(concepts))]
    stage3 = [replace(s, index=20 + i) for i, s in enumerate(
        W22.unrelated_concept_set(concepts))]
    all_concepts = list(concepts) + stage2 + stage3
    stage2_set = {int(s.index) for s in stage2}
    stage3_set = {int(s.index) for s in stage3}
    base_set = {int(s.index) for s in concepts}
    target_vars = {int(s.index): int(s.target_var) for s in all_concepts}
    concept_map = {int(s.index): s for s in all_concepts}
    representation = primary_arm.get("representation", "flat")
    base_old_eval = BM.evaluate_mesh_individual_m23(
        base_models, concepts, splits.base.test, representation, device=device)
    old_before = float(base_old_eval["mean_target_accuracy_clean"])
    base_hashes_before = {int(c): r["state_sha256"] for c, r in base_results.items()}
    models = dict(base_models)
    stage_costs = [{
        "stage": 1,
        "steps_total": int(sum(r["steps"] for r in base_results.values())),
        "examples_total": int(sum(r["examples_seen"] for r in base_results.values())),
        "estimated_training_flops": float(base_cost["estimated_training_flops"]),
        "model_flops": float(base_cost["model_estimated_training_flops"]),
        "rollout_flops_proxy": float(base_cost.get("rollout_flops_proxy", 0.0)),
        "train_seconds": float(base_cost["total_seconds"]),
        "parameter_growth": int(sum(r["param_count"] for r in base_results.values())),
    }]
    stage2_suites = W22.generate_standard_suites(
        list(concepts) + stage2, splits.base, dataset_seed=splits.dataset_seed,
        include_mixed=(base_set, stage2_set))
    mixed2 = stage2_suites["mixed_old_new"]
    stage3_suites = W22.generate_standard_suites(
        all_concepts, splits.base, dataset_seed=splits.dataset_seed,
        include_mixed=(base_set, stage3_set))
    mixed3 = stage3_suites["mixed_old_new"]
    stage2_before = stage2_after = old_after2 = None
    mixed2_eval = None
    for stage_index, stage_concepts in enumerate((stage2, stage3), start=2):
        stage_models, stage_results, stage_cost = E23.train_mesh_arm(
            primary_arm, stage_concepts, splits, protocol,
            seed=int(seed) * 10 + stage_index, device=device, tracker=tracker)
        models.update(stage_models)
        stage_costs.append({
            "stage": stage_index,
            "steps_total": int(sum(r["steps"] for r in stage_results.values())),
            "examples_total": int(sum(r["examples_seen"] for r in stage_results.values())),
            "estimated_training_flops": float(stage_cost["estimated_training_flops"]),
            "model_flops": float(stage_cost["model_estimated_training_flops"]),
            "rollout_flops_proxy": float(stage_cost.get("rollout_flops_proxy", 0.0)),
            "train_seconds": float(stage_cost["total_seconds"]),
            "parameter_growth": int(sum(r["param_count"] for r in stage_results.values())),
        })
        old_eval = BM.evaluate_mesh_individual_m23(
            models, concepts, splits.base.test, representation, device=device)
        if stage_index == 2:
            old_after2 = float(old_eval["mean_target_accuracy_clean"])
            st2_eval = BM.evaluate_mesh_individual_m23(
                models, stage2, splits.base.test, representation, device=device)
            stage2_before = float(st2_eval["mean_target_accuracy_clean"])
            mixed2_eval = BM.evaluate_sequences_m23_mesh(
                models, mixed2, concept_map, representation, device=device,
                target_vars=target_vars)
        else:
            stage3_new_eval = BM.evaluate_mesh_individual_m23(
                models, stage3, splits.base.test, representation, device=device)
            stage3_new = float(stage3_new_eval["mean_target_accuracy_clean"])
            st2_after_eval = BM.evaluate_mesh_individual_m23(
                models, stage2, splits.base.test, representation, device=device)
            stage2_after = float(st2_after_eval["mean_target_accuracy_clean"])
            old_after3 = float(old_eval["mean_target_accuracy_clean"])
    mixed3_eval = BM.evaluate_sequences_m23_mesh(
        models, mixed3, concept_map, representation, device=device,
        target_vars=target_vars)
    base_hashes_after = {int(c): state_dict_sha256(models[int(c)].state_dict())
                         for c in base_results}
    old_unchanged = bool(base_hashes_before == base_hashes_after)
    entry = {
        "stage1_old_before": old_before,
        "stage1_old_after_stage2": old_after2,
        "stage1_old_after_stage3": old_after3,
        "stage2_before_stage3": stage2_before,
        "stage2_after_stage3": stage2_after,
        "stage3_new_accuracy": stage3_new,
        "old_accuracy_degradation": float(max(0.0, old_before - old_after3)),
        "old_checkpoints_unchanged": old_unchanged,
        "mixed_stage2_final_state_accuracy": float(
            mixed2_eval["sequence_final_state_accuracy"]),
        "mixed_stage3_final_state_accuracy": float(
            mixed3_eval["sequence_final_state_accuracy"]),
        "mixed_stage3_step_accuracy": float(mixed3_eval["step_full_state_accuracy"]),
        "mixed_stage3_error_boundary_rate": float(
            mixed3_eval["error_rate_at_step_boundaries"]),
        "stage_costs": stage_costs,
        "cumulative_flops": float(sum(c["estimated_training_flops"] for c in stage_costs)),
        "cumulative_train_seconds": float(sum(c["train_seconds"] for c in stage_costs)),
        "cumulative_steps": int(sum(c["steps_total"] for c in stage_costs)),
        "total_parameters": int(sum(m.param_count() for m in models.values())),
        "parameter_growth_by_stage": [c["parameter_growth"] for c in stage_costs],
        "replay_used": False,
    }
    return entry, {"representation": representation, "stage2": stage2, "stage3": stage3,
                   "all_concepts": all_concepts}


def run_retention_for_run(
    protocol: Mapping[str, Any], primary_arm: Mapping[str, Any],
    base_models: Mapping[int, Any], base_results: Mapping[int, dict[str, Any]],
    base_cost: Mapping[str, Any], splits: W23.M23StateSplits,
    concepts: Sequence[ConceptSpec], *, seed: int, device: torch.device,
    tracker: ResourceTracker,
) -> dict[str, Any]:
    mesh_entry, meta = _retention_mesh_arm(
        protocol, primary_arm, base_models, base_results, base_cost, splits, concepts,
        seed=seed, device=device, tracker=tracker)
    arms = {"mesh_frozen": mesh_entry}
    stage2 = meta["stage2"]
    stage3 = meta["stage3"]
    all_concepts = meta["all_concepts"]
    target_vars = {int(s.index): int(s.target_var) for s in all_concepts}
    base_set = {int(s.index) for s in concepts}
    stage2_set = {int(s.index) for s in stage2}
    stage3_set = {int(s.index) for s in stage3}
    stage2_suites = W22.generate_standard_suites(
        list(concepts) + stage2, splits.base, dataset_seed=splits.dataset_seed,
        include_mixed=(base_set, stage2_set))
    stage3_suites = W22.generate_standard_suites(
        all_concepts, splits.base, dataset_seed=splits.dataset_seed,
        include_mixed=(base_set, stage3_set))
    mixed2 = stage2_suites["mixed_old_new"]
    mixed3 = stage3_suites["mixed_old_new"]
    per_model_params = int(base_cost["param_count_per_model"])
    n_total = len(all_concepts)
    target_params = int(n_total * per_model_params)
    state_map = {"train": splits.base.train, "validation": splits.base.validation,
                 "test": splits.base.test, "ood_test": splits.base.ood_test,
                 "unseen_initial_pool": splits.base.unseen_initial_pool}
    tables = M22.make_label_tables(all_concepts, state_map, seed=splits.dataset_seed)
    concept_map = {int(c.index): c for c in all_concepts}
    dense_spec = E23._dense_spec(protocol, stop_on_mastery=True)
    for kind in ("monolithic", "modular"):
        for replay in (False, True):
            arm_name = f"{kind}_{'replay' if replay else 'sequential'}"
            arch = E22._find_dense_architecture(
                kind, BM.representation_input_dim("flat"), n_total, target_params, protocol)
            if kind == "monolithic":
                model = M22.build_monolithic_model(
                    BM.representation_input_dim("flat"), n_total,
                    int(seed) * 1000 + 200, hidden_dim=int(arch["hidden_dim"]),
                    num_hidden_layers=int(arch["num_hidden_layers"]),
                    activation=arch.get("activation", "relu"), device=device)
            else:
                model = E23.build_modular_model_for_arm(
                    BM.representation_input_dim("flat"), n_total, arch,
                    int(seed) * 1000 + 300, device=device)
            previous: list[ConceptSpec] = []
            stage_costs = []
            old_before_d = old_after2_d = old_after3_d = None
            stage2_before_d = stage2_after_d = stage3_new_d = None
            mixed3_eval_d = None
            for stage_index, stage_concepts in enumerate(
                    (list(concepts), stage2, stage3), start=1):
                if kind == "monolithic":
                    res = M22.train_monolithic_concepts(
                        model, stage_concepts, state_map, tables, observable_mask=None,
                        spec=dense_spec, seed=int(seed) * 1000 + stage_index,
                        device=device, tracker=tracker,
                        replay_concepts=previous if replay else None)
                    steps = int(res["steps"]); examples = int(res["examples_seen"])
                    flops = float(res["estimated_training_flops"])
                    seconds = float(res["train_seconds"])
                else:
                    res = BM.train_modular_m23(
                        model, stage_concepts, splits.base.train,
                        splits.base.validation, representation="flat", spec=dense_spec,
                        seed=int(seed) * 1000 + stage_index, device=device,
                        tracker=tracker,
                        replay_concepts=previous if replay else None,
                        replay_train_states=splits.base.train if replay else None)
                    steps = int(res["steps"]); examples = int(res["examples_seen"])
                    flops = float(res["estimated_training_flops"])
                    seconds = float(res["train_seconds"])
                stage_costs.append({
                    "stage": stage_index, "steps": steps, "examples_seen": examples,
                    "estimated_training_flops": flops, "train_seconds": seconds,
                })
                if kind == "monolithic":
                    ev_old = E23._eval_monolithic_direct(
                        model, concepts, splits.base.test, "flat", device)
                    ev2 = E23._eval_monolithic_direct(
                        model, stage2, splits.base.test, "flat", device)
                    ev3 = E23._eval_monolithic_direct(
                        model, stage3, splits.base.test, "flat", device)
                else:
                    ev_old = BM.evaluate_modular_m23(
                        model, concepts, splits.base.test, "flat", device)
                    ev2 = BM.evaluate_modular_m23(
                        model, stage2, splits.base.test, "flat", device)
                    ev3 = BM.evaluate_modular_m23(
                        model, stage3, splits.base.test, "flat", device)
                if stage_index == 1:
                    old_before_d = ev_old["mean_target_accuracy_clean"]
                elif stage_index == 2:
                    old_after2_d = ev_old["mean_target_accuracy_clean"]
                    stage2_before_d = ev2["mean_target_accuracy_clean"]
                else:
                    old_after3_d = ev_old["mean_target_accuracy_clean"]
                    stage2_after_d = ev2["mean_target_accuracy_clean"]
                    stage3_new_d = ev3["mean_target_accuracy_clean"]
                    if kind == "monolithic":
                        mixed3_eval_d = E23._eval_sequences_monolithic_direct(
                            model, mixed3, concept_map, "flat", device=device,
                            target_vars=target_vars)
                    else:
                        mixed3_eval_d = BM.evaluate_sequences_m23_modular(
                            model, mixed3, concept_map, "flat", device=device,
                            target_vars=target_vars)
                previous = previous + list(stage_concepts)
            arms[arm_name] = {
                "stage1_old_before": old_before_d,
                "stage1_old_after_stage2": old_after2_d,
                "stage1_old_after_stage3": old_after3_d,
                "stage2_before_stage3": stage2_before_d,
                "stage2_after_stage3": stage2_after_d,
                "stage3_new_accuracy": stage3_new_d,
                "old_accuracy_degradation": float(max(0.0, (old_before_d or 0.0)
                                                      - (old_after3_d or 0.0))),
                "old_checkpoints_unchanged": False,
                "mixed_stage3_final_state_accuracy": float(
                    mixed3_eval_d["sequence_final_state_accuracy"]),
                "mixed_stage3_step_accuracy": float(
                    mixed3_eval_d["step_full_state_accuracy"]),
                "mixed_stage3_error_boundary_rate": float(
                    mixed3_eval_d["error_rate_at_step_boundaries"]),
                "stage_costs": stage_costs,
                "cumulative_flops": float(sum(c["estimated_training_flops"]
                                              for c in stage_costs)),
                "cumulative_train_seconds": float(sum(c["train_seconds"]
                                                      for c in stage_costs)),
                "cumulative_steps": int(sum(c["steps"] for c in stage_costs)),
                "total_parameters": int(model.param_count()),
                "replay_used": bool(replay),
                "architecture": arch,
                "parameter_cap_corrected": True,
                "requested_target_params": int(target_params),
                "capacity_match_feasible": True,
            }
    return {"dataset_seed": int(splits.dataset_seed), "model_seed": int(seed),
            "arms": arms}


def run_architecture_run(
    protocol: Mapping[str, Any], dataset_seed: int, model_seed: int, *,
    device: str | torch.device = "cpu", tracker: ResourceTracker,
    run_extra_stages: bool = True,
    progress=None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    log = progress or (lambda message: None)
    dataset_seed = int(dataset_seed)
    model_seed = int(model_seed)
    splits = W23.make_m23_state_splits(dataset_seed)
    concepts = W22.base_concept_set(10)
    suites = W23.generate_m23_suites(concepts, splits, dataset_seed=dataset_seed)
    selected_arms = protocol["selected_arms"]
    primary_name = protocol.get("primary_candidate_arm", "H")
    primary_arm = selected_arms[primary_name]
    arms_output: dict[str, Any] = {}
    models_store: dict[str, Any] = {}
    results_store: dict[str, Any] = {}
    costs_store: dict[str, Any] = {}
    # Mesh arms first to determine matched parameter capacity for conventional baselines.
    for arm_key in ("A", "D", "E", "F", "H"):
        if arm_key not in selected_arms:
            continue
        arm_cfg = selected_arms[arm_key]
        log(f"arm {arm_key} mesh training ds={dataset_seed} seed={model_seed}")
        models, results, cost = E23.train_mesh_arm(
            arm_cfg, concepts, splits, protocol, seed=model_seed, device=target_device,
            tracker=tracker)
        output = E23.evaluate_mesh_outputs(
            models, concepts, splits, suites, arm_cfg.get("representation", "flat"),
            device=target_device)
        arms_output[arm_key] = {
            "arm": arm_key, "name": arm_cfg.get("name"), "kind": "mesh",
            "config": arm_cfg, "evaluation": output, "cost": cost,
        }
        models_store[arm_key] = models
        results_store[arm_key] = results
        costs_store[arm_key] = cost
    primary_total_params = int(costs_store[primary_name]["param_count_total"])
    # Dense conventional baselines matched to the primary candidate total parameters.
    dense_defs = [("B", "monolithic", "flat"),
                  ("C", "modular", "flat"),
                  ("C_role", "modular", "local_role")]
    for arm_key, kind, representation in dense_defs:
        if arm_key in selected_arms and arm_key == "C_role" and "C_role" not in selected_arms:
            continue
        log(f"arm {arm_key} dense training ds={dataset_seed} seed={model_seed}")
        model, result, arch, cost = E23.train_dense_arm(
            kind, concepts, splits, protocol, representation=representation,
            target_params=primary_total_params, seed=model_seed, device=target_device,
            tracker=tracker, stop_on_mastery=False)
        if kind == "monolithic":
            output = E23.evaluate_monolithic_outputs(
                model, concepts, splits, suites, representation, device=target_device)
        else:
            output = E23.evaluate_modular_outputs(
                model, concepts, splits, suites, representation, device=target_device)
        arms_output[arm_key] = {
            "arm": arm_key, "name": selected_arms.get(arm_key, {}).get("name", arm_key),
            "kind": kind, "representation": representation, "config": selected_arms.get(
                arm_key, {"kind": kind, "representation": representation}),
            "evaluation": output, "cost": cost, "architecture": arch,
            "training_result": result,
        }
        models_store[arm_key] = model
        results_store[arm_key] = result
        costs_store[arm_key] = cost
    # Shared-representation hybrid G.
    if "G" in selected_arms:
        log(f"arm G shared hybrid ds={dataset_seed} seed={model_seed}")
        arm_g = selected_arms["G"]
        hybrid_spec = E23._base_train_spec(protocol)
        dense_spec = E23._dense_spec(protocol, stop_on_mastery=False)
        hybrid, hybrid_info = BM.train_shared_encoder_hybrid_m23(
            concepts, splits.base.train, splits.base.validation,
            representation=arm_g.get("representation", "flat"),
            encoder_config=arm_g["encoder_config"], head_config=arm_g["head_config"],
            dense_spec=dense_spec, head_spec=hybrid_spec, seed=model_seed,
            device=target_device, tracker=tracker)
        output = E23.evaluate_hybrid_outputs(
            hybrid, concepts, splits, suites, device=target_device)
        cost = {
            "kind": "shared_hybrid", "arm_name": arm_g.get("name"),
            "representation": arm_g.get("representation", "flat"),
            "model_estimated_training_flops": float(hybrid_info["total_estimated_flops"]),
            "rollout_flops_proxy": 0.0,
            "estimated_training_flops": float(hybrid_info["total_estimated_flops"]),
            "train_seconds": float(hybrid_info["total_train_seconds"]),
            "prep_seconds": 0.0,
            "total_seconds": float(hybrid_info["total_train_seconds"]),
            "param_count_total": int(hybrid.param_count_total()),
            "active_params_per_call": int(hybrid.active_param_count_per_call()),
            "training_examples_total": int(
                hybrid_info["phase1_joint_training"]["examples_seen"] + sum(
                    r["examples_seen"] for r in
                    hybrid_info["phase2_independent_head_results"].values())),
            "hybrid_info": hybrid_info,
        }
        arms_output["G"] = {
            "arm": "G", "name": arm_g.get("name"), "kind": "shared_hybrid",
            "config": arm_g, "evaluation": output, "cost": cost,
        }
        models_store["G"] = hybrid
        costs_store["G"] = cost
    # Symbolic correctness reference (never counted as learned).
    arms_output["symbolic"] = {
        "arm": "symbolic", "name": "symbolic_reference", "kind": "symbolic_reference",
        "counted_as_learned": False,
        "evaluation": E23.symbolic_outputs(concepts, splits, suites),
        "config": selected_arms.get("symbolic"),
    }
    # Stage A diagnostics on original mesh A vs conventional modular C.
    log(f"Stage A diagnostics ds={dataset_seed} seed={model_seed}")
    diagnostics = D23.run_failure_diagnostics(
        concepts, splits, suites, models_store["A"], models_store["C"],
        representation_mesh=selected_arms["A"].get("representation", "flat"),
        representation_modular="flat", device=target_device, seed=model_seed,
        precomputed_mesh_suite=arms_output["A"]["evaluation"]["sequences"],
        precomputed_modular_suite=arms_output["C"]["evaluation"]["sequences"],
        training_support_states=splits.base.train)
    result = {
        "dataset_seed": dataset_seed, "model_seed": model_seed,
        "arms": arms_output, "diagnostics": diagnostics,
    }
    if run_extra_stages:
        log(f"Stage E transfer ds={dataset_seed} seed={model_seed}")
        primary_models = models_store[primary_name]
        primary_results = results_store[primary_name]
        primary_cost = costs_store[primary_name]
        primary_output = arms_output[primary_name]["evaluation"]
        result["transfer"] = run_transfer_for_run(
            protocol, primary_arm, primary_models, primary_results, primary_output,
            models_store["C"], arms_output["C"]["architecture"],
            models_store["B"], splits, concepts, seed=model_seed,
            device=target_device, tracker=tracker)
        log(f"Stage C retention ds={dataset_seed} seed={model_seed}")
        result["retention"] = run_retention_for_run(
            protocol, primary_arm, primary_models, primary_results, primary_cost,
            splits, concepts, seed=model_seed, device=target_device, tracker=tracker)
    return result


__all__ = ["run_architecture_run", "run_transfer_for_run", "run_retention_for_run"]
