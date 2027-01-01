"""Stage A root-cause diagnostics and oracle controls for M2.3.

Oracle controls are diagnostic only and are never counted as learned capabilities.
"""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22.world import (
    ConceptSequenceSuite, ConceptSpec, N_VARIABLES, apply_concept, encode_states,
)


def _predict_mesh_concept(models: Mapping[int, torch.nn.Module], concept: ConceptSpec,
                          states: np.ndarray, representation: str,
                          device: torch.device) -> np.ndarray:
    model = models[int(concept.index)]
    model.eval()
    x = BM.encode_for_concept(states, concept, representation, device)
    with torch.inference_mode():
        return torch.argmax(model(x), dim=1).cpu().numpy()


def _predict_modular_concept(model, concept: ConceptSpec, states: np.ndarray,
                             representation: str, device: torch.device) -> np.ndarray:
    model.eval()
    x = BM.encode_for_concept(states, concept, representation, device)
    with torch.inference_mode():
        hidden = model.trunk(x)
        logits = model.forward_concept_logits(hidden, int(concept.index))
    return torch.argmax(logits, dim=1).cpu().numpy()


def _concept_accuracy_by_boundary_count(
    concepts: Sequence[ConceptSpec], states: np.ndarray,
    predictor_mesh, predictor_modular,
) -> dict[str, Any]:
    k = (np.asarray(states) == 3).sum(axis=1)
    result: dict[str, Any] = {}
    for level in range(N_VARIABLES + 1):
        rows = states[k == level]
        if len(rows) == 0:
            continue
        mesh_correct = 0
        mod_correct = 0
        total = 0
        for spec in concepts:
            labels = apply_concept(spec, rows)
            p_mesh = predictor_mesh(spec, rows)
            p_mod = predictor_modular(spec, rows)
            mesh_correct += int(np.sum(p_mesh == labels))
            mod_correct += int(np.sum(p_mod == labels))
            total += len(labels)
        result[str(level)] = {
            "count": int(len(rows) * len(concepts)),
            "mesh_accuracy": mesh_correct / max(total, 1),
            "modular_accuracy": mod_correct / max(total, 1),
            "states": int(len(rows)),
        }
    return result


def learned_rollout_trajectory(
    models: Mapping[int, torch.nn.Module], suite: ConceptSequenceSuite,
    concept_map: Mapping[int, ConceptSpec], representation: str,
    device: torch.device,
) -> np.ndarray:
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        concept_step = suite.concepts[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            labels = _predict_mesh_concept(models, spec, states[rows], representation, device)
            states[rows, int(spec.target_var)] = labels
        trajectory[:, step + 1] = states
    return trajectory


def _step_target_accuracy(
    suites: ConceptSequenceSuite, concept_map: Mapping[int, ConceptSpec],
    states_trajectory: np.ndarray, mesh_models, representation_mesh: str,
    modular_model, representation_modular: str, device: torch.device,
) -> dict[str, Any]:
    per_step_mesh = []
    per_step_mod = []
    for step in range(suites.length):
        concept_step = suites.concepts[:, step]
        states_step = states_trajectory[:, step]
        mesh_hits = 0
        mod_hits = 0
        total = 0
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            labels = apply_concept(spec, states_step[rows])
            p_mesh = _predict_mesh_concept(mesh_models, spec, states_step[rows],
                                           representation_mesh, device)
            p_mod = _predict_modular_concept(modular_model, spec, states_step[rows],
                                             representation_modular, device)
            mesh_hits += int(np.sum(p_mesh == labels))
            mod_hits += int(np.sum(p_mod == labels))
            total += len(labels)
        per_step_mesh.append(mesh_hits / max(total, 1))
        per_step_mod.append(mod_hits / max(total, 1))
    return {
        "mesh_per_step_target_accuracy": per_step_mesh,
        "modular_per_step_target_accuracy": per_step_mod,
        "mesh_mean_step_target_accuracy": float(np.mean(per_step_mesh)),
        "modular_mean_step_target_accuracy": float(np.mean(per_step_mod)),
    }


def _oracle_replacement_rollout(
    mesh_models, suites: ConceptSequenceSuite, concept_map, representation: str,
    device: torch.device,
) -> dict[str, Any]:
    """For each step position, replace that one transition with oracle next state and run
    learned transitions for all other positions. This is a diagnostic control only."""
    full_traj = learned_rollout_trajectory(mesh_models, suites, concept_map, representation,
                                           device)
    full_acc = float(np.all(full_traj[:, -1] == suites.trajectory[:, -1], axis=1).mean())
    per_position = {}
    for target_step in range(suites.length):
        states = np.asarray(suites.initial_states, dtype=np.int64).copy()
        traj = np.zeros_like(full_traj)
        traj[:, 0] = states
        for step in range(suites.length):
            if step == target_step:
                states = suites.trajectory[:, step + 1].copy()
            else:
                concept_step = suites.concepts[:, step]
                for concept_index in np.unique(concept_step):
                    rows = np.where(concept_step == int(concept_index))[0]
                    spec = concept_map[int(concept_index)]
                    pred = _predict_mesh_concept(mesh_models, spec, states[rows],
                                                 representation, device)
                    states[rows, int(spec.target_var)] = pred
            traj[:, step + 1] = states
        per_position[str(target_step)] = float(np.all(
            traj[:, -1] == suites.trajectory[:, -1], axis=1).mean())
    return {
        "fully_learned_final_state_accuracy": full_acc,
        "one_oracle_transition_final_state_accuracy_by_position": per_position,
        "mean_one_oracle_transition_final_state_accuracy": float(np.mean(
            list(per_position.values()))) if per_position else None,
        "best_one_oracle_position_gain": (max(per_position.values()) - full_acc
                                          if per_position else None),
        "note": "Oracle transition replacement is diagnostic only; no oracle capability is "
                "counted as learned.",
    }


def _controlled_perturbations(
    concepts: Sequence[ConceptSpec], base_states: np.ndarray, mesh_predictor,
    modular_predictor, *, seed: int, sample_count: int = 180,
) -> dict[str, Any]:
    rng = np.random.default_rng([int(seed), 2350])
    states = np.asarray(base_states)[:sample_count]
    result = {}
    for k in range(0, 9):
        perturbed = states.copy()
        if k > 0:
            for row in range(len(perturbed)):
                positions = rng.choice(N_VARIABLES, size=min(k, N_VARIABLES), replace=False)
                perturbed[row, positions] = 3
        mesh_hits = 0
        mod_hits = 0
        total = 0
        for spec in concepts:
            labels = apply_concept(spec, perturbed)
            mesh_hits += int(np.sum(mesh_predictor(spec, perturbed) == labels))
            mod_hits += int(np.sum(modular_predictor(spec, perturbed) == labels))
            total += len(labels)
        result[str(k)] = {"mesh_accuracy": mesh_hits / max(total, 1),
                          "modular_accuracy": mod_hits / max(total, 1),
                          "count": total}
    return result


def _mesh_confidence_on_states(models, concepts, states, representation, device):
    confs, ents, corrects = [], [], []
    for spec in concepts:
        model = models[int(spec.index)]
        model.eval()
        x = BM.encode_for_concept(states, spec, representation, device)
        with torch.inference_mode():
            logits = model(x)
            probs = F.softmax(logits, dim=1)
        confs.append(probs.max(dim=1).values.cpu().numpy())
        ents.append((-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=1)).cpu().numpy())
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        corrects.append((pred == apply_concept(spec, states)).astype(np.float64))
    return (np.concatenate(confs), np.concatenate(ents), np.concatenate(corrects))


def _modular_confidence_on_states(model, concepts, states, representation, device):
    confs, ents, corrects = [], [], []
    model.eval()
    for spec in concepts:
        x = BM.encode_for_concept(states, spec, representation, device)
        with torch.inference_mode():
            hidden = model.trunk(x)
            logits = model.forward_concept_logits(hidden, int(spec.index))
            probs = F.softmax(logits, dim=1)
        confs.append(probs.max(dim=1).values.cpu().numpy())
        ents.append((-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=1)).cpu().numpy())
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        corrects.append((pred == apply_concept(spec, states)).astype(np.float64))
    return (np.concatenate(confs), np.concatenate(ents), np.concatenate(corrects))


def run_failure_diagnostics(
    concepts: Sequence[ConceptSpec], splits: W23.M23StateSplits,
    suites: Mapping[str, ConceptSequenceSuite], mesh_models,
    modular_model, *, representation_mesh: str, representation_modular: str,
    device: str | torch.device = "cpu", seed: int = 0,
    precomputed_mesh_suite: Mapping[str, Any] | None = None,
    precomputed_modular_suite: Mapping[str, Any] | None = None,
    training_support_states: np.ndarray | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    concept_map = {int(c.index): c for c in concepts}
    train_states = (splits.base.train if training_support_states is None
                    else np.asarray(training_support_states, dtype=np.int64))

    def mesh_pred(spec, states):
        return _predict_mesh_concept(mesh_models, spec, states, representation_mesh,
                                     target_device)

    def mod_pred(spec, states):
        return _predict_modular_concept(modular_model, spec, states, representation_modular,
                                        target_device)

    pools = splits.evaluation_states()
    pool_errors = {}
    support = {}
    for pool_name in ("test_id", "ood_test", "boundary", "structural", "extrapolation"):
        states = pools[pool_name]
        mesh_hits = 0
        mod_hits = 0
        total = 0
        per_concept = {}
        for spec in concepts:
            labels = apply_concept(spec, states)
            pm = mesh_pred(spec, states)
            pmo = mod_pred(spec, states)
            mesh_acc = float(np.mean(pm == labels))
            mod_acc = float(np.mean(pmo == labels))
            per_concept[spec.name] = {"mesh_error_rate": float(1.0 - mesh_acc),
                                      "modular_error_rate": float(1.0 - mod_acc)}
            mesh_hits += int(np.sum(pm == labels))
            mod_hits += int(np.sum(pmo == labels))
            total += len(labels)
        pool_errors[pool_name] = {
            "mesh_accuracy": mesh_hits / max(total, 1),
            "mesh_error_rate": 1.0 - mesh_hits / max(total, 1),
            "modular_accuracy": mod_hits / max(total, 1),
            "modular_error_rate": 1.0 - mod_hits / max(total, 1),
            "per_concept": per_concept,
        }
        support[pool_name] = W23.state_support_summary(
            train_states, states, seed=seed)
    # Role-substitution individual evaluation for mesh and modular.
    role_mesh_hits = role_mod_hits = role_total = 0
    for spec in concepts:
        swapped = BM.role_substituted_states_orders(spec, pools["test_id"])
        labels = apply_concept(spec, swapped)
        role_mesh_hits += int(np.sum(mesh_pred(spec, swapped) == labels))
        role_mod_hits += int(np.sum(mod_pred(spec, swapped) == labels))
        role_total += len(labels)
    role_substitution = {
        "mesh_accuracy": role_mesh_hits / max(role_total, 1),
        "modular_accuracy": role_mod_hits / max(role_total, 1),
        "note": "Target and source variable values are swapped in evaluation states; labels "
                "are recomputed with the original concept rule.",
    }
    # Boundary-count accuracy profile across pooled evaluation states.
    all_states = np.concatenate([
        pools["test_id"][:400], pools["boundary"][:250], pools["ood_test"][:250],
        pools["structural"][:250]])
    by_boundary_count = _concept_accuracy_by_boundary_count(
        concepts, all_states, mesh_pred, mod_pred)
    # Sequence diagnostics on seq10 (or longest available standard suite).
    seq_name = "seq10_heldout" if "seq10_heldout" in suites else next(iter(suites))
    seq = suites[seq_name]
    learned_traj = learned_rollout_trajectory(mesh_models, seq, concept_map,
                                              representation_mesh, target_device)
    oracle_traj = seq.trajectory
    on_oracle = _step_target_accuracy(seq, concept_map, oracle_traj, mesh_models,
                                      representation_mesh, modular_model,
                                      representation_modular, target_device)
    on_learned = _step_target_accuracy(seq, concept_map, learned_traj, mesh_models,
                                       representation_mesh, modular_model,
                                       representation_modular, target_device)
    k_learned = (learned_traj[:, 1:] == 3).sum(axis=2).mean(axis=0).tolist()
    k_oracle = (oracle_traj[:, 1:] == 3).sum(axis=2).mean(axis=0).tolist()
    outside_train_fraction = [
        float(np.mean([int(v) not in set(support["test_id"]["train_boundary_count_levels"])
                       for v in (learned_traj[:, step] == 3).sum(axis=1)]))
        for step in range(1, seq.length + 1)]
    # Input/output distribution drift proxies.
    output_tv = []
    for step in range(seq.length):
        preds = learned_traj[:, step + 1]
        oracle = oracle_traj[:, step + 1]
        tvs = []
        for v in range(N_VARIABLES):
            p = np.bincount(preds[:, v], minlength=4) / len(preds)
            q = np.bincount(oracle[:, v], minlength=4) / len(oracle)
            tvs.append(0.5 * float(np.abs(p - q).sum()))
        output_tv.append(float(np.mean(tvs)))
    oracle_controls = {
        "fully_learned_composition": {
            "mesh_seq10_final_state": float(np.all(
                learned_traj[:, -1] == oracle_traj[:, -1], axis=1).mean()),
            "modular_seq10_final_state": (
                precomputed_modular_suite.get(seq_name, {}).get(
                    "sequence_final_state_accuracy")
                if precomputed_modular_suite else None),
        },
        "perfect_intermediate_inputs": {
            "mesh_mean_target_accuracy_on_oracle_states":
                on_oracle["mesh_mean_step_target_accuracy"],
            "modular_mean_target_accuracy_on_oracle_states":
                on_oracle["modular_mean_step_target_accuracy"],
            "note": "Models are given oracle intermediate states at each step; no oracle "
                    "prediction is counted as learned.",
        },
        "one_learned_concept_oracle_rest": {
            "mesh_per_step_target_accuracy_on_oracle_prefix":
                on_oracle["mesh_per_step_target_accuracy"],
            "mesh_mean": on_oracle["mesh_mean_step_target_accuracy"],
        },
        "one_oracle_transition_learned_rest": _oracle_replacement_rollout(
            mesh_models, seq, concept_map, representation_mesh, target_device),
        "controlled_state_perturbations": _controlled_perturbations(
            concepts, pools["test_id"], mesh_pred, mod_pred, seed=seed),
        "intermediate_state_evaluation": {
            "mesh_per_step_target_accuracy_on_learned_states":
                on_learned["mesh_per_step_target_accuracy"],
            "mesh_per_step_target_accuracy_on_oracle_states":
                on_oracle["mesh_per_step_target_accuracy"],
            "modular_per_step_target_accuracy_on_learned_states":
                on_learned["modular_per_step_target_accuracy"],
            "modular_per_step_target_accuracy_on_oracle_states":
                on_oracle["modular_per_step_target_accuracy"],
            "mesh_mean_learned": on_learned["mesh_mean_step_target_accuracy"],
            "mesh_mean_oracle": on_oracle["mesh_mean_step_target_accuracy"],
            "modular_mean_learned": on_learned["modular_mean_step_target_accuracy"],
            "modular_mean_oracle": on_oracle["modular_mean_step_target_accuracy"],
        },
        "identical_training_coverage": {
            "training_state_count_mesh": int(len(train_states)),
            "training_state_count_modular": int(len(train_states)),
            "identical": True,
            "coverage_note": "Both architectures receive the same standard M2.2 training "
                             "state stream/examples; representation/capacity differ.",
        },
    }
    # Confidence calibration on ID and OOD.
    calibration = {}
    for label, pool_key, states in (("id_test", "test_id", pools["test_id"]),
                                    ("ood_test", "ood_test", pools["ood_test"])):
        mc, me, mcorr = _mesh_confidence_on_states(
            mesh_models, concepts, states, representation_mesh, target_device)
        dc, de, dcorr = _modular_confidence_on_states(
            modular_model, concepts, states, representation_modular, target_device)
        calibration[label] = {
            "mesh_ece": BM.expected_calibration_error(mc, mcorr),
            "mesh_mean_confidence": float(mc.mean()),
            "mesh_accuracy": float(mcorr.mean()),
            "modular_ece": BM.expected_calibration_error(dc, dcorr),
            "modular_mean_confidence": float(dc.mean()),
            "modular_accuracy": float(dcorr.mean()),
            "per_concept_error_rate": pool_errors[pool_key]["per_concept"],
        }
    # Structural representation summary.
    mesh_total_params = int(sum(m.param_count() for m in mesh_models.values()))
    mesh_active = int(next(iter(mesh_models.values())).param_count())
    modular_total = int(modular_model.param_count())
    modular_active = int(modular_model.active_parameter_count_per_call())
    representation_differences = {
        "mesh_representation": representation_mesh,
        "modular_representation": representation_modular,
        "mesh_total_params": mesh_total_params,
        "mesh_active_params_per_call": mesh_active,
        "modular_total_params": modular_total,
        "modular_active_params_per_call": modular_active,
        "modular_trunk_params": int(sum(p.numel() for p in modular_model.trunk.parameters())),
        "shared_trunk_sees_all_concept_examples": True,
        "mesh_each_model_sees_only_own_concept_examples": True,
        "training_examples_per_concept_equal": True,
    }
    return {
        "dataset_seed": int(splits.dataset_seed), "model_seed": int(seed),
        "seq_name": seq_name,
        "per_concept_error_rates": pool_errors,
        "role_substitution": role_substitution,
        "accuracy_by_boundary_count": by_boundary_count,
        "state_space_coverage": support,
        "sequence_depth_final_state_accuracy": {
            name: {"mesh": (precomputed_mesh_suite or {}).get(name, {}).get(
                "sequence_final_state_accuracy"),
                   "modular": (precomputed_modular_suite or {}).get(name, {}).get(
                       "sequence_final_state_accuracy")}
            for name in ("seq1_heldout", "seq5_heldout", "seq10_heldout",
                         "seq15_heldout", "seq20_heldout")
            if name in suites},
        "input_distribution_drift": {
            "mean_boundary_count_oracle_trajectory_by_step": k_oracle,
            "mean_boundary_count_learned_trajectory_by_step": k_learned,
            "fraction_learned_states_outside_standard_train_boundary_levels_by_step":
                outside_train_fraction,
        },
        "output_distribution_drift": {
            "mean_total_variation_by_step": output_tv,
            "mean_total_variation": float(np.mean(output_tv)) if output_tv else None,
            "note": "TV between learned and oracle full-state class distributions at each step.",
        },
        "intermediate_state_errors": oracle_controls["intermediate_state_evaluation"],
        "oracle_controls": oracle_controls,
        "calibration": calibration,
        "representation_differences": representation_differences,
        "root_cause_indicators": {
            "in_distribution_near_perfect": pool_errors["test_id"]["mesh_accuracy"] >= 0.98,
            "ood_individual_degradation_pp": 100.0 * (
                pool_errors["test_id"]["mesh_accuracy"] - pool_errors["ood_test"]["mesh_accuracy"]),
            "boundary_to_ood_drop_pp": 100.0 * (
                pool_errors["boundary"]["mesh_accuracy"] - pool_errors["ood_test"]["mesh_accuracy"]),
            "mean_learned_step_target_accuracy": on_learned["mesh_mean_step_target_accuracy"],
            "mean_oracle_step_target_accuracy": on_oracle["mesh_mean_step_target_accuracy"],
            "intermediate_state_error_drop_pp": 100.0 * (
                on_oracle["mesh_mean_step_target_accuracy"]
                - on_learned["mesh_mean_step_target_accuracy"]),
            "state_drift_mean_boundary_count_last_step": (
                float(k_learned[-1]) if k_learned else None),
            "fraction_learned_states_outside_train_support_final_step": (
                outside_train_fraction[-1] if outside_train_fraction else None),
            "calibration_mesh_id_ece": calibration["id_test"]["mesh_ece"],
            "calibration_mesh_ood_ece": calibration["ood_test"]["mesh_ece"],
            "modular_ood_individual_degradation_pp": 100.0 * (
                pool_errors["test_id"]["modular_accuracy"] - pool_errors["ood_test"][
                    "modular_accuracy"]),
        },
    }


__all__ = ["run_failure_diagnostics", "learned_rollout_trajectory"]
