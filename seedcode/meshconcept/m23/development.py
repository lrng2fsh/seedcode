"""M2.3 Stage A diagnosis on development data and Stage B/C intervention screening."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m21.common import ResourceTracker, write_json
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22TrainSpec
from seedcode.meshconcept.m23 import diagnostics as D23
from seedcode.meshconcept.m23 import experiments as E23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23

GATE_B_THRESHOLDS = {
    "ood_initial_state_accuracy": 0.80,
    "heldout_composition_mean": 0.90,
    "seq5": 0.95,
    "seq10": 0.90,
    "seq15": 0.90,
}


def _score(summary: Mapping[str, Any]) -> float:
    return float(min(float(summary[key]) / float(threshold)
                     for key, threshold in GATE_B_THRESHOLDS.items()))


def _metrics_row(name: str, summary: Mapping[str, Any], cost: Mapping[str, Any],
                 extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"variant": name, "metrics": dict(summary),
            "score_min_gate_margin": _score(summary),
            "cost": {k: v for k, v in cost.items() if k != "training_pool_metadata"},
            "extra": dict(extra or {})}


def _self_rollout_pool(
    base_models, concepts, splits: W23.M23StateSplits, representation: str,
    device: torch.device, *, seed: int, length: int = 5, max_states: int = 3000,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    initial = np.asarray(splits.base.train, dtype=np.int64)
    concept_map = {int(c.index): c for c in concepts}
    rng = np.random.default_rng([int(seed), 2360, int(length)])
    ids = [int(c.index) for c in concepts]
    sequences = rng.choice(np.asarray(ids, dtype=np.int64), size=(len(initial), length))
    states = initial.copy()
    trajectories = []
    for step in range(length):
        concept_step = sequences[:, step]
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            spec = concept_map[int(concept_index)]
            model = base_models[int(concept_index)]
            model.eval()
            x = BM.encode_for_concept(states[rows], spec, representation, device)
            with torch.inference_mode():
                pred = torch.argmax(model(x), dim=1).cpu().numpy()
            states[rows, int(spec.target_var)] = pred
        trajectories.append(states.copy())
    rows = np.concatenate(trajectories, axis=0)
    excluded = set()
    for name in splits.evaluation_states():
        excluded |= W23._rows_set(splits.evaluation_states()[name])
    seen = set()
    kept = []
    for row in rows.tolist():
        key = tuple(int(v) for v in row)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        kept.append([int(v) for v in row])
        if len(kept) >= max_states:
            break
    states_out = np.asarray(kept, dtype=np.int64)
    mean_params = float(np.mean([m.param_count() for m in base_models.values()]))
    proxy_flops = float(2 * mean_params * len(initial) * length)
    meta = {
        "rollout_type": "self_generated_model_rollout",
        "initial_training_states": int(len(initial)), "length": int(length),
        "kept_unique_states": int(len(states_out)),
        "generation_seconds": float(time.perf_counter() - started),
        "rollout_flops_proxy": proxy_flops,
        "generated_with": "base learned concept model predictions from training initial "
                          "states only; evaluation rows excluded",
    }
    return states_out, meta


def _error_augmentation_pool(
    base_states: np.ndarray, splits: W23.M23StateSplits, *, seed: int,
    count: int = 3000,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    rng = np.random.default_rng([int(seed), 2365])
    excluded = splits.all_evaluation_rows()
    base = np.asarray(base_states, dtype=np.int64)
    collected: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(collected) < count and attempts < 200:
        attempts += 1
        rows = base[rng.integers(0, len(base), size=count)].copy()
        for row in rows:
            k = int(rng.integers(1, 4))
            positions = rng.choice(W23.N_VARIABLES, size=k, replace=False)
            if rng.random() < 0.5:
                row[positions] = 3
            else:
                row[positions] = rng.integers(0, W23.VOCAB_SIZE, size=k)
            key = tuple(int(v) for v in row.tolist())
            if key in excluded or key in seen:
                continue
            seen.add(key)
            collected.append([int(v) for v in row.tolist()])
            if len(collected) >= count:
                break
    perturbed = np.asarray(collected, dtype=np.int64)
    mixed = np.concatenate([base[:3000], perturbed[:3000]], axis=0)
    meta = {
        "rollout_type": "controlled_prediction_error_augmentation",
        "perturbed_states": int(len(perturbed)),
        "kept_unique_states": int(len(mixed)),
        "generation_seconds": float(time.perf_counter() - started),
        "rollout_flops_proxy": float(8 * len(perturbed)),
        "generated_with": "training states with 1-3 variables replaced by boundary class 3 or "
                          "random classes; evaluation rows excluded",
    }
    return mixed, meta


def _evaluate_variant_mesh(
    name: str, arm_config: Mapping[str, Any], concepts, splits, suites, protocol,
    *, seed: int, device: torch.device, tracker: ResourceTracker,
    train_states_override: np.ndarray | None = None,
    pool_metadata: Mapping[str, Any] | None = None,
    curriculum_late_states: np.ndarray | None = None,
) -> dict[str, Any]:
    models, results, cost = E23.train_mesh_arm(
        arm_config, concepts, splits, protocol, seed=seed, device=device, tracker=tracker,
        train_states_override=train_states_override, train_pool_metadata=pool_metadata,
        curriculum_late_states=curriculum_late_states,
        curriculum_switch_fraction=0.5 if curriculum_late_states is not None else 0.0)
    train_states = (train_states_override if train_states_override is not None
                    else E23.build_training_pool(concepts, splits, arm_config, seed=seed)[0])
    output = E23.evaluate_mesh_outputs(
        models, concepts, splits, suites, arm_config.get("representation", "flat"),
        device=device, train_states=train_states)
    summary = E23.summarize_dev_accuracy(output)
    return _metrics_row(name, summary, cost,
                        {"arm_config": dict(arm_config), "output": output,
                         "results": results})


def run_development_screening(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    device: str | torch.device = "cpu", tracker: ResourceTracker,
    seed: int = 42, smoke: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    target_device = torch.device(device)
    dataset_seed = int(protocol.get("dev_dataset_seed", W23.M23_DEV_DATASET_SEED))
    splits = W23.make_m23_state_splits(dataset_seed)
    concepts = W22.base_concept_set(10)
    suites = W23.generate_m23_suites(concepts, splits, dataset_seed=dataset_seed)
    base_config = dict(protocol["base_config"])
    if smoke:
        base_config.update({"steps": 2, "batch_size": 32, "hidden_dim": 4,
                            "eval_every": 2, "min_steps_before_mastery": 1,
                            "learning_rate": 0.02})
        protocol = json.loads(json.dumps(dict(protocol)))
        protocol["base_config"] = dict(base_config)
        protocol["transfer_config"]["dense_matched_steps"] = 4
        protocol["transfer_config"]["dense_batch_size"] = 16
        protocol["transfer_config"]["dense_eval_every"] = 2
        protocol["transfer_config"]["dense_learning_rate"] = 0.02
        protocol["transfer_config"]["batch_size"] = 32
        protocol["transfer_config"]["new_steps"] = 2

    progress = lambda message: None

    def log(message: str) -> None:
        progress(message)
        print(f"[mesh-m23-dev] {message}", flush=True)

    # ------------------------------------------------------------------
    # Stage A diagnosis on development data BEFORE selecting interventions
    # ------------------------------------------------------------------
    log("Stage A development diagnosis: training baseline mesh and conventional modular")
    baseline_arm = json.loads(json.dumps(protocol["selected_arms"]["A"]))
    if smoke:
        baseline_arm["model_config"]["hidden_dim"] = 4
    mesh_models, mesh_results, mesh_cost = E23.train_mesh_arm(
        baseline_arm, concepts, splits, protocol, seed=seed, device=target_device,
        tracker=tracker)
    mesh_output = E23.evaluate_mesh_outputs(
        mesh_models, concepts, splits, suites, baseline_arm["representation"],
        device=target_device)
    baseline_summary = E23.summarize_dev_accuracy(mesh_output)
    base_total_params = int(mesh_cost["param_count_total"])
    modular_model, modular_result, modular_arch, modular_cost = E23.train_dense_arm(
        "modular", concepts, splits, protocol, representation="flat",
        target_params=base_total_params, seed=seed, device=target_device, tracker=tracker,
        stop_on_mastery=False)
    modular_output = E23.evaluate_modular_outputs(
        modular_model, concepts, splits, suites, "flat", device=target_device)
    modular_summary = E23.summarize_dev_accuracy(modular_output)
    diagnosis = D23.run_failure_diagnostics(
        concepts, splits, suites, mesh_models, modular_model,
        representation_mesh=baseline_arm["representation"], representation_modular="flat",
        device=target_device, seed=seed,
        precomputed_mesh_suite=mesh_output["sequences"],
        precomputed_modular_suite=modular_output["sequences"])
    write_json(output_dir / "stage_a_root_cause_dev.json", diagnosis)
    log("Stage A root-cause diagnostic saved")

    variants: list[dict[str, Any]] = []
    variants.append(_metrics_row("baseline_A_original", baseline_summary, mesh_cost,
                                 {"arm_config": baseline_arm,
                                  "output": mesh_output, "results": mesh_results}))
    # Dense conventional dev comparisons already trained; record them.
    monolithic_model, monolithic_result, monolithic_arch, monolithic_cost = E23.train_dense_arm(
        "monolithic", concepts, splits, protocol, representation="flat",
        target_params=base_total_params, seed=seed, device=target_device, tracker=tracker,
        stop_on_mastery=False)
    monolithic_output = E23.evaluate_monolithic_outputs(
        monolithic_model, concepts, splits, suites, "flat", device=target_device)
    dense_rows = {
        "conventional_monolithic": _metrics_row(
            "conventional_monolithic", E23.summarize_dev_accuracy(monolithic_output),
            monolithic_cost, {"output": monolithic_output, "architecture": monolithic_arch}),
        "conventional_modular": _metrics_row(
            "conventional_modular", modular_summary, modular_cost,
            {"output": modular_output, "architecture": modular_arch}),
    }
    role_model, role_result, role_arch, role_cost = E23.train_dense_arm(
        "modular", concepts, splits, protocol, representation="local_role",
        target_params=base_total_params, seed=seed, device=target_device, tracker=tracker,
        stop_on_mastery=False)
    role_output = E23.evaluate_modular_outputs(
        role_model, concepts, splits, suites, "local_role", device=target_device)
    dense_rows["conventional_modular_role_aware"] = _metrics_row(
        "conventional_modular_role_aware", E23.summarize_dev_accuracy(role_output),
        role_cost, {"output": role_output, "architecture": role_arch})

    if not smoke:
        # B1 coverage variants.
        log("B1 state-space coverage variants")
        for name, coverage in (("B1_stratified", "stratified"),
                               ("B1_boundary_mixture", "boundary_mixture")):
            arm = json.loads(json.dumps(baseline_arm))
            arm["coverage"] = coverage
            variants.append(_evaluate_variant_mesh(
                name, arm, concepts, splits, suites, protocol, seed=seed,
                device=target_device, tracker=tracker))
        # Curriculum coverage: first half standard ID, second half stratified.
        arm = json.loads(json.dumps(baseline_arm))
        arm["coverage"] = "standard"
        strat_states, strat_meta = W23.get_training_states(splits, "stratified")
        standard_states, standard_meta = W23.get_training_states(splits, "standard")
        meta = dict(standard_meta)
        meta.update({"curriculum": "standard_to_stratified", "late_pool_size":
                     int(len(strat_states)), "prep_seconds": 0.0,
                     "rollout_flops_proxy": 0.0})
        variants.append(_evaluate_variant_mesh(
            "B1_curriculum", arm, concepts, splits, suites, protocol, seed=seed,
            device=target_device, tracker=tracker,
            train_states_override=standard_states, pool_metadata=meta,
            curriculum_late_states=strat_states))

        # B2 representation variants.
        log("B2 representation variants")
        for name, representation, hidden in (
                ("B2_canonical_all", "canonical_all", 24),
                ("B2_local_role", "local_role", 32),
                ("B2_local_relative", "local_relative", 31)):
            arm = json.loads(json.dumps(baseline_arm))
            arm["representation"] = representation
            arm["model_config"]["hidden_dim"] = hidden
            variants.append(_evaluate_variant_mesh(
                name, arm, concepts, splits, suites, protocol, seed=seed,
                device=target_device, tracker=tracker))

        # B3 compositional training variants.
        log("B3 compositional training variants")
        arm_rollout = json.loads(json.dumps(baseline_arm))
        arm_rollout["composition_training"] = "rollout"
        variants.append(_evaluate_variant_mesh(
            "B3_rollout_exact", arm_rollout, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker))
        # Exact rollouts of length 10 (longer multi-step horizon exposure).
        rollout10, meta10 = W23.generate_rollout_states(
            concepts, splits.base.train, length=10, max_states=3000, seed=seed * 10 + 11,
            exclude_states=[splits.evaluation_states()[k] for k in splits.evaluation_states()])
        pool10 = np.concatenate([splits.base.train[:3000], rollout10[:3000]], axis=0)
        meta10.update({"composition_training": "rollout_length10", "prep_seconds":
                       float(meta10["generation_seconds"]),
                       "rollout_flops_proxy": float(8 * meta10["generated_rows"]),
                       "mixed_pool_size": int(len(pool10))})
        variants.append(_evaluate_variant_mesh(
            "B3_rollout_length10", baseline_arm, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker,
            train_states_override=pool10, pool_metadata=meta10))
        # Self-generated rollout states from baseline A model.
        self_states, self_meta = _self_rollout_pool(
            mesh_models, concepts, splits, baseline_arm["representation"], target_device,
            seed=seed)
        pool_self = np.concatenate([splits.base.train[:3000], self_states[:3000]], axis=0)
        self_meta.update({"composition_training": "self_rollout",
                          "prep_seconds": float(self_meta["generation_seconds"]),
                          "mixed_pool_size": int(len(pool_self))})
        variants.append(_evaluate_variant_mesh(
            "B3_self_rollout", baseline_arm, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker,
            train_states_override=pool_self, pool_metadata=self_meta))
        # Controlled prediction-error augmentation.
        aug_pool, aug_meta = _error_augmentation_pool(splits.base.train, splits, seed=seed)
        aug_meta.update({"prep_seconds": float(aug_meta["generation_seconds"])})
        variants.append(_evaluate_variant_mesh(
            "B3_error_augmentation", baseline_arm, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker,
            train_states_override=aug_pool, pool_metadata=aug_meta))
        # Scheduled exposure to imperfect intermediate states (early ID, late rollout mix).
        rollout_exact, roll_meta = W23.generate_rollout_states(
            concepts, splits.base.train, length=5, max_states=3000, seed=seed * 10 + 7,
            exclude_states=[splits.evaluation_states()[k] for k in splits.evaluation_states()])
        late_pool = np.concatenate([splits.base.train[:3000], rollout_exact[:3000]], axis=0)
        sched_meta = dict(standard_meta)
        sched_meta.update({"curriculum": "standard_to_rollout_mix",
                           "prep_seconds": float(roll_meta["generation_seconds"]),
                           "rollout_flops_proxy": float(8 * roll_meta["generated_rows"]),
                           "rollout": roll_meta})
        variants.append(_evaluate_variant_mesh(
            "B3_scheduled_exposure", baseline_arm, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker,
            train_states_override=standard_states, pool_metadata=sched_meta,
            curriculum_late_states=late_pool))
        # Local corrective training on base-model errors over self-rollout states.
        error_rows = []
        for spec in concepts:
            model = mesh_models[int(spec.index)]
            model.eval()
            x = BM.encode_for_concept(self_states, spec, baseline_arm["representation"],
                                      target_device)
            with torch.inference_mode():
                pred = torch.argmax(model(x), dim=1).cpu().numpy()
            wrong = pred != W22.apply_concept(spec, self_states)
            error_rows.append(wrong)
            error_any = np.any(np.stack(error_rows, axis=0), axis=0)
        selected_error = self_states[error_any]
        if len(selected_error) < 200:
            selected_error = self_states
        corrective_pool = np.concatenate(
            [splits.base.train[:1500], selected_error[:1500]], axis=0)
        corr_meta = dict(standard_meta)
        corr_meta.update({"rollout_type": "local_corrective_self_error_states",
                          "prep_seconds": float(self_meta["generation_seconds"]),
                          "rollout_flops_proxy": float(self_meta["rollout_flops_proxy"]),
                          "mixed_pool_size": int(len(corrective_pool)),
                          "selected_error_states": int(len(selected_error))})
        variants.append(_evaluate_variant_mesh(
            "B3_local_corrective", baseline_arm, concepts, splits, suites, protocol,
            seed=seed, device=target_device, tracker=tracker,
            train_states_override=corrective_pool, pool_metadata=corr_meta))

        # B4 shared representation hybrid.
        log("B4 shared-representation hybrid")
        arm_g = json.loads(json.dumps(protocol["selected_arms"]["G"]))
        if smoke:
            arm_g["encoder_config"].update({"trunk_hidden": 4, "head_hidden": 2})
            arm_g["head_config"]["hidden_dim"] = 4
        hybrid_spec = E23._base_train_spec(protocol)
        dense_spec = E23._dense_spec(protocol, stop_on_mastery=False)
        hybrid, hybrid_info = BM.train_shared_encoder_hybrid_m23(
            concepts, splits.base.train, splits.base.validation,
            representation=arm_g["representation"],
            encoder_config=arm_g["encoder_config"], head_config=arm_g["head_config"],
            dense_spec=dense_spec, head_spec=hybrid_spec, seed=seed,
            device=target_device, tracker=tracker)
        hybrid_output = E23.evaluate_hybrid_outputs(
            hybrid, concepts, splits, suites, device=target_device)
        hybrid_cost = {
            "kind": "shared_hybrid", "arm_name": arm_g["name"],
            "representation": arm_g["representation"],
            "model_estimated_training_flops":
                float(hybrid_info["total_estimated_flops"]),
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
        }
        variants.append(_metrics_row("B4_shared_hybrid",
                                     E23.summarize_dev_accuracy(hybrid_output),
                                     hybrid_cost,
                                     {"arm_config": arm_g, "output": hybrid_output,
                                      "hybrid": hybrid_info}))
        all_rows = {row["variant"]: row for row in variants}
        # Dense conventional rows may be selected for baseline reference only.
        for key, row in dense_rows.items():
            all_rows[key] = row

        def best_of(names: Sequence[str]) -> dict[str, Any]:
            return max((all_rows[n] for n in names if n in all_rows),
                       key=lambda r: (r["score_min_gate_margin"],
                                      -r["cost"]["total_seconds"],
                                      -r["cost"]["estimated_training_flops"]))

        best_b1 = best_of(["B1_stratified", "B1_boundary_mixture", "B1_curriculum"])
        best_b2 = best_of(["B2_canonical_all", "B2_local_role", "B2_local_relative"])
        # Confirmation-feasible B3 pool variants are exact rollout, error augmentation,
        # scheduled exposure, rollout length10; self/local are screened as exploratory.
        supported_b3 = ["B3_rollout_exact", "B3_error_augmentation",
                        "B3_scheduled_exposure", "B3_rollout_length10"]
        best_b3_row = best_of(supported_b3)
        best_b3_name = best_b3_row["variant"]
        coverage_map = {
            "B1_stratified": "stratified",
            "B1_boundary_mixture": "boundary_mixture",
            "B1_curriculum": "stratified",  # confirmation arm uses late pool stratified? see below
        }
        # Build selected arm configs A-H/C_role from development winners.
        selected_arms = json.loads(json.dumps(protocol["selected_arms"]))
        selected_arms["A"] = json.loads(json.dumps(baseline_arm))
        selected_arms["B"] = {"name": "conventional_monolithic", "kind": "monolithic",
                              "representation": "flat", "coverage": "standard"}
        selected_arms["C"] = {"name": "conventional_modular", "kind": "modular",
                              "representation": "flat", "coverage": "standard"}
        selected_arms["D"] = json.loads(json.dumps(baseline_arm))
        selected_arms["D"]["name"] = "mesh_coverage"
        selected_arms["D"]["coverage"] = coverage_map[best_b1["variant"]]
        if best_b1["variant"] == "B1_curriculum":
            selected_arms["D"]["composition_training"] = "none"
            selected_arms["D"]["coverage"] = "stratified"
        selected_arms["E"] = json.loads(json.dumps(baseline_arm))
        selected_arms["E"]["name"] = "mesh_abstraction"
        selected_arms["E"]["representation"] = best_b2["extra"]["arm_config"][
            "representation"]
        selected_arms["E"]["model_config"] = dict(
            best_b2["extra"]["arm_config"]["model_config"])
        selected_arms["F"] = json.loads(json.dumps(baseline_arm))
        selected_arms["F"]["name"] = "mesh_composition_training"
        selected_arms["F"]["composition_training"] = {
            "B3_rollout_exact": "rollout",
            "B3_error_augmentation": "error_augmentation",
            "B3_scheduled_exposure": "scheduled_exposure",
            "B3_rollout_length10": "rollout_length10",
        }[best_b3_name]
        selected_arms["G"] = json.loads(json.dumps(arm_g))
        selected_arms["C_role"] = {
            "name": "conventional_modular_role_aware", "kind": "modular",
            "representation": "local_role", "coverage": "standard",
            "is_conventional_baseline": True, "role_aware_baseline": True}
        selected_arms["symbolic"] = {"name": "symbolic_reference", "kind": "symbolic",
                                     "counted_as_learned": False}

        # H combination candidates: coverage + composition, coverage + representation,
        # and all three. Evaluate only these justified combinations.
        log("H combination candidates")
        combo_candidates = []
        coverage_cfg = coverage_map[best_b1["variant"]]
        compositional_cfg = selected_arms["F"]["composition_training"]
        b2_arm = best_b2["extra"]["arm_config"]
        combo_specs = [
            ("H1_coverage_composition", "flat", 24, coverage_cfg, compositional_cfg),
            ("H2_coverage_representation", b2_arm["representation"],
             int(b2_arm["model_config"]["hidden_dim"]), coverage_cfg, "none"),
            ("H3_all_three", b2_arm["representation"],
             int(b2_arm["model_config"]["hidden_dim"]), coverage_cfg, compositional_cfg),
        ]
        for name, rep, hidden, cov, comp in combo_specs:
            arm = json.loads(json.dumps(baseline_arm))
            arm.update({"name": name, "representation": rep, "coverage": cov,
                        "composition_training": comp})
            arm["model_config"]["hidden_dim"] = hidden
            if comp == "scheduled_exposure":
                # Handle scheduled exposure through curriculum path with rollout late pool.
                comp_states, comp_meta = E23.build_training_pool(
                    concepts, splits, {**arm, "composition_training": "none"}, seed=seed)
                rollout, roll_meta = W23.generate_rollout_states(
                    concepts, comp_states, length=5, max_states=3000,
                    seed=seed * 10 + 7,
                    exclude_states=[splits.evaluation_states()[k]
                                    for k in splits.evaluation_states()])
                late = np.concatenate([comp_states[:3000], rollout[:3000]], axis=0)
                comp_meta.update({"prep_seconds": float(roll_meta["generation_seconds"]),
                                  "rollout_flops_proxy": float(8 * roll_meta[
                                      "generated_rows"]), "rollout": roll_meta})
                if comp == "scheduled_exposure":
                    row = _evaluate_variant_mesh(
                        name, arm, concepts, splits, suites, protocol, seed=seed,
                        device=target_device, tracker=tracker,
                        train_states_override=comp_states, pool_metadata=comp_meta,
                        curriculum_late_states=late)
                else:
                    row = _evaluate_variant_mesh(
                        name, arm, concepts, splits, suites, protocol, seed=seed,
                        device=target_device, tracker=tracker,
                        train_states_override=late, pool_metadata=comp_meta)
            else:
                row = _evaluate_variant_mesh(
                    name, arm, concepts, splits, suites, protocol, seed=seed,
                    device=target_device, tracker=tracker)
            combo_candidates.append(row)
            variants.append(row)
        best_combo = max(combo_candidates, key=lambda r: (
            r["score_min_gate_margin"], -r["cost"]["total_seconds"],
            -r["cost"]["estimated_training_flops"]))
        selected_arms["H"] = json.loads(json.dumps(
            best_combo["extra"]["arm_config"]))
        selected_arms["H"]["name"] = "mesh_best_combination"
        primary = "H"
    else:
        all_rows = {row["variant"]: row for row in variants}
        for key, row in dense_rows.items():
            all_rows[key] = row
        selected_arms = json.loads(json.dumps(protocol["selected_arms"]))
        selected_arms["A"] = baseline_arm
        selected_arms["B"] = {"name": "conventional_monolithic", "kind": "monolithic",
                              "representation": "flat", "coverage": "standard"}
        selected_arms["C"] = {"name": "conventional_modular", "kind": "modular",
                              "representation": "flat", "coverage": "standard"}
        selected_arms["D"] = {**baseline_arm, "name": "mesh_coverage",
                              "coverage": "stratified"}
        selected_arms["E"] = {**baseline_arm, "name": "mesh_abstraction",
                              "representation": "local_role",
                              "model_config": {**baseline_arm["model_config"],
                                               "hidden_dim": 4}}
        selected_arms["F"] = {**baseline_arm, "name": "mesh_composition_training",
                              "composition_training": "rollout"}
        selected_arms["G"] = json.loads(json.dumps(protocol["selected_arms"]["G"]))
        selected_arms["H"] = {**baseline_arm, "name": "mesh_best_combination",
                              "coverage": "stratified", "composition_training": "rollout"}
        primary = "H"
        best_b1 = best_b2 = best_b3_row = best_combo = None

    selection = {
        "schema_version": "meshconcept-m23-development-selection-v1",
        "smoke": bool(smoke), "dev_dataset_seed": dataset_seed,
        "dev_model_seed": int(seed),
        "primary_candidate_arm": primary,
        "base_config": dict(base_config),
        "transfer_config": json.loads(json.dumps(protocol["transfer_config"])),
        "selected_arms": selected_arms,
        "development_variants": {
            row["variant"]: {
                "score_min_gate_margin": row["score_min_gate_margin"],
                "metrics": row["metrics"],
                "cost": row["cost"],
                "extra": {k: v for k, v in row.get("extra", {}).items()
                          if k == "arm_config"},
            } for row in variants},
        "dense_dev_comparisons": {
            key: {"score_min_gate_margin": row["score_min_gate_margin"],
                  "metrics": row["metrics"], "cost": row["cost"],
                  "architecture": row.get("extra", {}).get("architecture")}
            for key, row in dense_rows.items()},
        "baseline_A_summary": baseline_summary,
        "conventional_modular_summary": modular_summary,
        "conventional_modular_role_aware_summary": E23.summarize_dev_accuracy(role_output),
        "conventional_monolithic_summary": E23.summarize_dev_accuracy(monolithic_output),
        "selected_B1": best_b1["variant"] if best_b1 else None,
        "selected_B2": best_b2["variant"] if best_b2 else None,
        "selected_B3": best_b3_name if best_b3_row else None,
        "selected_H_candidate": best_combo["variant"] if best_combo else None,
        "selection_rules": {
            "B1": "highest minimum Gate B normalized margin across OOD initial-state, heldout "
                  "mean, seq5/10/15; ties lower total seconds then FLOPs",
            "B2": "same Gate B margin score; ties lower cost then fewer parameters",
            "B3_confirmation_feasible": "same score among confirmation-feasible pools: exact "
                                         "rollout, error augmentation, scheduled exposure, "
                                         "length-10 rollout; self-rollout and local corrective "
                                         "screened as exploratory",
            "H": "best justified combination of at least two selected interventions by same "
                 "score then lower cost",
        },
        "root_cause_file": str(output_dir / "stage_a_root_cause_dev.json"),
        "notes": "Development-only screening on dev dataset seed; confirmation datasets were "
                 "not used for any selection. Thresholds remain as pre-registered.",
    }
    write_json(output_dir / "development_selection.json", selection)
    return selection
