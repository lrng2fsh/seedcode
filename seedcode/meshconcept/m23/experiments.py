"""M2.3 shared experiment builders: training pools, arms, evaluations and costs."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m21.common import ResourceTracker, save_m21_checkpoint
from seedcode.meshconcept.m22 import experiments as E22
from seedcode.meshconcept.m22 import models as M22
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m22.models import M22TrainSpec
from seedcode.meshconcept.m22.world import (
    ConceptSequenceSuite, ConceptSpec, N_VARIABLES, VOCAB_SIZE, apply_concept, encode_states,
)
from seedcode.meshconcept.m23 import diagnostics as D23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.persistence import state_dict_sha256

BASE_EVAL_POOLS = ("test_id", "ood_test", "boundary", "structural", "extrapolation")


def _base_train_spec(protocol: Mapping[str, Any]) -> M22TrainSpec:
    cfg = protocol["base_config"]
    return M22TrainSpec(
        steps=int(cfg["steps"]), batch_size=int(cfg["batch_size"]),
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        optimizer=cfg.get("optimizer", "adamw"), scheduler=cfg.get("scheduler", "cosine"),
        eval_every=int(cfg["eval_every"]),
        mastery_threshold=float(cfg.get("mastery_threshold", 0.99)),
        stop_on_mastery=bool(cfg.get("stop_on_mastery", False)),
        min_steps_before_mastery=int(cfg.get("min_steps_before_mastery", 20)),
        distill_weight=float(cfg.get("distill_weight", 0.5)))


def _transfer_spec(protocol: Mapping[str, Any], *, new_steps: int | None = None) -> M22TrainSpec:
    cfg = protocol["transfer_config"]
    steps = int(new_steps if new_steps is not None else cfg["new_steps"])
    return M22TrainSpec(
        steps=max(1, steps), batch_size=int(cfg["batch_size"]),
        learning_rate=float(cfg["learning_rate"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        eval_every=int(cfg.get("eval_every", 5)),
        mastery_threshold=float(protocol["base_config"].get("mastery_threshold", 0.99)),
        stop_on_mastery=True,
        min_steps_before_mastery=int(cfg.get("min_steps_before_mastery", 5)),
        distill_weight=float(cfg.get("distill_weight", 0.5)),
        distill_temperature=float(cfg.get("distill_temperature", 1.0)))


def _dense_spec(protocol: Mapping[str, Any], *, stop_on_mastery: bool = False) -> M22TrainSpec:
    tcfg = protocol["transfer_config"]
    return M22TrainSpec(
        steps=max(1, int(round(float(tcfg["dense_matched_steps"])))),
        batch_size=int(tcfg["dense_batch_size"]),
        learning_rate=float(tcfg["dense_learning_rate"]),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
        eval_every=int(tcfg.get("dense_eval_every", 200)),
        mastery_threshold=float(protocol["base_config"].get("mastery_threshold", 0.99)),
        stop_on_mastery=bool(stop_on_mastery),
        min_steps_before_mastery=int(protocol["base_config"].get(
            "min_steps_before_mastery", 20)))


def mesh_total_params_for_arm(arm: Mapping[str, Any], protocol: Mapping[str, Any]) -> int:
    base = protocol["base_config"]
    rep = arm.get("representation", "flat")
    mc = arm.get("model_config", {})
    hidden = int(mc.get("hidden_dim", base["hidden_dim"]))
    layers = int(mc.get("num_hidden_layers", base["num_hidden_layers"]))
    return int(10 * M22.mesh_param_count(BM.representation_input_dim(rep), VOCAB_SIZE,
                                          hidden, layers))


def build_training_pool(
    concepts: Sequence[ConceptSpec], splits: W23.M23StateSplits, arm_config: Mapping[str, Any],
    *, seed: int, rollout_max_states: int = 3000,
) -> tuple[np.ndarray, dict[str, Any]]:
    coverage = arm_config.get("coverage", "standard")
    train_states, meta = W23.get_training_states(splits, coverage)
    meta = dict(meta)
    meta["prep_seconds"] = 0.0
    meta["rollout_flops_proxy"] = 0.0
    composition = arm_config.get("composition_training", "none")
    if composition in ("rollout", "rollout_length10"):
        length = 10 if composition == "rollout_length10" else 5
        rollout, roll_meta = W23.generate_rollout_states(
            concepts, train_states, length=length, max_states=int(rollout_max_states),
            seed=int(seed) * 10 + (11 if length == 10 else 7),
            exclude_states=[splits.evaluation_states()[name]
                            for name in splits.evaluation_states()])
        base_states = np.asarray(train_states, dtype=np.int64)
        # 50/50 mixture, keeping total pool size ~6000; sampling with replacement in the
        # training loop therefore preserves equal expected exposure.
        mixed = np.concatenate([base_states[:3000], rollout[:3000]], axis=0)
        meta["rollout"] = roll_meta
        meta["prep_seconds"] = float(roll_meta["generation_seconds"])
        meta["rollout_flops_proxy"] = float(8 * roll_meta["generated_rows"])
        meta["composition_training"] = f"rollout_exact_rules_length{length}"
        meta["mixed_pool_size"] = int(len(mixed))
        meta["mixed_pool_fingerprint"] = _array_fingerprint(mixed)
        return mixed, meta
    if composition == "error_augmentation":
        started = time.perf_counter()
        rng = np.random.default_rng([int(seed), 2365])
        excluded = splits.all_evaluation_rows()
        base = np.asarray(train_states, dtype=np.int64)
        collected: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        while len(collected) < 3000 and attempts < 200:
            attempts += 1
            rows = base[rng.integers(0, len(base), size=3000)].copy()
            for row in rows:
                k = int(rng.integers(1, 4))
                positions = rng.choice(N_VARIABLES, size=k, replace=False)
                if rng.random() < 0.5:
                    row[positions] = 3
                else:
                    row[positions] = rng.integers(0, VOCAB_SIZE, size=k)
                key = tuple(int(v) for v in row.tolist())
                if key in excluded or key in seen:
                    continue
                seen.add(key)
                collected.append([int(v) for v in row.tolist()])
                if len(collected) >= 3000:
                    break
        perturbed = np.asarray(collected, dtype=np.int64)
        mixed = np.concatenate([base[:3000], perturbed[:3000]], axis=0)
        meta.update({
            "rollout_type": "controlled_prediction_error_augmentation",
            "prep_seconds": float(time.perf_counter() - started),
            "rollout_flops_proxy": float(8 * len(perturbed)),
            "composition_training": "error_augmentation",
            "mixed_pool_size": int(len(mixed)),
            "mixed_pool_fingerprint": _array_fingerprint(mixed),
            "perturbed_states": int(len(perturbed)),
        })
        return mixed, meta
    meta["composition_training"] = "none"
    meta["mixed_pool_size"] = int(len(train_states))
    meta["mixed_pool_fingerprint"] = _array_fingerprint(np.asarray(train_states,
                                                                    dtype=np.int64))
    return np.asarray(train_states, dtype=np.int64), meta


def _array_fingerprint(array: np.ndarray) -> str:
    import hashlib
    arr = np.ascontiguousarray(array, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(f"{arr.shape}|".encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def train_mesh_arm(
    arm_config: Mapping[str, Any], concepts: Sequence[ConceptSpec],
    splits: W23.M23StateSplits, protocol: Mapping[str, Any], *, seed: int,
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    train_states_override: np.ndarray | None = None,
    train_pool_metadata: Mapping[str, Any] | None = None,
    curriculum_late_states: np.ndarray | None = None,
    curriculum_switch_fraction: float = 0.0,
    save_root: Path | None = None,
    overwrite_checkpoint: bool = True,
) -> tuple[dict[int, torch.nn.Module], dict[int, dict[str, Any]], dict[str, Any]]:
    target_device = torch.device(device)
    representation = arm_config.get("representation", "flat")
    base = protocol["base_config"]
    mc = arm_config.get("model_config", {})
    model_config = {
        "hidden_dim": int(mc.get("hidden_dim", base["hidden_dim"])),
        "num_hidden_layers": int(mc.get("num_hidden_layers", base["num_hidden_layers"])),
        "activation": mc.get("activation", base.get("activation", "relu")),
    }
    spec = _base_train_spec(protocol)
    if (arm_config.get("composition_training") == "scheduled_exposure"
            and train_states_override is None and curriculum_late_states is None):
        early_arm = {**dict(arm_config), "composition_training": "none"}
        early_states, meta = build_training_pool(concepts, splits, early_arm, seed=seed)
        rollout, roll_meta = W23.generate_rollout_states(
            concepts, early_states, length=5, max_states=3000, seed=int(seed) * 10 + 7,
            exclude_states=[splits.evaluation_states()[name]
                            for name in splits.evaluation_states()])
        late = np.concatenate([np.asarray(early_states)[:3000], rollout[:3000]], axis=0)
        meta.update({
            "prep_seconds": float(roll_meta["generation_seconds"]),
            "rollout_flops_proxy": float(8 * roll_meta["generated_rows"]),
            "rollout": roll_meta,
            "composition_training": "scheduled_exposure_standard_to_rollout_mix",
            "curriculum": "standard_to_rollout_mix",
            "mixed_pool_size": int(len(late)),
            "mixed_pool_fingerprint": _array_fingerprint(late),
        })
        train_states = np.asarray(early_states, dtype=np.int64)
        curriculum_late_states = late
        curriculum_switch_fraction = 0.5
    elif train_states_override is None:
        train_states, meta = build_training_pool(
            concepts, splits, arm_config, seed=seed)
    else:
        train_states = np.asarray(train_states_override, dtype=np.int64)
        meta = dict(train_pool_metadata or {})
        meta.setdefault("coverage", arm_config.get("coverage", "standard"))
        meta.setdefault("prep_seconds", 0.0)
        meta.setdefault("rollout_flops_proxy", 0.0)
        meta.setdefault("composition_training",
                        arm_config.get("composition_training", "none"))
        meta.setdefault("mixed_pool_size", int(len(train_states)))
        meta.setdefault("mixed_pool_fingerprint", _array_fingerprint(train_states))
    started = time.perf_counter()
    models, results = BM.train_mesh_set_m23(
        concepts, train_states, splits.base.validation, representation=representation,
        model_config=model_config, spec=spec, seed=seed, device=target_device,
        tracker=tracker, save_root=save_root,
        curriculum_late_states=curriculum_late_states,
        curriculum_switch_fraction=curriculum_switch_fraction,
        train_pool_metadata=meta, overwrite_checkpoint=overwrite_checkpoint)
    outer_wall = time.perf_counter() - started
    model_seconds = float(sum(r["train_seconds"] for r in results.values()))
    model_flops = float(sum(r["estimated_training_flops"] for r in results.values()))
    prep_seconds = float(meta.get("prep_seconds", 0.0))
    rollout_flops = float(meta.get("rollout_flops_proxy", 0.0))
    cost = {
        "kind": "mesh", "arm_name": arm_config.get("name"),
        "representation": representation,
        "coverage": arm_config.get("coverage", "standard"),
        "composition_training": arm_config.get("composition_training", "none"),
        "curriculum_used": bool(curriculum_late_states is not None),
        "model_config": model_config,
        "model_estimated_training_flops": model_flops,
        "rollout_flops_proxy": rollout_flops,
        "estimated_training_flops": float(model_flops + rollout_flops),
        "train_seconds": model_seconds,
        "prep_seconds": prep_seconds,
        "total_seconds": float(model_seconds + prep_seconds),
        "wall_seconds_including_build_and_checks": float(outer_wall + prep_seconds),
        "param_count_total": int(sum(r["param_count"] for r in results.values())),
        "param_count_per_model": int(next(iter(results.values()))["param_count"]),
        "active_params_per_call": int(next(iter(results.values()))["param_count"]),
        "training_examples_total": int(sum(r["examples_seen"] for r in results.values())),
        "training_pool_metadata": meta,
        "mastered_fraction": float(np.mean([r["mastered"] for r in results.values()])),
    }
    return models, results, cost


def build_modular_model_for_arm(
    input_dim: int, n_concepts: int, arch: Mapping[str, Any], seed: int,
    device: str | torch.device = "cpu",
):
    return M22.build_modular_model(
        input_dim, n_concepts, int(seed), trunk_hidden=int(arch["trunk_hidden"]),
        trunk_layers=int(arch["trunk_layers"]), head_hidden=int(arch["head_hidden"]),
        activation=arch.get("activation", "relu"), device=device)


def train_dense_arm(
    kind: str, concepts: Sequence[ConceptSpec], splits: W23.M23StateSplits,
    protocol: Mapping[str, Any], *, representation: str, target_params: int, seed: int,
    device: str | torch.device = "cpu", tracker: ResourceTracker | None = None,
    stop_on_mastery: bool = False, train_states: np.ndarray | None = None,
    replay_concepts: Sequence[ConceptSpec] | None = None,
    initial_state: Mapping[str, torch.Tensor] | None = None,
    freeze_trunk: bool = False,
    trainable_concept_indices: Sequence[int] | None = None,
    model_override: torch.nn.Module | None = None,
    architecture_override: Mapping[str, Any] | None = None,
    spec_override: M22TrainSpec | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any], dict[str, Any]]:
    target_device = torch.device(device)
    input_dim = BM.representation_input_dim(representation)
    train_states_arr = (splits.base.train if train_states is None
                        else np.asarray(train_states, dtype=np.int64))
    validation_states = splits.base.validation
    if model_override is None:
        arch = (dict(architecture_override) if architecture_override is not None
                else E22._find_dense_architecture(
                    kind, input_dim, len(concepts), int(target_params), protocol))
        if kind == "monolithic":
            model = M22.build_monolithic_model(
                input_dim, len(concepts), int(seed) * 1000 + 200,
                hidden_dim=int(arch["hidden_dim"]),
                num_hidden_layers=int(arch["num_hidden_layers"]),
                activation=arch.get("activation", "relu"), device=target_device)
        elif kind == "modular":
            model = build_modular_model_for_arm(input_dim, len(concepts), arch,
                                                int(seed) * 1000 + 300,
                                                device=target_device)
        else:
            raise ValueError(kind)
    else:
        model = model_override
        arch = dict(architecture_override or model.architecture_dict())
    spec = spec_override if spec_override is not None else _dense_spec(
        protocol, stop_on_mastery=stop_on_mastery)
    if kind == "monolithic":
        all_concepts = list(concepts) + list(replay_concepts or [])
        tables = M22.make_label_tables(
            all_concepts, {"train": train_states_arr, "validation": validation_states},
            seed=splits.dataset_seed)
        result = M22.train_monolithic_concepts(
            model, concepts, {"train": train_states_arr, "validation": validation_states},
            tables, observable_mask=None, spec=spec, seed=int(seed),
            device=target_device, tracker=tracker,
            replay_concepts=replay_concepts, initial_state=initial_state)
        active = int(model.param_count())
        train_seconds = float(result["train_seconds"])
        flops = float(result["estimated_training_flops"])
    elif kind == "modular":
        result = BM.train_modular_m23(
            model, concepts, train_states_arr, validation_states,
            representation=representation, spec=spec, seed=int(seed),
            device=target_device, tracker=tracker, replay_concepts=replay_concepts,
            replay_train_states=train_states_arr if replay_concepts else None,
            initial_state=initial_state, freeze_trunk=freeze_trunk,
            trainable_concept_indices=trainable_concept_indices)
        active = int(model.active_parameter_count_per_call())
        train_seconds = float(result["train_seconds"])
        flops = float(result["estimated_training_flops"])
    else:
        raise ValueError(kind)
    cost = {
        "kind": kind, "representation": representation,
        "estimated_training_flops": flops, "train_seconds": train_seconds,
        "prep_seconds": 0.0, "total_seconds": train_seconds,
        "rollout_flops_proxy": 0.0,
        "param_count_total": int(model.param_count()),
        "active_params_per_call": active,
        "training_examples_total": int(result.get("examples_seen", 0)),
        "architecture": arch,
    }
    return model, result, arch, cost


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _eval_monolithic_direct(model, concepts, states, representation, device):
    target_device = torch.device(device)
    model.eval()
    per = {}
    correct = total = 0
    for spec in concepts:
        x = BM.encode_for_concept(states, spec, representation, target_device)
        ids = torch.full((len(states),), int(spec.index), dtype=torch.long,
                         device=target_device)
        with torch.inference_mode():
            prediction = model.predict_next(model(x, ids)).cpu().numpy()
        labels = apply_concept(spec, states)
        pred_target = prediction[:, int(spec.target_var)]
        acc = float(np.mean(pred_target == labels))
        per[spec.name] = {"target_accuracy_clean": acc, "concept_index": int(spec.index)}
        correct += int(np.sum(pred_target == labels))
        total += len(labels)
    return {"per_concept": per, "mean_target_accuracy_clean": correct / max(total, 1),
            "count": total}


def _eval_sequences_monolithic_direct(model, suite, concept_map, representation, device,
                                      target_vars=None):
    target_device = torch.device(device)
    started = time.perf_counter()
    states = np.asarray(suite.initial_states, dtype=np.int64).copy()
    trajectory = np.zeros((suite.count, suite.length + 1, N_VARIABLES), dtype=np.int64)
    trajectory[:, 0] = states
    for step in range(suite.length):
        concept_step = suite.concepts[:, step]
        x = BM.encode_per_sample(states, concept_step, concept_map, representation,
                                 target_device)
        ids = torch.from_numpy(concept_step).to(target_device, dtype=torch.long)
        with torch.inference_mode():
            output = model(x, ids)
            prediction = model.predict_next(output).cpu().numpy()
        for concept_index in np.unique(concept_step):
            rows = np.where(concept_step == int(concept_index))[0]
            target_var = (int(target_vars[int(concept_index)]) if target_vars is not None
                          else int(concept_map[int(concept_index)].target_var))
            states[rows, target_var] = prediction[rows, target_var]
        trajectory[:, step + 1] = states
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    latency = (time.perf_counter() - started) * 1000.0
    metrics = M22._sequence_metrics(trajectory, suite, target_vars)
    active = int(model.param_count())
    metrics.update({"latency_ms_total": latency,
                    "latency_ms_per_sequence": latency / max(suite.count, 1),
                    "latency_ms_per_step": latency / max(suite.count * suite.length, 1),
                    "mean_active_parameters_per_step": float(active),
                    "activated_parameter_work_per_sequence": float(active * suite.length),
                    "encoding_decoding_included_in_latency": True})
    return metrics


def _eval_sequences_hybrid_direct(hybrid, suite, concept_map, device, target_vars=None):
    return BM.evaluate_sequences_m23_hybrid(hybrid, suite, concept_map, device=device,
                                             target_vars=target_vars)


def _pool_support(train_states, splits):
    out = {}
    for name in BASE_EVAL_POOLS:
        out[name] = W23.state_support_summary(
            train_states, splits.evaluation_states()[name], seed=splits.dataset_seed)
    return out


def evaluate_mesh_outputs(
    models: Mapping[int, torch.nn.Module], concepts: Sequence[ConceptSpec],
    splits: W23.M23StateSplits, suites: Mapping[str, ConceptSequenceSuite],
    representation: str, *, device: str | torch.device = "cpu",
    train_states: np.ndarray | None = None,
) -> dict[str, Any]:
    pools = splits.evaluation_states()
    individual = {}
    for name in BASE_EVAL_POOLS:
        result = BM.evaluate_mesh_individual_m23(
            models, concepts, pools[name], representation, device=device)
        individual[name] = {"mean_accuracy": result["mean_target_accuracy_clean"],
                            "per_concept": result["per_concept"],
                            "count": result["count"]}
    role = BM.evaluate_mesh_individual_m23(
        models, concepts, pools["test_id"], representation, device=device,
        role_substitution=True)
    individual["role_substitution"] = {
        "mean_accuracy": role["mean_target_accuracy_clean"],
        "per_concept": role["per_concept"], "count": role["count"]}
    concept_map = {int(c.index): c for c in concepts}
    target_vars = {int(c.index): int(c.target_var) for c in concepts}
    seq_metrics = {}
    for name, suite in suites.items():
        seq_metrics[name] = BM.evaluate_sequences_m23_mesh(
            models, suite, concept_map, representation, device=device,
            target_vars=target_vars)
    return _summarize_outputs(individual, seq_metrics, splits, suites,
                              train_states if train_states is not None else splits.base.train,
                              "mesh", int(sum(m.param_count() for m in models.values())),
                              int(next(iter(models.values())).param_count()))


def evaluate_modular_outputs(
    model, concepts, splits, suites, representation, *, device="cpu",
    train_states: np.ndarray | None = None,
) -> dict[str, Any]:
    pools = splits.evaluation_states()
    individual = {}
    for name in BASE_EVAL_POOLS:
        result = BM.evaluate_modular_m23(model, concepts, pools[name], representation, device)
        individual[name] = {"mean_accuracy": result["mean_target_accuracy_clean"],
                            "per_concept": result["per_concept"],
                            "count": result["count"]}
    concept_map = {int(c.index): c for c in concepts}
    target_vars = {int(c.index): int(c.target_var) for c in concepts}
    seq_metrics = {}
    for name, suite in suites.items():
        seq_metrics[name] = BM.evaluate_sequences_m23_modular(
            model, suite, concept_map, representation, device=device,
            target_vars=target_vars)
    return _summarize_outputs(individual, seq_metrics, splits, suites,
                              train_states if train_states is not None else splits.base.train,
                              "modular", int(model.param_count()),
                              int(model.active_parameter_count_per_call()))


def evaluate_monolithic_outputs(
    model, concepts, splits, suites, representation, *, device="cpu",
    train_states: np.ndarray | None = None,
) -> dict[str, Any]:
    pools = splits.evaluation_states()
    individual = {}
    for name in BASE_EVAL_POOLS:
        result = _eval_monolithic_direct(model, concepts, pools[name], representation, device)
        individual[name] = {"mean_accuracy": result["mean_target_accuracy_clean"],
                            "per_concept": result["per_concept"],
                            "count": result["count"]}
    concept_map = {int(c.index): c for c in concepts}
    target_vars = {int(c.index): int(c.target_var) for c in concepts}
    seq_metrics = {}
    for name, suite in suites.items():
        seq_metrics[name] = _eval_sequences_monolithic_direct(
            model, suite, concept_map, representation, device=device,
            target_vars=target_vars)
    return _summarize_outputs(individual, seq_metrics, splits, suites,
                              train_states if train_states is not None else splits.base.train,
                              "monolithic", int(model.param_count()),
                              int(model.active_parameter_count_per_call()))


def evaluate_hybrid_outputs(
    hybrid, concepts, splits, suites, *, device="cpu",
    train_states: np.ndarray | None = None,
) -> dict[str, Any]:
    pools = splits.evaluation_states()
    individual = {}
    for name in BASE_EVAL_POOLS:
        result = BM.evaluate_mesh_hybrid_individual(hybrid, concepts, pools[name], device)
        individual[name] = {"mean_accuracy": result["mean_target_accuracy_clean"],
                            "per_concept": result["per_concept"],
                            "count": result["count"]}
    concept_map = {int(c.index): c for c in concepts}
    target_vars = {int(c.index): int(c.target_var) for c in concepts}
    seq_metrics = {}
    for name, suite in suites.items():
        seq_metrics[name] = _eval_sequences_hybrid_direct(
            hybrid, suite, concept_map, device=device, target_vars=target_vars)
    return _summarize_outputs(
        individual, seq_metrics, splits, suites,
        train_states if train_states is not None else splits.base.train,
        "shared_hybrid", int(hybrid.param_count_total()),
        int(hybrid.active_param_count_per_call()))


def _summarize_outputs(individual, seq_metrics, splits, suites, train_states,
                       kind, total_params, active_params):
    heldout_names = ("seq5_heldout", "seq10_heldout", "seq15_heldout",
                     "unseen_combinations", "unseen_initial_states")
    heldout_mean = float(np.mean([
        seq_metrics[name]["sequence_final_state_accuracy"] for name in heldout_names
        if name in seq_metrics]))
    return {
        "kind": kind, "individual": individual,
        "sequences": seq_metrics,
        "heldout_composition_mean": heldout_mean,
        "ood_initial_state_accuracy": seq_metrics.get("ood_initial_states", {}).get(
            "sequence_final_state_accuracy"),
        "seq5_accuracy": seq_metrics.get("seq5_heldout", {}).get(
            "sequence_final_state_accuracy"),
        "seq10_accuracy": seq_metrics.get("seq10_heldout", {}).get(
            "sequence_final_state_accuracy"),
        "seq15_accuracy": seq_metrics.get("seq15_heldout", {}).get(
            "sequence_final_state_accuracy"),
        "seq20_accuracy": seq_metrics.get("seq20_heldout", {}).get(
            "sequence_final_state_accuracy"),
        "seq1_accuracy": seq_metrics.get("seq1_heldout", {}).get(
            "sequence_final_state_accuracy"),
        "boundary_initial_state_accuracy": seq_metrics.get("boundary_initial_states", {}).get(
            "sequence_final_state_accuracy"),
        "structural_initial_state_accuracy": seq_metrics.get(
            "structural_initial_states", {}).get("sequence_final_state_accuracy"),
        "extrapolation_initial_state_accuracy": seq_metrics.get(
            "extrapolation_initial_states", {}).get("sequence_final_state_accuracy"),
        "individual_ood_accuracy": individual["ood_test"]["mean_accuracy"],
        "individual_boundary_accuracy": individual["boundary"]["mean_accuracy"],
        "individual_structural_accuracy": individual["structural"]["mean_accuracy"],
        "individual_extrapolation_accuracy": individual["extrapolation"]["mean_accuracy"],
        "individual_role_substitution_accuracy": individual.get(
            "role_substitution", {}).get("mean_accuracy"),
        "param_count_total": int(total_params),
        "active_params_per_call": int(active_params),
        "support_diagnostics": _pool_support(train_states, splits),
    }


def symbolic_outputs(concepts, splits, suites):
    concept_map = {int(c.index): c for c in concepts}
    target_vars = {int(c.index): int(c.target_var) for c in concepts}
    seq_metrics = {name: M22.evaluate_sequences_symbolic(suite, target_vars)
                   for name, suite in suites.items()}
    heldout_names = ("seq5_heldout", "seq10_heldout", "seq15_heldout",
                     "unseen_combinations", "unseen_initial_states")
    return {
        "kind": "symbolic_reference", "counted_as_learned": False,
        "sequences": seq_metrics,
        "heldout_composition_mean": float(np.mean([
            seq_metrics[name]["sequence_final_state_accuracy"] for name in heldout_names])),
        "ood_initial_state_accuracy": seq_metrics["ood_initial_states"][
            "sequence_final_state_accuracy"],
        "seq5_accuracy": seq_metrics["seq5_heldout"]["sequence_final_state_accuracy"],
        "seq10_accuracy": seq_metrics["seq10_heldout"]["sequence_final_state_accuracy"],
        "seq15_accuracy": seq_metrics["seq15_heldout"]["sequence_final_state_accuracy"],
        "seq20_accuracy": seq_metrics["seq20_heldout"]["sequence_final_state_accuracy"],
        "individual_test_id_accuracy": 1.0,
        "param_count_total": 0,
        "active_params_per_call": 0,
    }


def summarize_dev_accuracy(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "individual_id": metrics["individual"]["test_id"]["mean_accuracy"],
        "individual_ood": metrics["individual_ood_accuracy"],
        "individual_boundary": metrics["individual_boundary_accuracy"],
        "individual_structural": metrics["individual_structural_accuracy"],
        "individual_extrapolation": metrics["individual_extrapolation_accuracy"],
        "individual_role_substitution": metrics["individual_role_substitution_accuracy"],
        "heldout_composition_mean": metrics["heldout_composition_mean"],
        "ood_initial_state_accuracy": metrics["ood_initial_state_accuracy"],
        "seq1": metrics["seq1_accuracy"],
        "seq5": metrics["seq5_accuracy"],
        "seq10": metrics["seq10_accuracy"],
        "seq15": metrics["seq15_accuracy"],
        "seq20": metrics["seq20_accuracy"],
        "boundary_initial_state_accuracy": metrics["boundary_initial_state_accuracy"],
        "structural_initial_state_accuracy": metrics["structural_initial_state_accuracy"],
        "extrapolation_initial_state_accuracy": metrics[
            "extrapolation_initial_state_accuracy"],
    }


__all__ = [
    "BASE_EVAL_POOLS", "build_training_pool", "train_mesh_arm", "train_dense_arm",
    "mesh_total_params_for_arm", "build_modular_model_for_arm",
    "evaluate_mesh_outputs", "evaluate_modular_outputs", "evaluate_monolithic_outputs",
    "evaluate_hybrid_outputs", "symbolic_outputs", "summarize_dev_accuracy",
    "_base_train_spec", "_transfer_spec", "_dense_spec", "_array_fingerprint",
]
