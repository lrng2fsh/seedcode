"""M2.2 orchestration: development screening, frozen confirmation and artifacts."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from seedcode.core.runtime import get_device
from seedcode.meshconcept.experiments.benchmark import collect_environment
from seedcode.meshconcept.m21.common import (
    ResourceBudget, ResourceTracker, StageCache, build_evaluation_bundle,
    fingerprint_mapping, read_json, write_json,
)
from seedcode.meshconcept.m21.plots import bar_chart, line_chart
from seedcode.meshconcept.m22 import experiments as E
from seedcode.meshconcept.m22 import models as M
from seedcode.meshconcept.m22 import protocol as P
from seedcode.meshconcept.m22 import report as R
from seedcode.meshconcept.m22 import world as W

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_M22_PROTOCOL = ROOT / "configs" / "meshconcept" / "m22_protocol_v1.json"


def _printer(verbose: bool = True) -> Callable[[str], None]:
    if not verbose:
        return lambda message: None

    def printer(message: str) -> None:
        print(f"[mesh-m22] {message}", flush=True)

    return printer


def _cached(cache: StageCache, output_dir: Path, tracker: ResourceTracker, *,
            stage_name: str, file_name: str, key: str, fn: Callable[[], Any],
            progress: Callable[[str], None]) -> tuple[Any, bool]:
    relative = f"stages/{file_name}.json"
    if cache.is_complete(stage_name, relative, key):
        progress(f"stage {stage_name}: cached")
        return read_json(output_dir / relative), True
    progress(f"stage {stage_name}: running...")
    with tracker.stage(stage_name):
        result = fn()
    write_json(output_dir / relative, result)
    cache.mark(stage_name, relative, key)
    return result, False


# ---------------------------------------------------------------------------
# Development screening
# ---------------------------------------------------------------------------

def _dev_candidate_configs(smoke: bool) -> list[dict[str, Any]]:
    if smoke:
        return [{
            "hidden_dim": 16, "num_hidden_layers": 1, "activation": "relu",
            "learning_rate": 0.01, "batch_size": 32, "steps": 2, "eval_every": 2,
            "stop_on_mastery": False, "mastery_threshold": 0.99,
            "min_steps_before_mastery": 1}]
    return [
        {"hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
         "learning_rate": 0.01, "batch_size": 1024, "steps": 100, "eval_every": 20,
         "stop_on_mastery": True, "mastery_threshold": 0.99,
         "min_steps_before_mastery": 20},
        {"hidden_dim": 24, "num_hidden_layers": 2, "activation": "relu",
         "learning_rate": 0.01, "batch_size": 1024, "steps": 140, "eval_every": 20,
         "stop_on_mastery": True, "mastery_threshold": 0.99,
         "min_steps_before_mastery": 20},
        {"hidden_dim": 32, "num_hidden_layers": 2, "activation": "relu",
         "learning_rate": 0.005, "batch_size": 1024, "steps": 160, "eval_every": 20,
         "stop_on_mastery": True, "mastery_threshold": 0.99,
         "min_steps_before_mastery": 20},
    ]


def _train_dev_mesh(concepts, splits_dict, tables, config, *, seed, device, tracker
                    ) -> tuple[dict[int, Any], dict[int, dict[str, Any]]]:
    spec = M.M22TrainSpec(
        steps=int(config["steps"]), batch_size=int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]), eval_every=int(config["eval_every"]),
        stop_on_mastery=bool(config["stop_on_mastery"]),
        mastery_threshold=float(config["mastery_threshold"]),
        min_steps_before_mastery=int(config["min_steps_before_mastery"]))
    models, results = {}, {}
    model_config = {"hidden_dim": int(config["hidden_dim"]),
                    "num_hidden_layers": int(config["num_hidden_layers"]),
                    "activation": config["activation"]}
    for concept in concepts:
        model, result = M.train_mesh_concept(
            concept, splits_dict, tables, input_dim=W.STATE_DIM, observable_mask=None,
            model_config=model_config, spec=spec,
            seed=int(seed) * 1000 + 100 + int(concept.index), device=device, tracker=tracker)
        models[int(concept.index)] = model
        results[int(concept.index)] = result
    return models, results


def run_m22_development(
    output_dir: str | Path, *, device: str = "cpu", max_hours: float = 8.0,
    smoke: bool = False, force: bool = False, tracker: ResourceTracker | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    (output_dir / "stages").mkdir(parents=True, exist_ok=True)
    progress = progress or _printer()
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if tracker is None:
        state_path = output_dir / "stages" / "resource_state.json"
        if force and state_path.exists():
            state_path.unlink()
        tracker = ResourceTracker(ResourceBudget(max_hours=float(max_hours),
                                                 max_parameters_per_model=25000),
                                  target_device, state_path=state_path)
    cache = StageCache(output_dir, force=force)
    dev_seed = 20271231
    splits = W.make_state_splits(dev_seed)
    sd = E._split_dict(splits)
    base = W.base_concept_set(10)
    related = [__import__("dataclasses").replace(s, index=10 + i) for i, s in
               enumerate(W.related_concept_set(base))]
    tables = M.make_label_tables(base + related, sd, seed=dev_seed)
    candidates = _dev_candidate_configs(smoke)

    def screen_concepts() -> dict[str, Any]:
        results = []
        for index, config in enumerate(candidates):
            t0 = time.perf_counter()
            models, per_concept = _train_dev_mesh(
                base, sd, tables, config, seed=42, device=target_device, tracker=tracker)
            wall = time.perf_counter() - t0
            mean_test = float(np.mean([r["final_test_accuracy_clean"]
                                       for r in per_concept.values()]))
            mean_val = float(np.mean([r["final_val_accuracy_clean"]
                                      for r in per_concept.values()]))
            mastered = float(np.mean([r["mastered"] for r in per_concept.values()]))
            flops = float(sum(r["estimated_training_flops"] for r in per_concept.values()))
            results.append({
                "candidate_index": index, "config": config,
                "mean_test_accuracy_clean": mean_test,
                "mean_validation_accuracy_clean": mean_val,
                "mastered_fraction": mastered, "mean_estimated_flops": flops / len(base),
                "total_estimated_flops": flops, "wall_seconds": wall,
                "mean_steps": float(np.mean([r["steps"] for r in per_concept.values()])),
            })
        passing = [r for r in results if r["mastered_fraction"] >= 1.0
                   and r["mean_test_accuracy_clean"] >= 0.99]
        pool = passing or results
        selected = sorted(pool, key=lambda r: (r["total_estimated_flops"],
                                               -r["mean_test_accuracy_clean"]))[0]
        return {"candidates": results, "selected": selected,
                "selection_rule": "prefer candidates with all 10 dev concepts mastered "
                                  "(validation >=0.99) and mean test accuracy >=0.99; among "
                                  "them choose lowest total estimated FLOPs; otherwise highest "
                                  "test accuracy"}

    concept_screen, _ = _cached(
        cache, output_dir, tracker, stage_name="dev_concept_config_screening",
        file_name="dev_concept_config_screening",
        key=fingerprint_mapping({"stage": "dev_concept_screen", "smoke": smoke,
                                 "candidates": candidates, "dev_seed": dev_seed}),
        fn=screen_concepts, progress=progress)
    selected_config = dict(concept_screen["selected"]["config"])
    selected_models, selected_results = _train_dev_mesh(
        base, sd, tables, selected_config, seed=42, device=target_device, tracker=tracker)
    mesh_total_params = int(sum(r["param_count"] for r in selected_results.values()))

    def dense_dev_check() -> dict[str, Any]:
        tcfg = json.loads(json.dumps(P.DEFAULT_TRANSFER_CONFIG))
        dense_batch = int(tcfg["dense_batch_size"])
        steps = max(1, int(round(selected_config["steps"] * selected_config["batch_size"]
                                 * 10 / dense_batch)))
        entries = {}
        for kind in ("monolithic", "modular"):
            model, result, extra = E._train_dense_arm(
                kind, base, sd, tables, n_concepts=10, target_params=mesh_total_params,
                protocol={"concept_config": selected_config, "transfer_config": tcfg},
                seed=42, device=target_device, tracker=tracker, steps=steps,
                batch_size=dense_batch, learning_rate=float(tcfg["dense_learning_rate"]),
                eval_every=int(tcfg["dense_eval_every"]), stop_on_mastery=True)
            if kind == "monolithic":
                ev = M.evaluate_monolithic(model, base, splits.test, tables, "test",
                                           observable_mask=None, device=target_device)
            else:
                ev = M.evaluate_modular(model, base, splits.test, tables, "test",
                                        observable_mask=None, device=target_device)
            entries[kind] = {
                "steps": result["steps"], "mastered": result["mastered"],
                "test_accuracy_clean": ev["mean_target_accuracy_clean"],
                "wall_seconds": extra["wall_seconds"],
                "param_count_total": int(model.param_count()),
                "architecture": extra["architecture"],
            }
        return {"dense_matched_steps": steps, "dense_batch_size": dense_batch,
                "dense_learning_rate": tcfg["dense_learning_rate"],
                "dense_eval_every": tcfg["dense_eval_every"], "arms": entries}

    dense_check, _ = _cached(
        cache, output_dir, tracker, stage_name="dev_dense_baseline_check",
        file_name="dev_dense_baseline_check",
        key=fingerprint_mapping({"stage": "dev_dense_check", "smoke": smoke,
                                 "concept_config": selected_config,
                                 "mesh_total_params": mesh_total_params}),
        fn=dense_dev_check, progress=progress)

    def transfer_pilot() -> dict[str, Any]:
        tcfg = json.loads(json.dumps(P.DEFAULT_TRANSFER_CONFIG))
        family_to_base = {spec.family_key: i for i, spec in enumerate(base)}
        budgets = [2] if smoke else [40, 80]
        pilot_results = []
        for new_steps in budgets:
            tspec = M.M22TrainSpec(
                steps=int(new_steps), batch_size=int(tcfg["batch_size"]),
                learning_rate=float(tcfg["learning_rate"]),
                eval_every=max(1, min(5, int(new_steps))), stop_on_mastery=True,
                mastery_threshold=0.99, min_steps_before_mastery=min(5, int(new_steps)))
            entries = {}
            for variant in ("from_scratch", "related_weight_init", "unrelated_weight_init"):
                per = []
                for rel in related:
                    old_i = family_to_base[rel.family_key]
                    rel_i = (old_i + 3) % len(base)
                    init_state = None
                    if variant == "related_weight_init":
                        init_state = {k: v.detach().cpu().clone()
                                      for k, v in selected_models[old_i].state_dict().items()}
                    elif variant == "unrelated_weight_init":
                        init_state = {k: v.detach().cpu().clone()
                                      for k, v in selected_models[rel_i].state_dict().items()}
                    _, result = M.train_mesh_concept(
                        rel, sd, tables, input_dim=W.STATE_DIM, observable_mask=None,
                        model_config={"hidden_dim": selected_config["hidden_dim"],
                                      "num_hidden_layers": selected_config["num_hidden_layers"],
                                      "activation": selected_config["activation"]},
                        spec=tspec, seed=42 * 1000 + 500 + int(rel.index),
                        device=target_device, tracker=tracker, init_state=init_state)
                    per.append(result)
                steps_censored = [r["steps_to_mastery"] if r["steps_to_mastery"] is not None
                                  else r["planned_steps"] for r in per]
                examples_censored = [r["examples_to_mastery"] if r["examples_to_mastery"]
                                     is not None else r["examples_seen"] for r in per]
                entries[variant] = {
                    "mean_censored_steps": float(np.mean(steps_censored)),
                    "mean_censored_examples": float(np.mean(examples_censored)),
                    "mastered_fraction": float(np.mean([r["mastered"] for r in per])),
                    "mean_test_accuracy_clean": float(np.mean(
                        [r["final_test_accuracy_clean"] for r in per])),
                }
            scratch = entries["from_scratch"]["mean_censored_examples"]
            unrelated = entries["unrelated_weight_init"]["mean_censored_examples"]
            related_examples = entries["related_weight_init"]["mean_censored_examples"]
            entries["reduction_vs_random"] = 1.0 - related_examples / max(scratch, 1e-9)
            entries["reduction_vs_unrelated"] = 1.0 - related_examples / max(unrelated, 1e-9)
            pilot_results.append({"new_steps": int(new_steps), "variants": entries})
        qualifying = [p for p in pilot_results
                      if p["variants"]["reduction_vs_random"] >= 0.25
                      and p["variants"]["reduction_vs_unrelated"] >= 0.25]
        pool = qualifying or pilot_results
        selected_pilot = sorted(pool, key=lambda p: (
            p["new_steps"] if qualifying else -p["variants"]["reduction_vs_random"]))[0]
        return {
            "budgets_tested": budgets, "results": pilot_results,
            "selected_new_steps": int(selected_pilot["new_steps"]),
            "selection_rule": "smallest budget where related weight initialization reduces "
                              "censored examples to mastery by >=25% vs both random init and "
                              "unrelated-weight transfer; if none qualifies, largest reduction",
        }

    pilot, _ = _cached(
        cache, output_dir, tracker, stage_name="dev_transfer_pilot",
        file_name="dev_transfer_pilot",
        key=fingerprint_mapping({"stage": "dev_transfer", "smoke": smoke,
                                 "concept_config": selected_config,
                                 "budgets": [2] if smoke else [40, 80]}),
        fn=transfer_pilot, progress=progress)
    transfer_config = json.loads(json.dumps(P.DEFAULT_TRANSFER_CONFIG))
    transfer_config["new_steps"] = int(pilot["selected_new_steps"])
    transfer_config["dense_matched_steps"] = int(round(
        int(selected_config["steps"]) * int(selected_config["batch_size"]) * 10
        / int(transfer_config["dense_batch_size"])))
    if smoke:
        transfer_config.update({"batch_size": 32, "dense_batch_size": 16,
                                "dense_eval_every": 6, "new_steps": 2,
                                "dense_matched_steps": int(round(
                                    2 * 32 * 10 / 16))})
    selection = {
        "schema_version": "meshconcept-m22-development-selection-v1",
        "smoke": bool(smoke), "dev_dataset_seed": dev_seed,
        "concept_config": selected_config,
        "transfer_config": transfer_config,
        "mesh_total_params_dev": mesh_total_params,
        "concept_screening": concept_screen,
        "dense_baseline_dev_check": dense_check,
        "transfer_pilot": pilot,
    }
    write_json(output_dir / "development_selection.json", selection)
    return selection


# ---------------------------------------------------------------------------
# Confirmation stages
# ---------------------------------------------------------------------------

def run_m22_confirmation(
    output_dir: str | Path, *, protocol: Mapping[str, Any], device: str = "cpu",
    max_hours: float = 8.0, smoke: bool = False, force: bool = False,
    tracker: ResourceTracker | None = None, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    (output_dir / "stages").mkdir(parents=True, exist_ok=True)
    progress = progress or _printer()
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if tracker is None:
        state_path = output_dir / "stages" / "resource_state.json"
        if force and state_path.exists():
            state_path.unlink()
        tracker = ResourceTracker(ResourceBudget(max_hours=float(max_hours),
                                                 max_parameters_per_model=25000),
                                  target_device, state_path=state_path)
    cache = StageCache(output_dir, force=force)
    base_key = {"protocol_sha": protocol.get("protocol_sha256"), "smoke": bool(smoke)}
    stages: dict[str, Any] = {}
    stages["env_a"], _ = _cached(
        cache, output_dir, tracker, stage_name="m22_env_a", file_name="env_a",
        key=fingerprint_mapping({**base_key, "stage": "A"}),
        fn=lambda: E.run_env_a_reproduction(
            output_dir, protocol=protocol, device=target_device, tracker=tracker, smoke=smoke),
        progress=progress)
    # Environment B + C share in-memory models.
    b_rel, c_rel = "stages/env_b.json", "stages/env_c.json"
    b_key = fingerprint_mapping({**base_key, "stage": "B_C"})
    if cache.is_complete("m22_env_b", b_rel, b_key) and cache.is_complete(
            "m22_env_c", c_rel, b_key):
        progress("stage m22_env_b_c: cached")
        stages["env_b"] = read_json(output_dir / b_rel)
        stages["env_c"] = read_json(output_dir / c_rel)
    else:
        progress("stage m22_env_b_c: running...")
        with tracker.stage("m22_env_b_c"):
            bc = E.run_env_b_and_c(output_dir, protocol=protocol, device=target_device,
                                   tracker=tracker, smoke=smoke, progress=progress)
        stages["env_b"] = bc["env_b"]
        stages["env_c"] = bc["env_c"]
        write_json(output_dir / b_rel, bc["env_b"])
        write_json(output_dir / c_rel, bc["env_c"])
        cache.mark("m22_env_b", b_rel, b_key)
        cache.mark("m22_env_c", c_rel, b_key)
    stages["env_d"], _ = _cached(
        cache, output_dir, tracker, stage_name="m22_env_d", file_name="env_d",
        key=fingerprint_mapping({**base_key, "stage": "D"}),
        fn=lambda: E.run_env_d_continual(
            output_dir, protocol=protocol, device=target_device, tracker=tracker, smoke=smoke),
        progress=progress)
    stages["env_e"], _ = _cached(
        cache, output_dir, tracker, stage_name="m22_env_e", file_name="env_e",
        key=fingerprint_mapping({**base_key, "stage": "E"}),
        fn=lambda: E.run_env_e_complexity(
            output_dir, protocol=protocol, device=target_device, tracker=tracker, smoke=smoke),
        progress=progress)
    stages["env_f"], _ = _cached(
        cache, output_dir, tracker, stage_name="m22_env_f", file_name="env_f",
        key=fingerprint_mapping({**base_key, "stage": "F"}),
        fn=lambda: E.run_env_f_scaling(
            output_dir, protocol=protocol, device=target_device, tracker=tracker, smoke=smoke),
        progress=progress)
    return stages


# ---------------------------------------------------------------------------
# Artifact assembly
# ---------------------------------------------------------------------------

def _load_m22_stages(output_dir: Path) -> dict[str, Any]:
    names = ("env_a", "env_b", "env_c", "env_d", "env_e", "env_f")
    return {name: read_json(output_dir / "stages" / f"{name}.json")
            for name in names if (output_dir / "stages" / f"{name}.json").exists()}


def _baseline_comparison(protocol, stages, gate_results) -> dict[str, Any]:
    return {
        "schema_version": "meshconcept-m22-baseline-comparison-v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "gate_status": gate_results["gate_status"],
        "environment_b_efficiency": stages.get("env_b", {}).get("efficiency", {}).get(
            "aggregate"),
        "environment_b_transfer": gate_results["gates"]["gate_d_transfer"].get("variants"),
        "environment_c_composition": stages.get("env_c", {}).get("aggregate"),
        "environment_d_continual": stages.get("env_d", {}).get("aggregate"),
        "environment_e_complexity": {
            axis: payload.get("aggregate")
            for axis, payload in stages.get("env_e", {}).get("axes", {}).items()},
        "environment_f_scaling": stages.get("env_f", {}).get("aggregate"),
        "note": "Symbolic execution is a correctness reference only and is never counted as a "
                "learned baseline. Arms: A monolithic; B monolithic with replay; C conventional "
                "modular; D independent mesh from scratch; E mesh with frozen existing concepts; "
                "F mesh with transfer from related existing concepts (plus random/unrelated "
                "controls and exploratory shared-encoder/distillation variants).",
    }


def _build_plots(output_dir: Path, stages: Mapping[str, Any]) -> list[str]:
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    eff = stages.get("env_b", {}).get("efficiency", {}).get("aggregate", {})
    if eff:
        arms = ["mesh", "monolithic", "modular"]
        bar_chart(plots / "efficiency_accuracy.svg",
                  "M2.2 matched-budget accuracy", "accuracy", arms,
                  [("seq5/seq10 final state", [_m_or_none(eff, arm, "seq5_seq10_final_state_accuracy")
                                               for arm in arms]),
                   ("individual", [_m_or_none(eff, arm, "individual_mean_accuracy")
                                   for arm in arms])])
        files.append("efficiency_accuracy.svg")
        bar_chart(plots / "efficiency_flops.svg",
                  "M2.2 estimated training FLOPs", "FLOPs", arms,
                  [("estimated FLOPs", [_m_or_none(eff, arm, "estimated_training_flops")
                                        for arm in arms])])
        files.append("efficiency_flops.svg")
        bar_chart(plots / "efficiency_wall_seconds.svg",
                  "M2.2 measured training wall time", "seconds", arms,
                  [("wall seconds", [_m_or_none(eff, arm, "train_seconds") for arm in arms])])
        files.append("efficiency_wall_seconds.svg")
    gate_d = stages.get("_gates", {}).get("gates", {}).get("gate_d_transfer", {})
    if gate_d.get("variants"):
        variants = list(gate_d["variants"])
        bar_chart(plots / "transfer_censored_steps.svg",
                  "M2.2 transfer: censored steps to mastery", "steps", variants,
                  [("steps", [_mean_of(gate_d["variants"][v].get("mean_censored_steps"))
                              for v in variants])])
        files.append("transfer_censored_steps.svg")
    env_d = stages.get("env_d", {}).get("aggregate", {})
    if env_d:
        arms = ["mesh_frozen", "monolithic_sequential", "monolithic_replay",
                "modular_sequential", "modular_replay"]
        bar_chart(plots / "continual_retention.svg",
                  "M2.2 continual: old accuracy after stage 3 and mixed sequence accuracy",
                  "accuracy", arms,
                  [("old after s3", [_mean_of(env_d.get(a, {}).get("stage1_old_after_stage3"))
                                     for a in arms]),
                   ("mixed s3", [_mean_of(env_d.get(a, {}).get(
                       "mixed_stage3_final_state_accuracy")) for a in arms])])
        files.append("continual_retention.svg")
    env_f = stages.get("env_f", {}).get("aggregate", {})
    if env_f:
        counts = sorted(env_f, key=lambda x: int(x))
        line_chart(plots / "scaling_latency.svg",
                   "M2.2 scaling: fixed 5-transition sequence latency vs concept count",
                   "concept count", "latency ms/sequence",
                   [("latency", [int(c) for c in counts],
                     [_mean_of(env_f[c].get("fixed_seq5_latency_ms_per_sequence"))
                      for c in counts])])
        files.append("scaling_latency.svg")
        line_chart(plots / "scaling_active_params.svg",
                   "M2.2 scaling: active parameters per step (fixed 5-transition sequence)",
                   "concept count", "active params",
                   [("active params", [int(c) for c in counts],
                     [_mean_of(env_f[c].get("fixed_seq5_active_params_per_step"))
                      for c in counts])])
        files.append("scaling_active_params.svg")
    return files


def _mean_of(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        return entry.get("mean")
    return entry if isinstance(entry, (int, float)) else None


def _m_or_none(mapping: Mapping[str, Any], arm: str, key: str) -> float | None:
    entry = mapping.get(arm, {}).get(key)
    if isinstance(entry, Mapping):
        return entry.get("mean")
    return entry


def assemble_m22_artifacts(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    tracker: ResourceTracker, device: str | torch.device = "cpu", smoke: bool = False,
    protocol_compliant: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    stages = _load_m22_stages(output_dir)
    target_device = torch.device(device)
    resources = tracker.summary()
    write_json(output_dir / "stages" / "resource_state.json", resources)
    write_json(output_dir / "resource_usage.json", resources)
    environment = collect_environment(target_device)
    environment["resources"] = resources
    environment["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    environment["smoke"] = bool(smoke)
    write_json(output_dir / "environment.json", environment)
    write_json(output_dir / "protocol.json", dict(protocol))
    gate_results = R.evaluate_m22_gates(protocol, {**stages, "smoke": bool(smoke)})
    if smoke:
        gate_results["computed_decision"] = gate_results.get("decision")
        gate_results["decision"] = "SMOKE_ONLY"
        gate_results["recommendation"] = "SMOKE_ONLY"
        gate_results["reasons"] = [
            "Smoke mode with minimal compute: exercises all experimental paths only and is "
            "not a research result.", *gate_results.get("reasons", [])]
    gate_results["formal_protocol_run"] = bool(protocol_compliant and not smoke)
    gate_results["protocol_id"] = protocol.get("protocol_id")
    gate_results["protocol_sha256"] = protocol.get("protocol_sha256")
    gate_results["seeds"] = protocol.get("seeds")
    gate_results["confirmation_dataset_seeds"] = protocol.get("confirmation_dataset_seeds")
    stages["_gates"] = gate_results
    statistical = R.build_statistical_analysis(stages, gate_results)
    failed = R.build_failed_experiments(stages, gate_results)
    stages["resource_usage"] = resources
    stages["failed_experiments"] = failed
    curves = R.build_learning_curves(stages)
    plots = _build_plots(output_dir, stages)
    baseline = _baseline_comparison(protocol, stages, gate_results)
    dataset_manifest = {
        "schema_version": "meshconcept-m22-dataset-manifest-v1",
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "protocol_fingerprints": protocol.get("fingerprints"),
        "development_dataset_seed": protocol.get("dev_dataset_seed"),
        "confirmation_dataset_seeds": protocol.get("confirmation_dataset_seeds"),
        "evaluation_independence": "Development (screening) and confirmation use disjoint "
                                   "dataset seeds. Within every environment, training/"
                                   "validation/test/OOD suites are generated separately and "
                                   "test sets are never used for mastery, early stopping or "
                                   "checkpoint selection. Held-out composition suites are "
                                   "generated per confirmation dataset seed.",
        "stage_dataset_pairs": {
            "env_a": stages.get("env_a", {}).get("pairs"),
            "env_b": stages.get("env_b", {}).get("dataset_pairs"),
            "env_c": stages.get("env_c", {}).get("dataset_pairs"),
            "env_d": stages.get("env_d", {}).get("dataset_pairs"),
            "env_e": stages.get("env_e", {}).get("dataset_pairs"),
            "env_f": stages.get("env_f", {}).get("dataset_pairs"),
        },
        "concept_catalog_100": protocol.get("fingerprints", {}).get("selection", {}).get(
            "catalog_100"),
        "plots": plots,
    }
    write_json(output_dir / "dataset_manifest.json", dataset_manifest)
    artifacts = {
        "env_a_reproduction.json": stages.get("env_a", {}),
        "env_b_efficiency_transfer.json": stages.get("env_b", {}),
        "env_c_composition.json": stages.get("env_c", {}),
        "env_d_continual.json": stages.get("env_d", {}),
        "env_e_complexity.json": stages.get("env_e", {}),
        "env_f_scaling.json": stages.get("env_f", {}),
        "baseline_comparison.json": baseline,
        "statistical_analysis.json": statistical,
        "failed_experiments.json": failed,
        "learning_curves.json": curves,
        "confirmation_results.json": gate_results,
    }
    for name, payload in artifacts.items():
        write_json(output_dir / name, payload)
    R.write_m22_results_csv(output_dir / "results.csv", stages)
    report = R.render_m22_report(protocol, stages, gate_results, environment,
                                 dataset_manifest)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "decision": gate_results["decision"],
        "formal_protocol_run": gate_results["formal_protocol_run"],
        "protocol_sha256": protocol.get("protocol_sha256"),
        "reasons": gate_results.get("reasons", []),
        "gate_status": gate_results.get("gate_status"),
        "report": str(output_dir / "report.md"),
        "resource_totals": resources.get("totals"),
        "artifacts": sorted([*artifacts.keys(), "protocol.json", "environment.json",
                             "dataset_manifest.json", "resource_usage.json", "results.csv",
                             "report.md"]),
    }


def _smoke_protocol() -> dict[str, Any]:
    concept = json.loads(json.dumps(P.DEFAULT_M22_CONCEPT_CONFIG))
    concept.update({"hidden_dim": 16, "num_hidden_layers": 1, "steps": 2,
                    "eval_every": 2, "batch_size": 32, "learning_rate": 0.01,
                    "stop_on_mastery": False, "min_steps_before_mastery": 1})
    transfer = json.loads(json.dumps(P.DEFAULT_TRANSFER_CONFIG))
    transfer.update({"new_steps": 2, "batch_size": 32, "dense_batch_size": 16,
                     "dense_matched_steps": 12, "dense_eval_every": 6})
    protocol = P.create_m22_protocol(concept_config=concept, transfer_config=transfer,
                                     seeds=(42,),
                                     confirmation_dataset_seeds=(20280101, 20280111),
                                     thresholds={"gate_f_scalability": {
                                         **P.DEFAULT_M22_THRESHOLDS["gate_f_scalability"],
                                         "required_concept_counts": [10, 25]}},
                                     resource_budget={"max_hours": 1.0})
    return protocol.to_dict()


def run_research_m22(
    output_dir: str | Path = "outputs/meshconcept/m22", *, device: str = "cpu",
    max_hours: float = 8.0, protocol_path: str | Path = DEFAULT_M22_PROTOCOL,
    stage: str = "all", smoke: bool = False, force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress = _printer(verbose)
    if max_hours > 8.0:
        raise ValueError("M2.2 aggregate GPU budget may not exceed 8 hours without approval")
    target_device = get_device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    state_path = output_dir / "stages" / "resource_state.json"
    if force and state_path.exists():
        state_path.unlink()
    protocol: dict[str, Any] | None = None
    protocol_compliant = False
    if smoke:
        protocol = _smoke_protocol()
        protocol_compliant = False
    else:
        protocol_path = Path(protocol_path)
        if protocol_path.exists():
            loaded = P.load_m22_protocol(protocol_path)
            P.verify_m22_fingerprints(loaded)
            protocol = loaded.to_dict()
            protocol_compliant = True
            progress(f"loaded frozen protocol {loaded.protocol_sha256}")
        elif stage in ("all", "confirmation"):
            raise FileNotFoundError(
                f"frozen M2.2 protocol not found: {protocol_path}. Run the development stage "
                "and commit the frozen protocol before formal confirmation.")
    budget = min(float(max_hours), float(protocol["resource_budget"]["max_hours"])) \
        if protocol is not None else float(max_hours)
    tracker = ResourceTracker(ResourceBudget(max_hours=budget, max_parameters_per_model=25000),
                              target_device, state_path=state_path)
    selection = None
    if stage in ("development", "all"):
        selection = run_m22_development(
            output_dir, device=str(target_device), max_hours=budget, smoke=smoke,
            force=force, tracker=tracker, progress=progress)
    if stage == "development":
        return {"output_dir": str(output_dir), "stage": "development",
                "selection_file": str(output_dir / "development_selection.json"),
                "selection": selection,
                "resource_totals": tracker.summary().get("totals")}
    if protocol is None:
        raise FileNotFoundError("frozen protocol required for confirmation")
    if not smoke and selection is not None:
        mismatches = []
        if fingerprint_mapping(selection["concept_config"]) != fingerprint_mapping(
                protocol["concept_config"]):
            mismatches.append("concept_config")
        if fingerprint_mapping(selection["transfer_config"]) != fingerprint_mapping(
                protocol["transfer_config"]):
            mismatches.append("transfer_config")
        if mismatches:
            raise RuntimeError(
                "development screening selections differ from the frozen protocol in "
                + ", ".join(mismatches) + "; freeze a new protocol from the recorded selection "
                "or remove --force to reuse the frozen selections.")
    stages = run_m22_confirmation(
        output_dir, protocol=protocol, device=str(target_device), max_hours=budget,
        smoke=smoke, force=force, tracker=tracker, progress=progress)
    if stage in ("all", "confirmation"):
        return assemble_m22_artifacts(
            output_dir, protocol=protocol, tracker=tracker, device=target_device,
            smoke=smoke, protocol_compliant=protocol_compliant)
    return {"output_dir": str(output_dir), "stage": stage,
            "stages": list(stages), "resource_totals": tracker.summary().get("totals")}
