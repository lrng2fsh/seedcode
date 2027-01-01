"""M2.2 gate evaluation, statistical analysis, CSV and final report rendering."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _get(mapping: Any, *keys: str, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def _m(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        return entry.get("mean")
    return entry if isinstance(entry, (int, float)) and not isinstance(entry, bool) else None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        if digits == 0:
            return f"{value:,.0f}"
        return f"{value:.{digits}f}"
    return str(value)


def _ms(entry: Any, digits: int = 4) -> str:
    if isinstance(entry, Mapping):
        mean, std = entry.get("mean"), entry.get("std")
        if mean is None:
            return "n/a"
        return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}" if std is not None else _fmt(mean, digits)
    return _fmt(entry, digits)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _mean_std_ci(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95_halfwidth": None}
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    half = float(1.96 * std / math.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean, "std": std, "ci95_halfwidth": half,
            "ci95": [mean - half, mean + half], "values": clean}


def _censored_variant_stats(transfer_runs: Sequence[Mapping[str, Any]], variant: str
                            ) -> dict[str, Any]:
    """Per-run censored steps/examples/FLOPs to mastery for one transfer variant."""
    per_run: list[dict[str, Any]] = []
    for run in transfer_runs:
        per_concept = _get(run, "variants", variant, "per_concept", default={}) or {}
        entries = list(per_concept.values())
        if not entries:
            continue
        steps, examples, flops = [], [], []
        accuracies = []
        for entry in entries:
            steps.append(float(entry["steps_to_mastery"] if entry.get("steps_to_mastery")
                               is not None else entry["planned_steps"]))
            examples.append(float(entry["examples_to_mastery"] if entry.get("examples_to_mastery")
                                  is not None else entry["examples_seen"]))
            flops.append(float(entry["flops_to_mastery"] if entry.get("flops_to_mastery")
                               is not None else entry["estimated_training_flops"]))
            accuracies.append(float(entry["final_test_accuracy_clean"]))
        per_run.append({
            "dataset_seed": run["dataset_seed"], "model_seed": run["model_seed"],
            "mean_censored_steps": float(np.mean(steps)),
            "mean_censored_examples": float(np.mean(examples)),
            "mean_censored_flops": float(np.mean(flops)),
            "mastered_fraction": float(np.mean([
                bool(e.get("mastered")) for e in entries])),
            "mean_test_accuracy": float(np.mean(accuracies)),
        })
    return {
        "per_run": per_run,
        "mean_censored_steps": _mean_std_ci([r["mean_censored_steps"] for r in per_run]),
        "mean_censored_examples": _mean_std_ci([r["mean_censored_examples"] for r in per_run]),
        "mean_censored_flops": _mean_std_ci([r["mean_censored_flops"] for r in per_run]),
        "mastered_fraction": _mean_std_ci([r["mastered_fraction"] for r in per_run]),
        "mean_test_accuracy": _mean_std_ci([r["mean_test_accuracy"] for r in per_run]),
    }


def evaluate_m22_gates(protocol: Mapping[str, Any], stages: Mapping[str, Any]) -> dict[str, Any]:
    thr = protocol["thresholds"]
    env_a = stages.get("env_a") or {}
    env_b = stages.get("env_b") or {}
    env_c = stages.get("env_c") or {}
    env_d = stages.get("env_d") or {}
    env_e = stages.get("env_e") or {}
    env_f = stages.get("env_f") or {}
    # ------------------------------------------------------------ Gate A
    cfg_a = thr["gate_a_reproduction"]
    agg_a = env_a.get("aggregate", {})
    def a_mean(arm: str, key: str) -> float | None:
        return _m(_get(agg_a, arm, key))
    mesh_a = a_mean("mesh", "seq5_seq10_final_state_accuracy")
    mono_a = a_mean("monolithic_matched_examples", "seq5_seq10_final_state_accuracy")
    mod_a = a_mean("modular_matched_examples", "seq5_seq10_final_state_accuracy")
    mono_ratio = a_mean("monolithic_matched_examples", "flops_ratio_vs_mesh")
    mod_ratio = a_mean("modular_matched_examples", "flops_ratio_vs_mesh")
    tol = float(cfg_a["flops_ratio_relative_tolerance"])
    checks_a = {
        "mesh_reproduction_min": {
            "threshold": cfg_a["mesh_seq5_seq10_final_state_min"], "observed": mesh_a,
            "satisfied": bool(mesh_a is not None
                              and mesh_a >= cfg_a["mesh_seq5_seq10_final_state_min"])},
        "monolithic_reproduction_min": {
            "threshold": cfg_a["matched_baseline_seq5_seq10_final_state_min"],
            "observed": mono_a,
            "satisfied": bool(mono_a is not None and mono_a >=
                              cfg_a["matched_baseline_seq5_seq10_final_state_min"])},
        "modular_reproduction_min": {
            "threshold": cfg_a["matched_baseline_seq5_seq10_final_state_min"],
            "observed": mod_a,
            "satisfied": bool(mod_a is not None and mod_a >=
                              cfg_a["matched_baseline_seq5_seq10_final_state_min"])},
        "mesh_vs_m21_reference": {
            "threshold": cfg_a["reproduction_accuracy_tolerance"],
            "observed_abs_difference": (abs(mesh_a - cfg_a["m21_reference_mesh_seq5_seq10"])
                                        if mesh_a is not None else None),
            "satisfied": bool(mesh_a is not None and abs(
                mesh_a - cfg_a["m21_reference_mesh_seq5_seq10"])
                <= cfg_a["reproduction_accuracy_tolerance"])},
        "monolithic_flops_ratio_matches_m21": {
            "reference": cfg_a["m21_reference_monolithic_flops_ratio"],
            "observed": mono_ratio,
            "satisfied": bool(mono_ratio is not None and abs(
                mono_ratio - cfg_a["m21_reference_monolithic_flops_ratio"])
                <= tol * cfg_a["m21_reference_monolithic_flops_ratio"])},
        "modular_flops_ratio_matches_m21": {
            "reference": cfg_a["m21_reference_modular_flops_ratio"],
            "observed": mod_ratio,
            "satisfied": bool(mod_ratio is not None and abs(
                mod_ratio - cfg_a["m21_reference_modular_flops_ratio"])
                <= tol * cfg_a["m21_reference_modular_flops_ratio"])},
    }
    gate_a = {"checks": checks_a, "satisfied": all(c["satisfied"] for c in checks_a.values()),
              "runs": len(env_a.get("runs", []))}

    # ------------------------------------------------------------ Gate B
    cfg_b = thr["gate_b_efficiency"]
    eff = _get(env_b, "efficiency", "aggregate", default={}) or {}
    eff_runs = _get(env_b, "efficiency", "runs", default=[]) or []
    mesh_seq = _m(_get(eff, "mesh", "seq5_seq10_final_state_accuracy"))
    mod_seq = _m(_get(eff, "modular", "seq5_seq10_final_state_accuracy"))
    mono_seq = _m(_get(eff, "monolithic", "seq5_seq10_final_state_accuracy"))
    mesh_flops = _m(_get(eff, "mesh", "estimated_training_flops"))
    mod_flops = _m(_get(eff, "modular", "estimated_training_flops"))
    mono_flops = _m(_get(eff, "monolithic", "estimated_training_flops"))
    flops_ratio = (mod_flops / mesh_flops if mod_flops and mesh_flops else None)
    mono_flops_ratio = (mono_flops / mesh_flops if mono_flops and mesh_flops else None)
    mesh_wall = _m(_get(eff, "mesh", "train_seconds"))
    mod_wall = _m(_get(eff, "modular", "train_seconds"))
    wall_ratio = (mod_wall / mesh_wall if mod_wall and mesh_wall else None)
    mesh_mastery = _m(_get(eff, "mesh", "mastery_flops"))
    mod_mastery = _m(_get(eff, "modular", "mastery_flops"))
    mastery_ratio = (mod_mastery / mesh_mastery if mod_mastery and mesh_mastery else None)
    accuracy_ok_b = bool(mesh_seq is not None and mod_seq is not None
                         and mesh_seq >= mod_seq - cfg_b["max_accuracy_regression"])
    paired_b = []
    for run in eff_runs:
        r_mesh = run["mesh"]
        r_mod = run["dense"]["modular"]
        ratio = (r_mod["training"]["estimated_training_flops"]
                 / max(r_mesh["training"]["estimated_training_flops"], 1e-9))
        wall = (r_mod["wall_seconds"] / max(r_mesh["training"]["train_seconds"], 1e-9))
        acc_ok = (r_mesh["seq5_seq10_final_state_accuracy"]
                  >= r_mod["seq5_seq10_final_state_accuracy"]
                  - cfg_b["max_accuracy_regression"])
        paired_b.append({
            "dataset_seed": run["dataset_seed"], "model_seed": run["model_seed"],
            "flops_ratio_modular_over_mesh": float(ratio),
            "wall_ratio_modular_over_mesh": float(wall),
            "accuracy_ok": bool(acc_ok),
            "efficiency_ok": bool(ratio >= cfg_b["flops_reduction_vs_strongest_modular_min"]
                                  and wall >= cfg_b["min_wall_clock_efficiency_ratio"]
                                  and acc_ok)})
    paired_fraction = (sum(1 for r in paired_b if r["efficiency_ok"]) / len(paired_b)
                       if paired_b else 0.0)
    dataset_consistency = True
    per_dataset_b: dict[str, Any] = {}
    for ds in sorted({r["dataset_seed"] for r in paired_b}):
        subset = [r for r in paired_b if r["dataset_seed"] == ds]
        per_dataset_b[str(ds)] = {
            "mean_flops_ratio": float(np.mean([r["flops_ratio_modular_over_mesh"] for r in subset])),
            "mean_wall_ratio": float(np.mean([r["wall_ratio_modular_over_mesh"] for r in subset])),
            "mean_accuracy_ok": float(np.mean([r["accuracy_ok"] for r in subset])),
        }
        if not (per_dataset_b[str(ds)]["mean_flops_ratio"]
                >= cfg_b["flops_reduction_vs_strongest_modular_min"]
                and per_dataset_b[str(ds)]["mean_wall_ratio"]
                >= cfg_b["min_wall_clock_efficiency_ratio"]
                and per_dataset_b[str(ds)]["mean_accuracy_ok"] == 1.0):
            dataset_consistency = False
    checks_b = {
        "flops_reduction_vs_modular": {
            "condition": "matched_example_training_budget",
            "threshold_min_ratio": cfg_b["flops_reduction_vs_strongest_modular_min"],
            "observed_modular_over_mesh": flops_ratio,
            "secondary_compute_to_mastery_flops_ratio": mastery_ratio,
            "monolithic_over_mesh": mono_flops_ratio,
            "satisfied": bool(flops_ratio is not None
                              and flops_ratio >= cfg_b["flops_reduction_vs_strongest_modular_min"])},
        "positive_wall_clock_efficiency": {
            "threshold_min_ratio": cfg_b["min_wall_clock_efficiency_ratio"],
            "observed_modular_over_mesh": wall_ratio,
            "satisfied": bool(wall_ratio is not None
                              and wall_ratio >= cfg_b["min_wall_clock_efficiency_ratio"])},
        "no_material_accuracy_regression": {
            "max_regression": cfg_b["max_accuracy_regression"],
            "mesh_accuracy": mesh_seq, "modular_accuracy": mod_seq,
            "monolithic_accuracy": mono_seq, "satisfied": accuracy_ok_b},
        "paired_seed_consistency": {
            "min_fraction": cfg_b["min_paired_seed_fraction"],
            "observed_fraction": paired_fraction,
            "satisfied": bool(paired_fraction >= cfg_b["min_paired_seed_fraction"])},
        "independent_dataset_consistency": {
            "per_dataset": per_dataset_b, "satisfied": bool(dataset_consistency)},
    }
    gate_b = {
        "checks": checks_b,
        "satisfied": all(c["satisfied"] for c in checks_b.values()),
        "paired_runs": paired_b,
        "matched_flops_controls": {
            "mesh_accuracy": mesh_seq,
            "monolithic_matched_flops_accuracy": _m(_get(
                eff, "monolithic_matched_flops", "individual_mean_accuracy")),
            "modular_matched_flops_accuracy": _m(_get(
                eff, "modular_matched_flops", "individual_mean_accuracy")),
            "note": "Matched-FLOPs controls train dense baselines from scratch for the same "
                    "estimated FLOPs as mesh; their accuracy is reported for the matched-FLOPs "
                    "condition, not used for the matched-examples efficiency gate above.",
        },
    }

    # ------------------------------------------------------------ Gate C
    cfg_c = thr["gate_c_continual"]
    agg_d = env_d.get("aggregate", {})
    mesh_d = agg_d.get("mesh_frozen", {})
    new_acc = _m(mesh_d.get("stage3_new_accuracy"))
    degradation = _m(mesh_d.get("old_accuracy_degradation"))
    mixed3 = _m(mesh_d.get("mixed_stage3_final_state_accuracy"))
    mesh_cum = _m(mesh_d.get("cumulative_flops"))
    replay_candidates = {
        arm: _m(_get(agg_d, arm, "cumulative_flops"))
        for arm in ("monolithic_replay", "modular_replay")}
    valid_replays = {k: v for k, v in replay_candidates.items() if v is not None}
    best_replay_arm = min(valid_replays, key=valid_replays.get) if valid_replays else None
    best_replay_flops = valid_replays.get(best_replay_arm) if best_replay_arm else None
    cum_ratio = (mesh_cum / best_replay_flops if mesh_cum and best_replay_flops else None)
    frozen_unchanged = all(
        bool(_get(run, "arms", arm, "old_checkpoints_unchanged", default=False))
        for run in env_d.get("runs", []) for arm in ("mesh_frozen",))
    checks_c = {
        "new_concept_accuracy": {
            "threshold": cfg_c["new_concept_accuracy_min"], "observed": new_acc,
            "satisfied": bool(new_acc is not None
                              and new_acc >= cfg_c["new_concept_accuracy_min"])},
        "old_accuracy_degradation": {
            "threshold_max": cfg_c["max_old_accuracy_degradation"], "observed": degradation,
            "satisfied": bool(degradation is not None
                              and degradation <= cfg_c["max_old_accuracy_degradation"])},
        "mixed_old_new_sequence_accuracy": {
            "threshold": cfg_c["mixed_old_new_sequence_accuracy_min"], "observed": mixed3,
            "satisfied": bool(mixed3 is not None
                              and mixed3 >= cfg_c["mixed_old_new_sequence_accuracy_min"])},
        "old_checkpoints_unchanged": {
            "observed": frozen_unchanged, "satisfied": bool(frozen_unchanged)},
        "cumulative_flops_vs_replay": {
            "threshold_max_ratio": cfg_c["cumulative_flops_vs_best_replay_max_ratio"],
            "observed_ratio": cum_ratio, "comparator": best_replay_arm,
            "mesh_cumulative_flops": mesh_cum, "replay_cumulative_flops": best_replay_flops,
            "satisfied": bool(cum_ratio is not None
                              and cum_ratio <= cfg_c["cumulative_flops_vs_best_replay_max_ratio"])},
    }
    gate_c = {"checks": checks_c, "satisfied": all(c["satisfied"] for c in checks_c.values())}

    # ------------------------------------------------------------ Gate D
    cfg_d = thr["gate_d_transfer"]
    transfer_runs = _get(env_b, "transfer", "runs", default=[]) or []
    variants = {}
    for variant in ("from_scratch", "related_weight_init", "unrelated_weight_init",
                    "distillation", "distillation_unrelated"):
        variants[variant] = _censored_variant_stats(transfer_runs, variant)
    # Old-knowledge preservation.
    old_retention_ok = all(
        bool(_get(run, "old_retention", "old_checkpoints_unchanged", default=False))
        and float(_get(run, "old_retention", "max_degradation", default=1.0)) <= 0.0
        for run in transfer_runs)

    def mechanism_check(mechanism: str, random_control: str, unrelated_control: str) -> dict[str, Any]:
        mech = variants[mechanism]["mean_censored_examples"]["mean"]
        rand = variants[random_control]["mean_censored_examples"]["mean"]
        unrel = variants[unrelated_control]["mean_censored_examples"]["mean"]
        mech_flops = variants[mechanism]["mean_censored_flops"]["mean"]
        rand_flops = variants[random_control]["mean_censored_flops"]["mean"]
        # per-run paired reduction fraction
        mech_runs = {(r["dataset_seed"], r["model_seed"]): r for r in
                     variants[mechanism]["per_run"]}
        rand_runs = {(r["dataset_seed"], r["model_seed"]): r for r in
                     variants[random_control]["per_run"]}
        unrel_runs = {(r["dataset_seed"], r["model_seed"]): r for r in
                      variants[unrelated_control]["per_run"]}
        paired = []
        for key in sorted(set(mech_runs) & set(rand_runs) & set(unrel_runs)):
            m_red = 1.0 - mech_runs[key]["mean_censored_examples"] / max(
                rand_runs[key]["mean_censored_examples"], 1e-9)
            u_red = 1.0 - mech_runs[key]["mean_censored_examples"] / max(
                unrel_runs[key]["mean_censored_examples"], 1e-9)
            paired.append({"dataset_seed": key[0], "model_seed": key[1],
                           "reduction_vs_random": float(m_red),
                           "reduction_vs_unrelated": float(u_red)})
        min_red = float(cfg_d["min_examples_or_flops_reduction"])
        positive_fraction = (sum(1 for p in paired if p["reduction_vs_random"] >= min_red
                                 and p["reduction_vs_unrelated"] >= min_red)
                             / len(paired)) if paired else 0.0
        reduction_random = (1.0 - mech / rand) if mech is not None and rand else None
        reduction_unrelated = (1.0 - mech / unrel) if mech is not None and unrel else None
        flops_reduction_random = (1.0 - mech_flops / rand_flops
                                  if mech_flops is not None and rand_flops else None)
        satisfied = bool(
            reduction_random is not None and reduction_unrelated is not None
            and (reduction_random >= min_red or (flops_reduction_random or 0) >= min_red)
            and reduction_unrelated >= min_red
            and positive_fraction >= cfg_d["min_paired_seed_fraction"]
            and old_retention_ok)
        return {
            "mechanism": mechanism,
            "random_control": random_control,
            "unrelated_control": unrelated_control,
            "mean_censored_examples": {k: variants[k]["mean_censored_examples"]["mean"]
                                       for k in (mechanism, random_control, unrelated_control)},
            "mean_censored_steps": {k: variants[k]["mean_censored_steps"]["mean"]
                                    for k in (mechanism, random_control, unrelated_control)},
            "mean_censored_flops": {k: variants[k]["mean_censored_flops"]["mean"]
                                    for k in (mechanism, random_control, unrelated_control)},
            "mean_test_accuracy": {k: variants[k]["mean_test_accuracy"]["mean"]
                                   for k in (mechanism, random_control, unrelated_control)},
            "mastered_fraction": {k: variants[k]["mastered_fraction"]["mean"]
                                  for k in (mechanism, random_control, unrelated_control)},
            "reduction_examples_vs_random": reduction_random,
            "reduction_examples_vs_unrelated": reduction_unrelated,
            "reduction_flops_vs_random": flops_reduction_random,
            "min_required_reduction": min_red,
            "paired_runs": paired,
            "positive_paired_fraction": positive_fraction,
            "min_positive_fraction": cfg_d["min_paired_seed_fraction"],
            "old_knowledge_preserved": bool(old_retention_ok),
            "satisfied": satisfied,
        }

    weight_init_d = mechanism_check("related_weight_init", "from_scratch",
                                    "unrelated_weight_init")
    distillation_d = mechanism_check("distillation", "from_scratch",
                                     "distillation_unrelated")
    gate_d_satisfied = bool(weight_init_d["satisfied"] or distillation_d["satisfied"])
    shared_d = _get(env_b, "transfer", "shared_encoder", default=None)
    # Shared encoder summary across runs.
    shared_new_acc = _mean_std_ci([_get(r, "shared_encoder", "new_concepts_accuracy")
                                   for r in transfer_runs])
    shared_old_deg = _mean_std_ci([
        max(0.0, (_get(r, "shared_encoder", "old_concepts_accuracy_before") or 0.0)
            - (_get(r, "shared_encoder", "old_concepts_accuracy_after") or 0.0))
        for r in transfer_runs])
    checks_d = {
        "transfer_advantage_over_random_and_unrelated": {
            "weight_init_satisfied": bool(weight_init_d["satisfied"]),
            "distillation_satisfied": bool(distillation_d["satisfied"]),
            "satisfied": bool(weight_init_d["satisfied"] or distillation_d["satisfied"])},
        "old_knowledge_preserved": {
            "observed": bool(old_retention_ok), "satisfied": bool(old_retention_ok)},
    }
    gate_d = {
        "checks": checks_d,
        "weight_initialization_mechanism": weight_init_d,
        "distillation_mechanism": distillation_d,
        "shared_encoder_variant": {
            "note": "Exploratory separate variant; reusable representation trained on old "
                    "concepts, trunk and old heads frozen, new heads trained on related "
                    "concepts. No unrelated-shared-encoder control was run, so it is not used "
                    "to satisfy Gate D.",
            "new_concepts_accuracy": shared_new_acc,
            "old_degradation": shared_old_deg,
        },
        "variants": {
            variant_name: {key: stats[key] for key in (
                "mean_censored_steps", "mean_censored_examples",
                "mean_censored_flops", "mastered_fraction", "mean_test_accuracy")
                if key in stats}
            for variant_name, stats in variants.items()},
        "old_knowledge_preserved": bool(old_retention_ok),
        "satisfied": gate_d_satisfied,
        "best_mechanism": ("related_weight_init" if weight_init_d["satisfied"] else
                           ("distillation" if distillation_d["satisfied"] else None)),
    }

    # ------------------------------------------------------------ Gate E
    cfg_e = thr["gate_e_composition"]
    agg_c = env_c.get("aggregate", {})
    mesh_c = agg_c.get("mesh", {})
    heldout = _m(mesh_c.get("heldout_composition_mean"))
    seq5 = _m(_get(mesh_c, "seq5_heldout", "sequence_final_state_accuracy"))
    seq10 = _m(_get(mesh_c, "seq10_heldout", "sequence_final_state_accuracy"))
    seq15 = _m(_get(mesh_c, "seq15_heldout", "sequence_final_state_accuracy"))
    ood = _m(_get(mesh_c, "ood_initial_states", "sequence_final_state_accuracy"))
    baseline_heldout = {}
    for arm in ("monolithic", "modular"):
        baseline_heldout[arm] = _m(_get(agg_c, arm, "heldout_composition_mean"))
    strongest_baseline = max(
        [(arm, val) for arm, val in baseline_heldout.items() if val is not None],
        key=lambda item: item[1], default=(None, None))
    checks_e = {
        "heldout_composition_accuracy": {
            "threshold": cfg_e["heldout_composition_accuracy_min"], "observed": heldout,
            "satisfied": bool(heldout is not None
                              and heldout >= cfg_e["heldout_composition_accuracy_min"])},
        "seq5_depth_accuracy": {
            "threshold": cfg_e["depth_5_min"], "observed": seq5,
            "satisfied": bool(seq5 is not None and seq5 >= cfg_e["depth_5_min"])},
        "seq10_depth_accuracy": {
            "threshold": cfg_e["depth_10_min"], "observed": seq10,
            "satisfied": bool(seq10 is not None and seq10 >= cfg_e["depth_10_min"])},
        "ood_initial_state_accuracy": {
            "threshold": cfg_e["ood_initial_state_min"], "observed": ood,
            "satisfied": bool(ood is not None and ood >= cfg_e["ood_initial_state_min"])},
    }
    gate_e = {
        "checks": checks_e,
        "mesh_heldout_composition_mean": heldout,
        "mesh_depth_suite_accuracy": {"seq5": seq5, "seq10": seq10, "seq15": seq15},
        "conventional_baseline_heldout": baseline_heldout,
        "strongest_conventional_baseline": {"arm": strongest_baseline[0],
                                            "mean": strongest_baseline[1]},
        "mesh_minus_strongest_baseline": (
            heldout - strongest_baseline[1]
            if heldout is not None and strongest_baseline[1] is not None else None),
        "satisfied": all(c["satisfied"] for c in checks_e.values()),
    }
    # ------------------------------------------------------------ Gate F
    cfg_f = thr["gate_f_scalability"]
    agg_f = env_f.get("aggregate", {})
    counts = [str(c) for c in cfg_f["required_concept_counts"]]
    present_counts = [c for c in counts if c in agg_f]
    n10, n100 = agg_f.get("10", {}), agg_f.get("100", {})
    active_ratio = None
    if _m(n10.get("fixed_seq5_active_params_per_step")) and _m(
            n100.get("fixed_seq5_active_params_per_step")):
        active_ratio = (_m(n100.get("fixed_seq5_active_params_per_step"))
                        / _m(n10.get("fixed_seq5_active_params_per_step")))
    latency_ratio = None
    if _m(n10.get("fixed_seq5_latency_ms_per_sequence")) and _m(
            n100.get("fixed_seq5_latency_ms_per_sequence")):
        latency_ratio = (_m(n100.get("fixed_seq5_latency_ms_per_sequence"))
                         / _m(n10.get("fixed_seq5_latency_ms_per_sequence")))
    acc100 = _m(n100.get("individual_mean_accuracy"))
    comp100 = _m(n100.get("composition_mean_accuracy"))
    checks_f = {
        "concept_counts_present": {
            "required": counts, "present": present_counts,
            "satisfied": bool(set(counts) <= set(present_counts))},
        "active_inference_compute_bounded": {
            "threshold_max_ratio": cfg_f["active_parameter_ratio_max"],
            "observed_ratio": active_ratio,
            "satisfied": bool(active_ratio is not None
                              and active_ratio <= cfg_f["active_parameter_ratio_max"])},
        "measured_latency_ratio_100_vs_10": {
            "threshold_max_ratio": cfg_f["measured_latency_ratio_100_vs_10_max"],
            "observed_ratio": latency_ratio,
            "satisfied": bool(latency_ratio is not None
                              and latency_ratio <= cfg_f[
                                  "measured_latency_ratio_100_vs_10_max"])},
        "accuracy_at_100_concepts": {
            "threshold_individual": cfg_f["min_individual_accuracy_at_100"],
            "threshold_composition": cfg_f["min_composition_accuracy_at_100"],
            "observed_individual": acc100, "observed_composition": comp100,
            "satisfied": bool(acc100 is not None and comp100 is not None
                              and acc100 >= cfg_f["min_individual_accuracy_at_100"]
                              and comp100 >= cfg_f["min_composition_accuracy_at_100"])},
        "oracle_routing_limitation_documented": {
            "observed": True, "satisfied": True,
            "note": "All M2.2 scaling uses bounded oracle routing; no learned router is "
                    "implemented (M3 deferred). Linear capability scan cost is reported."},
    }
    gate_f = {"checks": checks_f, "satisfied": all(c["satisfied"] for c in checks_f.values()),
              "scaling": {c: {k: agg_f.get(c, {}).get(k) for k in (
                  "individual_mean_accuracy", "composition_mean_accuracy",
                  "fixed_seq5_active_params_per_step", "fixed_seq5_latency_ms_per_sequence",
                  "training", "oracle_dict_lookup_ms_per_step", "linear_scan_ms_per_step")}
                  for c in counts if c in agg_f}}
    gates = {
        "gate_a_reproduction": gate_a, "gate_b_efficiency": gate_b,
        "gate_c_continual": gate_c, "gate_d_transfer": gate_d,
        "gate_e_composition": gate_e, "gate_f_scalability": gate_f,
    }
    # ------------------------------------------------------------ decision
    satisfied = {key: bool(val["satisfied"]) for key, val in gates.items()}
    reasons: list[str] = []
    if all(satisfied.values()):
        decision = "PROCEED"
        reasons.append("All frozen gates A-F are satisfied under matched-budget comparisons. "
                       "PROCEED recommends a separately reviewed M3 learned-routing experiment; "
                       "M3 is not started automatically.")
    elif not (gate_b["satisfied"] or gate_c["satisfied"] or gate_d["satisfied"]):
        decision = "STOP"
        reasons.append("No meaningful efficiency (Gate B), continual-learning (Gate C) or "
                       "transfer (Gate D) advantage survived matched comparison.")
    else:
        decision = "REVISE"
        failed = [key for key, ok in satisfied.items() if not ok]
        reasons.append("Failed gates: " + ", ".join(failed) + ". At least one hypothesis has "
                       "a meaningful signal, but not all essential hypotheses are proven; "
                       "a narrowly defined follow-up under a new frozen protocol is required.")
    return {"gates": gates, "decision": decision, "recommendation": decision,
            "reasons": reasons, "gate_status": satisfied}


def write_m22_results_csv(path: str | Path, stages: Mapping[str, Any]) -> None:
    path = Path(path)
    rows: list[dict[str, Any]] = []

    def add(run: Any, arm: str, environment: str, metric: str, value: Any) -> None:
        if value is None or isinstance(value, (dict, list)):
            return
        rows.append({"run": run, "arm": arm, "environment": environment,
                     "metric": metric, "value": value})

    env_a = stages.get("env_a") or {}
    for run in env_a.get("runs", []):
        run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        for arm in ("mesh", "monolithic_matched_examples", "modular_matched_examples"):
            for key, value in run[arm].items():
                add(run_id, arm, "A_reproduction", key, value)
    env_b = stages.get("env_b") or {}
    for run in _get(env_b, "efficiency", "runs", default=[]):
        run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        add(run_id, "mesh", "B_efficiency", "seq5_seq10_final_state_accuracy",
            run["mesh"]["seq5_seq10_final_state_accuracy"])
        add(run_id, "mesh", "B_efficiency", "estimated_training_flops",
            run["mesh"]["training"]["estimated_training_flops"])
        add(run_id, "mesh", "B_efficiency", "train_seconds",
            run["mesh"]["training"]["train_seconds"])
        for arm in ("monolithic", "modular", "monolithic_matched_flops",
                    "modular_matched_flops"):
            entry = run["dense"][arm]
            add(run_id, arm, "B_efficiency", "individual_mean_accuracy",
                entry.get("individual_mean_accuracy"))
            if "training" in entry:
                add(run_id, arm, "B_efficiency", "estimated_training_flops",
                    entry["training"].get("estimated_training_flops"))
                add(run_id, arm, "B_efficiency", "train_seconds",
                    entry["training"].get("train_seconds"))
            else:
                add(run_id, arm, "B_efficiency", "estimated_training_flops",
                    entry.get("estimated_training_flops"))
            add(run_id, arm, "B_efficiency", "wall_seconds", entry.get("wall_seconds"))
    env_c = stages.get("env_c") or {}
    for run in env_c.get("runs", []):
        run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        for arm in ("mesh", "monolithic", "modular", "symbolic"):
            add(run_id, arm, "C_composition", "heldout_composition_mean",
                run["arms"][arm].get("heldout_composition_mean"))
            for suite_name in env_c.get("heldout_suites", []) + [
                    "ood_initial_states"]:
                add(run_id, arm, f"C_composition.{suite_name}", "final_state_accuracy",
                    run["arms"][arm][suite_name]["sequence_final_state_accuracy"])
    env_d = stages.get("env_d") or {}
    for run in env_d.get("runs", []):
        run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
        for arm, values in run["arms"].items():
            for key in ("stage1_old_before", "stage1_old_after_stage2",
                        "stage1_old_after_stage3", "stage2_after_stage3",
                        "stage3_new_accuracy", "old_accuracy_degradation",
                        "mixed_stage3_final_state_accuracy", "mixed_stage3_step_accuracy",
                        "cumulative_flops", "cumulative_train_seconds", "total_parameters"):
                add(run_id, arm, "D_continual", key, values.get(key))
    env_e = stages.get("env_e") or {}
    for axis, payload in env_e.get("axes", {}).items():
        for run in payload.get("runs", []):
            run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}"
            add(run_id, "mesh", f"E_{axis}", "individual_mean_accuracy_clean",
                run["mesh"]["individual_mean_accuracy_clean"])
            add(run_id, "mesh", f"E_{axis}", "individual_mean_accuracy_labels",
                run["mesh"]["individual_mean_accuracy_labels"])
            for arm in ("monolithic", "modular"):
                add(run_id, arm, f"E_{axis}", "individual_mean_accuracy_clean",
                    run["dense"][arm]["individual_mean_accuracy_clean"])
            add(run_id, "reference", f"E_{axis}", "bayes_accuracy_ceiling",
                run.get("bayes_accuracy_ceiling"))
    env_f = stages.get("env_f") or {}
    for run in env_f.get("runs", []):
        run_id = f"ds{run['dataset_seed']}_seed{run['model_seed']}_N{run['n_concepts']}"
        add(run_id, "mesh", "F_scaling", "individual_mean_accuracy",
            run["individual_mean_accuracy"])
        add(run_id, "mesh", "F_scaling", "composition_mean_accuracy",
            run["composition_mean_accuracy"])
        add(run_id, "mesh", "F_scaling", "fixed_seq5_latency_ms_per_sequence",
            run["fixed_seq5_latency_ms_per_sequence"])
        add(run_id, "mesh", "F_scaling", "fixed_seq5_active_params_per_step",
            run["fixed_seq5_active_params_per_step"])
        for key in ("total_steps", "examples_total", "estimated_training_flops",
                    "train_seconds", "param_count_total", "storage_bytes_total",
                    "load_one_model_ms", "load_all_models_ms"):
            add(run_id, "mesh", "F_scaling", key, run["training"].get(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "arm", "environment", "metric", "value"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_statistical_analysis(stages: Mapping[str, Any], gate_results: Mapping[str, Any]
                               ) -> dict[str, Any]:
    """Descriptive paired uncertainty for primary gate metrics."""
    agg_values = _mean_std_ci
    analysis: dict[str, Any] = {
        "method": "Paired by (confirmation dataset seed, model seed). Report mean, sample "
                  "standard deviation (ddof=1) and normal-approximation 95% CI half-width "
                  "1.96*std/sqrt(n) across paired runs. Small-n (10 runs) intervals are "
                  "descriptive, not high-powered significance tests.",
    }
    env_b = stages.get("env_b") or {}
    eff_runs = _get(env_b, "efficiency", "runs", default=[]) or []
    flops_ratio = agg_values([
        run["dense"]["modular"]["training"]["estimated_training_flops"]
        / max(run["mesh"]["training"]["estimated_training_flops"], 1e-9)
        for run in eff_runs])
    wall_ratio = agg_values([
        run["dense"]["modular"]["wall_seconds"]
        / max(run["mesh"]["training"]["train_seconds"], 1e-9)
        for run in eff_runs])
    acc_diff = agg_values([
        run["mesh"]["seq5_seq10_final_state_accuracy"]
        - run["dense"]["modular"]["seq5_seq10_final_state_accuracy"] for run in eff_runs])
    analysis["environment_b"] = {
        "modular_over_mesh_flops_ratio": flops_ratio,
        "modular_over_mesh_wall_ratio": wall_ratio,
        "mesh_minus_modular_seq5_seq10_accuracy": acc_diff,
    }
    env_d = stages.get("env_d") or {}
    d_runs = env_d.get("runs", [])
    if d_runs:
        analysis["environment_d"] = {
            "mesh_frozen_cumulative_flops": agg_values([
                r["arms"]["mesh_frozen"]["cumulative_flops"] for r in d_runs]),
            "monolithic_replay_cumulative_flops": agg_values([
                r["arms"]["monolithic_replay"]["cumulative_flops"] for r in d_runs]),
            "modular_replay_cumulative_flops": agg_values([
                r["arms"]["modular_replay"]["cumulative_flops"] for r in d_runs]),
            "mesh_frozen_old_degradation": agg_values([
                r["arms"]["mesh_frozen"]["old_accuracy_degradation"] for r in d_runs]),
        }
    env_c = stages.get("env_c") or {}
    c_runs = env_c.get("runs", [])
    if c_runs:
        analysis["environment_c"] = {
            "mesh_heldout_composition_mean": agg_values([
                r["arms"]["mesh"]["heldout_composition_mean"] for r in c_runs]),
            "monolithic_heldout_composition_mean": agg_values([
                r["arms"]["monolithic"]["heldout_composition_mean"] for r in c_runs]),
            "modular_heldout_composition_mean": agg_values([
                r["arms"]["modular"]["heldout_composition_mean"] for r in c_runs]),
        }
    gate_d = gate_results["gates"]["gate_d_transfer"]
    analysis["environment_b_transfer_paired_reductions"] = {
        "related_weight_init": gate_d["weight_initialization_mechanism"]["paired_runs"],
        "distillation": gate_d["distillation_mechanism"]["paired_runs"],
    }
    return analysis


def build_failed_experiments(stages: Mapping[str, Any], gate_results: Mapping[str, Any]
                             ) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    for gate, result in gate_results["gates"].items():
        for check, detail in result.get("checks", {}).items():
            if not detail.get("satisfied"):
                failures.append({"type": "gate_check_failed", "gate": gate, "check": check,
                                 "details": detail})
    env_b = stages.get("env_b") or {}
    for run in _get(env_b, "transfer", "runs", default=[]) or []:
        for variant, stats in _get(run, "variants", default={}).items():
            if variant in ("from_scratch", "related_weight_init", "unrelated_weight_init",
                           "distillation", "distillation_unrelated"):
                if (stats.get("mastered_fraction") or 0.0) < 1.0:
                    failures.append({
                        "type": "transfer_variant_not_fully_mastered",
                        "dataset_seed": run["dataset_seed"], "model_seed": run["model_seed"],
                        "variant": variant, "mastered_fraction": stats.get("mastered_fraction"),
                        "mean_test_accuracy_clean": stats.get("mean_test_accuracy_clean"),
                        "note": "Under the frozen transfer budget some concepts did not reach "
                                "the 0.99 validation mastery threshold; censored values are "
                                "used in Gate D."})
    env_f = stages.get("env_f") or {}
    for run in env_f.get("runs", []):
        if run["training"].get("mastered_fraction", 0.0) < 1.0:
            failures.append({"type": "scaling_concepts_not_all_mastered",
                             "n_concepts": run["n_concepts"],
                             "dataset_seed": run["dataset_seed"],
                             "model_seed": run["model_seed"],
                             "mastered_fraction": run["training"].get("mastered_fraction")})
    return {"schema_version": "meshconcept-m22-failed-experiments-v1",
            "note": "All failed runs and configurations encountered in the frozen confirmation "
                    "are preserved; failed stages are never silently discarded.",
            "failures": failures}


def build_learning_curves(stages: Mapping[str, Any]) -> dict[str, Any]:
    curves: dict[str, Any] = {}
    env_b = stages.get("env_b") or {}
    b_curves = []
    for run in _get(env_b, "efficiency", "runs", default=[]) or []:
        b_curves.append({
            "dataset_seed": run["dataset_seed"], "model_seed": run["model_seed"],
            "mesh_concepts": {k: v.get("history", []) for k, v in
                              run["mesh"].get("per_concept_results", {}).items()},
            "monolithic": _get(run, "dense", "monolithic", "training", "history", default=[]),
            "modular": _get(run, "dense", "modular", "training", "history", default=[]),
        })
    curves["environment_b_efficiency"] = b_curves
    t_curves = []
    for run in _get(env_b, "transfer", "runs", default=[]) or []:
        variant_curves = {}
        for variant, stats in _get(run, "variants", default={}).items():
            per = stats.get("per_concept", {})
            variant_curves[variant] = {
                str(concept): {"history": entry.get("history", []),
                               "mastered": entry.get("mastered"),
                               "steps_to_mastery": entry.get("steps_to_mastery")}
                for concept, entry in per.items()}
        t_curves.append({"dataset_seed": run["dataset_seed"], "model_seed": run["model_seed"],
                         "variants": variant_curves})
    curves["environment_b_transfer"] = t_curves
    env_e = stages.get("env_e") or {}
    e_curves: dict[str, Any] = {}
    for axis, payload in _get(env_e, "axes", default={}).items():
        axis_runs = []
        for run in payload.get("runs", []):
            axis_runs.append({"dataset_seed": run["dataset_seed"],
                              "model_seed": run["model_seed"],
                              "mesh": _get(run, "mesh", "per_concept", default={})})
        e_curves[axis] = axis_runs
    curves["environment_e_histories_reference"] = {
        "note": "Per-concept accuracy details for Environment E are in env_e_complexity.json; "
                "complete batch-level histories are retained in the stage files."}
    return curves


def render_m22_report(protocol: Mapping[str, Any], stages: Mapping[str, Any],
                      gate_results: Mapping[str, Any], environment: Mapping[str, Any],
                      dataset_manifest: Mapping[str, Any]) -> str:
    lines: list[str] = []
    gates = gate_results["gates"]
    decision = gate_results["decision"]
    lines.append("# MeshConcept M2.2 — Independent Knowledge Acquisition and Computational Efficiency")
    lines.append("")
    lines.append(f"- Protocol: `{protocol['protocol_id']}` SHA-256 `{protocol['protocol_sha256']}`")
    lines.append(f"- Formal protocol-compliant run: "
                 f"**{_fmt(bool(gate_results.get('formal_protocol_run', False)))}**")
    lines.append(f"- Seeds: {', '.join(str(s) for s in protocol['seeds'])}; confirmation dataset "
                 f"seeds: {', '.join(str(s) for s in protocol['confirmation_dataset_seeds'])}")
    lines.append(f"- Selected concept config: {json.dumps(protocol['concept_config'], sort_keys=True)}")
    lines.append(f"- Selected transfer config: {json.dumps(protocol['transfer_config'], sort_keys=True)}")
    resolved = environment.get("resolved_device", "unknown")
    device_text = (f"{resolved} ({environment.get('cuda_device_name')})"
                   if str(resolved).startswith("cuda") else f"{resolved} (CPU)")
    lines.append(f"- Implementation commit: `{environment.get('git_commit', 'unknown')}`; "
                 f"device: {device_text}")
    lines.append("")
    lines.append("## 1. Final research decision")
    lines.append("")
    lines.append(f"### **{decision}**")
    lines.append("")
    for reason in gate_results.get("reasons", []):
        lines.append(f"- {reason}")
    lines.append("")
    rows = []
    for gate_name, gate in gates.items():
        checks = gate.get("checks", {})
        failed = [name for name, check in checks.items() if not check.get("satisfied")]
        if gate["satisfied"] and not failed:
            detail = "all checks passed"
        elif failed:
            detail = "failed: " + ", ".join(failed)
        else:
            detail = "not satisfied"
        rows.append([gate_name, _fmt(gate["satisfied"]), detail])
    lines.append(_table(["Gate", "Satisfied", "Detail"], rows))
    lines.append("")
    lines.append("All comparisons are paired by (dataset seed, model seed). Symbolic execution is "
                 "a correctness reference and is excluded from learned-baseline advantage claims. "
                 "M3 learned routing was not implemented; all routing is bounded oracle routing.")
    lines.append("")

    # Environment A
    env_a = stages.get("env_a") or {}
    lines.append("## 2. Environment A — M2.1 reproduction with corrected comparator budgets")
    lines.append("")
    rows = []
    for arm in ("mesh", "monolithic_matched_examples", "modular_matched_examples"):
        a = _get(env_a, "aggregate", arm, default={})
        rows.append([arm, _ms(a.get("individual_mean_accuracy")),
                     _ms(a.get("seq5_seq10_final_state_accuracy")),
                     _ms(a.get("estimated_training_flops"), 0),
                     _ms(a.get("flops_ratio_vs_mesh"), 2),
                     _ms(a.get("train_seconds"), 2)])
    lines.append(_table(["Arm (matched examples)", "Individual accuracy", "seq5/seq10 final-state",
                         "Estimated FLOPs", "FLOPs ratio vs mesh", "Train seconds"], rows))
    lines.append("")
    ref = env_a.get("reference", {})
    lines.append(f"Reference M2.1 matched-example values: mesh 1.0, monolithic 1.0 "
                 f"(FLOPs ratio {ref.get('m21_matched_monolithic_flops_ratio')}), modular 1.0 "
                 f"(FLOPs ratio {ref.get('m21_matched_modular_flops_ratio')}).")
    for name, check in gates["gate_a_reproduction"]["checks"].items():
        lines.append(f"- {name}: observed={_fmt(check.get('observed', check.get('observed_abs_difference')))} "
                     f"threshold={_fmt(check.get('threshold', check.get('reference')))} "
                     f"satisfied={_fmt(check.get('satisfied'))}")
    lines.append("")

    # Environment B efficiency
    env_b = stages.get("env_b") or {}
    lines.append("## 3. Environment B — matched-budget efficiency")
    lines.append("")
    eff = _get(env_b, "efficiency", "aggregate", default={}) or {}
    rows = []
    for arm in ("mesh", "monolithic", "modular", "monolithic_matched_flops",
                "modular_matched_flops"):
        e = eff.get(arm, {})
        rows.append([
            arm, _ms(e.get("individual_mean_accuracy")),
            _ms(e.get("seq5_seq10_final_state_accuracy")),
            _ms(e.get("param_count_total"), 0), _ms(e.get("active_params_per_call"), 0),
            _ms(e.get("estimated_training_flops"), 0), _ms(e.get("train_seconds"), 2),
            _ms(e.get("mastery_flops"), 0),
            _ms(e.get("mastered", e.get("mastered_all")), 2)])
    lines.append(_table(
        ["Arm", "Individual accuracy", "seq5/seq10 final-state", "Total params",
         "Active params/call", "Estimated FLOPs (budget)", "Train seconds",
         "Mastery FLOPs", "Mastered fraction"], rows))
    lines.append("")
    lines.append("Matched conditions: total parameters are matched by architecture search "
                 "(actual counts reported); matched examples give joint baselines "
                 "`concept_steps * concept_batch * n_concepts / dense_batch` steps; matched-FLOPs "
                 "controls train dense baselines from scratch for the same estimated FLOPs as mesh "
                 "and are reported independently. Compute-to-mastery uses validation accuracy "
                 "(0.99) and never test data.")
    for name, check in gates["gate_b_efficiency"]["checks"].items():
        lines.append(f"- {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"(details: {json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")
    # Environment B transfer / Gate D
    lines.append("## 4. Environment B — related-concept transfer and Gate D")
    lines.append("")
    gate_d = gates["gate_d_transfer"]
    rows = []
    for variant, summary in gate_d["variants"].items():
        rows.append([
            variant,
            _ms(summary.get("mean_censored_steps"), 1),
            _ms(summary.get("mean_censored_examples"), 0),
            _ms(summary.get("mean_censored_flops"), 0),
            _ms(summary.get("mastered_fraction"), 2),
            _ms(summary.get("mean_test_accuracy")),
        ])
    lines.append(_table(
        ["Variant", "Censored steps to mastery", "Censored examples", "Censored FLOPs",
         "Mastered fraction", "Test accuracy"], rows))
    lines.append("")
    for mech_name in ("weight_initialization_mechanism", "distillation_mechanism"):
        mech = gate_d[mech_name]
        lines.append(f"- {mech_name}: mechanism=`{mech['mechanism']}`, "
                     f"reduction examples vs random={_fmt(mech['reduction_examples_vs_random'])}, "
                     f"vs unrelated={_fmt(mech['reduction_examples_vs_unrelated'])}, "
                     f"paired positive fraction={_fmt(mech['positive_paired_fraction'], 2)}, "
                     f"old knowledge preserved={_fmt(mech['old_knowledge_preserved'])}, "
                     f"satisfied={_fmt(mech['satisfied'])}.")
    shared = gate_d.get("shared_encoder_variant", {})
    lines.append(f"- Shared-encoder exploratory variant: new concepts accuracy "
                 f"{_ms(shared.get('new_concepts_accuracy'))}, old degradation "
                 f"{_ms(shared.get('old_degradation'))}. No unrelated shared-encoder control was "
                 f"run, so it is not used for Gate D.")
    lines.append(f"- Gate D satisfied: **{_fmt(gate_d['satisfied'])}**; best mechanism: "
                 f"`{gate_d.get('best_mechanism')}`.")
    lines.append("")

    # Environment C
    env_c = stages.get("env_c") or {}
    lines.append("## 5. Environment C — compositional knowledge (Gate E)")
    lines.append("")
    agg_c = env_c.get("aggregate", {})
    suite_names = list(agg_c.get("mesh", {}).keys())
    for arm in ("mesh", "monolithic", "modular", "symbolic"):
        row = [arm]
        for suite_name in suite_names:
            if suite_name == "heldout_composition_mean":
                row.append(_ms(agg_c.get(arm, {}).get(suite_name)))
            else:
                row.append(_ms(_get(agg_c, arm, suite_name, "sequence_final_state_accuracy")))
        lines.append("- " + arm + ": " + ", ".join(
            f"{name}={value}" for name, value in zip(["arm"] + suite_names, row)))
    lines.append("")
    gate_e = gates["gate_e_composition"]
    for name, check in gate_e["checks"].items():
        lines.append(f"- {name}: observed={_fmt(check.get('observed'))} "
                     f"threshold={_fmt(check.get('threshold'))} satisfied={_fmt(check.get('satisfied'))}")
    lines.append(f"- Strongest conventional baseline on held-out composition: "
                 f"`{_get(gate_e, 'strongest_conventional_baseline', 'arm')}` at "
                 f"{_fmt(_get(gate_e, 'strongest_conventional_baseline', 'mean'))}; mesh minus "
                 f"baseline {_fmt(gate_e.get('mesh_minus_strongest_baseline'))}. Gate E satisfied: "
                 f"{_fmt(gate_e['satisfied'])}.")
    lines.append("")

    # Environment D
    env_d = stages.get("env_d") or {}
    lines.append("## 6. Environment D — continual acquisition (Gate C)")
    lines.append("")
    agg_d = env_d.get("aggregate", {})
    rows = []
    for arm in ("mesh_frozen", "monolithic_sequential", "monolithic_replay",
                "modular_sequential", "modular_replay"):
        a = agg_d.get(arm, {})
        rows.append([
            arm, _ms(a.get("stage1_old_before")), _ms(a.get("stage1_old_after_stage2")),
            _ms(a.get("stage1_old_after_stage3")), _ms(a.get("stage3_new_accuracy")),
            _ms(a.get("old_accuracy_degradation")),
            _ms(a.get("mixed_stage3_final_state_accuracy")),
            _ms(a.get("cumulative_flops"), 0), _ms(a.get("cumulative_train_seconds"), 1),
            _fmt(a.get("old_checkpoints_unchanged"))])
    lines.append(_table(
        ["Arm", "Old before", "Old after s2", "Old after s3", "Stage3 new accuracy",
         "Old degradation", "Mixed seq accuracy", "Cumulative FLOPs", "Cumulative seconds",
         "Old checkpoints unchanged"], rows))
    lines.append("")
    for name, check in gates["gate_c_continual"]["checks"].items():
        lines.append(f"- {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("")

    # Environment E
    env_e = stages.get("env_e") or {}
    lines.append("## 7. Environment E — isolated complexity axes")
    lines.append("")
    rows = []
    for axis, payload in env_e.get("axes", {}).items():
        a = payload.get("aggregate", {})
        rows.append([
            axis, _ms(_get(a, "mesh", "individual_mean_accuracy_clean")),
            _ms(_get(a, "monolithic", "individual_mean_accuracy_clean")),
            _ms(_get(a, "modular", "individual_mean_accuracy_clean")),
            _ms(_get(a, "mesh", "individual_mean_accuracy_labels")),
            _fmt(a.get("bayes_accuracy_ceiling")),
            _ms(_get(a, "mesh", "train_seconds"), 2),
            _ms(_get(a, "mesh", "estimated_training_flops"), 0),
            _ms(_get(a, "mesh", "param_count_total"), 0),
        ])
    lines.append(_table(
        ["Axis", "Mesh acc (clean)", "Monolithic acc", "Modular acc", "Mesh acc (labels)",
         "Bayes ceiling", "Mesh seconds", "Mesh FLOPs", "Mesh params"], rows))
    lines.append("")
    lines.append("Axes are isolated: stochastic transitions use 20% uniform wrong-class noise "
                 "(Bayes ceiling 0.80); context-dependent rules add one observable condition "
                 "variable; partially observable hides variables 6–7 (Bayes ceiling computed over "
                 "hidden completions); distractors add 30 concepts trained only by dense baselines "
                 "while mesh trains the 10 relevant models. No axis combines multiple changes.")
    lines.append("")

    # Environment F
    env_f = stages.get("env_f") or {}
    lines.append("## 8. Environment F — concept scaling under bounded oracle routing (Gate F)")
    lines.append("")
    agg_f = env_f.get("aggregate", {})
    rows = []
    for n in [str(c) for c in env_f.get("counts", [])]:
        a = agg_f.get(n, {})
        rows.append([
            n, _ms(a.get("individual_mean_accuracy")),
            _ms(a.get("composition_mean_accuracy")),
            _ms(a.get("fixed_seq5_active_params_per_step"), 0),
            _ms(a.get("fixed_seq5_latency_ms_per_sequence"), 4),
            _ms(a.get("param_count_total"), 0), _ms(a.get("train_seconds"), 1),
            _ms(a.get("storage_bytes_total"), 0), _ms(a.get("load_one_model_ms"), 2),
            _ms(a.get("load_all_models_ms"), 1),
            _ms(a.get("oracle_dict_lookup_ms_per_step"), 6),
            _ms(a.get("linear_scan_ms_per_step"), 6)])
    lines.append(_table(
        ["Concepts", "Individual accuracy", "Composition accuracy", "Active params/step (fixed seq5)",
         "Latency ms/seq5", "Total params", "Train seconds", "Storage bytes", "Load one ms",
         "Load all ms", "Oracle lookup ms/step", "Linear scan ms/step"], rows))
    lines.append("")
    for name, check in gates["gate_f_scalability"]["checks"].items():
        lines.append(f"- {name}: satisfied={_fmt(check.get('satisfied'))} "
                     f"({json.dumps({k: v for k, v in check.items() if k != 'satisfied'}, default=str)})")
    lines.append("- Oracle-routing dependence: all scaling results use bounded oracle routing; "
                 "no learned router (M3) was implemented. Linear capability-scan overhead grows "
                 "with N and is reported separately from the constant-time oracle dictionary lookup.")
    lines.append("")

    # Stats/failures/compute/limits/repro
    lines.append("## 9. Statistical analysis, failures and resource usage")
    lines.append("")
    lines.append("- Paired descriptive analysis (mean, sample std, normal-approximation 95% CI) is "
                 "in `statistical_analysis.json`. Ten paired runs (2 datasets × 5 seeds) are a "
                 "small sample and are reported as variability, not high-powered significance.")
    failed = stages.get("failed_experiments", {})
    lines.append(f"- Failed gate checks and incomplete-mastery runs are preserved in "
                 f"`failed_experiments.json` ({len(failed.get('failures', []))} entries); nothing "
                 f"was silently discarded.")
    resources = stages.get("resource_usage", {})
    totals = resources.get("totals", {})
    lines.append(f"- Recorded M2.2 compute: wall {_fmt(totals.get('wall_seconds'), 1)} s "
                 f"({_fmt(totals.get('gpu_hours'), 2)} GPU-hours) of the "
                 f"{_fmt(_get(resources, 'budget', 'max_hours'))} h budget; peak CUDA allocated "
                 f"{_fmt(totals.get('peak_gpu_memory_allocated_mb'), 1)} MB; training steps "
                 f"{_fmt(totals.get('training_steps'), 0)}; training examples "
                 f"{_fmt(totals.get('training_examples'), 0)}; estimated FLOPs proxy "
                 f"{_fmt(totals.get('estimated_training_flops'), 0)}.")
    lines.append("")
    lines.append("## 10. Limitations and integrity notes")
    lines.append("")
    lines.append("- The M2.2 world is a small deterministic categorical simulator with manually "
                 "named concepts; results do not establish language, open-ended or general "
                 "intelligence, nor published Next Concept Modeling.")
    lines.append("- Environments and transfer mechanisms are synthetic; baseline architectures, "
                 "optimizers and candidate sets were selected on development data and frozen "
                 "before confirmation. Matched examples, matched FLOPs and matched target accuracy "
                 "are distinct conditions and are reported separately; wall-clock timing includes "
                 "Python/GPU launch overhead and is hardware-specific (GTX 1060).")
    lines.append("- Estimated FLOPs use 6 × active params × examples (teacher inference cost added "
                 "for distillation); they are not measured hardware FLOPs. Peak GPU/CPU memory is "
                 "stage-level. Energy was not measurable with available instrumentation and is "
                 "reported as unavailable.")
    lines.append("- The frozen per-model parameter cap (25,000) makes exact total-parameter "
                 "matching infeasible for dense baselines serving 30 concepts (Environment D) or "
                 "40 concepts (Environment E distractor axis): their architecture search requests "
                 "the matched mesh total (44,760 / 59,680) but is capped at <=25,000, and both "
                 "requested and actual counts are recorded in the per-arm architecture fields. "
                 "Environment B (10 concepts) is matched exactly (~14.9k total parameters).")
    lines.append("- Oracle routing is a deterministic control throughout; no claim of autonomous "
                 "routing, emergent specialization, RSI, agents or external LLM use is made. "
                 "M3 was not started and nothing was merged into main.")
    lines.append("")
    lines.append("## 11. Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append("# development screening and selection (before protocol freeze)")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m22 --device cuda --max-hours 8 "
                 "--output outputs/meshconcept/m22 --stage development")
    lines.append("# formal confirmation using configs/meshconcept/m22_protocol_v1.json")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m22 --device cuda --max-hours 8 "
                 "--stage all --output outputs/meshconcept/m22")
    lines.append("# CPU smoke mode")
    lines.append(".venv\\Scripts\\seedcode.exe mesh research-m22 --device cpu --smoke "
                 "--output outputs/meshconcept/m22_smoke")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: `protocol.json`, `environment.json`, `dataset_manifest.json`, "
                 "`env_a_reproduction.json`, `env_b_efficiency_transfer.json`, "
                 "`env_c_composition.json`, `env_d_continual.json`, `env_e_complexity.json`, "
                 "`env_f_scaling.json`, `baseline_comparison.json`, `statistical_analysis.json`, "
                 "`failed_experiments.json`, `learning_curves.json`, `resource_usage.json`, "
                 "`results.csv`, `report.md`, `models/`, `plots/`.")
    lines.append("")
    lines.append("**Stop after M2.2 and await independent review. Do not merge into `main`; do not "
                 "start M3 automatically.**")
    lines.append("")
    return "\n".join(lines)
