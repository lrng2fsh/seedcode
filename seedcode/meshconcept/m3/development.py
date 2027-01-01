"""M3 development screening: select router/planner/detector settings on dev data only."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from seedcode.meshconcept.m21.common import ResourceTracker, write_json
from seedcode.meshconcept.m23 import world as W23
from seedcode.meshconcept.m3 import audit as AUDIT
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import experiments as EXP
from seedcode.meshconcept.m3 import knowledge_gap as KG
from seedcode.meshconcept.m3 import router_experiments as RE
from seedcode.meshconcept.m3 import scaling_incremental as SI


def _sweep_gap_threshold(results, support_threshold: float, thresholds=None):
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rows = []
    for thr in thresholds:
        preds = []
        for r in results:
            f = r["features"]
            eligible = (not r["verified_success"]
                        and f["changed_variables_supported"] > 0.5
                        and 0 < f["changed_variable_count_norm"] * 8 <= 1.0
                        and f["observed_outcome_disagreement"] <= 0.5
                        and f["initial_observation_missing_fraction"] == 0
                        and f["goal_observation_missing_fraction"] == 0
                        and f["input_support_distance"] <= support_threshold
                        and r["search_complete"]
                        and not r["search_budget_exhausted"])
            preds.append(bool(eligible and r["gap_probability_score"] >= thr))
        preds = np.asarray(preds)
        labels = np.asarray([r["ground_truth_gap"] for r in results])
        solvable = np.asarray([r["solvable_known"] for r in results])
        tp = int(np.sum(preds & labels)); fp = int(np.sum(preds & (~labels)))
        fn = int(np.sum((~preds) & labels))
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
        fpr = float(preds[solvable].mean()) if solvable.any() else 0.0
        rows.append({"threshold": float(thr), "precision": float(precision),
                     "recall": float(recall), "fpr_solvable_known": float(fpr),
                     "true_positives": tp, "false_positives": fp,
                     "false_negatives": fn})
    valid = [r for r in rows if r["precision"] >= 0.90 and r["recall"] >= 0.80
             and r["fpr_solvable_known"] <= 0.05]
    if valid:
        best = max(valid, key=lambda r: (r["recall"], r["precision"],
                                         -r["fpr_solvable_known"], -abs(r["threshold"] - 0.5)))
    else:
        best = max(rows, key=lambda r: (r["precision"] >= 0.9, r["recall"],
                                        -r["fpr_solvable_known"]))
    return best, rows


def run_m3_development(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    device: str | torch.device = "cpu", tracker: ResourceTracker,
    seed: int = 42, smoke: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    dataset_seed = int(protocol["dev_dataset_seed"])
    protocol = json.loads(json.dumps(dict(protocol)))
    if smoke:
        protocol["evaluation_config"]["smoke"] = True
    progress = lambda msg: print(f"[mesh-m3-dev] {msg}", flush=True)
    progress("building frozen reference concept library on development dataset")
    with tracker.stage("m3_dev_library"):
        library = EXP.build_reference_library(
            output_dir, dataset_seed=dataset_seed, protocol=protocol, device=device,
            tracker=tracker, concept_count=int(protocol["library_config"][
                "max_library_concepts"]), reuse_if_exists=False)
    registry = library["registry"]
    splits = W23.make_m23_state_splits(dataset_seed)
    progress("Stage A reference reproduction")
    with tracker.stage("m3_dev_reference_stage_a"):
        stage_a = EXP.evaluate_reference_stage_a(library, splits, protocol, device=device,
                                                  tracker=tracker)
    view10 = registry.subset(min(10, len(registry)))
    progress("Stage B routing architecture comparison")
    with tracker.stage("m3_dev_routing"):
        router_bundle = RE.train_and_evaluate_routers(
            view10, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, tracker=tracker)
    progress("Stage C compositional routing")
    with tracker.stage("m3_dev_composition"):
        composition = RE.evaluate_compositional_routing(
            view10, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, router_bundle=router_bundle, full_registry=registry,
            tracker=tracker)
    progress("Stage G role identification")
    with tracker.stage("m3_dev_roles"):
        roles = RE.evaluate_role_identification(
            view10, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, primary_score_fn=router_bundle["primary"]["score_fn"])
    progress("Stage E knowledge gap detection")
    with tracker.stage("m3_dev_gap"):
        gap = RE.evaluate_knowledge_gap(
            view10, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, router_bundle=router_bundle, tracker=tracker)
    progress("Stage D sparse computation")
    with tracker.stage("m3_dev_sparse"):
        sparse = SI.evaluate_sparse_routing(
            registry, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, router_bundle=router_bundle, tracker=tracker)
    progress("Stage F incremental registration")
    with tracker.stage("m3_dev_incremental"):
        incremental = SI.evaluate_incremental_registration(
            registry, splits, protocol, dataset_seed=dataset_seed, seed=seed,
            device=device, router_bundle=router_bundle, tracker=tracker)
    leakage = AUDIT.run_leakage_audit(view10, splits, protocol,
                                      dataset_seed=dataset_seed, seed=seed)
    interface = AUDIT.validate_world_interface(
        view10, splits, protocol, dataset_seed=dataset_seed, seed=seed, device=device,
        router_bundle=router_bundle)
    # ---------------------------------------------------------------- selection rules
    excluded = {"random", "exhaustive_concept_evaluation", "oracle_reference"}
    candidates = {name: res for name, res in router_bundle["results"].items()
                  if name not in excluded}
    selected_router = max(candidates.items(), key=lambda item: (
        item[1]["task_success_rate"], item[1]["identifiable_selection_accuracy"],
        -item[1]["candidate_retrieval_count"]["mean_fraction_of_library"],
        -item[1]["latency_ms_per_query"]))[0]
    # Planner comparison across seq5/seq10.
    mode_scores = {}
    for mode in protocol["planner_config"]["compare_modes"]:
        try:
            s5 = composition["depths"].get("5", {}).get("modes", {}).get(mode, {})
            s10 = composition["depths"].get("10", {}).get("modes", {}).get(mode, {})
        except Exception:
            s5, s10 = {}, {}
        if not s5 or not s10:
            continue
        score = min(float(s5["task_success_rate"]) / 0.90,
                    float(s10["task_success_rate"]) / 0.85)
        mode_scores[mode] = {"score_min_gate_margin": float(score),
                             "seq5_success": float(s5["task_success_rate"]),
                             "seq10_success": float(s10["task_success_rate"]),
                             "mean_expansions_seq5": float(s5["mean_expansions"]),
                             "mean_expansions_seq10": float(s10["mean_expansions"])}
    if mode_scores:
        selected_planner_mode = max(mode_scores, key=lambda m: (
            mode_scores[m]["score_min_gate_margin"],
            -(mode_scores[m]["mean_expansions_seq5"]
              + mode_scores[m]["mean_expansions_seq10"])))
    else:
        selected_planner_mode = protocol["planner_config"].get(
            "primary_mode", "goal_conditioned_beam")
    # Gap threshold sweep on dev evaluation margins.
    support_thr = float(protocol["router_config"]["gap"].get(
        "support_distance_threshold", 0.30))
    best_thr, threshold_rows = _sweep_gap_threshold(
        gap["metrics"]["results"], support_thr)
    selected_threshold = float(best_thr["threshold"])
    # Pack selected settings into protocol config.
    selected_protocol = json.loads(json.dumps(protocol))
    selected_protocol["router_config"]["primary_router"] = selected_router
    selected_protocol["planner_config"]["primary_mode"] = selected_planner_mode
    selected_protocol["router_config"]["gap"]["detector_threshold"] = selected_threshold
    selected_protocol["router_config"]["gap"]["support_distance_threshold"] = support_thr
    selected_protocol["router_config"]["gap"]["planner"]["mode"] = selected_planner_mode
    selection = {
        "schema_version": "meshconcept-m3-development-selection-v1",
        "smoke": bool(smoke), "dev_dataset_seed": dataset_seed,
        "dev_model_seed": int(seed),
        "selected_router": selected_router,
        "selected_planner_mode": selected_planner_mode,
        "selected_gap_threshold": selected_threshold,
        "support_distance_threshold": support_thr,
        "selected_library_config": selected_protocol["library_config"],
        "selected_router_config": selected_protocol["router_config"],
        "selected_planner_config": selected_protocol["planner_config"],
        "stage_a_reference": {
            "individual": {k: v["mean_accuracy"] for k, v in stage_a["individual"].items()},
            "sequence_oracle_routing": {
                k: v["final_state_accuracy"]
                for k, v in stage_a["sequence_oracle_routing"].items()},
            "individual_100": stage_a["individual_100"],
            "composition_100_oracle": stage_a["composition_100_oracle"],
            "checkpoint_integrity": stage_a["checkpoint_integrity"],
            "continual_learning_reproduction": {
                k: v for k, v in stage_a["continual_learning_reproduction"].items()
                if k != "stage_costs"},
        },
        "routing_architectures": {
            name: {k: v for k, v in res.items() if k not in (
                "training", "selected_concept_indices", "extra_cost")}
            | {"training_summary": {kk: vv for kk, vv in res["training"].items()
                                   if kk != "history"},
               "training_history": res["training"].get("history", [])[:10]}
            for name, res in router_bundle["results"].items()},
        "planner_comparison": mode_scores,
        "composition_summary": {
            depth: {"meta": payload["meta"],
                    "primary_mode": payload["modes"].get(selected_planner_mode)}
            for depth, payload in composition["depths"].items()},
        "distractor_condition": composition.get("distractor_condition"),
        "noisy_prediction_diagnostic": composition.get("noisy_prediction_diagnostic"),
        "role_summary": roles["variants"],
        "gap_dev_metrics": {k: v for k, v in gap["metrics"].items() if k != "results"},
        "gap_threshold_sweep": threshold_rows,
        "sparse_summary": sparse["results_by_count"],
        "incremental_summary": {
            "counts": incremental["counts"],
            "final_count": incremental["final_count"],
            "registration_cost_comparison": incremental["registration_cost_comparison"],
            "stages": {
                n: {"new_only_task_count": st.get("new_only_task_count"),
                    "checkpoints_unchanged": st.get("checkpoints_unchanged"),
                    "hierarchical_registration":
                        st.get("mechanisms", {}).get("hierarchical_registration"),
                    "full_router_retraining":
                        {kk: vv for kk, vv in st.get("mechanisms", {}).get(
                            "full_router_retraining", {}).items() if kk != "router_history"}}
                for n, st in incremental["stages"].items()},
        },
        "leakage_audit": leakage,
        "world_interface_validation": interface,
        "selection_rules": {
            "router": "maximize task_success_rate then identifiable_selection_accuracy, "
                      "then minimize candidate_retrieval_fraction and latency; only learned "
                      "architectures eligible (random/exhaustive/oracle excluded)",
            "planner": "maximize minimum normalized margin across seq5 (0.90) and seq10 "
                       "(0.85) thresholds; ties minimize mean expansions",
            "gap_threshold": "choose threshold maximizing recall subject to precision>=0.90 "
                             "and FPR on solvable known tasks<=0.05 on dev evaluation; ties "
                             "favor precision and proximity to 0.5",
            "library": "M2.3 H architecture frozen reference; development selection only",
        },
        "root_cause_m23_reference": "M2.3 H architecture used as frozen reference library; "
                                    "Stage A reproduction checks individual/OOD/composition, "
                                    "checkpoint integrity, continual learning, sparse active "
                                    "parameters and 100-concept behavior.",
    }
    write_json(output_dir / "development_selection.json", selection)
    return selection


__all__ = ["run_m3_development", "_sweep_gap_threshold"]
