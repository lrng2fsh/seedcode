"""M2.3 Stage F scaling revalidation for the selected candidate arm."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m21.common import ResourceTracker, load_m21_checkpoint
from seedcode.meshconcept.m22 import world as W22
from seedcode.meshconcept.m23 import experiments as E23
from seedcode.meshconcept.m23 import models as BM
from seedcode.meshconcept.m23 import world as W23


def _mean_std(values: Sequence[Any]) -> dict[str, Any]:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)
             and np.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(clean)),
            "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
            "n": len(clean)}


def run_scaling_m23(
    output_dir: str | Path, *, protocol: Mapping[str, Any],
    device: str | torch.device = "cpu", tracker: ResourceTracker,
    dataset_seeds: Sequence[int] | None = None,
    model_seeds: Sequence[int] | None = None,
    counts: Sequence[int] | None = None, smoke: bool = False,
) -> dict[str, Any]:
    target_device = torch.device(device)
    output_dir = Path(output_dir)
    eval_cfg = protocol.get("evaluation_config", {})
    ds_seeds = list(dataset_seeds if dataset_seeds is not None else
                    eval_cfg.get("scaling_dataset_seeds", [20290121]))
    m_seeds = list(model_seeds if model_seeds is not None else
                   eval_cfg.get("scaling_model_seeds", [42, 43]))
    concept_counts = list(counts if counts is not None else
                          eval_cfg.get("scaling_concept_counts", [10, 25, 50, 100]))
    primary_arm = protocol["selected_arms"][protocol.get("primary_candidate_arm", "H")]
    representation = primary_arm.get("representation", "flat")
    runs: list[dict[str, Any]] = []
    scaling_root = output_dir / "models" / "m23" / "scaling"
    for ds_index, dataset_seed in enumerate(ds_seeds):
        splits = W23.make_m23_state_splits(int(dataset_seed))
        for m_index, model_seed in enumerate(m_seeds):
            for n_concepts in concept_counts:
                concepts = W22.catalog_concepts(int(n_concepts))
                concept_map = {int(s.index): s for s in concepts}
                target_vars = {int(s.index): int(s.target_var) for s in concepts}
                save_models = (ds_index == 0 and m_index == 0)
                save_root = (scaling_root / f"n{int(n_concepts)}" /
                             f"ds{int(dataset_seed)}" / f"seed{int(model_seed)}"
                             if save_models else None)
                models, results, cost = E23.train_mesh_arm(
                    primary_arm, concepts, splits, protocol, seed=int(model_seed) * 100 + 3,
                    device=target_device, tracker=tracker, save_root=save_root,
                    overwrite_checkpoint=True)
                individual = BM.evaluate_mesh_individual_m23(
                    models, concepts, splits.base.test, representation, device=target_device)
                fixed_suite = W22.make_sequence_suite(
                    "fixed_seq5", concepts, length=5, count=200,
                    initial_states=splits.base.test,
                    rng=np.random.default_rng([int(dataset_seed), 2399]),
                    restrict_concept_indices=[0, 1, 2, 3, 4],
                    metadata={"dataset_seed": int(dataset_seed)})
                fixed_eval = BM.evaluate_sequences_m23_mesh(
                    models, fixed_suite, concept_map, representation, device=target_device,
                    target_vars=target_vars)
                comp_accuracy = None
                comp_details = {}
                if int(n_concepts) in (10, 25, 50, 100):
                    comp_suites = W22.generate_standard_suites(
                        concepts, splits.base, dataset_seed=int(dataset_seed))
                    for name in ("seq5_heldout", "unseen_combinations"):
                        res = BM.evaluate_sequences_m23_mesh(
                            models, comp_suites[name], concept_map, representation,
                            device=target_device, target_vars=target_vars)
                        comp_details[name] = res["sequence_final_state_accuracy"]
                    comp_accuracy = float(np.mean(list(comp_details.values())))
                # Routing overhead: oracle id lookup vs linear scan.
                index_map = {int(s.index): int(s.index) for s in concepts}
                route_ids = fixed_suite.concepts[:50].reshape(-1).tolist()
                t0 = time.perf_counter()
                for cid in route_ids:
                    _ = index_map[int(cid)]
                oracle_ms = (time.perf_counter() - t0) * 1000.0 / max(len(route_ids), 1)
                ids_list = [int(s.index) for s in concepts]
                scan_ids = fixed_suite.concepts[:10].reshape(-1).tolist()
                t0 = time.perf_counter()
                for cid in scan_ids:
                    _ = ids_list.index(int(cid))
                scan_ms = (time.perf_counter() - t0) * 1000.0 / max(len(scan_ids), 1)
                storage_bytes = None
                load_one_ms = None
                load_all_ms = None
                bytes_per_model = None
                if save_models and save_root is not None:
                    storage_bytes = int(sum(p.stat().st_size for p in save_root.rglob("*")
                                            if p.is_file()))
                    bytes_per_model = float(storage_bytes / max(int(n_concepts), 1))
                    manifests = sorted(save_root.glob("*/v1/manifest.json"))
                    if manifests:
                        t0 = time.perf_counter()
                        load_m21_checkpoint(manifests[0].parent, map_location="cpu")
                        load_one_ms = (time.perf_counter() - t0) * 1000.0
                        t0 = time.perf_counter()
                        for manifest_path in manifests:
                            load_m21_checkpoint(manifest_path.parent, map_location="cpu")
                        load_all_ms = (time.perf_counter() - t0) * 1000.0
                runs.append({
                    "dataset_seed": int(dataset_seed), "model_seed": int(model_seed),
                    "n_concepts": int(n_concepts),
                    "individual_mean_accuracy": individual["mean_target_accuracy_clean"],
                    "fixed_seq5_final_state_accuracy":
                        fixed_eval["sequence_final_state_accuracy"],
                    "fixed_seq5_latency_ms_per_sequence":
                        fixed_eval["latency_ms_per_sequence"],
                    "fixed_seq5_active_params_per_step":
                        fixed_eval["mean_active_parameters_per_step"],
                    "fixed_seq5_activated_parameter_work":
                        fixed_eval["activated_parameter_work_per_sequence"],
                    "composition_accuracy": comp_accuracy,
                    "composition_details": comp_details,
                    "training": {
                        "total_steps": int(sum(r["steps"] for r in results.values())),
                        "examples_total": int(cost["training_examples_total"]),
                        "estimated_training_flops": float(cost["estimated_training_flops"]),
                        "train_seconds": float(cost["total_seconds"]),
                        "param_count_total": int(cost["param_count_total"]),
                        "param_count_per_model": int(cost["param_count_per_model"]),
                        "active_params_per_call": int(cost["active_params_per_call"]),
                        "mastered_fraction": float(cost["mastered_fraction"]),
                        "storage_bytes_total": storage_bytes,
                        "bytes_per_model": bytes_per_model,
                        "load_one_model_ms": load_one_ms,
                        "load_all_models_ms": load_all_ms,
                    },
                    "routing": {
                        "oracle_dict_lookup_ms_per_step": oracle_ms,
                        "linear_scan_ms_per_step": scan_ms,
                        "oracle_routing_used": True,
                        "learned_routing": False,
                    },
                    "support_diagnostics": {
                        "test_id": W23.state_support_summary(
                            splits.base.train, splits.base.test, seed=int(dataset_seed)),
                    },
                })
    aggregate: dict[str, Any] = {}
    for n in concept_counts:
        subset = [r for r in runs if r["n_concepts"] == int(n)]
        entry: dict[str, Any] = {}
        for key in ("individual_mean_accuracy", "fixed_seq5_final_state_accuracy",
                    "fixed_seq5_latency_ms_per_sequence",
                    "fixed_seq5_active_params_per_step",
                    "fixed_seq5_activated_parameter_work", "composition_accuracy"):
            entry[key] = _mean_std([r.get(key) for r in subset])
        for key in ("total_steps", "examples_total", "estimated_training_flops",
                    "train_seconds", "param_count_total", "param_count_per_model",
                    "active_params_per_call", "mastered_fraction", "storage_bytes_total",
                    "bytes_per_model", "load_one_model_ms", "load_all_models_ms"):
            entry[key] = _mean_std([r["training"].get(key) for r in subset])
        entry["oracle_dict_lookup_ms_per_step"] = _mean_std([
            r["routing"]["oracle_dict_lookup_ms_per_step"] for r in subset])
        entry["linear_scan_ms_per_step"] = _mean_std([
            r["routing"]["linear_scan_ms_per_step"] for r in subset])
        aggregate[str(int(n))] = entry
    return {
        "stage": "F_scaling_m23", "smoke": bool(smoke),
        "primary_arm": protocol.get("primary_candidate_arm", "H"),
        "description": "Revalidated scaling for the selected candidate arm at 10/25/50/100 "
                       "concepts under bounded oracle routing; storage/loading and routing "
                       "overhead accounted; no learned router.",
        "dataset_seeds": ds_seeds, "model_seeds": m_seeds,
        "counts": concept_counts, "aggregate": aggregate, "runs": runs,
        "limitations": "Bounded oracle routing only; no learned router (M3 not started).",
    }
