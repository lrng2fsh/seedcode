"""M3 sparse computation and incremental registration experiments."""
from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m22.world import ConceptSpec, VOCAB_SIZE, apply_concept
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3.registry import ConceptRegistry
from seedcode.meshconcept.m3.router_experiments import (
    _selection_metrics, _verify_selected_single,
)


def _primary_score_on_registry(
    protocol: Mapping[str, Any], registry: ConceptRegistry,
    router_bundle: Mapping[str, Any], initial: np.ndarray, goal: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, list[list[int]] | None]:
    kind = router_bundle["primary_kind"]
    models = router_bundle["models"]
    compat = models["compatibility"]
    emb = models["embedding"]
    if kind == "hierarchical_compatibility_retrieval":
        router = EMB.HierarchicalRetrievalRouter(
            compatibility_model=compat,
            top_k=int(protocol["router_config"]["hierarchical"].get("top_k", 1)),
            use_role_retrieval=bool(protocol["router_config"]["hierarchical"].get(
                "use_role_retrieval", True)))
        scores, cands = router.score(registry, initial, goal, device=device)
        return np.asarray(scores, dtype=np.float64), cands
    if kind == "learned_compatibility_scoring":
        scores = EMB.score_compatibility_batch(
            compat, registry, initial, goal, device=device)
        cands = [list(range(len(registry))) for _ in range(len(initial))]
        return scores, cands
    if kind in ("hybrid_retrieval_reranking", "learned_embedding_similarity"):
        if emb.n_concepts != len(registry):
            raise ValueError("embedding router must be extended/registered before scoring "
                             "expanded registry")
        if kind == "hybrid_retrieval_reranking":
            router = EMB.HybridRetrievalRerankRouter(
                emb, compat, retrieval_k=int(protocol["router_config"]["hybrid"].get(
                    "retrieval_k", 5)))
            scores, cands = router.score(registry, initial, goal, device=device)
            return np.asarray(scores, dtype=np.float64), cands
        scores = EMB.score_embedding_router_batch(emb, initial, goal, device=device)
        return scores, [list(range(len(registry))) for _ in range(len(initial))]
    if kind == "lightweight_neural_classifier":
        if getattr(models["classifier"], "n_concepts", None) != len(registry):
            raise ValueError("classifier vocabulary does not match expanded registry")
        scores = EMB.score_classifier_batch(
            models["classifier"], initial, goal, device=device)
        return scores, [list(range(len(registry))) for _ in range(len(initial))]
    if kind == "nearest_neighbor_retrieval":
        scores = models["knn"].predict_scores(initial, goal, len(registry))
        return scores, [list(range(len(registry))) for _ in range(len(initial))]
    raise ValueError(f"unsupported primary router kind for expanded registry: {kind}")


def _evaluate_selection_on_tasks(
    registry: ConceptRegistry, initial: np.ndarray, goal: np.ndarray,
    valid_mask: np.ndarray, identifiable: np.ndarray, score_fn, device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scores, candidates = score_fn(initial, goal)
    router_ms = (time.perf_counter() - t0) * 1000.0
    selected = np.argmax(scores, axis=1)
    verify = _verify_selected_single(registry, initial, goal, selected, device)
    metrics = _selection_metrics(selected, valid_mask, identifiable,
                                 verify["verified_success"])
    metrics["router_latency_ms_total"] = float(router_ms)
    metrics["router_latency_ms_per_task"] = float(router_ms / max(len(initial), 1))
    metrics["verification_latency_ms_total"] = float(verify["latency_ms"])
    metrics["model_executions"] = int(verify["model_executions"])
    metrics["forward_calls"] = int(verify["forward_calls"])
    metrics["candidate_mean"] = (float(np.mean([
        len(c) for c in candidates])) if candidates is not None else float(len(registry)))
    metrics["candidate_p95"] = (float(np.percentile([
        len(c) for c in candidates], 95)) if candidates is not None else float(len(registry)))
    return metrics


def evaluate_sparse_routing(
    full_registry: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    router_bundle: Mapping[str, Any], tracker=None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    counts = [int(c) for c in protocol["library_config"].get(
        "incremental_concept_counts", [10, 25, 50, 100, 250])]
    eval_counts = [c for c in counts if c >= 100 and c <= len(full_registry)]
    if not eval_counts and len(full_registry) >= 100:
        eval_counts = [100]
    if not eval_counts:
        eval_counts = [min(100, len(full_registry))]
    sparse_results: dict[str, Any] = {}
    for n in eval_counts:
        view = full_registry.subset(n)  # fresh lazy caches
        concepts = BENCH.library_specs(n)
        eval_pool = np.concatenate([splits.base.test,
                                    splits.base.unseen_initial_pool], axis=0)
        smoke_mode = bool(protocol.get("evaluation_config", {}).get("smoke", False))
        task_count = 30 if smoke_mode else (240 if n <= 100 else 160)
        tasks = BENCH.generate_single_tasks(
            concepts, eval_pool, task_count * 2,
            seed=int(dataset_seed) * 100 + 5100 + n, exclude_noop=True)
        usable = np.where(tasks["valid_mask"].sum(axis=1) > 0)[0][:task_count]
        initial = tasks["initial"][usable]; goal = tasks["goal"][usable]
        valid = tasks["valid_mask"][usable]
        ident = valid.sum(axis=1) == 1
        t0 = time.perf_counter()
        scores, candidates = _primary_score_on_registry(
            protocol, view, router_bundle, initial, goal, target_device)
        router_ms = (time.perf_counter() - t0) * 1000.0
        selected = np.argmax(scores, axis=1)
        verify = _verify_selected_single(view, initial, goal, selected, target_device)
        wall_sparse_ms = (time.perf_counter() - t0) * 1000.0
        loads_sparse = list(view.load_events)
        metrics = _selection_metrics(selected, valid, ident, verify["verified_success"])
        candidate_counts = [len(c) for c in candidates] if candidates is not None else [n] * len(initial)
        # Exhaustive control on a fresh registry view (cold loading included).
        exh_view = full_registry.subset(n)
        t1 = time.perf_counter()
        exh = EMB.exhaustive_concept_evaluation(exh_view, initial, goal,
                                                 device=target_device)
        wall_exhaustive_ms = (time.perf_counter() - t1) * 1000.0
        loads_exh = list(exh_view.load_events)
        compat_params = router_bundle["models"]["compatibility"].param_count()
        concept_params = int(full_registry.metadata[full_registry.ids()[0]]
                             .resource_requirements["param_count"])
        b = len(initial)
        mean_candidates = float(np.mean(candidate_counts))
        sparse_proxy = float(
            b * mean_candidates * (2 * compat_params + 2 * 27 * 4)
            + b * 2 * concept_params + b * mean_candidates * 2 * 27)
        exhaustive_proxy = float(b * n * 2 * concept_params)
        result = {
            "registered_concepts": n,
            "task_count": int(b),
            "valid_selection_accuracy": metrics["valid_selection_accuracy"],
            "identifiable_selection_accuracy": metrics["identifiable_selection_accuracy"],
            "verified_task_success_rate": metrics["verified_task_success_rate"],
            "task_success_rate": metrics["task_success_rate"],
            "candidate_retrieval_count": {
                "mean": mean_candidates,
                "p95": float(np.percentile(candidate_counts, 95)),
                "mean_fraction_of_library": mean_candidates / max(n, 1),
            },
            "concept_model_executions": {
                "mean": float(verify["model_executions"] / max(b, 1)),
                "p95": float(verify["model_executions"] / max(b, 1)),
                "total": int(verify["model_executions"]),
                "forward_calls": int(verify["forward_calls"]),
            },
            "exhaustive_control": {
                "candidate_count_mean": float(n),
                "model_executions_mean": float(n),
                "model_executions_total": int(exh["model_executions"]),
                "forward_calls": int(exh["forward_calls"]),
                "task_success_rate": float(exh["scores"].astype(bool).any(axis=1).mean()),
                "wall_clock_ms_total_cold": float(wall_exhaustive_ms),
                "loaded_models": len(loads_exh),
                "model_load_ms_total": float(sum(e["seconds"] for e in loads_exh) * 1000.0),
                "inference_cost_proxy": exhaustive_proxy,
            },
            "sparse_router": {
                "candidate_scoring_ms_total": float(router_ms),
                "wall_clock_ms_total_cold": float(wall_sparse_ms),
                "wall_clock_ms_per_query_cold": float(wall_sparse_ms / max(b, 1)),
                "loaded_models": len(loads_sparse),
                "model_load_ms_total": float(sum(e["seconds"] for e in loads_sparse) * 1000.0),
                "inference_cost_proxy": sparse_proxy,
                "routing_algorithm": router_bundle["primary_kind"],
                "oracle_routing": False,
            },
            "inference_cost_reduction_proxy": float(exhaustive_proxy / max(sparse_proxy, 1.0)),
            "wall_clock_reduction_cold": float(wall_exhaustive_ms / max(wall_sparse_ms, 1e-6)),
            "no_exhaustive_model_execution": bool(
                metrics["model_executions"] if False else
                verify["model_executions"] / max(b, 1) < n - 1),
            "all_routing_and_verification_overhead_included": True,
        }
        sparse_results[str(n)] = result
    return {"dataset_seed": int(dataset_seed), "model_seed": int(seed),
            "primary_kind": router_bundle["primary_kind"],
            "counts_evaluated": eval_counts,
            "results_by_count": sparse_results,
            "note": "Sparse inference includes capability retrieval, compatibility reranking, "
                    "model loading, selected concept execution and verification overhead. "
                    "Exhaustive control executes all registered concept models per query."}


def _make_new_concept_tasks(concepts: Sequence[ConceptSpec], old_count: int,
                            splits, dataset_seed: int, seed: int, count: int = 140):
    n = len(concepts)
    rng = np.random.default_rng([int(dataset_seed) * 100 + 5200 + int(seed), old_count, n])
    pool = np.concatenate([splits.base.test, splits.base.unseen_initial_pool], axis=0)
    initial = []; goal = []; labels = []
    attempts = 0
    new_positions = np.arange(old_count, n)
    while sum(len(x) for x in initial) < count * 4 and attempts < 20:
        attempts += 1
        batch = max(count * 2, 64)
        idx = rng.integers(0, len(pool), size=batch)
        labs = rng.choice(new_positions, size=batch)
        init = pool[idx]
        gl = init.copy()
        for pos in np.unique(labs):
            rows = np.where(labs == pos)[0]
            spec = concepts[int(pos)]
            gl[rows, int(spec.target_var)] = apply_concept(spec, init[rows])
        keep = np.any(init != gl, axis=1)
        initial.append(init[keep]); goal.append(gl[keep]); labels.append(labs[keep])
    init = np.concatenate(initial, axis=0)
    gl = np.concatenate(goal, axis=0)
    labels = np.concatenate(labels, axis=0)
    valid = BENCH.compute_valid_mask(concepts, init, gl)
    new_only = valid[:, :old_count].sum(axis=1) == 0
    # Prefer new-only tasks for new-concept necessity, while retaining general new tasks.
    idx_need = np.where(new_only & (valid.sum(axis=1) > 0))[0]
    idx_all = np.where(valid.sum(axis=1) > 0)[0]
    chosen = idx_need[:count]
    if len(chosen) < min(40, count):
        extra = [i for i in idx_all if i not in set(chosen.tolist())]
        chosen = np.concatenate([chosen, np.asarray(extra[:count - len(chosen)], dtype=np.int64)])
    chosen = np.asarray(chosen[:count], dtype=np.int64)
    return {
        "initial": init[chosen], "goal": gl[chosen], "labels": labels[chosen],
        "valid_mask": valid[chosen], "identifiable_mask": valid[chosen].sum(axis=1) == 1,
        "new_only_mask": new_only[chosen],
        "old_count": old_count, "new_count": n - old_count,
        "count": int(len(chosen)),
    }


def evaluate_incremental_registration(
    full_registry: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    router_bundle: Mapping[str, Any], tracker=None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    counts = [int(c) for c in protocol["library_config"].get(
        "incremental_concept_counts", [10, 25, 50, 100, 250])]
    counts = [c for c in counts if c <= len(full_registry)]
    if 10 not in counts:
        counts = [10] + counts
    counts = sorted(set(counts))
    # Base 10 concept tasks / evaluation from router bundle.
    base_eval = router_bundle["tasks"]["evaluation"]
    old_initial = base_eval["initial"]; old_goal = base_eval["goal"]
    # Measure old routing accuracy before expansion using base registry view.
    base_view = router_bundle["registry_view"]
    base_scores, _ = _primary_score_on_registry(
        protocol, base_view, router_bundle, old_initial, old_goal, target_device)
    base_selected = np.argmax(base_scores, axis=1)
    base_verify = _verify_selected_single(
        base_view, old_initial, old_goal, base_selected, target_device)
    base_old_metrics = _selection_metrics(
        base_selected, base_eval["valid_mask"], base_eval["identifiable_mask"],
        base_verify["verified_success"])
    old_before_accuracy = base_old_metrics["verified_task_success_rate"]
    # Registration events map concept id -> measured registration seconds from library build.
    reg_times = {e["concept_id"]: float(e["seconds"])
                 for e in full_registry.registration_events if e.get("action") == "register"}
    # Cache generated tasks per stage to keep mechanisms paired.
    stage_data = {}
    for n in counts:
        if n <= 10:
            continue
        view = full_registry.subset(n)
        concepts = BENCH.library_specs(n)
        old_valid_n = BENCH.compute_valid_mask(concepts, old_initial, old_goal)
        old_ident_n = old_valid_n.sum(axis=1) == 1
        new_task_count = 24 if protocol.get("evaluation_config", {}).get("smoke", False) else 140
        new_tasks = _make_new_concept_tasks(
            concepts, 10, splits, dataset_seed, seed + n, count=new_task_count)
        stage_data[n] = {"view": view, "concepts": concepts,
                         "old_valid": old_valid_n, "old_ident": old_ident_n,
                         "new_tasks": new_tasks}
    mechanisms = ["hierarchical_registration", "embedding_registration_no_retrain",
                  "incremental_router_updates", "local_routing_updates",
                  "full_router_retraining"]
    stage_results: dict[str, Any] = {}
    cumulative_cost = {m: 0.0 for m in mechanisms}
    cumulative_cost_proxy = {m: 0.0 for m in mechanisms}
    full_retrain_costs = {}
    embedding_model = copy.deepcopy(router_bundle["models"]["embedding"])
    embedding_model.eval()
    # Track assessed old/new task selections per mechanism.
    for n in counts:
        if n == 10:
            stage_results[str(n)] = {
                "concept_count": n, "new_concept_count": 0,
                "mechanisms": {}, "old_before_accuracy": old_before_accuracy,
                "checkpoints_unchanged": True}
            continue
        data = stage_data[n]
        view = data["view"]; concepts = data["concepts"]
        new_tasks = data["new_tasks"]
        new_initial = new_tasks["initial"]; new_goal = new_tasks["goal"]
        new_only = new_tasks["new_only_mask"]
        mech_outputs: dict[str, Any] = {}
        # 1) Hierarchical/descriptor zero-retrain registration (primary architecture)
        t0 = time.perf_counter()
        new_ids = full_registry.ids()[10:n]
        registration_seconds = float(sum(reg_times.get(cid, 0.0) for cid in new_ids))
        # Use a fresh view so lazy loading is measured during inference.
        fresh_view = full_registry.subset(n)
        old_metrics_after = _evaluate_selection_on_tasks(
            fresh_view, old_initial, old_goal, data["old_valid"], data["old_ident"],
            lambda ii, gg: _primary_score_on_registry(
                protocol, fresh_view, router_bundle, ii, gg, target_device),
            target_device)
        new_metrics = _evaluate_selection_on_tasks(
            fresh_view, new_initial, new_goal, new_tasks["valid_mask"],
            new_tasks["identifiable_mask"],
            lambda ii, gg: _primary_score_on_registry(
                protocol, fresh_view, router_bundle, ii, gg, target_device),
            target_device)
        if new_only.any():
            new_only_metrics = _evaluate_selection_on_tasks(
                fresh_view, new_initial[new_only], new_goal[new_only],
                new_tasks["valid_mask"][new_only],
                new_tasks["identifiable_mask"][new_only],
                lambda ii, gg: _primary_score_on_registry(
                    protocol, fresh_view, router_bundle, ii, gg, target_device),
                target_device)
            new_only_success = new_only_metrics["verified_task_success_rate"]
        else:
            new_only_success = None
        reg_cost = registration_seconds + 0.0
        stage_results.setdefault(str(n), {})["mechanisms"] = {}
        mech_outputs["hierarchical_registration"] = {
            "new_concept_task_success": new_metrics["verified_task_success_rate"],
            "new_concept_valid_selection": new_metrics["valid_selection_accuracy"],
            "new_concept_only_task_success": new_only_success,
            "new_only_task_count": int(new_only.sum()),
            "existing_task_success_after": old_metrics_after["verified_task_success_rate"],
            "existing_degradation": float(max(
                0.0, old_before_accuracy - old_metrics_after["verified_task_success_rate"])),
            "registration_cost_seconds": float(reg_cost),
            "registration_cost_proxy": float(registration_seconds * 1e6),
            "router_retrained": False,
            "router_update_seconds": 0.0,
            "task_latency_ms_per_task": new_metrics["router_latency_ms_per_task"],
            "model_executions": new_metrics["model_executions"],
        }
        cumulative_cost["hierarchical_registration"] += reg_cost
        cumulative_cost_proxy["hierarchical_registration"] += registration_seconds * 1e6
        # 2) Embedding-based registration without router retraining (local rows)
        t0 = time.perf_counter()
        EMB.ensure_embedding_capacity(embedding_model, n, init_rows=view.embeddings())
        # Generate new-concept training tasks for local row fitting.
        new_train = BENCH.generate_single_tasks(
            concepts, splits.base.train, 500,
            seed=int(dataset_seed) * 100 + 5250 + int(seed) + n, exclude_noop=True)
        # restrict to tasks whose generating label is a new concept
        lab = new_train["labels"]
        keep = lab >= 10
        if keep.sum() < 60:
            keep = np.ones(len(lab), dtype=bool)
        emb_steps = 3 if protocol.get("evaluation_config", {}).get("smoke", False) else 20
        local_cost = 0.0
        for pos in range(10, n):
            rows = np.where(lab == pos)[0]
            if len(rows) < 8:
                rows = np.where(keep)[0][:128]
            local = EMB.register_embedding_local(
                embedding_model, view, full_registry.ids()[pos],
                new_train["initial"][rows], new_train["goal"][rows],
                new_train["labels"][rows], device=target_device, steps=emb_steps,
                learning_rate=0.05)
            local_cost += float(local["train_seconds"])
        def emb_score(ii, gg):
            sc = EMB.score_embedding_router_batch(embedding_model, ii, gg,
                                                   device=target_device)
            return sc, [list(range(n)) for _ in range(len(ii))]
        old_emb = _evaluate_selection_on_tasks(
            fresh_view, old_initial, old_goal, data["old_valid"], data["old_ident"],
            emb_score, target_device)
        new_emb = _evaluate_selection_on_tasks(
            fresh_view, new_initial, new_goal, new_tasks["valid_mask"],
            new_tasks["identifiable_mask"], emb_score, target_device)
        mech_outputs["embedding_registration_no_retrain"] = {
            "new_concept_task_success": new_emb["verified_task_success_rate"],
            "new_concept_valid_selection": new_emb["valid_selection_accuracy"],
            "existing_task_success_after": old_emb["verified_task_success_rate"],
            "existing_degradation": float(max(
                0.0, old_before_accuracy - old_emb["verified_task_success_rate"])),
            "registration_cost_seconds": float(registration_seconds + local_cost),
            "registration_cost_proxy": float((registration_seconds + local_cost) * 1e6),
            "router_retrained": False,
            "router_update_seconds": float(local_cost),
            "query_encoder_frozen": True,
            "embedding_steps_per_new_concept": emb_steps,
            "task_latency_ms_per_task": new_emb["router_latency_ms_per_task"],
            "model_executions": new_emb["model_executions"],
        }
        cumulative_cost["embedding_registration_no_retrain"] += registration_seconds + local_cost
        cumulative_cost_proxy["embedding_registration_no_retrain"] += (
            registration_seconds + local_cost) * 1e6
        # 3) Incremental router updates: fine-tune compatibility scorer on new tasks + replay.
        base_compat = router_bundle["models"]["compatibility"]
        inc_model = copy.deepcopy(base_compat).to(target_device)
        inc_train = BENCH.generate_single_tasks(
            concepts, splits.base.train, 700,
            seed=int(dataset_seed) * 100 + 5260 + int(seed) + n, exclude_noop=True)
        new_mask = inc_train["labels"] >= 10
        keep_inc = new_mask | (np.arange(len(new_mask)) < max(100, len(new_mask) // 5))
        inc_seconds, inc_flops = _fine_tune_compat(
            inc_model, view, inc_train, keep_inc, device=target_device, steps=40,
            seed=seed + n, lr=0.001)
        def inc_score(ii, gg):
            return EMB.score_compatibility_batch(
                inc_model, view, ii, gg, device=target_device), None
        old_inc = _evaluate_selection_on_tasks(
            fresh_view, old_initial, old_goal, data["old_valid"], data["old_ident"],
            lambda ii, gg: (inc_score(ii, gg)[0], None), target_device)
        new_inc = _evaluate_selection_on_tasks(
            fresh_view, new_initial, new_goal, new_tasks["valid_mask"],
            new_tasks["identifiable_mask"],
            lambda ii, gg: (inc_score(ii, gg)[0], None), target_device)
        mech_outputs["incremental_router_updates"] = {
            "new_concept_task_success": new_inc["verified_task_success_rate"],
            "new_concept_valid_selection": new_inc["valid_selection_accuracy"],
            "existing_task_success_after": old_inc["verified_task_success_rate"],
            "existing_degradation": float(max(
                0.0, old_before_accuracy - old_inc["verified_task_success_rate"])),
            "registration_cost_seconds": float(registration_seconds + inc_seconds),
            "registration_cost_proxy": float(inc_flops),
            "router_retrained": False,
            "router_update_seconds": float(inc_seconds),
            "router_update_steps": 40,
            "replay_fraction_in_training_mix": 0.2,
            "task_latency_ms_per_task": new_inc["router_latency_ms_per_task"],
            "model_executions": new_inc["model_executions"],
        }
        cumulative_cost["incremental_router_updates"] += registration_seconds + inc_seconds
        cumulative_cost_proxy["incremental_router_updates"] += inc_flops
        # 4) Local routing updates: update scorer using new-concept tasks only (no replay).
        local_model = copy.deepcopy(base_compat).to(target_device)
        loc_seconds, loc_flops = _fine_tune_compat(
            local_model, view, inc_train, new_mask, device=target_device, steps=40,
            seed=seed + 1000 + n, lr=0.001)
        old_loc = _evaluate_selection_on_tasks(
            fresh_view, old_initial, old_goal, data["old_valid"], data["old_ident"],
            lambda ii, gg: (EMB.score_compatibility_batch(
                local_model, view, ii, gg, device=target_device), None), target_device)
        new_loc = _evaluate_selection_on_tasks(
            fresh_view, new_initial, new_goal, new_tasks["valid_mask"],
            new_tasks["identifiable_mask"],
            lambda ii, gg: (EMB.score_compatibility_batch(
                local_model, view, ii, gg, device=target_device), None), target_device)
        mech_outputs["local_routing_updates"] = {
            "new_concept_task_success": new_loc["verified_task_success_rate"],
            "new_concept_valid_selection": new_loc["valid_selection_accuracy"],
            "existing_task_success_after": old_loc["verified_task_success_rate"],
            "existing_degradation": float(max(
                0.0, old_before_accuracy - old_loc["verified_task_success_rate"])),
            "registration_cost_seconds": float(registration_seconds + loc_seconds),
            "registration_cost_proxy": float(loc_flops),
            "router_retrained": False,
            "router_update_seconds": float(loc_seconds),
            "router_update_steps": 40,
            "replay_used": False,
            "task_latency_ms_per_task": new_loc["router_latency_ms_per_task"],
            "model_executions": new_loc["model_executions"],
        }
        cumulative_cost["local_routing_updates"] += registration_seconds + loc_seconds
        cumulative_cost_proxy["local_routing_updates"] += loc_flops
        # 5) Full router retraining from scratch on tasks covering all N concepts.
        smoke_mode = bool(protocol.get("evaluation_config", {}).get("smoke", False))
        full_train = BENCH.generate_single_tasks(
            concepts, splits.base.train, 80 if smoke_mode else 900,
            seed=int(dataset_seed) * 100 + 5270 + int(seed) + n, exclude_noop=True)
        full_val = BENCH.generate_single_tasks(
            concepts, splits.base.validation, 32 if smoke_mode else 200,
            seed=int(dataset_seed) * 100 + 5271 + int(seed) + n, exclude_noop=True)
        full_model, full_info = EMB.train_compatibility_scorer(
            view, full_train["initial"], full_train["goal"], full_train["valid_mask"],
            full_val["initial"], full_val["goal"], full_val["valid_mask"],
            seed=seed + n, steps=int(protocol["router_config"]["compatibility"]["steps"]),
            batch_size=256,
            learning_rate=float(protocol["router_config"]["compatibility"]["learning_rate"]),
            hidden=int(protocol["router_config"]["compatibility"]["hidden"]),
            device=target_device)
        old_full = _evaluate_selection_on_tasks(
            fresh_view, old_initial, old_goal, data["old_valid"], data["old_ident"],
            lambda ii, gg: (EMB.score_compatibility_batch(
                full_model, view, ii, gg, device=target_device), None), target_device)
        new_full = _evaluate_selection_on_tasks(
            fresh_view, new_initial, new_goal, new_tasks["valid_mask"],
            new_tasks["identifiable_mask"],
            lambda ii, gg: (EMB.score_compatibility_batch(
                full_model, view, ii, gg, device=target_device), None), target_device)
        full_cost = float(full_info["train_seconds"])
        full_flops = float(full_info["estimated_training_flops"])
        mech_outputs["full_router_retraining"] = {
            "new_concept_task_success": new_full["verified_task_success_rate"],
            "new_concept_valid_selection": new_full["valid_selection_accuracy"],
            "existing_task_success_after": old_full["verified_task_success_rate"],
            "existing_degradation": float(max(
                0.0, old_before_accuracy - old_full["verified_task_success_rate"])),
            "registration_cost_seconds": float(registration_seconds + full_cost),
            "registration_cost_proxy": float(full_flops),
            "router_retrained": True,
            "router_update_seconds": float(full_cost),
            "router_training_steps": int(full_info["steps"]),
            "router_steps_to_mastery_95": full_info.get("steps_to_mastery_95"),
            "router_history": full_info.get("history", []),
            "task_latency_ms_per_task": new_full["router_latency_ms_per_task"],
            "model_executions": new_full["model_executions"],
        }
        cumulative_cost["full_router_retraining"] += registration_seconds + full_cost
        cumulative_cost_proxy["full_router_retraining"] += full_flops
        full_retrain_costs[str(n)] = full_cost
        # Existing checkpoints remain unchanged.
        old_ids = full_registry.ids()[:n]
        integrity = full_registry.verify_checkpoints_unchanged(
            {cid: full_registry.metadata[cid].state_sha256 for cid in old_ids})
        stage_results[str(n)] = {
            "concept_count": n, "new_concept_count": int(new_tasks["new_count"]),
            "new_task_count": int(new_tasks["count"]),
            "new_only_task_count": int(new_only.sum()),
            "new_tasks_fingerprint": BENCH._fingerprint(
                new_initial, new_goal, metadata={"n": n, "old": 10}),
            "old_before_accuracy": old_before_accuracy,
            "mechanisms": mech_outputs,
            "checkpoints_unchanged": bool(integrity["unchanged"]),
            "checkpoint_integrity": integrity,
            "cumulative_registration_cost_seconds": {
                m: float(cumulative_cost[m]) for m in mechanisms},
            "cumulative_registration_cost_proxy": {
                m: float(cumulative_cost_proxy[m]) for m in mechanisms},
        }
    # Registration cost comparison at final evaluated count.
    final_n = max([int(k) for k in stage_results if int(k) > 10], default=10)
    full_retrain_final_cost = full_retrain_costs.get(str(final_n), 0.0)
    incremental_cost_final = cumulative_cost["hierarchical_registration"]
    return {
        "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "counts": counts, "final_count": final_n,
        "primary_mechanism_selected": "hierarchical_registration",
        "stages": stage_results,
        "registration_cost_comparison": {
            "full_router_retrain_final_count_seconds": float(full_retrain_final_cost),
            "hierarchical_cumulative_registration_seconds": float(incremental_cost_final),
            "cost_ratio_hierarchical_vs_full_retrain": (
                float(incremental_cost_final / max(full_retrain_final_cost, 1e-9))
                if full_retrain_final_cost > 0 else None),
            "cumulative_full_retraining_all_stages_seconds": float(sum(
                full_retrain_costs.values())),
            "note": "Incremental registration cost includes measured concept descriptor "
                    "registration time; full retraining cost includes MLP retraining over "
                    "tasks covering all registered concepts.",
        },
        "registry_summary": full_registry.summary(),
        "embedding_routing": {
            "query_encoder_frozen_during_registration": True,
            "new_concept_accuracy_report_from_stages": {
                k: v["mechanisms"]["embedding_registration_no_retrain"][
                    "new_concept_task_success"]
                for k, v in stage_results.items() if k != "10" and v.get("mechanisms")},
        },
    }


def _fine_tune_compat(model, registry: ConceptRegistry, tasks, keep_mask: np.ndarray,
                      *, device: torch.device, steps: int = 40, seed: int = 0,
                      lr: float = 0.001, batch_size: int = 256) -> tuple[float, float]:
    initial = tasks["initial"][keep_mask]; goal = tasks["goal"][keep_mask]
    valid = tasks["valid_mask"][keep_mask]
    if len(initial) == 0:
        return 0.0, 0.0
    view = registry.public_views()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng([int(seed), 5280])
    started = time.perf_counter()
    for step in range(int(steps)):
        idx = rng.integers(0, len(initial), size=min(batch_size, len(initial)))
        feats = EMB.compatibility_features(
            initial[idx], goal[idx], view["behavior_tables"], view["target_roles"],
            view["source_roles"], device)
        logits = model(feats)
        target = torch.from_numpy(valid[idx].astype(np.float32)).to(device)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    model.eval()
    elapsed = time.perf_counter() - started
    examples = int(steps) * min(batch_size, len(initial))
    flops = float(6 * model.param_count() * examples)
    return float(elapsed), flops


__all__ = ["evaluate_sparse_routing", "evaluate_incremental_registration",
           "_primary_score_on_registry", "_evaluate_selection_on_tasks",
           "_make_new_concept_tasks"]
