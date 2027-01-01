"""M3 routing, planning, role and knowledge-gap experiment runners."""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from seedcode.meshconcept.m22.world import VOCAB_SIZE, apply_concept
from seedcode.meshconcept.m3 import benchmarks as BENCH
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3 import knowledge_gap as KG
from seedcode.meshconcept.m3 import planner as PLAN
from seedcode.meshconcept.m3 import role_binding as ROLE
from seedcode.meshconcept.m3.registry import ConceptRegistry


def _verify_selected_single(
    registry: ConceptRegistry, initial: np.ndarray, goal: np.ndarray,
    selected: np.ndarray, device: torch.device,
) -> dict[str, Any]:
    b = len(initial); n = len(registry)
    if b == 0:
        return {"verified_success": np.zeros(0, dtype=bool), "model_executions": 0,
                "forward_calls": 0, "latency_ms": 0.0}
    selected = np.asarray(selected, dtype=np.int64)
    initial = np.asarray(initial, dtype=np.int64); goal = np.asarray(goal, dtype=np.int64)
    success = np.zeros(b, dtype=bool)
    started = time.perf_counter(); forward_calls = 0
    for pos in np.unique(selected):
        if int(pos) < 0 or int(pos) >= n:
            continue
        rows = np.where(selected == int(pos))[0]
        cid = registry.ids()[int(pos)]
        meta = registry.metadata[cid]
        t = int(meta.target_role); s = int(meta.source_role)
        local = np.stack([initial[rows, t], initial[rows, s]], axis=1)
        import torch.nn.functional as F
        x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                       F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1
                      ).float().to(device)
        model = registry.load_model(cid, device)
        with torch.inference_mode():
            pred = torch.argmax(model(x), dim=1).cpu().numpy()
        nxt = initial[rows].copy(); nxt[:, t] = pred
        success[rows] = np.all(nxt == goal[rows], axis=1)
        forward_calls += 1
    return {"verified_success": success, "model_executions": int(b),
            "forward_calls": int(forward_calls),
            "latency_ms": (time.perf_counter() - started) * 1000.0}


def _selection_metrics(selected: np.ndarray, valid_mask: np.ndarray,
                       identifiable_mask: np.ndarray, verified: np.ndarray) -> dict[str, Any]:
    pred_valid = np.asarray([valid_mask[i, int(selected[i])] for i in range(len(selected))],
                            dtype=bool)
    unique_acc = (float(pred_valid[identifiable_mask].mean())
                  if identifiable_mask.any() else 0.0)
    return {
        "valid_selection_accuracy": float(pred_valid.mean()) if len(pred_valid) else 0.0,
        "identifiable_selection_accuracy": unique_acc,
        "verified_task_success_rate": float(verified.mean()) if len(verified) else 0.0,
        "task_success_rate": float(verified.mean()) if len(verified) else 0.0,
        "selection_counts": int(identifiable_mask.sum()),
    }


def _router_tasks(registry_view: ConceptRegistry, splits, protocol_for_seed, *,
                  dataset_seed: int, seed: int) -> dict[str, Any]:
    concepts = BENCH.library_specs(len(registry_view))
    counts = protocol_for_seed["router_config"]["training_tasks"]
    eval_counts = protocol_for_seed["router_config"]["evaluation_tasks"]
    train = BENCH.generate_single_tasks(
        concepts, splits.base.train, int(counts["train_count"]),
        seed=int(dataset_seed) * 100 + 3500 + int(seed), exclude_noop=True)
    val = BENCH.generate_single_tasks(
        concepts, splits.base.validation, int(counts["validation_count"]),
        seed=int(dataset_seed) * 100 + 3501 + int(seed), exclude_noop=True)
    eval_pool = np.concatenate([splits.base.test, splits.base.unseen_initial_pool], axis=0)
    eval_tasks = BENCH.generate_single_tasks(
        concepts, eval_pool, int(eval_counts["single_count"]) * 3,
        seed=int(dataset_seed) * 100 + 3502, exclude_noop=True)
    # Keep a paired evaluation set with enough identifiable (unique-valid) tasks.
    usable = np.where(eval_tasks["valid_mask"].sum(axis=1) > 0)[0]
    unique = [i for i in usable if int(eval_tasks["valid_mask"][i].sum()) == 1]
    nonunique = [i for i in usable if int(eval_tasks["valid_mask"][i].sum()) != 1]
    min_unique = int(eval_counts.get("identifiable_min", 120))
    chosen_unique = unique[:max(min_unique, int(eval_counts["single_count"]) // 2)]
    chosen_all = usable[:int(eval_counts["single_count"])]
    # Ensure at least min_unique unique tasks are present in evaluation indices.
    chosen = list(dict.fromkeys(
        list(chosen_all.tolist()) + list(chosen_unique)))[:int(
        eval_counts["single_count"])]
    if len(chosen) < int(eval_counts["single_count"]):
        extra = [i for i in range(len(eval_tasks["initial"])) if i not in set(chosen)]
        chosen.extend(extra[:int(eval_counts["single_count"]) - len(chosen)])
    chosen = np.asarray(chosen, dtype=np.int64)
    eval_filtered = {
        "initial": eval_tasks["initial"][chosen],
        "goal": eval_tasks["goal"][chosen],
        "labels": eval_tasks["labels"][chosen],
        "valid_mask": eval_tasks["valid_mask"][chosen],
        "identifiable_mask": eval_tasks["valid_mask"][chosen].sum(axis=1) == 1,
        "fingerprint": eval_tasks["fingerprint"],
    }
    return {"train": train, "validation": val, "evaluation": eval_filtered}


def train_and_evaluate_routers(
    registry_view: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    tracker=None, tasks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    router_cfg = protocol["router_config"]
    tasks = dict(tasks or _router_tasks(registry_view, splits, protocol,
                                        dataset_seed=dataset_seed, seed=seed))
    train = tasks["train"]; val = tasks["validation"]; ev = tasks["evaluation"]
    init_train, goal_train, valid_train, labels_train = (
        train["initial"], train["goal"], train["valid_mask"], train["labels"])
    init_val, goal_val, valid_val = val["initial"], val["goal"], val["valid_mask"]
    # ---------------------------------------------------------------- compatibility scorer
    compat_cfg = router_cfg["compatibility"]
    compat_model, compat_info = EMB.train_compatibility_scorer(
        registry_view, init_train, goal_train, valid_train,
        init_val, goal_val, valid_val, seed=seed,
        steps=int(compat_cfg["steps"]), batch_size=int(compat_cfg["batch_size"]),
        learning_rate=float(compat_cfg["learning_rate"]),
        hidden=int(compat_cfg["hidden"]), device=target_device)
    # ---------------------------------------------------------------- embedding router
    emb_cfg = router_cfg["embedding"]
    emb_model, emb_info = EMB.train_embedding_router(
        registry_view, init_train, goal_train, labels_train,
        init_val, goal_val, valid_val, seed=seed,
        steps=int(emb_cfg["steps"]), batch_size=int(emb_cfg["batch_size"]),
        learning_rate=float(emb_cfg["learning_rate"]), device=target_device)
    # ---------------------------------------------------------------- classifier router
    cls_cfg = router_cfg["classifier"]
    cls_model, cls_info = EMB.train_classifier_router(
        registry_view, init_train, goal_train, labels_train,
        init_val, goal_val, valid_val, seed=seed,
        steps=int(cls_cfg["steps"]), batch_size=int(cls_cfg["batch_size"]),
        learning_rate=float(cls_cfg["learning_rate"]), device=target_device)
    # ---------------------------------------------------------------- KNN retriever
    knn_cfg = router_cfg["knn"]
    knn = EMB.KNNConceptRetriever(
        EMB.task_query_features_np(init_train, goal_train), labels_train,
        k=int(knn_cfg["k"]), metric=knn_cfg.get("metric", "cosine"))
    eval_init, eval_goal = ev["initial"], ev["goal"]
    valid = ev["valid_mask"]; ident = ev["identifiable_mask"]
    n = len(registry_view)
    results: dict[str, Any] = {}
    trained_models = {
        "compatibility": compat_model, "embedding": emb_model, "classifier": cls_model,
        "knn": knn, "compatibility_info": compat_info, "embedding_info": emb_info,
        "classifier_info": cls_info,
    }

    def evaluated_router(name: str, scores: np.ndarray, *, candidate_lists,
                         model_executions_per_query: float, forward_calls_hint: int,
                         training_info: Mapping[str, Any], counted_as_learned: bool = True,
                         extra_cost: Mapping[str, Any] | None = None) -> dict[str, Any]:
        scores_arr = np.asarray(scores, dtype=np.float64)
        selected = np.argmax(scores_arr, axis=1)
        started = time.perf_counter()
        verification = _verify_selected_single(
            registry_view, eval_init, eval_goal, selected, target_device)
        verify_ms = (time.perf_counter() - started) * 1000.0
        metrics = _selection_metrics(selected, valid, ident,
                                     verification["verified_success"])
        metrics["oracle_reference"] = not counted_as_learned
        metrics["counted_as_learned"] = counted_as_learned
        candidate_counts = [len(c) for c in candidate_lists] if candidate_lists is not None else [n] * len(eval_init)
        result = {
            "architecture": name, **metrics,
            "candidate_retrieval_count": {
                "mean": float(np.mean(candidate_counts)),
                "p95": float(np.percentile(candidate_counts, 95)),
                "mean_fraction_of_library": float(np.mean(candidate_counts) / max(n, 1)),
            },
            "concept_model_executions": {
                "mean": float(model_executions_per_query),
                "p95": float(model_executions_per_query),
                "total": int(round(model_executions_per_query * len(eval_init))),
            },
            "forward_calls": int(forward_calls_hint),
            "latency_ms_per_query": float((verify_ms + float(
                (extra_cost or {}).get("router_ms", 0.0))) / max(len(eval_init), 1)),
            "training": dict(training_info) if training_info else {
                "architecture": name, "steps": 0, "param_count": 0,
                "estimated_training_flops": 0.0, "train_seconds": 0.0,
                "history": []},
            "extra_cost": dict(extra_cost or {}),
            "selected_concept_indices": selected.tolist(),
        }
        results[name] = result
        return result

    # 1 random selection (deterministic; no concept ids as input)
    rng = np.random.default_rng([int(seed), 3550])
    random_scores = np.zeros((len(eval_init), n), dtype=np.float64)
    random_sel = rng.integers(0, n, size=len(eval_init))
    random_scores[np.arange(len(eval_init)), random_sel] = 1.0
    evaluated_router("random", random_scores, candidate_lists=None,
                     model_executions_per_query=1.0, forward_calls_hint=n,
                     training_info={"architecture": "random", "steps": 0,
                                    "param_count": 0, "estimated_training_flops": 0.0,
                                    "train_seconds": 0.0, "history": []})
    # 2 exhaustive concept evaluation control
    ex = EMB.exhaustive_concept_evaluation(
        registry_view, eval_init, eval_goal, device=target_device)
    ex_selected = ex["selected_indices"]
    ex_valid = np.asarray([valid[i, int(ex_selected[i])] for i in range(len(ex_selected))])
    ex_hit_any = ex["scores"].astype(bool).any(axis=1)
    ex_metrics = {
        "valid_selection_accuracy": float(ex_valid.mean()),
        "identifiable_selection_accuracy": float(ex_valid[ident].mean()) if ident.any() else 0.0,
        "verified_task_success_rate": float(ex_hit_any.mean()),
        "task_success_rate": float(ex_hit_any.mean()),
        "selection_counts": int(ident.sum()),
    }
    results["exhaustive_concept_evaluation"] = {
        "architecture": "exhaustive_concept_evaluation", **ex_metrics,
        "oracle_reference": False, "counted_as_learned": False,
        "candidate_retrieval_count": {"mean": float(n), "p95": float(n),
                                      "mean_fraction_of_library": 1.0},
        "concept_model_executions": {"mean": float(n), "p95": float(n),
                                     "total": int(ex["model_executions"])},
        "forward_calls": int(ex["forward_calls"]),
        "latency_ms_per_query": float(ex["latency_ms_per_query"]),
        "training": {"architecture": "exhaustive_control", "steps": 0, "param_count": 0,
                     "estimated_training_flops": 0.0, "train_seconds": 0.0, "history": []},
        "extra_cost": {"execution_measured_ms_total": ex["latency_ms_total"]},
        "selected_concept_indices": ex_selected.tolist(),
    }
    # 3 KNN retrieval
    knn_scores = knn.predict_scores(eval_init, eval_goal, n)
    evaluated_router("nearest_neighbor_retrieval", knn_scores, candidate_lists=None,
                     model_executions_per_query=1.0, forward_calls_hint=n,
                     training_info={"architecture": "knn", "steps": 0, "param_count": 0,
                                    "reference_examples": len(init_train),
                                    "estimated_training_flops": 0.0,
                                    "train_seconds": 0.0, "history": []})
    # 4 embedding similarity
    t0 = time.perf_counter()
    emb_scores = EMB.score_embedding_router_batch(emb_model, eval_init, eval_goal,
                                                   device=target_device)
    emb_router_ms = (time.perf_counter() - t0) * 1000.0
    evaluated_router("learned_embedding_similarity", emb_scores, candidate_lists=None,
                     model_executions_per_query=1.0, forward_calls_hint=n,
                     training_info=emb_info,
                     extra_cost={"router_ms": emb_router_ms})
    # 5 lightweight neural classifier
    t0 = time.perf_counter()
    cls_scores = EMB.score_classifier_batch(cls_model, eval_init, eval_goal,
                                             device=target_device)
    cls_ms = (time.perf_counter() - t0) * 1000.0
    evaluated_router("lightweight_neural_classifier", cls_scores, candidate_lists=None,
                     model_executions_per_query=1.0, forward_calls_hint=n,
                     training_info=cls_info, extra_cost={"router_ms": cls_ms})
    # 6 learned query-to-concept compatibility scoring (all candidates)
    t0 = time.perf_counter()
    compat_scores = EMB.score_compatibility_batch(
        compat_model, registry_view, eval_init, eval_goal, device=target_device)
    compat_ms = (time.perf_counter() - t0) * 1000.0
    evaluated_router("learned_compatibility_scoring", compat_scores, candidate_lists=None,
                     model_executions_per_query=1.0, forward_calls_hint=n,
                     training_info=compat_info, extra_cost={"router_ms": compat_ms})
    # 7 hierarchical retrieval + reranking (role/capability hierarchy)
    hier_cfg = router_cfg["hierarchical"]
    hierarchical = EMB.HierarchicalRetrievalRouter(
        compatibility_model=compat_model, top_k=int(hier_cfg.get("top_k", 1)),
        use_role_retrieval=bool(hier_cfg.get("use_role_retrieval", True)))
    t0 = time.perf_counter()
    hier_scores, hier_candidates = hierarchical.score(
        registry_view, eval_init, eval_goal, device=target_device)
    hier_ms = (time.perf_counter() - t0) * 1000.0
    evaluated_router("hierarchical_compatibility_retrieval", hier_scores,
                     candidate_lists=hier_candidates,
                     model_executions_per_query=1.0, forward_calls_hint=1,
                     training_info=compat_info, extra_cost={"router_ms": hier_ms,
                                                          "retrieval": "changed-target-role hierarchy"})
    # 8 hybrid retrieval + reranking
    hybrid_cfg = router_cfg["hybrid"]
    hybrid = EMB.HybridRetrievalRerankRouter(
        emb_model, compat_model, retrieval_k=int(hybrid_cfg.get("retrieval_k", 5)))
    t0 = time.perf_counter()
    hybrid_scores, hybrid_candidates = hybrid.score(
        registry_view, eval_init, eval_goal, device=target_device)
    hybrid_ms = (time.perf_counter() - t0) * 1000.0
    evaluated_router("hybrid_retrieval_reranking", hybrid_scores,
                     candidate_lists=hybrid_candidates,
                     model_executions_per_query=1.0, forward_calls_hint=1,
                     training_info=compat_info,
                     extra_cost={"router_ms": hybrid_ms,
                                 "retrieval_k": int(hybrid_cfg.get("retrieval_k", 5))})
    # Oracle reference (upper bound only; never counted as learned)
    oracle_selected = ev["labels"].astype(np.int64)
    oracle_verification = _verify_selected_single(
        registry_view, eval_init, eval_goal, oracle_selected, target_device)
    oracle_metrics = _selection_metrics(oracle_selected, valid, ident,
                                        oracle_verification["verified_success"])
    results["oracle_reference"] = {
        "architecture": "oracle_reference", **oracle_metrics,
        "oracle_reference": True, "counted_as_learned": False,
        "candidate_retrieval_count": {"mean": 1.0, "p95": 1.0,
                                      "mean_fraction_of_library": 1.0 / n},
        "concept_model_executions": {"mean": 1.0, "p95": 1.0,
                                     "total": len(eval_init)},
        "forward_calls": oracle_verification["forward_calls"],
        "latency_ms_per_query": float(oracle_verification["latency_ms"] /
                                      max(len(eval_init), 1)),
        "training": {"architecture": "oracle_reference", "steps": 0, "param_count": 0,
                     "estimated_training_flops": 0.0, "train_seconds": 0.0, "history": []},
        "extra_cost": {"note": "Oracle concept identities used only as upper reference; "
                               "never counted as learned routing."},
        "selected_concept_indices": oracle_selected.tolist(),
    }
    # ---------------------------------------------------------------- primary router
    primary_kind = str(router_cfg.get("primary_router", "hierarchical_compatibility_retrieval"))
    alias = {
        "hierarchical": "hierarchical_compatibility_retrieval",
        "hierarchical_compatibility": "hierarchical_compatibility_retrieval",
        "compatibility": "learned_compatibility_scoring",
        "compatibility_scorer": "learned_compatibility_scoring",
        "embedding": "learned_embedding_similarity",
        "embedding_similarity": "learned_embedding_similarity",
        "classifier": "lightweight_neural_classifier",
        "knn": "nearest_neighbor_retrieval",
        "hybrid": "hybrid_retrieval_reranking",
        "hybrid_retrieval_rerank": "hybrid_retrieval_reranking",
    }
    primary_kind = alias.get(primary_kind, primary_kind)
    if primary_kind not in results:
        raise ValueError(f"unsupported primary router kind: {primary_kind}")

    def primary_score_fn(initial: np.ndarray, goal: np.ndarray) -> np.ndarray:
        if primary_kind == "hierarchical_compatibility_retrieval":
            s, _ = hierarchical.score(registry_view, initial, goal, device=target_device)
            return np.asarray(s, dtype=np.float64)
        if primary_kind == "learned_compatibility_scoring":
            return EMB.score_compatibility_batch(
                compat_model, registry_view, initial, goal, device=target_device)
        if primary_kind == "hybrid_retrieval_reranking":
            s, _ = hybrid.score(registry_view, initial, goal, device=target_device)
            return np.asarray(s, dtype=np.float64)
        if primary_kind == "learned_embedding_similarity":
            return EMB.score_embedding_router_batch(
                emb_model, initial, goal, device=target_device)
        if primary_kind == "lightweight_neural_classifier":
            return EMB.score_classifier_batch(
                cls_model, initial, goal, device=target_device)
        if primary_kind == "nearest_neighbor_retrieval":
            return knn.predict_scores(initial, goal, len(registry_view))
        if primary_kind == "exhaustive_concept_evaluation":
            return EMB.exhaustive_concept_evaluation(
                registry_view, initial, goal, device=target_device)["scores"]
        if primary_kind == "random":
            r = np.zeros((len(initial), len(registry_view)), dtype=np.float64)
            rng2 = np.random.default_rng([int(seed), 3599])
            r[np.arange(len(initial)), rng2.integers(0, len(registry_view), len(initial))] = 1.0
            return r
        raise ValueError(primary_kind)

    primary = {
        "kind": primary_kind, "score_fn": primary_score_fn,
        "compatibility_model": compat_model, "embedding_router": emb_model,
        "classifier_model": cls_model, "knn": knn,
        "hierarchical_router": hierarchical, "hybrid_router": hybrid,
        "results": results[primary_kind],
    }
    return {"registry_view": registry_view, "tasks": tasks,
            "results": results, "models": trained_models, "primary": primary,
            "primary_kind": primary_kind}


def evaluate_compositional_routing(
    registry_view: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    router_bundle: Mapping[str, Any], modes: Sequence[str] | None = None,
    depths: Sequence[int] | None = None, tracker=None,
    full_registry: ConceptRegistry | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    planner_cfg = protocol["planner_config"]
    primary_cfg = planner_cfg["primary"]
    models = router_bundle["models"]
    compat_model = models["compatibility"]
    emb_model = models["embedding"]
    primary = router_bundle["primary"]
    concepts = BENCH.library_specs(len(registry_view))
    modes_list = list(modes if modes is not None else planner_cfg.get("compare_modes", []))
    depths_list = [int(d) for d in (depths if depths is not None else planner_cfg["depths"])]
    counts_by_depth = planner_cfg["tasks_per_depth"]
    per_depth: dict[str, Any] = {}
    for depth in depths_list:
        count = int(counts_by_depth.get(str(depth), 50))
        tasks = BENCH.generate_composition_tasks(
            concepts, splits.base.test, depth=depth, count=count,
            seed=int(dataset_seed) * 100 + 5000 + depth)
        task_seed_meta = {"depth": depth, "count": count, "fingerprint": tasks["fingerprint"]}
        mode_results: dict[str, Any] = {}
        for mode in modes_list:
            if mode == "greedy":
                bw, ak = 1, 1
            elif mode in ("goal_conditioned_greedy", "learned_sequential"):
                bw, ak = 1, 1
            else:
                bw = int(primary_cfg["beam_width"])
                ak = int(primary_cfg["action_k"])
            if mode == "learned_sequential":
                cm = compat_model
            else:
                cm = None
            result = PLAN.plan_batch(
                registry_view, tasks["initial"], tasks["goal"], mode=mode,
                beam_width=bw, action_k=ak, max_depth=depth,
                expansion_budget=int(primary_cfg["expansion_budget"]),
                retrieval_k=int(protocol["router_config"].get("hybrid", {}).get(
                    "retrieval_k", 5)) * 2,
                device=target_device, compatibility_model=cm,
                embedding_router=emb_model if mode in (
                    "retrieval_planning", "hybrid_retrieval_planning") else None,
                seed=int(seed))
            success = result["task_success"]
            reference = tasks["reference_sequences"]
            alternative_count = 0
            length_differences = 0
            for i in range(len(success)):
                if not success[i]:
                    continue
                plan = result["plans"][i]
                ref = reference[i].tolist()
                if plan != ref[:len(plan)] or len(plan) != len(ref):
                    alternative_count += 1
                if len(plan) != len(ref):
                    length_differences += 1
            task_success_rate = float(success.mean())
            no_action = tasks["no_action_mask"]
            mode_results[mode] = {
                "depth": depth, "mode": mode,
                "task_count": int(len(success)),
                "task_success_rate": task_success_rate,
                "task_success_rate_excluding_no_action": (
                    float(success[~no_action].mean()) if (~no_action).any() else 0.0),
                "no_action_count": int(no_action.sum()),
                "alternative_valid_solution_fraction_among_successes": (
                    float(alternative_count / max(int(success.sum()), 1))),
                "alternative_valid_solution_count": alternative_count,
                "plan_length_difference_count": length_differences,
                "mean_plan_length": float(result["plan_lengths"].mean()),
                "mean_expansions": float(result["mean_expansions"]),
                "p95_expansions": float(result["p95_expansions"]),
                "forward_calls": int(result["forward_calls"]),
                "mean_concept_model_invocations": float(result["mean_concept_invocations"]),
                "latency_ms_per_task": float(result["latency_ms_per_task"]),
                "search_budget_exhausted_fraction": float(
                    result["search_budget_exhausted"].mean()),
                "horizon_exhausted_fraction": float(result["horizon_exhausted"].mean()),
                "descriptor_scoring_seconds": float(result["descriptor_scoring_seconds"]),
                "model_execution_seconds": float(result["model_execution_seconds"]),
                "verification_source": result["verification_source"],
            }
        per_depth[str(depth)] = {"meta": task_seed_meta, "modes": mode_results}
    # Distractor concepts (30 distractors) for primary planner on five-step tasks.
    distractor_result = None
    if len(registry_view) >= 10:
        n_distractor = 1 + int(planner_cfg.get("distractor_pool_size", 30))
        source_registry = full_registry or registry_view
        if len(source_registry) >= n_distractor:
            distractor_view = source_registry.subset(min(len(source_registry), 40))
            distractor_tasks = BENCH.generate_composition_tasks(
                concepts[:10], splits.base.test, depth=5, count=80,
                seed=int(dataset_seed) * 100 + 5055)
            res_d = PLAN.plan_batch(
                distractor_view, distractor_tasks["initial"], distractor_tasks["goal"],
                mode=primary_cfg.get("mode", "goal_conditioned_beam"),
                beam_width=int(primary_cfg["beam_width"]),
                action_k=int(primary_cfg["action_k"]), max_depth=5,
                expansion_budget=int(primary_cfg["expansion_budget"]),
                device=target_device, compatibility_model=compat_model,
                embedding_router=emb_model, seed=int(seed))
            distractor_result = {
                "registered_concepts": len(distractor_view),
                "task_count": int(len(res_d["task_success"])),
                "task_success_rate": float(res_d["task_success"].mean()),
                "mean_expansions": float(res_d["mean_expansions"]),
                "latency_ms_per_task": float(res_d["latency_ms_per_task"]),
            }
    # Noisy prediction diagnostic for primary planner at depth 5.
    noise_result = None
    if "5" in per_depth:
        noise_tasks = BENCH.generate_composition_tasks(
            concepts, splits.base.test, depth=5, count=80,
            seed=int(dataset_seed) * 100 + 5066)
        noise_prob = float(planner_cfg.get("primary_noise_diagnostic_prob", 0.05))
        res_n = PLAN.plan_batch(
            registry_view, noise_tasks["initial"], noise_tasks["goal"],
            mode=primary_cfg.get("mode", "goal_conditioned_beam"),
            beam_width=int(primary_cfg["beam_width"]),
            action_k=int(primary_cfg["action_k"]), max_depth=5,
            expansion_budget=int(primary_cfg["expansion_budget"]),
            device=target_device, compatibility_model=compat_model,
            embedding_router=emb_model, seed=int(seed), noise_prob=noise_prob)
        noise_result = {
            "condition": "controlled_incorrect_intermediate_predictions",
            "noise_prob": noise_prob, "task_count": int(len(res_n["task_success"])),
            "task_success_rate": float(res_n["task_success"].mean()),
            "note": "Diagnostic prediction-error injection; recovery measured by search "
                    "retry/beam continuation, not additional training."}
    return {
        "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "primary_kind": router_bundle["primary_kind"],
        "depths": per_depth,
        "distractor_condition": distractor_result,
        "noisy_prediction_diagnostic": noise_result,
        "no_oracle_identities_during_inference": True,
    }


def evaluate_role_identification(
    registry_view: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    primary_score_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> dict[str, Any]:
    target_device = torch.device(device)
    role_cfg = protocol["router_config"]["role"]
    concept_count = min(int(role_cfg["library_size"]), len(registry_view))
    view = registry_view.subset(concept_count)
    concepts = BENCH.library_specs(concept_count)
    task_count = int(role_cfg["task_count"])
    variants = ["standard", "irrelevant_variables", "ambiguous_bindings",
                "variable_permutation", "role_substitution",
                "unseen_variable_identifiers"]

    def score_standard(initial, goal):
        return primary_score_fn(initial, goal)

    results: dict[str, Any] = {"D1_declared_roles": {}, "D2_source_hidden": {},
                               "D3_fully_hidden": {}, "variants": {}}
    for variant in variants:
        tasks = BENCH.generate_role_benchmark_tasks(
            concepts, splits, count=task_count,
            seed=int(dataset_seed) * 100 + 3600, variant=variant)
        # D1 only meaningful for declared standard roles (metadata matches world).
        if variant == "standard":
            d1 = ROLE.role_condition_evaluation(
                view, tasks["initial"], tasks["goal"], "D1_declared_roles",
                router_score_fn=score_standard, device=target_device)
            results["D1_declared_roles"] = {
                k: v for k, v in d1.items() if k != "success"}
            results["D1_declared_roles"]["success"] = d1["success"].tolist()
        # D2 partial hidden: source role hidden, target declared. For variable-permuted
        # variants target declarations do not match the permuted world; report separately.
        d2 = ROLE.role_condition_evaluation(
            view, tasks["initial"], tasks["goal"], "D2_source_hidden",
            device=target_device)
        results["D2_source_hidden"][variant] = {
            k: v for k, v in d2.items() if k != "success"}
        results["D2_source_hidden"][variant]["success"] = d2["success"].tolist()
        d3 = ROLE.role_condition_evaluation(
            view, tasks["initial"], tasks["goal"], "D3_fully_hidden",
            device=target_device)
        results["D3_fully_hidden"][variant] = {
            k: v for k, v in d3.items() if k != "success"}
        results["D3_fully_hidden"][variant]["success"] = d3["success"].tolist()
        results["variants"][variant] = {
            "task_count": int(len(tasks["initial"])),
            "task_fingerprint": tasks["fingerprint"],
            "D1_success": (results["D1_declared_roles"].get("task_success_rate")
                           if variant == "standard" else None),
            "D2_success": results["D2_source_hidden"][variant]["task_success_rate"],
            "D2_attempts_mean": results["D2_source_hidden"][variant]["attempts_mean"],
            "D2_latency_ms_per_task":
                results["D2_source_hidden"][variant]["latency_ms_per_task"],
            "D2_multiple_valid_binding_fraction": results["D2_source_hidden"][variant][
                "multiple_valid_binding_fraction"],
            "D3_success": results["D3_fully_hidden"][variant]["task_success_rate"],
            "D3_attempts_mean": results["D3_fully_hidden"][variant]["attempts_mean"],
            "D3_latency_ms_per_task":
                results["D3_fully_hidden"][variant]["latency_ms_per_task"],
            "D3_multiple_valid_binding_fraction": results["D3_fully_hidden"][variant][
                "multiple_valid_binding_fraction"],
        }
    results["dataset_seed"] = int(dataset_seed)
    results["model_seed"] = int(seed)
    results["role_binding_vs_causal_discovery_note"] = (
        "Role binding tests whether frozen concept models can be bound to variable roles "
        "through permitted candidate evaluation; it does not claim discovery of causal "
        "structure or transition rules.")
    results["hidden_role_labels_used_when_withheld"] = False
    return results


def evaluate_knowledge_gap(
    registry_view: ConceptRegistry, splits, protocol: Mapping[str, Any], *,
    dataset_seed: int, seed: int, device: str | torch.device = "cpu",
    router_bundle: Mapping[str, Any], tracker=None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    gap_cfg = protocol["router_config"]["gap"]
    counts = dict(protocol.get("evaluation_config", {}).get("gap_counts", {
        "known_single": 80, "known_composition": 40, "no_action": 20,
        "known_unfamiliar_inputs": 40, "withheld_concept": 80, "impossible_goal": 40,
        "ambiguous_goal": 40, "information_missing": 40, "stochastic_outcome": 40}))
    library_count = min(int(gap_cfg["library_size"]), len(registry_view))
    view = registry_view.subset(library_count)
    concepts = BENCH.library_specs(library_count)
    train_suite = BENCH.generate_gap_benchmark(
        concepts, splits, seed=int(dataset_seed) * 100 + 3700 + int(seed),
        split="train", counts=counts)
    eval_suite = BENCH.generate_gap_benchmark(
        concepts, splits, seed=int(dataset_seed) * 100 + 3701,
        split="eval", counts=counts)
    primary = router_bundle["primary"]
    planner_cfg = dict(gap_cfg.get("planner", {}))
    planner_cfg.setdefault("mode", protocol["planner_config"].get("primary_mode",
                                                                   "goal_conditioned_beam"))
    planner_cfg.setdefault("seed", int(seed))
    train_ev = KG.extract_gap_evidence(
        view, train_suite["tasks"], router_score_fn=primary["score_fn"],
        planner_config=planner_cfg, reference_states=splits.base.train[:400],
        device=target_device,
        compatibility_model=primary.get("compatibility_model"),
        embedding_router=primary.get("embedding_router"))
    eval_ev = KG.extract_gap_evidence(
        view, eval_suite["tasks"], router_score_fn=primary["score_fn"],
        planner_config=planner_cfg, reference_states=splits.base.train[:400],
        device=target_device,
        compatibility_model=primary.get("compatibility_model"),
        embedding_router=primary.get("embedding_router"))
    detector = KG.fit_gap_detector(train_ev)
    metrics = KG.evaluate_gap_detector(
        eval_ev, detector, threshold=float(gap_cfg.get("detector_threshold", 0.5)),
        support_distance_threshold=float(gap_cfg.get("support_distance_threshold", 0.30)))
    # Strip large per-feature arrays from results summary if needed (results kept compact).
    return {
        "dataset_seed": int(dataset_seed), "model_seed": int(seed),
        "library_size": library_count,
        "train_task_counts": train_suite["counts_by_category"],
        "eval_task_counts": eval_suite["counts_by_category"],
        "train_fingerprint": train_suite["fingerprint"],
        "eval_fingerprint": eval_suite["fingerprint"],
        "detector": detector.to_dict(), "detector_type": "logistic_gap_detector",
        "detector_threshold": float(gap_cfg.get("detector_threshold", 0.5)),
        "support_distance_threshold": float(gap_cfg.get("support_distance_threshold", 0.30)),
        "metrics": metrics,
        "note": "POTENTIAL_KNOWLEDGE_GAP is a hypothesis; categories are reported separately. "
                "Detector uses retrieval/compatibility, support-distance, uncertainty, "
                "verification and exhaustive single-step evidence, never oracle labels.",
    }


__all__ = [
    "_verify_selected_single", "_selection_metrics", "_router_tasks",
    "train_and_evaluate_routers", "evaluate_compositional_routing",
    "evaluate_role_identification", "evaluate_knowledge_gap",
]
