"""M3 multi-concept planning/search over frozen concept models.

Planner uses capability descriptors only to rank candidate concepts; actual transitions for
selected actions are produced by executing the independent frozen concept models. Goal
verification compares predicted states with the externally supplied goal (never with oracle
concept identities or symbolic answers).
"""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m22.world import N_VARIABLES, VOCAB_SIZE
from seedcode.meshconcept.m3 import embeddings as EMB
from seedcode.meshconcept.m3.registry import ConceptRegistry


def _rank_actions(
    states: np.ndarray, goals: np.ndarray, behavior_tables: np.ndarray,
    target_roles: np.ndarray, source_roles: np.ndarray, *, action_k: int,
    candidate_mask: np.ndarray | None = None, learned_scores: np.ndarray | None = None,
    learned_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    m = len(states); n = len(target_roles)
    t = np.asarray(target_roles, dtype=np.int64); s = np.asarray(source_roles, dtype=np.int64)
    x_t = states[:, t]   # [M,N]
    x_s = states[:, s]
    g_t = goals[:, t]
    idx_n = np.arange(n)[None, :]
    probs = behavior_tables[idx_n, x_t, x_s, :].astype(np.float32)  # [M,N,4]
    pred = probs.argmax(axis=2)
    current_mismatch = (states != goals).sum(axis=1)[:, None].astype(np.float32)
    target_mismatch = (states[:, t] != goals[:, t]).astype(np.float32)
    new_mismatch = current_mismatch - target_mismatch + (pred != goals[:, t]).astype(np.float32)
    rows = np.arange(m)[:, None]
    g_prob = probs[rows, idx_n, g_t]
    target_changed = (states[:, t] != pred).astype(np.float32)
    score = (-new_mismatch - 0.15 * (pred != goals[:, t]).astype(np.float32)
             + 0.01 * g_prob + 0.005 * target_changed)
    if learned_scores is not None:
        score = score + learned_weight * np.asarray(learned_scores, dtype=np.float32)
    if candidate_mask is not None:
        score = np.where(candidate_mask, score, -1e9).astype(np.float32)
    k = min(int(action_k), n)
    order = np.argsort(-score, axis=1, kind="mergesort")[:, :k]
    top_scores = np.take_along_axis(score, order, axis=1)
    top_actions = order.astype(np.int64)
    top_actions[top_scores <= -1e8] = -1
    return top_actions, top_scores


def plan_batch(
    registry: ConceptRegistry,
    initial_states: np.ndarray, goal_states: np.ndarray, *,
    mode: str = "goal_conditioned_beam", beam_width: int = 8, action_k: int = 4,
    max_depth: int = 5, expansion_budget: int = 300, retrieval_k: int = 10,
    device: str | torch.device = "cpu",
    compatibility_model: Any | None = None,
    embedding_router: Any | None = None,
    noise_prob: float = 0.0, seed: int = 0,
    chunk_size: int = 48,
    role_visibility: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    target_device = torch.device(device)
    role_vis = dict(role_visibility or {"target_visible": True, "source_visible": True})
    if role_vis.get("target_visible") is False or role_vis.get("source_visible") is False:
        raise ValueError("planning uses D1 declared roles; hidden-role conditions use role_binding")
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    total = len(initial)
    view = registry.public_views(**role_vis)
    tables = view["behavior_tables"]
    target_roles = np.asarray(view["target_roles"], dtype=np.int64)
    source_roles = np.asarray(view["source_roles"], dtype=np.int64)
    n_concepts = len(registry)
    closed_set = mode == "bounded_graph"
    effective_width = 1 if mode in ("greedy", "learned_sequential", "goal_conditioned_greedy") else int(beam_width)
    expanded_modes = {"greedy", "learned_sequential", "goal_conditioned_greedy",
                      "beam", "bounded_graph", "goal_conditioned_beam",
                      "retrieval_planning", "hybrid_retrieval_planning"}
    if mode not in expanded_modes:
        raise ValueError(f"unknown planner mode {mode}")
    rng = np.random.default_rng([int(seed), 3300])
    success_all = np.zeros(total, dtype=bool)
    plan_all: list[list[int]] = [[] for _ in range(total)]
    plan_lengths = np.zeros(total, dtype=np.int64)
    final_predictions = np.zeros((total, N_VARIABLES), dtype=np.int64)
    expansions_all = np.zeros(total, dtype=np.int64)
    search_exhausted_all = np.zeros(total, dtype=bool)
    horizon_exhausted_all = np.zeros(total, dtype=bool)
    forward_calls_total = 0
    concept_invocations_total = 0
    descriptor_scoring_seconds = 0.0
    model_execution_seconds = 0.0
    no_action_count = 0
    started = time.perf_counter()
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        init_c = initial[start:end]; goal_c = goal[start:end]
        b = len(init_c)
        no_action = np.all(init_c == goal_c, axis=1)
        no_action_count += int(no_action.sum())
        states = np.zeros((b, effective_width, N_VARIABLES), dtype=np.int64)
        goals = np.repeat(goal_c[:, None, :], effective_width, axis=1)
        states[:, 0] = init_c
        active = np.zeros((b, effective_width), dtype=bool)
        active[:, 0] = ~no_action
        plans = np.full((b, effective_width, max_depth), -1, dtype=np.int64)
        task_success = no_action.copy()
        task_final = init_c.copy()
        task_expansions = np.zeros(b, dtype=np.int64)
        task_budget_exhausted = np.zeros(b, dtype=bool)
        task_horizon_exhausted = np.zeros(b, dtype=bool)
        visited = [set([tuple(init_c[i].tolist())]) for i in range(b)] if closed_set else None
        # Candidate pool mask for retrieval-planning baseline(s).
        cand_mask_chunk = None
        if mode in ("retrieval_planning", "hybrid_retrieval_planning"):
            if embedding_router is not None and embedding_router.n_concepts == n_concepts:
                emb_scores = EMB.score_embedding_router_batch(
                    embedding_router, init_c, goal_c, device=target_device)
                k = min(int(retrieval_k), n_concepts)
                idx = np.argsort(-emb_scores, axis=1)[:, :k]
                cand_mask_chunk = np.zeros((b, n_concepts), dtype=bool)
                np.put_along_axis(cand_mask_chunk, idx, True, axis=1)
                if mode == "hybrid_retrieval_planning":
                    # add capability-role candidates for variables that differ initially
                    changed = init_c != goal_c
                    for i in range(b):
                        changed_vars = set(np.where(changed[i])[0].tolist())
                        cand_mask_chunk[i] |= np.isin(target_roles, list(changed_vars))
            else:
                cand_mask_chunk = np.ones((b, n_concepts), dtype=bool)
        for step in range(int(max_depth)):
            task_idx, beam_idx = np.where(active & (~task_success[:, None]))
            if len(task_idx) == 0:
                break
            flat_states = states[task_idx, beam_idx]
            flat_goals = goals[task_idx, beam_idx]
            learned_scores = None
            if mode == "learned_sequential" and compatibility_model is not None:
                learned_scores = EMB.score_compatibility_batch(
                    compatibility_model, registry, flat_states, flat_goals,
                    device=target_device, **role_vis)
            t0 = time.perf_counter()
            cand_mask = (cand_mask_chunk[task_idx]
                         if cand_mask_chunk is not None else None)
            top_actions, top_scores = _rank_actions(
                flat_states, flat_goals, tables, target_roles, source_roles,
                action_k=int(action_k), candidate_mask=cand_mask,
                learned_scores=learned_scores,
                learned_weight=0.25 if mode == "learned_sequential" else 0.05)
            descriptor_scoring_seconds += time.perf_counter() - t0
            # Collect candidate expansions with per-task budget enforcement (prioritized by
            # pre-score across beams).
            cand_by_task: dict[int, list[tuple[float, int, int, int]]] = {}
            for row in range(len(task_idx)):
                task = int(task_idx[row]); beam = int(beam_idx[row])
                remaining = int(expansion_budget) - int(task_expansions[task])
                if remaining <= 0:
                    task_budget_exhausted[task] = True
                    continue
                for rank in range(top_actions.shape[1]):
                    action = int(top_actions[row, rank])
                    if action < 0:
                        continue
                    cand_by_task.setdefault(task, []).append(
                        (float(top_scores[row, rank]), task, beam, action))
            chosen = []
            removed_tasks = set()
            for task, entries in cand_by_task.items():
                entries.sort(key=lambda item: (-item[0], item[2], item[3]))
                remaining = int(expansion_budget) - int(task_expansions[task])
                take = entries[:max(0, remaining)]
                if len(entries) > len(take):
                    task_budget_exhausted[task] = True
                task_expansions[task] += len(take)
                chosen.extend(take)
            if not chosen:
                # no actions possible for active tasks
                for task in np.unique(task_idx):
                    task_budget_exhausted[int(task)] = True
                active[:] = False
                break
            exp_task = np.asarray([c[1] for c in chosen], dtype=np.int64)
            exp_beam = np.asarray([c[2] for c in chosen], dtype=np.int64)
            exp_action = np.asarray([c[3] for c in chosen], dtype=np.int64)
            exp_score = np.asarray([c[0] for c in chosen], dtype=np.float32)
            exp_states = states[exp_task, exp_beam]
            next_states = exp_states.copy()
            # Execute selected concept models, grouped by concept for batching.
            t_exec = time.perf_counter()
            for action in np.unique(exp_action):
                rows = np.where(exp_action == action)[0]
                cid = registry.ids()[int(action)]
                meta = registry.metadata[cid]
                t_role = int(meta.target_role); s_role = int(meta.source_role)
                local = np.stack([exp_states[rows, t_role], exp_states[rows, s_role]], axis=1)
                x = torch.cat([
                    F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                    F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1).float().to(
                    target_device)
                model = registry.load_model(cid, target_device)
                with torch.inference_mode():
                    pred = torch.argmax(model(x), dim=1).cpu().numpy()
                if noise_prob > 0.0:
                    corrupt = rng.random(len(pred)) < float(noise_prob)
                    if corrupt.any():
                        pred[corrupt] = rng.integers(0, VOCAB_SIZE, size=int(corrupt.sum()))
                next_states[rows, t_role] = pred
                forward_calls_total += 1
                concept_invocations_total += len(rows)
            model_execution_seconds += time.perf_counter() - t_exec
            mismatches = (next_states != goal_c[exp_task]).sum(axis=1)
            # Immediate verified success (goal equality is external).
            for idx_exp in range(len(chosen)):
                if mismatches[idx_exp] != 0:
                    continue
                task = int(exp_task[idx_exp])
                if task_success[task]:
                    continue
                beam = int(exp_beam[idx_exp])
                seq = plans[task, beam].copy()
                seq[step] = int(exp_action[idx_exp])
                task_success[task] = True
                task_final[task] = next_states[idx_exp]
                plan_all[start + task] = [int(v) for v in seq[:step + 1]]
                plan_lengths[start + task] = step + 1
                active[task, :] = False
            # Select next beam per task for non-successful expansions (with closed set if
            # bounded graph search mode).
            new_states = np.zeros_like(states)
            new_active = np.zeros_like(active)
            new_plans = np.full_like(plans, -1)
            by_task: dict[int, list[int]] = {}
            for idx_exp in range(len(chosen)):
                task = int(exp_task[idx_exp])
                if task_success[task]:
                    continue
                if closed_set and visited is not None:
                    key = tuple(int(v) for v in next_states[idx_exp].tolist())
                    if key in visited[task]:
                        continue
                    visited[task].add(key)
                by_task.setdefault(task, []).append(idx_exp)
            for task, indices in by_task.items():
                indices.sort(key=lambda e: (int(mismatches[e]), -float(exp_score[e]), int(exp_action[e])))
                kept = indices[:effective_width]
                for slot, e in enumerate(kept):
                    new_states[task, slot] = next_states[e]
                    new_active[task, slot] = True
                    seq = plans[task, int(exp_beam[e])].copy()
                    seq[step] = int(exp_action[e])
                    new_plans[task, slot] = seq
            states = new_states; active = new_active; plans = new_plans
        # After max depth: tasks not solved with active beam hit horizon/budget.
        for i in range(b):
            if task_success[i]:
                continue
            if task_budget_exhausted[i]:
                task_budget_exhausted[i] = True
            else:
                task_horizon_exhausted[i] = True
            task_final[i] = states[i, 0] if active[i].any() else init_c[i]
        success_all[start:end] = task_success
        plan_lengths[start:end] = np.asarray([
            len(plan_all[start + i]) if task_success[i] else 0 for i in range(b)])
        final_predictions[start:end] = task_final
        expansions_all[start:end] = task_expansions
        search_exhausted_all[start:end] = task_budget_exhausted
        horizon_exhausted_all[start:end] = task_horizon_exhausted
    elapsed = time.perf_counter() - started
    return {
        "mode": mode, "task_count": int(total),
        "task_success": success_all, "task_success_rate": float(success_all.mean()) if total else 0.0,
        "plans": plan_all, "plan_lengths": plan_lengths,
        "final_predictions": final_predictions,
        "expansions": expansions_all, "mean_expansions": float(expansions_all.mean()) if total else 0.0,
        "p95_expansions": float(np.percentile(expansions_all, 95)) if total else 0.0,
        "search_budget_exhausted": search_exhausted_all,
        "horizon_exhausted": horizon_exhausted_all,
        "no_action_count": int(no_action_count),
        "forward_calls": int(forward_calls_total),
        "concept_invocations": int(concept_invocations_total),
        "mean_concept_invocations": float(concept_invocations_total / max(total, 1)),
        "p95_concept_invocations": float(np.percentile([expansion for expansion in expansions_all], 95)) if total else 0.0,
        "latency_ms_total": elapsed * 1000.0,
        "latency_ms_per_task": elapsed * 1000.0 / max(total, 1),
        "descriptor_scoring_seconds": float(descriptor_scoring_seconds),
        "model_execution_seconds": float(model_execution_seconds),
        "noise_prob": float(noise_prob),
        "verification_source": "external goal equality; no oracle concept identities use",
    }


__all__ = ["plan_batch", "_rank_actions"]
