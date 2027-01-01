"""M3 role-binding evaluation for declared, partially hidden and fully hidden roles.

D1 uses declared role metadata plus a router selection. D2/D3 never read hidden role fields:
they try permitted variable-role bindings through model evaluation and goal verification.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from seedcode.meshconcept.m22.world import N_VARIABLES, VOCAB_SIZE
from seedcode.meshconcept.m3.registry import ConceptRegistry


def _encode_role_batch(states: np.ndarray, target_var: int, source_var: int,
                       device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(states[:, int(target_var)]).long().to(device)
    s = torch.from_numpy(states[:, int(source_var)]).long().to(device)
    return torch.cat([F.one_hot(t, VOCAB_SIZE), F.one_hot(s, VOCAB_SIZE)],
                     dim=1).to(dtype=torch.float32)


@torch.inference_mode()
def binding_search_batch(
    registry: ConceptRegistry, initial_states: np.ndarray, goal_states: np.ndarray, *,
    target_visible: bool, source_visible: bool, device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate all permitted concept/role bindings against the observed goal.
    Hidden role fields are never accessed (roles come only from role_visible)."""
    target_device = torch.device(device)
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    b = len(initial)
    success = np.zeros(b, dtype=bool)
    selected_concept = np.full(b, -1, dtype=np.int64)
    selected_target = np.full(b, -1, dtype=np.int64)
    selected_source = np.full(b, -1, dtype=np.int64)
    valid_binding_count = np.zeros(b, dtype=np.int64)
    attempts = np.zeros(b, dtype=np.int64)
    started = time.perf_counter()
    model_executions = 0
    forward_calls = 0
    for j, cid in enumerate(registry.ids()):
        roles = registry.role_visible(cid, target_visible=target_visible,
                                      source_visible=source_visible)
        target_candidates = ([int(roles["target_role"])] if roles["target_role"] is not None
                             else list(range(N_VARIABLES)))
        source_candidates_all = ([int(roles["source_role"])]
                                 if roles["source_role"] is not None
                                 else list(range(N_VARIABLES)))
        model = registry.load_model(cid, target_device)
        for t in target_candidates:
            for s in source_candidates_all:
                if s == t:
                    continue
                attempts += 1
                x = _encode_role_batch(initial, t, s, target_device)
                pred = torch.argmax(model(x), dim=1).cpu().numpy()
                next_states = initial.copy()
                next_states[:, t] = pred
                matches = np.all(next_states == goal, axis=1)
                model_executions += b
                forward_calls += 1
                valid_binding_count += matches.astype(np.int64)
                first = matches & (~success)
                if first.any():
                    success[first] = True
                    selected_concept[first] = j
                    selected_target[first] = t
                    selected_source[first] = s
    elapsed = time.perf_counter() - started
    return {
        "success": success, "task_success_rate": float(success.mean()) if b else 0.0,
        "selected_concept_indices": selected_concept,
        "selected_targets": selected_target, "selected_sources": selected_source,
        "valid_binding_count": valid_binding_count,
        "multiple_valid_binding_fraction": float(np.mean(valid_binding_count > 1)) if b else 0.0,
        "attempts_mean": float(attempts.mean()) if b else 0.0,
        "attempts_p95": float(np.percentile(attempts, 95)) if b else 0.0,
        "latency_ms_total": elapsed * 1000.0,
        "latency_ms_per_task": elapsed * 1000.0 / max(b, 1),
        "model_executions": int(model_executions),
        "forward_calls": int(forward_calls),
        "target_visible": bool(target_visible), "source_visible": bool(source_visible),
        "hidden_role_fields_read": False if (not target_visible or not source_visible) else None,
    }


@torch.inference_mode()
def role_condition_evaluation(
    registry: ConceptRegistry, initial_states: np.ndarray, goal_states: np.ndarray,
    condition: str, *, router_score_fn: Callable[..., np.ndarray] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate D1 (declared roles + router), D2 (source hidden) or D3 (both hidden)."""
    target_device = torch.device(device)
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    b = len(initial)
    if condition == "D1_declared_roles":
        if router_score_fn is None:
            return binding_search_batch(registry, initial, goal, target_visible=True,
                                        source_visible=True, device=target_device)
        started = time.perf_counter()
        scores = router_score_fn(initial, goal)
        selected = np.argmax(scores, axis=1)
        success = np.zeros(b, dtype=bool)
        for i in range(b):
            cid = registry.ids()[int(selected[i])]
            meta = registry.metadata[cid]
            t = int(meta.target_role); s = int(meta.source_role)
            model = registry.load_model(cid, target_device)
            x = _encode_role_batch(initial[i:i + 1], t, s, target_device)
            pred = int(torch.argmax(model(x), dim=1).cpu().numpy()[0])
            next_state = initial[i].copy(); next_state[t] = pred
            success[i] = bool(np.array_equal(next_state, goal[i]))
        elapsed = time.perf_counter() - started
        return {"success": success, "task_success_rate": float(success.mean()) if b else 0.0,
                "selected_concept_indices": selected,
                "attempts_mean": 1.0, "attempts_p95": 1.0,
                "multiple_valid_binding_fraction": 0.0,
                "latency_ms_total": elapsed * 1000.0,
                "latency_ms_per_task": elapsed * 1000.0 / max(b, 1),
                "model_executions": int(b), "forward_calls": int(b),
                "target_visible": True, "source_visible": True,
                "hidden_role_fields_read": False}
    if condition == "D2_source_hidden":
        result = binding_search_batch(registry, initial, goal, target_visible=True,
                                      source_visible=False, device=target_device)
        result["hidden_condition"] = "source variable role withheld; target declared"
        return result
    if condition == "D3_fully_hidden":
        result = binding_search_batch(registry, initial, goal, target_visible=False,
                                      source_visible=False, device=target_device)
        result["hidden_condition"] = "both target and source roles withheld"
        return result
    raise ValueError(f"unknown role condition: {condition}")


__all__ = ["binding_search_batch", "role_condition_evaluation"]
