"""M3 task representations, concept capability descriptors and routing architectures."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seedcode.core.runtime import set_seed
from seedcode.meshconcept.m22.world import (
    ConceptSpec, N_VARIABLES, VOCAB_SIZE, apply_concept, encode_states,
)
from seedcode.meshconcept.m3.registry import ConceptRegistry

TASK_FEATURE_DIM = N_VARIABLES * VOCAB_SIZE * 2 + N_VARIABLES  # 72


def task_query_features(initial_states: np.ndarray, goal_states: np.ndarray,
                        device: str | torch.device = "cpu") -> torch.Tensor:
    """Legitimate task representation: initial state, desired outcome and changed mask.
    Concept identities, names, indices, ordering and hidden roles are never included."""
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    x0 = encode_states(initial, device=device)
    xg = encode_states(goal, device=device)
    changed = torch.from_numpy((initial != goal).astype(np.float32)).to(device)
    return torch.cat([x0, xg, changed], dim=1)


def task_query_features_np(initial_states: np.ndarray, goal_states: np.ndarray) -> np.ndarray:
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    x0 = encode_states(initial, device="cpu").numpy()
    xg = encode_states(goal, device="cpu").numpy()
    changed = (initial != goal).astype(np.float32)
    return np.concatenate([x0, xg, changed], axis=1)


def compatibility_features(
    initial_states: np.ndarray, goal_states: np.ndarray, behavior_tables: np.ndarray,
    target_roles: Sequence[int | None], source_roles: Sequence[int | None],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Construct generic candidate-compatibility features from task observations and
    capability descriptors. No absolute role index is passed to the learned scorer and no
    transition rule/answer is encoded."""
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    b = len(initial)
    n = len(target_roles)
    if any(t is None or s is None for t, s in zip(target_roles, source_roles)):
        raise ValueError("compatibility features require visible target/source roles")
    t_roles = np.asarray([int(t) for t in target_roles], dtype=np.int64)
    s_roles = np.asarray([int(s) for s in source_roles], dtype=np.int64)
    x_t = initial[:, t_roles]        # [B, N]
    x_s = initial[:, s_roles]
    g_t = goal[:, t_roles]
    g_s = goal[:, s_roles]
    p_next = behavior_tables[np.arange(n)[None, :], x_t, x_s, :]  # [B,N,4]
    def onehot(arr):
        out = np.zeros((b, n, VOCAB_SIZE), dtype=np.float32)
        np.put_along_axis(out, arr[:, :, None], 1.0, axis=2)
        return out
    x_t_oh = onehot(x_t); x_s_oh = onehot(x_s)
    g_t_oh = onehot(g_t); g_s_oh = onehot(g_s)
    g_t_prob = np.take_along_axis(p_next, g_t[:, :, None], axis=2)[:, :, 0]
    pred_class = p_next.argmax(axis=2)
    pred_match = (pred_class == g_t).astype(np.float32)
    target_changed = (x_t != g_t).astype(np.float32)
    changed_count = (initial != goal).sum(axis=1).astype(np.float32)[:, None]
    changed_count = np.broadcast_to(changed_count / 8.0, (b, n))
    other_equal = ((changed_count * 8.0) - (x_t != g_t).astype(np.float32) == 0).astype(np.float32)
    # Goal variable must also be reachable from initial in principle: other variables must
    # equal goal; feature is generic (not a hardcoded transition rule).
    goal_consistent = ((g_s == goal[:, s_roles]).astype(np.float32))
    # Behaviour entropy of the requested local pair as a capability confidence feature.
    entropy = -(p_next * np.log(np.clip(p_next, 1e-9, 1.0))).sum(axis=2)
    feats = np.concatenate([
        x_t_oh, x_s_oh, g_t_oh, g_s_oh, p_next,
        pred_match[:, :, None], target_changed[:, :, None],
        changed_count[:, :, None], other_equal[:, :, None],
        g_t_prob[:, :, None], goal_consistent[:, :, None],
        (entropy / math.log(VOCAB_SIZE))[:, :, None]], axis=2)
    return torch.from_numpy(feats.astype(np.float32)).to(device)


class CompatibilityScorer(nn.Module):
    """Learned pairwise query-to-concept compatibility scorer (permutation equivariant)."""

    def __init__(self, input_dim: int = 27, hidden: int = 40):
        super().__init__()
        self.input_dim = int(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _evaluate_scores_accuracy(scores: torch.Tensor, valid_mask: np.ndarray,
                              labels: np.ndarray | None = None) -> dict[str, float]:
    score_np = scores.detach().cpu().numpy()
    pred = score_np.argmax(axis=1)
    valid_any = valid_mask.any(axis=1)
    task_success = float(np.mean([valid_mask[i, pred[i]] for i in range(len(pred))
                                  if valid_any[i]])) if valid_any.any() else 0.0
    unique = valid_mask.sum(axis=1) == 1
    unique_acc = float(np.mean([
        valid_mask[i, pred[i]] for i in range(len(pred)) if unique[i]])) if unique.any() else 0.0
    return {"task_success": task_success, "unique_solution_selection_accuracy": unique_acc,
            "all_task_valid_fraction": float(valid_any.mean())}


def train_compatibility_scorer(
    registry: ConceptRegistry, train_initial: np.ndarray, train_goal: np.ndarray,
    train_valid_mask: np.ndarray, val_initial: np.ndarray, val_goal: np.ndarray,
    val_valid_mask: np.ndarray, *, seed: int = 42, steps: int = 260,
    batch_size: int = 512, learning_rate: float = 0.002,
    device: str | torch.device = "cpu", hidden: int = 40,
    target_visible: bool = True, source_visible: bool = True,
) -> tuple[CompatibilityScorer, dict[str, Any]]:
    target_device = torch.device(device)
    set_seed(int(seed))
    view = registry.public_views(target_visible=target_visible, source_visible=source_visible)
    model = CompatibilityScorer(input_dim=27, hidden=hidden).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng([int(seed), 3101])
    history = []
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_step = 0
    mastery_step = None
    mastery_accuracy = None
    started = time.perf_counter()
    for step in range(steps):
        indices = rng.integers(0, len(train_initial), size=min(batch_size, len(train_initial)))
        init_b = train_initial[indices]; goal_b = train_goal[indices]
        feats = compatibility_features(
            init_b, goal_b, view["behavior_tables"], view["target_roles"],
            view["source_roles"], target_device)
        logits = model(feats)
        valid_b = torch.from_numpy(train_valid_mask[indices].astype(np.float32)).to(target_device)
        # Balanced BCE: valid concepts are positives, invalid are negatives; mean over tasks.
        loss = F.binary_cross_entropy_with_logits(logits, valid_b)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            model.eval()
            with torch.inference_mode():
                val_feats = compatibility_features(
                    val_initial, val_goal, view["behavior_tables"], view["target_roles"],
                    view["source_roles"], target_device)
                val_logits = model(val_feats)
                val_loss = float(F.binary_cross_entropy_with_logits(
                    val_logits, torch.from_numpy(val_valid_mask.astype(np.float32)
                                                 ).to(target_device)).item())
                metrics = _evaluate_scores_accuracy(val_logits, val_valid_mask)
            model.train()
            entry = {"step": step + 1, "train_loss": float(loss.item()),
                     "val_loss": val_loss, **metrics,
                     "train_examples": int((step + 1) * len(indices))}
            history.append(entry)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                best_step = step + 1
            if mastery_step is None and metrics["task_success"] >= 0.95:
                mastery_step = step + 1
                mastery_accuracy = metrics["task_success"]
    elapsed = time.perf_counter() - started
    model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()})
    model.eval()
    examples = steps * min(batch_size, len(train_initial))
    param_count = model.param_count()
    return model, {
        "architecture": "compatibility_scorer_mlp", "seed": int(seed),
        "steps": int(steps), "batch_size": int(batch_size),
        "optimizer": "AdamW", "learning_rate": float(learning_rate),
        "param_count": int(param_count), "history": history,
        "best_step": int(best_step), "best_val_loss": float(best_val_loss),
        "steps_to_mastery_95": mastery_step,
        "accuracy_at_mastery_95": mastery_accuracy,
        "estimated_training_flops": float(6 * param_count * examples),
        "training_examples": int(examples),
        "train_seconds": float(elapsed),
        "role_visibility": {"target_visible": target_visible,
                            "source_visible": source_visible},
    }


def _flat_pair_features(
    initial_rows: np.ndarray, goal_rows: np.ndarray, concept_indices: np.ndarray,
    behavior_tables: np.ndarray, target_roles: np.ndarray, source_roles: np.ndarray,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    p = len(concept_indices)
    c = np.asarray(concept_indices, dtype=np.int64)
    t = target_roles[c]; s = source_roles[c]
    rows = np.arange(p)
    x_t = initial_rows[rows, t]; x_s = initial_rows[rows, s]
    g_t = goal_rows[rows, t]; g_s = goal_rows[rows, s]
    p_next = behavior_tables[c, x_t, x_s, :].astype(np.float32)
    def onehot(arr):
        out = np.zeros((p, VOCAB_SIZE), dtype=np.float32)
        out[np.arange(p), arr] = 1.0
        return out
    x_t_oh = onehot(x_t); x_s_oh = onehot(x_s)
    g_t_oh = onehot(g_t); g_s_oh = onehot(g_s)
    g_t_prob = p_next[np.arange(p), g_t]
    pred_class = p_next.argmax(axis=1)
    pred_match = (pred_class == g_t).astype(np.float32)
    target_changed = (x_t != g_t).astype(np.float32)
    changed_count = (initial_rows != goal_rows).sum(axis=1).astype(np.float32) / 8.0
    other_equal = ((initial_rows != goal_rows).sum(axis=1)
                   - (x_t != g_t).astype(np.int64) == 0).astype(np.float32)
    goal_consistent = (g_s == goal_rows[rows, s]).astype(np.float32)
    entropy = -(p_next * np.log(np.clip(p_next, 1e-9, 1.0))).sum(axis=1) / math.log(VOCAB_SIZE)
    feats = np.concatenate([
        x_t_oh, x_s_oh, g_t_oh, g_s_oh, p_next,
        pred_match[:, None], target_changed[:, None], changed_count[:, None],
        other_equal[:, None], g_t_prob[:, None], goal_consistent[:, None],
        entropy[:, None]], axis=1)
    return torch.from_numpy(feats.astype(np.float32)).to(device)


def score_compatibility_candidates(
    model: CompatibilityScorer, registry: ConceptRegistry,
    initial_states: np.ndarray, goal_states: np.ndarray,
    candidate_indices: Sequence[Sequence[int]], *, device: str | torch.device = "cpu",
    target_visible: bool = True, source_visible: bool = True,
) -> np.ndarray:
    """Sparse candidate compatibility scoring; only retrieved candidates are scored."""
    target_device = torch.device(device)
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    b = len(initial); n = len(registry)
    view = registry.public_views(target_visible=target_visible, source_visible=source_visible)
    tables = view["behavior_tables"]
    t_roles = np.asarray(view["target_roles"], dtype=np.int64)
    s_roles = np.asarray(view["source_roles"], dtype=np.int64)
    task_rows = []; concept_cols = []
    for i, cands in enumerate(candidate_indices):
        for c in cands:
            task_rows.append(i); concept_cols.append(int(c))
    scores = np.full((b, n), -1e9, dtype=np.float64)
    if not task_rows:
        return scores
    task_rows_np = np.asarray(task_rows, dtype=np.int64)
    concept_cols_np = np.asarray(concept_cols, dtype=np.int64)
    feats = _flat_pair_features(
        initial[task_rows_np], goal[task_rows_np], concept_cols_np,
        tables, t_roles, s_roles, target_device)
    model.eval()
    with torch.inference_mode():
        logits = model(feats).cpu().numpy()
    scores[task_rows_np, concept_cols_np] = logits
    return scores


def score_compatibility_batch(
    model: CompatibilityScorer, registry: ConceptRegistry,
    initial_states: np.ndarray, goal_states: np.ndarray, *, device: str | torch.device = "cpu",
    target_visible: bool = True, source_visible: bool = True,
    candidate_indices: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    target_device = torch.device(device)
    if candidate_indices is not None:
        return score_compatibility_candidates(
            model, registry, initial_states, goal_states, candidate_indices,
            device=target_device, target_visible=target_visible,
            source_visible=source_visible)
    view = registry.public_views(target_visible=target_visible, source_visible=source_visible)
    feats = compatibility_features(
        initial_states, goal_states, view["behavior_tables"], view["target_roles"],
        view["source_roles"], target_device)
    model.eval()
    with torch.inference_mode():
        return model(feats).cpu().numpy()


# ---------------------------------------------------------------------------
# Learned embedding similarity router
# ---------------------------------------------------------------------------

class EmbeddingSimilarityRouter(nn.Module):
    def __init__(self, n_concepts: int, input_dim: int = TASK_FEATURE_DIM,
                 embedding_dim: int = 32, hidden: int = 64,
                 init_embeddings: np.ndarray | None = None):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.embedding_dim = int(embedding_dim)
        self.query_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, embedding_dim))
        if init_embeddings is not None and len(init_embeddings) == n_concepts:
            init = np.asarray(init_embeddings, dtype=np.float32)
            if init.shape[1] != embedding_dim:
                proj = np.random.default_rng(3200).normal(
                    scale=1.0 / math.sqrt(max(init.shape[1], 1)),
                    size=(init.shape[1], embedding_dim)).astype(np.float32)
                init = np.tanh(init @ proj)
            self.concept_embeddings = nn.Parameter(torch.from_numpy(init.copy()))
        else:
            self.concept_embeddings = nn.Parameter(
                torch.randn(n_concepts, embedding_dim) * 0.1)
        self.scale = math.sqrt(embedding_dim)

    def encode_task(self, task_features: torch.Tensor) -> torch.Tensor:
        q = self.query_encoder(task_features)
        return F.normalize(q, dim=-1)

    def forward(self, task_features: torch.Tensor) -> torch.Tensor:
        q = self.encode_task(task_features)
        e = F.normalize(self.concept_embeddings, dim=-1)
        return self.scale * (q @ e.t())

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train_embedding_router(
    registry: ConceptRegistry, train_initial: np.ndarray, train_goal: np.ndarray,
    train_labels: np.ndarray, val_initial: np.ndarray, val_goal: np.ndarray,
    val_valid_mask: np.ndarray, *, seed: int = 42, steps: int = 300,
    batch_size: int = 512, learning_rate: float = 0.003,
    device: str | torch.device = "cpu",
) -> tuple[EmbeddingSimilarityRouter, dict[str, Any]]:
    target_device = torch.device(device)
    set_seed(int(seed))
    init_emb = registry.embeddings()
    model = EmbeddingSimilarityRouter(len(registry), init_embeddings=init_emb,
                                      embedding_dim=32, hidden=64).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng([int(seed), 3210])
    history = []
    best_val_loss = float("inf"); best_state = None; best_step = 0
    mastery_step = None; mastery_accuracy = None
    val_features = task_query_features(val_initial, val_goal, target_device)
    x_train_all = task_query_features(train_initial, train_goal, target_device)
    started = time.perf_counter()
    for step in range(steps):
        indices = rng.integers(0, len(train_initial), size=min(batch_size, len(train_initial)))
        idx_t = torch.from_numpy(indices).to(target_device)
        logits = model(x_train_all[idx_t])
        labels = torch.from_numpy(train_labels[indices]).to(target_device, dtype=torch.long)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            model.eval()
            with torch.inference_mode():
                val_logits = model(val_features)
                val_loss = float(F.cross_entropy(
                    val_logits, torch.from_numpy(val_valid_mask.argmax(axis=1)).to(target_device)
                ).item())
                metrics = _evaluate_scores_accuracy(val_logits, val_valid_mask)
            model.train()
            history.append({"step": step + 1, "train_loss": float(loss.item()),
                             "val_loss": val_loss, **metrics,
                             "train_examples": int((step + 1) * len(indices))})
            if val_loss < best_val_loss:
                best_val_loss = val_loss; best_step = step + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if mastery_step is None and metrics["task_success"] >= 0.95:
                mastery_step = step + 1; mastery_accuracy = metrics["task_success"]
    elapsed = time.perf_counter() - started
    model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()})
    model.eval()
    examples = steps * min(batch_size, len(train_initial))
    params = model.param_count()
    return model, {
        "architecture": "embedding_similarity_router", "seed": int(seed),
        "steps": int(steps), "batch_size": int(batch_size),
        "learning_rate": float(learning_rate), "param_count": int(params),
        "history": history, "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "steps_to_mastery_95": mastery_step,
        "accuracy_at_mastery_95": mastery_accuracy,
        "estimated_training_flops": float(6 * params * examples),
        "training_examples": int(examples), "train_seconds": float(elapsed),
    }


def score_embedding_router_batch(
    model: EmbeddingSimilarityRouter, initial_states: np.ndarray, goal_states: np.ndarray,
    *, device: str | torch.device = "cpu",
) -> np.ndarray:
    target = torch.device(device)
    features = task_query_features(initial_states, goal_states, target)
    model.eval()
    with torch.inference_mode():
        return model(features).cpu().numpy()


def ensure_embedding_capacity(model: EmbeddingSimilarityRouter, target_n: int,
                              init_rows: np.ndarray | None = None) -> None:
    if target_n <= model.n_concepts:
        return
    extra = target_n - model.n_concepts
    with torch.no_grad():
        if init_rows is not None and len(init_rows) >= target_n:
            arr = np.asarray(init_rows[model.n_concepts:target_n], dtype=np.float32)
            if arr.shape[1] != model.embedding_dim:
                proj = np.random.default_rng(3200).normal(
                    scale=1.0 / math.sqrt(max(arr.shape[1], 1)),
                    size=(arr.shape[1], model.embedding_dim)).astype(np.float32)
                arr = np.tanh(arr @ proj)
            fill = torch.from_numpy(arr.copy()).to(model.concept_embeddings.device)
        else:
            fill = torch.zeros(extra, model.embedding_dim,
                               device=model.concept_embeddings.device)
        model.concept_embeddings = nn.Parameter(torch.cat(
            [model.concept_embeddings.detach(), fill], dim=0))
    model.n_concepts = target_n


def register_embedding_local(
    model: EmbeddingSimilarityRouter, registry: ConceptRegistry, concept_id: str,
    train_initial: np.ndarray, train_goal: np.ndarray, train_labels: np.ndarray,
    *, device: str | torch.device = "cpu", steps: int = 120, learning_rate: float = 0.05,
) -> dict[str, Any]:
    """Freeze query encoder and old concept rows; fit only the new concept embedding."""
    target_device = torch.device(device)
    index = registry.ids().index(concept_id)
    ensure_embedding_capacity(model, max(index + 1, model.n_concepts),
                              init_rows=registry.embeddings())
    old_rows = model.concept_embeddings.detach().clone()
    old_rows[index] = 0.0
    for p in model.parameters():
        p.requires_grad_(False)
    new_row = nn.Parameter(model.concept_embeddings.detach()[index].clone())
    optimizer = torch.optim.Adam([new_row], lr=learning_rate)
    features = task_query_features(train_initial, train_goal, target_device)
    rng = np.random.default_rng([3220, index])
    started = time.perf_counter()
    model.eval()
    for step in range(steps):
        idx = rng.integers(0, len(train_initial), size=min(128, len(train_initial)))
        idx_t = torch.from_numpy(idx).to(target_device)
        with torch.no_grad():
            q = F.normalize(model.query_encoder(features[idx_t]), dim=-1)
            old_emb = F.normalize(old_rows, dim=-1)
            neg_logits = model.scale * (q @ old_emb.t())
        new_norm = F.normalize(new_row.unsqueeze(0), dim=-1)
        pos_logit = model.scale * (q @ new_norm.t()).squeeze(-1)
        logits = torch.cat([neg_logits, pos_logit.unsqueeze(1)], dim=1)
        target_idx = torch.full((len(idx),), logits.shape[1] - 1, dtype=torch.long,
                                device=target_device)
        loss = F.cross_entropy(logits, target_idx)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    with torch.no_grad():
        model.concept_embeddings[index] = new_row.detach()
    registry.set_embedding(concept_id, new_row.detach().cpu().numpy().tolist())
    elapsed = time.perf_counter() - started
    return {"mechanism": "embedding_row_local_update",
            "concept_id": concept_id, "steps": int(steps),
            "train_seconds": float(elapsed),
            "estimated_training_flops": float(6 * model.embedding_dim * steps * 128),
            "query_encoder_frozen": True, "old_embeddings_unchanged": True}


# ---------------------------------------------------------------------------
# Lightweight neural classifier, KNN, hierarchical / hybrid / exhaustive / oracle
# ---------------------------------------------------------------------------

class NeuralClassifierRouter(nn.Module):
    def __init__(self, n_concepts: int, input_dim: int = TASK_FEATURE_DIM, hidden: int = 64):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_concepts))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train_classifier_router(
    registry: ConceptRegistry, train_initial: np.ndarray, train_goal: np.ndarray,
    train_labels: np.ndarray, val_initial: np.ndarray, val_goal: np.ndarray,
    val_valid_mask: np.ndarray, *, seed: int = 42, steps: int = 260,
    batch_size: int = 512, learning_rate: float = 0.003,
    device: str | torch.device = "cpu",
) -> tuple[NeuralClassifierRouter, dict[str, Any]]:
    target_device = torch.device(device)
    set_seed(int(seed))
    model = NeuralClassifierRouter(len(registry)).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng([int(seed), 3230])
    x_train = task_query_features(train_initial, train_goal, target_device)
    x_val = task_query_features(val_initial, val_goal, target_device)
    history = []; best_val_loss = float("inf"); best_state = None; best_step = 0
    mastery_step = None; mastery_accuracy = None
    started = time.perf_counter()
    for step in range(steps):
        idx = rng.integers(0, len(train_initial), size=min(batch_size, len(train_initial)))
        idx_t = torch.from_numpy(idx).to(target_device)
        logits = model(x_train[idx_t])
        labels = torch.from_numpy(train_labels[idx]).to(target_device, dtype=torch.long)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            model.eval()
            with torch.inference_mode():
                val_logits = model(x_val)
                val_loss = float(F.cross_entropy(
                    val_logits, torch.from_numpy(val_valid_mask.argmax(axis=1)).to(target_device)
                ).item())
                metrics = _evaluate_scores_accuracy(val_logits, val_valid_mask)
            model.train()
            history.append({"step": step + 1, "train_loss": float(loss.item()),
                            "val_loss": val_loss, **metrics,
                            "train_examples": int((step + 1) * len(idx))})
            if val_loss < best_val_loss:
                best_val_loss = val_loss; best_step = step + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            if mastery_step is None and metrics["task_success"] >= 0.95:
                mastery_step = step + 1; mastery_accuracy = metrics["task_success"]
    elapsed = time.perf_counter() - started
    model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()})
    model.eval()
    examples = steps * min(batch_size, len(train_initial))
    params = model.param_count()
    return model, {
        "architecture": "lightweight_neural_classifier", "seed": int(seed),
        "steps": int(steps), "batch_size": int(batch_size),
        "learning_rate": float(learning_rate), "param_count": int(params),
        "history": history, "best_step": int(best_step),
        "best_val_loss": float(best_val_loss),
        "steps_to_mastery_95": mastery_step,
        "accuracy_at_mastery_95": mastery_accuracy,
        "estimated_training_flops": float(6 * params * examples),
        "training_examples": int(examples), "train_seconds": float(elapsed),
    }


def score_classifier_batch(model: NeuralClassifierRouter, initial_states: np.ndarray,
                           goal_states: np.ndarray, device="cpu") -> np.ndarray:
    target = torch.device(device)
    x = task_query_features(initial_states, goal_states, target)
    model.eval()
    with torch.inference_mode():
        return model(x).cpu().numpy()


class KNNConceptRetriever:
    def __init__(self, reference_features: np.ndarray, reference_labels: np.ndarray,
                 *, k: int = 7, metric: str = "cosine"):
        self.reference = np.asarray(reference_features, dtype=np.float32)
        self.labels = np.asarray(reference_labels, dtype=np.int64)
        self.k = int(k); self.metric = metric
        if metric == "cosine":
            self.ref_norm = self.reference / np.maximum(
                np.linalg.norm(self.reference, axis=1, keepdims=True), 1e-9)

    def predict_scores(self, initial_states: np.ndarray, goal_states: np.ndarray,
                       n_concepts: int) -> np.ndarray:
        query = task_query_features_np(initial_states, goal_states).astype(np.float32)
        if self.metric == "cosine":
            q = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-9)
            sim = q @ self.ref_norm.T
        else:
            sim = -((query[:, None, :] - self.reference[None, :, :]) ** 2).sum(axis=2)
        scores = np.zeros((len(query), n_concepts), dtype=np.float64)
        for i in range(len(query)):
            order = np.argsort(-sim[i])[:self.k]
            for rank, idx in enumerate(order):
                scores[i, self.labels[idx]] += 1.0 / (rank + 1)
        return scores


@dataclass
class HierarchicalRetrievalRouter:
    """Capability-hierarchy retrieval using visible role metadata then compatibility rerank."""
    compatibility_model: CompatibilityScorer | None = None
    top_k: int = 1
    use_role_retrieval: bool = True
    name: str = "hierarchical_compatibility_retrieval"
    role_visibility: dict[str, bool] = field(default_factory=lambda: {
        "target_visible": True, "source_visible": True})

    def retrieve(self, registry: ConceptRegistry, initial_states: np.ndarray,
                 goal_states: np.ndarray, *, device="cpu") -> list[list[int]]:
        view = registry.public_views(**self.role_visibility)
        n = len(registry)
        candidates: list[list[int]] = []
        for i in range(len(initial_states)):
            if np.array_equal(initial_states[i], goal_states[i]):
                candidates.append([])
                continue
            changed = [int(v) for v in np.where(initial_states[i] != goal_states[i])[0]]
            cands = [c for c in range(n) if view["target_roles"][c] in changed]
            if not cands or not self.use_role_retrieval:
                # fallback: capability prefilter via target role available or all concepts
                cands = list(range(n))
            candidates.append(cands)
        return candidates

    def score(self, registry: ConceptRegistry, initial_states: np.ndarray,
              goal_states: np.ndarray, *, device="cpu") -> tuple[np.ndarray, list[list[int]]]:
        cands = self.retrieve(registry, initial_states, goal_states, device=device)
        n = len(registry)
        if self.compatibility_model is None:
            scores = np.zeros((len(initial_states), n), dtype=np.float64)
            for i, c in enumerate(cands):
                if c:
                    scores[i, c] = 1.0
            return scores, cands
        scores = score_compatibility_batch(
            self.compatibility_model, registry, initial_states, goal_states,
            device=device, candidate_indices=cands,
            **self.role_visibility)
        return scores, cands


class HybridRetrievalRerankRouter:
    """Embedding-similarity retrieval top-k followed by compatibility reranking."""

    def __init__(self, embedding_router: EmbeddingSimilarityRouter,
                 compatibility_model: CompatibilityScorer, *, retrieval_k: int = 5,
                 name: str = "hybrid_retrieval_rerank"):
        self.embedding_router = embedding_router
        self.compatibility_model = compatibility_model
        self.retrieval_k = int(retrieval_k)
        self.name = name

    def retrieve(self, registry: ConceptRegistry, initial_states: np.ndarray,
                 goal_states: np.ndarray, *, device="cpu") -> list[list[int]]:
        if len(registry) != self.embedding_router.n_concepts:
            # Embedding vocabulary mismatch (incremental registration requires local rows)
            raise ValueError("embedding router vocabulary does not match registry size")
        emb_scores = score_embedding_router_batch(
            self.embedding_router, initial_states, goal_states, device=device)
        k = min(self.retrieval_k, len(registry))
        return [list(np.argsort(-emb_scores[i])[:k]) for i in range(len(initial_states))]

    def score(self, registry: ConceptRegistry, initial_states: np.ndarray,
              goal_states: np.ndarray, *, device="cpu") -> tuple[np.ndarray, list[list[int]]]:
        cands = self.retrieve(registry, initial_states, goal_states, device=device)
        scores = score_compatibility_batch(
            self.compatibility_model, registry, initial_states, goal_states,
            device=device, candidate_indices=cands)
        return scores, cands


def exhaustive_concept_evaluation(
    registry: ConceptRegistry, initial_states: np.ndarray, goal_states: np.ndarray,
    *, target_visible: bool = True, source_visible: bool = True, device="cpu",
    return_scores: bool = True,
) -> dict[str, Any]:
    """Control baseline: execute every registered concept model for every query and check
    whether its predicted transition matches the desired outcome. Counts all executions."""
    target_device = torch.device(device)
    initial = np.asarray(initial_states, dtype=np.int64)
    goal = np.asarray(goal_states, dtype=np.int64)
    b = len(initial); n = len(registry)
    hits = np.zeros((b, n), dtype=bool)
    model_executions = 0
    forward_calls = 0
    started = time.perf_counter()
    for j, cid in enumerate(registry.ids()):
        meta = registry.metadata[cid]
        roles = registry.role_visible(cid, target_visible=target_visible,
                                      source_visible=source_visible)
        t = roles["target_role"]; s = roles["source_role"]
        if t is None or s is None:
            continue
        local = np.stack([initial[:, t], initial[:, s]], axis=1)
        x = torch.cat([F.one_hot(torch.from_numpy(local[:, 0]), VOCAB_SIZE),
                       F.one_hot(torch.from_numpy(local[:, 1]), VOCAB_SIZE)], dim=1).float().to(
            target_device)
        model = registry.load_model(cid, target_device)
        with torch.inference_mode():
            pred = torch.argmax(model(x), dim=1).cpu().numpy()
        model_executions += b
        forward_calls += 1
        next_states = initial.copy()
        next_states[:, t] = pred
        hits[:, j] = np.all(next_states == goal, axis=1)
    elapsed = time.perf_counter() - started
    # Selection: first concept whose predicted transition exactly matches goal; otherwise 0.
    selected = np.zeros(b, dtype=np.int64)
    for i in range(b):
        matches = np.where(hits[i])[0]
        if len(matches):
            selected[i] = int(matches[0])
    scores = hits.astype(np.float64) if return_scores else None
    return {"scores": scores, "selected_indices": selected, "model_executions": int(model_executions),
            "forward_calls": int(forward_calls), "latency_ms_total": elapsed * 1000.0,
            "latency_ms_per_query": elapsed * 1000.0 / max(b, 1)}


__all__ = [
    "TASK_FEATURE_DIM", "task_query_features", "task_query_features_np",
    "compatibility_features", "CompatibilityScorer", "train_compatibility_scorer",
    "score_compatibility_batch", "score_compatibility_candidates",
    "EmbeddingSimilarityRouter", "train_embedding_router",
    "score_embedding_router_batch", "register_embedding_local", "ensure_embedding_capacity",
    "NeuralClassifierRouter",
    "train_classifier_router", "score_classifier_batch", "KNNConceptRetriever",
    "HierarchicalRetrievalRouter", "HybridRetrievalRerankRouter",
    "exhaustive_concept_evaluation",
]
