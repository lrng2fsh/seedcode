"""Idea 3: evolve a local plasticity rule and compare with backprop."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch

from seedcode.neural_graph.persistence import _atomic_write_json


def _make_episode(rng):
    a, b, c = (rng.uniform(-1, 1) for _ in range(3))
    x_train = torch.tensor([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(12)],
                           dtype=torch.float32)
    x_eval = torch.tensor([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(12)],
                          dtype=torch.float32)
    y_train = (a * x_train[:, 0] + b * x_train[:, 1] + c).unsqueeze(1)
    y_eval = (a * x_eval[:, 0] + b * x_eval[:, 1] + c).unsqueeze(1)
    return x_train, y_train, x_eval, y_eval


def _init_params(seed, hidden=4):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(hidden, 2, generator=g) * 0.3
    b1 = torch.zeros(hidden)
    W2 = torch.randn(1, hidden, generator=g) * 0.3
    b2 = torch.zeros(1)
    B = torch.randn(1, hidden, generator=g) * 0.5
    return W1, b1, W2, b2, B


def _local_train(episode, rule, seed):
    lr_out, lr_hidden, decay = rule
    W1, b1, W2, b2, B = _init_params(seed)
    x, y = episode[0], episode[1]
    for _ in range(20):
        h = torch.tanh(x @ W1.T + b1)
        out = h @ W2.T + b2
        err = out - y
        W2 -= lr_out * (err.T @ h)
        b2 -= lr_out * err.mean(dim=0)
        hidden_err = (err @ B) * (1 - h * h)
        W1 -= lr_hidden * (hidden_err.T @ x) + decay * W1
        b1 -= lr_hidden * hidden_err.mean(dim=0)
    xv, yv = episode[2], episode[3]
    pred = torch.tanh(xv @ W1.T + b1) @ W2.T + b2
    return float(((pred - yv) ** 2).mean())


def _backprop_train(episode, seed):
    W1, b1, W2, b2, _ = _init_params(seed)
    params = [W1, b1, W2, b2]
    params = [p.clone().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(params, lr=0.01)
    x, y = episode[0], episode[1]
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        h = torch.tanh(x @ params[0].T + params[1])
        pred = h @ params[2].T + params[3]
        loss = ((pred - y) ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = torch.tanh(episode[2] @ params[0].T + params[1]) @ params[2].T + params[3]
        return float(((pred - episode[3]) ** 2).mean())


def run_evolve_rule(workspace: str | Path, *, seed: int = 9901,
                    generations: int = 10, population: int = 12) -> dict:
    workspace = Path(workspace); workspace.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    episodes = [_make_episode(rng) for _ in range(8)]
    def fitness(rule):
        return sum(_local_train(ep, rule, seed + i) for i, ep in enumerate(episodes)) / len(episodes)
    init_rules = [[math.exp(rng.uniform(-4, -1)), math.exp(rng.uniform(-4, -1)),
                   math.exp(rng.uniform(-5, -2))] for _ in range(population)]
    pop = [(fitness(rule), rule) for rule in init_rules]
    start = time.perf_counter()
    for gen in range(generations):
        pop.sort(key=lambda item: item[0])
        elite = pop[:max(2, population // 4)]
        new_pop = list(elite)
        while len(new_pop) < population:
            parent = rng.choice(elite)[1]
            child = [max(1e-6, p * math.exp(rng.gauss(0, 0.4))) for p in parent]
            new_pop.append((fitness(child), child))
        pop = new_pop
    pop.sort(key=lambda item: item[0])
    backprop_mse = sum(_backprop_train(ep, seed + i) for i, ep in enumerate(episodes)) / len(episodes)
    evolved_rule = pop[0][1]
    evolved_mse = pop[0][0]
    # Evaluate on fresh episodes not used for evolution.
    fresh = [_make_episode(rng) for _ in range(8)]
    held_evolved = sum(_local_train(ep, evolved_rule, seed + 100 + i)
                       for i, ep in enumerate(fresh)) / len(fresh)
    held_backprop = sum(_backprop_train(ep, seed + 100 + i)
                        for i, ep in enumerate(fresh)) / len(fresh)
    output = {
        "schema_version": "crazy-evolve-learning-rule-v1",
        "seed": seed, "generations": generations, "population": population,
        "evolved_rule": {"lr_out": evolved_rule[0], "lr_hidden": evolved_rule[1],
                         "decay": evolved_rule[2]},
        "evolution_mse": evolved_mse, "backprop_evolution_tasks_mse": backprop_mse,
        "heldout_local_rule_mse": held_evolved, "heldout_backprop_mse": held_backprop,
        "passed_promising_threshold": held_evolved <= held_backprop,
        "wall_seconds": time.perf_counter() - start,
    }
    _atomic_write_json(workspace / "evolve_learning_rule.json", output)
    return output
