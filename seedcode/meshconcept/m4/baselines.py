"""Strong M4 baselines and MeshConcept ablation arms.

All baselines receive only the public isolated-environment interface and public
observations.  No baseline imports hidden specs or evaluator ground truth.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from seedcode.meshconcept.m4.experiment_designer import _action_key
from seedcode.meshconcept.m4.hypotheses import Hypothesis
from seedcode.meshconcept.m4.investigator import Investigator, run_investigation
from seedcode.meshconcept.m4.observation import (
    EnvironmentDescription, Observation,
)
from seedcode.meshconcept.m4.scientific_memory import ScientificMemory
from seedcode.meshconcept.m4.validation import generate_validation_actions


def run_mesh_family_baseline(client, *, arm: str = "complete_mesh",
                             max_experiments: int = 240,
                             memory: ScientificMemory | None = None,
                             policy: str = "adaptive",
                             validation_experiments: int = 6,
                             tolerance: float = 0.03,
                             tracker=None, device: str = "cpu") -> dict[str, Any]:
    """Run a MeshConcept baseline/ablation arm through the same investigator."""
    if arm in ("complete_mesh", "mesh_without_memory", "mesh_without_reuse",
               "scratch"):
        use_memory_hypotheses = arm == "complete_mesh" and memory is not None
        use_memory_observations = arm == "complete_mesh" and memory is not None
        used_memory = None if arm in ("mesh_without_memory", "scratch") else memory
        result = run_investigation(
            client, policy=policy, max_experiments=max_experiments,
            memory=used_memory, use_memory_hypotheses=use_memory_hypotheses,
            use_memory_observations=use_memory_observations,
            validation_experiments=validation_experiments, tolerance=tolerance)
        result["baseline_arm"] = arm
        return result
    raise ValueError(f"unknown MeshConcept baseline arm: {arm}")


def run_policy_baseline(client, *, policy: str, max_experiments: int = 240,
                        validation_experiments: int = 6,
                        complexity_penalty: float = 0.35,
                        tolerance: float = 0.03,
                        label: str | None = None) -> dict[str, Any]:
    investigator = Investigator(
        policy=policy, max_experiments=max_experiments,
        validation_experiments=validation_experiments,
        complexity_penalty=complexity_penalty, tolerance=tolerance)
    result = investigator.investigate(client)
    result["baseline_arm"] = label or policy
    return result


# ---------------------------------------------------------------------------
# Continuous symbolic regression baseline (generic expression grammar)
# ---------------------------------------------------------------------------

@dataclass
class ContinuousPredictorBaseline:
    predict_fn: Callable[[Mapping[str, Any]], dict[str, float]]
    relevant_variables: dict[str, list[str]]
    output_names: list[str]
    model_state: dict[str, Any] = field(default_factory=dict)


def _eval_tree(node: tuple, cols: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    kind = node[0]
    if kind == "var":
        return np.asarray(cols[node[1]], dtype=np.float64)
    if kind == "const":
        return np.full(n, float(node[1]), dtype=np.float64)
    if kind == "unary":
        child = _eval_tree(node[2], cols, n)
        op = node[1]
        if op == "sin":
            return np.sin(child)
        if op == "cos":
            return np.cos(child)
        if op == "tanh":
            return np.tanh(child)
        if op == "square":
            return child * child
        if op == "abs":
            return np.abs(child)
        if op == "exp":
            return np.exp(np.clip(child, -6.0, 6.0))
        if op == "log":
            return np.log(np.abs(child) + 1e-4)
        if op == "sqrt":
            return np.sqrt(np.abs(child))
    if kind == "binary":
        left = _eval_tree(node[2], cols, n)
        right = _eval_tree(node[3], cols, n)
        op = node[1]
        if op == "add":
            return left + right
        if op == "sub":
            return left - right
        if op == "mul":
            return left * right
        if op == "div":
            return left / (np.abs(right) + 1e-3)
    return np.zeros(n, dtype=np.float64)


def _tree_size(node: tuple) -> int:
    if node[0] in ("var", "const"):
        return 1
    if node[0] == "unary":
        return 1 + _tree_size(node[2])
    return 1 + _tree_size(node[2]) + _tree_size(node[3])


def _tree_vars(node: tuple, out: set[str] | None = None) -> set[str]:
    out = set() if out is None else out
    if node[0] == "var":
        out.add(str(node[1]))
    elif node[0] == "unary":
        _tree_vars(node[2], out)
    elif node[0] == "binary":
        _tree_vars(node[2], out); _tree_vars(node[3], out)
    return out


def _tree_text(node: tuple) -> str:
    if node[0] == "var":
        return str(node[1])
    if node[0] == "const":
        return f"{float(node[1]):.3g}"
    if node[0] == "unary":
        return f"{node[1]}({_tree_text(node[2])})"
    return f"({_tree_text(node[2])} {node[1]} {_tree_text(node[3])})"


def _random_tree(rng: np.random.Generator, names: Sequence[str],
                 depth: int = 2) -> tuple:
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.72:
            return ("var", str(names[int(rng.integers(0, len(names)))]))
        return ("const", float(rng.normal(0.0, 1.0)))
    if rng.random() < 0.35:
        op = str(rng.choice(["sin", "cos", "tanh", "square", "abs", "exp", "log",
                             "sqrt"]))
        return ("unary", op, _random_tree(rng, names, depth - 1))
    op = str(rng.choice(["add", "sub", "mul", "div"]))
    return ("binary", op, _random_tree(rng, names, depth - 1),
            _random_tree(rng, names, depth - 1))


def _mutate_tree(rng: np.random.Generator, tree: tuple, names: Sequence[str],
                 max_depth: int = 3) -> tuple:
    if rng.random() < 0.25:
        return _random_tree(rng, names, depth=max_depth - 1)
    if tree[0] == "var":
        if rng.random() < 0.5:
            return ("var", str(names[int(rng.integers(0, len(names)))]))
        return ("const", float(rng.normal(0.0, 1.0)))
    if tree[0] == "const":
        return ("const", float(tree[1] + rng.normal(0.0, 0.5)))
    if tree[0] == "unary":
        return ("unary", tree[1], _mutate_tree(rng, tree[2], names, max_depth))
    return ("binary", tree[1], _mutate_tree(rng, tree[2], names, max_depth),
            _mutate_tree(rng, tree[3], names, max_depth))


def _fit_symbolic_population(X: np.ndarray, y: np.ndarray,
                             input_names: Sequence[str], rng: np.random.Generator,
                             *, population: int = 40, generations: int = 14
                             ) -> tuple[tuple, float, float, float, str]:
    n = len(y)
    cols = {name: np.asarray(X[:, i], dtype=np.float64)
            for i, name in enumerate(input_names)}
    y = np.asarray(y, dtype=np.float64)
    var_y = max(1e-9, float(np.var(y)))
    pop: list[tuple] = [_random_tree(rng, input_names, 2) for _ in range(population)]
    best: tuple[float, tuple, float, float] | None = None

    def score(tree: tuple) -> tuple[float, float, float]:
        feat = _eval_tree(tree, cols, n)
        if not np.all(np.isfinite(feat)) or float(np.std(feat)) < 1e-9:
            return float("inf"), 0.0, 0.0
        design = np.column_stack([np.ones(n), feat])
        try:
            coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
        except np.linalg.LinAlgError:
            return float("inf"), 0.0, 0.0
        pred = design @ coeffs
        mse = float(np.mean((pred - y) ** 2))
        complexity = _tree_size(tree)
        fitness = mse + 1e-5 * complexity * var_y
        return fitness, float(coeffs[0]), float(coeffs[1])

    scored: list[tuple[float, tuple, float, float]] = []
    for tree in pop:
        fit, a, b = score(tree)
        scored.append((fit, tree, a, b))
    scored.sort(key=lambda item: item[0])
    best = scored[0]
    for _ in range(max(0, int(generations) - 1)):
        elites = [item[1] for item in scored[:max(4, population // 5)]]
        new_pop = list(elites)
        while len(new_pop) < population:
            parent = elites[int(rng.integers(0, len(elites)))]
            new_pop.append(_mutate_tree(rng, parent, input_names, max_depth=2))
        scored = []
        for tree in new_pop:
            fit, a, b = score(tree)
            scored.append((fit, tree, a, b))
        scored.sort(key=lambda item: item[0])
        if scored[0][0] < best[0]:
            best = scored[0]
    assert best is not None
    fitness, tree, a, b = best
    # Compute original scale MSE for reporting.
    feat = _eval_tree(tree, cols, n)
    pred = a + b * feat
    mse = float(np.mean((pred - y) ** 2))
    return tree, float(a), float(b), mse, _tree_text(tree)


def run_symbolic_regression_baseline(
    client, desc: EnvironmentDescription, *, max_experiments: int = 24,
    seed: int = 42, population: int = 36, generations: int = 12,
    device: str = "cpu", tracker=None,
) -> ContinuousPredictorBaseline:
    if desc.schema != "continuous":
        raise ValueError("symbolic regression baseline applies to continuous schemas")
    input_names = list(desc.inputs)
    outputs = list(desc.outputs)
    initial = client.reset()
    observations = list(initial)
    rng = np.random.default_rng([int(seed), 5501])
    specs = {v["name"]: v for v in desc.variables}
    bounds = []
    for name in input_names:
        lo, hi = specs[name].get("lower"), specs[name].get("upper")
        bounds.append((float(lo if lo is not None else -2.0),
                       float(hi if hi is not None else 2.0)))
    # Mixed coverage/random data collection (non-adaptive symbolic regression control).
    extra = min(int(max_experiments), 24)
    for idx in range(extra):
        action = {}
        for j, name in enumerate(input_names):
            if idx % 5 == 0:
                action[name] = float(bounds[j][0] if (idx + j) % 2 == 0 else bounds[j][1])
            elif idx % 5 == 1:
                action[name] = float(np.clip(0.0, bounds[j][0], bounds[j][1]))
            else:
                action[name] = float(rng.uniform(bounds[j][0], bounds[j][1]))
        if client.experiments_used >= client.max_experiments:
            break
        observations.append(client.experiment(action))
    X = np.asarray([[float(o.variables[name]) for name in input_names]
                    for o in observations], dtype=np.float64)
    predictors: dict[str, Callable[[Mapping[str, Any]], float]] = {}
    relevant: dict[str, list[str]] = {}
    states: dict[str, Any] = {}
    for output in outputs:
        y = np.asarray([float(o.variables[output]) for o in observations],
                       dtype=np.float64)
        tree, a, b, mse, text = _fit_symbolic_population(
            X, y, input_names, rng, population=population, generations=generations)
        names_in_tree = sorted(_tree_vars(tree))

        def make_predictor(tree_=tree, a_=a, b_=b):
            def predict(row: Mapping[str, Any]) -> float:
                cols = {name: np.asarray([float(row[name])], dtype=np.float64)
                        for name in input_names}
                value = _eval_tree(tree_, cols, 1)[0]
                return float(a_ + b_ * value)
            return predict

        predictors[output] = make_predictor()
        relevant[output] = names_in_tree
        states[output] = {"expression": f"{a:.6g} + {b:.6g}*({text})",
                          "train_mse": mse, "expression_variables": names_in_tree}
    model = ContinuousPredictorBaseline(
        predict_fn=lambda row: {out: predictors[out](row) for out in outputs},
        relevant_variables=relevant, output_names=outputs,
        model_state={"model_type": "symbolic_regression_evolutionary",
                     "outputs": states, "experiments_used": len(observations) - len(initial),
                     "training_examples": len(observations)})
    return model


# ---------------------------------------------------------------------------
# Small neural predictor baseline
# ---------------------------------------------------------------------------

def run_neural_predictor_baseline(
    client, desc: EnvironmentDescription, *, max_experiments: int = 16,
    steps: int = 160, seed: int = 42, device: str = "cpu",
    hidden_dim: int = 32, tracker=None,
) -> ContinuousPredictorBaseline:
    if desc.schema != "continuous":
        raise ValueError("neural predictor baseline applies to continuous schemas")
    import torch
    import torch.nn as nn
    torch.manual_seed(int(seed))
    target_device = torch.device(device if device == "cpu" or torch.cuda.is_available()
                                 else "cpu")
    input_names = list(desc.inputs)
    outputs = list(desc.outputs)
    initial = client.reset()
    observations = list(initial)
    rng = np.random.default_rng([int(seed), 5502])
    specs = {v["name"]: v for v in desc.variables}
    bounds = []
    for name in input_names:
        lo, hi = specs[name].get("lower"), specs[name].get("upper")
        bounds.append((float(lo if lo is not None else -2.0),
                       float(hi if hi is not None else 2.0)))
    extra = min(int(max_experiments), 16)
    for idx in range(extra):
        if client.experiments_used >= client.max_experiments:
            break
        action = {name: float(rng.uniform(bounds[j][0], bounds[j][1]))
                  for j, name in enumerate(input_names)}
        observations.append(client.experiment(action))
    X = np.asarray([[float(o.variables[name]) for name in input_names]
                    for o in observations], dtype=np.float64)
    Y = np.asarray([[float(o.variables[name]) for name in outputs]
                    for o in observations], dtype=np.float64)
    x_mean = X.mean(axis=0, keepdims=True); x_std = X.std(axis=0, keepdims=True)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    y_mean = Y.mean(axis=0, keepdims=True); y_std = Y.std(axis=0, keepdims=True)
    y_std = np.where(y_std < 1e-6, 1.0, y_std)
    Xn = (X - x_mean) / x_std
    Yn = (Y - y_mean) / y_std
    model = nn.Sequential(
        nn.Linear(len(input_names), hidden_dim), nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        nn.Linear(hidden_dim, len(outputs)),
    ).to(target_device)
    params = int(sum(p.numel() for p in model.parameters()))
    if tracker is not None:
        tracker.check_model(params)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    xt = torch.tensor(Xn, dtype=torch.float32, device=target_device)
    yt = torch.tensor(Yn, dtype=torch.float32, device=target_device)
    batch_size = min(32, len(Xn))
    started = time.perf_counter()
    model.train()
    for step in range(int(steps)):
        idx = torch.randint(0, len(Xn), (batch_size,), device=target_device)
        pred = model(xt[idx])
        loss = torch.mean((pred - yt[idx]) ** 2)
        optimiser.zero_grad(); loss.backward(); optimiser.step()
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    train_seconds = time.perf_counter() - started
    if tracker is not None:
        tracker.record_training(steps=int(steps), examples=int(steps * batch_size),
                                flops=float(6 * params * steps * batch_size), models=1)
    model.eval()
    with torch.inference_mode():
        preds = model(xt).cpu().numpy()
    train_mse = float(np.mean((preds - Yn) ** 2))
    # Permutation importance for relevant-variable ranking (public model only).
    importance: dict[str, dict[str, float]] = {out: {} for out in outputs}
    with torch.inference_mode():
        base_pred = model(xt).cpu().numpy()
        for j, name in enumerate(input_names):
            perm = xt.clone()
            perm[:, j] = perm[torch.randperm(len(perm), device=target_device), j]
            diff = float(np.mean((model(perm).cpu().numpy() - base_pred) ** 2))
            for k, out in enumerate(outputs):
                importance[out][name] = float(np.mean(
                    (model(perm).cpu().numpy()[:, k] - base_pred[:, k]) ** 2))
    relevant = {out: [name for name, _ in sorted(importance[out].items(),
                                                 key=lambda kv: -kv[1])]
                for out in outputs}

    def predict(row: Mapping[str, Any]) -> dict[str, float]:
        xv = np.asarray([[float(row[name]) for name in input_names]], dtype=np.float64)
        xn = (xv - x_mean) / x_std
        with torch.inference_mode():
            yn = model(torch.tensor(xn, dtype=torch.float32,
                                    device=target_device)).cpu().numpy()[0]
        values = yn * y_std[0] + y_mean[0]
        return {out: float(values[k]) for k, out in enumerate(outputs)}

    return ContinuousPredictorBaseline(
        predict_fn=predict, relevant_variables=relevant, output_names=outputs,
        model_state={"model_type": "small_mlp", "parameters": params,
                     "hidden_dim": hidden_dim, "training_steps": int(steps),
                     "training_examples": int(steps * batch_size),
                     "train_seconds": float(train_seconds),
                     "train_mse_normalized": train_mse,
                     "experiments_used": len(observations) - len(initial),
                     "permutation_importance": importance})


# ---------------------------------------------------------------------------
# Relevant causal/dependency baseline (continuous correlation + polynomial fit)
# ---------------------------------------------------------------------------

def run_causal_dependency_baseline(
    client, desc: EnvironmentDescription, *, max_experiments: int = 24,
    seed: int = 42, device: str = "cpu", tracker=None,
) -> ContinuousPredictorBaseline:
    if desc.schema != "continuous":
        raise ValueError("continuous causal/dependency baseline applies to continuous "
                         "schemas")
    input_names = list(desc.inputs)
    outputs = list(desc.outputs)
    initial = client.reset()
    observations = list(initial)
    rng = np.random.default_rng([int(seed), 5503])
    specs = {v["name"]: v for v in desc.variables}
    bounds = []
    for name in input_names:
        lo, hi = specs[name].get("lower"), specs[name].get("upper")
        bounds.append((float(lo if lo is not None else -2.0),
                       float(hi if hi is not None else 2.0)))
    extra = min(int(max_experiments), 24)
    for idx in range(extra):
        if client.experiments_used >= client.max_experiments:
            break
        action = {name: float(rng.uniform(bounds[j][0], bounds[j][1]))
                  for j, name in enumerate(input_names)}
        observations.append(client.experiment(action))
    X = np.asarray([[float(o.variables[name]) for name in input_names]
                    for o in observations], dtype=np.float64)
    models: dict[str, dict[str, Any]] = {}
    for output in outputs:
        y = np.asarray([float(o.variables[output]) for o in observations],
                       dtype=np.float64)
        if float(np.std(y)) < 1e-9:
            models[output] = {"coeffs": None, "selected": [], "mean": float(np.mean(y)),
                              "bic": -1e9}
            continue
        # Correlation + quadratic mutual-information style screening.
        scores = []
        for j, name in enumerate(input_names):
            x = X[:, j]
            corr = abs(float(np.corrcoef(x, y)[0, 1])) if np.std(x) > 1e-9 else 0.0
            x2 = x * x
            corr2 = abs(float(np.corrcoef(x2, y)[0, 1])) if np.std(x2) > 1e-9 else 0.0
            scores.append((max(corr, corr2), name, j))
        scores.sort(reverse=True)
        selected = [name for score, name, _ in scores if score > 0.12][:3]
        if not selected:
            selected = [scores[0][1]]
        idxs = [input_names.index(name) for name in selected]
        features = [np.ones(len(y))]
        names_features = ["1"]
        for j in idxs:
            features.append(X[:, j]); names_features.append(input_names[j])
            features.append(X[:, j] ** 2); names_features.append(input_names[j] + "^2")
            features.append(np.abs(X[:, j])); names_features.append("|" + input_names[j] + "|")
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                features.append(X[:, idxs[a]] * X[:, idxs[b]])
                names_features.append(input_names[idxs[a]] + "*" + input_names[idxs[b]])
        D = np.column_stack(features)
        try:
            coeffs, *_ = np.linalg.lstsq(D, y, rcond=None)
            mse = float(np.mean((D @ coeffs - y) ** 2))
        except np.linalg.LinAlgError:
            coeffs = np.zeros(D.shape[1]); mse = float(np.var(y))
        models[output] = {"coeffs": coeffs, "selected": selected,
                          "feature_names": names_features, "mse": mse}

    def predict(row: Mapping[str, Any]) -> dict[str, float]:
        values: dict[str, float] = {}
        for output in outputs:
            m = models[output]
            if m.get("coeffs") is None:
                values[output] = float(m.get("mean", 0.0))
                continue
            feat = []
            for fname in m["feature_names"]:
                if fname == "1":
                    feat.append(1.0)
                elif fname.startswith("|") and fname.endswith("|"):
                    feat.append(abs(float(row[fname[1:-1]])))
                elif fname.endswith("^2"):
                    v = float(row[fname[:-2]]); feat.append(v * v)
                elif "*" in fname:
                    a, b = fname.split("*", 1)
                    feat.append(float(row[a]) * float(row[b]))
                else:
                    feat.append(float(row[fname]))
            values[output] = float(np.dot(np.asarray(feat), m["coeffs"]))
        return values

    relevant = {out: list(models[out]["selected"]) for out in outputs}
    return ContinuousPredictorBaseline(
        predict_fn=predict, relevant_variables=relevant, output_names=outputs,
        model_state={"model_type": "relevant_dependency_polynomial",
                     "outputs": {out: {"selected_inputs": models[out]["selected"],
                                       "mse": models[out].get("mse")}
                                 for out in outputs},
                     "experiments_used": len(observations) - len(initial),
                     "training_examples": len(observations)})
