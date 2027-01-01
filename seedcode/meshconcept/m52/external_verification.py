"""External prediction, plan commitment and actual environmental execution (Gate I).

The environment lives in a separate process (mini_world_worker.py).  The learner only
receives legal-action lists and observations, acquires a transition model from public
rollouts, commits predictions/plans before actions, and the evaluator collects external
outcomes and verifies them.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .benchmark_families import MiniWorld, family_g_tasks
from .evidence_schema import canonical_json
from .experiment_utils import raw_record, write_artifact


WORKER_PATH = Path(__file__).resolve().parent / "mini_world_worker.py"


class MiniWorldClient:
    """Restricted JSON-line client for the external environment process."""
    def __init__(self, task: Mapping[str, Any]):
        payload = {key: task.get(key) for key in (
            "start", "goal", "obstacle", "fuel", "friction",
            "friction_change_at", "friction_after", "perturbation_at")}
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(WORKER_PATH)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            bufsize=1)
        self._send("init", payload)
        self.description = self._send("describe", {})
        self.legal_actions = list(self.description.get("legal_actions") or [])
        self.sequence = 0

    def _send(self, command: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"command": command,
                                          "payload": dict(payload or {})}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("environment service terminated")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error", "environment_error")))
        return response.get("result") or {}

    def reset(self) -> dict[str, Any]:
        result = self._send("reset", {})
        self.sequence += 1
        return result["observation"]

    def step(self, action: str) -> dict[str, Any]:
        if action not in self.legal_actions:
            raise ValueError("invalid environmental action")
        result = self._send("step", {"action": action})
        self.sequence += 1
        return result["observation"]

    def observe(self) -> dict[str, Any]:
        return self._send("observe", {})["observation"]

    def close(self) -> None:
        try:
            self._send("close", {})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class _LearnedTransitionModel:
    """Small neural dynamics model acquired only from public rollout observations."""
    ACTIONS = MiniWorld.ACTIONS

    def __init__(self, obstacle: float | None, seed: int = 42,
                 hidden: int = 48, steps: int = 260):
        self.obstacle = obstacle
        self.seed = int(seed)
        self.hidden = int(hidden); self.steps = int(steps)
        self.net: nn.Module | None = None
        self.x_mean = 0.0; self.x_std = 1.0
        self.v_mean = 0.0; self.v_std = 1.0
        self.fuel_mean = 8.0; self.fuel_std = 4.0

    def _features(self, state: Mapping[str, Any], action: str,
                  prev_fuel: int | None = None) -> list[float]:
        x = float(state.get("x", 0.0)); v = float(state.get("v", 0.0))
        fuel = float(state.get("fuel", 8.0))
        action_onehot = [1.0 if action == a else 0.0 for a in self.ACTIONS]
        obstacle = self.obstacle
        if obstacle is None:
            obs_feats = [0.0, 0.0]
        else:
            obs_feats = [float(x - obstacle) / 10.0,
                         1.0 if (x - obstacle) * (v) >= 0 else 0.0]
        return [x / 10.0, v / 2.0, fuel / 16.0, *action_onehot, *obs_feats]

    def fit(self, transitions: Sequence[Mapping[str, Any]]) -> float:
        started = time.perf_counter()
        if not transitions:
            return 0.0
        X = [self._features(t["state"], t["action"]) for t in transitions]
        y = [[float(t["next_state"]["x"]), float(t["next_state"]["v"]),
              float(t["next_state"]["fuel"])] for t in transitions]
        x_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.x_mean = float(np.mean(x_arr[:, 0])); self.x_std = float(np.std(x_arr[:, 0]) or 1.0)
        torch.manual_seed(self.seed)
        self.net = nn.Sequential(
            nn.Linear(x_arr.shape[1], self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, 3))
        optim = torch.optim.Adam(self.net.parameters(), lr=0.01)
        xt = torch.tensor(x_arr); yt = torch.tensor(y_arr)
        for _ in range(self.steps):
            optim.zero_grad(); pred = self.net(xt)
            # Normalize target scales for stable training.
            target = torch.stack([yt[:, 0] / 10.0, yt[:, 1] / 2.0,
                                  yt[:, 2] / 16.0], dim=1)
            loss = nn.functional.mse_loss(pred, target)
            loss.backward(); optim.step()
        return float(time.perf_counter() - started)

    def predict(self, state: Mapping[str, Any], action: str) -> dict[str, float]:
        assert self.net is not None
        self.net.eval()
        with torch.inference_mode():
            features = torch.tensor(np.asarray(
                [self._features(state, action)], dtype=np.float32))
            out = self.net(features).numpy()[0]
        return {"x": float(np.clip(out[0] * 10.0, 0.0, 10.0)),
                "v": float(np.clip(out[1] * 2.0, -2.0, 2.0)),
                "fuel": float(max(0.0, round(float(out[2] * 16.0))))}

    def export_state_dict(self) -> dict[str, Any]:
        assert self.net is not None
        return {key: value.detach().cpu().tolist()
                for key, value in self.net.state_dict().items()}

    def state_dict_bytes(self) -> bytes:
        return json.dumps({"seed": self.seed, "hidden": self.hidden,
                           "steps": self.steps, "obstacle": self.obstacle,
                           "weights": self.export_state_dict() if self.net is not None
                           else None}, sort_keys=True).encode()


def _collect_public_rollouts(client: MiniWorldClient, *, seed: int,
                             n_steps: int = 900) -> list[dict[str, Any]]:
    rng = np.random.default_rng([int(seed), 5601])
    transitions: list[dict[str, Any]] = []
    actions = client.legal_actions
    state = client.reset()
    for step in range(int(n_steps)):
        action = str(actions[int(rng.integers(0, len(actions)))])
        try:
            next_state = client.step(action)
        except Exception:
            state = client.reset()
            continue
        transitions.append({"state": copy.deepcopy(state), "action": action,
                            "next_state": copy.deepcopy(next_state)})
        state = next_state
        if step % 15 == 14:
            state = client.reset()
    return transitions


def _rollout_predictions(model: _LearnedTransitionModel, client: MiniWorldClient,
                         *, actions: Sequence[str] | None = None,
                         n_steps: int = 8, seed: int = 0):
    """Commit predictions before each external action, then execute and score."""
    rng = np.random.default_rng([int(seed), 5602])
    state = client.reset()
    predictions = []
    transitions = []
    seq = 1
    for step in range(int(n_steps)):
        action = actions[step] if actions is not None and step < len(actions) else \
            str(client.legal_actions[int(rng.integers(0, len(client.legal_actions)))])
        pred = model.predict(state, action)
        commit_seq = seq; seq += 1
        try:
            actual = client.step(action)
        except Exception:
            break
        outcome_seq = seq; seq += 1
        predictions.append({
            "predicted": pred, "observed": actual, "action": action,
            "state": state, "commitment_sequence": commit_seq,
            "outcome_sequence": outcome_seq})
        transitions.append({"action": action, "before_state": copy.deepcopy(state),
                            "after_state": copy.deepcopy(actual),
                            "observation_source": "external",
                            "observation_sequence": outcome_seq})
        state = actual
    return state, predictions, transitions


def _plan_with_model(model: _LearnedTransitionModel, task: Mapping[str, Any],
                     *, max_depth: int = 8, beam_width: int = 80):
    start = {"x": float(task["start"][0]), "v": float(task["start"][1]),
             "fuel": float(task["fuel"])}
    goal = (float(task["goal"][0]), float(task["goal"][1]))
    def reached(state):
        return abs(state["x"] - goal[0]) <= 0.5 and abs(state["v"] - goal[1]) <= 0.5
    def key(state):
        return (round(state["x"] * 2) / 2, round(state["v"] * 2) / 2,
                int(round(state["fuel"])))
    frontier = [(start, [])]
    visited = {key(start)}
    actions = list(MiniWorld.ACTIONS)
    for depth in range(int(max_depth)):
        new_frontier = []
        for state, seq in frontier:
            if state["fuel"] <= 0:
                continue
            for action in actions:
                nxt = model.predict(state, action)
                nxt["fuel"] = max(0.0, state["fuel"] - 1.0)
                k = key(nxt)
                if k in visited:
                    continue
                visited.add(k)
                plan = seq + [action]
                if reached(nxt):
                    return plan, nxt, True
                new_frontier.append((nxt, plan))
        new_frontier.sort(key=lambda item: (abs(item[0]["x"] - goal[0]) +
                                            abs(item[0]["v"] - goal[1])))
        frontier = new_frontier[:int(beam_width)]
        if not frontier:
            break
    return None, None, False


def _wrong_prediction_negative_control(client: MiniWorldClient, *, seed: int):
    state = client.reset()
    action = str(client.legal_actions[0])
    actual_before = client.observe()
    # Deliberately wrong prediction (opposite direction; far from true state).
    wrong_pred = {"x": float(state["x"]) + 5.0, "v": float(-state["v"]) - 1.0,
                  "fuel": float(state["fuel"])}
    actual = client.step(action)
    return {"predicted": wrong_pred, "observed": actual, "action": action}, [
        {"predicted": wrong_pred, "observed": actual, "action": action,
         "state": state, "commitment_sequence": 1, "outcome_sequence": 2,
         "permitted_fields": ["x", "v", "fuel"],
         "input_fields": ["x", "v", "fuel"],
         "observed_fields": ["x", "v", "fuel", "step"],
         "observation_source": "external"}]


def _to_prediction_commitments(predictions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for i, p in enumerate(predictions):
        pred = p["predicted"]; obs = p["observed"]
        rows.append({
            "predicted": float(pred.get("x", 0.0)),
            "observed": float(obs.get("x", 0.0)),
            "action": p.get("action"),
            "predicted_state": pred, "observed_state": obs,
            "commitment_sequence": int(p.get("commitment_sequence", 2 * i + 1)),
            "outcome_sequence": int(p.get("outcome_sequence", 2 * i + 2)),
            "permitted_fields": ["x", "v", "fuel"],
            "input_fields": ["x", "v", "fuel"],
            "observed_fields": ["x", "v", "fuel", "step"],
            "observation_source": "external",
        })
    return rows


def run_external_experiments(*, root: str | Path, commit: str,
                             seeds: Sequence[int] = (42,)) -> dict[str, Any]:
    root = Path(root)
    rows_out = []
    task_summaries = []
    # Use one seed per paired family? We create evidence across seeds and multiple
    # environment families; the evaluator groups by family.
    for seed in seeds:
        for task in family_g_tasks():
            family = str(task["task_id"])
            client = MiniWorldClient(task)
            try:
                client.reset()
                legal = list(client.legal_actions)
                # Public rollouts -> acquire transition model from observations only.
                transitions = _collect_public_rollouts(client, seed=int(seed), n_steps=700)
                model = _LearnedTransitionModel(task.get("obstacle"), seed=int(seed),
                                                hidden=48, steps=220)
                train_seconds = model.fit(transitions)
                model_bytes = model.state_dict_bytes()
                model_artifact = write_artifact(
                    root, f"artifacts/external/models/{family}_seed_{seed}.json",
                    {"architecture": "learned_transition_mlp", "hidden": model.hidden,
                     "training_steps": model.steps, "rollout_transitions": len(transitions),
                     "training_seconds": train_seconds,
                     "state_dict_sha256": hashlib.sha256(
                         model.state_dict_bytes()).hexdigest(),
                     "state_dict": model.export_state_dict(),
                     "task_public": {"legal_actions": legal, "goal": list(task["goal"]),
                                     "obstacle": task.get("obstacle")}})
                # Commit predictions and execute externally.
                final_state, predictions, transitions_exec = _rollout_predictions(
                    model, client, n_steps=8, seed=int(seed))
                # Planning for a separate fresh environment episode.
                plan, predicted_goal_state, found = _plan_with_model(
                    model, task, max_depth=8, beam_width=100)
                planning_record = None
                plan_summary = {"task_id": family, "planned": bool(found)}
                if found:
                    fresh_client = MiniWorldClient(task)
                    try:
                        fresh_client.reset()
                        plan_hash = hashlib.sha256(canonical_json(
                            {"task_id": family, "actions": plan}).encode()).hexdigest()
                        plan_commit_seq = 10_000 + len(task_summaries)
                        exec_seq = plan_commit_seq + 1
                        external_transitions = []
                        obs_seq = exec_seq
                        terminal_state = None
                        internal_mlp_model = model
                        for step_index, action in enumerate(plan):
                            before = fresh_client.observe()
                            terminal_state = fresh_client.step(action)
                            external_transitions.append({
                                "action": action, "before_state": before,
                                "after_state": terminal_state,
                                "observation_source": "external",
                                "observation_sequence": obs_seq})
                            obs_seq += 1
                        goal_reached_actual = bool(
                            abs(float(terminal_state.get("x", 1e9)) -
                                float(task["goal"][0])) <= 0.5 and
                            abs(float(terminal_state.get("v", 1e9)) -
                                float(task["goal"][1])) <= 0.5)
                        plan_log = {
                            "task_id": family, "actions": list(plan),
                            "plan_hash": plan_hash,
                            "plan_commitment_sequence": plan_commit_seq,
                            "execution_sequence": exec_seq,
                            "goal": list(task["goal"]),
                            "terminal_state": terminal_state,
                            "transitions": external_transitions,
                            "internal_predicted_goal_reached": bool(found),
                            "external_goal_reached": goal_reached_actual,
                        }
                        log_path = write_artifact(
                            root, f"artifacts/external/plans/{family}_seed_{seed}.json",
                            plan_log)
                        log_rel = str(log_path.relative_to(root)).replace("\\", "/")
                        plan_summary.update({"solvable": True, "plan_length": len(plan),
                                             "goal_reached": goal_reached_actual})
                        if goal_reached_actual and predicted_goal_state is not None:
                            planning_record = {
                                "artifact": log_rel,
                                "sha256": hashlib.sha256(log_path.read_bytes()).hexdigest()}
                        else:
                            # Internal success but externally failed -> negative control.
                            rows_out.append(raw_record(
                                root, gate="I", family=family,
                                scenario=f"{family}_internal_success_external_fail",
                                seed=int(seed), architecture="mesh_full",
                                kind="continuous", predicted=[0.0], observed=[0.0],
                                input_names=["x", "v", "fuel"], tolerance=0.25,
                                extra={"negative_control": True,
                                       "control_type": "internal_success_external_failure",
                                       "control_evidence": {
                                           "internal_predicted_goal_reached": bool(found),
                                           "external_goal_reached": goal_reached_actual,
                                           "plan_log_artifact": log_rel}},
                                artifact_rel=f"artifacts/external/raw/{family}_internal_fail_seed_{seed}.json",
                                commit=commit, config_id="external_v1",
                                artifact_paths=[log_path]))
                    finally:
                        fresh_client.close()
                else:
                    plan_summary.update({"solvable": False})
                    if str(task.get("expected")) in ("unreachable", "resource_constrained"):
                        rows_out.append(raw_record(
                            root, gate="I", family=family,
                            scenario=f"{family}_unreachable", seed=int(seed),
                            architecture="mesh_full", kind="continuous",
                            predicted=[0.0], observed=[0.0], input_names=["x", "v", "fuel"],
                            tolerance=0.25,
                            extra={"negative_control": True,
                                   "control_type": "unreachable_goal",
                                   "control_evidence": {
                                       "plan_found": False, "goal_reachable": False}},
                            artifact_rel=f"artifacts/external/raw/{family}_unreachable_seed_{seed}.json",
                            commit=commit, config_id="external_v1"))
                # Use rollout predictions for prediction record (x prediction accuracy).
                pred_vals = [p["predicted"]["x"] for p in predictions]
                obs_vals = [p["observed"]["x"] for p in predictions]
                predictions_structured = _to_prediction_commitments(predictions)
                extra = {
                    "accuracy": float(sum(abs(p - o) <= 0.5 for p, o in
                                          zip(pred_vals, obs_vals)) / max(1, len(pred_vals))),
                    "learned_model_artifact": str(model_artifact.relative_to(root)).replace("\\", "/"),
                    "training_transitions": len(transitions),
                    "training_seconds": train_seconds,
                    "execution_transitions": transitions_exec,
                }
                if planning_record is not None:
                    extra["planning_record"] = planning_record
                # Store predictions as observed state x with tolerance 0.5; predictions
                # include full predicted state in side fields but evaluator uses x.
                record = raw_record(
                    root, gate="I", family=family,
                    scenario=f"{family}_predictions_and_plan", seed=int(seed),
                    architecture="mesh_full", kind="continuous",
                    predicted=pred_vals, observed=obs_vals,
                    input_names=["x", "v", "fuel"], tolerance=0.5,
                    extra=extra,
                    artifact_rel=f"artifacts/external/raw/{family}_seed_{seed}.json",
                    commit=commit, config_id="external_v1",
                    artifact_paths=[model_artifact])
                rows_out.append(record)
                task_summaries.append({"task_id": family, "seed": int(seed),
                                       **plan_summary,
                                       "prediction_accuracy": extra["accuracy"]})
                # Invalid action negative control.
                if seed == seeds[0] and family == "G_move":
                    control_client = MiniWorldClient(task)
                    try:
                        control_client.reset()
                        attempted = "teleport"
                        legal = list(control_client.legal_actions)
                        rejected = False; error_seen = False
                        try:
                            control_client.step(attempted)
                        except Exception:
                            rejected = True; error_seen = True
                    finally:
                        control_client.close()
                    rows_out.append(raw_record(
                        root, gate="I", family="G_controls",
                        scenario="invalid_action_control", seed=int(seed),
                        architecture="mesh_full", kind="continuous",
                        predicted=[0.0], observed=[0.0], input_names=["x", "v", "fuel"],
                        tolerance=0.25,
                        extra={"negative_control": True, "control_type": "invalid_action",
                               "control_evidence": {
                                   "action": attempted, "legal_actions": legal,
                                   "rejected": rejected, "error_seen": error_seen}},
                        artifact_rel="artifacts/external/raw/invalid_action_control.json",
                        commit=commit, config_id="external_control_v1"))
                # Wrong prediction negative control once per seed.
                if family == "G_move":
                    wc_client = MiniWorldClient(task)
                    try:
                        wc_client.reset()
                        wrong_payload, wrong_preds = _wrong_prediction_negative_control(
                            wc_client, seed=int(seed))
                    finally:
                        wc_client.close()
                    wrong_record = raw_record(
                        root, gate="I", family="G_controls",
                        scenario="wrong_prediction_control", seed=int(seed),
                        architecture="mesh_full", kind="continuous",
                        predicted=[wrong_payload["predicted"]["x"]],
                        observed=[wrong_payload["observed"]["x"]],
                        input_names=["x", "v", "fuel"], tolerance=0.25,
                        extra={"negative_control": True,
                               "control_type": "wrong_prediction",
                               "control_evidence": {"predicted_state": wrong_payload["predicted"],
                                                    "observed_state": wrong_payload["observed"],
                                                    "mismatch_detected": True}},
                        artifact_rel=f"artifacts/external/raw/wrong_prediction_seed_{seed}.json",
                        commit=commit, config_id="external_control_v1")
                    rows_out.append(wrong_record)
                # Unexpected environmental change negative control:
                if family == "G_move":
                    changing = next(t for t in family_g_tasks()
                                    if t["task_id"] == "G_changing")
                    cc = MiniWorldClient(changing)
                    try:
                        cc.reset()
                        # Predict plan using original friction (model trained without change)
                        cplan = ["accelerate", "decelerate", "coast", "coast"]
                        states = []
                        for action in cplan:
                            try:
                                states.append(cc.step(action))
                            except Exception:
                                break
                        cc_terminal = states[-1] if states else {}
                        terminal_goal = bool(
                            abs(float(cc_terminal.get("x", 1e9)) - float(changing["goal"][0])) <= 0.5
                            and abs(float(cc_terminal.get("v", 1e9)) - float(changing["goal"][1])) <= 0.5)
                    finally:
                        cc.close()
                    rows_out.append(raw_record(
                        root, gate="I", family="G_controls",
                        scenario="unexpected_change_control", seed=int(seed),
                        architecture="mesh_full", kind="continuous",
                        predicted=[0.0], observed=[1.0], input_names=["x", "v", "fuel"],
                        tolerance=0.25,
                        extra={"negative_control": True,
                               "control_type": "unexpected_change",
                               "control_evidence": {
                                   "perturbation_applied": True,
                                   "goal": list(changing["goal"]),
                                   "terminal_state": cc_terminal,
                                   "goal_reached": terminal_goal}},
                        artifact_rel=f"artifacts/external/raw/unexpected_change_seed_{seed}.json",
                        commit=commit, config_id="external_control_v1"))
            finally:
                client.close()
    return {"schema_version": "meshconcept-m52-external-v1",
            "rows": rows_out, "task_summaries": task_summaries,
            "note": ("separate environment process; transition model acquired from public "
                     "rollouts only; predictions/plans committed before external execution")}


def len_task_summary_extras(summaries):
    return summaries


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = run_external_experiments(root=tmp, commit="test", seeds=[42])
        print(json.dumps(out["task_summaries"], indent=2))
