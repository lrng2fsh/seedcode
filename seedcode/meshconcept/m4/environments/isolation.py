"""Agent-facing process-isolated environment client.

The parent process holds no hidden specification/equation state.  Every observation comes
from a child Python process over a whitelisted JSON-lines protocol.  Only public commands
(describe/reset/experiment) are ever sent by this client; ground-truth commands are
rejected locally and by the worker unless it was started by the separate evaluator.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m4.observation import EnvironmentDescription, Observation

REPO_ROOT = Path(__file__).resolve().parents[4]
PUBLIC_COMMANDS = frozenset({"init", "describe", "reset", "experiment", "close"})


class EnvironmentCommandError(RuntimeError):
    """Raised when the isolated worker returns a public protocol error."""


class ExperimentBudgetExceeded(RuntimeError):
    """Raised when an agent exceeds its configured experiment budget."""


class IsolatedEnvironmentClient:
    def __init__(self, *, environment: str, scenario_seed: int,
                 sampling_seed: int | None = None, max_experiments: int = 240,
                 timeout_seconds: float = 120.0,
                 python_executable: str | None = None):
        self.environment = str(environment)
        self.scenario_seed = int(scenario_seed)
        self.sampling_seed = int(sampling_seed if sampling_seed is not None
                                 else scenario_seed)
        self.max_experiments = int(max_experiments)
        if self.max_experiments < 1:
            raise ValueError("max_experiments must be positive")
        self.timeout_seconds = float(timeout_seconds)
        self._closed = False
        self.experiments_used = 0
        self.initial_observations_count = 0
        self._initial_observation_ids: list[str] = []
        self._description: EnvironmentDescription | None = None
        worker_script = Path(__file__).resolve().parent / "worker.py"
        self._worker = subprocess.Popen(
            [str(python_executable or sys.executable), "-u", str(worker_script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(REPO_ROOT),
        )
        response = self._request("init", {
            "environment": self.environment,
            "scenario_seed": self.scenario_seed,
            "sampling_seed": self.sampling_seed,
            "max_experiments": self.max_experiments,
        })
        if not response.get("initialized"):
            raise EnvironmentCommandError("worker failed to initialize")

    # ---- JSON-lines transport -----------------------------------------
    def _request(self, command: str, payload: Mapping[str, Any] | None = None
                 ) -> dict[str, Any]:
        if command not in PUBLIC_COMMANDS:
            raise EnvironmentCommandError("command not permitted for agent client")
        if self._closed:
            raise EnvironmentCommandError("client is closed")
        if self._worker.stdin is None or self._worker.stdout is None:
            raise EnvironmentCommandError("worker pipes unavailable")
        message = {"command": command, "payload": dict(payload or {})}
        try:
            self._worker.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            self._worker.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EnvironmentCommandError("worker process unavailable") from exc
        line = self._worker.stdout.readline()
        if not line:
            stderr = ""
            try:
                if self._worker.stderr is not None:
                    stderr = self._worker.stderr.read()
            except Exception:
                pass
            raise EnvironmentCommandError(f"worker process terminated: {stderr[:300]}")
        response = json.loads(line)
        if not bool(response.get("ok")):
            error = str(response.get("error", "environment_error"))
            if error == "budget_exhausted":
                raise ExperimentBudgetExceeded("experiment budget exhausted")
            raise EnvironmentCommandError(error)
        return dict(response.get("result") or {})

    # ---- public agent API ---------------------------------------------
    def describe(self) -> EnvironmentDescription:
        result = self._request("describe")
        self._description = EnvironmentDescription.from_dict(result)
        return self._description

    def reset(self) -> list[Observation]:
        result = self._request("reset")
        observations = [Observation.from_dict(item)
                        for item in result.get("observations", [])]
        for obs in observations:
            if obs.source != "external":
                raise EnvironmentCommandError("worker returned non-external observation")
        self.experiments_used = 0
        self.initial_observations_count = len(observations)
        self._initial_observation_ids = [o.observation_id for o in observations]
        return observations

    def experiment(self, intervention: Mapping[str, Any]) -> Observation:
        if self.experiments_used >= self.max_experiments:
            raise ExperimentBudgetExceeded(
                f"experiment budget {self.max_experiments} exhausted")
        result = self._request("experiment", {"intervention": dict(intervention)})
        observation = Observation.from_dict(result)
        if observation.source != "external":
            raise EnvironmentCommandError("worker returned non-external observation")
        self.experiments_used += 1
        return observation

    @property
    def description(self) -> EnvironmentDescription:
        if self._description is None:
            return self.describe()
        return self._description

    def remaining_experiments(self) -> int:
        return max(0, self.max_experiments - self.experiments_used)

    def public_state(self) -> dict[str, Any]:
        return {
            "environment": self.environment,
            "scenario_seed": self.scenario_seed,
            "sampling_seed": self.sampling_seed,
            "max_experiments": self.max_experiments,
            "experiments_used": self.experiments_used,
            "initial_observations_count": self.initial_observations_count,
            "worker_pid": int(self._worker.pid) if self._worker.pid else None,
            "closed": self._closed,
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._worker.poll() is None:
                try:
                    self._request_no_guard_close()
                except Exception:
                    pass
        finally:
            self._closed = True
            for stream in (self._worker.stdin, self._worker.stdout, self._worker.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
            try:
                self._worker.wait(timeout=3)
            except Exception:
                try:
                    self._worker.kill()
                except Exception:
                    pass

    def _request_no_guard_close(self) -> None:
        if self._worker.stdin is None or self._worker.stdout is None:
            return
        self._worker.stdin.write(json.dumps({"command": "close", "payload": {}}) + "\n")
        self._worker.stdin.flush()
        self._worker.stdout.readline()

    def __enter__(self) -> "IsolatedEnvironmentClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class VariableRelabelingClient:
    """Public generic client wrapper that relabels variable identifiers.

    Used to test permutation/substitution invariance without exposing hidden state.  It
    forwards only whitelisted public calls to the wrapped client and renames variables in
    descriptions, interventions and observations.
    """

    def __init__(self, inner: IsolatedEnvironmentClient, mapping: Mapping[str, str]):
        self.inner = inner
        self.mapping = {str(k): str(v) for k, v in mapping.items()}
        self.inverse = {v: k for k, v in self.mapping.items()}
        if len(self.inverse) != len(self.mapping):
            raise ValueError("variable mapping must be a bijection")
        self.max_experiments = inner.max_experiments
        self.experiments_used = 0
        self._description: EnvironmentDescription | None = None

    def describe(self) -> EnvironmentDescription:
        raw = self.inner.describe().to_dict()
        raw["variables"] = [
            {**v, "name": self.mapping.get(str(v["name"]), str(v["name"]))}
            for v in raw["variables"]
        ]
        raw["inputs"] = [self.mapping.get(v, v) for v in raw["inputs"]]
        raw["outputs"] = [self.mapping.get(v, v) for v in raw["outputs"]]
        raw["manipulable"] = [self.mapping.get(v, v) for v in raw["manipulable"]]
        self._description = EnvironmentDescription.from_dict(raw)
        return self._description

    def reset(self) -> list[Observation]:
        observations = self.inner.reset()
        self.experiments_used = 0
        return [self._rename_observation(o) for o in observations]

    def experiment(self, intervention: Mapping[str, Any]) -> Observation:
        mapped = {self.inverse.get(str(k), str(k)): v for k, v in intervention.items()}
        before = self.inner.experiments_used
        obs = self.inner.experiment(mapped)
        self.experiments_used = self.inner.experiments_used
        if self.inner.experiments_used == before:
            self.experiments_used = before
        return self._rename_observation(obs)

    def _rename_observation(self, obs: Observation) -> Observation:
        return Observation(
            observation_id=obs.observation_id,
            variables={self.mapping.get(k, k): v for k, v in obs.variables.items()},
            intervention={self.mapping.get(k, k): v for k, v in obs.intervention.items()},
            source=obs.source, step=obs.step, metadata=dict(obs.metadata),
        )

    def remaining_experiments(self) -> int:
        return self.inner.remaining_experiments()

    def public_state(self) -> dict[str, Any]:
        state = self.inner.public_state()
        state.update({"relabeled": True, "variable_mapping": dict(self.mapping)})
        return state

    def close(self) -> None:
        self.inner.close()

    def __enter__(self) -> "VariableRelabelingClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
