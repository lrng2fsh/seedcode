"""Public process-isolated client for M5 compositional environments."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from seedcode.meshconcept.m4.observation import EnvironmentDescription, Observation

REPO_ROOT = Path(__file__).resolve().parents[3]
PUBLIC_COMMANDS = frozenset({"init", "describe", "reset", "experiment", "close"})


class M5EnvironmentError(RuntimeError):
    pass


class M5BudgetExceeded(RuntimeError):
    pass


class IsolatedM5Client:
    def __init__(self, *, environment: str = "m5_compositional", scenario_seed: int,
                 sampling_seed: int | None = None, max_experiments: int = 240):
        self.environment = str(environment)
        self.scenario_seed = int(scenario_seed)
        self.sampling_seed = int(sampling_seed if sampling_seed is not None
                                 else scenario_seed)
        self.max_experiments = int(max_experiments)
        self.experiments_used = 0
        self._closed = False
        self._description = None
        worker = Path(__file__).resolve().parent / "environment_worker.py"
        self._worker = subprocess.Popen(
            [sys.executable, "-u", str(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(REPO_ROOT))
        self._request("init", {"environment": self.environment,
                               "scenario_seed": self.scenario_seed,
                               "sampling_seed": self.sampling_seed,
                               "max_experiments": self.max_experiments})

    def _request(self, command: str, payload: Mapping[str, Any] | None = None) -> dict:
        if command not in PUBLIC_COMMANDS:
            raise M5EnvironmentError("command not permitted for agent client")
        if self._closed or self._worker.stdin is None or self._worker.stdout is None:
            raise M5EnvironmentError("client is closed")
        self._worker.stdin.write(json.dumps({"command": command,
                                             "payload": dict(payload or {})}) + "\n")
        self._worker.stdin.flush()
        line = self._worker.stdout.readline()
        if not line:
            raise M5EnvironmentError("worker terminated")
        response = json.loads(line)
        if not response.get("ok"):
            err = str(response.get("error", "environment_error"))
            if err == "budget_exhausted":
                raise M5BudgetExceeded("experiment budget exhausted")
            raise M5EnvironmentError(err)
        return dict(response.get("result") or {})

    def describe(self) -> EnvironmentDescription:
        self._description = EnvironmentDescription.from_dict(self._request("describe"))
        return self._description

    def reset(self) -> list[Observation]:
        result = self._request("reset")
        observations = [Observation.from_dict(o) for o in result.get("observations", [])]
        self.experiments_used = 0
        return observations

    def experiment(self, intervention: Mapping[str, Any]) -> Observation:
        if self.experiments_used >= self.max_experiments:
            raise M5BudgetExceeded("experiment budget exhausted")
        obs = Observation.from_dict(self._request("experiment", {
            "intervention": dict(intervention)}))
        if obs.source != "external":
            raise M5EnvironmentError("non-external observation")
        self.experiments_used += 1
        return obs

    def public_state(self) -> dict[str, Any]:
        return {"environment": self.environment, "scenario_seed": self.scenario_seed,
                "sampling_seed": self.sampling_seed,
                "max_experiments": self.max_experiments,
                "experiments_used": self.experiments_used,
                "worker_pid": int(self._worker.pid) if self._worker.pid else None,
                "closed": self._closed}

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self._worker.poll() is None and self._worker.stdin is not None and \
                    self._worker.stdout is not None:
                self._worker.stdin.write(json.dumps({"command": "close",
                                                     "payload": {}}) + "\n")
                self._worker.stdin.flush()
                self._worker.stdout.readline()
        except Exception:
            pass
        self._closed = True
        for stream in (self._worker.stdin, self._worker.stdout, self._worker.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        try:
            self._worker.wait(timeout=2)
        except Exception:
            try:
                self._worker.kill()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
