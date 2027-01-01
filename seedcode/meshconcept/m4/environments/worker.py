"""Process-isolated environment worker (JSON-lines over stdin/stdout).

Normal mode exposes exactly: init, describe, reset, experiment, close.  Hidden specs,
RNG state and evaluator-only ground-truth commands exist only in this subprocess.  The
``--evaluator`` flag is used by a separate evaluator/benchmark harness, never by the
agent-facing client.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:  # package import (e.g. unit tests importing this module directly)
    from .categorical import CategoricalWorld
    from .hidden_specs import make_hidden_spec
    from .numerical import NumericalWorld
    from .physics import PhysicsWorld
except ImportError:  # standalone subprocess: avoid importing heavy parent packages
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from categorical import CategoricalWorld  # type: ignore
    from hidden_specs import make_hidden_spec  # type: ignore
    from numerical import NumericalWorld  # type: ignore
    from physics import PhysicsWorld  # type: ignore


def _build_world(environment: str, scenario_seed: int, sampling_seed: int,
                 max_experiments: int):
    spec = make_hidden_spec(environment, int(scenario_seed))
    if environment == "categorical":
        return CategoricalWorld(spec, sampling_seed=sampling_seed,
                                max_experiments=max_experiments)
    if environment == "numerical":
        return NumericalWorld(spec, sampling_seed=sampling_seed,
                              max_experiments=max_experiments)
    if environment == "physics":
        return PhysicsWorld(spec, sampling_seed=sampling_seed,
                            max_experiments=max_experiments)
    raise ValueError("unknown environment")


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--evaluator", action="store_true")
    args, _ = parser.parse_known_args(argv)
    evaluator = bool(args.evaluator)
    world = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            command = str(request.get("command", ""))
            payload = request.get("payload") or {}
            if command == "init":
                if world is not None:
                    raise ValueError("already_initialized")
                environment = str(payload["environment"])
                scenario_seed = int(payload["scenario_seed"])
                sampling_seed = int(payload.get("sampling_seed", scenario_seed))
                max_experiments = int(payload["max_experiments"])
                world = _build_world(environment, scenario_seed, sampling_seed,
                                     max_experiments)
                _write({"ok": True, "result": {"initialized": True}})
            elif command == "close":
                _write({"ok": True, "result": {"closed": True}})
                return 0
            elif world is None:
                _write({"ok": False, "error": "not_initialized"})
            elif command == "describe":
                _write({"ok": True, "result": world.describe()})
            elif command == "reset":
                _write({"ok": True, "result": {"observations": world.reset()}})
            elif command == "experiment":
                observation = world.experiment(payload.get("intervention") or {})
                _write({"ok": True, "result": observation})
            elif evaluator and command == "ground_truth":
                _write({"ok": True, "result": world.ground_truth()})
            elif evaluator and command == "true_values":
                target = str(payload["target"])
                rows = list(payload.get("rows", []))
                _write({"ok": True, "result": world.true_values(target, rows)})
            else:
                # Deliberately generic: never reveal hidden fields or tracebacks.
                _write({"ok": False, "error": "unknown_command"})
        except RuntimeError as exc:
            message = str(exc)
            if message == "budget_exhausted":
                _write({"ok": False, "error": "budget_exhausted"})
            else:
                _write({"ok": False, "error": "environment_error"})
        except (ValueError, KeyError):
            _write({"ok": False, "error": "invalid_request"})
        except Exception:
            _write({"ok": False, "error": "environment_error"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
