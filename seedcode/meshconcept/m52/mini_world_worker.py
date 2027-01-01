"""Process-isolated MiniWorld environment service for M5.2 external verification.

The learning system never imports this module; it speaks the restricted JSON-line
observation/action protocol through a client and receives only legal actions and
observations.  Dynamics, friction, collisions and perturbations live here.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Mapping

from seedcode.meshconcept.m52.benchmark_families import MiniWorld


def _write(payload: Mapping[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    params: dict[str, Any] = {}
    world: MiniWorld | None = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            cmd = str(request.get("command", ""))
            payload = request.get("payload") or {}
            if cmd == "init":
                params = dict(payload)
                world = MiniWorld(
                    start=tuple(params.get("start", (0, 0))),
                    goal=tuple(params.get("goal", (4, 0))),
                    obstacle=params.get("obstacle"),
                    fuel=int(params.get("fuel", 12)),
                    friction=float(params.get("friction", 0.2)),
                    friction_change_at=params.get("friction_change_at"),
                    friction_after=params.get("friction_after"),
                    perturbation_at=params.get("perturbation_at"))
                _write({"ok": True, "result": {
                    "legal_actions": world.allowed_actions(),
                    "goal": list(world.goal), "obstacle": world.obstacle,
                    "fuel": world.fuel}})
            elif world is None:
                _write({"ok": False, "error": "not_initialized"})
            elif cmd == "reset":
                world = MiniWorld(
                    start=tuple(params.get("start", (0, 0))),
                    goal=tuple(params.get("goal", (4, 0))),
                    obstacle=params.get("obstacle"),
                    fuel=int(params.get("fuel", 12)),
                    friction=float(params.get("friction", 0.2)),
                    friction_change_at=params.get("friction_change_at"),
                    friction_after=params.get("friction_after"),
                    perturbation_at=params.get("perturbation_at"))
                _write({"ok": True, "result": {"observation": world.observe(),
                                               "legal_actions": world.allowed_actions()}})
            elif cmd == "step":
                obs = world.step(str(payload.get("action")))
                _write({"ok": True, "result": {"observation": obs,
                                               "goal_reached": world.goal_reached()}})
            elif cmd == "observe":
                _write({"ok": True, "result": {"observation": world.observe(),
                                               "goal_reached": world.goal_reached()}})
            elif cmd == "describe":
                _write({"ok": True, "result": {"legal_actions": world.allowed_actions(),
                                               "goal": list(world.goal),
                                               "obstacle": world.obstacle}})
            elif cmd == "close":
                _write({"ok": True, "result": {"closed": True}}); return 0
            else:
                _write({"ok": False, "error": "unknown_command"})
        except ValueError:
            _write({"ok": False, "error": "invalid_request"})
        except RuntimeError:
            _write({"ok": False, "error": "environment_constraint"})
        except Exception:
            _write({"ok": False, "error": "environment_error"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
