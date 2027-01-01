"""Read-only check of current discovery/evaluator information boundaries."""
from __future__ import annotations

import json
from pathlib import Path


def audit(root: str | Path) -> dict:
    root = Path(root).resolve()
    hidden = [root / "seedcode/meshconcept/m5/environment_worker.py",
              root / "seedcode/meshconcept/m4/environments/hidden_specs.py",
              root / "seedcode/meshconcept/m4/environments/oracle.py"]
    readable = []
    for path in hidden:
        try:
            path.open("rb").read(1)
            can_read = True
        except OSError:
            can_read = False
        readable.append({"path": str(path.relative_to(root)),
                         "same_identity_can_read": can_read})
    return {"scope": "current process identity; no separate discovery account",
            "hidden_sources": readable,
            "permission_isolation_proven": not any(r["same_identity_can_read"]
                                                for r in readable),
            "process_separation_sufficient": False,
            "note": "A public-command whitelist does not deny filesystem reads of hidden source."}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[3]), indent=2))
