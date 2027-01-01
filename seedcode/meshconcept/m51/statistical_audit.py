"""Recompute historical M5 binary success intervals with corrected methods."""
from __future__ import annotations

import json
from pathlib import Path

from .statistical_analysis import summarize_binary, wilson_interval


def audit(root: str | Path) -> dict:
    root = Path(root)
    source = root / "docs/evidence/meshconcept-m5/statistical_analysis.json"
    historical = json.loads(source.read_text(encoding="utf-8-sig"))
    metrics = {}
    for name, block in historical.items():
        if not isinstance(block, dict) or "values" not in block:
            continue
        values = block["values"]
        if not values:
            continue
        if all(isinstance(v, bool) or v in (0, 1, 0.0, 1.0) for v in values):
            corrected = summarize_binary([bool(v) for v in values])
            metrics[name] = {
                "n": corrected["n"],
                "successes": corrected["successes"],
                "rate": corrected["rate"],
                "historical_ci95": block.get("ci95"),
                "corrected_wilson_95": corrected["wilson_95"],
                "corrected_exact_binomial_95": corrected["exact_binomial_95"],
                "historical_collapsed_to_100_percent": (
                    block.get("ci95") == [1.0, 1.0]),
            }
    return {
        "source": str(source.relative_to(root)).replace("\\", "/"),
        "note": ("historical intervals used a normal approximation that collapsed to "
                 "100%-100% for all-success binary samples; corrected Wilson and exact "
                 "Clopper-Pearson intervals are finite-sample bounded below 100%"),
        "metrics": metrics,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    print(json.dumps(audit(root), indent=2))
