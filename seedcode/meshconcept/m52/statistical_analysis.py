"""Statistical methods for M5.2: intervals, paired effects, aggregation."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from seedcode.meshconcept.m51.statistical_analysis import (
    cluster_bootstrap_interval, exact_binomial_interval, paired_bootstrap_interval,
    summarize_binary, wilson_interval,
)


def describe_numeric(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "std": None,
                "p10": None, "p25": None, "p75": None, "p90": None, "min": None,
                "max": None}
    ordered = sorted(clean)
    def percentile(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = p * (len(ordered) - 1)
        lo = int(math.floor(pos)); hi = int(math.ceil(pos))
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
    mean = sum(clean) / len(clean)
    std = math.sqrt(sum((v - mean) ** 2 for v in clean) / (len(clean) - 1)) \
        if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean, "median": percentile(0.5),
            "std": std, "p10": percentile(0.10), "p25": percentile(0.25),
            "p75": percentile(0.75), "p90": percentile(0.90),
            "min": ordered[0], "max": ordered[-1]}


def aggregate_paired(rows: Sequence[Mapping[str, Any]], *, architecture_key: str = "architecture",
                     scenario_key: str = "scenario", seed_key: str = "seed",
                     metric_key: str = "accuracy") -> dict[str, Any]:
    """Aggregate repeated measurements across paired scenarios/seeds.

    Per architecture/family produces descriptive stats and paired differences
    against ``mesh_full`` on shared (scenario, seed) pairs.
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row.get("benchmark_family")), str(row.get(architecture_key))), []).append(row)
    out: dict[str, Any] = {"by_family_architecture": {}}
    families = sorted({str(r.get("benchmark_family")) for r in rows})
    for family in families:
        fam_out: dict[str, Any] = {}
        mesh_rows = { (r.get(scenario_key), r.get(seed_key)): r for r in
                      groups.get((family, "mesh_full"), []) }
        for (fam, arch), items in sorted(groups.items()):
            if fam != family:
                continue
            values = [float(r[metric_key]) for r in items if r.get(metric_key) is not None]
            stats = describe_numeric(values)
            paired = []
            for row in items:
                key = (row.get(scenario_key), row.get(seed_key))
                if arch != "mesh_full" and key in mesh_rows:
                    other = mesh_rows[key].get(metric_key)
                    if other is not None and row.get(metric_key) is not None:
                        paired.append({"scenario": key[0], "seed": key[1],
                                       "mesh_minus_alt": float(other) - float(row[metric_key]),
                                       "alt": float(row[metric_key]), "mesh": float(other)})
            stats["paired_vs_mesh_full"] = (
                paired_bootstrap_interval([p["mesh_minus_alt"] for p in paired])
                if paired else None)
            stats["paired_rows"] = paired
            fam_out[arch] = stats
        out["by_family_architecture"][family] = fam_out
    return out
