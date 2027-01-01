"""Statistical inference for M5.1 audit evidence.

Implements Wilson score intervals, exact Clopper-Pearson binomial intervals,
paired bootstrap intervals and cluster-aware bootstrap intervals.  No
normal-approximation interval is used for a binary success rate.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Mapping, Sequence


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054
                    ) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    if not 0 <= successes <= n:
        raise ValueError("successes must lie in [0, n]")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    log_p = math.log(p); log_q = math.log1p(-p)
    # Sum whichever tail is shorter for numerical stability.
    if k < n - k:
        terms = [math.exp(_log_comb(n, i) + i * log_p + (n - i) * log_q)
                 for i in range(k + 1)]
        return min(1.0, sum(terms))
    terms = [math.exp(_log_comb(n, i) + i * log_p + (n - i) * log_q)
             for i in range(k + 1, n + 1)]
    return max(0.0, 1.0 - sum(terms))


def _solve_lower(alpha: float, k: int, n: int) -> float:
    """p such that P(X >= k | p) = alpha / 2 (i.e. 1 - CDF(k-1) = alpha/2)."""
    if k == 0:
        return 0.0
    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        # P(X >= k) = 1 - P(X <= k-1)
        tail = 1.0 - _binomial_cdf(k - 1, n, mid)
        if tail < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _solve_upper(alpha: float, k: int, n: int) -> float:
    """p such that P(X <= k | p) = alpha / 2."""
    if k == n:
        return 1.0
    target = alpha / 2.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        cdf = _binomial_cdf(k, n, mid)
        # CDF is decreasing in p; seek p where CDF equals target.
        if cdf > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def exact_binomial_interval(successes: int, n: int, alpha: float = 0.05
                            ) -> list[float]:
    """Clopper-Pearson exact interval."""
    if n <= 0:
        return [0.0, 1.0]
    if not 0 <= successes <= n:
        raise ValueError("successes must lie in [0, n]")
    return [_solve_lower(alpha, successes, n), _solve_upper(alpha, successes, n)]


def paired_bootstrap_interval(differences: Sequence[float], *,
                              n_boot: int = 2000, seed: int = 5100,
                              alpha: float = 0.05) -> dict[str, Any]:
    values = [float(v) for v in differences if v is not None and math.isfinite(float(v))]
    if not values:
        return {"n": 0, "mean": None, "ci95": [None, None], "n_boot": n_boot}
    rng = random.Random(int(seed))
    means = []
    for _ in range(int(n_boot)):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo_index = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_index = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {"n": len(values), "mean": sum(values) / len(values),
            "ci95": [means[lo_index], means[hi_index]], "n_boot": int(n_boot),
            "method": "paired percentile bootstrap"}


def cluster_bootstrap_interval(rows: Sequence[Mapping[str, Any]], *,
                               cluster_key: str = "family",
                               value_key: str = "success",
                               n_boot: int = 2000, seed: int = 5101,
                               alpha: float = 0.05) -> dict[str, Any]:
    """Resample whole clusters (scenario families), never individual rows."""
    clusters: dict[str, list[float]] = {}
    for row in rows:
        value = row.get(value_key)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        clusters.setdefault(str(row.get(cluster_key)), []).append(numeric)
    if not clusters:
        return {"n_clusters": 0, "n": 0, "mean": None, "ci95": [None, None],
                "per_cluster": {}, "n_boot": n_boot}
    per_cluster = {key: {"n": len(vals), "mean": sum(vals) / len(vals)}
                   for key, vals in sorted(clusters.items())}
    names = sorted(clusters)
    rng = random.Random(int(seed))
    means = []
    for _ in range(int(n_boot)):
        chosen = [names[rng.randrange(len(names))] for _ in names]
        pooled = [v for name in chosen for v in clusters[name]]
        means.append(sum(pooled) / len(pooled))
    means.sort()
    lo_index = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_index = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    all_values = [v for vals in clusters.values() for v in vals]
    return {"n_clusters": len(names), "n": len(all_values),
            "mean": sum(all_values) / len(all_values),
            "ci95": [means[lo_index], means[hi_index]], "n_boot": int(n_boot),
            "per_cluster": per_cluster,
            "method": "cluster-aware percentile bootstrap"}


def summarize_binary(values: Sequence[Any], *, families: Sequence[str] | None = None,
                     failed: int = 0, missing: int = 0, censored: int = 0,
                     n_boot: int = 2000, seed: int = 5102) -> dict[str, Any]:
    clean = [1 if bool(v) else 0 for v in values]
    n = len(clean)
    successes = sum(clean)
    rows = []
    if families is not None:
        if len(families) != n:
            raise ValueError("families length must match values")
        rows = [{"family": str(fam), "success": bool(val)}
                for fam, val in zip(families, clean)]
    return {
        "n": n, "successes": successes,
        "rate": (successes / n) if n else None,
        "wilson_95": wilson_interval(successes, n),
        "exact_binomial_95": exact_binomial_interval(successes, n),
        "failed_runs": int(failed), "missing_observations": int(missing),
        "censored_experiments": int(censored),
        "cluster_bootstrap": (cluster_bootstrap_interval(rows, n_boot=n_boot,
                                                         seed=seed)
                              if rows else None),
        "threshold_sensitivity": {
            "all_success": bool(n > 0 and successes == n),
            "wilson_lower_bound": wilson_interval(successes, n)[0],
        },
    }


if __name__ == "__main__":
    import json
    demo = {
        "four_of_four": summarize_binary([True] * 4),
        "ten_of_ten": summarize_binary([True] * 10),
        "clustered_example": summarize_binary(
            [True, False, True, True, True, True],
            families=["a", "a", "b", "b", "c", "c"]),
    }
    print(json.dumps(demo, indent=2))
