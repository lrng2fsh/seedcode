"""Fitness landscape mapping and visualization.

Generates a 2D projection of the search space showing where
high-fitness regions are, helping understand the problem structure.
"""
from __future__ import annotations

import math
import logging
from typing import Any

from seedcode.evolution.individual import Individual

logger = logging.getLogger(__name__)


def extract_features(ind: Individual) -> list[float]:
    """Extract a feature vector from an individual's config for landscape mapping."""
    if ind.config is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    cfg = ind.config
    return [
        cfg.model.hidden_size / 256.0,
        cfg.model.num_layers / 6.0,
        cfg.model.num_heads / 4.0,
        math.log10(max(cfg.training.learning_rate, 1e-8)) / -2.0,
        cfg.model.dropout,
    ]


def pca_2d(features: list[list[float]]) -> list[tuple[float, float]]:
    """Simple 2-component PCA projection (no numpy dependency for portability).

    Uses power iteration to find the top 2 principal components.
    """
    n = len(features)
    if n == 0:
        return []
    d = len(features[0])

    # Center the data
    means = [sum(f[j] for f in features) / n for j in range(d)]
    centered = [[f[j] - means[j] for j in range(d)] for f in features]

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
        return [dot(row, vec) for row in mat]

    def normalize(v: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in v))
        return [x / max(norm, 1e-10) for x in v]

    # Covariance matrix (d x d)
    cov = [[0.0] * d for _ in range(d)]
    for row in centered:
        for i in range(d):
            for j in range(d):
                cov[i][j] += row[i] * row[j] / max(n - 1, 1)

    # Power iteration for first principal component
    pc1 = normalize([1.0] * d)
    for _ in range(50):
        pc1 = normalize(mat_vec(cov, pc1))

    # Deflate and find second component
    for i in range(d):
        for j in range(d):
            cov[i][j] -= dot(pc1, [cov[i][k] for k in range(d)]) * pc1[j]

    pc2 = normalize([float(i) for i in range(d)])
    for _ in range(50):
        pc2 = normalize(mat_vec(cov, pc2))

    # Project
    projected = [(dot(row, pc1), dot(row, pc2)) for row in centered]
    return projected


def map_landscape(individuals: list[Individual]) -> dict[str, Any]:
    """Build a fitness landscape map from a population.

    Returns projected coordinates and fitness values for visualization.
    """
    if not individuals:
        return {"points": [], "stats": {}}

    features = [extract_features(ind) for ind in individuals]
    coords = pca_2d(features)

    points = []
    for ind, (x, y) in zip(individuals, coords):
        points.append({
            "id": ind.id,
            "x": x,
            "y": y,
            "fitness": ind.fitness_score,
            "generation": ind.generation,
        })

    fitnesses = [ind.fitness_score for ind in individuals]
    stats = {
        "num_points": len(points),
        "fitness_range": (min(fitnesses), max(fitnesses)),
        "num_peaks": _count_peaks(points),
    }

    logger.info(f"Landscape: {len(points)} points, {stats['num_peaks']} peaks detected")
    return {"points": points, "stats": stats}


def _count_peaks(points: list[dict], radius: float = 0.15) -> int:
    """Estimate number of fitness peaks via simple clustering."""
    if not points:
        return 0
    sorted_pts = sorted(points, key=lambda p: p["fitness"], reverse=True)
    peaks: list[dict] = []
    for pt in sorted_pts:
        is_near_peak = False
        for peak in peaks:
            dist = math.sqrt((pt["x"] - peak["x"])**2 + (pt["y"] - peak["y"])**2)
            if dist < radius:
                is_near_peak = True
                break
        if not is_near_peak:
            peaks.append(pt)
    return len(peaks)


def render_landscape_ascii(
    landscape: dict[str, Any],
    width: int = 60,
    height: int = 25,
) -> str:
    """Render fitness landscape as ASCII heatmap."""
    points = landscape.get("points", [])
    if not points:
        return "No landscape data"

    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_range = max(x_max - x_min, 1e-6)
    y_range = max(y_max - y_min, 1e-6)

    max_fit = max(p["fitness"] for p in points)
    min_fit = min(p["fitness"] for p in points)
    fit_range = max(max_fit - min_fit, 1e-6)

    # Intensity characters
    chars = " ░▒▓█"

    grid = [[" " for _ in range(width)] for _ in range(height)]
    for p in points:
        col = int((p["x"] - x_min) / x_range * (width - 1))
        row = height - 1 - int((p["y"] - y_min) / y_range * (height - 1))
        col = max(0, min(width - 1, col))
        row = max(0, min(height - 1, row))
        intensity = int((p["fitness"] - min_fit) / fit_range * (len(chars) - 1))
        intensity = max(0, min(len(chars) - 1, intensity))
        grid[row][col] = chars[intensity]

    lines = ["  Fitness Landscape (PCA projection)"]
    lines.append(f"  PC2 ▲")
    for row in grid:
        lines.append(f"  │{''.join(row)}│")
    lines.append(f"  └{'─' * width}→ PC1")

    stats = landscape.get("stats", {})
    lines.append(f"  Points: {stats.get('num_points', 0)}  "
                 f"Peaks: {stats.get('num_peaks', '?')}  "
                 f"Fitness: [{min_fit:.3f}, {max_fit:.3f}]")
    lines.append(f"  Legend: ░=low ▒=mid ▓=high █=best")
    return "\n".join(lines)
