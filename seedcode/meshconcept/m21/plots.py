"""Minimal dependency-free SVG plotting helpers for M2.1 diagnostic artifacts."""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Sequence

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def _nice_range(values: Sequence[float], *, include_zero: bool = False) -> tuple[float, float]:
    clean = [float(v) for v in values if _finite(v)]
    if include_zero:
        clean.append(0.0)
    if not clean:
        return 0.0, 1.0
    low, high = min(clean), max(clean)
    if high == low:
        return (low - 1.0, high + 1.0) if low == 0 else (min(0.0, low * 0.9), max(1.0, high * 1.1))
    margin = (high - low) * 0.08
    return low - margin, high + margin


def _svg_path(path: str | Path, width: int, height: int, body: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        *body,
        "</svg>",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


def _axes(width: int, height: int, margin: tuple[int, int, int, int] = (60, 20, 20, 50)):
    left, top, right, bottom = margin
    return left, top, width - left - right, height - top - bottom


def line_chart(path: str | Path, title: str, x_label: str, y_label: str,
               series: Sequence[tuple[str, Sequence[float], Sequence[float]]],
               *, width: int = 720, height: int = 420, log_y: bool = False) -> None:
    left, top, plot_w, plot_h = _axes(width, height)
    all_x = [x for _, xs, _ in series for x in xs if _finite(x)]
    all_y = [y for _, _, ys in series for y in ys if _finite(y)]
    x0, x1 = _nice_range(all_x, include_zero=True)
    if log_y:
        all_y = [math.log10(max(float(y), 1e-12)) for y in all_y]
    y0, y1 = _nice_range(all_y, include_zero=not log_y)

    def sx(value: float) -> float:
        return left + (float(value) - x0) / max(x1 - x0, 1e-12) * plot_w

    def sy(value: float) -> float:
        if log_y:
            value = math.log10(max(float(value), 1e-12))
        return top + plot_h - (float(value) - y0) / max(y1 - y0, 1e-12) * plot_h

    body: list[str] = []
    body.append(f'<text x="{width/2}" y="22" text-anchor="middle" font-family="sans-serif" '
                f'font-size="16">{html.escape(title)}</text>')
    for tick in range(5):
        frac = tick / 4.0
        y = top + plot_h * frac
        value = y1 - (y1 - y0) * frac
        label_value = 10 ** value if log_y else value
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" '
                    f'stroke="#dddddd" stroke-width="1"/>')
        body.append(f'<text x="{left-6}" y="{y+4:.1f}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="11">{label_value:.3g}</text>')
    for tick in range(5):
        frac = tick / 4.0
        x = left + plot_w * frac
        value = x0 + (x1 - x0) * frac
        body.append(f'<text x="{x:.1f}" y="{top+plot_h+18}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="11">{value:.3g}</text>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" '
                f'stroke="#333333"/>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333333"/>')
    body.append(f'<text x="{left+plot_w/2}" y="{height-10}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{html.escape(x_label)}</text>')
    body.append(f'<text x="16" y="{top+plot_h/2}" text-anchor="middle" '
                f'transform="rotate(-90 16 {top+plot_h/2})" font-family="sans-serif" '
                f'font-size="12">{html.escape(y_label)}</text>')
    for index, (name, xs, ys) in enumerate(series):
        color = PALETTE[index % len(PALETTE)]
        points = [(sx(x), sy(y)) for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
        if len(points) >= 2:
            path_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in points)
            body.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in points:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{color}"/>')
        legend_y = top + 14 + index * 16
        body.append(f'<line x1="{left+plot_w-130}" y1="{legend_y}" x2="{left+plot_w-110}" '
                    f'y2="{legend_y}" stroke="{color}" stroke-width="2"/>')
        body.append(f'<text x="{left+plot_w-104}" y="{legend_y+4}" font-family="sans-serif" '
                    f'font-size="11">{html.escape(name)}</text>')
    _svg_path(path, width, height, body)


def bar_chart(path: str | Path, title: str, y_label: str,
              categories: Sequence[str],
              series: Sequence[tuple[str, Sequence[float]]],
              *, width: int = 760, height: int = 430) -> None:
    left, top, plot_w, plot_h = _axes(width, height, (60, 30, 20, 80))
    all_values = [float(v) for _, values in series for v in values if _finite(v)]
    y0, y1 = _nice_range(all_values, include_zero=True)
    if y0 > 0:
        y0 = 0.0
    body: list[str] = []
    body.append(f'<text x="{width/2}" y="22" text-anchor="middle" font-family="sans-serif" '
                f'font-size="16">{html.escape(title)}</text>')
    for tick in range(5):
        frac = tick / 4.0
        y = top + plot_h - plot_h * frac
        value = y0 + (y1 - y0) * frac
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" '
                    f'stroke="#dddddd"/>')
        body.append(f'<text x="{left-6}" y="{y+4:.1f}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="11">{value:.3g}</text>')
    n_categories = max(len(categories), 1)
    group_width = plot_w / n_categories
    n_series = max(len(series), 1)
    bar_width = max(group_width * 0.8 / n_series, 1.0)
    for cat_index, category in enumerate(categories):
        group_left = left + cat_index * group_width + group_width * 0.1
        for series_index, (name, values) in enumerate(series):
            value = float(values[cat_index]) if cat_index < len(values) and _finite(values[cat_index]) else 0.0
            x = group_left + series_index * bar_width
            if value >= 0:
                y = top + plot_h - (value - y0) / max(y1 - y0, 1e-12) * plot_h
                bar_top, bar_height = y, top + plot_h - y
            else:
                y = top + plot_h - (0.0 - y0) / max(y1 - y0, 1e-12) * plot_h
                bar_top, bar_height = y, (value - 0.0) / max(y1 - y0, 1e-12) * plot_h
            body.append(f'<rect x="{x:.1f}" y="{bar_top:.1f}" width="{max(bar_width-1,1):.1f}" '
                        f'height="{max(abs(bar_height),0):.1f}" fill="{PALETTE[series_index % len(PALETTE)]}"/>')
        body.append(f'<text x="{left + cat_index * group_width + group_width/2:.1f}" '
                    f'y="{top+plot_h+18}" text-anchor="end" transform="rotate(-30 '
                    f'{left + cat_index * group_width + group_width/2:.1f} {top+plot_h+18})" '
                    f'font-family="sans-serif" font-size="11">{html.escape(str(category))}</text>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" '
                f'stroke="#333333"/>')
    body.append(f'<text x="16" y="{top+plot_h/2}" text-anchor="middle" transform="rotate(-90 16 '
                f'{top+plot_h/2})" font-family="sans-serif" font-size="12">{html.escape(y_label)}</text>')
    for index, (name, _) in enumerate(series):
        legend_y = top + 12 + index * 16
        body.append(f'<rect x="{left+plot_w-150}" y="{legend_y-8}" width="10" height="10" '
                    f'fill="{PALETTE[index % len(PALETTE)]}"/>')
        body.append(f'<text x="{left+plot_w-134}" y="{legend_y+1}" font-family="sans-serif" '
                    f'font-size="11">{html.escape(name)}</text>')
    _svg_path(path, width, height, body)


def scatter_chart(path: str | Path, title: str, x_label: str, y_label: str,
                  xs: Sequence[float], ys: Sequence[float], *,
                  width: int = 480, height: int = 440) -> None:
    left, top, plot_w, plot_h = _axes(width, height, (60, 30, 20, 50))
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
    if not pairs:
        pairs = [(0.0, 0.0)]
    all_values = [v for pair in pairs for v in pair]
    low, high = _nice_range(all_values, include_zero=False)

    def sx(value: float) -> float:
        return left + (value - low) / max(high - low, 1e-12) * plot_w

    def sy(value: float) -> float:
        return top + plot_h - (value - low) / max(high - low, 1e-12) * plot_h

    body: list[str] = []
    body.append(f'<text x="{width/2}" y="22" text-anchor="middle" font-family="sans-serif" '
                f'font-size="16">{html.escape(title)}</text>')
    for tick in range(5):
        frac = tick / 4.0
        x = left + plot_w * frac
        y = top + plot_h * frac
        xv = low + (high - low) * frac
        yv = high - (high - low) * frac
        body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#eeeeee"/>')
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#eeeeee"/>')
        body.append(f'<text x="{x:.1f}" y="{top+plot_h+18}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="11">{xv:.3g}</text>')
        body.append(f'<text x="{left-6}" y="{y+4:.1f}" text-anchor="end" '
                    f'font-family="sans-serif" font-size="11">{yv:.3g}</text>')
    body.append(f'<line x1="{sx(low):.1f}" y1="{sy(low):.1f}" x2="{sx(high):.1f}" '
                f'y2="{sy(high):.1f}" stroke="#999999" stroke-dasharray="4 4"/>')
    for x, y in pairs:
        body.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.8" fill="#1f77b4" '
                    f'fill-opacity="0.65"/>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" '
                f'stroke="#333333"/>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333333"/>')
    body.append(f'<text x="{left+plot_w/2}" y="{height-10}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12">{html.escape(x_label)}</text>')
    body.append(f'<text x="16" y="{top+plot_h/2}" text-anchor="middle" transform="rotate(-90 16 '
                f'{top+plot_h/2})" font-family="sans-serif" font-size="12">{html.escape(y_label)}</text>')
    _svg_path(path, width, height, body)
