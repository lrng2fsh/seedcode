"""Lineage DAG viewer — ASCII terminal and HTML export."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from seedcode.lineage.tracker import LineageTracker

logger = logging.getLogger(__name__)


def render_ascii_dag(tracker: LineageTracker) -> str:
    """Render lineage as ASCII tree in terminal."""
    lines: list[str] = []
    generations = set(r.get("generation", 0) for r in tracker.records.values())

    for gen in sorted(generations):
        members = tracker.get_generation(gen)
        members.sort(key=lambda r: r.get("fitness_score", 0), reverse=True)
        lines.append(f"\n{'='*60}")
        lines.append(f" Generation {gen}  ({len(members)} individuals)")
        lines.append(f"{'='*60}")

        for m in members:
            fid = m["id"][:8]
            fitness = m.get("fitness_score", 0)
            parents = m.get("parent_ids", [])
            mutations = m.get("mutation_history", [])
            bar_len = max(1, int(fitness * 20))
            bar = "█" * bar_len

            parent_str = ""
            if parents:
                parent_str = f" ← {', '.join(p[:8] for p in parents)}"

            mut_str = ""
            if mutations and mutations != ["elite_copy"]:
                mut_str = f"  [{', '.join(mutations[:3])}]"
            elif mutations == ["elite_copy"]:
                mut_str = "  [elite]"

            lines.append(f"  {fid} | {bar} {fitness:.4f}{parent_str}{mut_str}")

    return "\n".join(lines)


def export_html_dag(tracker: LineageTracker, output_path: str | Path = "outputs/lineage.html") -> str:
    """Export lineage as an interactive HTML visualization."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []

    for ind_id, record in tracker.records.items():
        fitness = record.get("fitness_score", 0)
        gen = record.get("generation", 0)
        mutations = record.get("mutation_history", [])
        nodes.append({
            "id": ind_id,
            "label": f"{ind_id[:8]}\\ngen={gen} fit={fitness:.3f}",
            "generation": gen,
            "fitness": fitness,
            "mutations": mutations,
        })
        for parent_id in record.get("parent_ids", []):
            edges.append({"from": parent_id, "to": ind_id})

    html = _build_html(nodes, edges)
    path.write_text(html, encoding="utf-8")
    logger.info(f"HTML DAG exported to {path}")
    return str(path)


def _build_html(nodes: list[dict], edges: list[dict]) -> str:
    """Build a self-contained HTML page with SVG DAG."""
    import json
    nodes_json = json.dumps(nodes)
    edges_json = json.dumps(edges)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SeedCode Lineage DAG</title>
<style>
  body {{ font-family: monospace; background: #1a1a2e; color: #e0e0e0; margin: 20px; }}
  h1 {{ color: #00d4aa; }}
  .node {{ cursor: pointer; }}
  .node rect {{ fill: #16213e; stroke: #00d4aa; stroke-width: 2; rx: 6; }}
  .node text {{ fill: #e0e0e0; font-size: 11px; }}
  .edge {{ stroke: #444; stroke-width: 1.5; fill: none; marker-end: url(#arrow); }}
  .info {{ background: #16213e; padding: 15px; border-radius: 8px; margin: 10px 0;
           border: 1px solid #00d4aa; max-width: 600px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
  th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #333; }}
  th {{ color: #00d4aa; }}
  .gen-header {{ color: #00d4aa; font-size: 18px; margin-top: 20px; }}
  .bar {{ background: #00d4aa; height: 14px; display: inline-block; border-radius: 3px; }}
</style>
</head>
<body>
<h1>SeedCode Lineage DAG</h1>
<div id="content"></div>
<script>
const nodes = {nodes_json};
const edges = {edges_json};
const container = document.getElementById('content');
const maxFit = Math.max(...nodes.map(n => n.fitness), 0.001);
const gens = [...new Set(nodes.map(n => n.generation))].sort((a,b) => a-b);

// Summary
const summary = document.createElement('div');
summary.className = 'info';
summary.innerHTML = `<b>Total individuals:</b> ${{nodes.length}} | ` +
  `<b>Generations:</b> ${{gens.length}} | ` +
  `<b>Best fitness:</b> ${{maxFit.toFixed(4)}}`;
container.appendChild(summary);

// Render each generation as a table
gens.forEach(gen => {{
  const members = nodes.filter(n => n.generation === gen)
    .sort((a,b) => b.fitness - a.fitness);
  const h = document.createElement('div');
  h.className = 'gen-header';
  h.textContent = `Generation ${{gen}} (${{members.length}} individuals)`;
  container.appendChild(h);

  const table = document.createElement('table');
  table.innerHTML = '<tr><th>ID</th><th>Fitness</th><th>Bar</th><th>Mutations</th></tr>';
  members.forEach(m => {{
    const barW = Math.max(5, (m.fitness / maxFit) * 200);
    const row = document.createElement('tr');
    row.innerHTML = `<td>${{m.id.slice(0,8)}}</td>` +
      `<td>${{m.fitness.toFixed(4)}}</td>` +
      `<td><span class="bar" style="width:${{barW}}px"></span></td>` +
      `<td>${{(m.mutations || []).join(', ')}}</td>`;
    table.appendChild(row);
  }});
  container.appendChild(table);
}});

// Edge list
const edgeDiv = document.createElement('div');
edgeDiv.className = 'info';
edgeDiv.innerHTML = '<b>Lineage Edges:</b><br>' +
  edges.map(e => `${{e.from.slice(0,8)}} → ${{e.to.slice(0,8)}}`).join('<br>');
container.appendChild(edgeDiv);
</script>
</body>
</html>"""
