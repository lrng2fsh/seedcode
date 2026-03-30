"""Live evolution visualization — lightweight local web server.

Serves a self-contained HTML page that auto-refreshes to show
the evolving family tree and fitness trends in real-time.
Uses only stdlib (http.server + json), no Flask needed.
"""
from __future__ import annotations

import json
import logging
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Shared state updated by the evolution engine
_live_state: dict[str, Any] = {
    "generations": [],
    "best_fitness_history": [],
    "current_generation": 0,
    "status": "idle",
}
_state_lock = threading.Lock()


def update_live_state(
    generation: int,
    population_data: list[dict[str, Any]],
    best_fitness: float,
    status: str = "running",
) -> None:
    """Called by the evolution engine to push updates."""
    with _state_lock:
        _live_state["current_generation"] = generation
        _live_state["status"] = status
        _live_state["best_fitness_history"].append({
            "generation": generation,
            "best_fitness": best_fitness,
            "avg_fitness": sum(d.get("fitness_score", 0) for d in population_data) / max(len(population_data), 1),
            "pop_size": len(population_data),
        })
        _live_state["generations"].append({
            "generation": generation,
            "individuals": population_data,
        })


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SeedCode Live</title>
<meta http-equiv="refresh" content="5">
<style>
  body { font-family: monospace; background: #0d1117; color: #c9d1d9; margin: 20px; }
  h1 { color: #58a6ff; }
  .status { padding: 8px 16px; border-radius: 6px; display: inline-block; margin: 10px 0; }
  .running { background: #1f6feb33; border: 1px solid #1f6feb; }
  .done { background: #23863633; border: 1px solid #238636; }
  table { border-collapse: collapse; margin: 10px 0; width: 100%; max-width: 800px; }
  th, td { padding: 6px 12px; text-align: left; border-bottom: 1px solid #21262d; }
  th { color: #58a6ff; }
  .bar { background: #58a6ff; height: 12px; display: inline-block; border-radius: 2px; }
  .trend { margin: 20px 0; }
  .gen-block { margin: 15px 0; padding: 10px; background: #161b22; border-radius: 8px; }
</style>
</head>
<body>
<h1>SeedCode Live Evolution</h1>
<div id="content">Loading...</div>
<script>
fetch('/api/state').then(r => r.json()).then(data => {
  const c = document.getElementById('content');
  let html = '';

  const statusClass = data.status === 'running' ? 'running' : 'done';
  html += `<div class="status ${statusClass}">Status: ${data.status} | Generation: ${data.current_generation}</div>`;
"""
_HTML_PAGE += """
  // Fitness trend
  if (data.best_fitness_history.length > 0) {
    html += '<div class="trend"><h3>Fitness Trend</h3><table>';
    html += '<tr><th>Gen</th><th>Best</th><th>Avg</th><th>Pop</th><th>Bar</th></tr>';
    const maxFit = Math.max(...data.best_fitness_history.map(h => h.best_fitness), 0.001);
    data.best_fitness_history.forEach(h => {
      const barW = Math.max(5, (h.best_fitness / maxFit) * 200);
      html += `<tr><td>${h.generation}</td><td>${h.best_fitness.toFixed(4)}</td>`;
      html += `<td>${h.avg_fitness.toFixed(4)}</td><td>${h.pop_size}</td>`;
      html += `<td><span class="bar" style="width:${barW}px"></span></td></tr>`;
    });
    html += '</table></div>';
  }

  // Latest generation details
  if (data.generations.length > 0) {
    const latest = data.generations[data.generations.length - 1];
    const inds = latest.individuals.sort((a,b) => (b.fitness_score||0) - (a.fitness_score||0));
    html += `<div class="gen-block"><h3>Generation ${latest.generation} (${inds.length} individuals)</h3>`;
    html += '<table><tr><th>ID</th><th>Fitness</th><th>Parents</th><th>Mutations</th></tr>';
    inds.forEach(ind => {
      const parents = (ind.parent_ids || []).map(p => p.slice(0,8)).join(', ') || '-';
      const muts = (ind.mutation_history || []).slice(0,2).join(', ') || '-';
      html += `<tr><td>${(ind.id||'').slice(0,8)}</td><td>${(ind.fitness_score||0).toFixed(4)}</td>`;
      html += `<td>${parents}</td><td>${muts}</td></tr>`;
    });
    html += '</table></div>';
  }

  c.innerHTML = html;
}).catch(e => {
  document.getElementById('content').innerHTML = '<p>Waiting for data... (auto-refresh in 5s)</p>';
});
</script>
</body>
</html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/api/state':
            with _state_lock:
                data = json.dumps(_live_state)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(data.encode())
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(_HTML_PAGE.encode())

    def log_message(self, format, *args):
        pass  # suppress request logs


def start_live_server(port: int = 8042) -> HTTPServer:
    """Start the live visualization server in a background thread."""
    server = HTTPServer(('localhost', port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info(f"Live server started at http://localhost:{port}")
    return server
