"""Standalone HTML dashboard for persisted examinations."""
from __future__ import annotations

from html import escape
from itertools import groupby
from pathlib import Path

from seedcode.evaluation.examination import SKILLS


def export_dashboard(rows, output):
    def text(v):
        return escape(str(v if v is not None else "—"))

    def percent(v):
        return f"{v:.1%}" if v is not None else "—"

    groups = []
    key = lambda r: (r["suite_id"], r["protocol"], r["purpose"])
    for (suite, protocol, purpose), members in groupby(sorted(rows, key=key), key=key):
        table = []
        for r in sorted(members, key=lambda r: (-r["pass_at_1"], r["params"] or 0)):
            cells = [text(r["model"]), text(r["params"]), percent(r["pass_at_1"]),
                     *[percent((r["skills"] or {}).get(s)) for s in SKILLS],
                     "Qualified" if r["qualified"] else "Not qualified",
                     percent(r["parent_delta"]), percent(r["parent_task_retention"]),
                     text(r["train_tokens"]), text(r["train_seconds"])]
            table.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        headers = ["Model", "Parameters", "Pass@1", *SKILLS, "Qualification",
                   "Parent delta", "Retention", "Train tokens", "Train seconds"]
        groups.append(f"<section><h2>{text(purpose)} · {text(protocol)}</h2>"
                      f"<p>Suite: <code>{text(suite)}</code></p><div class='scroll'><table><thead><tr>"
                      + "".join(f"<th>{text(h)}</th>" for h in headers)
                      + "</tr></thead><tbody>" + "".join(table) + "</tbody></table></div></section>")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SeedCode examination dashboard</title><style>
body{font:15px system-ui,sans-serif;background:#f5f7fa;color:#172033;margin:32px auto;padding:0 20px;max-width:1500px}
h1{font-size:30px;margin-bottom:8px} h2{font-size:19px} p{color:#526077}
section{background:white;border:1px solid #dce3ec;border-radius:10px;padding:20px;margin:20px 0}
.scroll{overflow:auto} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:12px;border-bottom:1px solid #e3e8ef;white-space:nowrap}
th{background:#edf2f7;font-size:13px} code{overflow-wrap:anywhere}
</style><h1>SeedCode · Model examinations</h1>
<p>Functional pass@1 and skill retention. Compare only within the same suite and protocol.
Development results are not independent audit evidence.</p>"""
    html += "".join(groups) if groups else "<p>No examination reports found.</p>"
    html += "</html>"
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
