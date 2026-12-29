"""Standalone interactive HTML waterfall timeline generator."""

from __future__ import annotations

import base64
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from agent_tracer.analyzer import analyze_trace
from agent_tracer.anomalies import detect_anomalies, summarize_anomalies
from agent_tracer.schema import Span


def _build_tree_traversal(spans: Sequence[Span]) -> tuple[list[Span], dict[str, int]]:
    """Order spans in parent-before-child DFS order and compute depths, including cycles."""
    sorted_spans = sorted(spans, key=lambda x: (x.start_time_ms, x.end_time_ms, x.span_id))
    by_id = {s.span_id: s for s in sorted_spans}
    children: dict[str, list[Span]] = defaultdict(list)
    roots: list[Span] = []
    for s in sorted_spans:
        if (
            s.parent_span_id
            and s.parent_span_id in by_id
            and s.parent_span_id != s.span_id
        ):
            children[s.parent_span_id].append(s)
        else:
            roots.append(s)

    ordered: list[Span] = []
    depths: dict[str, int] = {}

    def visit_iterative(start: Span) -> None:
        stack: list[tuple[Span, int]] = [(start, 0)]
        while stack:
            node, depth = stack.pop()
            if node.span_id in depths:
                continue
            depths[node.span_id] = depth
            ordered.append(node)
            node_children = children.get(node.span_id, ())
            for child in reversed(node_children):
                if child.span_id not in depths:
                    stack.append((child, depth + 1))

    for root in roots:
        visit_iterative(root)
    # Fallback for disconnected cycle components (e.g. a <-> b with no root).
    for s in sorted_spans:
        if s.span_id not in depths:
            visit_iterative(s)
    return ordered, depths


def _compute_depths(spans: Sequence[Span]) -> dict[str, int]:
    """Compute tree depth for each span in DFS order."""
    _, depths = _build_tree_traversal(spans)
    return depths


def _ordered_tree_spans(spans: Sequence[Span]) -> list[Span]:
    """Order spans in parent-before-child DFS timeline order."""
    ordered, _ = _build_tree_traversal(spans)
    return ordered


def render_waterfall_html(
    spans: Sequence[Span],
    title: str | None = None,
) -> str:
    """Render a standalone, zero-dependency interactive HTML waterfall timeline."""
    if not spans:
        raise ValueError("Cannot render waterfall for an empty span list")
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string")

    target_trace_id = spans[0].trace_id
    trace_spans = [s for s in spans if s.trace_id == target_trace_id]

    analysis = analyze_trace(trace_spans, trace_id=target_trace_id)
    anomalies = detect_anomalies(trace_spans)
    anomaly_summary = summarize_anomalies(anomalies)

    ordered, depths = _build_tree_traversal(trace_spans)
    step_by_id = {st.span_id: st for st in analysis.steps}

    min_start = min(s.start_time_ms for s in ordered)
    wall_ms = analysis.total_wall_time_ms if analysis.total_wall_time_ms > 0 else 1.0

    rows: list[dict[str, Any]] = []
    for s in ordered:
        step = step_by_id.get(s.span_id)
        rel_start = max(0.0, s.start_time_ms - min_start)
        left_pct = min((rel_start / wall_ms) * 100.0, 99.2)
        width_pct = max((s.duration_ms / wall_ms) * 100.0, 0.8)
        rows.append(
            {
                "span_id": s.span_id,
                "parent_span_id": s.parent_span_id,
                "name": s.name,
                "kind": s.kind,
                "depth": depths.get(s.span_id, 0),
                "rel_start_ms": round(rel_start, 2),
                "duration_ms": round(s.duration_ms, 2),
                "self_time_ms": round(step.self_time_ms, 2) if step else round(s.duration_ms, 2),
                "left_pct": round(left_pct, 3),
                "width_pct": round(min(width_pct, 100.0 - left_pct), 3),
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "total_tokens": s.total_tokens,
                "cost_usd": round(s.cost_usd, 6),
                "status": s.status,
                "failure_category": step.failure_category if step else None,
                "error_type": s.error_type,
                "error_message": s.error_message,
                "agent_id": s.agent_id,
                "model": s.model,
                "is_critical_path": step.is_critical_path if step else False,
                "attributes": s.attributes,
            }
        )

    payload = {
        "analysis": analysis.to_dict(),
        "anomalies": anomaly_summary,
        "rows": rows,
    }
    safe_json = (
        json.dumps(payload, allow_nan=False)
        .replace("</", "<\\/")
        .replace("<!--", "<\\!--")
    )
    page_title = html.escape(title or f"Agent Trace Waterfall — {analysis.trace_id}")

    script_body = f"""
const DATA = {safe_json};
const a = DATA.analysis;
document.getElementById("traceMeta").textContent =
  `Trace: ${{a.trace_id}} • ${{a.span_count}} spans • Roots: ${{(a.root_span_ids || []).join(", ") || "none"}}`;

const kpis = [
  ["Wall Time", `${{a.total_wall_time_ms.toFixed(1)}} ms`],
  ["Critical Path", `${{a.critical_path.critical_path_ms.toFixed(1)}} ms (${{(a.critical_path.critical_path_ratio * 100).toFixed(0)}}%)`],
  ["Total Tokens", a.total_tokens.toLocaleString()],
  ["Total Cost", `$${{a.total_cost_usd.toFixed(4)}}`],
  ["Errors", `${{a.error_count}} (${{(a.error_rate * 100).toFixed(1)}}%)`],
  ["Anomalies", DATA.anomalies.anomaly_count]
];
function el(tag, attrs, children) {{
  const node = document.createElement(tag);
  if (attrs) {{
    for (const [k, v] of Object.entries(attrs)) {{
      if (k === "className") node.className = v;
      else if (k === "textContent") node.textContent = v;
      else node.setAttribute(k, v);
    }}
  }}
  if (children) {{
    for (const ch of children) {{
      if (typeof ch === "string") node.appendChild(document.createTextNode(ch));
      else if (ch) node.appendChild(ch);
    }}
  }}
  return node;
}}

document.getElementById("kpis").replaceChildren(...kpis.map(([l, v]) =>
  el("div", {{ className: "kpi" }}, [
    el("div", {{ className: "label", textContent: l }}),
    el("div", {{ className: "val", textContent: String(v) }})
  ])
));

let kindFilter = "all", errOnly = false, critOnly = false, query = "", selectedId = null;

function renderRows() {{
  const container = document.getElementById("wfRows");
  const filtered = DATA.rows.filter(r => {{
    if (kindFilter !== "all" && r.kind !== kindFilter) return false;
    if (errOnly && r.status !== "error") return false;
    if (critOnly && !r.is_critical_path) return false;
    if (query) {{
      const hay = `${{r.name}} ${{r.agent_id || ""}} ${{r.model || ""}}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }}
    return true;
  }});
  if (!filtered.length) {{
    container.replaceChildren(el("div", {{ className: "pad", style: "color:var(--muted)", textContent: "No spans match current filters." }}));
    return;
  }}
  const rowNodes = filtered.map(r => {{
    const indent = r.depth * 14;
    const barCls = `bar ${{r.kind}} ${{r.status === "error" ? "error" : ""}} ${{r.is_critical_path ? "crit" : ""}}`;
    const selCls = r.span_id === selectedId ? "selected" : "";
    const row = el("div", {{ className: `wf-row ${{selCls}}`, "data-id": r.span_id, tabindex: "0" }}, [
      el("div", {{ className: "name-cell", style: `padding-left:${{indent}}px`, title: r.name }}, [
        el("span", {{ className: `badge kind-${{r.kind}}`, textContent: r.kind }}),
        el("span", {{ textContent: r.name }})
      ]),
      el("div", {{ className: "bar-track" }}, [
        el("div", {{ className: barCls, style: `left:${{r.left_pct}}%;width:${{r.width_pct}}%` }})
      ]),
      el("div", {{ className: "num", textContent: `${{r.duration_ms.toFixed(1)}} ms` }}),
      el("div", {{ className: "num", textContent: `$${{r.cost_usd.toFixed(4)}}` }})
    ]);
    const selectRow = () => {{
      selectedId = r.span_id;
      renderRows();
      renderInspector(r);
    }};
    row.addEventListener("click", selectRow);
    row.addEventListener("keydown", e => {{
      if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); selectRow(); }}
    }});
    return row;
  }});
  container.replaceChildren(...rowNodes);
}}

function renderInspector(r) {{
  const insp = document.getElementById("inspector");
  if (!r) return;
  const pairs = [
    ["span_id", r.span_id],
    ["parent_span_id", r.parent_span_id || "—"],
    ["kind / status", `${{r.kind}} / ${{r.status}}`],
    ["critical_path", r.is_critical_path ? "yes" : "no"],
    ["duration / self", `${{r.duration_ms}} ms / ${{r.self_time_ms}} ms`],
    ["tokens (in/out)", `${{r.prompt_tokens}} / ${{r.completion_tokens}}`],
    ["cost_usd", `$${{r.cost_usd.toFixed(6)}}`],
    ["agent / model", `${{r.agent_id || "—"}} / ${{r.model || "—"}}`],
    ["failure_category", r.failure_category || "—"],
    ["error_message", r.error_message || "—"]
  ];
  const kv = el("div", {{ className: "kv" }});
  for (const [k, v] of pairs) {{
    kv.appendChild(el("div", {{ className: "k", textContent: k }}));
    kv.appendChild(el("div", {{ className: "v", textContent: String(v) }}));
  }}
  const children = [kv];
  if (Object.keys(r.attributes || {{}}).length) {{
    children.push(el("pre", {{ textContent: JSON.stringify(r.attributes, null, 2) }}));
  }}
  insp.replaceChildren(...children);
}}

function renderAnomalies() {{
  const panel = document.getElementById("anomaliesPanel");
  const list = DATA.anomalies.anomalies || [];
  const tax = Object.entries(a.failure_taxonomy || {{}})
    .map(([k, v]) => `${{k}}: ${{v}}`).join(" • ");
  const children = [];
  if (tax) {{
    children.push(el("div", {{ style: "margin-bottom:10px;font-size:12px;color:var(--muted)", textContent: `Taxonomy: ${{tax}}` }}));
  }}
  if (!list.length) {{
    children.push(el("div", {{ style: "color:var(--tool);font-size:12px;", textContent: "No anomalies detected." }}));
  }} else {{
    for (const x of list) {{
      children.push(el("div", {{ className: `anom-item ${{x.severity}}` }}, [
        el("strong", {{ textContent: `[${{x.severity.toUpperCase()}}] ${{x.kind}}` }}),
        el("br"),
        document.createTextNode(x.message)
      ]));
    }}
  }}
  panel.replaceChildren(...children);
}}

document.querySelectorAll("[data-kind]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("[data-kind]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    kindFilter = btn.dataset.kind;
    renderRows();
  }});
}});
document.getElementById("errToggle").addEventListener("click", e => {{
  errOnly = !errOnly; e.target.classList.toggle("active", errOnly); renderRows();
}});
document.getElementById("critToggle").addEventListener("click", e => {{
  critOnly = !critOnly; e.target.classList.toggle("active", critOnly); renderRows();
}});
const searchBox = document.getElementById("searchBox");
searchBox.addEventListener("input", e => {{
  query = e.target.value.trim().toLowerCase(); renderRows();
}});
document.addEventListener("keydown", e => {{
  if (e.key === "/" && document.activeElement !== searchBox && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "")) {{
    e.preventDefault();
    searchBox.focus();
  }} else if (e.key === "Escape") {{
    if (searchBox.value) {{
      searchBox.value = "";
      query = "";
      renderRows();
    }}
    if (document.activeElement === searchBox) searchBox.blur();
  }}
}});

renderRows();
renderAnomalies();
if (DATA.rows.length) {{ selectedId = DATA.rows[0].span_id; renderRows(); renderInspector(DATA.rows[0]); }}
"""
    script_sha256 = base64.b64encode(
        hashlib.sha256(script_body.encode("utf-8")).digest()
    ).decode("ascii")
    csp = (
        f"default-src 'none'; script-src 'sha256-{script_sha256}'; "
        "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; object-src 'none'"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="{csp}" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #FFFCF0;
    --panel: #F6F4EA;
    --panel-alt: #EDE9DA;
    --border: #D6D0BE;
    --text: #1A1A18;
    --muted: #5C584D;
    --llm: #1D4ED8;
    --tool: #15803D;
    --subagent: #6D28D9;
    --retrieval: #BE185D;
    --error: #B91C1C;
    --crit: #B45309;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 20px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px; line-height: 1.45;
    overflow-x: hidden;
  }}
  h1, h2, h3 {{ margin: 0 0 10px 0; font-weight: 600; }}
  .header {{
    display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 12px; margin-bottom: 18px;
  }}
  .trace-id {{ color: var(--muted); font-family: ui-monospace, monospace; font-size: 12px; overflow-wrap: anywhere; }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; min-width: 0;
  }}
  .kpi .label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 14px; margin-bottom: 16px;
  }}
  .btn {{
    background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 14px; min-height: 44px; cursor: pointer; font-size: 12px;
    display: inline-flex; align-items: center; justify-content: center;
  }}
  .btn.active {{ border-color: var(--llm); background: var(--llm); color: #FFFCF0; font-weight: 600; }}
  input[type="search"] {{
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; min-height: 44px;
    min-width: 220px; flex: 1 1 220px; max-width: 100%;
  }}
  .layout {{
    display: grid; grid-template-columns: 1fr 340px; gap: 16px;
  }}
  @media (max-width: 980px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; min-width: 0;
  }}
  .wf-scroll {{ width: 100%; overflow-x: auto; }}
  .wf-head, .wf-row {{
    display: grid; grid-template-columns: 240px 1fr 84px 76px;
    align-items: center; gap: 10px; padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    min-width: 560px;
  }}
  .wf-head {{
    background: var(--panel-alt); font-size: 11px; text-transform: uppercase;
    color: var(--text); font-weight: 600; letter-spacing: 0.04em;
  }}
  .wf-row {{ cursor: pointer; transition: background 0.12s; min-height: 44px; }}
  .wf-row:hover, .wf-row.selected {{ background: var(--panel-alt); }}
  .name-cell {{
    display: flex; align-items: center; gap: 6px; overflow: hidden;
    white-space: nowrap; text-overflow: ellipsis;
  }}
  .badge {{
    font-size: 10px; padding: 1px 6px; border-radius: 999px;
    font-weight: 600; text-transform: uppercase; flex-shrink: 0;
  }}
  .kind-llm {{ background: rgba(29,78,216,0.12); color: var(--llm); }}
  .kind-tool {{ background: rgba(21,128,61,0.12); color: var(--tool); }}
  .kind-subagent {{ background: rgba(109,40,217,0.12); color: var(--subagent); }}
  .kind-retrieval {{ background: rgba(190,24,93,0.12); color: var(--retrieval); }}
  .bar-track {{
    position: relative; height: 20px; background: var(--bg);
    border: 1px solid var(--border); border-radius: 4px; overflow: hidden;
  }}
  .bar {{
    position: absolute; top: 2px; height: 14px; border-radius: 3px;
    min-width: 3px;
  }}
  .bar.llm {{ background: var(--llm); }}
  .bar.tool {{ background: var(--tool); }}
  .bar.subagent {{ background: var(--subagent); }}
  .bar.retrieval {{ background: var(--retrieval); }}
  .bar.error {{ background: var(--error); }}
  .bar.crit {{ outline: 2px solid var(--crit); }}
  .num {{ text-align: right; font-family: ui-monospace, monospace; font-size: 12px; }}
  .sidebar {{ display: flex; flex-direction: column; gap: 16px; min-width: 0; }}
  .pad {{ padding: 14px; }}
  .kv {{ display: grid; grid-template-columns: 115px 1fr; gap: 6px 10px; font-size: 12px; }}
  .kv .k {{ color: var(--muted); }}
  .kv .v {{ font-family: ui-monospace, monospace; word-break: break-word; }}
  .anom-item {{
    background: var(--bg); border: 1px solid var(--border); border-left: 3px solid var(--error);
    padding: 8px 10px; border-radius: 6px; margin-bottom: 8px; font-size: 12px;
  }}
  .anom-item.medium {{ border-left-color: var(--crit); }}
  pre {{
    background: var(--bg); border: 1px solid var(--border); padding: 8px; border-radius: 6px;
    overflow-x: auto; font-size: 11px; margin: 8px 0 0 0;
  }}
  @media (max-width: 480px) {{
    html, body {{ padding: 12px; }}
    input[type="search"] {{ min-width: 0; width: 100%; }}
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>{page_title}</h1>
      <div class="trace-id" id="traceMeta"></div>
    </div>
  </div>
  <div class="kpis" id="kpis"></div>
  <div class="controls">
    <button class="btn active" data-kind="all">All Kinds</button>
    <button class="btn" data-kind="llm">LLM</button>
    <button class="btn" data-kind="tool">Tool</button>
    <button class="btn" data-kind="subagent">Subagent</button>
    <button class="btn" data-kind="retrieval">Retrieval</button>
    <button class="btn" id="errToggle">Errors Only</button>
    <button class="btn" id="critToggle">Critical Path Only</button>
    <input type="search" id="searchBox" aria-label="Filter spans" placeholder="Filter by span name or agent... (press /)" />
  </div>
  <div class="layout">
    <div class="card">
      <div class="wf-scroll">
        <div class="wf-head">
          <div>Span</div><div>Timeline</div><div class="num">Duration</div><div class="num">Cost</div>
        </div>
        <div id="wfRows"></div>
      </div>
    </div>
    <div class="sidebar">
      <div class="card pad">
        <h3>Span Inspector</h3>
        <div id="inspector" style="color: var(--muted); font-size: 12px;">Click a span row to inspect attributes, tokens, and errors.</div>
      </div>
      <div class="card pad">
        <h3>Anomalies &amp; Taxonomy</h3>
        <div id="anomaliesPanel"></div>
      </div>
    </div>
  </div>
<script>{script_body}</script>
</body>
</html>
"""


def write_waterfall_html(
    spans: Sequence[Span],
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """Render and write a standalone HTML waterfall timeline to disk."""
    rendered = render_waterfall_html(spans, title=title)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)
    return dest
