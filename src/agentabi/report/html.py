"""Self-contained HTML report centered on the interference graph.

Per the v0.2 plan: one core diagram, no dashboard. The page embeds a small
SVG interference graph (new tools displacing old ones, edge width ∝ share),
the paired-behavior stats, and the attribution / repair tables when present.
No JavaScript, no external assets — the file stands alone.
"""

from __future__ import annotations

import html

from agentabi.attribution.ablation import AttributionReport
from agentabi.catalog.diff import StructuralChangeSet
from agentabi.metrics.displacement import DisplacementEdge
from agentabi.metrics.regression import TaskPair, confusion, regression_rate
from agentabi.metrics.statistics import bootstrap_rr_ci, mcnemar_p

_STYLE = """
body { font-family: ui-monospace, 'SF Mono', Menlo, Consolas, monospace;
       margin: 0 auto; max-width: 880px; padding: 32px 24px; color: #1a1a2e;
       background: #fafafa; }
h1 { font-size: 20px; } h2 { font-size: 15px; margin-top: 28px; color: #444; }
table { border-collapse: collapse; margin: 12px 0; font-size: 13px; }
td, th { border: 1px solid #ddd; padding: 5px 10px; text-align: left; }
th { background: #f0f0f4; }
.pass { color: #0a7d38; font-weight: 600; } .fail { color: #b3261e; font-weight: 600; }
.stats span { display: inline-block; margin: 2px 14px 2px 0; font-size: 13px; }
svg text { font-family: inherit; }
"""


def _graph_svg(edges: list[DisplacementEdge], width: int = 760) -> str:
    if not edges:
        return "<p><em>no interference edges observed</em></p>"
    new_tools = sorted({e.new_tool for e in edges})
    old_tools = sorted({e.old_tool for e in edges})
    top_y, bot_y, row_h = 46, 150, 0
    col_w = width / max(len(new_tools), len(old_tools), 1)
    pos: dict[str, tuple[float, float]] = {}
    for i, t in enumerate(new_tools):
        pos[t] = (col_w * (i + 0.5), top_y)
    for i, t in enumerate(old_tools):
        pos[t] = (col_w * (i + 0.5), bot_y + row_h)
    parts = [f'<svg viewBox="0 0 {width} 210" width="100%" role="img">']
    max_w = max(e.weight for e in edges)
    for e in edges:
        x1, y1 = pos[e.new_tool]
        x2, y2 = pos[e.old_tool]
        w = 1 + 4 * (e.weight / max_w)
        # shorten the line so it does not touch the labels
        vy1, vy2 = y1 + 14, y2 - 16
        parts.append(
            f'<line x1="{x1:.0f}" y1="{vy1}" x2="{x2:.0f}" y2="{vy2}" '
            f'stroke="#b3261e" stroke-width="{w:.1f}" opacity="0.75" '
            f'marker-end="url(#arrow)"/>'
        )
        mx, my = (x1 + x2) / 2, (vy1 + vy2) / 2
        parts.append(
            f'<text x="{mx:.0f}" y="{my:.0f}" font-size="11" fill="#b3261e" '
            f'text-anchor="middle">{e.count} · {e.weight:.0%}</text>'
        )
    parts.append('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
                 'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                 '<path d="M 0 0 L 10 5 L 0 10 z" fill="#b3261e"/></marker></defs>')
    for t, (x, y) in pos.items():
        top = y < 100
        fill = "#b3261e" if top else "#1a4f8b"
        dy = 0 if top else 18
        parts.append(
            f'<text x="{x:.0f}" y="{y + dy:.0f}" font-size="13" font-weight="600" '
            f'fill="{fill}" text-anchor="middle">{html.escape(t)}</text>'
        )
    parts.insert(1, '<text x="8" y="24" font-size="11" fill="#888">added / new '
                    'tools</text><text x="8" y="205" font-size="11" fill="#888">'
                    'displaced tools (baseline behavior)</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_html_report(
    *,
    title: str,
    changes: StructuralChangeSet,
    pairs: list[TaskPair],
    edges: list[DisplacementEdge] | None = None,
    attribution: AttributionReport | None = None,
    repair_reports: list | None = None,
    max_regression_rate: float = 0.02,
) -> str:
    from agentabi.metrics.displacement import displacement_edges

    edges = edges if edges is not None else displacement_edges(pairs)
    cm = confusion(pairs)
    rr = regression_rate(pairs)
    p = mcnemar_p(pairs)
    lo, hi = bootstrap_rr_ci(pairs)
    verdict = "PASS" if rr <= max_regression_rate else "FAIL"
    verdict_cls = "pass" if verdict == "PASS" else "fail"

    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
         f"<style>{_STYLE}</style></head><body>"]
    h.append(f"<h1>AgentABI — {html.escape(title)}</h1>")
    h.append(
        f'<div class="stats">verdict: <span class="{verdict_cls}">{verdict}</span>'
        f"<span>regression rate <b>{rr:.1%}</b> (allowed {max_regression_rate:.1%})</span>"
        f"<span>stable {cm.stable_success} / regressions <b>{cm.regression}</b> / "
        f"improvements {cm.improvement} / stable-fail {cm.stable_failure}</span>"
        f"<span>McNemar p = {p:.4f}</span>"
        f"<span>RR 95% CI [{lo:.1%}, {hi:.1%}]</span></div>"
    )

    h.append("<h2>Structural changes</h2><ul>")
    h += [f"<li><code>{html.escape(line)}</code></li>" for line in changes.summary_lines()] or [
        "<li><em>none</em></li>"
    ]
    h.append("</ul>")

    h.append("<h2>Interference graph</h2>")
    h.append(_graph_svg(edges))

    if attribution is not None:
        h.append("<h2>Counterfactual attribution (regression tasks)</h2>")
        h.append("<table><tr><th>mutation</th><th>candidate</th><th>reverted</th>"
                 "<th>recovery (NRS)</th></tr>")
        for r in attribution.ranked:
            m = r.mutation
            label = m.name or m.target or m.source or "?"
            h.append(
                f"<tr><td><code>{html.escape(m.kind.value)}:{html.escape(str(label))}</code></td>"
                f"<td>{r.candidate_perf:.1%}</td><td>{r.counterfactual_perf:.1%}</td>"
                f"<td><b>{r.nrs:.2f}</b></td></tr>"
            )
        h.append("</table>")

    if repair_reports:
        h.append("<h2>Repair verification</h2>")
        h.append("<table><tr><th>repair</th><th>repaired perf</th><th>recovered</th>"
                 "<th>side effects</th><th>verdict</th></tr>")
        for r in repair_reports:
            cls = "pass" if r.accepted else "fail"
            h.append(
                f"<tr><td><code>{html.escape(r.repair.display_name())}</code></td>"
                f"<td>{r.repaired_perf:.1%}</td><td>{r.recovered_share:.0%}</td>"
                f"<td>{html.escape(', '.join(r.side_effect_failures) or 'none')}</td>"
                f'<td class="{cls}">{"ACCEPT" if r.accepted else "REJECT"}</td></tr>'
            )
        h.append("</table>")

    h.append("<p style='color:#888;font-size:11px'>generated by AgentABI · "
             "paired protocol · attribution is experimental, not causal proof</p>")
    h.append("</body></html>")
    return "".join(h)
