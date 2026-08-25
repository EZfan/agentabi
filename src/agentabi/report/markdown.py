"""Markdown report writer (for PR comments and artifacts)."""

from __future__ import annotations

from agentabi.attribution.ablation import AttributionReport
from agentabi.catalog.diff import StructuralChangeSet
from agentabi.metrics.displacement import displacement_edges
from agentabi.metrics.regression import TaskPair, confusion, regression_rate
from agentabi.metrics.statistics import bootstrap_rr_ci, mcnemar_p


def render_markdown(
    *,
    title: str,
    changes: StructuralChangeSet,
    pairs: list[TaskPair],
    attribution: AttributionReport | None = None,
    max_regression_rate: float = 0.02,
) -> str:
    cm = confusion(pairs)
    rr = regression_rate(pairs)
    p = mcnemar_p(pairs)
    lo, hi = bootstrap_rr_ci(pairs)
    verdict = "PASS" if rr <= max_regression_rate else "FAIL"

    lines = [f"# AgentABI report — {title}", ""]
    lines += ["## Structural changes", ""]
    if changes.changes:
        lines += [f"- {line}" for line in changes.summary_lines()]
    else:
        lines += ["- (none)"]
    lines += [
        "",
        "## Paired behavior",
        "",
        "| metric | value |",
        "|---|---|",
        f"| stable success | {cm.stable_success} |",
        f"| stable failure | {cm.stable_failure} |",
        f"| regressions | {cm.regression} |",
        f"| improvements | {cm.improvement} |",
        f"| regression rate | {rr:.1%} (allowed {max_regression_rate:.1%}) |",
        f"| McNemar p | {p:.4f} |",
        f"| RR bootstrap 95% CI | [{lo:.1%}, {hi:.1%}] |",
        "",
        f"**Verdict: {verdict}**",
        "",
    ]

    edges = displacement_edges(pairs)
    if edges:
        lines += [
            "## Interference (tool displacement)",
            "",
            "| new tool | displaces | runs | share |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {e.new_tool} | {e.old_tool} | {e.count} | {e.weight:.0%} |" for e in edges
        ]
        lines += [""]

    if attribution is not None:
        lines += [
            "## Counterfactual attribution",
            "",
            "| mutation | candidate perf | reverted perf | recovery (NRS) |",
            "|---|---|---|---|",
        ]
        for r in attribution.ranked:
            m = r.mutation
            label = m.name or m.target or m.source or "?"
            lines.append(
                f"| {m.kind.value}:{label} | {r.candidate_perf:.1%} | "
                f"{r.counterfactual_perf:.1%} | {r.nrs:.2f} |"
            )
        culprit = attribution.primary_culprit
        if culprit:
            m = culprit.mutation
            label = m.name or m.target or m.source or "?"
            lines += [
                "",
                f"**Primary culprit:** `{m.kind.value}:{label}` — reverting it "
                f"recovers {culprit.nrs:.0%} of observed regressions.",
            ]
    return "\n".join(lines) + "\n"
