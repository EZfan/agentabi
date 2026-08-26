"""Rich terminal report for a completed paired experiment."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentabi.attribution.ablation import AttributionReport
from agentabi.catalog.diff import StructuralChangeSet
from agentabi.experiment.model import RunResult
from agentabi.metrics.displacement import displacement_edges
from agentabi.metrics.regression import TaskPair, confusion, regression_rate
from agentabi.metrics.statistics import bootstrap_rr_ci, mcnemar_p


def render_report(
    *,
    changes: StructuralChangeSet,
    pairs: list[TaskPair],
    attribution: AttributionReport | None = None,
    baseline_runs: list[RunResult] | None = None,
    candidate_runs: list[RunResult] | None = None,
    max_regression_rate: float = 0.02,
    repair_reports: list | None = None,
    console: Console | None = None,
) -> None:
    console = console or Console()
    cm = confusion(pairs)
    rr = regression_rate(pairs)

    header = Table(show_header=False, box=None)
    header.add_column("k", style="dim")
    header.add_column("v")
    n_base = len({r.task_id for r in (baseline_runs or [])})
    n_cand = len({r.task_id for r in (candidate_runs or [])})
    header.add_row("Baseline tasks", str(n_base))
    header.add_row("Candidate tasks", str(n_cand))
    header.add_row("Structural changes", str(len(changes.changes)))
    console.print(Panel(header, title="AgentABI — behavioral compatibility report"))

    if changes.changes:
        st = Table(title="Structural changes", box=None)
        st.add_column("")
        st.add_column("change", style="cyan")
        for line in changes.summary_lines():
            mark = line[0]
            st.add_row(mark, line[2:])
        console.print(st)

    bt = Table(title="Paired behavior", box=None)
    bt.add_column("metric")
    bt.add_column("value", justify="right")
    bt.add_row("stable success", str(cm.stable_success))
    bt.add_row("stable failure", str(cm.stable_failure))
    bt.add_row("regressions", str(cm.regression), style="red" if cm.regression else None)
    bt.add_row("improvements", str(cm.improvement), style="green" if cm.improvement else None)
    bt.add_row("regression rate", f"{rr:.1%}")
    bt.add_row("allowed", f"{max_regression_rate:.1%}")
    p = mcnemar_p(pairs)
    bt.add_row("McNemar p", f"{p:.4f}")
    lo, hi = bootstrap_rr_ci(pairs)
    bt.add_row("RR bootstrap 95% CI", f"[{lo:.1%}, {hi:.1%}]")
    console.print(bt)

    verdict = "PASS" if rr <= max_regression_rate else "FAIL"
    style = "green" if verdict == "PASS" else "bold red"
    console.print(Panel(f"verdict: {verdict}", style=style))

    edges = displacement_edges(pairs)
    if edges:
        et = Table(title="Interference (tool displacement)", box=None)
        et.add_column("new tool", style="magenta")
        et.add_column("displaces")
        et.add_column("runs", justify="right")
        et.add_column("share", justify="right")
        for e in edges:
            et.add_row(e.new_tool, e.old_tool, str(e.count), f"{e.weight:.0%}")
        console.print(et)

    if attribution is not None:
        at = Table(title="Counterfactual attribution (regression tasks)", box=None)
        at.add_column("mutation", style="cyan")
        at.add_column("candidate perf", justify="right")
        at.add_column("reverted perf", justify="right")
        at.add_column("recovery (NRS)", justify="right")
        at.add_column("NRS (sham-ctrl)", justify="right")
        for r in attribution.ranked:
            m = r.mutation
            label = m.name or m.target or m.source or "?"
            nrs_sham = f"{r.nrs_sham:.2f}" if r.nrs_sham is not None else "—"
            at.add_row(
                f"{m.kind.value}:{label}",
                f"{r.candidate_perf:.1%}",
                f"{r.counterfactual_perf:.1%}",
                f"{r.nrs:.2f}",
                nrs_sham,
            )
        console.print(at)
        if attribution.sham_perf is not None:
            console.print(
                f"[dim]sham (candidate replay on regression tasks): "
                f"{attribution.sham_perf:.1%} — recoveries beyond this are attributable "
                f"to the intervention, not to re-rolling a stochastic agent[/dim]"
            )
        culprit = attribution.primary_culprit
        if culprit:
            m = culprit.mutation
            label = m.name or m.target or m.source or "?"
            console.print(
                Panel(
                    f"primary culprit: {m.kind.value}:{label}\n"
                    f"reverting it recovers {culprit.nrs:.0%} of observed regressions",
                    style="yellow",
                )
            )

    if repair_reports:
        rt = Table(title="Repair verification (re-execute regression tasks)", box=None)
        rt.add_column("repair", style="cyan")
        rt.add_column("repaired perf", justify="right")
        rt.add_column("recovered", justify="right")
        rt.add_column("side effects", justify="right")
        rt.add_column("verdict")
        for r in repair_reports:
            verdict = "ACCEPT" if r.accepted else "REJECT"
            rt.add_row(
                r.repair.display_name(),
                f"{r.repaired_perf:.1%}",
                f"{r.recovered_share:.0%}",
                ", ".join(r.side_effect_failures) or "none",
                f"[green]{verdict}[/green]" if r.accepted else f"[red]{verdict}[/red]",
            )
        console.print(rt)
