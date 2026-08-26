"""Envelope rendering: terminal (rich) and markdown."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from agentabi.envelope.model import CompatibilityEnvelope


def envelope_markdown(env: CompatibilityEnvelope, title: str = "Compatibility envelope") -> str:
    lines = [
        f"# {title}",
        "",
        f"`E(ε) = {{ (model, runtime, change) : RR ≤ {env.epsilon:.0%} }}` "
        f"— {len(env.in_envelope())} of {len(env.cells)} cells are inside the envelope. "
        "Cells show RR; `*` marks McNemar p < 0.05; `—` marks below-floor "
        f"(baseline solved < {env.floor:.0%}, verdict undefined).",
        "",
    ]
    header = ["model", "runtime"] + env.candidates
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for m in env.models:
        row = [m]
        cell0 = next((c for c in env.cells if c.model == m), None)
        row.append(cell0.runtime if cell0 else "?")
        for cand in env.candidates:
            c = next((x for x in env.cells if x.model == m and x.candidate == cand), None)
            if c is None:
                row.append("")
            elif c.verdict(env.epsilon, env.floor) == "below_floor":
                row.append("— (below floor)")
            else:
                star = "*" if c.significant else ""
                verdict = "PASS" if c.verdict(env.epsilon, env.floor) == "PASS" else "FAIL"
                row.append(f"{c.regression_rate:.0%}{star} ({verdict})")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Cell detail", ""]
    lines.append("| model | runtime | change | k | baseline | regressions | RR | McNemar p | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in sorted(env.cells, key=lambda x: (x.model, x.candidate)):
        lines.append(
            f"| {c.model} | {c.runtime} | {c.candidate} | {c.repetitions} | "
            f"{c.baseline_success}/{c.baseline_total} | {c.regressions} | "
            f"{c.regression_rate:.1%} | {c.mcnemar_p if c.mcnemar_p is not None else '—'} | "
            f"{c.verdict(env.epsilon, env.floor)} |"
        )
    return "\n".join(lines) + "\n"


def render_envelope_terminal(env: CompatibilityEnvelope, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title=f"Compatibility envelope (ε = {env.epsilon:.0%})", box=None)
    table.add_column("model")
    table.add_column("runtime", style="dim")
    for cand in env.candidates:
        table.add_column(cand, justify="center")
    for m in env.models:
        row = [m]
        cell0 = next((c for c in env.cells if c.model == m), None)
        row.append(cell0.runtime if cell0 else "?")
        for cand in env.candidates:
            c = next((x for x in env.cells if x.model == m and x.candidate == cand), None)
            if c is None:
                row.append("")
                continue
            v = c.verdict(env.epsilon, env.floor)
            star = "*" if c.significant else ""
            if v == "below_floor":
                row.append("[dim]—[/dim]")
            elif v == "PASS":
                row.append(f"[green]{c.regression_rate:.0%}{star}[/green]")
            else:
                row.append(f"[red]{c.regression_rate:.0%}{star}[/red]")
        table.add_row(*row)
    console.print(table)
    console.print(
        "[dim]RR per cell; * = McNemar p < 0.05; — = below competence floor "
        f"(baseline < {env.floor:.0%}); green = inside envelope[/dim]"
    )
