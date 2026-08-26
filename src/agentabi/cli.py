"""AgentABI command line interface."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console

from agentabi.attribution.ablation import attribute_regressions
from agentabi.attribution.ddmin import ddmin_regressions
from agentabi.catalog.capture import capture_catalog
from agentabi.catalog.diff import diff_catalogs
from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import (
    alias_candidate,
    crm_harness,
    description_drift_candidate,
    param_hide_candidate,
    pure_alias_candidate,
    removal_candidate,
)
from agentabi.metrics.regression import regression_rate
from agentabi.overlay.mutations import MutationSpec
from agentabi.report.markdown import render_markdown
from agentabi.report.terminal import render_report

app = typer.Typer(
    name="agentabi",
    help="Behavioral compatibility testing for evolving agent toolchains.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

CANDIDATES = {
    "pure-alias": pure_alias_candidate,
    "alias": alias_candidate,
    "param-hide": param_hide_candidate,
    "removal": removal_candidate,
    "description-drift": description_drift_candidate,
}


async def _run_demo(
    candidate_name: str, max_regression_rate: float, with_ddmin: bool, with_repair: bool
):
    harness = crm_harness()
    candidate_spec = CANDIDATES[candidate_name]()

    baseline_spec = MutationSpec(label="baseline")
    baseline = await harness.run_spec(baseline_spec, condition=Condition.baseline)
    candidate = await harness.run_spec(candidate_spec, condition=Condition.candidate)

    baseline_catalog = await capture_catalog(
        harness.fixture.backend_factory(), label="baseline"
    )
    candidate_backend = harness.fixture.backend_factory()
    from agentabi.overlay.server import build_overlay

    candidate_catalog = await capture_catalog(
        await build_overlay(candidate_backend, candidate_spec), label=candidate_spec.label
    )
    changes = diff_catalogs(baseline_catalog, candidate_catalog)

    attribution = None
    repair_reports = None
    from agentabi.metrics.regression import pair_runs

    pairs = pair_runs(baseline, candidate)
    if any(p.outcome == "regression" for p in pairs):
        attribution = await attribute_regressions(
            harness,
            baseline=baseline,
            candidate_spec=candidate_spec,
            candidate=candidate,
        )
        if with_ddmin and len(candidate_spec.mutations) > 1:
            minimal = await ddmin_regressions(
                harness,
                baseline=baseline,
                candidate_spec=candidate_spec,
                candidate=candidate,
            )
            console.print(
                f"[dim]ddmin: 1-minimal reproducing subset = "
                f"{[f'{m.kind.value}:{m.name or m.target or m.source}' for m in minimal]}[/dim]"
            )
        if with_repair:
            from agentabi.repair.verify import verify_repairs

            repair_reports = await verify_repairs(
                harness,
                baseline=baseline,
                candidate_spec=candidate_spec,
                candidate=candidate,
            )

    return changes, pairs, attribution, baseline, candidate, candidate_spec, repair_reports


@app.command()
def demo(
    candidate: str = typer.Option(
        "alias", help="Candidate scenario: " + ", ".join(CANDIDATES)
    ),
    max_regression_rate: float = typer.Option(0.02, help="Compatibility gate threshold"),
    ddmin: bool = typer.Option(False, help="Also run delta debugging attribution"),
    repair: bool = typer.Option(False, help="Also verify deterministic repairs"),
    strict: bool = typer.Option(
        False, help="Exit non-zero when the compatibility gate fails (for CI)"
    ),
    markdown: Path | None = typer.Option(
        None, help="Write a markdown report to this path"
    ),
    html_out: Path | None = typer.Option(
        None, "--html", help="Write a self-contained HTML report (interference graph)"
    ),
):
    """Run the built-in CRM demo end-to-end (no API key required)."""
    if candidate not in CANDIDATES:
        typer.secho(f"unknown candidate '{candidate}'", fg="red", err=True)
        raise typer.Exit(2)
    changes, pairs, attribution, baseline, cand, cand_spec, repair_reports = asyncio.run(
        _run_demo(candidate, max_regression_rate, ddmin, repair)
    )
    render_report(
        changes=changes,
        pairs=pairs,
        attribution=attribution,
        baseline_runs=baseline,
        candidate_runs=cand,
        max_regression_rate=max_regression_rate,
        repair_reports=repair_reports,
    )
    if markdown:
        md = render_markdown(
            title=f"CRM demo / {cand_spec.label}",
            changes=changes,
            pairs=pairs,
            attribution=attribution,
            max_regression_rate=max_regression_rate,
        )
        markdown.write_text(md)
        console.print(f"[dim]markdown report written to {markdown}[/dim]")
    if html_out:
        from agentabi.report.html import render_html_report

        html_out.write_text(
            render_html_report(
                title=f"CRM demo / {cand_spec.label}",
                changes=changes,
                pairs=pairs,
                attribution=attribution,
                repair_reports=repair_reports,
                max_regression_rate=max_regression_rate,
            )
        )
        console.print(f"[dim]html report written to {html_out}[/dim]")
    if strict and regression_rate(pairs) > max_regression_rate:
        raise typer.Exit(1)


@app.command()
def envelope(
    results_dir: Path = typer.Option(
        ..., help="Directory of week1 result JSONs (experiments/results)"
    ),
    epsilon: float = typer.Option(0.05, help="Envelope threshold: max allowed RR"),
    floor: float = typer.Option(0.5, help="Baseline competence floor"),
    markdown: Path | None = typer.Option(None, help="Write markdown envelope here"),
    csv_out: Path | None = typer.Option(None, "--csv", help="Write flat CSV envelope here"),
):
    """Aggregate paired-experiment results into the compatibility envelope."""
    from agentabi.envelope.model import build_envelope
    from agentabi.envelope.render import envelope_markdown, render_envelope_terminal

    env = build_envelope(results_dir, epsilon=epsilon, floor=floor)
    if not env.cells:
        typer.secho(f"no result JSONs found in {results_dir}", fg="red", err=True)
        raise typer.Exit(2)
    render_envelope_terminal(env)
    if markdown:
        markdown.write_text(envelope_markdown(env))
        console.print(f"[dim]markdown envelope written to {markdown}[/dim]")
    if csv_out:
        csv_out.write_text(env.to_csv())
        console.print(f"[dim]csv envelope written to {csv_out}[/dim]")


@app.command()
def capture(
    url: str | None = typer.Option(None, help="MCP server URL (http/https)"),
    fixture: str | None = typer.Option(None, help="Built-in fixture: crm"),
    out: Path | None = typer.Option(None, help="Write catalog JSON here"),
    label: str = typer.Option("captured", help="Catalog label"),
):
    """Capture a tool catalog from a live MCP server or fixture."""

    async def _capture() -> None:
        if fixture == "crm":
            from agentabi.fixtures.crm import _fresh_db, build_crm_server

            backend = build_crm_server(_fresh_db())
        elif url:
            backend = url
        else:
            typer.secho("provide --url or --fixture crm", fg="red", err=True)
            raise typer.Exit(2)
        catalog = await capture_catalog(backend, label=label)
        text = catalog.model_dump_json(indent=2)
        if out:
            out.write_text(text)
            console.print(f"[dim]catalog written to {out}[/dim]")
        else:
            console.print_json(text)

    asyncio.run(_capture())


@app.command()
def check(
    baseline: Path = typer.Option(..., help="Baseline catalog JSON (from `capture`)"),
    url: str | None = typer.Option(None, help="Candidate MCP server URL"),
    fixture: str | None = typer.Option(None, help="Built-in fixture: crm"),
    mutations: Path | None = typer.Option(
        None, help="MutationSpec JSON applied on top of the candidate backend"
    ),
):
    """Structural compatibility check: diff a candidate catalog against a baseline."""

    async def _check() -> None:
        from agentabi.catalog.model import Catalog

        base_catalog = Catalog.model_validate_json(baseline.read_text())
        if fixture == "crm":
            from agentabi.fixtures.crm import _fresh_db, build_crm_server

            backend = build_crm_server(_fresh_db())
        elif url:
            backend = url
        else:
            typer.secho("provide --url or --fixture crm", fg="red", err=True)
            raise typer.Exit(2)
        if mutations:
            spec = MutationSpec.model_validate_json(mutations.read_text())
            from agentabi.overlay.server import build_overlay

            backend = await build_overlay(backend, spec)
        cand_catalog = await capture_catalog(backend, label="candidate")
        changes = diff_catalogs(base_catalog, cand_catalog)
        if changes.is_empty:
            console.print("[green]PASS[/green] — no structural changes")
        else:
            console.print("[yellow]Structural changes detected:[/yellow]")
            for line in changes.summary_lines():
                console.print(f"  {line}")
            console.print(
                "\n[dim]structural changes are necessary but not sufficient: "
                "run `agentabi demo` or the Python API for behavioral testing.[/dim]"
            )

    asyncio.run(_check())


@app.command()
def version():
    """Print version."""
    from agentabi import __version__

    console.print(__version__)


if __name__ == "__main__":
    app()
