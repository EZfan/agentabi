"""Tool displacement: which new behavior took over which old behavior.

For every regression pair we find the first step where the two trajectories
diverge, and compare tool sets over the prefix up to that step::

    gained = tools(candidate prefix) - tools(baseline prefix)
    lost   = tools(baseline prefix) - tools(candidate prefix)

counting an edge ``gained -> lost``. Tools that merely never ran *after* the
failure point are not counted as displaced — only selection changes at the
divergence point are. Normalizing by the number of successful baseline runs
that used ``lost`` gives the *share of the old behavior's successful usage
that was displaced by the new tool* — the edge weight of the interference
graph.
"""

from __future__ import annotations

from pydantic import BaseModel

from agentabi.experiment.model import RunResult
from agentabi.metrics.regression import TaskPair


class DisplacementEdge(BaseModel):
    new_tool: str
    old_tool: str
    count: int
    old_tool_success_runs: int

    @property
    def weight(self) -> float:
        return self.count / self.old_tool_success_runs if self.old_tool_success_runs else 0.0


def _divergence_prefix_names(run: RunResult, other: RunResult) -> list[str]:
    """Tool names up to and including the first call where the runs differ."""
    names = [c.name for c in run.tool_calls]
    other_names = [c.name for c in other.tool_calls]
    for i, (a, b) in enumerate(zip(names, other_names, strict=False)):
        if a != b:
            return names[: i + 1]
    return names[: len(other_names)]


def displacement_edges(pairs: list[TaskPair]) -> list[DisplacementEdge]:
    """Compute interference edges from regression pairs only."""
    counts: dict[tuple[str, str], int] = {}
    old_usage: dict[str, int] = {}

    for p in pairs:
        if not p.baseline.success:
            continue
        for tool in set(p.baseline.primary_tools):
            old_usage[tool] = old_usage.get(tool, 0) + 1

    for p in pairs:
        if p.outcome != "regression":
            continue
        base_tools = set(_divergence_prefix_names(p.baseline, p.candidate))
        cand_tools = set(_divergence_prefix_names(p.candidate, p.baseline))
        for gained in sorted(cand_tools - base_tools):
            for lost in sorted(base_tools - cand_tools):
                counts[(gained, lost)] = counts.get((gained, lost), 0) + 1

    edges = [
        DisplacementEdge(
            new_tool=gained,
            old_tool=lost,
            count=n,
            old_tool_success_runs=old_usage.get(lost, 0),
        )
        for (gained, lost), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    return edges


def interference_summary(pairs: list[TaskPair]) -> list[str]:
    edges = displacement_edges(pairs)
    return [
        f"{e.new_tool} displaces {e.old_tool}: {e.count} run(s), "
        f"{e.weight:.0%} of successful {e.old_tool} usage"
        for e in edges
    ]


def run_success(run: RunResult) -> bool:  # pragma: no cover - re-export helper
    return run.success
