"""Tool displacement via event alignment.

For every regression pair, align the two tool-call sequences positionally and
find the first index where the tool names differ. That pair is the
*displacement edge*::

    baseline:   search_customer -> update_customer
    candidate:  lookup_customer -> (run ended: no_match)
    alignment:  search_customer <-> lookup_customer   (displacement edge)
                update_customer  <-> none             (downstream omission)

Tools the baseline ran *after* the divergence are **omitted actions**, not
displaced tools — a run that fails early never reaches them. Reporting them
as displacement edges (as an earlier prefix set-difference version did)
produced spurious edges like ``lookup_customer -> update_customer``; the
alignment semantics keeps the interference graph about *selection* changes.

Edge weight: N(candidate picks the new tool at the divergence | regression)
over N(baseline runs using the old tool successfully) — the share of the old
behavior's successful usage taken over by the new tool.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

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


class AlignmentOutcome(BaseModel):
    """What happened at the first divergence of one regression pair."""

    task_id: str
    old_tool: str | None = None  # baseline tool at the divergence
    new_tool: str | None = None  # candidate tool at the divergence
    omitted_after: list[str] = Field(default_factory=list)  # baseline-only, post-divergence
    spurious_after: list[str] = Field(default_factory=list)  # candidate-only, post-divergence


def align_run_pair(baseline: RunResult, candidate: RunResult) -> AlignmentOutcome:
    """Positional alignment up to the first tool-name divergence."""
    b_names = [c.name for c in baseline.tool_calls]
    c_names = [c.name for c in candidate.tool_calls]
    outcome = AlignmentOutcome(task_id=baseline.task_id)
    for i, (b, c) in enumerate(zip(b_names, c_names, strict=False)):
        if b != c:
            outcome.old_tool = b
            outcome.new_tool = c
            outcome.omitted_after = b_names[i + 1 :]
            outcome.spurious_after = c_names[i + 1 :]
            return outcome
    # one sequence is a prefix of the other: the divergence is an early stop
    outcome.omitted_after = b_names[len(c_names) :]
    outcome.spurious_after = c_names[len(b_names) :]
    return outcome


def alignment_outcomes(pairs: list[TaskPair]) -> list[AlignmentOutcome]:
    return [align_run_pair(p.baseline, p.candidate) for p in pairs if p.outcome == "regression"]


def displacement_edges(pairs: list[TaskPair]) -> list[DisplacementEdge]:
    """Interference edges from regression pairs (selection displacement only)."""
    counts: dict[tuple[str, str], int] = {}
    old_usage: dict[str, int] = {}

    for p in pairs:
        if not p.baseline.success:
            continue
        for tool in set(p.baseline.primary_tools):
            old_usage[tool] = old_usage.get(tool, 0) + 1

    for o in alignment_outcomes(pairs):
        if o.old_tool and o.new_tool and o.old_tool != o.new_tool:
            key = (o.new_tool, o.old_tool)
            counts[key] = counts.get(key, 0) + 1

    return [
        DisplacementEdge(
            new_tool=new,
            old_tool=old,
            count=n,
            old_tool_success_runs=old_usage.get(old, 0),
        )
        for (new, old), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


def omission_summary(pairs: list[TaskPair]) -> dict[str, int]:
    """Downstream actions the failing runs never reached, per tool."""
    omitted: dict[str, int] = {}
    for o in alignment_outcomes(pairs):
        for tool in o.omitted_after:
            omitted[tool] = omitted.get(tool, 0) + 1
    return dict(sorted(omitted.items(), key=lambda kv: -kv[1]))


def interference_summary(pairs: list[TaskPair]) -> list[str]:
    lines = [
        f"{e.new_tool} displaces {e.old_tool}: {e.count} run(s), "
        f"{e.weight:.0%} of successful {e.old_tool} usage"
        for e in displacement_edges(pairs)
    ]
    for tool, n in omission_summary(pairs).items():
        lines.append(f"{tool}: {n} omitted downstream action(s) after divergence")
    return lines


def run_success(run: RunResult) -> bool:  # pragma: no cover - re-export helper
    return run.success
