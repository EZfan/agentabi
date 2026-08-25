"""Counterfactual regression attribution.

Given a candidate catalog that regresses against a baseline, ablation re-runs
*only the regression tasks* under ``candidate minus one change`` at a time::

    Recovery(delta) = Perf(C1 - delta) - Perf(C1)
    NRS(delta)      = Recovery(delta) / (Perf(C0) - Perf(C1))

NRS (normalized recovery score) reads as "the fraction of the observed
regression recovered by reverting this single change".

Honesty note: this is *experimental attribution* under the paired protocol,
not a statistical identification of causality — LLM rollouts are stochastic
unless temperature and seeds are pinned, and even then API-level determinism
is not guaranteed. AgentABI reports recovery scores, not causal proofs.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentabi.experiment.model import RunResult
from agentabi.experiment.runner import ExperimentHarness
from agentabi.metrics.regression import pair_runs, regression_task_ids, success_rate
from agentabi.overlay.mutations import MutationSpec, ToolMutation


class MutationRecovery(BaseModel):
    mutation: ToolMutation
    recovery: float
    nrs: float
    candidate_perf: float
    counterfactual_perf: float
    baseline_perf: float


class AttributionReport(BaseModel):
    spec_label: str = ""
    regression_tasks: list[str] = Field(default_factory=list)
    baseline_perf: float = 0.0
    candidate_perf: float = 0.0
    recoveries: list[MutationRecovery] = Field(default_factory=list)

    @property
    def ranked(self) -> list[MutationRecovery]:
        return sorted(self.recoveries, key=lambda r: -r.nrs)

    @property
    def primary_culprit(self) -> MutationRecovery | None:
        ranked = self.ranked
        return ranked[0] if ranked and ranked[0].nrs > 0 else None


async def attribute_regressions(
    harness: ExperimentHarness,
    *,
    baseline: list[RunResult],
    candidate_spec: MutationSpec,
    candidate: list[RunResult],
    repetitions: int = 1,
) -> AttributionReport:
    """Single-change ablation over every mutation in the candidate spec."""
    pairs = pair_runs(baseline, candidate)
    reg_ids = regression_task_ids(pairs)
    reg_tasks = [t for t in harness.fixture.tasks if t.id in reg_ids]

    report = AttributionReport(
        spec_label=candidate_spec.label,
        regression_tasks=reg_ids,
        baseline_perf=success_rate([r for r in baseline if r.task_id in reg_ids]),
        candidate_perf=success_rate([r for r in candidate if r.task_id in reg_ids]),
    )

    gap = report.baseline_perf - report.candidate_perf
    for m in candidate_spec.mutations:
        cf_spec = candidate_spec.without(m)
        cf_runs = await harness.run_spec(
            cf_spec,
            condition="counterfactual",
            tasks=reg_tasks,
            repetitions=repetitions,
        )
        cf_perf = success_rate(cf_runs) if cf_runs else report.candidate_perf
        recovery = cf_perf - report.candidate_perf
        nrs = (recovery / gap) if gap > 0 else 0.0
        report.recoveries.append(
            MutationRecovery(
                mutation=m,
                recovery=recovery,
                nrs=round(nrs, 4),
                candidate_perf=report.candidate_perf,
                counterfactual_perf=cf_perf,
                baseline_perf=report.baseline_perf,
            )
        )
    return report
