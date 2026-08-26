"""Empirical repair verification.

A repair is accepted only if it recovers regressions **and** does not break
previously-passing tasks. This module runs both halves of that contract:

1. *recovery* — re-run the regression tasks under the repaired catalog;
   ``recovered_share`` is the NRS-style fraction of the candidate-vs-baseline
   gap closed by the repair.
2. *side effects* — re-run the full task set under the repaired catalog and
   count tasks that passed under the candidate but now fail (repairs can
   over-fire: quarantining a tool that some passing tasks legitimately use
   shows up here).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentabi.experiment.model import RunResult
from agentabi.experiment.runner import ExperimentHarness
from agentabi.metrics.regression import pair_runs, regression_task_ids, success_rate
from agentabi.overlay.mutations import MutationSpec
from agentabi.repair.repairs import RepairSpec


class RepairReport(BaseModel):
    repair: RepairSpec
    regression_tasks: list[str] = Field(default_factory=list)
    baseline_perf: float = 0.0
    candidate_perf: float = 0.0
    repaired_perf: float = 0.0
    recovered_share: float = 0.0
    side_effect_failures: list[str] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.recovered_share > 0 and not self.side_effect_failures


async def verify_repair(
    harness: ExperimentHarness,
    *,
    baseline: list[RunResult],
    candidate_spec: MutationSpec,
    candidate: list[RunResult],
    repair: RepairSpec,
    repetitions: int = 1,
    check_side_effects: bool = True,
) -> RepairReport:
    """Verify one repair proposal against real re-execution."""
    pairs = pair_runs(baseline, candidate)
    reg_ids = regression_task_ids(pairs)
    reg_tasks = [t for t in harness.fixture.tasks if t.id in reg_ids]

    baseline_perf = success_rate([r for r in baseline if r.task_id in reg_ids])
    candidate_perf = success_rate([r for r in candidate if r.task_id in reg_ids])

    from agentabi.repair.repairs import RepairKind, apply_repair

    repaired_spec = apply_repair(candidate_spec, repair)
    session_policy = None
    if repair.kind is RepairKind.disclosure:
        from agentabi.runtime.disclosure import DisclosurePolicy

        session_policy = DisclosurePolicy(hidden=[repair.target])
    repaired_reg = await harness.run_spec(
        repaired_spec,
        condition="counterfactual",
        tasks=reg_tasks,
        repetitions=repetitions,
        session_policy=session_policy,
    )
    repaired_perf = success_rate(repaired_reg) if repaired_reg else candidate_perf
    gap = baseline_perf - candidate_perf
    recovered = (repaired_perf - candidate_perf) / gap if gap > 0 else 0.0

    side_effects: list[str] = []
    if check_side_effects and reg_ids:
        passing_ids = {
            r.task_id for r in candidate if r.success and r.task_id not in set(reg_ids)
        }
        side_tasks = [t for t in harness.fixture.tasks if t.id in passing_ids]
        repaired_full = await harness.run_spec(
            repaired_spec,
            condition="counterfactual",
            tasks=side_tasks,
            repetitions=repetitions,
            session_policy=session_policy,
        )
        side_effects = sorted({r.task_id for r in repaired_full if not r.success})

    return RepairReport(
        repair=repair,
        regression_tasks=reg_ids,
        baseline_perf=baseline_perf,
        candidate_perf=candidate_perf,
        repaired_perf=repaired_perf,
        recovered_share=round(recovered, 4),
        side_effect_failures=side_effects,
    )


async def verify_repairs(
    harness: ExperimentHarness,
    *,
    baseline: list[RunResult],
    candidate_spec: MutationSpec,
    candidate: list[RunResult],
    repairs: list[RepairSpec] | None = None,
    repetitions: int = 1,
) -> list[RepairReport]:
    """Verify a menu of repairs; defaults to the deterministic menu."""
    from agentabi.repair.repairs import default_repairs_for

    if repairs is None:
        repairs = default_repairs_for(candidate_spec)
    reports = []
    for repair in repairs:
        reports.append(
            await verify_repair(
                harness,
                baseline=baseline,
                candidate_spec=candidate_spec,
                candidate=candidate,
                repair=repair,
                repetitions=repetitions,
            )
        )
    return sorted(reports, key=lambda r: (-r.recovered_share, len(r.side_effect_failures)))
