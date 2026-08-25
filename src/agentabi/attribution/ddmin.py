"""Delta debugging over mutation sets.

Classic ddmin (Zeller): find a 1-minimal subset of the candidate's changes
that still reproduces the regression. The predicate runs real counterfactual
experiments, so each call is expensive; ddmin keeps the number of predicate
evaluations near O(n log n) instead of 2^n.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from agentabi.experiment.model import RunResult
from agentabi.experiment.runner import ExperimentHarness
from agentabi.metrics.regression import pair_runs, regression_task_ids, success_rate
from agentabi.overlay.mutations import MutationSpec, ToolMutation

# Predicate: given a mutation subset, does the regression still reproduce?
# (True = regression present, i.e. keep minimizing this subset)
Predicate = Callable[[list[ToolMutation]], Awaitable[bool]]


async def ddmin(delta: Sequence[ToolMutation], test: Predicate) -> list[ToolMutation]:
    """Return a 1-minimal subset of `delta` for which `test` still holds."""
    delta = list(delta)
    if not await test(delta):
        return []  # regression not reproducible even with all changes
    n = 2
    while len(delta) >= 2:
        chunks = _split(delta, n)
        reduced = False
        for chunk in chunks:
            if await test(chunk):
                delta = chunk
                n = 2
                reduced = True
                break
        if reduced:
            continue
        for i in range(len(chunks)):
            complement = [m for j, c in enumerate(chunks) if j != i for m in c]
            if complement and await test(complement):
                delta = complement
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue
        if n >= len(delta):
            return delta
        n = min(len(delta), 2 * n)
    return delta


def _split(delta: list[ToolMutation], n: int) -> list[list[ToolMutation]]:
    size = len(delta) / n
    chunks = []
    for i in range(n):
        lo, hi = int(i * size), int((i + 1) * size)
        if lo < hi or i == 0:
            chunks.append(delta[lo:hi] if lo < hi else [])
    return [c for c in chunks if c]


async def ddmin_regressions(
    harness: ExperimentHarness,
    *,
    baseline: list[RunResult],
    candidate_spec: MutationSpec,
    candidate: list[RunResult],
    epsilon: float = 0.05,
    repetitions: int = 1,
) -> list[ToolMutation]:
    """ddmin over a candidate spec, using real experiments as the predicate.

    The regression "persists" for a mutation subset S when running the spec
    restricted to S keeps the success rate on regression tasks at least
    `epsilon` below the baseline rate.
    """
    pairs = pair_runs(baseline, candidate)
    reg_ids = regression_task_ids(pairs)
    reg_tasks = [t for t in harness.fixture.tasks if t.id in reg_ids]
    baseline_perf = success_rate([r for r in baseline if r.task_id in reg_ids])

    async def test(subset: list[ToolMutation]) -> bool:
        spec = MutationSpec(label=f"{candidate_spec.label}#ddmin", mutations=subset)
        runs = await harness.run_spec(
            spec, condition="counterfactual", tasks=reg_tasks, repetitions=repetitions
        )
        perf = success_rate(runs) if runs else 1.0
        return (baseline_perf - perf) >= epsilon

    return await ddmin(candidate_spec.mutations, test)
