"""Paired regression metrics.

AgentABI never compares two aggregate accuracy numbers in isolation. Every
comparison is *paired*: the same task (and repetition) runs under baseline and
candidate conditions, and each pair falls into exactly one cell::

                 candidate
              pass      fail
    baseline ┌─────────┬─────────┤
    pass     │    a    │    b    │   b = regressions
    fail     │    c    │    d    │   c = improvements

- Regression Rate  RR = b / (a + b)
- Improvement Rate IR = c / (c + d)
- McNemar exact test on (b, c) answers "is the asymmetry real?"
"""

from __future__ import annotations

from pydantic import BaseModel

from agentabi.experiment.model import RunResult


class TaskPair(BaseModel):
    task_id: str
    repetition: int
    baseline: RunResult
    candidate: RunResult

    @property
    def outcome(self) -> str:
        if self.baseline.success and not self.candidate.success:
            return "regression"
        if not self.baseline.success and self.candidate.success:
            return "improvement"
        if self.baseline.success:
            return "stable_success"
        return "stable_failure"


def pair_runs(baseline: list[RunResult], candidate: list[RunResult]) -> list[TaskPair]:
    cand_index = {(r.task_id, r.repetition): r for r in candidate}
    pairs = []
    for b in baseline:
        c = cand_index.get((b.task_id, b.repetition))
        if c is not None:
            pairs.append(TaskPair(task_id=b.task_id, repetition=b.repetition, baseline=b, candidate=c))
    return pairs


class Confusion(BaseModel):
    stable_success: int = 0
    regression: int = 0
    improvement: int = 0
    stable_failure: int = 0

    @property
    def a(self) -> int:
        return self.stable_success

    @property
    def b(self) -> int:
        return self.regression

    @property
    def c(self) -> int:
        return self.improvement

    @property
    def d(self) -> int:
        return self.stable_failure

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d


def confusion(pairs: list[TaskPair]) -> Confusion:
    cm = Confusion()
    for p in pairs:
        setattr(cm, p.outcome, getattr(cm, p.outcome) + 1)
    return cm


def regression_rate(pairs: list[TaskPair]) -> float:
    cm = confusion(pairs)
    denom = cm.a + cm.b
    return cm.b / denom if denom else 0.0


def improvement_rate(pairs: list[TaskPair]) -> float:
    cm = confusion(pairs)
    denom = cm.c + cm.d
    return cm.c / denom if denom else 0.0


def success_rate(runs: list[RunResult]) -> float:
    return sum(1 for r in runs if r.success) / len(runs) if runs else 0.0


def regression_task_ids(pairs: list[TaskPair]) -> list[str]:
    return sorted({p.task_id for p in pairs if p.outcome == "regression"})
