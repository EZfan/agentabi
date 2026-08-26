"""Statistics for paired binary outcomes.

**Experimental unit is the task.** With repetitions, repeated trials of the
same task are within-task measurements, not independent observations —
treating them as independent (pseudoreplication) inflates significance. All
inferential statistics here therefore operate on task-level summaries:

- a task's outcome under a condition is the *majority* over its repetitions
  (deterministic tie-break: not-success) — this is what the confusion table
  and McNemar test consume
- the permutation test works on the task-level success-rate differences
  ``d_i = p_i^(1) - p_i^(0)`` (means over repetitions), sign-flipping

Replication-level rates (``metrics.regression``) remain available as
*descriptive* statistics but must not be used for significance.
"""

from __future__ import annotations

import math
import random

from agentabi.experiment.model import RunResult
from agentabi.metrics.regression import TaskPair, confusion, regression_rate


def task_level_outcomes(runs: list[RunResult]) -> dict[str, bool]:
    """Majority outcome per task (ties count as failure)."""
    by_task: dict[str, list[bool]] = {}
    for r in runs:
        by_task.setdefault(r.task_id, []).append(r.success)
    return {
        tid: sum(outcomes) * 2 > len(outcomes) for tid, outcomes in by_task.items()
    }


def task_confusion(baseline: list[RunResult], candidate: list[RunResult]):
    """Confusion counts over tasks (majority outcome per task)."""
    b = task_level_outcomes(baseline)
    c = task_level_outcomes(candidate)
    a = r = i = f = 0
    for tid in sorted(set(b) & set(c)):
        if b[tid] and c[tid]:
            a += 1
        elif b[tid] and not c[tid]:
            r += 1
        elif not b[tid] and c[tid]:
            i += 1
        else:
            f += 1
    from agentabi.metrics.regression import Confusion

    return Confusion(stable_success=a, regression=r, improvement=i, stable_failure=f)


def task_level_success_rates(
    baseline: list[RunResult], candidate: list[RunResult]
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-task success probabilities (mean over repetitions)."""
    def rates(runs: list[RunResult]) -> dict[str, float]:
        by_task: dict[str, list[bool]] = {}
        for r in runs:
            by_task.setdefault(r.task_id, []).append(r.success)
        return {tid: sum(v) / len(v) for tid, v in by_task.items()}

    return rates(baseline), rates(candidate)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value over the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_task_level(baseline: list[RunResult], candidate: list[RunResult]) -> float:
    """Exact McNemar over task-level (majority) outcomes — the inferential test."""
    cm = task_confusion(baseline, candidate)
    return mcnemar_exact(cm.b, cm.c)


def mcnemar_p(pairs: list[TaskPair]) -> float:
    """Deprecated: repetition-level McNemar (pseudoreplication when k > 1).

    Kept for backwards compatibility of descriptive reports; use
    :func:`mcnemar_task_level` for inference.
    """
    cm = confusion(pairs)
    return mcnemar_exact(cm.b, cm.c)


def paired_permutation_test(
    baseline: list[RunResult],
    candidate: list[RunResult],
    *,
    n_perm: int = 20000,
    seed: int = 0,
) -> float:
    """Two-sided sign-flip permutation test on task-level rate differences.

    H0: the per-task difference d_i is symmetric about zero. Exact under the
    null that condition labels are exchangeable within a task.
    """
    p0, p1 = task_level_success_rates(baseline, candidate)
    diffs = [p1[tid] - p0[tid] for tid in sorted(set(p0) & set(p1))]
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        flipped = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(flipped) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def bootstrap_rr_ci(
    pairs: list[TaskPair],
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the regression rate, resampling tasks.

    Resampling is clustered by task id so repeated measurements of the same
    task stay together.
    """
    if not pairs:
        return (0.0, 0.0)
    by_task: dict[str, list[TaskPair]] = {}
    for p in pairs:
        by_task.setdefault(p.task_id, []).append(p)
    task_ids = sorted(by_task)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [
            p for _tid in (rng.choice(task_ids) for _ in range(len(task_ids))) for p in by_task[_tid]
        ]
        stats.append(regression_rate(sample))
    stats.sort()
    alpha = 1.0 - confidence
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)
