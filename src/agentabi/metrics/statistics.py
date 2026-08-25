"""Statistics for paired binary outcomes.

Implemented with the standard library only (exact binomial + bootstrap), so the
core package has no scipy dependency.
"""

from __future__ import annotations

import math
import random

from agentabi.metrics.regression import TaskPair, confusion, regression_rate


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value over the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_p(pairs: list[TaskPair]) -> float:
    cm = confusion(pairs)
    return mcnemar_exact(cm.b, cm.c)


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
