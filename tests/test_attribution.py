"""ddmin over synthetic predicates."""

from __future__ import annotations

from agentabi.attribution.ddmin import ddmin


def _tagged(n: int) -> list[str]:
    return [f"m{i}" for i in range(n)]


async def test_ddmin_finds_single_culprit():
    delta = _tagged(6)

    async def test(subset):
        return "m3" in subset

    result = await ddmin(delta, test)
    assert result == ["m3"]


async def test_ddmin_finds_minimal_pair():
    delta = _tagged(6)

    async def test(subset):
        s = set(subset)
        return {"m1", "m4"} <= s

    result = await ddmin(delta, test)
    assert set(result) == {"m1", "m4"}


async def test_ddmin_returns_empty_when_not_reproducible():
    async def test(subset):
        return False

    assert await ddmin(_tagged(4), test) == []


async def test_ddmin_counts_predicate_evaluations_reasonably():
    calls = {"n": 0}
    delta = _tagged(8)

    async def test(subset):
        calls["n"] += 1
        return "m7" in subset

    result = await ddmin(delta, test)
    assert result == ["m7"]
    assert calls["n"] < 2 * len(delta) * 4  # roughly n log n, never 2^n
