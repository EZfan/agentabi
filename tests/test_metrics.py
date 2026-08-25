"""Regression metrics, statistics, and displacement."""

from __future__ import annotations

from agentabi.experiment.model import AgentABITask, RunResult
from agentabi.metrics.displacement import displacement_edges
from agentabi.metrics.regression import (
    confusion,
    improvement_rate,
    pair_runs,
    regression_rate,
    regression_task_ids,
)
from agentabi.metrics.statistics import bootstrap_rr_ci, mcnemar_exact, mcnemar_p


def _run(task_id: str, success: bool, tools: list[str], condition: str = "baseline") -> RunResult:
    from agentabi.runtime.protocol import ToolCall

    return RunResult(
        task_id=task_id,
        condition=condition,
        success=success,
        tool_calls=[ToolCall(step=i + 1, name=n, arguments={}) for i, n in enumerate(tools)],
    )


def _pairs(spec: list[tuple[str, bool, bool, list[str], list[str]]]):
    """(task_id, baseline_ok, candidate_ok, baseline_tools, candidate_tools)"""
    base, cand = [], []
    for tid, b, c, bt, ct in spec:
        base.append(_run(tid, b, bt, "baseline"))
        cand.append(_run(tid, c, ct, "candidate"))
    return pair_runs(base, cand)


def test_confusion_counts():
    pairs = _pairs(
        [
            ("t1", True, True, ["a"], ["a"]),
            ("t2", True, False, ["a"], ["b"]),
            ("t3", False, True, ["a"], ["a"]),
            ("t4", False, False, ["a"], ["a"]),
        ]
    )
    cm = confusion(pairs)
    assert (cm.a, cm.b, cm.c, cm.d) == (1, 1, 1, 1)
    assert regression_rate(pairs) == 0.5
    assert improvement_rate(pairs) == 0.5
    assert regression_task_ids(pairs) == ["t2"]


def test_regression_rate_conditions_on_baseline_successes():
    pairs = _pairs(
        [
            ("t1", True, True, ["a"], ["a"]),
            ("t2", True, True, ["a"], ["a"]),
            ("t3", True, False, ["a"], ["b"]),
            ("t4", False, False, ["a"], ["a"]),  # stable failure: excluded from RR
            ("t5", False, True, ["a"], ["a"]),  # improvement: excluded from RR
        ]
    )
    assert regression_rate(pairs) == 1 / 3


def test_pair_runs_matches_by_task_and_repetition():
    b = _run("t1", True, ["a"], "baseline")
    b.repetition = 1
    c = _run("t1", True, ["a"], "candidate")
    c.repetition = 1
    assert len(pair_runs([b], [c])) == 1
    assert len(pair_runs([b], [])) == 0


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    # b=9, c=2 -> n=11, k=2: 2 * (C(11,0)+C(11,1)+C(11,2)) / 2**11
    expected = 2 * (1 + 11 + 55) / 2048
    assert abs(mcnemar_exact(9, 2) - expected) < 1e-12
    assert mcnemar_exact(10, 0) == 2 / 1024


def test_mcnemar_p_on_pairs():
    pairs = _pairs(
        [
            ("t1", True, False, ["a"], ["b"]),
            ("t2", True, False, ["a"], ["b"]),
            ("t3", True, False, ["a"], ["b"]),
            ("t4", False, True, ["a"], ["a"]),
        ]
    )
    p = mcnemar_p(pairs)
    assert p == 2 * (1 + 4) / 16  # b=3, c=1


def test_bootstrap_ci_brackets_point_estimate():
    spec = [(f"t{i}", True, i % 4 == 0, ["a"], ["a" if i % 4 else "b"]) for i in range(40)]
    pairs = _pairs(spec)
    lo, hi = bootstrap_rr_ci(pairs, n_boot=500, seed=42)
    assert lo <= regression_rate(pairs) <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_displacement_edges_from_regressions():
    pairs = _pairs(
        [
            ("t1", True, False, ["search_customer", "update"], ["lookup_customer", "update"]),
            ("t2", True, False, ["search_customer", "update"], ["lookup_customer", "update"]),
            ("t3", True, True, ["search_customer"], ["search_customer"]),
            ("t4", False, True, ["get_customer"], ["get_customer"]),
        ]
    )
    edges = displacement_edges(pairs)
    assert len(edges) == 1
    e = edges[0]
    assert (e.new_tool, e.old_tool) == ("lookup_customer", "search_customer")
    # 3 successful baseline runs used search_customer; 2 were displaced
    assert e.old_tool_success_runs == 3
    assert e.count == 2
    assert abs(e.weight - 2 / 3) < 1e-9


def test_task_payload_roundtrip():
    task = AgentABITask(id="x", prompt="do it", payload={"expected": {"c1": {"phone": "1"}}})
    again = AgentABITask.model_validate_json(task.model_dump_json())
    assert again.payload == task.payload
