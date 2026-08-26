"""Research hardening: factorial alias, task-level stats, alignment, sham control."""

from __future__ import annotations

import pytest

from agentabi.attribution.ablation import attribute_regressions
from agentabi.experiment.model import Condition, RunResult
from agentabi.fixtures.crm import alias_candidate, crm_harness, pure_alias_candidate
from agentabi.metrics.displacement import align_run_pair, displacement_edges, omission_summary
from agentabi.metrics.regression import pair_runs
from agentabi.metrics.statistics import (
    mcnemar_task_level,
    paired_permutation_test,
    task_confusion,
    task_level_outcomes,
)
from agentabi.overlay.mutations import MutationSpec
from agentabi.runtime.protocol import ToolCall

# ---------- factorial: pure alias vs alias+param-hide ----------


async def test_pure_alias_has_zero_regressions_for_scripted_runner():
    """The scripted resolver is attracted to the alias, but the pure alias
    keeps the full parameter surface — selection flips, capability does not.
    Documenting RR = 0 here makes the confound in the composite candidate
    explicit: the harness regression needs alias x schema together."""
    harness = crm_harness()
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(pure_alias_candidate(), condition=Condition.candidate)
    pairs = pair_runs(baseline, candidate)
    assert all(p.outcome != "regression" for p in pairs)


async def test_composite_alias_still_regresses_for_scripted_runner():
    harness = crm_harness()
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(alias_candidate(), condition=Condition.candidate)
    pairs = pair_runs(baseline, candidate)
    assert any(p.outcome == "regression" for p in pairs)


# ---------- task-level statistics ----------


def _runs(tid: str, outcomes: list[bool], condition: str) -> list[RunResult]:
    return [
        RunResult(task_id=tid, condition=condition, repetition=i, success=ok)
        for i, ok in enumerate(outcomes)
    ]


def test_task_level_outcomes_majority_with_failure_tiebreak():
    runs = _runs("t1", [True, True, False], "baseline") + _runs("t2", [True, False], "candidate")
    outcomes = task_level_outcomes(runs)
    assert outcomes["t1"] is True
    assert outcomes["t2"] is False  # tie -> failure


def test_task_confusion_counts_tasks_not_repetitions():
    # 3 tasks x 3 reps; pseudoreplication would treat 9 pairs as independent
    baseline, candidate = [], []
    for tid, b, c in [("a", [1, 1, 1], [0, 0, 0]),   # regression
                      ("d", [1, 1, 1], [1, 0, 0]),   # regression (majority)
                      ("e", [0, 0, 1], [0, 0, 0])]:  # stable failure
        baseline += _runs(tid, [bool(x) for x in b], "baseline")
        candidate += _runs(tid, [bool(x) for x in c], "candidate")
    cm = task_confusion(baseline, candidate)
    assert (cm.stable_success, cm.regression, cm.improvement, cm.stable_failure) == (0, 2, 0, 1)
    # exact McNemar over 2 discordant tasks: p = 2 * (1/4) = 0.5
    assert mcnemar_task_level(baseline, candidate) == pytest.approx(0.5)


def test_permutation_test_detects_consistent_regression():
    baseline, candidate = [], []
    for i in range(10):
        baseline += _runs(f"t{i}", [True] * 3, "baseline")
        candidate += _runs(f"t{i}", [False] * 3, "candidate")
    # exact p = 2/1024 ~ 0.002; Monte Carlo estimate must land clearly significant
    assert paired_permutation_test(baseline, candidate, n_perm=2000) < 0.01


def test_permutation_test_null_when_half_improve_half_regress():
    baseline, candidate = [], []
    for i in range(10):
        b, c = ([True] * 3, [False] * 3) if i % 2 == 0 else ([False] * 3, [True] * 3)
        baseline += _runs(f"t{i}", b, "baseline")
        candidate += _runs(f"t{i}", c, "candidate")
    p = paired_permutation_test(baseline, candidate, n_perm=5000)
    assert p > 0.9


# ---------- alignment-based interference ----------


def _run_with_tools(tid: str, tools: list[str], ok: bool, condition: str) -> RunResult:
    return RunResult(
        task_id=tid, condition=condition, success=ok,
        tool_calls=[ToolCall(step=i + 1, name=t, arguments={}) for i, t in enumerate(tools)],
    )


def test_alignment_separates_displacement_from_omission():
    b = _run_with_tools("t", ["search_customer", "update_customer"], True, "baseline")
    c = _run_with_tools("t", ["lookup_customer"], False, "candidate")
    outcome = align_run_pair(b, c)
    assert (outcome.old_tool, outcome.new_tool) == ("search_customer", "lookup_customer")
    assert outcome.omitted_after == ["update_customer"]  # downstream, not displaced

    from agentabi.metrics.regression import TaskPair

    pairs = [TaskPair(task_id="t", repetition=0, baseline=b, candidate=c)]
    edges = displacement_edges(pairs)
    assert [(e.new_tool, e.old_tool) for e in edges] == [("lookup_customer", "search_customer")]
    assert omission_summary(pairs) == {"update_customer": 1}


def test_alignment_prefix_termination_has_no_displacement_edge():
    b = _run_with_tools("t", ["search_customer", "update_customer"], True, "baseline")
    c = _run_with_tools("t", ["search_customer"], False, "candidate")  # ended early
    outcome = align_run_pair(b, c)
    assert outcome.old_tool is None and outcome.new_tool is None
    assert outcome.omitted_after == ["update_customer"]


# ---------- sham-controlled attribution ----------


async def test_sham_control_coincides_for_deterministic_runner():
    harness = crm_harness()
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(alias_candidate(), condition=Condition.candidate)
    report = await attribute_regressions(
        harness, baseline=baseline, candidate_spec=alias_candidate(), candidate=candidate,
        sham=True,
    )
    assert report.sham_perf is not None
    # deterministic harness: replaying the candidate reproduces its perf exactly
    assert report.sham_perf == pytest.approx(report.candidate_perf)
    r = report.recoveries[0]
    assert r.nrs_sham == pytest.approx(r.nrs)
