"""End-to-end: the CRM fixture reproduces non-monotonic tool-space evolution."""

from __future__ import annotations

import pytest

from agentabi.attribution.ablation import attribute_regressions
from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import (
    alias_candidate,
    crm_harness,
    description_drift_candidate,
    param_hide_candidate,
    removal_candidate,
)
from agentabi.metrics.displacement import displacement_edges
from agentabi.metrics.regression import (
    confusion,
    pair_runs,
    regression_rate,
    regression_task_ids,
)
from agentabi.metrics.statistics import mcnemar_p
from agentabi.overlay.mutations import MutationSpec


@pytest.fixture
def harness():
    return crm_harness()


async def test_baseline_is_all_pass(harness):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    assert len(baseline) == 12
    assert all(r.success for r in baseline)


async def test_alias_candidate_regressions_are_non_monotonic(harness):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(alias_candidate(), condition=Condition.candidate)

    pairs = pair_runs(baseline, candidate)
    cm = confusion(pairs)
    assert cm.regression == 6  # exactly the email-filter tasks
    assert cm.improvement == 0
    assert cm.stable_success == 6
    assert regression_rate(pairs) == pytest.approx(6 / 12)

    # the backend is unchanged: every failure routes through the alias
    for r in candidate:
        if not r.success:
            assert [c.name for c in r.tool_calls][:1] == ["lookup_customer"]
            assert r.failure_reason == "no_match"

    edges = displacement_edges(pairs)
    assert edges and edges[0].new_tool == "lookup_customer"
    assert edges[0].old_tool == "search_customer"
    assert mcnemar_p(pairs) < 0.05


async def test_alias_counterfactual_recovers_everything(harness):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(alias_candidate(), condition=Condition.candidate)

    report = await attribute_regressions(
        harness, baseline=baseline, candidate_spec=alias_candidate(), candidate=candidate
    )
    assert report.regression_tasks == regression_task_ids(pair_runs(baseline, candidate))
    # perf on the regression-task subset: baseline solved them all, candidate none
    assert report.baseline_perf == pytest.approx(1.0)
    assert report.candidate_perf == pytest.approx(0.0)
    culprit = report.primary_culprit
    assert culprit is not None
    assert culprit.mutation.kind.value == "alias_addition"
    assert culprit.counterfactual_perf == pytest.approx(1.0)
    assert culprit.nrs == pytest.approx(1.0)  # full recovery


async def test_param_hide_candidate_regresses_email_tasks(harness):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(param_hide_candidate(), condition=Condition.candidate)
    pairs = pair_runs(baseline, candidate)
    assert confusion(pairs).regression == 6


async def test_removal_candidate_regresses_all_search_tasks(harness):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(removal_candidate(), condition=Condition.candidate)
    pairs = pair_runs(baseline, candidate)
    cm = confusion(pairs)
    # all tasks that need search fail: 6 email + 3 name
    assert cm.regression == 9
    assert cm.stable_success == 3


async def test_description_drift_is_behavior_preserving_for_scripted_resolver(harness):
    """Documented limitation: the scripted resolver keys on lexical surface form,
    so an innocuous description rewrite does not change its selections. Real
    description-drift experiments need an LLM runner."""
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(
        description_drift_candidate(), condition=Condition.candidate
    )
    pairs = pair_runs(baseline, candidate)
    assert regression_rate(pairs) == 0.0
