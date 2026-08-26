"""Repair operators and their empirical verification."""

from __future__ import annotations

import pytest
from fastmcp import Client

from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import alias_candidate, crm_harness
from agentabi.overlay.mutations import MutationSpec, ToolMutation
from agentabi.overlay.server import build_overlay
from agentabi.repair.repairs import (
    RepairSpec,
    apply_repair,
    default_repairs_for,
)
from agentabi.repair.verify import verify_repair, verify_repairs
from conftest import build_tiny_backend

# ---------- apply_repair: spec-level semantics ----------


def test_quarantine_alias_removes_the_alias_mutation():
    spec = alias_candidate()
    repaired = apply_repair(spec, RepairSpec(kind="quarantine", target="lookup_customer"))
    assert repaired.mutations == []
    assert "quarantine:lookup_customer" in repaired.label


def test_quarantine_backend_tool_appends_removal():
    spec = MutationSpec(label="c", mutations=[ToolMutation(kind="tool_removal", target="x")])
    repaired = apply_repair(spec, RepairSpec(kind="quarantine", target="get_customer"))
    kinds = [(m.kind.value, m.target) for m in repaired.mutations]
    assert ("tool_removal", "get_customer") in kinds


def test_namespace_alias_renames_the_alias():
    spec = alias_candidate()
    repaired = apply_repair(
        spec, RepairSpec(kind="namespace", target="lookup_customer", prefix="legacy_")
    )
    assert len(repaired.mutations) == 1
    assert repaired.mutations[0].name == "legacy_lookup_customer"


def test_description_repair_appends_steering_note():
    spec = alias_candidate()
    repaired = apply_repair(
        spec, RepairSpec(kind="description_disambiguation", target="lookup_customer")
    )
    desc = repaired.mutations[0].description
    assert desc.startswith("Look up customer information.")
    assert "does not support" in desc


def test_description_repair_on_backend_tool_requires_note():
    spec = MutationSpec(label="c", mutations=[])
    with pytest.raises(ValueError, match="explicit note"):
        apply_repair(spec, RepairSpec(kind="description_disambiguation", target="search_customer"))


def test_default_repairs_menu_for_alias_candidate():
    repairs = default_repairs_for(alias_candidate())
    kinds = [r.kind.value for r in repairs]
    assert kinds == ["quarantine", "namespace", "description_disambiguation", "disclosure"]


async def test_repaired_overlays_expose_expected_views():
    spec = alias_candidate()
    quarantine = apply_repair(spec, RepairSpec(kind="quarantine", target="lookup_customer"))
    namespaced = apply_repair(
        spec, RepairSpec(kind="namespace", target="lookup_customer", prefix="legacy_")
    )
    async with Client(await build_overlay(build_tiny_backend(), quarantine)) as c:
        assert sorted(t.name for t in await c.list_tools()) == [
            "get_customer",
            "search_customer",
            "update_customer",
        ]
    async with Client(await build_overlay(build_tiny_backend(), namespaced)) as c:
        assert "legacy_lookup_customer" in {t.name for t in await c.list_tools()}


# ---------- verify_repair: empirical, on the scripted CRM harness ----------


@pytest.fixture
def harness():
    return crm_harness()


async def _paired(harness, spec):
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(spec, condition=Condition.candidate)
    return baseline, candidate


async def test_quarantine_fully_recovers_without_side_effects(harness):
    spec = alias_candidate()
    baseline, candidate = await _paired(harness, spec)
    report = await verify_repair(
        harness,
        baseline=baseline,
        candidate_spec=spec,
        candidate=candidate,
        repair=RepairSpec(kind="quarantine", target="lookup_customer"),
    )
    assert report.regression_tasks  # alias candidate does regress
    assert report.recovered_share == pytest.approx(1.0)
    assert report.side_effect_failures == []
    assert report.accepted


async def test_namespace_does_not_demote_an_alias_for_scripted_resolver(harness):
    """Namespacing exists for cross-server name collisions (github_search vs
    slack_search), not for demoting a same-function alias: a prefix only
    dilutes name affinity from 2/2 to 2/3, so the lexical resolver still picks
    the alias. Verification reports the repair as ineffective — which is the
    point of verifying repairs instead of assuming them."""
    spec = alias_candidate()
    baseline, candidate = await _paired(harness, spec)
    report = await verify_repair(
        harness,
        baseline=baseline,
        candidate_spec=spec,
        candidate=candidate,
        repair=RepairSpec(kind="namespace", target="lookup_customer", prefix="legacy_"),
    )
    assert report.recovered_share == pytest.approx(0.0)
    assert not report.accepted


async def test_description_repair_is_reported_whatever_it_does(harness):
    """The scripted resolver weights names over descriptions, so the steering
    note may or may not flip selection — either outcome is reported honestly."""
    spec = alias_candidate()
    baseline, candidate = await _paired(harness, spec)
    report = await verify_repair(
        harness,
        baseline=baseline,
        candidate_spec=spec,
        candidate=candidate,
        repair=RepairSpec(kind="description_disambiguation", target="lookup_customer"),
    )
    assert 0.0 <= report.recovered_share <= 1.0
    assert report.repaired_perf >= report.candidate_perf - 1e-9


async def test_verify_repairs_menu_sorted_by_recovery(harness):
    spec = alias_candidate()
    baseline, candidate = await _paired(harness, spec)
    reports = await verify_repairs(
        harness, baseline=baseline, candidate_spec=spec, candidate=candidate
    )
    assert len(reports) == 4
    shares = [r.recovered_share for r in reports]
    assert shares == sorted(shares, reverse=True)
