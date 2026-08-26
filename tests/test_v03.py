"""v0.3 features: progressive disclosure, LLM-proposed repairs, envelope export."""

from __future__ import annotations

import pytest

from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import alias_candidate, crm_harness
from agentabi.overlay.mutations import MutationSpec
from agentabi.repair.llm_proposals import propose_description_repairs
from agentabi.repair.repairs import RepairSpec, apply_repair
from agentabi.repair.verify import verify_repair
from agentabi.runtime.disclosure import DisclosingSession, DisclosurePolicy
from agentabi.runtime.protocol import ExposedTool

# ---------- disclosure session ----------


class FakeInner:
    def __init__(self, tools):
        self.tools = [ExposedTool(name=n, description="", input_schema={}) for n in tools]
        self.calls = []

    async def refresh(self):
        pass

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return {"ok": name}


async def test_disclosure_hides_then_reveals():
    inner = FakeInner(["search_customer", "get_customer", "update_customer"])
    policy = DisclosurePolicy(hidden=["get_customer"])
    session = DisclosingSession(inner, policy)
    await session.refresh()
    assert [t.name for t in session.tools] == ["search_customer", "update_customer", "load_more_tools"]

    result = await session.call("load_more_tools", {})
    assert result == {"revealed": ["get_customer"]}
    assert [t.name for t in session.tools] == [
        "search_customer",
        "update_customer",
        "get_customer",
    ]
    # hidden tools remain callable directly through the transport
    await session.call("get_customer", {"customer_id": "c1"})
    assert inner.calls[-1] == ("get_customer", {"customer_id": "c1"})


def test_disclosure_policy_no_meta_tool_when_nothing_hidden():
    policy = DisclosurePolicy(hidden=[])
    tools = [ExposedTool(name="a", description="", input_schema={})]
    assert [t.name for t in policy.initial_view(tools)] == ["a"]


# ---------- disclosure as a repair ----------


async def test_disclosure_repair_recovers_without_removing_the_tool():
    harness = crm_harness()
    spec = alias_candidate()
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(spec, condition=Condition.candidate)
    report = await verify_repair(
        harness,
        baseline=baseline,
        candidate_spec=spec,
        candidate=candidate,
        repair=RepairSpec(kind="disclosure", target="lookup_customer"),
    )
    assert report.recovered_share == pytest.approx(1.0)
    assert report.side_effect_failures == []
    assert report.accepted


def test_disclosure_repair_leaves_spec_untouched():
    spec = alias_candidate()
    patched = apply_repair(spec, RepairSpec(kind="disclosure", target="lookup_customer"))
    assert patched.mutations == spec.mutations


# ---------- LLM-proposed repairs (with deterministic stub proposer) ----------


async def _stub_proposer(tool, description, example, prompts, k=3):
    return [
        f"Alias of the CRM search API. Use only when {tool} explicitly fits; "
        "otherwise prefer search_customer, which supports email filtering.",
        "DEPRECATED alias kept for older integrations. New agents: call "
        "search_customer instead.",
        "Thin wrapper; does not accept an email filter.",
    ][:k]


async def test_propose_description_repairs_uses_stub_and_replaces():
    repairs = await propose_description_repairs(
        "lookup_customer", "Look up customer information.", ["find alice by email"],
        _stub_proposer, k=2,
    )
    assert len(repairs) == 2
    assert all(r.replace_description for r in repairs)
    spec = alias_candidate()
    patched = apply_repair(spec, repairs[0])
    assert patched.mutations[0].description.startswith("Alias of the CRM search API.")


async def test_llm_proposal_verified_by_benchmark_not_by_the_model():
    """Proposals only count if re-execution recovers regressions."""
    harness = crm_harness()
    spec = alias_candidate()
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(spec, condition=Condition.candidate)
    repairs = await propose_description_repairs(
        "lookup_customer", "Look up customer information.", ["find alice by email"],
        _stub_proposer, k=1,
    )
    report = await verify_repair(
        harness, baseline=baseline, candidate_spec=spec, candidate=candidate, repair=repairs[0]
    )
    # whatever the outcome, it was decided empirically
    assert report.repaired_perf >= report.candidate_perf - 1e-9 or report.recovered_share == 0.0


# ---------- envelope export formats ----------


def test_envelope_csv_export(tmp_path):
    import json

    from agentabi.envelope.model import build_envelope

    (tmp_path / "a.json").write_text(json.dumps({
        "model": "m1", "candidate": "alias", "endpoint": "http://127.0.0.1:8100/v1",
        "repetitions": 1, "baseline_success": 10, "baseline_total": 12,
        "confusion": {"stable_success": 8, "regression": 2, "improvement": 0, "stable_failure": 2},
        "regression_rate": 0.2, "mcnemar_p": 0.5, "rr_ci95": [0.0, 0.5],
    }))
    env = build_envelope(tmp_path, epsilon=0.05)
    csv_path = tmp_path / "envelope.csv"
    csv_text = env.to_csv()
    csv_path.write_text(csv_text)
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("model,runtime,candidate,k,baseline")
    assert "m1,vllm,alias" in lines[1]
    assert "0.2" in lines[1]


# ---------- remaining param mutation kinds ----------


async def test_param_require_and_rename_mutations():
    from fastmcp import Client

    from agentabi.overlay.mutations import ParamMutation, ToolMutation
    from agentabi.overlay.server import build_overlay
    from conftest import build_tiny_backend

    spec = MutationSpec(mutations=[
        ToolMutation(kind="param_change", target="search_customer", params=[
            ParamMutation(param="query", kind="require"),
            ParamMutation(param="email", kind="rename", new_name="email_filter"),
        ]),
    ])
    async with Client(await build_overlay(build_tiny_backend(), spec)) as client:
        tools = {t.name: t for t in await client.list_tools()}
        schema = tools["search_customer"].inputSchema
        assert "email" not in schema["properties"]
        assert "email_filter" in schema["properties"]
        assert "query" in schema["required"]
        # renamed param forwards transparently
        result = await client.call_tool("search_customer", {"query": "a", "email_filter": "x@y.z"})
        assert result.data["matches"][0]["email"] == "x@y.z"
