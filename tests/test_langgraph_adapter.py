"""LangGraph runtime adapter (skipped when the optional extra is absent)."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph", reason="agentabi[langgraph] not installed")

from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import alias_candidate, crm_harness
from agentabi.overlay.mutations import MutationSpec
from agentabi.runtime.langgraph_runner import LangGraphRunner


def _runner_factory(model: str, endpoint: str):
    def factory(task):
        return LangGraphRunner(model=model, base_url=endpoint, api_key="none",
                               temperature=0.0, max_tool_steps=8)
    return factory


async def test_langgraph_schema_conversion():
    from agentabi.runtime.langgraph_runner import _schema_to_pydantic

    model = _schema_to_pydantic("search_customer", {
        "type": "object",
        "properties": {"query": {"type": "string"}, "email": {"type": "string"}},
        "required": ["query"],
    })
    assert model.model_fields["query"].is_required()
    assert not model.model_fields["email"].is_required()


async def test_langgraph_agent_solves_crm_tasks(crm_endpoint_or_skip):
    """Live test against a vLLM/OpenAI-compatible endpoint; skipped in CI."""
    harness = crm_harness()
    harness.runner_factory = _runner_factory("qwen2.5-7b-instruct", crm_endpoint_or_skip)
    tasks = [t for t in harness.fixture.tasks if t.id in ("name-01", "create-01")]
    results = await harness.run_spec(
        MutationSpec(label="baseline"), condition=Condition.baseline, tasks=tasks
    )
    assert all(r.success for r in results), [(r.task_id, r.failure_reason) for r in results]

    candidate = await harness.run_spec(alias_candidate(), condition=Condition.candidate,
                                       tasks=tasks)
    # just asserting the adapter executes end-to-end with the overlay in place
    assert len(candidate) == 2
