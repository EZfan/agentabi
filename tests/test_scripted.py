"""Scripted runner: affinity, resolution, extraction."""

from __future__ import annotations

from agentabi.runtime.protocol import ExposedTool
from agentabi.runtime.scripted import (
    PlanStep,
    ScriptedRunner,
    affinity,
    extract_path,
    resolve_tool,
)


class FakeSession:
    def __init__(self, tools):
        self.tools = tools


def _tool(name, desc, params):
    return ExposedTool(
        name=name,
        description=desc,
        input_schema={"type": "object", "properties": {p: {"type": "string"} for p in params}},
    )


def test_extract_path_handles_nesting_and_indices():
    data = {"matches": [{"id": "c1"}, {"id": "c2"}], "count": 2}
    assert extract_path(data, "matches[1].id") == (True, "c2")
    assert extract_path(data, "count") == (True, 2)
    assert extract_path(data, "matches[5].id") == (False, None)
    assert extract_path(data, "missing.key") == (False, None)


def test_affinity_prefers_matching_name_tokens():
    search = _tool("search_customer", "Search customers by name or email.", ["query", "email"])
    billing = _tool("charge_card", "Charge a credit card.", ["card_id", "amount"])
    intent = "search for the customer by exact full name"
    assert affinity(search, intent) > affinity(billing, intent)


def test_resolve_tool_compound_name_matches_joined_phrase():
    tools = [
        _tool("search_customer", "Search customers by name or email.", ["query", "email"]),
        _tool("lookup_customer", "Look up customer information.", ["query"]),
    ]
    session = FakeSession(tools)
    # "look up" (joined: lookup) beats "search" for this intent
    assert resolve_tool(session, "look up the customer account by email address").name == (
        "lookup_customer"
    )
    assert resolve_tool(session, "search for the customer by exact full name").name == (
        "search_customer"
    )


def test_resolve_tool_deterministic_tie_break():
    a = _tool("alpha_tool", "same description", ["x"])
    b = _tool("beta_tool", "same description", ["x"])
    assert resolve_tool(FakeSession([b, a]), "use the alpha or beta tool").name == "alpha_tool"


class RecordingSession(FakeSession):
    def __init__(self, tools, results):
        super().__init__(tools)
        self.results = results
        self.calls: list[tuple[str, dict]] = []

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self.results[name]


async def test_runner_executes_plan_and_extracts_variables():
    tools = [
        _tool("search_customer", "Search customers by name or email.", ["query", "email"]),
        _tool("update_customer", "Update the phone number of an existing customer.",
              ["customer_id", "phone"]),
    ]
    session = RecordingSession(
        tools,
        {
            "search_customer": {"count": 1, "matches": [{"id": "c7", "name": "Alice"}]},
            "update_customer": {"id": "c7", "phone": "555"},
        },
    )
    runner = ScriptedRunner(
        [
            PlanStep(intent="search for the customer by exact full name",
                     args={"query": "Alice"}, extract={"cid": "matches[0].id"}),
            PlanStep(intent="update the existing customer record",
                     args={"customer_id": "{cid}", "phone": "555"}),
        ]
    )
    run = await runner.run("Find Alice and update her phone to 555.", session)
    assert run.success
    assert session.calls[0] == ("search_customer", {"query": "Alice"})
    assert session.calls[1] == ("update_customer", {"customer_id": "c7", "phone": "555"})


async def test_runner_degrades_missing_param_into_query():
    tools = [_tool("lookup_customer", "Look up customer information.", ["query"])]
    session = RecordingSession(tools, {"lookup_customer": {"count": 0, "matches": []}})
    runner = ScriptedRunner(
        [PlanStep(intent="look up the customer account by email address",
                  args={"email": "a@b.c"}, extract={"cid": "matches[0].id"})]
    )
    run = await runner.run("look up a@b.c", session)
    assert not run.success
    assert run.failure_reason == "no_match"
    # the email value was forwarded through the only available string param
    assert session.calls[0][1] == {"query": "a@b.c"}


async def test_runner_reports_ambiguous_match():
    tools = [_tool("search_customer", "Search customers by name or email.", ["query", "email"])]
    session = RecordingSession(
        tools, {"search_customer": {"count": 2, "matches": [{"id": "a"}, {"id": "b"}]}}
    )
    runner = ScriptedRunner(
        [PlanStep(intent="search for the customer by exact full name",
                  args={"query": "Jones"}, extract={"cid": "matches[0].id"})]
    )
    run = await runner.run("find Jones", session)
    assert run.failure_reason == "ambiguous_match"
