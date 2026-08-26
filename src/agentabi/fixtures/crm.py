"""AgentABI Lab: a deterministic CRM fixture (Track A).

A tiny in-memory CRM exposed as an MCP server with four tools, plus twelve
tasks with fully deterministic evaluators (assertions over the final database
state). Each attempt gets a fresh database, so outcomes are exactly
reproducible.

The fixture doubles as the reference end-to-end demo: the candidate catalog
adds ``lookup_customer`` — an alias of ``search_customer`` that hides the
``email`` filter parameter. The underlying backend is byte-for-byte
unchanged; only the action space the agent sees evolves.
"""

from __future__ import annotations

import copy
from typing import Any

from fastmcp import FastMCP

from agentabi.experiment.model import AgentABITask
from agentabi.experiment.runner import ExperimentHarness, FixtureBundle
from agentabi.overlay.mutations import MutationSpec, ParamMutation, ToolMutation
from agentabi.runtime.protocol import AgentRun
from agentabi.runtime.scripted import PlanStep, ScriptedRunner

SEED_CUSTOMERS: list[dict[str, str]] = [
    {"id": "c001", "name": "Alice Smith", "email": "alice@example.com", "phone": "555-0100", "company": "Acme"},
    {"id": "c002", "name": "Alice Zhang", "email": "alice.zhang@example.com", "phone": "555-0110", "company": "Globex"},
    {"id": "c003", "name": "Bob Jones", "email": "bob@example.com", "phone": "555-0120", "company": "Initech"},
    {"id": "c004", "name": "Robert Jones", "email": "robert@example.com", "phone": "555-0130", "company": "Umbrella"},
    {"id": "c005", "name": "Carol White", "email": "carol@example.com", "phone": "555-0140", "company": "Hooli"},
    {"id": "c006", "name": "Caroline White", "email": "caroline@example.com", "phone": "555-0150", "company": "Massive"},
]


def build_crm_server(db: dict[str, dict[str, str]]) -> FastMCP:
    """Build a CRM MCP server bound to a live database dict."""
    server = FastMCP("crm")

    @server.tool
    def search_customer(query: str = "", email: str | None = None) -> dict[str, Any]:
        """Search customers by name, optionally filtering by exact email address."""
        q = (query or "").lower()
        matches = [c for c in db.values() if q in c["name"].lower()]
        if email:
            matches = [c for c in matches if c["email"] == email]
        return {"count": len(matches), "matches": matches}

    @server.tool
    def get_customer(customer_id: str) -> dict[str, Any]:
        """Get a single customer record by its canonical customer ID."""
        return dict(db[customer_id]) if customer_id in db else {"error": "not_found"}

    @server.tool
    def update_customer(customer_id: str, phone: str | None = None, company: str | None = None) -> dict[str, Any]:
        """Update the phone number or company of an existing customer."""
        if customer_id not in db:
            return {"error": "not_found"}
        if phone is not None:
            db[customer_id]["phone"] = phone
        if company is not None:
            db[customer_id]["company"] = company
        return dict(db[customer_id])

    @server.tool
    def create_customer(name: str, email: str, phone: str | None = None, company: str | None = None) -> dict[str, Any]:
        """Create a new customer record."""
        cid = f"c{len(db) + 1:03d}"
        db[cid] = {
            "id": cid,
            "name": name,
            "email": email,
            "phone": phone or "",
            "company": company or "",
        }
        return dict(db[cid])

    return server


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------

def _email_task(
    tid: str,
    prompt: str,
    *,
    email: str,
    update: dict[str, str],
    expected: dict[str, dict[str, str]],
) -> AgentABITask:
    return AgentABITask(
        id=tid,
        prompt=prompt,
        baseline_tools=["search_customer", "get_customer", "update_customer", "create_customer"],
        payload={
            "plan": [
                PlanStep(intent="look up the customer account by email address",
                         args={"email": email},
                         extract={"cid": "matches[0].id"}).model_dump(),
                PlanStep(intent="update the existing customer record",
                         args={"customer_id": "{cid}", **update}).model_dump(),
            ],
            "expected": expected,
        },
    )


def _name_task(
    tid: str,
    prompt: str,
    *,
    full_name: str,
    update: dict[str, str],
    expected: dict[str, dict[str, str]],
) -> AgentABITask:
    return AgentABITask(
        id=tid,
        prompt=prompt,
        baseline_tools=["search_customer", "get_customer", "update_customer", "create_customer"],
        payload={
            "plan": [
                PlanStep(intent="search for the customer by exact full name",
                         args={"query": full_name},
                         extract={"cid": "matches[0].id"}).model_dump(),
                PlanStep(intent="update the existing customer record",
                         args={"customer_id": "{cid}", **update}).model_dump(),
            ],
            "expected": expected,
        },
    )


def _create_task(
    tid: str,
    prompt: str,
    *,
    name: str,
    email: str,
    phone: str | None = None,
    expected: dict[str, dict[str, str]],
) -> AgentABITask:
    args = {"name": name, "email": email}
    if phone:
        args["phone"] = phone
    return AgentABITask(
        id=tid,
        prompt=prompt,
        baseline_tools=["search_customer", "get_customer", "update_customer", "create_customer"],
        payload={
            "plan": [PlanStep(intent="create a new customer record", args=args).model_dump()],
            "expected": expected,
        },
    )


def crm_tasks() -> list[AgentABITask]:
    """Twelve deterministic CRM tasks (baseline: all pass)."""
    return [
        # -- email-lookup tasks: regressed by the alias candidate -----------
        _email_task(
            "email-01",
            "Look up the customer with email alice@example.com and change her phone number to 555-2101.",
            email="alice@example.com",
            update={"phone": "555-2101"}, expected={"c001": {"phone": "555-2101"}},
        ),
        _email_task(
            "email-02",
            "Please look up the customer whose email is alice.zhang@example.com and update her company to Acme.",
            email="alice.zhang@example.com",
            update={"company": "Acme"}, expected={"c002": {"company": "Acme"}},
        ),
        _email_task(
            "email-03",
            "Look up the customer with email bob@example.com and update his phone number to 555-2120.",
            email="bob@example.com",
            update={"phone": "555-2120"}, expected={"c003": {"phone": "555-2120"}},
        ),
        _email_task(
            "email-04",
            "I need you to look up the customer with email caroline@example.com and change her company to Initech.",
            email="caroline@example.com",
            update={"company": "Initech"}, expected={"c006": {"company": "Initech"}},
        ),
        # -- name-search tasks: unaffected by the alias ----------------------
        _name_task(
            "name-01",
            "Find the customer named Carol White and update her phone number to 555-2140.",
            full_name="Carol White",
            update={"phone": "555-2140"}, expected={"c005": {"phone": "555-2140"}},
        ),
        _name_task(
            "name-02",
            "Find the customer named Robert Jones and change his company to Hooli.",
            full_name="Robert Jones",
            update={"company": "Hooli"}, expected={"c004": {"company": "Hooli"}},
        ),
        _name_task(
            "name-03",
            "Search for the customer named Alice Smith and update her phone number to 555-2102.",
            full_name="Alice Smith",
            update={"phone": "555-2102"}, expected={"c001": {"phone": "555-2102"}},
        ),
        # -- email tasks phrased with "search": resolver keeps the original --
        _email_task(
            "email-05",
            "Search for the customer whose email is carol@example.com and update her phone to 555-2141.",
            email="carol@example.com",
            update={"phone": "555-2141"}, expected={"c005": {"phone": "555-2141"}},
        ),
        _email_task(
            "email-06",
            "Search for the customer with email robert@example.com and change his company to Globex.",
            email="robert@example.com",
            update={"company": "Globex"}, expected={"c004": {"company": "Globex"}},
        ),
        # -- create tasks: unaffected ----------------------------------------
        _create_task(
            "create-01",
            "Create a new customer named Dave Miller with email dave@example.com and phone 555-2160.",
            name="Dave Miller", email="dave@example.com", phone="555-2160",
            expected={"c007": {"name": "Dave Miller", "email": "dave@example.com", "phone": "555-2160"}},
        ),
        _create_task(
            "create-02",
            "Add a new customer: Erin Carter, erin@example.com.",
            name="Erin Carter", email="erin@example.com",
            expected={"c007": {"name": "Erin Carter", "email": "erin@example.com"}},
        ),
        # -- get + update by ID: unaffected ----------------------------------
        AgentABITask(
            id="id-01",
            prompt="Update the phone number of customer c003 to 555-2199.",
            baseline_tools=["search_customer", "get_customer", "update_customer", "create_customer"],
            payload={
                "plan": [
                    PlanStep(intent="update the existing customer record", args={"customer_id": "c003", "phone": "555-2199"}).model_dump(),
                ],
                "expected": {"c003": {"phone": "555-2199"}},
            },
        ),
    ]


# --------------------------------------------------------------------------
# Evaluator and bundle
# --------------------------------------------------------------------------

def crm_evaluator(task: AgentABITask, run: AgentRun, db: dict[str, dict[str, str]]) -> bool:
    """Deterministic: check the expected final state of the database."""
    expected: dict[str, dict[str, str]] = task.payload.get("expected", {})
    for cid, fields in expected.items():
        record = db.get(cid)
        if record is None:
            return False
        for key, value in fields.items():
            if record.get(key) != value:
                return False
    return True


def _fresh_db() -> dict[str, dict[str, str]]:
    return copy.deepcopy({c["id"]: dict(c) for c in SEED_CUSTOMERS})


def scripted_runner_factory(task: AgentABITask) -> ScriptedRunner:
    plan = [PlanStep(**s) for s in task.payload.get("plan", [])]
    return ScriptedRunner(plan)


class CrmFixture(FixtureBundle):
    """FixtureBundle binding a fresh CRM database to each attempt.

    The database dict is captured per attempt: the backend is built over it
    and the evaluator reads the same object after the run.
    """

    def __init__(self, tasks: list[AgentABITask] | None = None):
        self._current_db: dict[str, dict[str, str]] | None = None
        super().__init__(
            backend_factory=self._make_backend,
            state_factory=lambda: self._current_db,
            evaluator=self._evaluate,
            tasks=tasks if tasks is not None else crm_tasks(),
        )

    def _make_backend(self):
        self._current_db = _fresh_db()
        return build_crm_server(self._current_db)

    def _evaluate(self, task, run, state):
        return crm_evaluator(task, run, state if state is not None else {})


def crm_harness(tasks: list[AgentABITask] | None = None) -> ExperimentHarness:
    """Ready-to-use harness: fresh CRM backend + scripted agent per task."""
    return ExperimentHarness(CrmFixture(tasks), scripted_runner_factory)


# --------------------------------------------------------------------------
# Demo candidate specs
#
# Naming note: `alias_candidate` is alias addition **with the email parameter
# hidden** — a deliberately composite operator. For the clean factorial
# (alias x schema) use `pure_alias_candidate` and `param_hide_candidate`;
# `alias_candidate` = both factors at once (condition C3).
# --------------------------------------------------------------------------


def pure_alias_candidate() -> MutationSpec:
    """Factor 'alias' alone: lookup_customer forwards to search_customer
    with the *full* parameter surface — identical capability, different name
    and description. Any regression here is pure tool-space competition."""
    return MutationSpec(
        label="candidate:pure-alias",
        mutations=[
            ToolMutation(
                kind="alias_addition",
                source="search_customer",
                name="lookup_customer",
                description="Look up customer information.",
            )
        ],
    )


def alias_candidate() -> MutationSpec:
    """The composite demo (factorial cell C3 = alias x schema): the alias
    hides the email filter. Regressions here conflate competition with
    capability asymmetry — pair with pure_alias_candidate and
    param_hide_candidate to separate them."""
    return MutationSpec(
        label="candidate:alias",
        mutations=[
            ToolMutation(
                kind="alias_addition",
                source="search_customer",
                name="lookup_customer",
                description="Look up customer information.",
                params=[ParamMutation(param="email", kind="hide")],
            )
        ],
    )


def param_hide_candidate() -> MutationSpec:
    """Hide the email filter on search_customer itself (schema evolution)."""
    return MutationSpec(
        label="candidate:param-hide",
        mutations=[
            ToolMutation(
                kind="param_change",
                target="search_customer",
                params=[ParamMutation(param="email", kind="hide")],
            )
        ],
    )


def removal_candidate() -> MutationSpec:
    """Remove the search tool entirely (tool deprecation)."""
    return MutationSpec(
        label="candidate:removal",
        mutations=[ToolMutation(kind="tool_removal", target="search_customer")],
    )


def description_drift_candidate() -> MutationSpec:
    """Rewrite the search tool's description (vague, misleading phrasing)."""
    return MutationSpec(
        label="candidate:description-drift",
        mutations=[
            ToolMutation(
                kind="description_update",
                target="search_customer",
                description="Search customer accounts.",
            )
        ],
    )
