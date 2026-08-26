"""LangGraph agent runtime adapter.

Wraps ``langgraph.prebuilt.create_react_agent`` over the AgentABI
:class:`ToolSession`: each exposed catalog tool becomes a LangChain tool whose
coroutine delegates to ``session.call``. The agent sees exactly the catalog
the overlay exposes — including ``load_more_tools`` when a disclosure policy
is active.

Optional dependency: install with ``pip install 'agentabi[langgraph]'``.
"""

from __future__ import annotations

import json
from typing import Any

from agentabi.runtime.protocol import AgentRun, ToolSession

_SYSTEM = (
    "You are a tool-using agent. Complete the user's task by calling the "
    "available tools. Call at most one tool per turn."
)


class LangGraphRunner:
    """ReAct agent (LangGraph prebuilt) driving an AgentABI session."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tool_steps: int = 12,
    ):
        from langchain_openai import ChatOpenAI

        self.model = model
        self.temperature = temperature
        self.max_tool_steps = max_tool_steps
        self._llm = ChatOpenAI(
            model=model, base_url=base_url, api_key=api_key or "none",
            temperature=temperature, streaming=False,
        )

    def _build_tools(self, session: ToolSession) -> list[Any]:
        from langchain_core.tools import StructuredTool

        def _bind(tool_name: str):
            async def _call(**arguments: Any) -> str:
                result = await session.call(tool_name, arguments)
                return json.dumps(result, default=str)
            return _call

        return [
            StructuredTool.from_function(
                coroutine=_bind(t.name),
                name=t.name,
                description=t.description or t.name,
                args_schema=_schema_to_pydantic(t.name, t.input_schema),
            )
            for t in session.tools
        ]

    async def run(self, prompt: str, session: ToolSession) -> AgentRun:
        try:  # langgraph >= 1.0 moved the constructor
            from langchain.agents import create_agent as create
        except ImportError:
            from langgraph.prebuilt import create_react_agent as create

        run = AgentRun(task_id="", success=False)
        agent = create(self._llm, self._build_tools(session), prompt=self._system_prompt())
        try:
            result = await agent.ainvoke(
                {"messages": [("user", prompt)]},
                {"recursion_limit": 2 * self.max_tool_steps},
            )
        except Exception as exc:  # noqa: BLE001 - failure is the signal
            run.failure_reason = f"runner_error:{type(exc).__name__}"
            return run
        messages = result.get("messages", [])
        final = messages[-1].content if messages else ""
        run.final_answer = str(final)
        run.success = True  # provisional; the evaluator decides
        return run

    def _system_prompt(self) -> str:
        return _SYSTEM


def _schema_to_pydantic(name: str, schema: dict[str, Any]) -> Any:
    """Convert a JSON schema into a pydantic model for StructuredTool."""
    from pydantic import create_model

    props: dict[str, Any] = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])
    fields: dict[str, tuple[Any, Any]] = {}
    for prop, spec in props.items():
        py_type: Any = Any
        if spec.get("type") == "string":
            py_type = str
        elif spec.get("type") == "integer":
            py_type = int
        elif spec.get("type") == "number":
            py_type = float
        elif spec.get("type") == "boolean":
            py_type = bool
        default = ... if prop in required else None
        fields[prop] = (py_type, default)
    return create_model(f"{name}Args", **fields)
