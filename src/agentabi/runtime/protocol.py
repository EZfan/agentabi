"""Agent runtime protocol.

AgentABI is runtime-agnostic: any agent framework can drive experiments by
implementing :class:`AgentRunner`. The experiment runner owns the MCP
connection to the overlay and hands the agent a :class:`ToolSession`; the agent
sees a catalog and a ``call`` function, exactly like a real tool-calling LLM
loop.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agentabi.catalog.model import ToolSpec


class ToolCall(BaseModel):
    """One tool invocation recorded during a run."""

    step: int
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result: Any = None
    error: str | None = None


class AgentRun(BaseModel):
    """The outcome of one agent attempt at one task."""

    task_id: str
    success: bool = False
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_answer: str = ""
    failure_reason: str | None = None


class ExposedTool(BaseModel):
    """A tool as presented to the agent inside a session."""

    name: str
    description: str = ""
    input_schema: dict = Field(default_factory=dict)

    @classmethod
    def from_spec(cls, spec: ToolSpec) -> ExposedTool:
        return cls(name=spec.name, description=spec.description, input_schema=spec.input_schema)


class ToolSession(Protocol):
    """What an agent is allowed to do: see tools, call tools."""

    tools: list[ExposedTool]

    async def call(self, name: str, arguments: dict[str, Any]) -> Any: ...


@runtime_checkable
class AgentRunner(Protocol):
    """A deterministic-or-LLM agent that attempts a task against a session."""

    async def run(self, prompt: str, session: ToolSession) -> AgentRun: ...
