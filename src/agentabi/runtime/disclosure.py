"""Progressive disclosure as a client-side catalog policy.

The overlay always serves the *full* candidate catalog; disclosure decides
what the agent is *shown*. Initially a subset is advertised; a synthetic meta
tool (``load_more_tools``) reveals the hidden remainder on demand. The
transport still accepts calls to hidden tools — this is a presentation-layer
policy, which is behaviorally equivalent to server-side gating for LLM agents
(they only call tools they can see) and is documented as such.

Used as a *repair strategy*: hiding an interfering tool from the default view
("quarantine, but loadable") keeps it available for tasks that genuinely
need it, unlike a hard removal.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agentabi.runtime.protocol import ExposedTool, ToolSession

META_TOOL = "load_more_tools"
META_DESCRIPTION = (
    "Reveal additional tools that are available but not shown by default. "
    "Call this only if none of the visible tools can accomplish your task."
)


class DisclosurePolicy(BaseModel):
    """Which tools to hide from the agent's initial view."""

    hidden: list[str] = Field(default_factory=list)
    meta_tool: str = META_TOOL

    def initial_view(self, tools: list[ExposedTool]) -> list[ExposedTool]:
        hidden = set(self.hidden)
        visible = [t for t in tools if t.name not in hidden]
        if hidden & {t.name for t in tools}:
            visible.append(self._meta_exposed())
        return visible

    def _meta_exposed(self) -> ExposedTool:
        return ExposedTool(
            name=self.meta_tool,
            description=META_DESCRIPTION,
            input_schema={"type": "object", "properties": {}, "required": []},
        )


class DisclosingSession:
    """ToolSession wrapper implementing a DisclosurePolicy."""

    def __init__(self, inner: ToolSession, policy: DisclosurePolicy):
        self._inner = inner
        self._policy = policy
        self._full: list[ExposedTool] = []
        self.tools: list[ExposedTool] = []
        self.disclosed: list[str] = []

    async def refresh(self) -> None:
        await self._inner.refresh()
        self._full = list(self._inner.tools)
        self.tools = self._policy.initial_view(self._full)

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name == self._policy.meta_tool:
            hidden = [
                t for t in self._full if t not in self.tools and t.name != self._policy.meta_tool
            ]
            for t in hidden:
                self.tools.append(t)
                self.disclosed.append(t.name)
            self.tools = [t for t in self.tools if t.name != self._policy.meta_tool]
            return {"revealed": [t.name for t in hidden]}
        return await self._inner.call(name, arguments)

    @property
    def calls(self):
        return self._inner.calls
