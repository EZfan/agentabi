"""Core catalog data model.

A *catalog* is the set of tools an agent can see from an MCP server (or a
composition of servers), as the agent sees it: name, description, and input
schema. AgentABI compares catalogs structurally, and executes agents against
them behaviorally.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agentabi.catalog.fingerprint import fingerprint_json


class ToolSpec(BaseModel):
    """One tool as exposed to the agent."""

    name: str
    description: str = ""
    input_schema: dict = Field(default_factory=dict, alias="inputSchema")
    server: str = "default"
    fingerprint: str = ""

    model_config = {"populate_by_name": True}

    def model_post_init(self, __context: object) -> None:
        if not self.fingerprint:
            self.fingerprint = fingerprint_json(
                {
                    "description": self.description,
                    "input_schema": self.input_schema,
                }
            )

    @property
    def required_params(self) -> list[str]:
        return list(self.input_schema.get("required", []))

    @property
    def param_names(self) -> list[str]:
        return list(self.input_schema.get("properties", {}).keys())


class Catalog(BaseModel):
    """An observed action space: the list of tools visible to an agent."""

    tools: list[ToolSpec] = Field(default_factory=list)
    server: str = "default"
    label: str = ""
    fingerprint: str = ""

    def model_post_init(self, __context: object) -> None:
        if not self.fingerprint:
            self.fingerprint = fingerprint_json(
                {"tools": [[t.name, t.fingerprint] for t in self.tools]}
            )

    def tool(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]
