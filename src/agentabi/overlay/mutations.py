"""Evolution mutations: declarative descriptions of toolchain changes.

AgentABI never modifies MCP server source code. Instead, a candidate catalog is
expressed as a list of *mutations* applied on top of a baseline backend through
a FastMCP proxy layer (the *evolution overlay*). The underlying functionality
is untouched; only the action space the agent sees changes.

v0.1 mutation kinds (chosen because each maps cleanly onto FastMCP transforms):

- ``alias_addition``      expose a second name for an existing tool (optionally
                          hiding some parameters) — M1/M2
- ``tool_removal``        hide a tool from the agent — M1
- ``tool_rename``         rename a tool — M5
- ``description_update``  change a tool's description — M3
- ``param_change``        rename / hide / require / document a parameter — M4/M5
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from agentabi.catalog.fingerprint import fingerprint_json


class MutationKind(StrEnum):
    alias_addition = "alias_addition"
    tool_removal = "tool_removal"
    tool_rename = "tool_rename"
    description_update = "description_update"
    param_change = "param_change"


class ParamMutation(BaseModel):
    """A change to a single parameter of a tool."""

    param: str
    kind: Literal["hide", "rename", "require", "describe", "default"] = "hide"
    new_name: str | None = None
    description: str | None = None
    default: str | int | float | bool | None = None


class ToolMutation(BaseModel):
    """A single evolution operator applied to one source tool."""

    kind: MutationKind
    target: str | None = None  # tool being modified / removed / renamed
    source: str | None = None  # tool an alias forwards to
    name: str | None = None  # new name (rename) or alias name
    description: str | None = None
    params: list[ParamMutation] = Field(default_factory=list)

    def fingerprint(self) -> str:
        return fingerprint_json(self.model_dump(mode="json"))


class MutationSpec(BaseModel):
    """A labeled bundle of mutations: the candidate catalog definition."""

    label: str = "candidate"
    mutations: list[ToolMutation] = Field(default_factory=list)

    def without(self, mutation: ToolMutation) -> MutationSpec:
        """Counterfactual spec: candidate minus exactly one mutation."""
        fp = mutation.fingerprint()
        return MutationSpec(
            label=f"{self.label}-revert:{mutation.kind.value}",
            mutations=[m for m in self.mutations if m.fingerprint() != fp],
        )

    def without_many(self, mutations: list[ToolMutation]) -> MutationSpec:
        fps = {m.fingerprint() for m in mutations}
        return MutationSpec(
            label=f"{self.label}-subset",
            mutations=[m for m in self.mutations if m.fingerprint() not in fps],
        )
