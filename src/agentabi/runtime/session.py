"""Bind a live MCP connection into a ToolSession for agents."""

from __future__ import annotations

from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError

from agentabi.runtime.protocol import ExposedTool, ToolCall


class McpToolSession:
    """ToolSession view over a connected FastMCP client.

    Records every call so experiments get full trajectories for free.
    """

    def __init__(self, client: Client):
        self._client = client
        self.tools: list[ExposedTool] = []
        self.calls: list[ToolCall] = []

    async def refresh(self) -> None:
        mcp_tools = await self._client.list_tools()
        self.tools = [
            ExposedTool(
                name=t.name, description=t.description or "", input_schema=t.inputSchema or {}
            )
            for t in mcp_tools
        ]

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        step = len(self.calls) + 1
        try:
            result = await self._client.call_tool(name, arguments)
            data = result.data if result.data is not None else None
            self.calls.append(
                ToolCall(step=step, name=name, arguments=arguments, ok=not result.is_error, result=data)
            )
            if result.is_error:
                msg = f"tool reported error: {data!r}"
                raise RuntimeError(msg)
            return data
        except ToolError as exc:
            self.calls.append(
                ToolCall(step=step, name=name, arguments=arguments, ok=False, error=str(exc))
            )
            raise
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001 - record any transport failure
            if self.calls and self.calls[-1].name == name and not self.calls[-1].ok:
                raise
            self.calls.append(
                ToolCall(step=step, name=name, arguments=arguments, ok=False, error=str(exc))
            )
            raise
